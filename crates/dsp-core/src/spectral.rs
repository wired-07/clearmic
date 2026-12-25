//! High-resolution 48 kHz STFT Adaptive Spectral Suppressor (Living Pre-Denoiser).
//!
//! Operates on 960-sample windows with 480-sample (10 ms) 50% overlap using
//! symmetric sqrt-Hann analysis/synthesis windows (exact COLA = 1.0) and 481
//! frequency bins (50 Hz spacing across 0–24 kHz).
//!
//! Designed specifically to defeat heavy stationary headset preamp white noise
//! **even while the user is speaking** (between vocal harmonics and across upper
//! frequencies), feeding a high-SNR signal into RNNoise so neural denoising
//! stays natural and never leaks broadband hiss.
//!
//! Zero heap allocations, zero mutex locks, and zero logging in the hot path.

use std::f32::consts::PI;
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::{db_to_linear, linear_to_db, RNNOISE_FRAME_SIZE};

pub const SPECTRAL_FFT_SIZE: usize = RNNOISE_FRAME_SIZE * 2; // 960 samples (20 ms)
pub const SPECTRAL_HOP_SIZE: usize = RNNOISE_FRAME_SIZE; // 480 samples (10 ms)
pub const SPECTRAL_NUM_BINS: usize = SPECTRAL_FFT_SIZE / 2 + 1; // 481 bins (50 Hz/bin)

/// 8 sub-windows × 20 frames (200 ms) = 1.6 s sliding minimum-statistics horizon.
const MIN_SUBBUF_COUNT: usize = 8;
const MIN_SUBBUF_FRAMES: u32 = 20;

/// 2.0 seconds (200 × 10 ms frames) for 1-click noise-floor calibration.
pub const CALIBRATION_FRAMES: u32 = 200;

/// Minimum PSD floor (~-110 dBFS) preventing division-by-zero / log(0).
const MIN_PSD: f32 = 1e-11;

/// Parseval normalization: N * sum(w^2) where sum(sin^2) = N / 2 = 480.
const PARSEVAL_NORM: f32 = (SPECTRAL_FFT_SIZE as f32) * (SPECTRAL_HOP_SIZE as f32);

/// Telemetry emitted per 10 ms frame by [`SpectralDenoiser`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SpectralFrameInfo {
    /// Broadband spectral attenuation applied on this frame (dB, >= 0).
    pub reduction_db: f32,
    /// Estimated broadband stationary noise floor in dBFS.
    pub noise_floor_db: f32,
    /// True while 2-second calibration is actively recording.
    pub calibration_active: bool,
    /// Calibration progress in `[0.0, 1.0]`.
    pub calibration_progress: f32,
    /// True once a 2-second calibration fingerprint has been captured.
    pub calibrated: bool,
}

/// Real-time 481-bin Ephraim-Malah Decision-Directed MMSE / Wiener suppressor
/// with continuous Minimum-Statistics auto-tracking and 2-second calibration.
pub struct SpectralDenoiser {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    window: [f32; SPECTRAL_FFT_SIZE],

    prev_in: [f32; SPECTRAL_HOP_SIZE],
    ola_tail: [f32; SPECTRAL_HOP_SIZE],
    fft_time: Vec<f32>,
    fft_freq: Vec<Complex32>,
    fwd_scratch: Vec<Complex32>,
    inv_scratch: Vec<Complex32>,

    // Per-bin spectral tracking arrays (zero-alloc in RT loop).
    noise_psd: [f32; SPECTRAL_NUM_BINS],
    smooth_psd: [f32; SPECTRAL_NUM_BINS],
    calibrated_psd: [f32; SPECTRAL_NUM_BINS],
    prev_clean_psd: [f32; SPECTRAL_NUM_BINS],
    prev_gain: [f32; SPECTRAL_NUM_BINS],
    gain_work: [f32; SPECTRAL_NUM_BINS],
    gain_smooth: [f32; SPECTRAL_NUM_BINS],
    mag2_work: [f32; SPECTRAL_NUM_BINS],

    // Minimum-statistics sliding sub-windows.
    min_subbufs: [[f32; SPECTRAL_NUM_BINS]; MIN_SUBBUF_COUNT],
    min_subbuf_idx: usize,
    min_subbuf_frame: u32,
    frames_seen: u64,

    // 2-second calibration with outlier rejection.
    cal_active: bool,
    cal_calibrated: bool,
    cal_frames_elapsed: u32,
    cal_accepted_frames: u32,
    cal_psd_acc: [f64; SPECTRAL_NUM_BINS],
    cal_min_frame_energy: f32,
    cal_recent_quiet_energy: f32,

    last_noise_floor_db: f32,
}

impl SpectralDenoiser {
    /// Allocates FFT plans and pre-allocates all real-time working buffers.
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(SPECTRAL_FFT_SIZE);
        let c2r = planner.plan_fft_inverse(SPECTRAL_FFT_SIZE);

        let fft_time = r2c.make_input_vec();
        let fft_freq = r2c.make_output_vec();
        let fwd_scratch = r2c.make_scratch_vec();
        let inv_scratch = c2r.make_scratch_vec();

        let mut window = [0.0_f32; SPECTRAL_FFT_SIZE];
        for (i, w) in window.iter_mut().enumerate() {
            // Symmetric sqrt-Hann window: w[i]^2 + w[i + 480]^2 == 1.0 exactly.
            *w = (PI * (i as f32 + 0.5) / SPECTRAL_FFT_SIZE as f32).sin();
        }

        Self {
            r2c,
            c2r,
            window,
            prev_in: [0.0; SPECTRAL_HOP_SIZE],
            ola_tail: [0.0; SPECTRAL_HOP_SIZE],
            fft_time,
            fft_freq,
            fwd_scratch,
            inv_scratch,
            noise_psd: [MIN_PSD; SPECTRAL_NUM_BINS],
            smooth_psd: [MIN_PSD; SPECTRAL_NUM_BINS],
            calibrated_psd: [MIN_PSD; SPECTRAL_NUM_BINS],
            prev_clean_psd: [0.0; SPECTRAL_NUM_BINS],
            prev_gain: [1.0; SPECTRAL_NUM_BINS],
            gain_work: [1.0; SPECTRAL_NUM_BINS],
            gain_smooth: [1.0; SPECTRAL_NUM_BINS],
            mag2_work: [0.0; SPECTRAL_NUM_BINS],
            min_subbufs: [[f32::MAX; SPECTRAL_NUM_BINS]; MIN_SUBBUF_COUNT],
            min_subbuf_idx: 0,
            min_subbuf_frame: 0,
            frames_seen: 0,
            cal_active: false,
            cal_calibrated: false,
            cal_frames_elapsed: 0,
            cal_accepted_frames: 0,
            cal_psd_acc: [0.0; SPECTRAL_NUM_BINS],
            cal_min_frame_energy: f32::MAX,
            cal_recent_quiet_energy: f32::MAX,
            last_noise_floor_db: -96.0,
        }
    }

    /// Resets STFT buffers, minimum-statistics history, and noise calibration.
    pub fn reset(&mut self) {
        self.prev_in.fill(0.0);
        self.ola_tail.fill(0.0);
        self.noise_psd.fill(MIN_PSD);
        self.smooth_psd.fill(MIN_PSD);
        self.calibrated_psd.fill(MIN_PSD);
        self.prev_clean_psd.fill(0.0);
        self.prev_gain.fill(1.0);
        for sub in &mut self.min_subbufs {
            sub.fill(f32::MAX);
        }
        self.min_subbuf_idx = 0;
        self.min_subbuf_frame = 0;
        self.frames_seen = 0;
        self.cal_active = false;
        self.cal_calibrated = false;
        self.cal_frames_elapsed = 0;
        self.cal_accepted_frames = 0;
        self.cal_psd_acc.fill(0.0);
        self.cal_min_frame_energy = f32::MAX;
        self.cal_recent_quiet_energy = f32::MAX;
        self.last_noise_floor_db = -96.0;
    }

    /// Clears STFT overlap-add delay buffers without losing the learned noise
    /// floor or 2-second calibration fingerprint (used on preset transitions).
    pub fn clear_ola(&mut self) {
        self.prev_in.fill(0.0);
        self.ola_tail.fill(0.0);
        self.prev_clean_psd.fill(0.0);
        self.prev_gain.fill(1.0);
    }

    /// Begins a 2.0-second noise-floor calibration capture (zero allocations).
    pub fn start_calibration(&mut self) {
        self.cal_active = true;
        self.cal_frames_elapsed = 0;
        self.cal_accepted_frames = 0;
        self.cal_psd_acc.fill(0.0);
        self.cal_min_frame_energy = f32::MAX;
        self.cal_recent_quiet_energy = f32::MAX;
    }

    /// Clears a locked calibration fingerprint and returns to pure auto-tracking.
    pub fn reset_calibration(&mut self) {
        self.cal_active = false;
        self.cal_calibrated = false;
        self.cal_frames_elapsed = 0;
        self.cal_accepted_frames = 0;
        self.calibrated_psd.fill(MIN_PSD);
        // Allow quick re-bootstrap of auto-tracking.
        self.frames_seen = 0;
        for sub in &mut self.min_subbufs {
            sub.fill(f32::MAX);
        }
        self.min_subbuf_idx = 0;
        self.min_subbuf_frame = 0;
    }

    #[inline]
    pub fn noise_floor_db(&self) -> f32 {
        self.last_noise_floor_db
    }

    #[inline]
    pub fn is_calibrated(&self) -> bool {
        self.cal_calibrated
    }

    #[inline]
    pub fn calibration_active(&self) -> bool {
        self.cal_active
    }

    #[inline]
    pub fn calibration_progress(&self) -> f32 {
        if self.cal_active {
            (self.cal_frames_elapsed as f32 / CALIBRATION_FRAMES as f32).clamp(0.0, 1.0)
        } else if self.cal_calibrated {
            1.0
        } else {
            0.0
        }
    }

    /// Processes one 480-sample (10 ms @ 48 kHz) mono frame in place.
    ///
    /// - `strength` in `[0.0, 1.0]` controls spectral over-subtraction and floor depth.
    /// - `prev_vad_prob` in `[0.0, 1.0]` feeds back speech activity from RNNoise so
    ///   vocal bins are never mistakenly tracked as stationary background noise.
    pub fn process_frame(
        &mut self,
        frame: &mut [f32; SPECTRAL_HOP_SIZE],
        strength: f32,
        prev_vad_prob: f32,
    ) -> SpectralFrameInfo {
        let strength = strength.clamp(0.0, 1.0);

        // 1. Assemble 960-sample windowed frame (50% overlap with prev_in).
        for i in 0..SPECTRAL_HOP_SIZE {
            let s_prev = self.prev_in[i];
            let s_curr = if frame[i].is_finite() { frame[i] } else { 0.0 };
            self.fft_time[i] = s_prev * self.window[i];
            self.fft_time[SPECTRAL_HOP_SIZE + i] = s_curr * self.window[SPECTRAL_HOP_SIZE + i];
            self.prev_in[i] = s_curr;
        }

        // 2. Forward real FFT.
        if self
            .r2c
            .process_with_scratch(&mut self.fft_time, &mut self.fft_freq, &mut self.fwd_scratch)
            .is_err()
        {
            return self.current_info(0.0);
        }

        // 3. Compute Parseval-normalized per-bin power spectrum and total broadband energy.
        let inv_norm = 1.0 / PARSEVAL_NORM;
        let mut frame_power = 0.0_f32;
        for k in 0..SPECTRAL_NUM_BINS {
            let c = self.fft_freq[k];
            let p = (c.re * c.re + c.im * c.im) * inv_norm;
            let clean_p = if p.is_finite() { p } else { 0.0 };
            self.mag2_work[k] = clean_p;
            let weight = if k == 0 || k == SPECTRAL_NUM_BINS - 1 {
                1.0
            } else {
                2.0
            };
            frame_power += clean_p * weight;
        }

        // 4. Optional 2-second calibration accumulator with speech-outlier rejection.
        if self.cal_active {
            self.update_calibration(frame_power);
        }

        // 5. Living continuous Minimum-Statistics + SPP noise PSD estimation.
        self.update_noise_psd(prev_vad_prob);

        // Compute broadband estimated noise floor in dBFS.
        let mut noise_power_sum = 0.0_f32;
        for k in 0..SPECTRAL_NUM_BINS {
            let weight = if k == 0 || k == SPECTRAL_NUM_BINS - 1 {
                1.0
            } else {
                2.0
            };
            noise_power_sum += self.noise_psd[k] * weight;
        }
        self.last_noise_floor_db = linear_to_db(noise_power_sum.max(0.0).sqrt());

        // 6. Compute Ephraim-Malah Decision-Directed Wiener/MMSE-LSA gains.
        let mut in_energy = 0.0_f64;
        let mut out_energy = 0.0_f64;

        if strength <= 1e-4 {
            // Exact pass-through (maintains 10 ms STFT alignment with zero color).
            self.gain_smooth.fill(1.0);
            self.prev_gain.fill(1.0);
            for k in 0..SPECTRAL_NUM_BINS {
                self.prev_clean_psd[k] = self.mag2_work[k];
            }
        } else {
            // Over-subtraction beta and musical floor scale smoothly with strength.
            // Speech-band protection: slightly gentler in primary formants (150-3400 Hz),
            // stronger in upper hiss band (> 4500 Hz) where preamp hiss dominates.
            let base_beta = 0.80 + 2.40 * strength; // 0.80 .. 3.20
            let min_gain_db = -14.0 - 30.0 * strength; // -14 dB .. -44 dB
            let min_gain = db_to_linear(min_gain_db).clamp(0.004, 1.0);
            let alpha_dd = 0.96_f32;
            let strong_speech_vad = prev_vad_prob > 0.65;

            for k in 0..SPECTRAL_NUM_BINS {
                let y2 = self.mag2_work[k];
                let n2 = self.noise_psd[k].max(MIN_PSD);

                // Frequency-aware over-subtraction: bin k = k * 50 Hz.
                // Above 4 kHz (k >= 80), ramp suppression to wipe harsh preamp hiss
                // even while the user is actively speaking.
                let hf_boost = if k >= 120 {
                    1.45
                } else if k >= 80 {
                    1.20
                } else {
                    1.0
                };
                let beta = base_beta * hf_boost;

                let gamma = (y2 / n2).clamp(0.0, 2000.0);
                let xi_prev = (self.prev_clean_psd[k] / n2).clamp(0.0, 2000.0);
                let xi = (alpha_dd * xi_prev + (1.0 - alpha_dd) * (gamma - 1.0).max(0.0))
                    .max(1e-5);

                // Wiener / MMSE-inspired gain with speech-presence probability weighting.
                let wiener = xi / (xi + beta);
                let spp = (xi / (xi + 0.5 * beta)).clamp(0.0, 1.0);
                let mut raw_gain = (wiener * (0.22 + 0.78 * spp)).clamp(min_gain, 1.0);

                // Perceptual vocal-harmonic preservation: when speech is active and a
                // fundamental/formant bin (100 Hz – 3.5 kHz) has clear SNR, lift gain
                // slightly toward unity so voice stays lush and natural.
                if strong_speech_vad && (2..=70).contains(&k) && xi > 2.5 {
                    let lift = ((xi - 2.5) / 6.0).clamp(0.0, 1.0);
                    raw_gain = raw_gain + (1.0 - raw_gain) * 0.35 * lift;
                }

                self.gain_work[k] = raw_gain;
            }

            // 3-bin frequency smoothing eliminates isolated musical-noise chirps.
            self.gain_smooth[0] = self.gain_work[0];
            self.gain_smooth[SPECTRAL_NUM_BINS - 1] = self.gain_work[SPECTRAL_NUM_BINS - 1];
            for k in 1..(SPECTRAL_NUM_BINS - 1) {
                self.gain_smooth[k] =
                    0.20 * self.gain_work[k - 1] + 0.60 * self.gain_work[k] + 0.20 * self.gain_work[k + 1];
            }

            // Asymmetric temporal smoothing: fast opening for consonant transients,
            // smooth closing to suppress flutter.
            for k in 0..SPECTRAL_NUM_BINS {
                let target = self.gain_smooth[k].clamp(min_gain, 1.0);
                let prev = self.prev_gain[k];
                let g = if target > prev {
                    prev + (target - prev) * 0.82
                } else {
                    prev + (target - prev) * 0.55
                }
                .clamp(min_gain, 1.0);

                self.prev_gain[k] = g;
                self.prev_clean_psd[k] = g * g * self.mag2_work[k];

                let c = self.fft_freq[k];
                self.fft_freq[k] = Complex32::new(c.re * g, c.im * g);

                let w = if k == 0 || k == SPECTRAL_NUM_BINS - 1 {
                    1.0_f64
                } else {
                    2.0_f64
                };
                in_energy += self.mag2_work[k] as f64 * w;
                out_energy += (g * g * self.mag2_work[k]) as f64 * w;
            }
        }

        // Enforce purely real DC & Nyquist bins required by realfft c2r.
        self.fft_freq[0].im = 0.0;
        self.fft_freq[SPECTRAL_NUM_BINS - 1].im = 0.0;

        // 7. Inverse FFT + COLA overlap-add synthesis.
        if self
            .c2r
            .process_with_scratch(&mut self.fft_freq, &mut self.fft_time, &mut self.inv_scratch)
            .is_err()
        {
            return self.current_info(0.0);
        }

        let inv_fft_len = 1.0 / (SPECTRAL_FFT_SIZE as f32);
        for i in 0..SPECTRAL_HOP_SIZE {
            let y0 = self.fft_time[i] * inv_fft_len * self.window[i];
            let y1 = self.fft_time[SPECTRAL_HOP_SIZE + i]
                * inv_fft_len
                * self.window[SPECTRAL_HOP_SIZE + i];
            let out = self.ola_tail[i] + y0;
            frame[i] = if out.is_finite() { out } else { 0.0 };
            self.ola_tail[i] = if y1.is_finite() { y1 } else { 0.0 };
        }

        let reduction_db = if in_energy > 1e-12 {
            let in_rms = in_energy.sqrt() as f32;
            let out_rms = out_energy.max(1e-18).sqrt() as f32;
            (linear_to_db(in_rms) - linear_to_db(out_rms)).max(0.0)
        } else {
            0.0
        };

        self.current_info(reduction_db)
    }

    fn update_calibration(&mut self, frame_power: f32) {
        self.cal_frames_elapsed += 1;

        // Track minimum broadband energy (ignoring near-digital-zero startup frames).
        if frame_power > 1e-10 {
            if frame_power < self.cal_min_frame_energy {
                self.cal_min_frame_energy = frame_power;
            }
            if self.cal_recent_quiet_energy == f32::MAX {
                self.cal_recent_quiet_energy = frame_power;
            } else if frame_power < self.cal_recent_quiet_energy * 2.5 {
                self.cal_recent_quiet_energy =
                    0.90 * self.cal_recent_quiet_energy + 0.10 * frame_power;
            }
        }

        // Outlier rejection: accept frames within +6 dB (4x power) of quiet baseline.
        // Always accept first 5 frames so calibration can bootstrap even on steady noise.
        let ref_energy = self.cal_recent_quiet_energy.min(self.cal_min_frame_energy * 2.0);
        let is_outlier = self.cal_frames_elapsed > 5
            && ref_energy < f32::MAX * 0.5
            && frame_power > ref_energy * 4.0;

        if !is_outlier {
            for k in 0..SPECTRAL_NUM_BINS {
                self.cal_psd_acc[k] += self.mag2_work[k] as f64;
            }
            self.cal_accepted_frames += 1;
        }

        if self.cal_frames_elapsed >= CALIBRATION_FRAMES {
            self.cal_active = false;
            if self.cal_accepted_frames >= 10 {
                let inv_n = 1.0 / (self.cal_accepted_frames as f64);
                for k in 0..SPECTRAL_NUM_BINS {
                    // Bias correction (1.12x) accounts for variance of stationary noise bins.
                    let avg = ((self.cal_psd_acc[k] * inv_n) as f32 * 1.12).max(MIN_PSD);
                    self.calibrated_psd[k] = avg;
                    self.noise_psd[k] = avg;
                    self.smooth_psd[k] = avg;
                    for sub in &mut self.min_subbufs {
                        sub[k] = avg;
                    }
                }
                self.cal_calibrated = true;
            }
        }
    }

    fn update_noise_psd(&mut self, prev_vad_prob: f32) {
        self.frames_seen += 1;

        // 0. Temporally smoothed periodogram (Rainer Martin Minimum-Statistics prerequisite).
        //    Raw single-frame periodograms are exponentially distributed, so their minimum
        //    over 1.6 s collapses ~22 dB below the true mean. Smoothing with alpha=0.80 first
        //    keeps the sliding minimum tight and accurate within ±1.5 dB of true noise PSD!
        if self.frames_seen == 1 {
            for k in 0..SPECTRAL_NUM_BINS {
                let p = self.mag2_work[k].max(MIN_PSD);
                self.smooth_psd[k] = p;
            }
        } else {
            for k in 0..SPECTRAL_NUM_BINS {
                let p = self.mag2_work[k].max(MIN_PSD);
                self.smooth_psd[k] = (0.80 * self.smooth_psd[k] + 0.20 * p).max(MIN_PSD);
            }
        }

        // 1. Rapid initial bootstrap (first 15 frames = 150 ms) using running quiet average.
        if self.frames_seen <= 15 && !self.cal_calibrated {
            let alpha = 1.0 / (self.frames_seen as f32);
            for k in 0..SPECTRAL_NUM_BINS {
                let p = self.mag2_work[k].max(MIN_PSD);
                let sp = self.smooth_psd[k];
                if self.frames_seen == 1 {
                    self.noise_psd[k] = p;
                } else if p < self.noise_psd[k] * 8.0 {
                    self.noise_psd[k] = (1.0 - alpha) * self.noise_psd[k] + alpha * p;
                }
                self.min_subbufs[self.min_subbuf_idx][k] =
                    self.min_subbufs[self.min_subbuf_idx][k].min(sp);
            }
            return;
        }

        // 2. Update rotating minimum-statistics sub-buffer (8 × 200 ms = 1.6 s horizon)
        //    using the temporally smoothed periodogram `smooth_psd[k]`.
        let sub_idx = self.min_subbuf_idx;
        for k in 0..SPECTRAL_NUM_BINS {
            let sp = self.smooth_psd[k];
            if sp < self.min_subbufs[sub_idx][k] {
                self.min_subbufs[sub_idx][k] = sp;
            }
        }
        self.min_subbuf_frame += 1;
        if self.min_subbuf_frame >= MIN_SUBBUF_FRAMES {
            self.min_subbuf_frame = 0;
            self.min_subbuf_idx = (self.min_subbuf_idx + 1) % MIN_SUBBUF_COUNT;
            self.min_subbufs[self.min_subbuf_idx].fill(f32::MAX);
        }

        // 3. Per-bin Speech-Presence Probability (SPP) gated noise update + min-stats floor.
        let speech_likely = prev_vad_prob > 0.35;

        for k in 0..SPECTRAL_NUM_BINS {
            let p = self.mag2_work[k].max(MIN_PSD);
            let sp = self.smooth_psd[k];
            let mut n = self.noise_psd[k].max(MIN_PSD);

            // Find sliding minimum of smoothed PSD across populated sub-windows.
            let mut min_sp = f32::MAX;
            for sub in &self.min_subbufs {
                if sub[k] < min_sp {
                    min_sp = sub[k];
                }
            }
            // Martin bias compensation (~1.72 for alpha=0.80 over 1.6 s window).
            let min_stat_est = if min_sp < f32::MAX * 0.5 {
                (min_sp * 1.72).max(MIN_PSD)
            } else {
                n
            };

            let ratio = p / n;

            if sp < n {
                // Noise floor dropped (e.g., fan turned off): adapt downward smoothly.
                let target = if self.cal_calibrated {
                    sp.max(self.calibrated_psd[k] * 0.50)
                } else {
                    sp
                };
                n = 0.94 * n + 0.06 * target;
            } else if !speech_likely && ratio < 2.8 {
                // Quiet / noise-only frame: refine noise PSD gently.
                let alpha = if self.cal_calibrated { 0.992 } else { 0.965 };
                n = alpha * n + (1.0 - alpha) * p;
            }

            // Living adaptation to sudden new steady noise (e.g., AC / fan turns on mid-call):
            // Once the 1.6 s sliding minimum of smoothed PSD exceeds our old noise floor,
            // track cleanly upward so ClearMic adapts automatically without touching any slider!
            if min_stat_est > n * 1.10 {
                let pull = if self.cal_calibrated { 0.05 } else { 0.14 };
                n = (1.0 - pull) * n + pull * min_stat_est;
            }

            self.noise_psd[k] = n.max(MIN_PSD);
        }
    }

    #[inline]
    fn current_info(&self, reduction_db: f32) -> SpectralFrameInfo {
        SpectralFrameInfo {
            reduction_db,
            noise_floor_db: self.last_noise_floor_db,
            calibration_active: self.cal_active,
            calibration_progress: self.calibration_progress(),
            calibrated: self.cal_calibrated,
        }
    }
}

impl Default for SpectralDenoiser {
    fn default() -> Self {
        Self::new()
    }
}
