//! Pure Rust real-time DSP chain for ClearMic.
//!
//! Processing order (at 48 kHz, 480-sample / 10 ms frames):
//! 1. Input gain (and non-finite sanitization) + input level measurement
//! 2. 80 Hz 2nd-order Butterworth high-pass filter
//! 3. Optional RNNoise denoiser (`nnnoiseless`) with sample-exact phase-aligned wet/dry mix
//!    (bypassed completely in `Light` preset for 100% natural voice)
//! 4. Smooth musical downward expander (28 ms RMS follower, 8 dB soft knee)
//! 5. Soft limiter / safety clip (`<= 0 dBFS`)
//! 6. Output level & noise-reduction activity measurement

pub mod atk_expander;
pub mod biquad;
pub mod denoiser;
pub mod expander;
pub mod limiter;

pub use atk_expander::{AtkExpander, AtkExpanderParams};
pub use biquad::BiquadHpf;
pub use denoiser::{Denoiser, DenoiserFrameInfo, RNNOISE_DELAY_SAMPLES, RNNOISE_FRAME_SIZE};
pub use expander::DownwardExpander;
pub use limiter::SoftLimiter;

use serde::{Deserialize, Serialize};

/// Internal DSP sample rate required by RNNoise.
pub const DSP_SAMPLE_RATE: u32 = 48_000;

/// High-pass cutoff frequency to remove desk thumps and sub-rumble.
pub const HPF_CUTOFF_HZ: f32 = 80.0;

fn default_rnnoise_enabled() -> bool {
    true
}

fn default_atk_before_rnnoise() -> bool {
    true
}

/// Selects between the single smooth musical expander and dual AudioTK expanders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExpanderMode {
    #[default]
    Standard,
    AtkDual,
}

/// Converts a linear magnitude to decibels full-scale, clamped to `[-96.0, 0.0]`.
#[inline]
pub fn linear_to_db(linear: f32) -> f32 {
    if !linear.is_finite() || linear <= 1.584_893_2e-5 {
        return -96.0;
    }
    (20.0 * linear.log10()).clamp(-96.0, 0.0)
}

/// Converts a decibel value to a linear gain multiplier.
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() {
        return 1.0;
    }
    10.0_f32.powf(db * 0.05)
}

/// User-facing voice-cleaning presets tuned for natural, non-robotic speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// Zero neural vocoding: 80 Hz HPF + smooth musical downward expander only.
    Light,
    /// Default: phase-aligned RNNoise (90% wet / 10% matched dry) + smooth expander.
    #[default]
    Balanced,
    /// Heavy noise: 100% wet RNNoise (no VAD wet/dry pumping) + firmer expander.
    Strong,
    /// Dual AudioTK ATKExpander stages feeding RNNoise (100% wet), matching Equalizer APO.
    Atk,
    Custom,
}

impl Preset {
    /// Returns the DSP parameters corresponding to this preset.
    ///
    /// For `Custom`, returns the `Balanced` baseline.
    pub fn params(self) -> DspParams {
        match self {
            Preset::Light => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: false,
                input_gain_db: 0.0,
                rnnoise_strength: 0.0,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -46.0,
                expander_ratio: 2.5,
                expander_attack_ms: 8.0,
                expander_release_ms: 180.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: true,
                atk_stage1: AtkExpanderParams::stage1_default(),
                atk_stage2: AtkExpanderParams::stage2_default(),
            },
            Preset::Balanced | Preset::Custom => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 0.90,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -42.0,
                expander_ratio: 4.0,
                expander_attack_ms: 8.0,
                expander_release_ms: 135.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: true,
                atk_stage1: AtkExpanderParams::stage1_default(),
                atk_stage2: AtkExpanderParams::stage2_default(),
            },
            Preset::Strong => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 1.00,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -40.0,
                expander_ratio: 4.5,
                expander_attack_ms: 8.0,
                expander_release_ms: 130.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: true,
                atk_stage1: AtkExpanderParams::stage1_default(),
                atk_stage2: AtkExpanderParams::stage2_default(),
            },
            Preset::Atk => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 1.00,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -42.0,
                expander_ratio: 4.0,
                expander_attack_ms: 8.0,
                expander_release_ms: 135.0,
                expander_mode: ExpanderMode::AtkDual,
                atk_before_rnnoise: true,
                atk_stage1: AtkExpanderParams::stage1_default(),
                atk_stage2: AtkExpanderParams::stage2_default(),
            },
        }
    }
}

/// Live parameters for the DSP chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DspParams {
    pub clean_voice_enabled: bool,
    #[serde(default = "default_rnnoise_enabled")]
    pub rnnoise_enabled: bool,
    pub input_gain_db: f32,
    pub rnnoise_strength: f32,
    pub vad_threshold: f32,
    pub vad_grace_ms: f32,
    pub expander_threshold_db: f32,
    pub expander_ratio: f32,
    pub expander_attack_ms: f32,
    pub expander_release_ms: f32,
    #[serde(default)]
    pub expander_mode: ExpanderMode,
    #[serde(default = "default_atk_before_rnnoise")]
    pub atk_before_rnnoise: bool,
    #[serde(default = "AtkExpanderParams::stage1_default")]
    pub atk_stage1: AtkExpanderParams,
    #[serde(default = "AtkExpanderParams::stage2_default")]
    pub atk_stage2: AtkExpanderParams,
}

impl Default for DspParams {
    fn default() -> Self {
        Preset::Balanced.params()
    }
}

/// Per-frame telemetry produced by [`DspChain::process_frame_480`].
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct MeterFrame {
    pub input_db: f32,
    pub output_db: f32,
    pub noise_reduction_db: f32,
    pub vad_prob: f32,
}

/// Complete real-time voice-cleaning DSP chain operating at 48 kHz.
pub struct DspChain {
    hpf: BiquadHpf,
    denoiser: Denoiser,
    expander: DownwardExpander,
    atk_stage1: AtkExpander,
    atk_stage2: AtkExpander,
    was_rnnoise_active: bool,
    was_atk_mode: bool,
}

impl DspChain {
    /// Creates a new DSP chain initialized for 48 kHz mono audio.
    pub fn new() -> Self {
        let fs = DSP_SAMPLE_RATE as f32;
        Self {
            hpf: BiquadHpf::new(HPF_CUTOFF_HZ, fs),
            denoiser: Denoiser::new(),
            expander: DownwardExpander::new(fs),
            atk_stage1: AtkExpander::new(fs),
            atk_stage2: AtkExpander::new(fs),
            was_rnnoise_active: false,
            was_atk_mode: false,
        }
    }

    /// Resets all filter, RNNoise, and expander state.
    pub fn reset(&mut self) {
        self.hpf.reset();
        self.denoiser.reset();
        self.expander.reset();
        self.atk_stage1.reset();
        self.atk_stage2.reset();
        self.was_rnnoise_active = false;
        self.was_atk_mode = false;
    }

    /// Processes a single 480-sample (10 ms @ 48 kHz) mono frame in place.
    ///
    /// Executes zero heap allocations, zero locks, and zero logging.
    pub fn process_frame_480(
        &mut self,
        samples: &mut [f32; RNNOISE_FRAME_SIZE],
        params: &DspParams,
    ) -> MeterFrame {
        let input_gain = db_to_linear(params.input_gain_db.clamp(-24.0, 24.0));

        // 1. Input gain + non-finite sanitization + input RMS measurement.
        let mut in_sq_sum = 0.0_f64;
        for s in samples.iter_mut() {
            let clean = if s.is_finite() { *s * input_gain } else { 0.0 };
            let finite = if clean.is_finite() { clean } else { 0.0 };
            *s = finite;
            in_sq_sum += (finite as f64) * (finite as f64);
        }
        let in_rms = (in_sq_sum / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        let input_db = linear_to_db(in_rms);

        let mut noise_reduction_db = 0.0_f32;
        let mut vad_prob = 0.0_f32;

        if params.clean_voice_enabled {
            // 2. When transitioning from Light (RNNoise bypassed) back to RNNoise,
            //    clear both the 80 Hz HPF ring-out and RNNoise overlap-add buffers
            //    (zero heap allocations) so no stale audio or filter tail leaks out.
            let rnnoise_active = params.rnnoise_enabled && params.rnnoise_strength > 1e-4;
            let entering_rnnoise = rnnoise_active && !self.was_rnnoise_active;
            if entering_rnnoise {
                self.hpf.reset();
                self.denoiser.flush_silence();
                self.was_rnnoise_active = true;
            }

            // 3. 80 Hz 2nd-order Butterworth high-pass filter.
            self.hpf.process_block(samples);

            // 4. Optional dual ATKExpander + RNNoise OR standard RNNoise -> DownwardExpander.
            match params.expander_mode {
                ExpanderMode::AtkDual => {
                    if !self.was_atk_mode {
                        self.atk_stage1.reset();
                        self.atk_stage2.reset();
                        self.was_atk_mode = true;
                    }

                    let mut atk_gr_db = 0.0_f32;
                    let mut rnn_nr_db = 0.0_f32;

                    if params.atk_before_rnnoise {
                        // Equalizer APO default: 80 Hz HPF -> ATK 1 -> ATK 2 -> RNNoise
                        atk_gr_db += self.atk_stage1.process_block(samples, &params.atk_stage1);
                        atk_gr_db += self.atk_stage2.process_block(samples, &params.atk_stage2);
                        if rnnoise_active {
                            let info = self.denoiser.process_frame(samples, params.rnnoise_strength);
                            if entering_rnnoise {
                                for (i, s) in samples.iter_mut().take(48).enumerate() {
                                    *s *= (i as f32 + 1.0) / 48.0;
                                }
                            }
                            vad_prob = info.vad_prob;
                            rnn_nr_db = info.reduction_db;
                        } else {
                            self.was_rnnoise_active = false;
                            vad_prob = if input_db > params.atk_stage2.threshold_db {
                                0.85
                            } else {
                                0.0
                            };
                        }
                    } else {
                        // Alternate order: 80 Hz HPF -> RNNoise -> ATK 1 -> ATK 2
                        if rnnoise_active {
                            let info = self.denoiser.process_frame(samples, params.rnnoise_strength);
                            if entering_rnnoise {
                                for (i, s) in samples.iter_mut().take(48).enumerate() {
                                    *s *= (i as f32 + 1.0) / 48.0;
                                }
                            }
                            vad_prob = info.vad_prob;
                            rnn_nr_db = info.reduction_db;
                        } else {
                            self.was_rnnoise_active = false;
                            vad_prob = if input_db > params.atk_stage2.threshold_db {
                                0.85
                            } else {
                                0.0
                            };
                        }
                        atk_gr_db += self.atk_stage1.process_block(samples, &params.atk_stage1);
                        atk_gr_db += self.atk_stage2.process_block(samples, &params.atk_stage2);
                    }

                    noise_reduction_db = (rnn_nr_db + atk_gr_db).clamp(0.0, 60.0);
                }
                ExpanderMode::Standard => {
                    self.was_atk_mode = false;
                    let rnn_nr_db = if rnnoise_active {
                        let info = self.denoiser.process_frame(samples, params.rnnoise_strength);
                        if entering_rnnoise {
                            // Gentle 1 ms fade-in avoids any click on transition.
                            for (i, s) in samples.iter_mut().take(48).enumerate() {
                                *s *= (i as f32 + 1.0) / 48.0;
                            }
                        }
                        vad_prob = info.vad_prob;
                        info.reduction_db
                    } else {
                        self.was_rnnoise_active = false;
                        vad_prob = if input_db > params.expander_threshold_db {
                            0.85
                        } else {
                            0.0
                        };
                        0.0
                    };

                    // Smooth musical downward expander to attenuate residual noise floor.
                    let exp_gr_db = self.expander.process_block(
                        samples,
                        params.expander_threshold_db,
                        params.expander_ratio,
                        params.expander_attack_ms,
                        params.expander_release_ms,
                    );
                    noise_reduction_db = (rnn_nr_db + exp_gr_db).max(0.0);
                }
            }
        } else {
            self.was_rnnoise_active = false;
            self.was_atk_mode = false;
        }

        // 5. Soft limiter / safety clip always active to guarantee <= 0 dBFS.
        SoftLimiter::process_block(samples);

        // 6. Output RMS measurement.
        let mut out_sq_sum = 0.0_f64;
        for &s in samples.iter() {
            out_sq_sum += (s as f64) * (s as f64);
        }
        let out_rms = (out_sq_sum / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        let output_db = linear_to_db(out_rms);

        MeterFrame {
            input_db,
            output_db,
            noise_reduction_db,
            vad_prob,
        }
    }
}

impl Default for DspChain {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnnoiseless::DenoiseState;
    use std::f32::consts::PI;

    /// Deterministic xorshift32 PRNG producing white noise in `[-1.0, 1.0]`.
    struct XorShift32(u32);

    impl XorShift32 {
        fn new(seed: u32) -> Self {
            Self(seed.max(1))
        }

        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            (x as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    fn max_abs(samples: &[f32]) -> f32 {
        samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max)
    }

    fn sine_wave(freq_hz: f32, amp: f32, len: usize) -> Vec<f32> {
        let fs = DSP_SAMPLE_RATE as f32;
        (0..len)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / fs).sin() * amp)
            .collect()
    }

    fn goertzel_mag(samples: &[f32], freq_hz: f32) -> f32 {
        let n = samples.len();
        if n == 0 {
            return 0.0;
        }
        let w = 2.0 * std::f64::consts::PI * (freq_hz as f64) / (DSP_SAMPLE_RATE as f64);
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &x in samples {
            let s0 = (x as f64) + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
        (power.sqrt() * 2.0 / n as f64) as f32
    }

    /// Synthesizes a speech-like modulated harmonic proxy in the vocal band.
    fn speech_proxy(len: usize, amp: f32) -> Vec<f32> {
        let fs = DSP_SAMPLE_RATE as f32;
        let mut phase = 0.0_f32;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let t = i as f32 / fs;
            let f0 = 155.0 + 35.0 * (2.0 * PI * 2.3 * t).sin();
            phase += 2.0 * PI * f0 / fs;
            let syllabic = 0.65 + 0.35 * (2.0 * PI * 3.8 * t).sin().abs();
            let raw = 0.45 * phase.sin()
                + 0.35 * (2.0 * phase).sin()
                + 0.25 * (3.0 * phase).sin()
                + 0.18 * (4.0 * phase).sin()
                + 0.10 * (6.0 * phase).sin()
                + 0.06 * (8.0 * phase).sin();
            out.push(raw * syllabic * amp);
        }
        out
    }

    #[test]
    fn hpf_attenuates_low_rumble_and_preserves_speech() {
        let fs = DSP_SAMPLE_RATE as f32;
        let len = 48_000;
        let settle = 24_000;

        let mut low = sine_wave(30.0, 0.5, len);
        let low_in_rms = rms(&low[settle..]);
        let mut hpf_low = BiquadHpf::new(HPF_CUTOFF_HZ, fs);
        hpf_low.process_block(&mut low);
        let low_out_rms = rms(&low[settle..]);
        let low_atten_db = 20.0 * (low_in_rms / low_out_rms).log10();

        assert!(
            low_atten_db > 15.0,
            "Expected > 15 dB attenuation at 30 Hz, got {low_atten_db:.2} dB"
        );

        let mut mid = sine_wave(1000.0, 0.5, len);
        let mid_in_rms = rms(&mid[settle..]);
        let mut hpf_mid = BiquadHpf::new(HPF_CUTOFF_HZ, fs);
        hpf_mid.process_block(&mut mid);
        let mid_out_rms = rms(&mid[settle..]);
        let mid_diff_db = 20.0 * (mid_out_rms / mid_in_rms).log10();

        assert!(
            mid_diff_db.abs() < 0.5,
            "Expected 1 kHz preserved within ±0.5 dB, got {mid_diff_db:+.3} dB"
        );

        println!(
            "[HPF] 30 Hz attenuation: {low_atten_db:.2} dB | 1 kHz delta: {mid_diff_db:+.4} dB"
        );
    }

    #[test]
    fn denoiser_phase_alignment_zero_comb_filtering() {
        // 1. Verify raw nnnoiseless framing delay via cross-correlation using an
        //    aperiodic broadband linear-chirp burst (200 Hz -> 3500 Hz) so there
        //    is no periodic aliasing (a pure 1 kHz + 2.5 kHz signal repeats every
        //    96 samples at 48 kHz, which previously caused false peaks at 480±96).
        let total_frames = 40;
        let total_len = total_frames * RNNOISE_FRAME_SIZE;
        let mut input = vec![0.0_f32; total_len];
        let fs = DSP_SAMPLE_RATE as f32;
        let burst_start = 10 * RNNOISE_FRAME_SIZE;
        let burst_end = 22 * RNNOISE_FRAME_SIZE;
        let burst_len = (burst_end - burst_start) as f32;
        let mut phase = 0.0_f64;
        for (k, slot) in input[burst_start..burst_end].iter_mut().enumerate() {
            let u = k as f32 / burst_len;
            // Smooth Hann envelope so RNNoise sees a clean transient-free speech-band sweep.
            let env = 0.5 * (1.0 - (2.0 * PI * u).cos());
            let freq = 200.0 + 3_300.0 * u;
            phase += 2.0 * std::f64::consts::PI * (freq as f64) / (fs as f64);
            *slot = 0.35 * env * (phase.sin() as f32);
        }

        // Run matched dry biquad + raw RNNoise state.
        let mut dry_hp = vec![0.0_f32; total_len];
        let mut mem = [0.0_f64; 2];
        for (i, &x) in input.iter().enumerate() {
            let x64 = x as f64;
            let y64 = x64 + mem[0];
            mem[0] = mem[1] + (-2.0 * x64 + 1.99599 * y64);
            mem[1] = x64 - 0.99600 * y64;
            dry_hp[i] = y64 as f32;
        }

        let mut state = DenoiseState::new();
        let mut wet_raw = vec![0.0_f32; total_len];
        let mut in_sc = [0.0_f32; RNNOISE_FRAME_SIZE];
        let mut out_sc = [0.0_f32; RNNOISE_FRAME_SIZE];
        for f in 0..total_frames {
            let start = f * RNNOISE_FRAME_SIZE;
            for i in 0..RNNOISE_FRAME_SIZE {
                in_sc[i] = input[start + i] * 32_768.0;
            }
            let _ = state.process_frame(&mut out_sc, &in_sc);
            for i in 0..RNNOISE_FRAME_SIZE {
                wet_raw[start + i] = out_sc[i] / 32_768.0;
            }
        }

        let mut best_lag = 0usize;
        let mut best_corr = f64::NEG_INFINITY;
        let search_len = burst_end - burst_start;
        for lag in 0..=960 {
            let mut corr = 0.0_f64;
            for i in 0..search_len {
                corr += (dry_hp[burst_start + i] as f64) * (wet_raw[burst_start + i + lag] as f64);
            }
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }

        assert!(
            best_lag.abs_diff(RNNOISE_DELAY_SAMPLES) <= 1,
            "Expected RNNoise delay ~{RNNOISE_DELAY_SAMPLES} samples, measured {best_lag}"
        );

        // 2. Verify 50/50 wet/dry blend has NO comb-filter notches across 500 Hz, 1 kHz, and 2.5 kHz.
        let steady_frames = 80;
        let steady_len = steady_frames * RNNOISE_FRAME_SIZE;
        let mut tone = Vec::with_capacity(steady_len);
        for i in 0..steady_len {
            let t = i as f32 / fs;
            tone.push(
                0.20 * (2.0 * PI * 500.0 * t).sin()
                    + 0.20 * (2.0 * PI * 1000.0 * t).sin()
                    + 0.20 * (2.0 * PI * 2500.0 * t).sin(),
            );
        }

        let run_mix = |strength: f32| -> Vec<f32> {
            let mut d = Denoiser::new();
            let mut out = Vec::with_capacity(steady_len);
            for f in 0..steady_frames {
                let mut fr = [0.0_f32; RNNOISE_FRAME_SIZE];
                fr.copy_from_slice(&tone[f * RNNOISE_FRAME_SIZE..(f + 1) * RNNOISE_FRAME_SIZE]);
                let _ = d.process_frame(&mut fr, strength);
                out.extend_from_slice(&fr);
            }
            out
        };

        let out_dry = run_mix(0.0);
        let out_half = run_mix(0.5);
        let out_wet = run_mix(1.0);

        let win = (30 * RNNOISE_FRAME_SIZE)..(75 * RNNOISE_FRAME_SIZE);
        for &freq in &[500.0_f32, 1000.0, 2500.0] {
            let expected = 0.5 * goertzel_mag(&out_dry[win.clone()], freq)
                + 0.5 * goertzel_mag(&out_wet[win.clone()], freq);
            let actual = goertzel_mag(&out_half[win.clone()], freq);
            let diff_db = 20.0 * (actual / expected.max(1e-7)).log10();
            assert!(
                diff_db.abs() < 1.5,
                "Comb-filter notch detected at {freq} Hz: {diff_db:+.2} dB"
            );
        }

        let expected_rms = 0.5 * rms(&out_dry[win.clone()]) + 0.5 * rms(&out_wet[win.clone()]);
        let actual_rms = rms(&out_half[win]);
        let diff_rms_db = 20.0 * (actual_rms / expected_rms.max(1e-7)).log10();
        assert!(
            diff_rms_db.abs() < 1.5,
            "50/50 wet/dry RMS mismatch: {diff_rms_db:+.2} dB"
        );

        println!(
            "[PhaseAlign] lag={best_lag} samples | RMS={diff_rms_db:+.3} dB"
        );
    }

    #[test]
    fn rnnoise_reduces_white_noise_and_preserves_speech_signal() {
        let mut rng = XorShift32::new(0xC1EA_41C1);

        // 1a. Speech-calibrated broadband white noise suppression.
        let mut denoiser = Denoiser::new();
        let warmup_frames = 40;
        let warmup_speech = speech_proxy(warmup_frames * RNNOISE_FRAME_SIZE, 0.35);
        for f in 0..warmup_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            let start = f * RNNOISE_FRAME_SIZE;
            for i in 0..RNNOISE_FRAME_SIZE {
                frame[i] = warmup_speech[start + i] + rng.next_f32() * 0.05;
            }
            let _ = denoiser.process_frame(&mut frame, 1.0);
        }

        let noise_frames = 100;
        let mut in_buf = Vec::with_capacity(noise_frames * RNNOISE_FRAME_SIZE);
        let mut out_buf = Vec::with_capacity(noise_frames * RNNOISE_FRAME_SIZE);
        for _ in 0..noise_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                *s = rng.next_f32() * 0.05;
            }
            in_buf.extend_from_slice(&frame);
            let _ = denoiser.process_frame(&mut frame, 1.0);
            out_buf.extend_from_slice(&frame);
        }

        let skip = 20 * RNNOISE_FRAME_SIZE;
        let noise_atten_db =
            20.0 * (rms(&in_buf[skip..]) / rms(&out_buf[skip..]).max(1e-7)).log10();
        assert!(
            noise_atten_db > 15.0,
            "Expected > 15 dB speech-calibrated white noise reduction, got {noise_atten_db:.2} dB"
        );

        // 1b. Cold-start fan-like (low-passed) steady hiss suppression.
        let mut fan_denoiser = Denoiser::new();
        let mut fan_rng = XorShift32::new(0xC1EA_41C1);
        let mut lp = 0.0_f32;
        let mut fan_in = Vec::with_capacity(150 * RNNOISE_FRAME_SIZE);
        let mut fan_out = Vec::with_capacity(150 * RNNOISE_FRAME_SIZE);
        for _ in 0..150 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                let w = fan_rng.next_f32() * 0.08;
                lp = lp * 0.75 + w * 0.25;
                *s = lp;
            }
            fan_in.extend_from_slice(&frame);
            let _ = fan_denoiser.process_frame(&mut frame, 1.0);
            fan_out.extend_from_slice(&frame);
        }
        let fan_skip = 30 * RNNOISE_FRAME_SIZE;
        let fan_atten_db =
            20.0 * (rms(&fan_in[fan_skip..]) / rms(&fan_out[fan_skip..]).max(1e-7)).log10();
        assert!(
            fan_atten_db > 20.0,
            "Expected > 20 dB fan hiss reduction, got {fan_atten_db:.2} dB"
        );

        // 2. Balanced (90% phase-aligned wet) speech preservation.
        let mut denoiser_sp = Denoiser::new();
        let voice_len = 80 * RNNOISE_FRAME_SIZE;
        let voice = speech_proxy(voice_len, 0.35);
        let mut voice_in = Vec::with_capacity(voice_len);
        let mut voice_out = Vec::with_capacity(voice_len);
        for f in 0..80 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            let start = f * RNNOISE_FRAME_SIZE;
            for i in 0..RNNOISE_FRAME_SIZE {
                frame[i] = voice[start + i] + rng.next_f32() * 0.015;
            }
            voice_in.extend_from_slice(&frame);
            let _ = denoiser_sp.process_frame(&mut frame, 0.90);
            voice_out.extend_from_slice(&frame);
        }

        let sp_in_rms = rms(&voice_in[20 * RNNOISE_FRAME_SIZE..]);
        let sp_out_rms = rms(&voice_out[20 * RNNOISE_FRAME_SIZE..]);
        let sp_delta_db = 20.0 * (sp_out_rms / sp_in_rms.max(1e-7)).log10();

        assert!(
            sp_out_rms > sp_in_rms * 0.55,
            "Expected speech preserved (>55% RMS), got in={sp_in_rms:.4}, out={sp_out_rms:.4} ({sp_delta_db:+.2} dB)"
        );

        println!(
            "[RNNoise] White noise atten: {noise_atten_db:.2} dB | Fan hiss atten: {fan_atten_db:.2} dB | Speech delta: {sp_delta_db:+.2} dB"
        );
    }

    #[test]
    fn light_preset_bypasses_rnnoise_cleanly_without_stale_bursts() {
        let mut chain = DspChain::new();
        let balanced = Preset::Balanced.params();
        let light = Preset::Light.params();
        assert!(!light.rnnoise_enabled);

        // 1. Prime Balanced with loud speech.
        let speech = speech_proxy(30 * RNNOISE_FRAME_SIZE, 0.45);
        for f in 0..30 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            frame.copy_from_slice(&speech[f * RNNOISE_FRAME_SIZE..(f + 1) * RNNOISE_FRAME_SIZE]);
            let _ = chain.process_frame_480(&mut frame, &balanced);
        }

        // 2. Switch to Light: -18 dBFS tone passes cleanly at unity (±0.5 dB), zero RNNoise.
        let tone = sine_wave(1000.0, db_to_linear(-18.0), 30 * RNNOISE_FRAME_SIZE);
        let mut light_out = Vec::with_capacity(tone.len());
        for f in 0..30 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            frame.copy_from_slice(&tone[f * RNNOISE_FRAME_SIZE..(f + 1) * RNNOISE_FRAME_SIZE]);
            let _ = chain.process_frame_480(&mut frame, &light);
            light_out.extend_from_slice(&frame);
        }
        let in_rms = rms(&tone[15 * RNNOISE_FRAME_SIZE..]);
        let out_rms = rms(&light_out[15 * RNNOISE_FRAME_SIZE..]);
        let delta_db = 20.0 * (out_rms / in_rms.max(1e-7)).log10();
        assert!(
            delta_db.abs() < 0.5,
            "Expected Light mode unity pass-through within ±0.5 dB, got {delta_db:+.3} dB"
        );

        // 3. Switch back to Balanced on pure silence: zero stale speech burst!
        let mut silence_frame = [0.0_f32; RNNOISE_FRAME_SIZE];
        let _ = chain.process_frame_480(&mut silence_frame, &balanced);
        let leak = max_abs(&silence_frame);
        assert!(
            leak < 1e-4,
            "Expected zero stale audio burst on Light->Balanced transition, got peak={leak}"
        );
    }

    #[test]
    fn expander_attenuates_noise_floor_smoothly_without_nans_or_clipping() {
        let params = Preset::Balanced.params(); // thr -42 dB, ratio 4.0:1, 8/135 ms
        let mut expander = DownwardExpander::new(DSP_SAMPLE_RATE as f32);
        let mut rng = XorShift32::new(0xE89A_4D32);

        // 1. Low-level -58 dBFS noise floor (settle release over 1.2 s)
        let floor_amp = db_to_linear(-58.0);
        let mut floor = vec![0.0_f32; 57_600];
        for s in floor.iter_mut() {
            *s = rng.next_f32() * floor_amp;
        }
        let floor_in_rms = rms(&floor[36_000..]);
        let _gr = expander.process_block(
            &mut floor,
            params.expander_threshold_db,
            params.expander_ratio,
            params.expander_attack_ms,
            params.expander_release_ms,
        );
        let floor_out_rms = rms(&floor[36_000..]);
        let floor_atten_db = 20.0 * (floor_in_rms / floor_out_rms.max(1e-9)).log10();

        assert!(
            floor_atten_db > 20.0,
            "Expected > 20 dB floor attenuation, got {floor_atten_db:.2} dB"
        );
        assert!(floor.iter().all(|s| s.is_finite()));
        assert!(max_abs(&floor) <= 1.0);

        // 2. Active -18 dBFS speech signal opens quickly to within 1.0 dB of unity
        let speech_amp = db_to_linear(-18.0);
        let mut loud = sine_wave(500.0, speech_amp, 24_000);
        let loud_in_rms = rms(&loud[12_000..]);
        let _gr2 = expander.process_block(
            &mut loud,
            params.expander_threshold_db,
            params.expander_ratio,
            params.expander_attack_ms,
            params.expander_release_ms,
        );
        let loud_out_rms = rms(&loud[12_000..]);
        let loud_delta_db = 20.0 * (loud_out_rms / loud_in_rms).log10();

        assert!(
            loud_delta_db.abs() < 1.0,
            "Expected -18 dBFS signal within ±1 dB of unity, got {loud_delta_db:+.3} dB"
        );
        assert!(loud.iter().all(|s| s.is_finite()));
        assert!(max_abs(&loud) <= 1.0);

        // 3. NaN/Inf resilience
        let mut bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25, -0.25];
        let _ = expander.process_block(
            &mut bad,
            params.expander_threshold_db,
            params.expander_ratio,
            params.expander_attack_ms,
            params.expander_release_ms,
        );
        assert!(bad.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        println!(
            "[Expander] Floor atten: {floor_atten_db:.2} dB | -18 dBFS delta: {loud_delta_db:+.3} dB"
        );
    }

    #[test]
    fn soft_limiter_clamps_overdrive_and_non_finite_values() {
        let mut samples = [
            0.5_f32,
            -0.5,
            4.0,
            -8.0,
            100.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        SoftLimiter::process_block(&mut samples);

        assert!((samples[0] - 0.5).abs() < 1e-6);
        assert!((samples[1] + 0.5).abs() < 1e-6);
        for (i, &s) in samples.iter().enumerate() {
            assert!(s.is_finite(), "sample {i} was not finite: {s}");
            assert!(s.abs() <= 1.0, "sample {i} exceeded 0 dBFS: {s}");
        }
        assert!(samples[2] > 0.0 && samples[2] <= SoftLimiter::CEILING);
        assert!(samples[3] < 0.0 && samples[3] >= -SoftLimiter::CEILING);
        assert_eq!(samples[5], 0.0);
        assert_eq!(samples[6], 0.0);
        assert_eq!(samples[7], 0.0);
    }

    #[test]
    fn full_dsp_chain_white_noise_and_speech_end_to_end() {
        let mut chain = DspChain::new();
        let params = Preset::Balanced.params();
        let mut rng = XorShift32::new(0x1234_5678);

        let total_frames = 220;
        let speech_frames = 60;
        let speech = speech_proxy(speech_frames * RNNOISE_FRAME_SIZE, 0.35);

        let mut input_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut output_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut meters = Vec::with_capacity(total_frames);

        for f in 0..total_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let noise = rng.next_f32() * 0.04;
                let voice = if (70..130).contains(&f) {
                    speech[(f - 70) * RNNOISE_FRAME_SIZE + i]
                } else {
                    0.0
                };
                *s = voice + noise;
            }
            input_all.extend_from_slice(&frame);
            let m = chain.process_frame_480(&mut frame, &params);
            meters.push(m);
            output_all.extend_from_slice(&frame);
        }

        assert!(output_all.iter().all(|s| s.is_finite()));
        assert!(max_abs(&output_all) <= 1.0);
        assert!(meters.iter().all(|m| {
            m.input_db.is_finite()
                && m.output_db.is_finite()
                && m.noise_reduction_db.is_finite()
                && m.vad_prob.is_finite()
        }));

        let floor_slice = (180 * RNNOISE_FRAME_SIZE)..(220 * RNNOISE_FRAME_SIZE);
        let floor_in = rms(&input_all[floor_slice.clone()]);
        let floor_out = rms(&output_all[floor_slice]);
        let floor_suppression_db = 20.0 * (floor_in / floor_out.max(1e-9)).log10();

        assert!(
            floor_suppression_db > 25.0,
            "Expected > 25 dB end-to-end noise floor suppression, got {floor_suppression_db:.2} dB"
        );

        let sp_slice = (85 * RNNOISE_FRAME_SIZE)..(125 * RNNOISE_FRAME_SIZE);
        let sp_in = rms(&input_all[sp_slice.clone()]);
        let sp_out = rms(&output_all[sp_slice]);
        let sp_delta_db = 20.0 * (sp_out / sp_in.max(1e-9)).log10();

        assert!(
            sp_out > sp_in * 0.50,
            "Expected speech preserved in full chain, got in={sp_in:.4}, out={sp_out:.4} ({sp_delta_db:+.2} dB)"
        );

        println!(
            "[Chain] Trailing floor suppression: {floor_suppression_db:.2} dB | Speech delta: {sp_delta_db:+.2} dB | Peak: {:.4}",
            max_abs(&output_all)
        );
    }

    #[test]
    fn atk_expander_passthrough_above_threshold() {
        let mut atk = AtkExpander::new(DSP_SAMPLE_RATE as f32);
        let params = AtkExpanderParams {
            enabled: true,
            attack_ms: 10.0,
            release_ms: 50.0,
            threshold_db: -30.0,
            slope: 21.0,
            softness: 0.82,
        };

        let mut sig = sine_wave(1000.0, db_to_linear(-12.0), 24_000); // 0.5 s
        let in_rms = rms(&sig[12_000..]);
        let _gr = atk.process_block(&mut sig, &params);
        let out_rms = rms(&sig[12_000..]);
        let delta_db = 20.0 * (out_rms / in_rms.max(1e-9)).log10();

        assert!(
            delta_db.abs() < 0.5,
            "Expected -12 dBFS pass-through within ±0.5 dB, got {delta_db:+.3} dB"
        );
        assert!(sig.iter().all(|s| s.is_finite()));
        println!("[ATK] Above-threshold (-12 dBFS) delta: {delta_db:+.4} dB");
    }

    #[test]
    fn atk_expander_attenuates_noise_below_threshold() {
        let mut atk = AtkExpander::new(DSP_SAMPLE_RATE as f32);
        let params = AtkExpanderParams::stage1_default();
        let mut rng = XorShift32::new(0xA7C1_5001);

        let floor_amp = db_to_linear(-50.0);
        let mut noise = vec![0.0_f32; 48_000];
        for s in noise.iter_mut() {
            *s = rng.next_f32() * floor_amp;
        }
        let in_rms = rms(&noise[24_000..]);
        let _gr = atk.process_block(&mut noise, &params);
        let out_rms = rms(&noise[24_000..]);
        let atten_db = 20.0 * (in_rms / out_rms.max(1e-9)).log10();

        assert!(
            atten_db > 25.0,
            "Expected > 25 dB attenuation on -50 dBFS noise, got {atten_db:.2} dB"
        );
        assert!(noise.iter().all(|s| s.is_finite()));
        assert!(max_abs(&noise) <= 1.0);

        // NaN / Inf safety check.
        let mut bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.2, -0.2];
        let _ = atk.process_block(&mut bad, &params);
        assert!(bad.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        println!("[ATK] Below-threshold (-50 dBFS) atten: {atten_db:.2} dB");
    }

    #[test]
    fn atk_expander_softness_shapes_knee() {
        let measure_atten_db = |level_db: f32, softness: f32| -> f32 {
            let mut atk = AtkExpander::new(DSP_SAMPLE_RATE as f32);
            let params = AtkExpanderParams {
                enabled: true,
                attack_ms: 5.0,
                release_ms: 20.0,
                threshold_db: -30.0,
                slope: 10.0,
                softness,
            };
            // Scale peak amplitude by sqrt(2) so the sine wave's RMS power matches level_db.
            let mut sig = sine_wave(1000.0, db_to_linear(level_db) * std::f32::consts::SQRT_2, 24_000);
            let in_rms = rms(&sig[12_000..]);
            let _ = atk.process_block(&mut sig, &params);
            let out_rms = rms(&sig[12_000..]);
            20.0 * (in_rms / out_rms.max(1e-9)).log10()
        };

        let hard_above = measure_atten_db(-27.0, 0.0);
        let soft_above = measure_atten_db(-27.0, 1.0);
        let hard_thr = measure_atten_db(-30.0, 0.0);
        let soft_thr = measure_atten_db(-30.0, 1.0);

        assert!(
            hard_above < 0.05,
            "Expected hard knee virtually flat 3 dB above threshold, got {hard_above:.3} dB"
        );
        assert!(
            soft_above > hard_above + 0.2,
            "Expected soft knee to round gently above threshold (soft={soft_above:.2} dB vs hard={hard_above:.2} dB)"
        );
        assert!(
            soft_thr > hard_thr + 1.0,
            "Expected soft knee to curve cleanly at threshold (soft={soft_thr:.2} dB vs hard={hard_thr:.2} dB)"
        );
        println!(
            "[ATK Knee] -27 dB: hard={hard_above:.3} soft={soft_above:.3} | -30 dB: hard={hard_thr:.3} soft={soft_thr:.3}"
        );
    }

    #[test]
    fn preset_atk_dual_stages_both_chain_orders_end_to_end() {
        for &atk_before in &[true, false] {
            let mut chain = DspChain::new();
            let mut params = Preset::Atk.params();
            params.atk_before_rnnoise = atk_before;
            let mut rng = XorShift32::new(0xA7C2_9911);

            // 2.3 s clip: [0..50) noise, [50..130) speech+noise, [130..230) noise.
            let total_frames = 230;
            let speech = speech_proxy(80 * RNNOISE_FRAME_SIZE, 0.35);

            let mut input_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut output_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                for (i, s) in frame.iter_mut().enumerate() {
                    let noise = rng.next_f32() * 0.04;
                    let voice = if (50..130).contains(&f) {
                        speech[(f - 50) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    *s = voice + noise;
                }
                input_all.extend_from_slice(&frame);
                let m = chain.process_frame_480(&mut frame, &params);
                assert!(m.input_db.is_finite() && m.output_db.is_finite());
                output_all.extend_from_slice(&frame);
            }

            assert!(output_all.iter().all(|s| s.is_finite()));
            assert!(max_abs(&output_all) <= 1.0);

            let floor_slice = (180 * RNNOISE_FRAME_SIZE)..(230 * RNNOISE_FRAME_SIZE);
            let floor_in = rms(&input_all[floor_slice.clone()]);
            let floor_out = rms(&output_all[floor_slice]);
            let floor_atten_db = 20.0 * (floor_in / floor_out.max(1e-9)).log10();

            let sp_slice = (95 * RNNOISE_FRAME_SIZE)..(128 * RNNOISE_FRAME_SIZE);
            let sp_in = rms(&input_all[sp_slice.clone()]);
            let sp_out = rms(&output_all[sp_slice]);
            let sp_delta_db = 20.0 * (sp_out / sp_in.max(1e-9)).log10();

            assert!(
                floor_atten_db > 25.0,
                "Order atk_before={atk_before}: expected > 25 dB floor suppression, got {floor_atten_db:.2} dB"
            );
            assert!(
                sp_out > sp_in * 0.50,
                "Order atk_before={atk_before}: expected speech preserved (>50% RMS), got {sp_delta_db:+.2} dB"
            );

            println!(
                "[ATK Preset] atk_before_rnnoise={atk_before} | floor atten: {floor_atten_db:.2} dB | speech delta: {sp_delta_db:+.2} dB"
            );
        }
    }
}
