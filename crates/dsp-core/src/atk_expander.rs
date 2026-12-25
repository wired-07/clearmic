//! Native Rust 1:1 port of Audio ToolKit's (`AudioTK`) expander DSP pipeline,
//! upgraded with ClearMic's **Living Self-Adapting Hybrid** threshold tracker,
//! speech hold timer, and VAD speech-protection assist.
//!
//! Attribution (BSD-3-Clause):
//! Derived from **Audio ToolKit (AudioTK)** by **Matthieu Brucher**
//! (`ATK/Dynamic/PowerFilter.cpp`, `ATK/Dynamic/AttackReleaseFilter.cpp`,
//! `ATK/Dynamic/GainFilter.cpp`, `ATK/Dynamic/GainExpanderFilter.cpp`).

use serde::{Deserialize, Serialize};

/// Default RMS power detector window used by AudioTK expander plugins (ms).
const DEFAULT_POWER_MS: f64 = 10.0;

/// Minimum exponent clamp (`-12.0` -> `-240 dB`) preventing subnormals/underflow.
const MIN_GAIN_EXP: f64 = -12.0;

/// Denormal flush threshold matching other `dsp-core` filters.
const DENORMAL_FLUSH: f64 = 1e-30;

/// Parameters for a single AudioTK `ATKExpander` stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AtkExpanderParams {
    pub enabled: bool,
    /// Attack time in ms (`1.0..=100.0`).
    pub attack_ms: f32,
    /// Release time in ms (`1.0..=100.0`).
    pub release_ms: f32,
    /// Power threshold in dB (`-60.0..=0.0`).
    pub threshold_db: f32,
    /// Expansion slope/ratio (`1.0..=100.0`).
    pub slope: f32,
    /// Normalized knee softness (`0.0 = hard (1e-4)`, `1.0 = soft (1.0)`).
    pub softness: f32,
}

impl Default for AtkExpanderParams {
    fn default() -> Self {
        Self::stage1_default()
    }
}

impl AtkExpanderParams {
    /// Stage 1 default (Fast Living Catch): fast 2 ms attack (never clips word
    /// onsets), gentle soft knee, non-brick-wall slope.
    pub fn stage1_default() -> Self {
        Self {
            enabled: true,
            attack_ms: 2.0,
            release_ms: 95.0,
            threshold_db: -42.0,
            slope: 7.0,
            softness: 0.90,
        }
    }

    /// Stage 2 default (Smooth Living Polish): fast 6 ms attack (fixes legacy
    /// 100 ms slow-attack word chopping), ultra-soft knee, musical slope.
    pub fn stage2_default() -> Self {
        Self {
            enabled: true,
            attack_ms: 6.0,
            release_ms: 100.0,
            threshold_db: -40.0,
            slope: 3.5,
            softness: 1.0,
        }
    }
}

/// Continuously tracks the residual post-denoiser noise floor and active speech
/// level so expansion thresholds self-adapt to **any** microphone without ever
/// creeping up into the speaker's voice.
#[derive(Debug, Clone)]
pub struct LivingFloorTracker {
    noise_floor_db: f32,
    speech_level_db: f32,
    initialized: bool,
    quiet_streak: u32,
}

impl LivingFloorTracker {
    pub fn new() -> Self {
        Self {
            noise_floor_db: -58.0,
            speech_level_db: -22.0,
            initialized: false,
            quiet_streak: 0,
        }
    }

    pub fn reset(&mut self) {
        self.noise_floor_db = -58.0;
        self.speech_level_db = -22.0;
        self.initialized = false;
        self.quiet_streak = 0;
    }

    /// Updates residual floor and speech envelopes from a 10 ms frame's post-denoiser RMS.
    pub fn update(&mut self, frame_db: f32, vad_prob: f32) {
        if !frame_db.is_finite() {
            return;
        }
        let clamped = frame_db.clamp(-96.0, 0.0);

        if !self.initialized {
            self.noise_floor_db = clamped.min(-34.0);
            self.initialized = true;
            return;
        }

        let is_quiet = vad_prob < 0.25;
        let is_speech = vad_prob > 0.60 && clamped > (self.noise_floor_db + 8.0) && clamped > -48.0;

        if is_quiet {
            self.quiet_streak = self.quiet_streak.saturating_add(1);
            if clamped < self.noise_floor_db {
                // Fast downward tracking (~250 ms) when room/mic gets quieter.
                self.noise_floor_db = self.noise_floor_db * 0.90 + clamped * 0.10;
            } else if self.quiet_streak > 25 && clamped < self.speech_level_db - 12.0 {
                // Slow upward tracking (~1.5 s) when sustained residual noise rises.
                self.noise_floor_db = self.noise_floor_db * 0.985 + clamped * 0.015;
            }
        } else {
            self.quiet_streak = 0;
        }

        if is_speech {
            // Smooth speech-level tracking (~0.8 s) so the 14 dB safety margin follows
            // quiet and loud speakers equally well.
            let alpha = if clamped > self.speech_level_db {
                0.08
            } else {
                0.03
            };
            self.speech_level_db =
                (self.speech_level_db * (1.0 - alpha) + clamped * alpha).clamp(-42.0, -8.0);
        }
    }

    /// Computes the self-adapted expansion threshold in dBFS.
    ///
    /// Mathematically capped at `speech_level_db - 14.0` so the expander can
    /// **never** creep up and chop off quiet speech or soft word endings.
    #[inline]
    pub fn threshold_db(&self, margin_above_floor_db: f32) -> f32 {
        let ceiling = (self.speech_level_db - 14.0).clamp(-56.0, -24.0);
        (self.noise_floor_db + margin_above_floor_db).clamp(-68.0, ceiling)
    }

    #[inline]
    pub fn noise_floor_db(&self) -> f32 {
        self.noise_floor_db
    }

    #[inline]
    pub fn speech_level_db(&self) -> f32 {
        self.speech_level_db
    }
}

impl Default for LivingFloorTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Real-time 1:1 port of AudioTK's `PowerFilter -> AttackReleaseFilter -> GainExpanderFilter`
/// with optional Living Hold + VAD Speech Protection.
///
/// Zero heap allocations, zero locks, 0-sample added latency, denormal-flushed, `NaN`/`Inf`-safe.
#[derive(Debug, Clone)]
pub struct AtkExpander {
    sample_rate: f64,
    power_mem: f64,
    fast_power_mem: f64,
    power_state: f64,
    fast_power_state: f64,
    env_state: f64,
    hold_samples_remaining: u32,
    above_streak: u32,
    was_latched: bool,
    smooth_gain: f64,
}

impl AtkExpander {
    /// Creates a new `AtkExpander` configured for `sample_rate` (Hz).
    pub fn new(sample_rate: f32) -> Self {
        let fs = (sample_rate as f64).max(1.0);
        let power_mem = (-1000.0_f64 / (DEFAULT_POWER_MS * fs)).exp();
        let fast_power_mem = (-1000.0_f64 / (0.6 * fs)).exp();
        Self {
            sample_rate: fs,
            power_mem,
            fast_power_mem,
            power_state: 0.0,
            fast_power_state: 0.0,
            env_state: 0.0,
            hold_samples_remaining: 0,
            above_streak: 0,
            was_latched: false,
            smooth_gain: 1.0,
        }
    }

    /// Clears power, envelope, and hold state.
    #[inline]
    pub fn reset(&mut self) {
        self.power_state = 0.0;
        self.fast_power_state = 0.0;
        self.env_state = 0.0;
        self.hold_samples_remaining = 0;
        self.above_streak = 0;
        self.was_latched = false;
        self.smooth_gain = 1.0;
    }

    #[inline]
    fn compute_coeffs(&self, params: &AtkExpanderParams, threshold_override_db: Option<f32>) -> AtkBlockCoeffs {
        let attack_ms = (params.attack_ms as f64).clamp(1.0, 100.0);
        let release_ms = (params.release_ms as f64).clamp(1.0, 100.0);
        let threshold_db = (threshold_override_db.unwrap_or(params.threshold_db) as f64).clamp(-68.0, 0.0);
        let slope = (params.slope as f64).clamp(1.0, 100.0);
        let softness = (params.softness as f64).clamp(0.0, 1.0);

        AtkBlockCoeffs {
            attack_coeff: (-1000.0_f64 / (attack_ms * self.sample_rate)).exp(),
            release_coeff: (-1000.0_f64 / (release_ms * self.sample_rate)).exp(),
            threshold_power: 10.0_f64.powf(threshold_db / 10.0),
            threshold_inv: 10.0_f64.powf(-threshold_db / 10.0),
            slope_minus_1: slope - 1.0,
            softness_atk: 10.0_f64.powf(-4.0 + 4.0 * softness),
        }
    }

    #[inline]
    fn process_sample_with_coeffs(&mut self, x: f32, c: &AtkBlockCoeffs) -> (f32, f32) {
        let x64 = if x.is_finite() { x as f64 } else { 0.0 };

        // 1. PowerFilter: p[n] = (1 - m) * x[n]^2 + m * p[n-1]
        let mut power = (1.0 - self.power_mem) * (x64 * x64) + self.power_mem * self.power_state;
        if !power.is_finite() || power < DENORMAL_FLUSH {
            power = 0.0;
        }
        self.power_state = power;

        // 2. AttackReleaseFilter: asymmetric smoothing on power envelope
        let coeff = if self.env_state > power {
            c.release_coeff
        } else {
            c.attack_coeff
        };
        let mut env = (1.0 - coeff) * power + coeff * self.env_state;
        if !env.is_finite() || env < DENORMAL_FLUSH {
            env = 0.0;
        }
        self.env_state = env;

        // 3. GainExpanderFilter: exact AudioTK power-domain soft-knee formula
        let value = env * c.threshold_inv;
        let gain = if c.slope_minus_1 <= 1e-6 {
            1.0
        } else if value <= DENORMAL_FLUSH {
            0.0
        } else {
            let diff = -10.0 * value.log10();
            let exponent =
                (-(diff * diff + c.softness_atk).sqrt() - diff) / 40.0 * c.slope_minus_1;
            let clamped = exponent.clamp(MIN_GAIN_EXP, 0.0);
            10.0_f64.powf(clamped).clamp(0.0, 1.0)
        };

        self.smooth_gain = gain;

        // 4. ApplyGainFilter
        let out = x64 * gain;
        let out_f32 = if out.is_finite() { out as f32 } else { 0.0 };
        let gr_db = if gain > 1e-6 {
            (-20.0 * gain.log10()).max(0.0) as f32
        } else {
            (-20.0 * MIN_GAIN_EXP) as f32
        };

        (out_f32, gr_db)
    }

    /// Processes a single mono sample in place, returning `(output_sample, gain_reduction_db)`.
    #[inline]
    pub fn process_sample(&mut self, x: f32, params: &AtkExpanderParams) -> (f32, f32) {
        if !params.enabled {
            return (if x.is_finite() { x } else { 0.0 }, 0.0);
        }
        let coeffs = self.compute_coeffs(params, None);
        self.process_sample_with_coeffs(x, &coeffs)
    }

    /// Processes a block of mono samples in place using exact AudioTK behavior.
    pub fn process_block(&mut self, samples: &mut [f32], params: &AtkExpanderParams) -> f32 {
        if !params.enabled || samples.is_empty() {
            return 0.0;
        }
        let coeffs = self.compute_coeffs(params, None);
        let mut gr_sum = 0.0_f32;
        for s in samples.iter_mut() {
            let (out, gr_db) = self.process_sample_with_coeffs(*s, &coeffs);
            *s = out;
            gr_sum += gr_db;
        }
        gr_sum / (samples.len() as f32)
    }

    /// Processes a block with **Living Hybrid speech protection**:
    /// - Optional self-adapted `threshold_override_db`
    /// - Speech **Hold timer** (`hold_ms`) preventing mid-word and inter-syllable dropouts
    /// - **VAD speech assist** (`vad_prob > 0.42` holds gain cleanly open for soft endings)
    /// - Musical `max_atten_db` floor preventing harsh digital cliff-chopping
    pub fn process_block_living(
        &mut self,
        samples: &mut [f32],
        params: &AtkExpanderParams,
        threshold_override_db: Option<f32>,
        hold_ms: f32,
        max_atten_db: f32,
        vad_prob: f32,
    ) -> f32 {
        if !params.enabled || samples.is_empty() {
            return 0.0;
        }

        // VAD-assisted threshold relaxation: keep soft consonants & word endings intact.
        let base_thr = threshold_override_db.unwrap_or(params.threshold_db);
        let eff_thr = if vad_prob > 0.45 {
            (base_thr - 8.0).max(-68.0)
        } else {
            base_thr
        };
        let c = self.compute_coeffs(params, Some(eff_thr));

        let hold_samples = ((hold_ms.clamp(0.0, 500.0) as f64) * self.sample_rate * 0.001) as u32;
        let min_gain = 10.0_f64.powf((max_atten_db.clamp(-60.0, 0.0) as f64) * 0.05);
        let gain_open_coeff = (-1000.0_f64 / (params.attack_ms.clamp(1.0, 25.0) as f64 * self.sample_rate)).exp();
        let gain_close_coeff = (-1000.0_f64 / ((params.release_ms.clamp(20.0, 100.0) as f64 * 1.6) * self.sample_rate)).exp();

        let vad_holding = vad_prob > 0.42;
        // Impulse / keyboard-click guard: require ~10 ms of sustained fast-detector
        // energy (or active neural VAD) before latching the full 200+ ms speech hold.
        // Sharp 1–3 ms keyboard clicks fail this check and never latch the gate open.
        let click_guard_samples = (0.010 * self.sample_rate) as u32;
        let transient_release_coeff = (-1000.0_f64 / (8.0 * self.sample_rate)).exp();
        let mut gr_sum = 0.0_f32;

        for s in samples.iter_mut() {
            let x64 = if s.is_finite() { *s as f64 } else { 0.0 };
            let x_sq = x64 * x64;

            let mut fast_power =
                (1.0 - self.fast_power_mem) * x_sq + self.fast_power_mem * self.fast_power_state;
            if !fast_power.is_finite() || fast_power < DENORMAL_FLUSH {
                fast_power = 0.0;
            }
            self.fast_power_state = fast_power;

            let mut power = (1.0 - self.power_mem) * x_sq + self.power_mem * self.power_state;
            if !power.is_finite() || power < DENORMAL_FLUSH {
                power = 0.0;
            }
            self.power_state = power;

            if fast_power >= c.threshold_power {
                self.above_streak = self.above_streak.saturating_add(1);
            } else {
                self.above_streak = 0;
            }

            let is_sustained = vad_holding || self.above_streak >= click_guard_samples;
            if is_sustained {
                self.hold_samples_remaining = hold_samples;
                self.was_latched = true;
            } else if self.hold_samples_remaining > 0 {
                self.hold_samples_remaining -= 1;
            }

            // Use musical speech release when fading out from real latched speech;
            // use fast transient recovery when rejecting an unlatched 1-3 ms click.
            let speech_envelope_active = self.was_latched || self.hold_samples_remaining > 0;
            let det_power = if speech_envelope_active {
                power
            } else {
                fast_power.min(power)
            };

            let rel_coeff = if speech_envelope_active {
                c.release_coeff
            } else {
                transient_release_coeff
            };

            let coeff = if self.env_state > det_power {
                rel_coeff
            } else {
                c.attack_coeff
            };
            let mut env = (1.0 - coeff) * det_power + coeff * self.env_state;
            if !env.is_finite() || env < DENORMAL_FLUSH {
                env = 0.0;
            }
            self.env_state = env;

            let target_gain = if self.hold_samples_remaining > 0 {
                1.0
            } else {
                let value = env * c.threshold_inv;
                if c.slope_minus_1 <= 1e-6 {
                    1.0
                } else if value <= DENORMAL_FLUSH {
                    min_gain
                } else {
                    let diff = -10.0 * value.log10();
                    let exponent =
                        (-(diff * diff + c.softness_atk).sqrt() - diff) / 40.0 * c.slope_minus_1;
                    let clamped = exponent.clamp(MIN_GAIN_EXP, 0.0);
                    10.0_f64.powf(clamped).clamp(min_gain, 1.0)
                }
            };

            let g_close = if speech_envelope_active {
                gain_close_coeff
            } else {
                transient_release_coeff
            };
            let g_coeff = if target_gain > self.smooth_gain {
                gain_open_coeff
            } else {
                g_close
            };
            self.smooth_gain = (g_coeff * self.smooth_gain + (1.0 - g_coeff) * target_gain)
                .clamp(min_gain, 1.0);

            if self.hold_samples_remaining == 0 && self.smooth_gain <= min_gain * 1.15 {
                self.was_latched = false;
            }

            let out = x64 * self.smooth_gain;
            *s = if out.is_finite() { out as f32 } else { 0.0 };

            let gr_db = if self.smooth_gain > 1e-6 {
                (-20.0 * self.smooth_gain.log10()).max(0.0) as f32
            } else {
                (-max_atten_db).max(0.0)
            };
            gr_sum += gr_db;
        }

        gr_sum / (samples.len() as f32)
    }
}

#[derive(Debug, Clone, Copy)]
struct AtkBlockCoeffs {
    attack_coeff: f64,
    release_coeff: f64,
    threshold_power: f64,
    threshold_inv: f64,
    slope_minus_1: f64,
    softness_atk: f64,
}
