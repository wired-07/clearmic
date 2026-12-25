//! Native Rust 1:1 port of Audio ToolKit's (`AudioTK`) expander DSP pipeline.
//!
//! Attribution (BSD-3-Clause):
//! Derived from **Audio ToolKit (AudioTK)** by **Matthieu Brucher**
//! (`ATK/Dynamic/PowerFilter.cpp`, `ATK/Dynamic/AttackReleaseFilter.cpp`,
//! `ATK/Dynamic/GainFilter.cpp`, `ATK/Dynamic/GainExpanderFilter.cpp`).
//!
//! Pipeline (0 samples added latency, zero heap allocations):
//! 1. `PowerFilter`: `p[n] = (1 - m) * x[n]^2 + m * p[n-1]` (default 10 ms RMS window)
//! 2. `AttackReleaseFilter`: asymmetric exponential smoothing on power envelope
//! 3. `GainExpanderFilter`:
//!    `v = env * 10^(-threshold_db / 10)`
//!    `diff = -10 * log10(v)`
//!    `gain = 10^(-(sqrt(diff^2 + softness_atk) + diff) / 40 * (slope - 1))`
//!    where `softness_atk = 10^(-4 + 4 * softness)` (`1e-4` hard .. `1.0` soft).
//! 4. `ApplyGain`: `y[n] = x[n] * gain`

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
    /// Stage 1 default (Fast Gate): matches Equalizer APO top `ATKExpander`.
    pub fn stage1_default() -> Self {
        Self {
            enabled: true,
            attack_ms: 1.0,
            release_ms: 100.0,
            threshold_db: -32.0,
            slope: 100.0,
            softness: 1.0,
        }
    }

    /// Stage 2 default (Smooth Gate): matches Equalizer APO bottom `ATKExpander`
    /// using the WDL-OL `SetShape(2.0)` dial curve (`release ≈ 68%`, `slope ≈ 45%`).
    pub fn stage2_default() -> Self {
        Self {
            enabled: true,
            attack_ms: 100.0,
            release_ms: 46.8,
            threshold_db: -30.0,
            slope: 21.0,
            softness: 0.82,
        }
    }
}

/// Real-time 1:1 port of AudioTK's `PowerFilter -> AttackReleaseFilter -> GainExpanderFilter`.
///
/// Zero heap allocations, zero locks, 0-sample added latency, denormal-flushed, `NaN`/`Inf`-safe.
#[derive(Debug, Clone)]
pub struct AtkExpander {
    sample_rate: f64,
    power_mem: f64,
    power_state: f64,
    env_state: f64,
}

impl AtkExpander {
    /// Creates a new `AtkExpander` configured for `sample_rate` (Hz).
    pub fn new(sample_rate: f32) -> Self {
        let fs = (sample_rate as f64).max(1.0);
        let power_mem = (-1000.0_f64 / (DEFAULT_POWER_MS * fs)).exp();
        Self {
            sample_rate: fs,
            power_mem,
            power_state: 0.0,
            env_state: 0.0,
        }
    }

    /// Clears power and attack/release envelope state.
    #[inline]
    pub fn reset(&mut self) {
        self.power_state = 0.0;
        self.env_state = 0.0;
    }

    #[inline]
    fn compute_coeffs(&self, params: &AtkExpanderParams) -> AtkBlockCoeffs {
        let attack_ms = (params.attack_ms as f64).clamp(1.0, 100.0);
        let release_ms = (params.release_ms as f64).clamp(1.0, 100.0);
        let threshold_db = (params.threshold_db as f64).clamp(-60.0, 0.0);
        let slope = (params.slope as f64).clamp(1.0, 100.0);
        let softness = (params.softness as f64).clamp(0.0, 1.0);

        AtkBlockCoeffs {
            attack_coeff: (-1000.0_f64 / (attack_ms * self.sample_rate)).exp(),
            release_coeff: (-1000.0_f64 / (release_ms * self.sample_rate)).exp(),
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
        let coeffs = self.compute_coeffs(params);
        self.process_sample_with_coeffs(x, &coeffs)
    }

    /// Processes a block of mono samples in place, precomputing block coefficients once.
    ///
    /// Returns the average gain reduction applied over the block in dB (`>= 0.0`).
    pub fn process_block(&mut self, samples: &mut [f32], params: &AtkExpanderParams) -> f32 {
        if !params.enabled || samples.is_empty() {
            return 0.0;
        }
        let coeffs = self.compute_coeffs(params);
        let mut gr_sum = 0.0_f32;
        for s in samples.iter_mut() {
            let (out, gr_db) = self.process_sample_with_coeffs(*s, &coeffs);
            *s = out;
            gr_sum += gr_db;
        }
        gr_sum / (samples.len() as f32)
    }
}

#[derive(Debug, Clone, Copy)]
struct AtkBlockCoeffs {
    attack_coeff: f64,
    release_coeff: f64,
    threshold_inv: f64,
    slope_minus_1: f64,
    softness_atk: f64,
}
