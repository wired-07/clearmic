/// Downward expander using an RMS envelope follower with soft knee and smooth
/// attack/release ballistics.
///
/// Placed directly after RNNoise to smoothly attenuate residual white-noise
/// floor between sentences without hard-gating speech.
#[derive(Debug, Clone)]
pub struct DownwardExpander {
    sample_rate: f32,
    rms_coeff: f64,
    env_sq: f64,
    gain_linear: f32,
    hold_samples_remaining: u32,
}

impl DownwardExpander {
    const RMS_WINDOW_SEC: f64 = 0.020;
    const KNEE_DB: f32 = 8.0;
    const MAX_ATTENUATION_DB: f32 = -54.0;

    /// Creates a new downward expander configured for `sample_rate` (Hz).
    pub fn new(sample_rate: f32) -> Self {
        let fs = sample_rate.max(1.0);
        let rms_coeff = (-1.0_f64 / (Self::RMS_WINDOW_SEC * fs as f64)).exp();
        Self {
            sample_rate: fs,
            rms_coeff,
            env_sq: 0.0,
            gain_linear: 1.0,
            hold_samples_remaining: 0,
        }
    }

    /// Resets envelope, hold, and gain smoothing state.
    pub fn reset(&mut self) {
        self.env_sq = 0.0;
        self.gain_linear = 1.0;
        self.hold_samples_remaining = 0;
    }

    /// Processes a block of mono samples in place.
    ///
    /// Returns the average gain reduction applied over the block in dB (`>= 0`).
    pub fn process_block(
        &mut self,
        samples: &mut [f32],
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
    ) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }

        let thr = threshold_db.clamp(-80.0, -6.0);
        let ratio = ratio.clamp(1.0, 12.0);
        let slope = ratio - 1.0;
        let half_knee = Self::KNEE_DB * 0.5;

        let attack_sec = attack_ms.clamp(1.0, 50.0) * 0.001;
        let release_sec = release_ms.clamp(20.0, 500.0) * 0.001;
        let attack_coeff = (-1.0_f32 / (attack_sec * self.sample_rate)).exp();
        let release_coeff = (-1.0_f32 / (release_sec * self.sample_rate)).exp();

        let rms_coeff = self.rms_coeff;
        let one_minus_rms = 1.0 - rms_coeff;
        let mut gain_reduction_db_sum = 0.0_f32;

        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let x64 = x as f64;
            self.env_sq = rms_coeff * self.env_sq + one_minus_rms * (x64 * x64);
            if self.env_sq < 1e-30 {
                self.env_sq = 0.0;
            }

            let rms = self.env_sq.sqrt() as f32;
            let level_db = if rms > 1e-6 {
                20.0 * rms.log10()
            } else {
                -120.0
            };

            let target_gain_db = if slope <= 1e-5 || level_db >= thr + half_knee {
                0.0
            } else if level_db <= thr - half_knee {
                -slope * (thr - level_db)
            } else {
                let diff = (thr + half_knee) - level_db;
                -slope * (diff * diff) / (2.0 * Self::KNEE_DB)
            }
            .clamp(Self::MAX_ATTENUATION_DB, 0.0);

            let target_gain = 10.0_f32.powf(target_gain_db * 0.05).clamp(0.0, 1.0);

            // Attack opens gain back toward unity; release smoothly attenuates.
            let coeff = if target_gain > self.gain_linear {
                attack_coeff
            } else {
                release_coeff
            };
            self.gain_linear =
                (coeff * self.gain_linear + (1.0 - coeff) * target_gain).clamp(0.0, 1.0);

            let out = x * self.gain_linear;
            *s = if out.is_finite() { out } else { 0.0 };

            let applied_db = if self.gain_linear > 1e-5 {
                (-20.0 * self.gain_linear.log10()).max(0.0)
            } else {
                -Self::MAX_ATTENUATION_DB
            };
            gain_reduction_db_sum += applied_db;
        }

        gain_reduction_db_sum / (samples.len() as f32)
    }

    /// Speech-safe living downward expander with hold timer and VAD protection.
    #[allow(clippy::too_many_arguments)]
    pub fn process_block_living(
        &mut self,
        samples: &mut [f32],
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        hold_ms: f32,
        vad_prob: f32,
    ) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }

        let base_thr = threshold_db.clamp(-80.0, -6.0);
        let thr = if vad_prob > 0.45 {
            (base_thr - 8.0).max(-80.0)
        } else {
            base_thr
        };
        let ratio = ratio.clamp(1.0, 12.0);
        let slope = ratio - 1.0;
        let half_knee = Self::KNEE_DB * 0.5;

        let attack_sec = attack_ms.clamp(1.0, 50.0) * 0.001;
        let release_sec = release_ms.clamp(20.0, 500.0) * 0.001;
        let attack_coeff = (-1.0_f32 / (attack_sec * self.sample_rate)).exp();
        let release_coeff = (-1.0_f32 / (release_sec * self.sample_rate)).exp();
        let hold_samples = (hold_ms.clamp(0.0, 500.0) * self.sample_rate * 0.001) as u32;
        let vad_holding = vad_prob > 0.42;

        let rms_coeff = self.rms_coeff;
        let one_minus_rms = 1.0 - rms_coeff;
        let mut gain_reduction_db_sum = 0.0_f32;

        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let x64 = x as f64;
            self.env_sq = rms_coeff * self.env_sq + one_minus_rms * (x64 * x64);
            if self.env_sq < 1e-30 {
                self.env_sq = 0.0;
            }

            let rms = self.env_sq.sqrt() as f32;
            let level_db = if rms > 1e-6 {
                20.0 * rms.log10()
            } else {
                -120.0
            };

            if level_db >= thr || vad_holding {
                self.hold_samples_remaining = hold_samples;
            } else if self.hold_samples_remaining > 0 {
                self.hold_samples_remaining -= 1;
            }

            let target_gain = if self.hold_samples_remaining > 0 {
                1.0
            } else {
                let target_gain_db = if slope <= 1e-5 || level_db >= thr + half_knee {
                    0.0
                } else if level_db <= thr - half_knee {
                    -slope * (thr - level_db)
                } else {
                    let diff = (thr + half_knee) - level_db;
                    -slope * (diff * diff) / (2.0 * Self::KNEE_DB)
                }
                .clamp(Self::MAX_ATTENUATION_DB, 0.0);
                10.0_f32.powf(target_gain_db * 0.05).clamp(0.0, 1.0)
            };

            let coeff = if target_gain > self.gain_linear {
                attack_coeff
            } else {
                release_coeff
            };
            self.gain_linear =
                (coeff * self.gain_linear + (1.0 - coeff) * target_gain).clamp(0.0, 1.0);

            let out = x * self.gain_linear;
            *s = if out.is_finite() { out } else { 0.0 };

            let applied_db = if self.gain_linear > 1e-5 {
                (-20.0 * self.gain_linear.log10()).max(0.0)
            } else {
                -Self::MAX_ATTENUATION_DB
            };
            gain_reduction_db_sum += applied_db;
        }

        gain_reduction_db_sum / (samples.len() as f32)
    }
}
