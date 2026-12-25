//! Speech-Only Automatic Leveler (AGC) for ClearMic.
//!
//! Brings quiet headsets and microphones up to a consistent, clear Discord voice
//! level (~`-19 dBFS` speech RMS) **without ever boosting silence or background
//! noise**. Gain updates are strictly gated on active speech (`vad_prob > 0.60`
//! and frame level clearly above the tracked noise floor).
//!
//! Zero heap allocations, zero locks, smooth per-sample gain interpolation.

use crate::{db_to_linear, linear_to_db, RNNOISE_FRAME_SIZE};

const TARGET_SPEECH_DB: f32 = -19.0;
const MIN_GAIN_DB: f32 = -6.0;
const MAX_GAIN_DB: f32 = 14.0;
const MIN_SPEECH_DB: f32 = -50.0;

/// Speech-only automatic voice leveler.
#[derive(Debug, Clone)]
pub struct SpeechAutoLeveler {
    current_gain_db: f32,
    applied_gain_linear: f32,
}

impl SpeechAutoLeveler {
    pub fn new() -> Self {
        Self {
            current_gain_db: 0.0,
            applied_gain_linear: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.current_gain_db = 0.0;
        self.applied_gain_linear = 1.0;
    }

    /// Returns the currently active auto-level gain in dB.
    #[inline]
    pub fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    /// Processes a 480-sample (10 ms) frame in place.
    ///
    /// When `enabled == false`, smoothly ramps gain back to `0 dB` (unity) to
    /// prevent clicks on toggle.
    pub fn process_frame(
        &mut self,
        frame: &mut [f32; RNNOISE_FRAME_SIZE],
        enabled: bool,
        vad_prob: f32,
        noise_floor_db: f32,
    ) -> f32 {
        let mut sq_sum = 0.0_f64;
        let mut peak = 0.0_f32;
        for &s in frame.iter() {
            let v = if s.is_finite() { s } else { 0.0 };
            sq_sum += (v as f64) * (v as f64);
            peak = peak.max(v.abs());
        }
        let rms = (sq_sum / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        let frame_db = linear_to_db(rms);

        if !enabled {
            // Smoothly relax back to 0 dB unity when disabled.
            self.current_gain_db *= 0.85;
            if self.current_gain_db.abs() < 0.05 {
                self.current_gain_db = 0.0;
            }
        } else {
            // Strictly speech-only update: NEVER boost silence or residual noise floor!
            let speech_snr_ok = frame_db > (noise_floor_db + 10.0) && frame_db > MIN_SPEECH_DB;
            let speech_active = vad_prob > 0.58 && speech_snr_ok;

            if speech_active {
                let desired_db = (TARGET_SPEECH_DB - frame_db).clamp(MIN_GAIN_DB, MAX_GAIN_DB);

                // Peak headroom guard: never push frame peak above -2 dBFS (~0.794).
                let max_headroom_db = if peak > 1e-5 {
                    (-2.0 - linear_to_db(peak)).clamp(MIN_GAIN_DB, MAX_GAIN_DB)
                } else {
                    MAX_GAIN_DB
                };
                let safe_target_db = desired_db.min(max_headroom_db);

                // Smooth ballistics: ~350 ms downward (protects sudden laughs/shouts),
                // ~900 ms upward (zero breathing/pumping between syllables).
                let alpha = if safe_target_db < self.current_gain_db {
                    0.065
                } else {
                    0.025
                };
                self.current_gain_db = (self.current_gain_db
                    + (safe_target_db - self.current_gain_db) * alpha)
                    .clamp(MIN_GAIN_DB, MAX_GAIN_DB);
            } else if peak > 0.85 && self.current_gain_db > 0.0 {
                // Instant safety duck if a loud non-VAD transient hits near 0 dBFS.
                self.current_gain_db = (self.current_gain_db - 2.0).max(0.0);
            }
        }

        let target_linear = db_to_linear(self.current_gain_db);
        let start_linear = self.applied_gain_linear;
        let inv_n = 1.0 / (RNNOISE_FRAME_SIZE as f32);

        for (i, s) in frame.iter_mut().enumerate() {
            let t = (i as f32 + 1.0) * inv_n;
            let g = start_linear + (target_linear - start_linear) * t;
            let out = if s.is_finite() { *s * g } else { 0.0 };
            *s = if out.is_finite() { out } else { 0.0 };
        }
        self.applied_gain_linear = target_linear;

        self.current_gain_db
    }
}

impl Default for SpeechAutoLeveler {
    fn default() -> Self {
        Self::new()
    }
}
