use nnnoiseless::DenoiseState;

use crate::linear_to_db;

/// Fixed RNNoise processing frame size at 48 kHz (480 samples = 10 ms).
pub const RNNOISE_FRAME_SIZE: usize = DenoiseState::FRAME_SIZE;

/// Exact overlap-add framing delay introduced by `nnnoiseless::DenoiseState::process_frame`.
///
/// Verified directly against `nnnoiseless-0.5.2/src/features.rs`:
/// `input_mem` shifts by `FRAME_SIZE` (480) and synthesizes the previous frame
/// through a symmetric Princen-Bradley window, yielding an exact 480-sample delay
/// after `BIQUAD_HP`.
pub const RNNOISE_DELAY_SAMPLES: usize = RNNOISE_FRAME_SIZE;

const I16_SCALE: f32 = 32_768.0;
const INV_I16_SCALE: f32 = 1.0 / 32_768.0;

// Exact coefficients from `nnnoiseless::util::BIQUAD_HP`.
const NN_HP_A0: f64 = -1.99599;
const NN_HP_A1: f64 = 0.99600;
const NN_HP_B0: f64 = -2.0;
const NN_HP_B1: f64 = 1.0;

/// Metering telemetry reported for each processed 480-sample frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct DenoiserFrameInfo {
    /// Raw RNNoise voice activity probability in `[0.0, 1.0]`.
    pub vad_prob: f32,
    /// Estimated noise attenuation applied by RNNoise on this frame (dB, `>= 0`).
    pub reduction_db: f32,
}

/// Real-time RNNoise denoiser wrapper with **sample-exact phase-aligned wet/dry blending**.
///
/// Key properties that prevent robotic / metallic / comb-filter artifacts:
/// 1. **Matched delay line + matched biquad:** `prev_dry_hp` delays the dry signal by
///    exact `RNNOISE_DELAY_SAMPLES` (480 samples) after filtering it through the exact
///    same high-pass biquad used inside `nnnoiseless`, eliminating comb-filter notches
///    when blending wet and dry.
/// 2. **Constant wet/dry mix (no VAD pumping):** Does NOT sweep wet/dry up and down
///    with `vad_prob`. Dynamic wet/dry pumping creates audible metallic warble on
///    syllables; the downstream smooth expander handles residual floor cleanup instead.
pub struct Denoiser {
    state: Box<DenoiseState<'static>>,
    in_scaled: [f32; RNNOISE_FRAME_SIZE],
    out_scaled: [f32; RNNOISE_FRAME_SIZE],
    prev_dry_hp: [f32; RNNOISE_FRAME_SIZE],
    curr_dry_hp: [f32; RNNOISE_FRAME_SIZE],
    dry_hp_mem: [f64; 2],
    smoothed_wet: f32,
    initialized: bool,
    /// Slow speech-peak tracker for internal pre-neural level conditioning so
    /// quiet headset mics never starve RNNoise's GRU/VAD.
    pre_speech_rms: f32,
    prev_pre_boost: f32,
}

impl Denoiser {
    /// Allocates and initializes a new RNNoise denoiser instance.
    pub fn new() -> Self {
        Self {
            state: DenoiseState::new(),
            in_scaled: [0.0; RNNOISE_FRAME_SIZE],
            out_scaled: [0.0; RNNOISE_FRAME_SIZE],
            prev_dry_hp: [0.0; RNNOISE_FRAME_SIZE],
            curr_dry_hp: [0.0; RNNOISE_FRAME_SIZE],
            dry_hp_mem: [0.0; 2],
            smoothed_wet: 0.0,
            initialized: false,
            pre_speech_rms: 0.08, // ~-22 dBFS nominal starting reference
            prev_pre_boost: 1.0,
        }
    }

    /// Resets RNNoise internal GRU state and delay line (allocates; call outside RT path).
    pub fn reset(&mut self) {
        self.state = DenoiseState::new();
        self.in_scaled.fill(0.0);
        self.out_scaled.fill(0.0);
        self.prev_dry_hp.fill(0.0);
        self.curr_dry_hp.fill(0.0);
        self.dry_hp_mem = [0.0; 2];
        self.smoothed_wet = 0.0;
        self.initialized = false;
        self.pre_speech_rms = 0.08;
        self.prev_pre_boost = 1.0;
    }

    /// Zero-allocation flush used when re-enabling RNNoise after a bypass (`Light` mode)
    /// so no stale audio from the previous session leaks out of the overlap-add buffers
    /// or `nnnoiseless`'s internal `BIQUAD_HP` state (`r ≈ 0.998`).
    pub fn flush_silence(&mut self) {
        let zeros = [0.0_f32; RNNOISE_FRAME_SIZE];
        let mut quiet_streak = 0u32;
        for _ in 0..32 {
            let _ = self.state.process_frame(&mut self.out_scaled, &zeros);
            let peak = self
                .out_scaled
                .iter()
                .map(|s| s.abs())
                .fold(0.0_f32, f32::max);
            // 0.5 in i16 scale ≈ 1.5e-5 normalized (-96 dBFS).
            if peak < 0.5 {
                quiet_streak += 1;
                if quiet_streak >= 3 {
                    break;
                }
            } else {
                quiet_streak = 0;
            }
        }
        self.in_scaled.fill(0.0);
        self.out_scaled.fill(0.0);
        self.prev_dry_hp.fill(0.0);
        self.curr_dry_hp.fill(0.0);
        self.dry_hp_mem = [0.0; 2];
        self.initialized = false;
        self.pre_speech_rms = 0.08;
        self.prev_pre_boost = 1.0;
    }

    #[inline]
    fn filter_dry_hp(&mut self, x: f32) -> f32 {
        let x64 = if x.is_finite() { x as f64 } else { 0.0 };
        let y64 = x64 + self.dry_hp_mem[0];
        let mut m0 = self.dry_hp_mem[1] + (NN_HP_B0 * x64 - NN_HP_A0 * y64);
        let mut m1 = NN_HP_B1 * x64 - NN_HP_A1 * y64;

        // Flush denormals on silent input.
        if m0.abs() < 1e-30 {
            m0 = 0.0;
        }
        if m1.abs() < 1e-30 {
            m1 = 0.0;
        }

        self.dry_hp_mem[0] = m0;
        self.dry_hp_mem[1] = m1;
        if y64.is_finite() {
            y64 as f32
        } else {
            0.0
        }
    }

    /// Processes exactly one 480-sample frame (10 ms @ 48 kHz) in place using a
    /// constant, phase-aligned wet/dry blend (`strength` in `[0.0, 1.0]`).
    ///
    /// Performs zero heap allocations, zero locks, and zero logging.
    pub fn process_frame(
        &mut self,
        frame: &mut [f32; RNNOISE_FRAME_SIZE],
        strength: f32,
    ) -> DenoiserFrameInfo {
        // 0. Internal Pre-Neural Level Conditioning:
        //    RNNoise is trained on speech around -22 dBFS (rms ~ 0.08). On quiet
        //    headset mics (rms ~ 0.015), feeding RNNoise unscaled causes VAD misses
        //    and muffled voice. Boost into RNNoise up to +12 dB (4.0x) and apply the
        //    exact inverse gain to the output so net gain stays unity (1.0x).
        let mut frame_sq = 0.0_f64;
        let mut frame_peak = 0.0_f32;
        for &raw in frame.iter() {
            let s = if raw.is_finite() { raw } else { 0.0 };
            frame_sq += (s as f64) * (s as f64);
            frame_peak = frame_peak.max(s.abs());
        }
        let frame_rms = (frame_sq / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        if frame_rms > self.pre_speech_rms {
            // Fast upward tracking of active speech level.
            self.pre_speech_rms = self.pre_speech_rms * 0.88 + frame_rms * 0.12;
        } else if frame_rms > 0.002 {
            // Gentle downward adaptation if the speaker's mic is consistently quiet.
            self.pre_speech_rms = self.pre_speech_rms * 0.996 + frame_rms * 0.004;
        }
        let desired_boost = if self.pre_speech_rms < 0.08 {
            (0.08 / self.pre_speech_rms.max(0.008)).clamp(1.0, 4.0)
        } else {
            1.0
        };
        // Never allow pre-boost to clip peaks into RNNoise.
        let peak_safe_boost = if frame_peak > 1e-4 {
            (0.85 / frame_peak).clamp(1.0, 4.0)
        } else {
            4.0
        };
        let curr_boost = desired_boost.min(peak_safe_boost);
        let out_inv_boost = 1.0 / self.prev_pre_boost.max(1.0);

        // 1. Scale input into RNNoise range AND run the dry signal through the exact
        //    same internal BIQUAD_HP filter so phase matches the wet path.
        for i in 0..RNNOISE_FRAME_SIZE {
            let s = if frame[i].is_finite() { frame[i] } else { 0.0 };
            self.in_scaled[i] = (s * curr_boost * I16_SCALE).clamp(-I16_SCALE, I16_SCALE);
            self.curr_dry_hp[i] = self.filter_dry_hp(s);
        }

        // 2. Run RNNoise (outputs the denoised version of the *previous* 480-sample frame).
        let vad_prob = self
            .state
            .process_frame(&mut self.out_scaled, &self.in_scaled)
            .clamp(0.0, 1.0);

        // 3. Smooth wet mix ONLY across user slider changes — never pump with VAD.
        let target_wet = strength.clamp(0.0, 1.0);
        let prev_wet = if !self.initialized {
            self.initialized = true;
            self.smoothed_wet = target_wet;
            target_wet
        } else {
            let prev = self.smoothed_wet;
            self.smoothed_wet = prev + (target_wet - prev) * 0.25;
            prev
        };

        // 4. Blend `prev_dry_hp` (time- & phase-aligned with `out_scaled`) with `out_scaled`
        //    (undoing `prev_pre_boost` for unity-gain phase-matched reconstruction).
        let inv_n = 1.0 / (RNNOISE_FRAME_SIZE as f32);
        let mut dry_sq_sum = 0.0_f64;
        let mut wet_sq_sum = 0.0_f64;

        for (i, sample) in frame.iter_mut().enumerate() {
            let dry = self.prev_dry_hp[i];
            let denoised_raw = self.out_scaled[i];
            let denoised = if denoised_raw.is_finite() {
                denoised_raw * INV_I16_SCALE * out_inv_boost
            } else {
                0.0
            };

            let t = (i as f32 + 1.0) * inv_n;
            let wet = prev_wet + (self.smoothed_wet - prev_wet) * t;
            let blended = dry * (1.0 - wet) + denoised * wet;
            let clean = if blended.is_finite() { blended } else { 0.0 };

            *sample = clean;
            dry_sq_sum += (dry as f64) * (dry as f64);
            wet_sq_sum += (clean as f64) * (clean as f64);
        }

        // 5. Advance dry delay line and pre-boost pipeline by 1 frame (480 samples).
        self.prev_dry_hp.copy_from_slice(&self.curr_dry_hp);
        self.prev_pre_boost = curr_boost;

        let dry_rms = (dry_sq_sum / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        let wet_rms = (wet_sq_sum / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
        let reduction_db = if dry_rms > 1e-6 {
            (linear_to_db(dry_rms) - linear_to_db(wet_rms)).max(0.0)
        } else {
            0.0
        };

        DenoiserFrameInfo {
            vad_prob,
            reduction_db,
        }
    }
}

impl Default for Denoiser {
    fn default() -> Self {
        Self::new()
    }
}
