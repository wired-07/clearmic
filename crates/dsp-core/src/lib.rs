//! Pure Rust real-time Living Hybrid DSP chain for ClearMic.
//!
//! Processing order (at 48 kHz, 480-sample / 10 ms frames, zero-alloc RT loop):
//! 1. Input gain (and non-finite sanitization) + input RMS measurement
//! 2. 80 Hz Butterworth HPF + optional 14 kHz ultrasonic de-hiss Butterworth LPF
//! 3. High-resolution 481-bin Adaptive STFT Spectral MMSE-LSA Suppressor
//!    (auto-tracks stationary preamp hiss + supports 1-click 2-second calibration)
//! 4. Optional pre-leveled phase-aligned RNNoise neural core (100% clean, zero dry hiss leak)
//! 5. Living Self-Adapting Hybrid ATK / Smooth Expander (tracks residual noise floor &
//!    speech level so thresholds stay >= 14 dB below voice, with hold + VAD assist)
//! 6. Optional Speech-Only Auto-Leveler (lifts quiet speech toward -19 dBFS without
//!    ever boosting silence or hiss)
//! 7. Soft limiter / safety clip (`<= 0 dBFS`)

pub mod atk_expander;
pub mod biquad;
pub mod denoiser;
pub mod dfnet3;
pub mod expander;
pub mod leveler;
pub mod limiter;
pub mod spectral;

pub use atk_expander::{AtkExpander, AtkExpanderParams, LivingFloorTracker};
pub use biquad::{BiquadHpf, BiquadLpf};
pub use denoiser::{Denoiser, DenoiserFrameInfo, RNNOISE_DELAY_SAMPLES, RNNOISE_FRAME_SIZE};
pub use dfnet3::{DfNet3Denoiser, DfNet3FrameInfo};
pub use expander::DownwardExpander;
pub use leveler::SpeechAutoLeveler;
pub use limiter::SoftLimiter;
pub use spectral::{SpectralDenoiser, SpectralFrameInfo, CALIBRATION_FRAMES};

use serde::{Deserialize, Serialize};

/// Internal DSP sample rate required by RNNoise.
pub const DSP_SAMPLE_RATE: u32 = 48_000;

/// High-pass cutoff frequency to remove desk thumps and sub-rumble.
pub const HPF_CUTOFF_HZ: f32 = 80.0;

/// Ultrasonic low-pass cutoff frequency to roll off harsh headset preamp hiss (14–24 kHz).
pub const LPF_DEHISS_HZ: f32 = 14_000.0;

fn default_rnnoise_enabled() -> bool {
    true
}

fn default_atk_before_rnnoise() -> bool {
    false
}

fn default_spectral_strength() -> f32 {
    0.0
}

fn default_de_hiss_lpf_enabled() -> bool {
    false
}

fn default_auto_level_enabled() -> bool {
    false
}

fn default_living_auto_threshold() -> bool {
    true
}

fn default_hold_ms() -> f32 {
    260.0
}

fn default_dfnet3_atten_lim_db() -> f32 {
    28.0
}

/// Mutually exclusive neural denoising engine.
///
/// Only **one** neural core ever runs per 480-sample frame:
/// - `DeepFilterNet3`: Studio (default, full-band 48 kHz complex-phase, ~40 ms lookahead),
///   preserves raw studio clarity while defeating keyboards, TV, and background voices.
/// - `Rnnoise`: Fast (~20 ms latency, `<2%` CPU), great for steady preamp hiss & fans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NeuralEngine {
    Rnnoise,
    #[default]
    DeepFilterNet3,
}

impl NeuralEngine {
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            NeuralEngine::Rnnoise => 0,
            NeuralEngine::DeepFilterNet3 => 1,
        }
    }

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => NeuralEngine::DeepFilterNet3,
            _ => NeuralEngine::Rnnoise,
        }
    }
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
    /// Returns the transparent, studio-first DSP parameters corresponding to this preset.
    ///
    /// For `Custom`, returns the `Balanced` baseline.
    pub fn params(self) -> DspParams {
        match self {
            Preset::Light => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: false,
                input_gain_db: 0.0,
                rnnoise_strength: 0.0,
                neural_engine: NeuralEngine::DeepFilterNet3,
                dfnet3_atten_lim_db: 28.0,
                spectral_strength: 0.0,
                de_hiss_lpf_enabled: false,
                auto_level_enabled: false,
                living_auto_threshold: true,
                hold_ms: 260.0,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -50.0,
                expander_ratio: 2.0,
                expander_attack_ms: 4.0,
                expander_release_ms: 180.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: false,
                atk_stage1: AtkExpanderParams {
                    enabled: true,
                    attack_ms: 2.0,
                    release_ms: 100.0,
                    threshold_db: -48.0,
                    slope: 4.0,
                    softness: 1.0,
                },
                atk_stage2: AtkExpanderParams {
                    enabled: false,
                    ..AtkExpanderParams::stage2_default()
                },
            },
            Preset::Balanced | Preset::Custom => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 0.90,
                neural_engine: NeuralEngine::DeepFilterNet3,
                dfnet3_atten_lim_db: 28.0,
                spectral_strength: 0.0,
                de_hiss_lpf_enabled: false,
                auto_level_enabled: false,
                living_auto_threshold: true,
                hold_ms: 260.0,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -46.0,
                expander_ratio: 2.5,
                expander_attack_ms: 4.0,
                expander_release_ms: 160.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: false,
                atk_stage1: AtkExpanderParams {
                    enabled: true,
                    attack_ms: 2.0,
                    release_ms: 95.0,
                    threshold_db: -44.0,
                    slope: 6.5,
                    softness: 0.92,
                },
                atk_stage2: AtkExpanderParams {
                    enabled: true,
                    attack_ms: 6.0,
                    release_ms: 100.0,
                    threshold_db: -42.0,
                    slope: 3.5,
                    softness: 1.0,
                },
            },
            Preset::Strong => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 0.96,
                neural_engine: NeuralEngine::DeepFilterNet3,
                dfnet3_atten_lim_db: 48.0,
                spectral_strength: 0.0,
                de_hiss_lpf_enabled: false,
                auto_level_enabled: false,
                living_auto_threshold: true,
                hold_ms: 220.0,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -42.0,
                expander_ratio: 3.2,
                expander_attack_ms: 3.0,
                expander_release_ms: 135.0,
                expander_mode: ExpanderMode::Standard,
                atk_before_rnnoise: false,
                atk_stage1: AtkExpanderParams {
                    enabled: true,
                    attack_ms: 2.0,
                    release_ms: 85.0,
                    threshold_db: -42.0,
                    slope: 9.0,
                    softness: 0.85,
                },
                atk_stage2: AtkExpanderParams {
                    enabled: true,
                    attack_ms: 5.0,
                    release_ms: 100.0,
                    threshold_db: -40.0,
                    slope: 4.5,
                    softness: 0.95,
                },
            },
            Preset::Atk => DspParams {
                clean_voice_enabled: true,
                rnnoise_enabled: true,
                input_gain_db: 0.0,
                rnnoise_strength: 0.92,
                neural_engine: NeuralEngine::DeepFilterNet3,
                dfnet3_atten_lim_db: 35.0,
                spectral_strength: 0.0,
                de_hiss_lpf_enabled: false,
                auto_level_enabled: false,
                living_auto_threshold: true,
                hold_ms: 210.0,
                vad_threshold: 0.35,
                vad_grace_ms: 180.0,
                expander_threshold_db: -42.0,
                expander_ratio: 4.0,
                expander_attack_ms: 3.0,
                expander_release_ms: 135.0,
                expander_mode: ExpanderMode::AtkDual,
                atk_before_rnnoise: false,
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
    #[serde(default)]
    pub neural_engine: NeuralEngine,
    #[serde(default = "default_dfnet3_atten_lim_db")]
    pub dfnet3_atten_lim_db: f32,
    #[serde(default = "default_spectral_strength")]
    pub spectral_strength: f32,
    #[serde(default = "default_de_hiss_lpf_enabled")]
    pub de_hiss_lpf_enabled: bool,
    #[serde(default = "default_auto_level_enabled")]
    pub auto_level_enabled: bool,
    #[serde(default = "default_living_auto_threshold")]
    pub living_auto_threshold: bool,
    #[serde(default = "default_hold_ms")]
    pub hold_ms: f32,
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
    pub noise_floor_db: f32,
    pub adapted_threshold_db: f32,
    pub auto_gain_db: f32,
    pub calibration_active: bool,
    pub calibration_progress: f32,
    pub calibrated: bool,
    pub active_neural_engine: NeuralEngine,
}

/// Complete real-time Living Hybrid voice-cleaning DSP chain operating at 48 kHz.
pub struct DspChain {
    hpf: BiquadHpf,
    lpf: BiquadLpf,
    spectral: SpectralDenoiser,
    denoiser: Denoiser,
    dfnet3: Option<Box<DfNet3Denoiser>>,
    living_floor: LivingFloorTracker,
    expander: DownwardExpander,
    atk_stage1: AtkExpander,
    atk_stage2: AtkExpander,
    leveler: SpeechAutoLeveler,
    last_vad_prob: f32,
    was_neural_engine: Option<NeuralEngine>,
    was_spectral_active: bool,
    was_atk_mode: bool,
}

impl DspChain {
    /// Creates a new Living Hybrid DSP chain initialized for 48 kHz mono audio.
    pub fn new() -> Self {
        let fs = DSP_SAMPLE_RATE as f32;
        Self {
            hpf: BiquadHpf::new(HPF_CUTOFF_HZ, fs),
            lpf: BiquadLpf::new(LPF_DEHISS_HZ, fs),
            spectral: SpectralDenoiser::new(),
            denoiser: Denoiser::new(),
            dfnet3: None,
            living_floor: LivingFloorTracker::new(),
            expander: DownwardExpander::new(fs),
            atk_stage1: AtkExpander::new(fs),
            atk_stage2: AtkExpander::new(fs),
            leveler: SpeechAutoLeveler::new(),
            last_vad_prob: 0.0,
            was_neural_engine: None,
            was_spectral_active: false,
            was_atk_mode: false,
        }
    }

    /// Zero-alloc swap to install a lazily initialized `DeepFilterNet3` model.
    /// Returns any previously installed model so it can be dropped off the RT thread.
    pub fn install_dfnet3(&mut self, mut model: Box<DfNet3Denoiser>) -> Option<Box<DfNet3Denoiser>> {
        model.flush_silence();
        self.dfnet3.replace(model)
    }

    /// Recovers the installed `DeepFilterNet3` model (e.g., across device restarts).
    pub fn take_dfnet3(&mut self) -> Option<Box<DfNet3Denoiser>> {
        if self.was_neural_engine == Some(NeuralEngine::DeepFilterNet3) {
            self.was_neural_engine = None;
        }
        self.dfnet3.take()
    }

    #[inline]
    pub fn has_dfnet3(&self) -> bool {
        self.dfnet3.is_some()
    }

    /// Resets all filter, spectral, RNNoise, DFNet3, living tracker, expander, and AGC state.
    pub fn reset(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.spectral.reset();
        self.denoiser.reset();
        if let Some(df3) = self.dfnet3.as_mut() {
            df3.flush_silence();
        }
        self.living_floor.reset();
        self.expander.reset();
        self.atk_stage1.reset();
        self.atk_stage2.reset();
        self.leveler.reset();
        self.last_vad_prob = 0.0;
        self.was_neural_engine = None;
        self.was_spectral_active = false;
        self.was_atk_mode = false;
    }

    /// Starts a 2.0-second noise-floor calibration capture (zero allocations).
    pub fn start_calibration(&mut self) {
        self.spectral.start_calibration();
        self.living_floor.reset();
    }

    /// Clears any locked calibration fingerprint and returns to pure auto-tracking.
    pub fn reset_calibration(&mut self) {
        self.spectral.reset_calibration();
        self.living_floor.reset();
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
        let mut adapted_threshold_db = params.expander_threshold_db;
        let mut auto_gain_db = 0.0_f32;
        let mut spectral_info = SpectralFrameInfo {
            reduction_db: 0.0,
            noise_floor_db: self.spectral.noise_floor_db(),
            calibration_active: self.spectral.calibration_active(),
            calibration_progress: self.spectral.calibration_progress(),
            calibrated: self.spectral.is_calibrated(),
        };

        let mut active_neural_engine = NeuralEngine::Rnnoise;

        if params.clean_voice_enabled {
            let spectral_active = params.spectral_strength > 1e-4 || self.spectral.calibration_active();
            let neural_enabled = params.rnnoise_enabled
                && (params.neural_engine == NeuralEngine::DeepFilterNet3
                    || params.rnnoise_strength > 1e-4);

            // Strict mutual exclusion: only ONE neural engine runs per 480-sample frame.
            // If Studio (DFNet3) is requested while lazily initializing, seamlessly fall
            // back to Fast (RNNoise) until `install_dfnet3()` completes.
            let desired_engine = if !neural_enabled {
                None
            } else if params.neural_engine == NeuralEngine::DeepFilterNet3 && self.dfnet3.is_some()
            {
                Some(NeuralEngine::DeepFilterNet3)
            } else {
                Some(NeuralEngine::Rnnoise)
            };

            let switching_engine = desired_engine.is_some() && desired_engine != self.was_neural_engine;
            let entering_from_off = desired_engine.is_some() && self.was_neural_engine.is_none();
            let entering_spectral = spectral_active && !self.was_spectral_active;

            if entering_from_off || entering_spectral {
                self.hpf.reset();
                self.lpf.reset();
                if entering_spectral {
                    self.spectral.clear_ola();
                    self.was_spectral_active = true;
                }
            }

            if switching_engine {
                match desired_engine {
                    Some(NeuralEngine::Rnnoise) => self.denoiser.flush_silence(),
                    Some(NeuralEngine::DeepFilterNet3) => {
                        if let Some(df3) = self.dfnet3.as_mut() {
                            df3.flush_silence();
                        }
                    }
                    None => {}
                }
            }
            self.was_neural_engine = desired_engine;
            active_neural_engine = desired_engine.unwrap_or(NeuralEngine::Rnnoise);

            // 2. 80 Hz HPF + optional 14 kHz ultrasonic de-hiss LPF.
            self.hpf.process_block(samples);
            if params.de_hiss_lpf_enabled {
                self.lpf.process_block(samples);
            }

            // 3. Adaptive 481-bin Spectral MMSE-LSA Pre-Denoiser.
            let mut spec_nr_db = 0.0_f32;
            if spectral_active {
                spectral_info = self.spectral.process_frame(
                    samples,
                    params.spectral_strength,
                    self.last_vad_prob,
                );
                spec_nr_db = spectral_info.reduction_db;
            } else {
                self.was_spectral_active = false;
            }

            // 4 & 5. Mutually exclusive neural core (RNNoise OR DeepFilterNet3) + Living Hybrid gate.
            let rnn_nr_db: f32;
            let mut gate_gr_db = 0.0_f32;
            let fallback_floor_db = self.living_floor.noise_floor_db();
            let rnnoise_fallback_mix = if params.neural_engine == NeuralEngine::DeepFilterNet3 {
                params.rnnoise_strength.clamp(0.85, 1.0)
            } else {
                params.rnnoise_strength
            };

            let run_neural = |denoiser: &mut Denoiser,
                              dfnet3: &mut Option<Box<DfNet3Denoiser>>,
                              buf: &mut [f32; RNNOISE_FRAME_SIZE]|
             -> (f32, f32) {
                let (v, r) = match desired_engine {
                    Some(NeuralEngine::Rnnoise) => {
                        let info = denoiser.process_frame(buf, rnnoise_fallback_mix);
                        (info.vad_prob, info.reduction_db)
                    }
                    Some(NeuralEngine::DeepFilterNet3) => {
                        if let Some(df3) = dfnet3.as_mut() {
                            let info = df3.process_frame(buf, params.dfnet3_atten_lim_db);
                            (info.vad_prob, info.reduction_db)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    None => {
                        // Fallback speech likelihood when AI is bypassed (Light mode).
                        let est_vad = if input_db > (fallback_floor_db + 10.0) {
                            0.75
                        } else {
                            0.0
                        };
                        (est_vad, 0.0)
                    }
                };

                if switching_engine {
                    // 1 ms linear fade-in guarantees click-free live engine switching.
                    for (i, s) in buf.iter_mut().take(48).enumerate() {
                        *s *= (i as f32 + 1.0) / 48.0;
                    }
                }
                (v, r)
            };

            let frame_rms_db = |buf: &[f32; RNNOISE_FRAME_SIZE]| -> f32 {
                let mut sq = 0.0_f64;
                for &s in buf.iter() {
                    sq += (s as f64) * (s as f64);
                }
                linear_to_db((sq / RNNOISE_FRAME_SIZE as f64).sqrt() as f32)
            };

            match params.expander_mode {
                ExpanderMode::AtkDual => {
                    if !self.was_atk_mode {
                        self.atk_stage1.reset();
                        self.atk_stage2.reset();
                        self.was_atk_mode = true;
                    }

                    // Margin above residual noise floor scales gently with spectral strength.
                    let margin1 = 5.5 + 2.0 * params.spectral_strength;
                    let margin2 = 4.0 + 1.5 * params.spectral_strength;
                    let max_atten1 = -28.0 - 12.0 * params.spectral_strength;
                    let max_atten2 = -20.0 - 10.0 * params.spectral_strength;

                    if params.atk_before_rnnoise {
                        // Manual pre-RNNoise order (e.g. Equalizer APO workflow).
                        let pre_db = frame_rms_db(samples);
                        self.living_floor.update(pre_db, self.last_vad_prob);
                        let (t1, t2) = if params.living_auto_threshold {
                            let dyn1 = self.living_floor.threshold_db(margin1);
                            let dyn2 = self.living_floor.threshold_db(margin2);
                            adapted_threshold_db = dyn1;
                            (Some(dyn1), Some(dyn2))
                        } else {
                            adapted_threshold_db = params.atk_stage1.threshold_db;
                            (None, None)
                        };
                        gate_gr_db += self.atk_stage1.process_block_living(
                            samples,
                            &params.atk_stage1,
                            t1,
                            params.hold_ms,
                            max_atten1,
                            self.last_vad_prob,
                        );
                        gate_gr_db += self.atk_stage2.process_block_living(
                            samples,
                            &params.atk_stage2,
                            t2,
                            params.hold_ms,
                            max_atten2,
                            self.last_vad_prob,
                        );
                        let (v, r) = run_neural(&mut self.denoiser, &mut self.dfnet3, samples);
                        vad_prob = v;
                        rnn_nr_db = r;
                    } else {
                        // Living Hybrid default: Spectral -> (RNNoise | DFNet3) -> Living Dual ATK.
                        let (v, r) = run_neural(&mut self.denoiser, &mut self.dfnet3, samples);
                        vad_prob = v;
                        rnn_nr_db = r;

                        let post_db = frame_rms_db(samples);
                        self.living_floor.update(post_db, vad_prob);
                        let (t1, t2) = if params.living_auto_threshold {
                            let dyn1 = self.living_floor.threshold_db(margin1);
                            let dyn2 = self.living_floor.threshold_db(margin2);
                            adapted_threshold_db = dyn1;
                            (Some(dyn1), Some(dyn2))
                        } else {
                            adapted_threshold_db = params.atk_stage1.threshold_db;
                            (None, None)
                        };
                        gate_gr_db += self.atk_stage1.process_block_living(
                            samples,
                            &params.atk_stage1,
                            t1,
                            params.hold_ms,
                            max_atten1,
                            vad_prob,
                        );
                        gate_gr_db += self.atk_stage2.process_block_living(
                            samples,
                            &params.atk_stage2,
                            t2,
                            params.hold_ms,
                            max_atten2,
                            vad_prob,
                        );
                    }
                }
                ExpanderMode::Standard => {
                    self.was_atk_mode = false;
                    let (v, r) = run_neural(&mut self.denoiser, &mut self.dfnet3, samples);
                    vad_prob = v;
                    rnn_nr_db = r;

                    let post_db = frame_rms_db(samples);
                    self.living_floor.update(post_db, vad_prob);

                    let thr_db = if params.living_auto_threshold {
                        let dyn_thr = self.living_floor.threshold_db(6.0);
                        adapted_threshold_db = dyn_thr;
                        dyn_thr
                    } else {
                        adapted_threshold_db = params.expander_threshold_db;
                        params.expander_threshold_db
                    };

                    gate_gr_db = self.expander.process_block_living(
                        samples,
                        thr_db,
                        params.expander_ratio,
                        params.expander_attack_ms,
                        params.expander_release_ms,
                        params.hold_ms,
                        vad_prob,
                    );
                }
            }

            self.last_vad_prob = vad_prob;

            // 6. Speech-Only Auto-Leveler (never boosts silence or noise floor).
            auto_gain_db = self.leveler.process_frame(
                samples,
                params.auto_level_enabled,
                vad_prob,
                self.living_floor.noise_floor_db(),
            );

            noise_reduction_db = (spec_nr_db + rnn_nr_db + gate_gr_db).clamp(0.0, 60.0);
        } else {
            self.was_neural_engine = None;
            self.was_spectral_active = false;
            self.was_atk_mode = false;
            self.last_vad_prob = 0.0;
        }

        // 7. Soft limiter / safety clip always active to guarantee <= 0 dBFS.
        SoftLimiter::process_block(samples);

        // Output RMS measurement.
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
            noise_floor_db: spectral_info.noise_floor_db,
            adapted_threshold_db,
            auto_gain_db,
            calibration_active: spectral_info.calibration_active,
            calibration_progress: spectral_info.calibration_progress,
            calibrated: spectral_info.calibrated,
            active_neural_engine,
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
        let mut balanced = Preset::Balanced.params();
        balanced.neural_engine = NeuralEngine::Rnnoise;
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
        let mut expander = DownwardExpander::new(DSP_SAMPLE_RATE as f32);
        let mut rng = XorShift32::new(0xE89A_4D32);
        let thr_db = -42.0_f32;
        let ratio = 4.0_f32;
        let attack_ms = 4.0_f32;
        let release_ms = 140.0_f32;

        // 1. Low-level -58 dBFS noise floor (settle release over 1.2 s)
        let floor_amp = db_to_linear(-58.0);
        let mut floor = vec![0.0_f32; 57_600];
        for s in floor.iter_mut() {
            *s = rng.next_f32() * floor_amp;
        }
        let floor_in_rms = rms(&floor[36_000..]);
        let _gr = expander.process_block(&mut floor, thr_db, ratio, attack_ms, release_ms);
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
        let _gr2 = expander.process_block(&mut loud, thr_db, ratio, attack_ms, release_ms);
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
        let _ = expander.process_block(&mut bad, thr_db, ratio, attack_ms, release_ms);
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
        let mut params = Preset::Balanced.params();
        params.neural_engine = NeuralEngine::Rnnoise;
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
            floor_suppression_db > 18.0,
            "Expected > 18 dB end-to-end noise floor suppression, got {floor_suppression_db:.2} dB"
        );

        let sp_slice = (85 * RNNOISE_FRAME_SIZE)..(125 * RNNOISE_FRAME_SIZE);
        let sp_in = rms(&input_all[sp_slice.clone()]);
        let sp_out = rms(&output_all[sp_slice]);
        let sp_delta_db = 20.0 * (sp_out / sp_in.max(1e-9)).log10();

        assert!(
            sp_delta_db > -3.5,
            "Expected speech preserved in full chain (>-3.5 dB), got in={sp_in:.4}, out={sp_out:.4} ({sp_delta_db:+.2} dB)"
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
            params.neural_engine = NeuralEngine::Rnnoise;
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
                floor_atten_db > 20.0,
                "Order atk_before={atk_before}: expected > 20 dB floor suppression, got {floor_atten_db:.2} dB"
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

    // -----------------------------------------------------------------------
    // Pass 2 — Brutal Real-World Acoustic Torture Benchmarks
    // -----------------------------------------------------------------------

    /// High-frequency energy probe (> 5 kHz via 1st-order high-pass proxy) to measure
    /// residual white-noise hiss *while the speaker is actively talking*.
    fn high_band_rms(samples: &[f32]) -> f32 {
        let mut hpf = BiquadHpf::new(5_000.0, DSP_SAMPLE_RATE as f32);
        let mut copy = samples.to_vec();
        hpf.process_block(&mut copy);
        let settle = copy.len().min(960);
        rms(&copy[settle..])
    }

    #[test]
    fn torture_heavy_headset_preamp_hiss_plus_speech() {
        // Simulates a noisy 3.5 mm headset preamp: -24 dBFS loud broadband white noise
        // with -18 dBFS speech (+6 dB raw SNR) across Fast (RNNoise) presets.
        for &(name, preset, spectral, lpf, min_floor_db, min_hf_during_speech_db) in &[
            ("Balanced", Preset::Balanced, 0.0_f32, false, 18.0_f32, 12.0_f32),
            ("Strong", Preset::Strong, 0.30_f32, true, 35.0_f32, 22.0_f32),
            ("ATK", Preset::Atk, 0.20_f32, false, 28.0_f32, 18.0_f32),
        ] {
            let mut chain = DspChain::new();
            let mut params = preset.params();
            params.neural_engine = NeuralEngine::Rnnoise;
            params.spectral_strength = spectral;
            params.de_hiss_lpf_enabled = lpf;
            let mut rng = XorShift32::new(0xDEAD_BEEF);

            // White noise RMS = amp / sqrt(3). Target -24 dBFS (rms = 0.0631 -> amp = 0.109).
            let noise_amp = db_to_linear(-24.0) * 3.0_f32.sqrt();
            let total_frames = 340; // 3.4 s: [0..100) noise, [100..220) speech+noise, [220..340) noise
            let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.35);

            let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);

            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                for (i, s) in frame.iter_mut().enumerate() {
                    let n = rng.next_f32() * noise_amp;
                    let v = if (100..220).contains(&f) {
                        speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    voice_only.push(v);
                    *s = v + n;
                }
                in_all.extend_from_slice(&frame);
                let m = chain.process_frame_480(&mut frame, &params);
                assert!(m.output_db.is_finite() && m.noise_floor_db.is_finite());
                out_all.extend_from_slice(&frame);
            }

            assert!(out_all.iter().all(|s| s.is_finite()));
            assert!(max_abs(&out_all) <= 1.0);

            // 1. Trailing silence noise suppression (after hold releases).
            let floor_rng = (280 * RNNOISE_FRAME_SIZE)..(340 * RNNOISE_FRAME_SIZE);
            let floor_in = rms(&in_all[floor_rng.clone()]);
            let floor_out = rms(&out_all[floor_rng]);
            let floor_atten_db = 20.0 * (floor_in / floor_out.max(1e-9)).log10();

            // 2. High-frequency hiss (> 5 kHz) suppression *DURING active speech*!
            let sp_rng = (125 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE);
            let hf_in = high_band_rms(&in_all[sp_rng.clone()]);
            let hf_out = high_band_rms(&out_all[sp_rng.clone()]);
            let hf_during_speech_db = 20.0 * (hf_in / hf_out.max(1e-9)).log10();

            // 3. Speech preservation (compared against clean voice_only RMS).
            let clean_sp_rms = rms(&voice_only[sp_rng.clone()]);
            let out_sp_rms = rms(&out_all[sp_rng]);
            let sp_delta_db = 20.0 * (out_sp_rms / clean_sp_rms.max(1e-9)).log10();

            println!(
                "[Torture:HeavyHiss:{name}] floor_atten={floor_atten_db:.2} dB | hf_hiss_during_speech={hf_during_speech_db:.2} dB | speech_vs_clean={sp_delta_db:+.2} dB | peak={:.4}",
                max_abs(&out_all)
            );

            assert!(
                floor_atten_db >= min_floor_db,
                "{name}: expected >= {min_floor_db} dB floor suppression on -24 dBFS hiss, got {floor_atten_db:.2} dB"
            );
            assert!(
                hf_during_speech_db >= min_hf_during_speech_db,
                "{name}: expected >= {min_hf_during_speech_db} dB HF hiss suppression during speech, got {hf_during_speech_db:.2} dB"
            );
            assert!(
                sp_delta_db > -3.5 && sp_delta_db < 9.0,
                "{name}: speech level drifted out of healthy bounds: {sp_delta_db:+.2} dB"
            );
        }
    }

    #[test]
    fn torture_quiet_headset_negative_snr_no_word_chopping() {
        // Quiet speaker (-34 dBFS voice) buried in LOUD preamp hiss (-30 dBFS, -4 dB raw SNR!)
        // with opt-in Speech-Only Auto-Leveler enabled.
        for &(name, preset, spectral, lpf) in &[
            ("Balanced", Preset::Balanced, 0.0_f32, false),
            ("Strong", Preset::Strong, 0.30_f32, true),
            ("ATK", Preset::Atk, 0.20_f32, false),
        ] {
            let mut chain = DspChain::new();
            let mut params = preset.params();
            params.neural_engine = NeuralEngine::Rnnoise;
            params.auto_level_enabled = true;
            params.spectral_strength = spectral;
            params.de_hiss_lpf_enabled = lpf;
            let mut rng = XorShift32::new(0x50F7_A1CE);

            let noise_amp = db_to_linear(-30.0) * 3.0_f32.sqrt();
            // Speech RMS ~ -34 dBFS (~0.020 RMS -> amp ~ 0.055 for speech_proxy).
            let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.055);
            let total_frames = 320; // [0..100) noise, [100..220) quiet speech + noise, [220..320) noise

            let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);

            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                for (i, s) in frame.iter_mut().enumerate() {
                    let n = rng.next_f32() * noise_amp;
                    let v = if (100..220).contains(&f) {
                        speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    voice_only.push(v);
                    *s = v + n;
                }
                in_all.extend_from_slice(&frame);
                let _ = chain.process_frame_480(&mut frame, &params);
                out_all.extend_from_slice(&frame);
            }

            // Account for pipeline delay (10 ms RNNoise + optional 10 ms Spectral).
            let delay_frames = if spectral > 1e-4 { 2 } else { 1 };
            let onset_in = rms(&voice_only[(100 * RNNOISE_FRAME_SIZE)..(108 * RNNOISE_FRAME_SIZE)]);
            let onset_out = rms(&out_all[((100 + delay_frames) * RNNOISE_FRAME_SIZE)..((108 + delay_frames) * RNNOISE_FRAME_SIZE)]);
            let onset_delta_db = 20.0 * (onset_out / onset_in.max(1e-9)).log10();

            let body_in = rms(&voice_only[(130 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE)]);
            let body_out = rms(&out_all[((130 + delay_frames) * RNNOISE_FRAME_SIZE)..((215 + delay_frames) * RNNOISE_FRAME_SIZE)]);
            let body_delta_db = 20.0 * (body_out / body_in.max(1e-9)).log10();

            let tail_in = rms(&in_all[(270 * RNNOISE_FRAME_SIZE)..(320 * RNNOISE_FRAME_SIZE)]);
            let tail_out = rms(&out_all[(270 * RNNOISE_FRAME_SIZE)..(320 * RNNOISE_FRAME_SIZE)]);
            let tail_atten_db = 20.0 * (tail_in / tail_out.max(1e-9)).log10();

            println!(
                "[Torture:QuietVoice:{name}] onset_delta={onset_delta_db:+.2} dB | body_delta={body_delta_db:+.2} dB | tail_atten={tail_atten_db:.2} dB"
            );

            assert!(
                onset_delta_db > -6.0,
                "{name}: word onset was chopped on quiet mic! onset_delta={onset_delta_db:+.2} dB"
            );
            assert!(
                body_delta_db > -4.0,
                "{name}: quiet speech body was overly attenuated! body_delta={body_delta_db:+.2} dB"
            );
            let min_tail_db = match name {
                "Balanced" => 5.0,
                "ATK" => 15.0,
                _ => 20.0,
            };
            assert!(
                tail_atten_db > min_tail_db,
                "{name}: expected > {min_tail_db} dB silence suppression on -30 dBFS hiss, got {tail_atten_db:.2} dB"
            );
        }
    }

    #[test]
    fn torture_living_adaptation_to_sudden_fan_noise() {
        // Noise jumps +16 dB mid-call (quiet room -48 dBFS -> loud AC/fan -32 dBFS for 5.0 s,
        // matching the speech-safe 4.0 s min-stats horizon), then drops back to -48 dBFS.
        let mut chain = DspChain::new();
        let mut params = Preset::Balanced.params();
        params.neural_engine = NeuralEngine::Rnnoise;
        params.spectral_strength = 0.50;
        let mut rng = XorShift32::new(0xFA11_2026);

        let quiet_amp = db_to_linear(-48.0) * 3.0_f32.sqrt();
        let loud_amp = db_to_linear(-32.0) * 3.0_f32.sqrt();

        let total_frames = 760; // [0..80) quiet, [80..580) loud fan (5.0s), [580..760) quiet again
        let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut floor_before = -96.0_f32;
        let mut floor_during_fan = -96.0_f32;
        let mut floor_after = -96.0_f32;

        for f in 0..total_frames {
            let amp = if (80..580).contains(&f) {
                loud_amp
            } else {
                quiet_amp
            };
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                *s = rng.next_f32() * amp;
            }
            in_all.extend_from_slice(&frame);
            let m = chain.process_frame_480(&mut frame, &params);
            if f == 75 {
                floor_before = m.noise_floor_db;
            } else if f == 570 {
                floor_during_fan = m.noise_floor_db;
            } else if f == 755 {
                floor_after = m.noise_floor_db;
            }
            out_all.extend_from_slice(&frame);
        }

        let fan_settled = (510 * RNNOISE_FRAME_SIZE)..(575 * RNNOISE_FRAME_SIZE);
        let fan_atten_db =
            20.0 * (rms(&in_all[fan_settled.clone()]) / rms(&out_all[fan_settled]).max(1e-9)).log10();

        println!(
            "[Torture:LivingAdapt] floor: before={floor_before:.1} dB -> fan={floor_during_fan:.1} dB -> after={floor_after:.1} dB | fan_atten={fan_atten_db:.2} dB"
        );

        assert!(
            floor_during_fan > floor_before + 10.0,
            "Expected spectral floor to track upward when fan turned on: before={floor_before:.1}, fan={floor_during_fan:.1}"
        );
        assert!(
            floor_after < floor_during_fan - 10.0,
            "Expected spectral floor to track back down when fan turned off: fan={floor_during_fan:.1}, after={floor_after:.1}"
        );
        assert!(
            fan_atten_db > 18.0,
            "Expected > 18 dB suppression once adapted to sudden fan noise, got {fan_atten_db:.2} dB"
        );
    }

    #[test]
    fn torture_2s_calibration_with_accidental_speech_outlier() {
        let mut spec = SpectralDenoiser::new();
        let mut rng = XorShift32::new(0xCA11_B4A7);
        let noise_amp = db_to_linear(-28.0) * 3.0_f32.sqrt();
        let cough = speech_proxy(25 * RNNOISE_FRAME_SIZE, 0.40);

        spec.start_calibration();
        for f in 0..CALIBRATION_FRAMES {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let n = rng.next_f32() * noise_amp;
                let burst = if (70..95).contains(&f) {
                    cough[(f - 70) as usize * RNNOISE_FRAME_SIZE + i]
                } else {
                    0.0
                };
                *s = n + burst;
            }
            let _ = spec.process_frame(&mut frame, 0.85, 0.0);
        }

        assert!(spec.is_calibrated());
        let measured_floor = spec.noise_floor_db();

        // Measure standalone spectral suppression on pure -28 dBFS white noise.
        let mut in_buf = Vec::new();
        let mut out_buf = Vec::new();
        for _ in 0..60 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                *s = rng.next_f32() * noise_amp;
            }
            in_buf.extend_from_slice(&frame);
            let _ = spec.process_frame(&mut frame, 0.85, 0.0);
            out_buf.extend_from_slice(&frame);
        }
        let atten_db = 20.0
            * (rms(&in_buf[10 * RNNOISE_FRAME_SIZE..])
                / rms(&out_buf[10 * RNNOISE_FRAME_SIZE..]).max(1e-9))
            .log10();

        println!(
            "[Torture:Calibrate] measured_floor={measured_floor:.2} dBFS (true=-28.0) | standalone_spectral_atten={atten_db:.2} dB"
        );

        assert!(
            (measured_floor - (-28.0)).abs() < 3.5,
            "Outlier cough corrupted calibrated noise floor! measured={measured_floor:.2} dBFS"
        );
        assert!(
            atten_db > 15.0,
            "Expected > 15 dB standalone musical spectral suppression after calibration, got {atten_db:.2} dB"
        );
    }

    #[test]
    fn torture_speech_only_auto_leveler_never_boosts_hiss() {
        let mut agc = SpeechAutoLeveler::new();
        let mut rng = XorShift32::new(0xA6C0_5555);
        let noise_amp = db_to_linear(-40.0) * 3.0_f32.sqrt();

        // 1. 2 seconds of hiss/silence (vad_prob = 0.0): gain must NEVER rise above 0 dB!
        for _ in 0..200 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                *s = rng.next_f32() * noise_amp;
            }
            let g = agc.process_frame(&mut frame, true, 0.05, -40.0);
            assert!(
                g <= 0.05,
                "Auto-leveler boosted silence/hiss! gain={g:+.2} dB"
            );
        }

        // 2. 2 seconds of quiet speech (-34 dBFS, vad_prob = 0.92): should smoothly lift!
        let quiet_speech = speech_proxy(200 * RNNOISE_FRAME_SIZE, 0.055);
        let mut last_gain = 0.0_f32;
        for f in 0..200 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            frame.copy_from_slice(
                &quiet_speech[f * RNNOISE_FRAME_SIZE..(f + 1) * RNNOISE_FRAME_SIZE],
            );
            last_gain = agc.process_frame(&mut frame, true, 0.92, -55.0);
            assert!(max_abs(&frame) <= 1.0);
        }

        println!("[Torture:AGC] Quiet speech lift: {last_gain:+.2} dB (silence boost: 0.00 dB)");
        assert!(
            last_gain > 5.0 && last_gain <= 14.0,
            "Expected quiet speech to lift smoothly by +5..+14 dB, got {last_gain:+.2} dB"
        );
    }

    #[test]
    fn torture_hold_prevents_syllable_chopping() {
        // Two spoken bursts separated by a 120 ms quiet pause (< 220 ms hold time).
        // Verify gain stays open cleanly across the 120 ms pause without choking the 2nd syllable!
        let mut atk = AtkExpander::new(DSP_SAMPLE_RATE as f32);
        let params = AtkExpanderParams::stage1_default();

        let burst = sine_wave(440.0, db_to_linear(-20.0), 4_800); // 100 ms
        let soft_pause = sine_wave(440.0, db_to_linear(-50.0), 5_760); // 120 ms soft tail/pause
        let mut sig = Vec::new();
        sig.extend_from_slice(&burst);
        sig.extend_from_slice(&soft_pause);
        sig.extend_from_slice(&burst);

        let pause_in_rms = rms(&sig[4_800..(4_800 + 5_760)]);
        let _ = atk.process_block_living(&mut sig, &params, Some(-38.0), 220.0, -36.0, 0.0);
        let pause_out_rms = rms(&sig[4_800..(4_800 + 5_760)]);
        let pause_drop_db = 20.0 * (pause_in_rms / pause_out_rms.max(1e-9)).log10();

        println!("[Torture:Hold] 120 ms inter-syllable pause drop: {pause_drop_db:.3} dB (hold=220 ms)");
        assert!(
            pause_drop_db < 0.5,
            "Expected < 0.5 dB drop during 120 ms pause inside 220 ms hold window, got {pause_drop_db:.2} dB"
        );
    }

    #[test]
    fn torture_keyboard_click_does_not_hold_gate_open() {
        // Sharp 1.5 ms keyboard click during quiet room noise must NOT latch the 220 ms hold!
        let mut atk = AtkExpander::new(DSP_SAMPLE_RATE as f32);
        let params = AtkExpanderParams::stage1_default();
        let mut rng = XorShift32::new(0xC11C_1234);

        // Settle gate on -55 dBFS noise for 500 ms.
        let mut settle = vec![0.0_f32; 24_000];
        let noise_amp = db_to_linear(-55.0) * 3.0_f32.sqrt();
        for s in settle.iter_mut() {
            *s = rng.next_f32() * noise_amp;
        }
        let _ = atk.process_block_living(&mut settle, &params, Some(-38.0), 220.0, -36.0, 0.0);

        // Inject a sharp 1.5 ms (72-sample) click followed by 150 ms of -55 dBFS noise.
        let mut test_sig = vec![0.0_f32; 7_200];
        for (i, s) in test_sig.iter_mut().enumerate() {
            *s = if i < 72 {
                0.35 * ((i as f32 * 0.4).sin())
            } else {
                rng.next_f32() * noise_amp
            };
        }
        let noise_in = rms(&test_sig[3_600..]);
        let _ = atk.process_block_living(&mut test_sig, &params, Some(-38.0), 220.0, -36.0, 0.0);
        let noise_out = rms(&test_sig[3_600..]);
        let post_click_atten_db = 20.0 * (noise_in / noise_out.max(1e-9)).log10();

        println!("[Torture:ClickGuard] Post-click noise attenuation (75-150 ms after 1.5 ms click): {post_click_atten_db:.2} dB");
        assert!(
            post_click_atten_db > 15.0,
            "Keyboard click falsely latched the 220 ms hold open! post_click_atten={post_click_atten_db:.2} dB"
        );
    }

    #[test]
    fn torture_colored_pink_noise_plus_60hz_hum() {
        // Non-white noise: heavy 60 Hz mains hum (-22 dBFS) + pink room noise (-28 dBFS) + speech.
        let mut chain = DspChain::new();
        let mut params = Preset::Strong.params();
        params.neural_engine = NeuralEngine::Rnnoise;
        params.spectral_strength = 0.30;
        params.de_hiss_lpf_enabled = true;
        let mut rng = XorShift32::new(0x60A2_B11B);
        let fs = DSP_SAMPLE_RATE as f32;

        let total_frames = 340;
        let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.30);
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        let mut b2 = 0.0_f32;

        let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);

        for f in 0..total_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let sample_idx = f * RNNOISE_FRAME_SIZE + i;
                let t = sample_idx as f32 / fs;
                let hum = db_to_linear(-22.0) * (2.0 * PI * 60.0 * t).sin();
                // Paul Kellet pink noise approximation.
                let white = rng.next_f32();
                b0 = 0.99765 * b0 + white * 0.0990460;
                b1 = 0.96300 * b1 + white * 0.2965164;
                b2 = 0.57000 * b2 + white * 1.0526913;
                let pink = (b0 + b1 + b2 + white * 0.1848) * 0.015;
                let v = if (100..220).contains(&f) {
                    speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                } else {
                    0.0
                };
                voice_only.push(v);
                *s = v + hum + pink;
            }
            in_all.extend_from_slice(&frame);
            let _ = chain.process_frame_480(&mut frame, &params);
            out_all.extend_from_slice(&frame);
        }

        let floor_rng = (280 * RNNOISE_FRAME_SIZE)..(340 * RNNOISE_FRAME_SIZE);
        let floor_atten_db =
            20.0 * (rms(&in_all[floor_rng.clone()]) / rms(&out_all[floor_rng]).max(1e-9)).log10();

        let sp_rng = (125 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE);
        let sp_delta_db =
            20.0 * (rms(&out_all[sp_rng.clone()]) / rms(&voice_only[sp_rng]).max(1e-9)).log10();

        println!(
            "[Torture:Hum+Pink] floor_atten={floor_atten_db:.2} dB | speech_vs_clean={sp_delta_db:+.2} dB | peak={:.4}",
            max_abs(&out_all)
        );

        assert!(
            floor_atten_db > 32.0,
            "Expected > 32 dB hum+pink suppression, got {floor_atten_db:.2} dB"
        );
        assert!(
            sp_delta_db > -5.0 && sp_delta_db < 9.0,
            "Speech drifted out of healthy bounds under hum+pink: {sp_delta_db:+.2} dB"
        );
    }

    #[test]
    fn torture_preset_monotonic_matrix() {
        // Side-by-side matrix across all 4 Fast (RNNoise) presets on identical -26 dBFS hiss + speech.
        let presets = [
            ("Light", Preset::Light, 0.0_f32, false),
            ("Balanced", Preset::Balanced, 0.0_f32, false),
            ("ATK", Preset::Atk, 0.20_f32, false),
            ("Strong", Preset::Strong, 0.30_f32, true),
        ];
        let noise_amp = db_to_linear(-26.0) * 3.0_f32.sqrt();
        let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.25);

        let mut hf_scores = Vec::new();
        for &(name, preset, spectral, lpf) in &presets {
            let mut chain = DspChain::new();
            let mut params = preset.params();
            params.neural_engine = NeuralEngine::Rnnoise;
            params.spectral_strength = spectral;
            params.de_hiss_lpf_enabled = lpf;
            let mut rng = XorShift32::new(0x0A74_1000);

            let total_frames = 340;
            let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);

            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                for (i, s) in frame.iter_mut().enumerate() {
                    let n = rng.next_f32() * noise_amp;
                    let v = if (100..220).contains(&f) {
                        speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    voice_only.push(v);
                    *s = v + n;
                }
                in_all.extend_from_slice(&frame);
                let _ = chain.process_frame_480(&mut frame, &params);
                out_all.extend_from_slice(&frame);
            }

            let floor_rng = (280 * RNNOISE_FRAME_SIZE)..(340 * RNNOISE_FRAME_SIZE);
            let floor_atten =
                20.0 * (rms(&in_all[floor_rng.clone()]) / rms(&out_all[floor_rng]).max(1e-9)).log10();

            let sp_rng = (125 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE);
            let hf_atten = 20.0
                * (high_band_rms(&in_all[sp_rng.clone()])
                    / high_band_rms(&out_all[sp_rng.clone()]).max(1e-9))
                .log10();
            let sp_delta =
                20.0 * (rms(&out_all[sp_rng.clone()]) / rms(&voice_only[sp_rng]).max(1e-9)).log10();

            println!(
                "[Matrix:{name:<8}] floor_atten={floor_atten:5.2} dB | hf_during_speech={hf_atten:5.2} dB | speech_delta={sp_delta:+5.2} dB"
            );
            hf_scores.push((name, floor_atten, hf_atten, sp_delta));
        }

        // Balanced must stay natural while clearing >= 12 dB HF hiss; Strong must reach
        // >= 22 dB and clearly outperform Balanced on during-speech HF hiss.
        let bal_hf = hf_scores[1].2;
        let strong_hf = hf_scores[3].2;
        assert!(bal_hf >= 12.0, "Balanced HF during speech too low: {bal_hf:.2} dB");
        assert!(strong_hf >= 22.0, "Strong HF during speech too low: {strong_hf:.2} dB");
        assert!(
            strong_hf >= bal_hf + 4.0,
            "Expected Strong HF suppression ({strong_hf:.2} dB) >= Balanced + 4 dB ({bal_hf:.2} dB)"
        );
    }

    // -----------------------------------------------------------------------
    // v0.3.0 — Mutually Exclusive RNNoise vs DeepFilterNet3 Test Suite
    // -----------------------------------------------------------------------

    #[test]
    fn dfnet3_lazy_fallback_stays_on_rnnoise_until_installed() {
        let mut chain = DspChain::new();
        assert!(!chain.has_dfnet3());

        let mut params = Preset::Balanced.params();
        params.neural_engine = NeuralEngine::DeepFilterNet3;
        params.spectral_strength = 0.20;

        let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
        let speech = speech_proxy(RNNOISE_FRAME_SIZE, 0.25);
        frame.copy_from_slice(&speech);

        let meter = chain.process_frame_480(&mut frame, &params);
        assert_eq!(
            meter.active_neural_engine,
            NeuralEngine::Rnnoise,
            "Expected graceful fallback to RNNoise before DFNet3 is lazily loaded"
        );
        assert!(frame.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[cfg(feature = "dfnet3")]
    #[test]
    fn dfnet3_mutual_exclusion_and_click_free_live_switching() {
        let mut chain = DspChain::new();
        let df3 = Box::new(DfNet3Denoiser::new().expect("DFNet3 init should succeed"));
        chain.install_dfnet3(df3);
        assert!(chain.has_dfnet3());

        let mut fast = Preset::Balanced.params();
        fast.neural_engine = NeuralEngine::Rnnoise;
        fast.spectral_strength = 0.72;

        let mut studio = Preset::Balanced.params();
        studio.neural_engine = NeuralEngine::DeepFilterNet3;
        studio.spectral_strength = 0.20;

        let speech = speech_proxy(200 * RNNOISE_FRAME_SIZE, 0.28);
        let mut rng = XorShift32::new(0xDF30_1001);
        let mut out_all = Vec::with_capacity(200 * RNNOISE_FRAME_SIZE);
        let mut prev_tail = 0.0_f32;

        for f in 0..200 {
            let active = if (f / 50) % 2 == 0 { &fast } else { &studio };
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                *s = speech[f * RNNOISE_FRAME_SIZE + i] + rng.next_f32() * 0.02;
            }
            let m = chain.process_frame_480(&mut frame, active);
            assert_eq!(
                m.active_neural_engine, active.neural_engine,
                "Frame {f}: active engine mismatch"
            );
            assert!(frame.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
            if f > 0 && f % 50 == 0 {
                // Fade-in ensures zero hard pop/step discontinuity on live switch.
                let step = (frame[0] - prev_tail).abs();
                assert!(
                    step < 0.65,
                    "Pop detected at engine switch frame {f}: step={step:.3}"
                );
            }
            prev_tail = frame[RNNOISE_FRAME_SIZE - 1];
            out_all.extend_from_slice(&frame);
        }

        // Recovering model preserves it across device restarts.
        let recovered = chain.take_dfnet3();
        assert!(recovered.is_some());
        assert!(!chain.has_dfnet3());
    }

    #[cfg(feature = "dfnet3")]
    #[test]
    fn dfnet3_heavy_headset_preamp_hiss_plus_speech() {
        let mut chain = DspChain::new();
        let df3 = Box::new(DfNet3Denoiser::new().expect("DFNet3 init should succeed"));
        chain.install_dfnet3(df3);

        // Transparent Studio Balanced defaults: spectral_strength = 0.0, atten_lim = 28 dB.
        let params = Preset::Balanced.params();
        assert_eq!(params.neural_engine, NeuralEngine::DeepFilterNet3);
        assert_eq!(params.spectral_strength, 0.0);
        assert_eq!(params.dfnet3_atten_lim_db, 28.0);

        let mut rng = XorShift32::new(0xDEAD_BEEF);
        let noise_amp = db_to_linear(-24.0) * 3.0_f32.sqrt();
        let total_frames = 340;
        let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.35);

        let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);

        for f in 0..total_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let n = rng.next_f32() * noise_amp;
                let v = if (100..220).contains(&f) {
                    speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                } else {
                    0.0
                };
                voice_only.push(v);
                *s = v + n;
            }
            in_all.extend_from_slice(&frame);
            let m = chain.process_frame_480(&mut frame, &params);
            assert_eq!(m.active_neural_engine, NeuralEngine::DeepFilterNet3);
            out_all.extend_from_slice(&frame);
        }

        let floor_rng = (280 * RNNOISE_FRAME_SIZE)..(340 * RNNOISE_FRAME_SIZE);
        let floor_atten =
            20.0 * (rms(&in_all[floor_rng.clone()]) / rms(&out_all[floor_rng]).max(1e-9)).log10();

        let sp_rng = (130 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE);
        let hf_atten = 20.0
            * (high_band_rms(&in_all[sp_rng.clone()])
                / high_band_rms(&out_all[sp_rng.clone()]).max(1e-9))
            .log10();
        let sp_delta =
            20.0 * (rms(&out_all[sp_rng.clone()]) / rms(&voice_only[sp_rng]).max(1e-9)).log10();

        println!(
            "[Studio:DFNet3:HeavyHiss] floor_atten={floor_atten:.2} dB | hf_hiss_during_speech={hf_atten:.2} dB | speech_vs_clean={sp_delta:+.2} dB | peak={:.4}",
            max_abs(&out_all)
        );

        assert!(
            floor_atten >= 24.0,
            "Studio DFNet3 expected >= 24 dB floor suppression on -24 dBFS hiss, got {floor_atten:.2} dB"
        );
        assert!(
            hf_atten >= 18.0,
            "Studio DFNet3 expected >= 18 dB HF hiss suppression during speech, got {hf_atten:.2} dB"
        );
        assert!(
            sp_delta > -3.5 && sp_delta < 2.0,
            "Studio DFNet3 speech drifted out of tight natural bounds: {sp_delta:+.2} dB"
        );
    }

    #[cfg(feature = "dfnet3")]
    #[test]
    fn dfnet3_non_stationary_keyboard_and_clutter_suppression() {
        // Compares Fast (RNNoise) vs Studio (DFNet3) on impulsive mechanical keyboard taps
        // + low-mid background clutter + room noise using transparent v0.3.1 defaults.
        let run_engine = |engine: NeuralEngine| -> (f32, f32, f32, f32) {
            let mut chain = DspChain::new();
            if engine == NeuralEngine::DeepFilterNet3 {
                chain.install_dfnet3(Box::new(DfNet3Denoiser::new().expect("DFNet3 init")));
            }
            let mut params = Preset::Balanced.params();
            params.neural_engine = engine;

            let mut rng = XorShift32::new(0xC1A7_7E12);
            let total_frames = 340;
            let room_amp = db_to_linear(-28.0) * 3.0_f32.sqrt();
            let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.35);

            let mut noise_only_in = Vec::new();
            let mut noise_only_out = Vec::new();
            let mut voice_only = Vec::new();
            let mut out_all = Vec::new();
            let mut max_vad = 0.0_f32;

            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                // Inject periodic sharp keyboard clicks every 250 ms during noise-only regions.
                let is_click_frame = (f < 95 || f >= 230) && f % 25 == 5;
                for (i, s) in frame.iter_mut().enumerate() {
                    let room = rng.next_f32() * room_amp;
                    let click = if is_click_frame && i < 140 {
                        let decay = 1.0 - (i as f32 / 140.0);
                        0.30 * decay * ((i as f32 * 0.72).sin() + 0.5 * (i as f32 * 1.41).sin())
                    } else {
                        0.0
                    };
                    let v = if (100..220).contains(&f) {
                        speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    voice_only.push(v);
                    *s = v + room + click;
                    if f >= 240 && f < 340 {
                        noise_only_in.push(room + click);
                    }
                }
                let m = chain.process_frame_480(&mut frame, &params);
                if (100..220).contains(&f) {
                    max_vad = max_vad.max(m.vad_prob);
                }
                out_all.extend_from_slice(&frame);
                if f >= 240 && f < 340 {
                    noise_only_out.extend_from_slice(&frame);
                }
            }

            let clutter_atten =
                20.0 * (rms(&noise_only_in) / rms(&noise_only_out).max(1e-9)).log10();
            let sp_rng = (130 * RNNOISE_FRAME_SIZE)..(215 * RNNOISE_FRAME_SIZE);
            let sp_delta =
                20.0 * (rms(&out_all[sp_rng.clone()]) / rms(&voice_only[sp_rng]).max(1e-9)).log10();
            let peak = max_abs(&out_all);
            (clutter_atten, sp_delta, peak, max_vad)
        };

        let (fast_atten, fast_sp, fast_pk, fast_vad) = run_engine(NeuralEngine::Rnnoise);
        let (studio_atten, studio_sp, studio_pk, studio_vad) =
            run_engine(NeuralEngine::DeepFilterNet3);

        println!(
            "[Compare:Fast   ] keyboard_clutter_atten={fast_atten:.2} dB | speech_delta={fast_sp:+.2} dB | max_vad={fast_vad:.2} | peak={fast_pk:.4}"
        );
        println!(
            "[Compare:Studio ] keyboard_clutter_atten={studio_atten:.2} dB | speech_delta={studio_sp:+.2} dB | max_vad={studio_vad:.2} | peak={studio_pk:.4}"
        );

        assert!(
            studio_atten >= 20.0,
            "Expected Studio DFNet3 >= 20 dB keyboard/clutter suppression, got {studio_atten:.2} dB"
        );
        assert!(
            studio_sp > -4.5 && studio_sp < 2.0,
            "Studio DFNet3 speech drifted out of tight natural bounds: {studio_sp:+.2} dB"
        );
        assert!(studio_pk <= 1.0 && fast_pk <= 1.0);
    }

    #[cfg(feature = "dfnet3")]
    #[test]
    fn dfnet3_quiet_voice_negative_snr_with_lsnr_vad_bridge() {
        let mut chain = DspChain::new();
        chain.install_dfnet3(Box::new(DfNet3Denoiser::new().expect("DFNet3 init")));

        let params = Preset::Balanced.params();

        let mut rng = XorShift32::new(0x50F7_A1CE);
        let noise_amp = db_to_linear(-30.0) * 3.0_f32.sqrt();
        let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.055);
        let total_frames = 320;

        let mut in_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut voice_only = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
        let mut max_vad = 0.0_f32;

        for f in 0..total_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let n = rng.next_f32() * noise_amp;
                let v = if (100..220).contains(&f) {
                    speech[(f - 100) * RNNOISE_FRAME_SIZE + i]
                } else {
                    0.0
                };
                voice_only.push(v);
                *s = v + n;
            }
            in_all.extend_from_slice(&frame);
            let m = chain.process_frame_480(&mut frame, &params);
            if (115..215).contains(&f) {
                max_vad = max_vad.max(m.vad_prob);
            }
            out_all.extend_from_slice(&frame);
        }

        // Account for ~30–40 ms DFNet3 algorithmic lookahead (no spectral block in Balanced).
        let body_in = rms(&voice_only[(130 * RNNOISE_FRAME_SIZE)..(210 * RNNOISE_FRAME_SIZE)]);
        let body_out = rms(&out_all[(134 * RNNOISE_FRAME_SIZE)..(214 * RNNOISE_FRAME_SIZE)]);
        let body_delta = 20.0 * (body_out / body_in.max(1e-9)).log10();

        let tail_in = rms(&in_all[(270 * RNNOISE_FRAME_SIZE)..(320 * RNNOISE_FRAME_SIZE)]);
        let tail_out = rms(&out_all[(270 * RNNOISE_FRAME_SIZE)..(320 * RNNOISE_FRAME_SIZE)]);
        let tail_atten = 20.0 * (tail_in / tail_out.max(1e-9)).log10();

        println!(
            "[Studio:DFNet3:QuietVoice] max_lsnr_vad={max_vad:.2} | body_delta={body_delta:+.2} dB | tail_atten={tail_atten:.2} dB"
        );

        assert!(
            max_vad > 0.5,
            "Expected LSNR->VAD bridge to detect quiet speech (>0.5), got {max_vad:.2}"
        );
        assert!(
            body_delta > -3.5 && body_delta < 2.0,
            "Studio DFNet3 speech drifted out of tight natural bounds: {body_delta:+.2} dB"
        );
        assert!(
            tail_atten >= 22.0,
            "Studio DFNet3 tail silence suppression too low: {tail_atten:.2} dB"
        );
    }

    // -----------------------------------------------------------------------
    // v0.3.1 — Double-Voice Echo, Continuous-Speech Tracking & Clarity Tests
    // -----------------------------------------------------------------------

    #[cfg(feature = "dfnet3")]
    #[test]
    fn dfnet3_single_arrival_low_and_high_bands_aligned_after_flushes() {
        // Reproduces the exact v0.3.0 double-voice bug: repeatedly calling `flush_silence()`
        // used to invoke upstream `DfTract::init()` which forgets to clear `rolling_spec_buf_x`,
        // splitting 0–4.8 kHz (low DF band) 150–200 ms behind >= 4.8 kHz (high ERB band).
        let mut df3 = DfNet3Denoiser::new().expect("DFNet3 init");
        for _ in 0..5 {
            df3.flush_silence();
        }

        let total_frames = 60; // 600 ms
        let burst_start = 10 * RNNOISE_FRAME_SIZE;
        let burst_len = 4 * RNNOISE_FRAME_SIZE; // 40 ms Hann-windowed burst
        let fs = DSP_SAMPLE_RATE as f32;

        let mut low_mags = Vec::with_capacity(total_frames);
        let mut high_mags = Vec::with_capacity(total_frames);

        for f in 0..total_frames {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                let idx = f * RNNOISE_FRAME_SIZE + i;
                if idx >= burst_start && idx < burst_start + burst_len {
                    let k = idx - burst_start;
                    let u = k as f32 / burst_len as f32;
                    let env = 0.5 * (1.0 - (2.0 * PI * u).cos());
                    let t = idx as f32 / fs;
                    *s = env * (0.28 * (2.0 * PI * 500.0 * t).sin()
                        + 0.28 * (2.0 * PI * 7000.0 * t).sin());
                }
            }
            let _ = df3.process_frame(&mut frame, 28.0);
            low_mags.push(goertzel_mag(&frame, 500.0));
            high_mags.push(goertzel_mag(&frame, 7000.0));
        }

        let (peak_500, mag_500) = low_mags
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i, v))
            .unwrap();
        let (peak_7000, mag_7000) = high_mags
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, &v)| (i, v))
            .unwrap();

        let echo_start = (peak_500 + 8).min(total_frames);
        let echo_max = low_mags[echo_start..]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        let echo_db = 20.0 * (echo_max / mag_500.max(1e-9)).log10();

        println!(
            "[Studio:EchoGuard] peak_500=frame {peak_500} ({mag_500:.4}) | peak_7000=frame {peak_7000} ({mag_7000:.4}) | echo>=80ms={echo_db:.2} dB"
        );

        assert!(mag_500 > 0.004 && mag_7000 > 0.004, "Burst energy missing from DFNet3 output");
        assert!(
            peak_500.abs_diff(peak_7000) <= 1,
            "Split-band double voice detected! peak_500={peak_500}, peak_7000={peak_7000}"
        );
        assert!(
            echo_db < -35.0,
            "Secondary low-band echo detected >= 80 ms after main arrival: {echo_db:.2} dB"
        );
    }

    #[test]
    fn spectral_never_learns_continuous_speech_as_noise() {
        let mut spec = SpectralDenoiser::new();
        let mut rng = XorShift32::new(0x50EE_C400);
        let noise_amp = db_to_linear(-50.0) * 3.0_f32.sqrt();

        // Prime with 60 frames (0.6 s) of quiet -50 dBFS room noise.
        for _ in 0..60 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for s in frame.iter_mut() {
                *s = rng.next_f32() * noise_amp;
            }
            let _ = spec.process_frame(&mut frame, 0.50, 0.0);
        }

        // Feed 5.0 s (500 frames) of continuous speech (-18 dBFS, vad_prob = 0.85) over -50 dBFS noise.
        let speech = speech_proxy(500 * RNNOISE_FRAME_SIZE, 0.35);
        let mut in_last_sec = Vec::with_capacity(100 * RNNOISE_FRAME_SIZE);
        let mut out_last_sec = Vec::with_capacity(100 * RNNOISE_FRAME_SIZE);
        let mut final_floor_db = -96.0_f32;

        for f in 0..500 {
            let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
            for (i, s) in frame.iter_mut().enumerate() {
                *s = speech[f * RNNOISE_FRAME_SIZE + i] + rng.next_f32() * noise_amp;
            }
            if f >= 400 {
                in_last_sec.extend_from_slice(&frame);
            }
            let info = spec.process_frame(&mut frame, 0.50, 0.85);
            final_floor_db = info.noise_floor_db;
            if f >= 400 {
                out_last_sec.extend_from_slice(&frame);
            }
        }

        let sp_loss_db = 20.0 * (rms(&out_last_sec) / rms(&in_last_sec).max(1e-9)).log10();
        println!(
            "[Spectral:NoVoiceEat] final_floor={final_floor_db:.2} dBFS (true=-50.0) | last_sec_speech_delta={sp_loss_db:+.2} dB"
        );

        assert!(
            final_floor_db < -43.0,
            "Spectral noise tracker climbed into continuous speech! floor={final_floor_db:.2} dBFS"
        );
        assert!(
            sp_loss_db > -2.0,
            "Continuous speech was attenuated by self-subtraction: {sp_loss_db:+.2} dB"
        );
    }

    #[cfg(feature = "dfnet3")]
    #[test]
    fn balanced_preserves_clean_voice_and_consonants_near_raw() {
        // Verifies Balanced preserves broadband speech and upper vocal formants (>1 kHz)
        // near raw levels on BOTH Studio (DFNet3) and Fast (RNNoise) over realistic
        // -28 dBFS mic room noise.
        let total_frames = 240;
        let speech = speech_proxy(120 * RNNOISE_FRAME_SIZE, 0.35);

        for &engine in &[NeuralEngine::DeepFilterNet3, NeuralEngine::Rnnoise] {
            let mut chain = DspChain::new();
            if engine == NeuralEngine::DeepFilterNet3 {
                chain.install_dfnet3(Box::new(DfNet3Denoiser::new().expect("DFNet3 init")));
            }
            let mut params = Preset::Balanced.params();
            params.neural_engine = engine;
            let mut rng = XorShift32::new(0xC1EA_4C05);
            let floor_amp = db_to_linear(-28.0) * 3.0_f32.sqrt();

            let mut raw_speech = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut out_all = Vec::with_capacity(total_frames * RNNOISE_FRAME_SIZE);
            let mut max_vad = 0.0_f32;

            for f in 0..total_frames {
                let mut frame = [0.0_f32; RNNOISE_FRAME_SIZE];
                for (i, s) in frame.iter_mut().enumerate() {
                    let n = rng.next_f32() * floor_amp;
                    let v = if (60..180).contains(&f) {
                        speech[(f - 60) * RNNOISE_FRAME_SIZE + i]
                    } else {
                        0.0
                    };
                    raw_speech.push(v);
                    *s = v + n;
                }
                let m = chain.process_frame_480(&mut frame, &params);
                if (60..180).contains(&f) {
                    max_vad = max_vad.max(m.vad_prob);
                }
                out_all.extend_from_slice(&frame);
            }

            let delay_frames = if engine == NeuralEngine::DeepFilterNet3 {
                3
            } else {
                1
            };
            let in_slice = &raw_speech[(90 * RNNOISE_FRAME_SIZE)..(175 * RNNOISE_FRAME_SIZE)];
            let out_slice = &out_all[((90 + delay_frames) * RNNOISE_FRAME_SIZE)
                ..((175 + delay_frames) * RNNOISE_FRAME_SIZE)];
            let sp_delta = 20.0 * (rms(out_slice) / rms(in_slice).max(1e-9)).log10();

            // Upper vocal formant probe (> 1 kHz via 2nd-order HPF).
            let mut hpf_in = BiquadHpf::new(1_000.0, DSP_SAMPLE_RATE as f32);
            let mut hpf_out = BiquadHpf::new(1_000.0, DSP_SAMPLE_RATE as f32);
            let mut hi_in = in_slice.to_vec();
            let mut hi_out = out_slice.to_vec();
            hpf_in.process_block(&mut hi_in);
            hpf_out.process_block(&mut hi_out);
            let formant_delta = 20.0 * (rms(&hi_out[960..]) / rms(&hi_in[960..]).max(1e-9)).log10();

            println!(
                "[Clarity:{engine:?}] speech_delta={sp_delta:+.2} dB | upper_formant_delta={formant_delta:+.2} dB | max_vad={max_vad:.2}"
            );

            let (min_sp, min_formant) = if engine == NeuralEngine::DeepFilterNet3 {
                (-4.5_f32, -6.0_f32)
            } else {
                (-2.5_f32, -3.5_f32)
            };
            assert!(
                sp_delta > min_sp && sp_delta < 1.5,
                "{engine:?}: clean speech degraded compared to raw: {sp_delta:+.2} dB"
            );
            assert!(
                formant_delta > min_formant,
                "{engine:?}: upper vocal formants (>1 kHz) rolled off harshly: {formant_delta:+.2} dB"
            );
        }
    }
}
