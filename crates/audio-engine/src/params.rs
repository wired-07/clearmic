use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use dsp_core::{
    AtkExpanderParams, DfNet3Denoiser, DspParams, ExpanderMode, MeterFrame, NeuralEngine,
};
use serde::{Deserialize, Serialize};

/// Headphone self-monitoring routing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MonitorMode {
    /// Routes the cleaned DSP chain (HPF → RNNoise → Expander → Limiter) to headphones.
    #[default]
    Processed,
    /// Bypasses RNNoise's 10 ms framing on the headphone path for near-instant sidetone.
    Raw,
}

impl MonitorMode {
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            MonitorMode::Processed => 0,
            MonitorMode::Raw => 1,
        }
    }

    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => MonitorMode::Raw,
            _ => MonitorMode::Processed,
        }
    }
}

/// Validates requested buffer size into one of the supported low-latency tiers.
#[inline]
pub fn sanitize_buffer_size(frames: u32) -> u32 {
    match frames {
        128 => 128,
        512 => 512,
        _ => 256,
    }
}

/// Identifies which stream raised a `cpal` error callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StreamKind {
    None = 0,
    Input = 1,
    Discord = 2,
    Monitor = 3,
}

impl StreamKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => StreamKind::Input,
            2 => StreamKind::Discord,
            3 => StreamKind::Monitor,
            _ => StreamKind::None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StreamKind::None => "Unknown",
            StreamKind::Input => "Microphone",
            StreamKind::Discord => "Discord Output",
            StreamKind::Monitor => "Headphones",
        }
    }
}

struct AtomicAtkStage {
    enabled: AtomicBool,
    attack_ms: AtomicU32,
    release_ms: AtomicU32,
    threshold_db: AtomicU32,
    slope: AtomicU32,
    softness: AtomicU32,
}

impl AtomicAtkStage {
    fn new(p: AtkExpanderParams) -> Self {
        Self {
            enabled: AtomicBool::new(p.enabled),
            attack_ms: AtomicU32::new(p.attack_ms.to_bits()),
            release_ms: AtomicU32::new(p.release_ms.to_bits()),
            threshold_db: AtomicU32::new(p.threshold_db.to_bits()),
            slope: AtomicU32::new(p.slope.to_bits()),
            softness: AtomicU32::new(p.softness.to_bits()),
        }
    }

    #[inline]
    fn store(&self, p: &AtkExpanderParams) {
        self.enabled.store(p.enabled, Ordering::Relaxed);
        self.attack_ms
            .store(p.attack_ms.clamp(1.0, 100.0).to_bits(), Ordering::Relaxed);
        self.release_ms
            .store(p.release_ms.clamp(1.0, 100.0).to_bits(), Ordering::Relaxed);
        self.threshold_db
            .store(p.threshold_db.clamp(-60.0, 0.0).to_bits(), Ordering::Relaxed);
        self.slope
            .store(p.slope.clamp(1.0, 100.0).to_bits(), Ordering::Relaxed);
        self.softness
            .store(p.softness.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    fn load(&self) -> AtkExpanderParams {
        AtkExpanderParams {
            enabled: self.enabled.load(Ordering::Relaxed),
            attack_ms: f32::from_bits(self.attack_ms.load(Ordering::Relaxed)),
            release_ms: f32::from_bits(self.release_ms.load(Ordering::Relaxed)),
            threshold_db: f32::from_bits(self.threshold_db.load(Ordering::Relaxed)),
            slope: f32::from_bits(self.slope.load(Ordering::Relaxed)),
            softness: f32::from_bits(self.softness.load(Ordering::Relaxed)),
        }
    }
}

/// Lock-free shared parameter bank updated by the UI and read by audio threads.
pub struct SharedParams {
    clean_voice_enabled: AtomicBool,
    rnnoise_enabled: AtomicBool,
    input_gain_db: AtomicU32,
    rnnoise_strength: AtomicU32,
    neural_engine: AtomicU8,
    dfnet3_atten_lim_db: AtomicU32,
    spectral_strength: AtomicU32,
    de_hiss_lpf_enabled: AtomicBool,
    auto_level_enabled: AtomicBool,
    living_auto_threshold: AtomicBool,
    hold_ms: AtomicU32,
    vad_threshold: AtomicU32,
    vad_grace_ms: AtomicU32,
    expander_threshold_db: AtomicU32,
    expander_ratio: AtomicU32,
    expander_attack_ms: AtomicU32,
    expander_release_ms: AtomicU32,
    expander_mode: AtomicU8,
    atk_before_rnnoise: AtomicBool,
    atk_stage1: AtomicAtkStage,
    atk_stage2: AtomicAtkStage,

    calibrate_epoch: AtomicU64,
    reset_calibration_epoch: AtomicU64,

    monitor_enabled: AtomicBool,
    monitor_volume: AtomicU32,
    monitor_mode: AtomicU8,
    direct_raw_monitor: AtomicBool,
}

impl SharedParams {
    pub fn new(initial: DspParams) -> Self {
        Self {
            clean_voice_enabled: AtomicBool::new(initial.clean_voice_enabled),
            rnnoise_enabled: AtomicBool::new(initial.rnnoise_enabled),
            input_gain_db: AtomicU32::new(initial.input_gain_db.to_bits()),
            rnnoise_strength: AtomicU32::new(initial.rnnoise_strength.to_bits()),
            neural_engine: AtomicU8::new(initial.neural_engine.as_u8()),
            dfnet3_atten_lim_db: AtomicU32::new(initial.dfnet3_atten_lim_db.to_bits()),
            spectral_strength: AtomicU32::new(initial.spectral_strength.to_bits()),
            de_hiss_lpf_enabled: AtomicBool::new(initial.de_hiss_lpf_enabled),
            auto_level_enabled: AtomicBool::new(initial.auto_level_enabled),
            living_auto_threshold: AtomicBool::new(initial.living_auto_threshold),
            hold_ms: AtomicU32::new(initial.hold_ms.to_bits()),
            vad_threshold: AtomicU32::new(initial.vad_threshold.to_bits()),
            vad_grace_ms: AtomicU32::new(initial.vad_grace_ms.to_bits()),
            expander_threshold_db: AtomicU32::new(initial.expander_threshold_db.to_bits()),
            expander_ratio: AtomicU32::new(initial.expander_ratio.to_bits()),
            expander_attack_ms: AtomicU32::new(initial.expander_attack_ms.to_bits()),
            expander_release_ms: AtomicU32::new(initial.expander_release_ms.to_bits()),
            expander_mode: AtomicU8::new(match initial.expander_mode {
                ExpanderMode::Standard => 0,
                ExpanderMode::AtkDual => 1,
            }),
            atk_before_rnnoise: AtomicBool::new(initial.atk_before_rnnoise),
            atk_stage1: AtomicAtkStage::new(initial.atk_stage1),
            atk_stage2: AtomicAtkStage::new(initial.atk_stage2),
            calibrate_epoch: AtomicU64::new(0),
            reset_calibration_epoch: AtomicU64::new(0),
            monitor_enabled: AtomicBool::new(false),
            monitor_volume: AtomicU32::new(1.0_f32.to_bits()),
            monitor_mode: AtomicU8::new(MonitorMode::Processed.as_u8()),
            direct_raw_monitor: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn store_dsp_params(&self, p: &DspParams) {
        self.clean_voice_enabled
            .store(p.clean_voice_enabled, Ordering::Relaxed);
        self.rnnoise_enabled
            .store(p.rnnoise_enabled, Ordering::Relaxed);
        self.input_gain_db
            .store(p.input_gain_db.clamp(-24.0, 24.0).to_bits(), Ordering::Relaxed);
        self.rnnoise_strength
            .store(p.rnnoise_strength.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.neural_engine
            .store(p.neural_engine.as_u8(), Ordering::Relaxed);
        self.dfnet3_atten_lim_db.store(
            p.dfnet3_atten_lim_db.clamp(6.0, 100.0).to_bits(),
            Ordering::Relaxed,
        );
        self.spectral_strength
            .store(p.spectral_strength.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.de_hiss_lpf_enabled
            .store(p.de_hiss_lpf_enabled, Ordering::Relaxed);
        self.auto_level_enabled
            .store(p.auto_level_enabled, Ordering::Relaxed);
        self.living_auto_threshold
            .store(p.living_auto_threshold, Ordering::Relaxed);
        self.hold_ms
            .store(p.hold_ms.clamp(0.0, 500.0).to_bits(), Ordering::Relaxed);
        self.vad_threshold
            .store(p.vad_threshold.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.vad_grace_ms
            .store(p.vad_grace_ms.clamp(0.0, 600.0).to_bits(), Ordering::Relaxed);
        self.expander_threshold_db.store(
            p.expander_threshold_db.clamp(-80.0, -6.0).to_bits(),
            Ordering::Relaxed,
        );
        self.expander_ratio
            .store(p.expander_ratio.clamp(1.0, 12.0).to_bits(), Ordering::Relaxed);
        self.expander_attack_ms.store(
            p.expander_attack_ms.clamp(1.0, 50.0).to_bits(),
            Ordering::Relaxed,
        );
        self.expander_release_ms.store(
            p.expander_release_ms.clamp(20.0, 500.0).to_bits(),
            Ordering::Relaxed,
        );
        self.expander_mode.store(
            match p.expander_mode {
                ExpanderMode::Standard => 0,
                ExpanderMode::AtkDual => 1,
            },
            Ordering::Relaxed,
        );
        self.atk_before_rnnoise
            .store(p.atk_before_rnnoise, Ordering::Relaxed);
        self.atk_stage1.store(&p.atk_stage1);
        self.atk_stage2.store(&p.atk_stage2);
    }

    #[inline]
    pub fn load_dsp_params(&self) -> DspParams {
        DspParams {
            clean_voice_enabled: self.clean_voice_enabled.load(Ordering::Relaxed),
            rnnoise_enabled: self.rnnoise_enabled.load(Ordering::Relaxed),
            input_gain_db: f32::from_bits(self.input_gain_db.load(Ordering::Relaxed)),
            rnnoise_strength: f32::from_bits(self.rnnoise_strength.load(Ordering::Relaxed)),
            neural_engine: NeuralEngine::from_u8(self.neural_engine.load(Ordering::Relaxed)),
            dfnet3_atten_lim_db: f32::from_bits(self.dfnet3_atten_lim_db.load(Ordering::Relaxed)),
            spectral_strength: f32::from_bits(self.spectral_strength.load(Ordering::Relaxed)),
            de_hiss_lpf_enabled: self.de_hiss_lpf_enabled.load(Ordering::Relaxed),
            auto_level_enabled: self.auto_level_enabled.load(Ordering::Relaxed),
            living_auto_threshold: self.living_auto_threshold.load(Ordering::Relaxed),
            hold_ms: f32::from_bits(self.hold_ms.load(Ordering::Relaxed)),
            vad_threshold: f32::from_bits(self.vad_threshold.load(Ordering::Relaxed)),
            vad_grace_ms: f32::from_bits(self.vad_grace_ms.load(Ordering::Relaxed)),
            expander_threshold_db: f32::from_bits(
                self.expander_threshold_db.load(Ordering::Relaxed),
            ),
            expander_ratio: f32::from_bits(self.expander_ratio.load(Ordering::Relaxed)),
            expander_attack_ms: f32::from_bits(self.expander_attack_ms.load(Ordering::Relaxed)),
            expander_release_ms: f32::from_bits(self.expander_release_ms.load(Ordering::Relaxed)),
            expander_mode: if self.expander_mode.load(Ordering::Relaxed) == 1 {
                ExpanderMode::AtkDual
            } else {
                ExpanderMode::Standard
            },
            atk_before_rnnoise: self.atk_before_rnnoise.load(Ordering::Relaxed),
            atk_stage1: self.atk_stage1.load(),
            atk_stage2: self.atk_stage2.load(),
        }
    }

    #[inline]
    pub fn input_gain_db(&self) -> f32 {
        f32::from_bits(self.input_gain_db.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_clean_voice_enabled(&self, enabled: bool) {
        self.clean_voice_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub fn clean_voice_enabled(&self) -> bool {
        self.clean_voice_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_monitor_enabled(&self, enabled: bool) {
        self.monitor_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub fn monitor_enabled(&self) -> bool {
        self.monitor_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_monitor_volume(&self, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.5)
        } else {
            1.0
        };
        self.monitor_volume
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn monitor_volume(&self) -> f32 {
        f32::from_bits(self.monitor_volume.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_monitor_mode(&self, mode: MonitorMode) {
        self.monitor_mode.store(mode.as_u8(), Ordering::Relaxed);
    }

    #[inline]
    pub fn monitor_mode(&self) -> MonitorMode {
        MonitorMode::from_u8(self.monitor_mode.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn set_direct_raw_monitor(&self, direct: bool) {
        self.direct_raw_monitor.store(direct, Ordering::Relaxed);
    }

    #[inline]
    pub fn direct_raw_monitor(&self) -> bool {
        self.direct_raw_monitor.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn trigger_calibration(&self) {
        self.calibrate_epoch.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn calibration_epoch(&self) -> u64 {
        self.calibrate_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn trigger_reset_calibration(&self) {
        self.reset_calibration_epoch.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn reset_calibration_epoch(&self) -> u64 {
        self.reset_calibration_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub fn neural_engine(&self) -> NeuralEngine {
        NeuralEngine::from_u8(self.neural_engine.load(Ordering::Relaxed))
    }
}

impl Default for SharedParams {
    fn default() -> Self {
        Self::new(DspParams::default())
    }
}

/// Lock-free real-time telemetry, heartbeats, and stream error state.
pub struct SharedMeters {
    input_db: AtomicU32,
    output_db: AtomicU32,
    noise_reduction_db: AtomicU32,
    vad_prob: AtomicU32,
    noise_floor_db: AtomicU32,
    adapted_threshold_db: AtomicU32,
    auto_gain_db: AtomicU32,
    calibration_active: AtomicBool,
    calibration_progress: AtomicU32,
    calibrated: AtomicBool,
    dfnet3_loading: AtomicBool,
    active_neural_engine: AtomicU8,

    input_heartbeat_frames: AtomicU64,
    discord_heartbeat_frames: AtomicU64,
    monitor_heartbeat_frames: AtomicU64,

    input_overruns: AtomicU64,
    discord_underruns: AtomicU64,
    monitor_underruns: AtomicU64,

    input_stalled: AtomicBool,
    stream_error_kind: AtomicU8,
    /// Never locked in audio data callbacks; only `try_lock()` in rare `error_callback`
    /// or locked on the non-RT control thread for status reads.
    last_error_msg: Mutex<Option<String>>,
}

impl SharedMeters {
    pub fn new() -> Self {
        Self {
            input_db: AtomicU32::new((-96.0_f32).to_bits()),
            output_db: AtomicU32::new((-96.0_f32).to_bits()),
            noise_reduction_db: AtomicU32::new(0.0_f32.to_bits()),
            vad_prob: AtomicU32::new(0.0_f32.to_bits()),
            noise_floor_db: AtomicU32::new((-96.0_f32).to_bits()),
            adapted_threshold_db: AtomicU32::new((-44.0_f32).to_bits()),
            auto_gain_db: AtomicU32::new(0.0_f32.to_bits()),
            calibration_active: AtomicBool::new(false),
            calibration_progress: AtomicU32::new(0.0_f32.to_bits()),
            calibrated: AtomicBool::new(false),
            dfnet3_loading: AtomicBool::new(false),
            active_neural_engine: AtomicU8::new(NeuralEngine::Rnnoise.as_u8()),
            input_heartbeat_frames: AtomicU64::new(0),
            discord_heartbeat_frames: AtomicU64::new(0),
            monitor_heartbeat_frames: AtomicU64::new(0),
            input_overruns: AtomicU64::new(0),
            discord_underruns: AtomicU64::new(0),
            monitor_underruns: AtomicU64::new(0),
            input_stalled: AtomicBool::new(false),
            stream_error_kind: AtomicU8::new(StreamKind::None as u8),
            last_error_msg: Mutex::new(None),
        }
    }

    #[inline]
    pub fn store_frame_smoothed(&self, frame: MeterFrame) {
        let prev_in = f32::from_bits(self.input_db.load(Ordering::Relaxed));
        let prev_out = f32::from_bits(self.output_db.load(Ordering::Relaxed));
        let prev_nr = f32::from_bits(self.noise_reduction_db.load(Ordering::Relaxed));

        let next_in = smooth_ballistic(prev_in, frame.input_db, 0.65, 0.14);
        let next_out = smooth_ballistic(prev_out, frame.output_db, 0.65, 0.14);
        let next_nr = smooth_ballistic(prev_nr, frame.noise_reduction_db, 0.50, 0.15);

        self.input_db.store(next_in.to_bits(), Ordering::Relaxed);
        self.output_db.store(next_out.to_bits(), Ordering::Relaxed);
        self.noise_reduction_db
            .store(next_nr.to_bits(), Ordering::Relaxed);
        self.vad_prob
            .store(frame.vad_prob.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.noise_floor_db
            .store(frame.noise_floor_db.to_bits(), Ordering::Relaxed);
        self.adapted_threshold_db
            .store(frame.adapted_threshold_db.to_bits(), Ordering::Relaxed);
        self.auto_gain_db
            .store(frame.auto_gain_db.to_bits(), Ordering::Relaxed);
        self.calibration_active
            .store(frame.calibration_active, Ordering::Relaxed);
        self.calibration_progress
            .store(frame.calibration_progress.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.calibrated
            .store(frame.calibrated, Ordering::Relaxed);
        self.active_neural_engine
            .store(frame.active_neural_engine.as_u8(), Ordering::Relaxed);
    }

    #[inline]
    pub fn reset_levels(&self) {
        self.input_db
            .store((-96.0_f32).to_bits(), Ordering::Relaxed);
        self.output_db
            .store((-96.0_f32).to_bits(), Ordering::Relaxed);
        self.noise_reduction_db
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.vad_prob.store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.noise_floor_db
            .store((-96.0_f32).to_bits(), Ordering::Relaxed);
        self.auto_gain_db.store(0.0_f32.to_bits(), Ordering::Relaxed);
        self.calibration_active.store(false, Ordering::Relaxed);
        self.calibration_progress
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn reset_counters(&self) {
        self.input_overruns.store(0, Ordering::Relaxed);
        self.discord_underruns.store(0, Ordering::Relaxed);
        self.monitor_underruns.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_input_heartbeat(&self, frames: u64) {
        self.input_heartbeat_frames
            .fetch_add(frames, Ordering::Relaxed);
    }

    #[inline]
    pub fn input_heartbeat_frames(&self) -> u64 {
        self.input_heartbeat_frames.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn add_discord_heartbeat(&self, frames: u64) {
        self.discord_heartbeat_frames
            .fetch_add(frames, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_monitor_heartbeat(&self, frames: u64) {
        self.monitor_heartbeat_frames
            .fetch_add(frames, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_input_overruns(&self, count: u64) {
        if count > 0 {
            self.input_overruns.fetch_add(count, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn add_discord_underrun(&self) {
        self.discord_underruns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_monitor_underrun(&self) {
        self.monitor_underruns.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_input_stalled(&self, stalled: bool) {
        self.input_stalled.store(stalled, Ordering::Relaxed);
    }

    #[inline]
    pub fn input_stalled(&self) -> bool {
        self.input_stalled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_dfnet3_loading(&self, loading: bool) {
        self.dfnet3_loading.store(loading, Ordering::Relaxed);
    }

    #[inline]
    pub fn dfnet3_loading(&self) -> bool {
        self.dfnet3_loading.load(Ordering::Relaxed)
    }

    /// Records a stream error without blocking inside `cpal`'s error callback.
    pub fn record_stream_error(&self, kind: StreamKind, msg: String) {
        self.stream_error_kind.store(kind as u8, Ordering::Relaxed);
        if let Ok(mut slot) = self.last_error_msg.try_lock() {
            *slot = Some(format!("{}: {}", kind.label(), msg));
        }
    }

    pub fn clear_errors_and_stall(&self) {
        self.input_stalled.store(false, Ordering::Relaxed);
        self.stream_error_kind
            .store(StreamKind::None as u8, Ordering::Relaxed);
        if let Ok(mut slot) = self.last_error_msg.lock() {
            *slot = None;
        }
    }

    pub fn clear_monitor_error(&self) {
        if StreamKind::from_u8(self.stream_error_kind.load(Ordering::Relaxed)) == StreamKind::Monitor
        {
            self.stream_error_kind
                .store(StreamKind::None as u8, Ordering::Relaxed);
            if let Ok(mut slot) = self.last_error_msg.lock() {
                *slot = None;
            }
        }
    }

    pub fn stream_error(&self) -> Option<String> {
        let kind = StreamKind::from_u8(self.stream_error_kind.load(Ordering::Relaxed));
        if kind == StreamKind::None {
            return None;
        }
        if let Ok(slot) = self.last_error_msg.lock() {
            if let Some(msg) = slot.as_ref() {
                return Some(msg.clone());
            }
        }
        Some(format!("{} stream disconnected", kind.label()))
    }

    pub fn snapshot(&self) -> MeterSnapshot {
        let input_overruns = self.input_overruns.load(Ordering::Relaxed);
        let discord_underruns = self.discord_underruns.load(Ordering::Relaxed);
        let monitor_underruns = self.monitor_underruns.load(Ordering::Relaxed);
        MeterSnapshot {
            input_db: f32::from_bits(self.input_db.load(Ordering::Relaxed)),
            output_db: f32::from_bits(self.output_db.load(Ordering::Relaxed)),
            noise_reduction_db: f32::from_bits(self.noise_reduction_db.load(Ordering::Relaxed)),
            vad_prob: f32::from_bits(self.vad_prob.load(Ordering::Relaxed)),
            noise_floor_db: f32::from_bits(self.noise_floor_db.load(Ordering::Relaxed)),
            adapted_threshold_db: f32::from_bits(self.adapted_threshold_db.load(Ordering::Relaxed)),
            auto_gain_db: f32::from_bits(self.auto_gain_db.load(Ordering::Relaxed)),
            calibration_active: self.calibration_active.load(Ordering::Relaxed),
            calibration_progress: f32::from_bits(self.calibration_progress.load(Ordering::Relaxed)),
            calibrated: self.calibrated.load(Ordering::Relaxed),
            dfnet3_available: DfNet3Denoiser::is_available(),
            dfnet3_loading: self.dfnet3_loading.load(Ordering::Relaxed),
            active_neural_engine: NeuralEngine::from_u8(
                self.active_neural_engine.load(Ordering::Relaxed),
            ),
            input_overruns,
            discord_underruns,
            monitor_underruns,
            underrun_count: discord_underruns.saturating_add(monitor_underruns),
            overrun_count: input_overruns,
            input_stalled: self.input_stalled.load(Ordering::Relaxed),
            stream_error: self.stream_error(),
        }
    }
}

impl Default for SharedMeters {
    fn default() -> Self {
        Self::new()
    }
}

/// Serializable meter snapshot pushed to the UI at ~25 Hz.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeterSnapshot {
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
    pub dfnet3_available: bool,
    pub dfnet3_loading: bool,
    pub active_neural_engine: NeuralEngine,
    pub input_overruns: u64,
    pub discord_underruns: u64,
    pub monitor_underruns: u64,
    pub underrun_count: u64,
    pub overrun_count: u64,
    pub input_stalled: bool,
    pub stream_error: Option<String>,
}

#[inline]
fn smooth_ballistic(prev: f32, target: f32, attack_alpha: f32, release_alpha: f32) -> f32 {
    if !target.is_finite() {
        return prev;
    }
    let alpha = if target > prev {
        attack_alpha
    } else {
        release_alpha
    };
    prev + (target - prev) * alpha
}
