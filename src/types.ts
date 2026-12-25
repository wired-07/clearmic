export interface DeviceRef {
  id: string | null;
  name: string;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  is_default: boolean;
  is_virtual: boolean;
  is_clearmic: boolean;
  is_blackhole: boolean;
  is_vbcable_input: boolean;
  is_vbcable_output: boolean;
  is_builtin_speaker: boolean;
  is_builtin_mic: boolean;
  default_sample_rate: number | null;
  supports_48khz: boolean;
}

export interface AudioDeviceList {
  platform: string;
  inputs: AudioDeviceInfo[];
  outputs: AudioDeviceInfo[];
  clearmic_detected: boolean;
  clearmic_device: DeviceRef | null;
  blackhole_detected: boolean;
  blackhole_device: DeviceRef | null;
  vbcable_device: DeviceRef | null;
}

export type Preset = "light" | "balanced" | "strong" | "atk" | "custom";
export type MonitorMode = "processed" | "raw";
export type ExpanderMode = "standard" | "atk_dual";
export type NeuralEngine = "rnnoise" | "deep_filter_net3";

export interface AtkExpanderParams {
  enabled: boolean;
  attack_ms: number;
  release_ms: number;
  threshold_db: number;
  slope: number;
  softness: number;
}

export interface DspParams {
  clean_voice_enabled: boolean;
  rnnoise_enabled: boolean;
  input_gain_db: number;
  rnnoise_strength: number;
  neural_engine: NeuralEngine;
  dfnet3_atten_lim_db: number;
  spectral_strength: number;
  de_hiss_lpf_enabled: boolean;
  auto_level_enabled: boolean;
  living_auto_threshold: boolean;
  hold_ms: number;
  vad_threshold: number;
  vad_grace_ms: number;
  expander_threshold_db: number;
  expander_ratio: number;
  expander_attack_ms: number;
  expander_release_ms: number;
  expander_mode: ExpanderMode;
  atk_before_rnnoise: boolean;
  atk_stage1: AtkExpanderParams;
  atk_stage2: AtkExpanderParams;
}

export interface AppSettings {
  input_device: DeviceRef | null;
  discord_output_device: DeviceRef | null;
  monitor_output_device: DeviceRef | null;
  clean_voice_enabled: boolean;
  preset: Preset;
  dsp_params: DspParams;
  monitor_enabled: boolean;
  monitor_volume: number;
  monitor_mode: MonitorMode;
  buffer_size: number;
}

export interface EngineStatus {
  running: boolean;
  input_active: boolean;
  discord_active: boolean;
  monitor_active: boolean;
  input_rate: number | null;
  discord_rate: number | null;
  monitor_rate: number | null;
  buffer_size: number;
  resampling_active: boolean;
  used_default_buffer_fallback: boolean;
  stalled: boolean;
  error: string | null;
  warning: string | null;
}

export interface MeterSnapshot {
  input_db: number;
  output_db: number;
  noise_reduction_db: number;
  vad_prob: number;
  noise_floor_db: number;
  adapted_threshold_db: number;
  auto_gain_db: number;
  calibration_active: boolean;
  calibration_progress: number;
  calibrated: boolean;
  dfnet3_available: boolean;
  dfnet3_loading: boolean;
  active_neural_engine: NeuralEngine;
  input_overruns: number;
  discord_underruns: number;
  monitor_underruns: number;
  underrun_count: number;
  overrun_count: number;
  input_stalled: boolean;
  stream_error: string | null;
}

export interface BootstrapPayload {
  devices: AudioDeviceList;
  settings: AppSettings;
  status: EngineStatus;
}

export interface StateChangedPayload {
  settings: AppSettings;
  status: EngineStatus;
}
