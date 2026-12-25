import type { AtkExpanderParams, DspParams, NeuralEngine, Preset } from "./types";

export const DEFAULT_ATK_STAGE1: AtkExpanderParams = {
  enabled: true,
  attack_ms: 2.0,
  release_ms: 95.0,
  threshold_db: -42.0,
  slope: 7.0,
  softness: 0.9,
};

export const DEFAULT_ATK_STAGE2: AtkExpanderParams = {
  enabled: true,
  attack_ms: 6.0,
  release_ms: 100.0,
  threshold_db: -40.0,
  slope: 3.5,
  softness: 1.0,
};

export function cloneAtkDefaults(): {
  atk_stage1: AtkExpanderParams;
  atk_stage2: AtkExpanderParams;
} {
  return {
    atk_stage1: { ...DEFAULT_ATK_STAGE1 },
    atk_stage2: { ...DEFAULT_ATK_STAGE2 },
  };
}

/** Quadratic `SetShape(2.0)` mapping: slider position [0..1000] -> [1.0..100.0]. */
export function atkQuadToValue(pos0To1000: number): number {
  const t = Math.max(0, Math.min(1, pos0To1000 / 1000));
  return Math.round((1 + 99 * t * t) * 10) / 10;
}

/** Inverse quadratic `SetShape(2.0)` mapping: [1.0..100.0] -> slider position [0..1000]. */
export function atkValueToQuad(val1To100: number): number {
  const norm = Math.max(0, Math.min(1, (val1To100 - 1) / 99));
  return Math.round(Math.sqrt(norm) * 1000);
}

export function formatAtkSoftness(softness: number): string {
  const s = Math.max(0, Math.min(1, softness));
  if (s <= 0.01) return "Hard";
  if (s >= 0.99) return "Soft";
  return `${Math.round(s * 100)}%`;
}

/** Optimal 481-bin spectral pre-de-hiss level per preset and neural engine. */
export function defaultSpectralForEngine(
  preset: Exclude<Preset, "custom">,
  engine: NeuralEngine,
): number {
  if (engine === "deep_filter_net3" || preset === "light" || preset === "balanced") {
    return 0.0;
  }
  switch (preset) {
    case "strong":
      return 0.3;
    case "atk":
      return 0.2;
  }
}

/** Optimal DeepFilterNet3 attenuation limit (dB) per preset. */
export function defaultAttenLimForPreset(preset: Exclude<Preset, "custom">): number {
  switch (preset) {
    case "strong":
      return 48;
    case "atk":
      return 35;
    default:
      return 28;
  }
}

export const PRESET_PARAMS: Record<
  Exclude<Preset, "custom">,
  Omit<DspParams, "clean_voice_enabled" | "input_gain_db">
> = {
  light: {
    rnnoise_enabled: false,
    rnnoise_strength: 0.0,
    neural_engine: "deep_filter_net3",
    dfnet3_atten_lim_db: 28,
    spectral_strength: 0.0,
    de_hiss_lpf_enabled: false,
    auto_level_enabled: false,
    living_auto_threshold: true,
    hold_ms: 260,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -50,
    expander_ratio: 2.0,
    expander_attack_ms: 4,
    expander_release_ms: 180,
    expander_mode: "standard",
    atk_before_rnnoise: false,
    atk_stage1: {
      enabled: true,
      attack_ms: 2.0,
      release_ms: 100.0,
      threshold_db: -48.0,
      slope: 4.0,
      softness: 1.0,
    },
    atk_stage2: {
      ...DEFAULT_ATK_STAGE2,
      enabled: false,
    },
  },
  balanced: {
    rnnoise_enabled: true,
    rnnoise_strength: 0.9,
    neural_engine: "deep_filter_net3",
    dfnet3_atten_lim_db: 28,
    spectral_strength: 0.0,
    de_hiss_lpf_enabled: false,
    auto_level_enabled: false,
    living_auto_threshold: true,
    hold_ms: 260,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -46,
    expander_ratio: 2.5,
    expander_attack_ms: 4,
    expander_release_ms: 160,
    expander_mode: "standard",
    atk_before_rnnoise: false,
    atk_stage1: {
      enabled: true,
      attack_ms: 2.0,
      release_ms: 95.0,
      threshold_db: -44.0,
      slope: 6.5,
      softness: 0.92,
    },
    atk_stage2: {
      enabled: true,
      attack_ms: 6.0,
      release_ms: 100.0,
      threshold_db: -42.0,
      slope: 3.5,
      softness: 1.0,
    },
  },
  strong: {
    rnnoise_enabled: true,
    rnnoise_strength: 0.96,
    neural_engine: "deep_filter_net3",
    dfnet3_atten_lim_db: 48,
    spectral_strength: 0.0,
    de_hiss_lpf_enabled: false,
    auto_level_enabled: false,
    living_auto_threshold: true,
    hold_ms: 220,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -42,
    expander_ratio: 3.2,
    expander_attack_ms: 3,
    expander_release_ms: 135,
    expander_mode: "standard",
    atk_before_rnnoise: false,
    atk_stage1: {
      enabled: true,
      attack_ms: 2.0,
      release_ms: 85.0,
      threshold_db: -42.0,
      slope: 9.0,
      softness: 0.85,
    },
    atk_stage2: {
      enabled: true,
      attack_ms: 5.0,
      release_ms: 100.0,
      threshold_db: -40.0,
      slope: 4.5,
      softness: 0.95,
    },
  },
  atk: {
    rnnoise_enabled: true,
    rnnoise_strength: 0.92,
    neural_engine: "deep_filter_net3",
    dfnet3_atten_lim_db: 35,
    spectral_strength: 0.0,
    de_hiss_lpf_enabled: false,
    auto_level_enabled: false,
    living_auto_threshold: true,
    hold_ms: 210,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -42,
    expander_ratio: 4.0,
    expander_attack_ms: 3,
    expander_release_ms: 135,
    expander_mode: "atk_dual",
    atk_before_rnnoise: false,
    ...cloneAtkDefaults(),
  },
};

export const PRESET_CAPTIONS: Record<Preset, string> = {
  light: "Pure raw-like voice · gentle silence gate (zero AI)",
  balanced: "Transparent studio clarity · zero hollowing or hiss",
  strong: "Heavy fans & loud room noise · firm speech-safe cleanup",
  atk: "Broadcast dual ATK gate + full-band AI cleanup",
  custom: "Custom Fine-Tune settings",
};

export function applyPreset(current: DspParams, preset: Exclude<Preset, "custom">): DspParams {
  const base = PRESET_PARAMS[preset];
  const neural_engine = current.neural_engine ?? "deep_filter_net3";
  return {
    ...base,
    neural_engine,
    dfnet3_atten_lim_db: defaultAttenLimForPreset(preset),
    spectral_strength: defaultSpectralForEngine(preset, neural_engine),
    de_hiss_lpf_enabled: preset === "strong" && neural_engine === "rnnoise",
    atk_stage1: { ...base.atk_stage1 },
    atk_stage2: { ...base.atk_stage2 },
    clean_voice_enabled: current.clean_voice_enabled,
    input_gain_db: current.input_gain_db,
  };
}
