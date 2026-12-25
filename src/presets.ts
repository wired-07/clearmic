import type { AtkExpanderParams, DspParams, Preset } from "./types";

export const DEFAULT_ATK_STAGE1: AtkExpanderParams = {
  enabled: true,
  attack_ms: 1.0,
  release_ms: 100.0,
  threshold_db: -32.0,
  slope: 100.0,
  softness: 1.0,
};

export const DEFAULT_ATK_STAGE2: AtkExpanderParams = {
  enabled: true,
  attack_ms: 100.0,
  release_ms: 46.8,
  threshold_db: -30.0,
  slope: 21.0,
  softness: 0.82,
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

export const PRESET_PARAMS: Record<
  Exclude<Preset, "custom">,
  Omit<DspParams, "clean_voice_enabled" | "input_gain_db">
> = {
  light: {
    rnnoise_enabled: false,
    rnnoise_strength: 0.0,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -46,
    expander_ratio: 2.5,
    expander_attack_ms: 8,
    expander_release_ms: 180,
    expander_mode: "standard",
    atk_before_rnnoise: true,
    ...cloneAtkDefaults(),
  },
  balanced: {
    rnnoise_enabled: true,
    rnnoise_strength: 0.9,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -42,
    expander_ratio: 4.0,
    expander_attack_ms: 8,
    expander_release_ms: 135,
    expander_mode: "standard",
    atk_before_rnnoise: true,
    ...cloneAtkDefaults(),
  },
  strong: {
    rnnoise_enabled: true,
    rnnoise_strength: 1.0,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -40,
    expander_ratio: 4.5,
    expander_attack_ms: 8,
    expander_release_ms: 130,
    expander_mode: "standard",
    atk_before_rnnoise: true,
    ...cloneAtkDefaults(),
  },
  atk: {
    rnnoise_enabled: true,
    rnnoise_strength: 1.0,
    vad_threshold: 0.35,
    vad_grace_ms: 180,
    expander_threshold_db: -42,
    expander_ratio: 4.0,
    expander_attack_ms: 8,
    expander_release_ms: 135,
    expander_mode: "atk_dual",
    atk_before_rnnoise: true,
    ...cloneAtkDefaults(),
  },
};

export const PRESET_CAPTIONS: Record<Preset, string> = {
  light: "Natural voice · gentle room-noise expander (zero AI)",
  balanced: "Phase-aligned AI cleanup · natural clarity",
  strong: "Maximum noise suppression for loud fans",
  atk: "Dual ATKExpander → RNNoise · crisp gate",
  custom: "Custom Fine-Tune settings",
};

export function applyPreset(current: DspParams, preset: Exclude<Preset, "custom">): DspParams {
  const base = PRESET_PARAMS[preset];
  return {
    ...base,
    atk_stage1: { ...base.atk_stage1 },
    atk_stage2: { ...base.atk_stage2 },
    clean_voice_enabled: current.clean_voice_enabled,
    input_gain_db: current.input_gain_db,
  };
}
