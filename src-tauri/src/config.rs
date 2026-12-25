use std::fs;
use std::path::PathBuf;

use audio_engine::{sanitize_buffer_size, DeviceRef, MonitorMode};
use dsp_core::{DspParams, Preset};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

/// Current settings schema version (v3 = Fast RNNoise / Studio DFNet3 engine switch).
pub const CURRENT_SETTINGS_VERSION: u32 = 3;

/// Persisted user configuration stored at `<app_config_dir>/settings.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub settings_version: u32,
    pub input_device: Option<DeviceRef>,
    pub discord_output_device: Option<DeviceRef>,
    pub monitor_output_device: Option<DeviceRef>,
    pub clean_voice_enabled: bool,
    pub preset: Preset,
    pub dsp_params: DspParams,
    pub monitor_enabled: bool,
    pub monitor_volume: f32,
    pub monitor_mode: MonitorMode,
    pub buffer_size: u32,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            settings_version: CURRENT_SETTINGS_VERSION,
            input_device: None,
            discord_output_device: None,
            monitor_output_device: None,
            clean_voice_enabled: true,
            preset: Preset::Balanced,
            dsp_params: Preset::Balanced.params(),
            monitor_enabled: false,
            monitor_volume: 1.0,
            monitor_mode: MonitorMode::Processed,
            buffer_size: 256,
        }
    }
}

fn settings_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("Failed to resolve config directory: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create config directory: {e}"))?;
    Ok(dir.join("settings.json"))
}

/// Loads persisted settings from disk, falling back to sensible defaults.
pub fn load_settings(app: &AppHandle) -> AppSettings {
    let Ok(path) = settings_path(app) else {
        return AppSettings::default();
    };
    let Ok(raw) = fs::read_to_string(&path) else {
        return AppSettings::default();
    };
    let mut settings: AppSettings = serde_json::from_str(&raw).unwrap_or_default();
    let mut migrated = false;
    if settings.settings_version < 2 {
        // Migrate v0.1.x settings cleanly onto the new Living Hybrid preset curves
        // while preserving the user's devices, input gain, and on/off toggles.
        let keep_clean = settings.clean_voice_enabled;
        let keep_gain = settings.dsp_params.input_gain_db;
        let target_preset = if settings.preset == Preset::Custom {
            Preset::Balanced
        } else {
            settings.preset
        };
        let mut upgraded = target_preset.params();
        upgraded.clean_voice_enabled = keep_clean;
        upgraded.input_gain_db = keep_gain;
        settings.dsp_params = upgraded;
        settings.settings_version = CURRENT_SETTINGS_VERSION;
        migrated = true;
    } else if settings.settings_version < CURRENT_SETTINGS_VERSION {
        // v2 -> v3 preserves all Living Hybrid settings and defaults to Fast (RNNoise).
        settings.settings_version = CURRENT_SETTINGS_VERSION;
        migrated = true;
    }
    settings.buffer_size = sanitize_buffer_size(settings.buffer_size);
    settings.monitor_volume = if settings.monitor_volume.is_finite() {
        settings.monitor_volume.clamp(0.0, 1.5)
    } else {
        1.0
    };
    settings.dsp_params.clean_voice_enabled = settings.clean_voice_enabled;
    if migrated {
        let _ = save_settings(app, &settings);
    }
    settings
}

/// Atomically persists settings to `<app_config_dir>/settings.json`.
pub fn save_settings(app: &AppHandle, settings: &AppSettings) -> Result<(), String> {
    let path = settings_path(app)?;
    let json = serde_json::to_string_pretty(settings)
        .map_err(|e| format!("Failed to serialize settings: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    if fs::write(&tmp, &json).is_ok() {
        if fs::rename(&tmp, &path).is_ok() {
            return Ok(());
        }
        let _ = fs::remove_file(&tmp);
    }
    fs::write(&path, json).map_err(|e| format!("Failed to write settings.json: {e}"))
}
