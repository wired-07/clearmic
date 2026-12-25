use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use audio_engine::{
    find_device_info, list_devices, AudioDeviceList, AudioEngine, DeviceRef, EngineStatus,
    MonitorMode, RoutingConfig,
};
use dsp_core::{DspParams, NeuralEngine, Preset};
use serde::{Deserialize, Serialize};
use tauri::menu::MenuItem;
use tauri::{AppHandle, Emitter, Manager, State, Wry};
use tauri_plugin_autostart::ManagerExt;
use tauri_plugin_opener::OpenerExt;

use crate::config::{save_settings, AppSettings};

pub const BLACKHOLE_DOWNLOAD_URL: &str = "https://existential.audio/blackhole/";

/// Live tray menu items updated whenever audio state changes.
pub struct TrayHandles {
    pub status_item: MenuItem<Wry>,
    pub clean_item: MenuItem<Wry>,
    pub monitor_item: MenuItem<Wry>,
}

/// Shared Tauri-managed application state.
pub struct AppState {
    pub engine: Mutex<AudioEngine>,
    pub settings: Mutex<AppSettings>,
    pub tray_handles: Mutex<Option<TrayHandles>>,
    pub startup_error: Mutex<Option<String>>,
    pub last_tray_toggle: Mutex<Option<Instant>>,
    pub quitting: AtomicBool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BootstrapPayload {
    pub devices: AudioDeviceList,
    pub settings: AppSettings,
    pub status: EngineStatus,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoutingUpdateDto {
    pub input_device: Option<DeviceRef>,
    pub discord_output_device: Option<DeviceRef>,
    pub monitor_output_device: Option<DeviceRef>,
    pub monitor_enabled: bool,
    pub buffer_size: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct StateChangedPayload {
    pub settings: AppSettings,
    pub status: EngineStatus,
}

fn preset_label(preset: Preset) -> &'static str {
    match preset {
        Preset::Light => "Light",
        Preset::Balanced => "Balanced",
        Preset::Strong => "Strong",
        Preset::Atk => "ATK",
        Preset::Custom => "Custom",
    }
}

/// Updates tray menu labels to reflect the latest active/clean/monitor state.
pub fn refresh_tray_labels(app: &AppHandle) {
    let state = app.state::<AppState>();
    let settings = state.settings.lock().map(|g| g.clone()).unwrap_or_default();
    let status = state
        .engine
        .lock()
        .map(|g| g.status())
        .unwrap_or_default();
    let startup_err = state.startup_error.lock().ok().and_then(|g| g.clone());

    let status_text = if status.error.is_some() || startup_err.is_some() || status.stalled {
        "Status: Reconnect Needed".to_string()
    } else if !status.running {
        "Status: Stopped".to_string()
    } else if settings.clean_voice_enabled {
        format!("Status: Active • {}", preset_label(settings.preset))
    } else {
        "Status: Bypassed (Raw)".to_string()
    };

    let clean_text = if settings.clean_voice_enabled {
        "Clean Voice: ON"
    } else {
        "Clean Voice: OFF"
    };

    let monitor_text = if settings.monitor_enabled {
        "Hear Myself: ON"
    } else {
        "Hear Myself: OFF"
    };

    if let Ok(guard) = state.tray_handles.lock() {
        if let Some(handles) = guard.as_ref() {
            let _ = handles.status_item.set_text(status_text);
            let _ = handles.clean_item.set_text(clean_text);
            let _ = handles.monitor_item.set_text(monitor_text);
        }
    };
}

pub fn emit_state_changed(app: &AppHandle) {
    let state = app.state::<AppState>();
    let settings = state.settings.lock().map(|g| g.clone()).unwrap_or_default();
    let mut status = state
        .engine
        .lock()
        .map(|g| g.status())
        .unwrap_or_default();
    if status.error.is_none() {
        if let Ok(err_guard) = state.startup_error.lock() {
            status.error = err_guard.clone();
        }
    }
    let _ = app.emit("state-changed", StateChangedPayload { settings, status });
}

/// Resolves sensible device defaults on first launch or after devices change.
/// Returns `true` if `settings` was modified and should be persisted.
pub fn resolve_default_devices(settings: &mut AppSettings, devices: &AudioDeviceList) -> bool {
    let mut changed = false;

    // 1. Input device: preserve saved if still present, else default non-virtual mic.
    let saved_in_ok = settings
        .input_device
        .as_ref()
        .and_then(|r| find_device_info(&devices.inputs, r))
        .filter(|d| !d.is_virtual)
        .map(|d| d.to_ref());

    if let Some(found) = saved_in_ok {
        if settings.input_device.as_ref() != Some(&found) {
            settings.input_device = Some(found);
            changed = true;
        }
    } else {
        let picked = devices
            .inputs
            .iter()
            .find(|d| d.is_default && !d.is_virtual)
            .or_else(|| devices.inputs.iter().find(|d| !d.is_virtual))
            .map(|d| d.to_ref());
        if settings.input_device != picked {
            settings.input_device = picked;
            changed = true;
        }
    }

    // 2. Discord output:
    //    - macOS: prefer bundled ClearMic virtual mic, falling back to BlackHole 2ch.
    //    - Windows/Linux: preserve saved if present, else auto-pick VB-Cable Input on first run.
    if devices.platform == "macos" {
        let preferred_virtual = devices
            .clearmic_device
            .clone()
            .or_else(|| devices.blackhole_device.clone());
        if let Some(virt) = preferred_virtual {
            let saved_exists = settings
                .discord_output_device
                .as_ref()
                .and_then(|r| find_device_info(&devices.outputs, r))
                .is_some();
            if !saved_exists {
                settings.discord_output_device = Some(virt);
                changed = true;
            }
        }
    } else {
        let saved_disc_ok = settings
            .discord_output_device
            .as_ref()
            .and_then(|r| find_device_info(&devices.outputs, r))
            .map(|d| d.to_ref());

        if let Some(found) = saved_disc_ok {
            if settings.discord_output_device.as_ref() != Some(&found) {
                settings.discord_output_device = Some(found);
                changed = true;
            }
        } else if settings.discord_output_device.is_none() {
            if let Some(vb) = devices.vbcable_device.clone() {
                settings.discord_output_device = Some(vb);
                changed = true;
            }
        } else {
            settings.discord_output_device = devices.vbcable_device.clone();
            changed = true;
        }
    }

    // 3. Headphones monitor output: preserve saved if present, else default non-virtual output
    //    distinct from Discord output.
    let disc_ref = settings.discord_output_device.clone();
    let saved_mon_ok = settings
        .monitor_output_device
        .as_ref()
        .and_then(|r| find_device_info(&devices.outputs, r))
        .map(|d| d.to_ref());

    if let Some(found) = saved_mon_ok {
        if settings.monitor_output_device.as_ref() != Some(&found) {
            settings.monitor_output_device = Some(found);
            changed = true;
        }
    } else {
        let picked = devices
            .outputs
            .iter()
            .find(|d| {
                d.is_default
                    && !d.is_virtual
                    && disc_ref.as_ref().map(|dr| dr.id.as_deref() != Some(d.id.as_str())).unwrap_or(true)
            })
            .or_else(|| {
                devices.outputs.iter().find(|d| {
                    !d.is_virtual
                        && disc_ref.as_ref().map(|dr| dr.id.as_deref() != Some(d.id.as_str())).unwrap_or(true)
                })
            })
            .map(|d| d.to_ref());
        if settings.monitor_output_device != picked {
            settings.monitor_output_device = picked;
            changed = true;
        }
    }

    changed
}

// ---------------------------------------------------------------------------
// Tauri IPC commands
// ---------------------------------------------------------------------------

#[tauri::command]
pub fn bootstrap(state: State<'_, AppState>) -> Result<BootstrapPayload, String> {
    let devices = list_devices().map_err(|e| e.to_string())?;
    let settings = state
        .settings
        .lock()
        .map(|g| g.clone())
        .map_err(|_| "Settings lock poisoned".to_string())?;
    let mut status = state
        .engine
        .lock()
        .map(|g| g.status())
        .map_err(|_| "Engine lock poisoned".to_string())?;

    if status.error.is_none() {
        if let Ok(err_guard) = state.startup_error.lock() {
            status.error = err_guard.clone();
        }
    }

    Ok(BootstrapPayload {
        devices,
        settings,
        status,
    })
}

#[tauri::command]
pub fn list_audio_devices() -> Result<AudioDeviceList, String> {
    list_devices().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_routing(
    req: RoutingUpdateDto,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<EngineStatus, String> {
    let cfg = RoutingConfig {
        input: req.input_device.clone(),
        discord_output: req.discord_output_device.clone(),
        monitor_output: req.monitor_output_device.clone(),
        monitor_enabled: req.monitor_enabled,
        buffer_size: req.buffer_size,
    };

    let status = {
        let mut engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        engine.apply_routing(cfg).map_err(|e| e.to_string())?
    };

    if let Ok(mut err_slot) = state.startup_error.lock() {
        *err_slot = None;
    }

    let updated = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        settings.input_device = req.input_device;
        settings.discord_output_device = req.discord_output_device;
        settings.monitor_output_device = req.monitor_output_device;
        settings.monitor_enabled = req.monitor_enabled;
        settings.buffer_size = status.buffer_size;
        settings.clone()
    };

    let _ = save_settings(&app, &updated);
    refresh_tray_labels(&app);
    Ok(status)
}

#[tauri::command]
pub fn set_monitor_enabled(
    enabled: bool,
    monitor_output: Option<DeviceRef>,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<EngineStatus, String> {
    let status = {
        let mut engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        engine
            .set_monitor_enabled(enabled, monitor_output.clone())
            .map_err(|e| e.to_string())?
    };

    let updated = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        settings.monitor_enabled = enabled;
        if monitor_output.is_some() {
            settings.monitor_output_device = monitor_output;
        }
        settings.clone()
    };

    let _ = save_settings(&app, &updated);
    refresh_tray_labels(&app);
    Ok(status)
}

#[tauri::command]
pub fn set_monitor_controls(
    volume: f32,
    mode: MonitorMode,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<(), String> {
    let clamped = if volume.is_finite() {
        volume.clamp(0.0, 1.5)
    } else {
        1.0
    };

    {
        let engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        let p = engine.params();
        p.set_monitor_volume(clamped);
        p.set_monitor_mode(mode);
    }

    let updated = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        settings.monitor_volume = clamped;
        settings.monitor_mode = mode;
        settings.clone()
    };

    let _ = save_settings(&app, &updated);
    Ok(())
}

#[tauri::command]
pub fn set_clean_voice(
    enabled: bool,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<(), String> {
    {
        let engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        engine.params().set_clean_voice_enabled(enabled);
    }

    let updated = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        settings.clean_voice_enabled = enabled;
        settings.dsp_params.clean_voice_enabled = enabled;
        settings.clone()
    };

    let _ = save_settings(&app, &updated);
    refresh_tray_labels(&app);
    Ok(())
}

#[tauri::command]
pub fn update_dsp_params(
    preset: Preset,
    params: DspParams,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<(), String> {
    {
        let mut engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        engine.params().store_dsp_params(&params);
        if params.neural_engine == NeuralEngine::DeepFilterNet3 {
            engine.ensure_dfnet3_loaded();
        }
    }

    let updated = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        settings.preset = preset;
        settings.clean_voice_enabled = params.clean_voice_enabled;
        settings.dsp_params = params;
        settings.clone()
    };

    let _ = save_settings(&app, &updated);
    refresh_tray_labels(&app);
    Ok(())
}

#[tauri::command]
pub fn reconnect_audio(state: State<'_, AppState>, app: AppHandle) -> Result<EngineStatus, String> {
    let devices = list_devices().map_err(|e| e.to_string())?;
    let cfg = {
        let mut settings = state
            .settings
            .lock()
            .map_err(|_| "Settings lock poisoned".to_string())?;
        let changed = resolve_default_devices(&mut settings, &devices);
        if changed {
            let _ = save_settings(&app, &settings);
        }
        RoutingConfig {
            input: settings.input_device.clone(),
            discord_output: settings.discord_output_device.clone(),
            monitor_output: settings.monitor_output_device.clone(),
            monitor_enabled: settings.monitor_enabled,
            buffer_size: settings.buffer_size,
        }
    };

    let status = {
        let mut engine = state
            .engine
            .lock()
            .map_err(|_| "Engine lock poisoned".to_string())?;
        engine.apply_routing(cfg).map_err(|e| e.to_string())?
    };

    if let Ok(mut err_slot) = state.startup_error.lock() {
        *err_slot = None;
    }

    refresh_tray_labels(&app);
    emit_state_changed(&app);
    Ok(status)
}

#[tauri::command]
pub fn get_engine_status(state: State<'_, AppState>) -> Result<EngineStatus, String> {
    let mut status = state
        .engine
        .lock()
        .map(|g| g.status())
        .map_err(|_| "Engine lock poisoned".to_string())?;
    if status.error.is_none() {
        if let Ok(err_guard) = state.startup_error.lock() {
            status.error = err_guard.clone();
        }
    }
    Ok(status)
}

#[tauri::command]
pub fn open_blackhole_download(app: AppHandle) -> Result<(), String> {
    app.opener()
        .open_url(BLACKHOLE_DOWNLOAD_URL, None::<&str>)
        .map_err(|e| format!("Failed to open browser: {e}"))
}

#[tauri::command]
pub fn hide_popover(app: AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.hide();
    }
}

#[tauri::command]
pub fn quit_app(app: AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.quitting.store(true, Ordering::Release);
        if let Ok(mut engine) = state.engine.lock() {
            engine.stop();
        }
    }
    app.exit(0);
}

#[tauri::command]
pub fn get_autostart_enabled(app: AppHandle) -> Result<bool, String> {
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_autostart_enabled(enabled: bool, app: AppHandle) -> Result<bool, String> {
    let autolaunch = app.autolaunch();
    if enabled {
        autolaunch.enable().map_err(|e| e.to_string())?;
    } else {
        autolaunch.disable().map_err(|e| e.to_string())?;
    }
    autolaunch.is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn calibrate_noise_floor(state: State<'_, AppState>) -> Result<(), String> {
    let engine = state
        .engine
        .lock()
        .map_err(|_| "Engine lock poisoned".to_string())?;
    engine.calibrate_noise_floor();
    Ok(())
}

#[tauri::command]
pub fn reset_noise_calibration(state: State<'_, AppState>) -> Result<(), String> {
    let engine = state
        .engine
        .lock()
        .map_err(|_| "Engine lock poisoned".to_string())?;
    engine.reset_noise_calibration();
    Ok(())
}
