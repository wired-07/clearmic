mod commands;
mod config;
#[cfg(target_os = "macos")]
mod macos_glass;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use audio_engine::{list_devices, AudioEngine, RoutingConfig};
use tauri::menu::{MenuBuilder, MenuItemBuilder, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager, Rect, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_autostart::MacosLauncher;

use commands::{emit_state_changed, refresh_tray_labels, resolve_default_devices, AppState, TrayHandles};
use config::{load_settings, save_settings};

fn toggle_main_window(app: &tauri::AppHandle, tray_rect: Option<&Rect>) {
    if let Some(state) = app.try_state::<AppState>() {
        if let Ok(mut guard) = state.last_tray_toggle.lock() {
            *guard = Some(Instant::now());
        }
    }

    if let Some(window) = app.get_webview_window("main") {
        if window.is_visible().unwrap_or(false) {
            let _ = window.hide();
        } else {
            #[cfg(target_os = "macos")]
            if let Some(rect) = tray_rect {
                macos_glass::position_popover_under_tray(&window, rect);
            }
            let _ = tray_rect;
            let _ = app.emit("popover-shown", ());
            let _ = window.show();
            let _ = window.unminimize();
            let _ = window.set_focus();
        }
    }
}

fn shutdown_audio(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.quitting.store(true, Ordering::Release);
        if let Ok(mut engine) = state.engine.lock() {
            engine.stop();
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let app_handle = app.handle().clone();

            // 0. Hide Dock icon on macOS so ClearMic lives strictly in the menu bar.
            #[cfg(target_os = "macos")]
            {
                let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
            }

            // Build main window with platform-tailored chrome (Liquid Glass popover on macOS,
            // standard dark utility window on Windows/Linux).
            #[cfg(target_os = "macos")]
            {
                let window = WebviewWindowBuilder::new(
                    app,
                    "main",
                    WebviewUrl::App("index.html".into()),
                )
                .title("ClearMic")
                .inner_size(348.0, 536.0)
                .resizable(false)
                .decorations(false)
                .transparent(true)
                .always_on_top(true)
                .visible_on_all_workspaces(true)
                .skip_taskbar(true)
                .shadow(true)
                .visible(false)
                .build()?;

                macos_glass::apply_liquid_glass(&window, 18.0);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _window = WebviewWindowBuilder::new(
                    app,
                    "main",
                    WebviewUrl::App("index.html".into()),
                )
                .title("ClearMic")
                .inner_size(368.0, 540.0)
                .min_inner_size(352.0, 490.0)
                .resizable(true)
                .center()
                .theme(Some(tauri::Theme::Dark))
                .background_color(tauri::window::Color(0x1c, 0x1c, 0x1e, 0xff))
                .visible(true)
                .build()?;
            }

            // 1. Load persisted settings and auto-resolve first-launch defaults.
            let mut settings = load_settings(&app_handle);
            let mut startup_error: Option<String> = None;

            if let Ok(devices) = list_devices() {
                let changed = resolve_default_devices(&mut settings, &devices);
                if changed {
                    let _ = save_settings(&app_handle, &settings);
                }
            }

            // 2. Initialize audio engine and apply saved atomic parameters.
            let mut engine = AudioEngine::new(settings.dsp_params);
            let shared_params = engine.params();
            let shared_meters = engine.meters();
            shared_params.store_dsp_params(&settings.dsp_params);
            shared_params.set_clean_voice_enabled(settings.clean_voice_enabled);
            shared_params.set_monitor_volume(settings.monitor_volume);
            shared_params.set_monitor_mode(settings.monitor_mode);

            if settings.input_device.is_some() {
                let cfg = RoutingConfig {
                    input: settings.input_device.clone(),
                    discord_output: settings.discord_output_device.clone(),
                    monitor_output: settings.monitor_output_device.clone(),
                    monitor_enabled: settings.monitor_enabled,
                    buffer_size: settings.buffer_size,
                };
                if let Err(err) = engine.apply_routing(cfg) {
                    startup_error = Some(err.to_string());
                }
            }
            if settings.dsp_params.neural_engine == dsp_core::NeuralEngine::DeepFilterNet3 {
                engine.ensure_dfnet3_loaded();
            }

            app.manage(AppState {
                engine: Mutex::new(engine),
                settings: Mutex::new(settings),
                tray_handles: Mutex::new(None),
                startup_error: Mutex::new(startup_error),
                last_tray_toggle: Mutex::new(None),
                quitting: AtomicBool::new(false),
            });

            // 3. Build system tray / macOS menu-bar icon.
            let status_item = MenuItemBuilder::with_id("status", "Status: Starting...")
                .enabled(false)
                .build(app)?;
            let clean_item = MenuItemBuilder::with_id("toggle_clean", "Clean Voice: ON")
                .build(app)?;
            let monitor_item = MenuItemBuilder::with_id("toggle_monitor", "Hear Myself: OFF")
                .build(app)?;
            let show_item = MenuItemBuilder::with_id("show", "Show / Hide ClearMic").build(app)?;
            let quit_item = MenuItemBuilder::with_id("quit", "Quit ClearMic").build(app)?;

            let sep1 = PredefinedMenuItem::separator(app)?;
            let sep2 = PredefinedMenuItem::separator(app)?;

            let menu = MenuBuilder::new(app)
                .items(&[
                    &status_item,
                    &sep1,
                    &clean_item,
                    &monitor_item,
                    &sep2,
                    &show_item,
                    &quit_item,
                ])
                .build()?;

            {
                let state = app.state::<AppState>();
                if let Ok(mut guard) = state.tray_handles.lock() {
                    *guard = Some(TrayHandles {
                        status_item,
                        clean_item,
                        monitor_item,
                    });
                };
            }
            refresh_tray_labels(&app_handle);

            let mut tray_builder = TrayIconBuilder::with_id("main-tray")
                .tooltip("ClearMic — Voice Cleaner")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "toggle_clean" => {
                        let state = app.state::<AppState>();
                        let next = {
                            let Ok(mut s) = state.settings.lock() else {
                                return;
                            };
                            s.clean_voice_enabled = !s.clean_voice_enabled;
                            s.dsp_params.clean_voice_enabled = s.clean_voice_enabled;
                            let v = s.clean_voice_enabled;
                            let _ = save_settings(app, &s);
                            v
                        };
                        if let Ok(e) = state.engine.lock() {
                            e.params().set_clean_voice_enabled(next);
                        }
                        refresh_tray_labels(app);
                        emit_state_changed(app);
                    }
                    "toggle_monitor" => {
                        let state = app.state::<AppState>();
                        let (next, mon_ref) = {
                            let Ok(s) = state.settings.lock() else {
                                return;
                            };
                            (!s.monitor_enabled, s.monitor_output_device.clone())
                        };
                        let ok = state
                            .engine
                            .lock()
                            .map(|mut e| e.set_monitor_enabled(next, mon_ref).is_ok())
                            .unwrap_or(false);
                        if ok {
                            if let Ok(mut s) = state.settings.lock() {
                                s.monitor_enabled = next;
                                let _ = save_settings(app, &s);
                            }
                        }
                        refresh_tray_labels(app);
                        emit_state_changed(app);
                    }
                    "show" => toggle_main_window(app, None),
                    "quit" => {
                        shutdown_audio(app);
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        rect,
                        ..
                    } = event
                    {
                        toggle_main_window(tray.app_handle(), Some(&rect));
                    }
                });

            #[cfg(target_os = "macos")]
            {
                let tray_bytes = include_bytes!("../icons/tray-template.png");
                if let Ok(img) = tauri::image::Image::from_bytes(tray_bytes) {
                    tray_builder = tray_builder.icon_templated(img);
                } else if let Some(icon) = app.default_window_icon().cloned() {
                    tray_builder = tray_builder.icon(icon);
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                if let Some(icon) = app.default_window_icon().cloned() {
                    tray_builder = tray_builder.icon(icon);
                }
            }

            let _tray = tray_builder.build(app)?;

            // 4. Spawn 25 Hz metering emitter thread (paused when window is hidden).
            let meter_app = app_handle.clone();
            thread::Builder::new()
                .name("clearmic-meters".to_string())
                .spawn(move || {
                    let mut last_stalled = false;
                    let mut last_err: Option<String> = None;
                    loop {
                        let quitting = meter_app
                            .try_state::<AppState>()
                            .map(|s| s.quitting.load(Ordering::Acquire))
                            .unwrap_or(true);
                        if quitting {
                            break;
                        }

                        let snap = shared_meters.snapshot();

                        // Keep tray label synced if stall/error state flips while hidden.
                        if snap.input_stalled != last_stalled || snap.stream_error != last_err {
                            last_stalled = snap.input_stalled;
                            last_err = snap.stream_error.clone();
                            refresh_tray_labels(&meter_app);
                        }

                        let visible = meter_app
                            .get_webview_window("main")
                            .and_then(|w| w.is_visible().ok())
                            .unwrap_or(false);
                        if visible {
                            let _ = meter_app.emit("metering", &snap);
                        }

                        thread::sleep(Duration::from_millis(40));
                    }
                })?;

            Ok(())
        })
        .on_window_event(|window, event| match event {
            // Hide to tray / menu bar on close so active Discord calls stay live.
            WindowEvent::CloseRequested { api, .. } => {
                if window.label() == "main" {
                    let quitting = window
                        .app_handle()
                        .try_state::<AppState>()
                        .map(|s| s.quitting.load(Ordering::Acquire))
                        .unwrap_or(false);
                    if !quitting {
                        api.prevent_close();
                        let _ = window.hide();
                    }
                }
            }
            // Auto-hide macOS menu-bar popover when clicking outside.
            #[cfg(target_os = "macos")]
            WindowEvent::Focused(false) => {
                if window.label() == "main" {
                    let recently_toggled = window
                        .app_handle()
                        .try_state::<AppState>()
                        .and_then(|s| s.last_tray_toggle.lock().ok().and_then(|g| *g))
                        .map(|t| t.elapsed() < Duration::from_millis(180))
                        .unwrap_or(false);
                    if !recently_toggled {
                        let _ = window.hide();
                    }
                }
            }
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            commands::bootstrap,
            commands::list_audio_devices,
            commands::set_routing,
            commands::set_monitor_enabled,
            commands::set_monitor_controls,
            commands::set_clean_voice,
            commands::update_dsp_params,
            commands::reconnect_audio,
            commands::get_engine_status,
            commands::open_blackhole_download,
            commands::hide_popover,
            commands::quit_app,
            commands::get_autostart_enabled,
            commands::set_autostart_enabled,
            commands::calibrate_noise_floor,
            commands::reset_noise_calibration,
        ])
        .build(tauri::generate_context!())
        .expect("error while building ClearMic");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            shutdown_audio(app_handle);
        }
        #[cfg(target_os = "macos")]
        RunEvent::Reopen {
            has_visible_windows,
            ..
        } => {
            if !has_visible_windows {
                if let Some(window) = app_handle.get_webview_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
        }
        _ => {}
    });
}
