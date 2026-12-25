#![cfg(target_os = "macos")]

use tauri::{PhysicalPosition, PhysicalSize, Rect, WebviewWindow};
use window_vibrancy::{
    apply_liquid_glass as apply_native_glass, apply_vibrancy, LiquidGlassOptions,
    NSGlassEffectViewStyle, NSVisualEffectMaterial, NSVisualEffectState,
};

/// Applies macOS 26+ Liquid Glass (`NSGlassEffectView`) when available at
/// runtime, falling back gracefully to `NSVisualEffectMaterial::Popover` on
/// macOS 11–15.
pub fn apply_liquid_glass(window: &WebviewWindow, corner_radius: f64) {
    let options = LiquidGlassOptions::new(NSGlassEffectViewStyle::Regular)
        .radius(corner_radius)
        .tint_color((24, 24, 28, 115));

    if apply_native_glass(window, options).is_err() {
        let _ = apply_vibrancy(
            window,
            NSVisualEffectMaterial::Popover,
            Some(NSVisualEffectState::Active),
            Some(corner_radius),
        );
    }
}

/// Anchors the borderless popover window horizontally centered underneath the
/// clicked menu-bar tray icon, clamped inside the matching monitor's visible
/// work area.
pub fn position_popover_under_tray(window: &WebviewWindow, tray_rect: &Rect) {
    let monitors = window.available_monitors().unwrap_or_default();

    // Find the monitor that contains the tray rect center.
    let target_monitor = monitors
        .iter()
        .find(|mon| {
            let scale = mon.scale_factor();
            let pos = tray_rect.position.to_physical::<i32>(scale);
            let size = tray_rect.size.to_physical::<u32>(scale);
            let cx = pos.x + (size.width as i32 / 2);
            let cy = pos.y + (size.height as i32 / 2);
            let mp = mon.position();
            let ms = mon.size();
            cx >= mp.x
                && cx < mp.x + ms.width as i32
                && cy >= mp.y
                && cy < mp.y + ms.height as i32
        })
        .cloned()
        .or_else(|| window.current_monitor().ok().flatten())
        .or_else(|| window.primary_monitor().ok().flatten());

    let Some(monitor) = target_monitor else {
        return;
    };

    let scale = monitor.scale_factor();
    let tray_pos = tray_rect.position.to_physical::<i32>(scale);
    let tray_size = tray_rect.size.to_physical::<u32>(scale);

    let win_size: PhysicalSize<u32> = window.outer_size().unwrap_or_else(|_| PhysicalSize {
        width: (348.0 * scale).round() as u32,
        height: (536.0 * scale).round() as u32,
    });

    let gap = (6.0 * scale).round() as i32;
    let margin = (8.0 * scale).round() as i32;

    let work = monitor.work_area();
    let work_left = work.position.x + margin;
    let work_right = work.position.x + work.size.width as i32 - win_size.width as i32 - margin;
    let work_top = work.position.y;
    let work_bottom = work.position.y + work.size.height as i32 - win_size.height as i32 - margin;

    let raw_x = tray_pos.x + (tray_size.width as i32 / 2) - (win_size.width as i32 / 2);
    let raw_y = tray_pos.y + tray_size.height as i32 + gap;

    let x = if work_right >= work_left {
        raw_x.clamp(work_left, work_right)
    } else {
        work_left
    };
    let y = if work_bottom >= work_top {
        raw_y.clamp(work_top, work_bottom)
    } else {
        work_top
    };

    let _ = window.set_position(PhysicalPosition::new(x, y));
}
