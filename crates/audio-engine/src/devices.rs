use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{BufferSize, Device, Host, SampleFormat, StreamConfig};
use dsp_core::DSP_SAMPLE_RATE;
use serde::{Deserialize, Serialize};

use crate::AudioEngineError;

/// Reference to an audio device persisted in user config.
///
/// Matches by stable `id` first (supported by `cpal 0.17+`), falling back to
/// case-insensitive `name` matching if the device ID is unavailable or changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceRef {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
}

impl DeviceRef {
    pub fn new(id: impl Into<Option<String>>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
        }
    }
}

/// Metadata describing an enumerated input or output device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub is_virtual: bool,
    pub is_clearmic: bool,
    pub is_blackhole: bool,
    pub is_vbcable_input: bool,
    pub is_vbcable_output: bool,
    pub is_builtin_speaker: bool,
    pub is_builtin_mic: bool,
    pub default_sample_rate: Option<u32>,
    pub supports_48khz: bool,
}

impl AudioDeviceInfo {
    pub fn to_ref(&self) -> DeviceRef {
        DeviceRef {
            id: if self.id.is_empty() {
                None
            } else {
                Some(self.id.clone())
            },
            name: self.name.clone(),
        }
    }
}

/// Complete device inventory returned to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDeviceList {
    pub platform: String,
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
    pub clearmic_detected: bool,
    pub clearmic_device: Option<DeviceRef>,
    pub blackhole_detected: bool,
    pub blackhole_device: Option<DeviceRef>,
    pub vbcable_device: Option<DeviceRef>,
}

/// Active routing tuple checked by the feedback-loop guard.
#[derive(Debug, Clone, Default)]
pub struct RoutingSelection {
    pub input: Option<DeviceRef>,
    pub discord_output: Option<DeviceRef>,
    pub monitor_output: Option<DeviceRef>,
    pub monitor_enabled: bool,
}

/// Outcome of feedback-loop safety validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingValidation {
    pub ok: bool,
    pub blocked_reason: Option<String>,
    pub warning: Option<String>,
}

/// Negotiated `cpal` stream configuration and sample format.
#[derive(Debug, Clone)]
pub struct NegotiatedConfig {
    pub config: StreamConfig,
    pub sample_format: SampleFormat,
}

// ---------------------------------------------------------------------------
// Pure device classification helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn is_clearmic_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower == "clearmic" || lower.starts_with("clearmic ") || lower.starts_with("clearmic(")
}

#[inline]
pub fn is_blackhole_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("blackhole")
}

#[inline]
pub fn is_blackhole_2ch_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("blackhole") && lower.contains("2ch")
}

#[inline]
pub fn is_vbcable_input_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("cable input") && (lower.contains("vb-audio") || lower.contains("virtual"))
}

#[inline]
pub fn is_vbcable_output_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("cable output") && (lower.contains("vb-audio") || lower.contains("virtual"))
}

#[inline]
pub fn is_virtual_loopback_input_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    is_clearmic_name(&lower)
        || is_blackhole_name(&lower)
        || is_vbcable_output_name(&lower)
        || lower.contains("soundflower")
        || lower.contains("loopback")
        || lower.contains("stereo mix")
}

#[inline]
pub fn is_builtin_speaker_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.contains("macbook") && lower.contains("speaker"))
        || lower.contains("built-in output")
        || lower.contains("internal speaker")
        || lower.starts_with("speakers")
}

#[inline]
pub fn is_builtin_mic_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.contains("macbook") && lower.contains("microphone"))
        || lower.contains("built-in microphone")
        || lower.contains("internal microphone")
}

/// Checks if two `DeviceRef`s refer to the exact same endpoint (by non-empty ID,
/// else by case-insensitive display name).
pub fn same_device(a: &DeviceRef, b: &DeviceRef) -> bool {
    if let (Some(id_a), Some(id_b)) = (a.id.as_deref(), b.id.as_deref()) {
        if !id_a.is_empty() && !id_b.is_empty() {
            return id_a == id_b;
        }
    }
    a.name.trim().eq_ignore_ascii_case(b.name.trim())
}

/// Matches a persisted `DeviceRef` against an enumerated list:
/// 1. Exact match on non-empty stable `id`.
/// 2. Case-insensitive fallback on display `name`.
pub fn find_device_info<'a>(
    devices: &'a [AudioDeviceInfo],
    target: &DeviceRef,
) -> Option<&'a AudioDeviceInfo> {
    if let Some(target_id) = target.id.as_deref() {
        if !target_id.is_empty() {
            if let Some(found) = devices.iter().find(|d| d.id == target_id) {
                return Some(found);
            }
        }
    }
    let needle = target.name.trim();
    if needle.is_empty() {
        return None;
    }
    devices
        .iter()
        .find(|d| d.name.trim().eq_ignore_ascii_case(needle))
}

/// Validates input/output device pairings to prevent feedback loops.
pub fn validate_routing(
    inputs: &[AudioDeviceInfo],
    outputs: &[AudioDeviceInfo],
    sel: &RoutingSelection,
) -> RoutingValidation {
    let input_info = sel.input.as_ref().and_then(|r| find_device_info(inputs, r));
    let _discord_info = sel
        .discord_output
        .as_ref()
        .and_then(|r| find_device_info(outputs, r));
    let monitor_info = sel
        .monitor_output
        .as_ref()
        .and_then(|r| find_device_info(outputs, r));

    // 1. Hard-block virtual loopback devices as the real microphone input.
    if let Some(in_ref) = sel.input.as_ref() {
        let name = input_info.map(|d| d.name.as_str()).unwrap_or(&in_ref.name);
        if is_virtual_loopback_input_name(name) {
            return RoutingValidation {
                ok: false,
                blocked_reason: Some(format!(
                    "\"{name}\" is a virtual loopback device and cannot be used as your microphone input (this would cause a feedback loop). Pick your real microphone."
                )),
                warning: None,
            };
        }
    }

    // 2. Hard-block Input == Discord Output.
    if let (Some(in_ref), Some(disc_ref)) = (sel.input.as_ref(), sel.discord_output.as_ref()) {
        if in_ref.name.trim().eq_ignore_ascii_case(disc_ref.name.trim())
            || same_device(in_ref, disc_ref)
        {
            // Allow same-name ONLY if they have distinct non-empty IDs and it's not a virtual device?
            // Safer for Discord output: always hard-block matching names because Discord output
            // should be a virtual cable or separate playback test device.
            let is_distinct_hw = match (in_ref.id.as_deref(), disc_ref.id.as_deref()) {
                (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => a != b,
                _ => false,
            };
            if !is_distinct_hw {
                return RoutingValidation {
                    ok: false,
                    blocked_reason: Some(format!(
                        "Microphone and Discord Output cannot use the same device (\"{}\"). Select a virtual mic (ClearMic / BlackHole 2ch / CABLE Input) or a different output device.",
                        in_ref.name
                    )),
                    warning: None,
                };
            }
        }
    }

    // 3. Hard-block Discord Output == Headphones Output when monitoring is enabled.
    if sel.monitor_enabled {
        if let (Some(disc_ref), Some(mon_ref)) =
            (sel.discord_output.as_ref(), sel.monitor_output.as_ref())
        {
            if same_device(disc_ref, mon_ref) {
                return RoutingValidation {
                    ok: false,
                    blocked_reason: Some(format!(
                        "Discord Output and Headphones cannot use the same device (\"{}\") while Hear Myself is enabled.",
                        mon_ref.name
                    )),
                    warning: None,
                };
            }
        }
    }

    // 4. Hard-block built-in mic + built-in speakers when monitoring is enabled.
    if sel.monitor_enabled {
        let in_builtin_mic = input_info
            .map(|d| d.is_builtin_mic)
            .or_else(|| sel.input.as_ref().map(|r| is_builtin_mic_name(&r.name)))
            .unwrap_or(false);
        let mon_builtin_spk = monitor_info
            .map(|d| d.is_builtin_speaker)
            .or_else(|| {
                sel.monitor_output
                    .as_ref()
                    .map(|r| is_builtin_speaker_name(&r.name))
            })
            .unwrap_or(false);

        if in_builtin_mic && mon_builtin_spk {
            return RoutingValidation {
                ok: false,
                blocked_reason: Some(
                    "Monitoring the built-in microphone through built-in speakers will cause harsh audio feedback. Plug in headphones first."
                        .to_string(),
                ),
                warning: None,
            };
        }

        // 5. Non-blocking warning if a USB/Bluetooth headset shares a name across Input & Headphones.
        if let (Some(in_ref), Some(mon_ref)) = (sel.input.as_ref(), sel.monitor_output.as_ref()) {
            let in_name = input_info.map(|d| d.name.as_str()).unwrap_or(&in_ref.name);
            let mon_name = monitor_info
                .map(|d| d.name.as_str())
                .unwrap_or(&mon_ref.name);
            if in_name.trim().eq_ignore_ascii_case(mon_name.trim()) {
                return RoutingValidation {
                    ok: true,
                    blocked_reason: None,
                    warning: Some(format!(
                        "\"{mon_name}\" is selected for both Mic and Headphones. Fine for headsets — lower Monitor Volume if you hear echo."
                    )),
                };
            }
        }

        // 6. Non-blocking warning when monitoring through speakers with an external mic.
        if mon_builtin_spk {
            return RoutingValidation {
                ok: true,
                blocked_reason: None,
                warning: Some(
                    "Speakers are selected for self-monitoring. Use headphones to avoid acoustic feedback."
                        .to_string(),
                ),
            };
        }
    }

    RoutingValidation {
        ok: true,
        blocked_reason: None,
        warning: None,
    }
}

// ---------------------------------------------------------------------------
// Live cpal host enumeration & resolution
// ---------------------------------------------------------------------------

pub fn current_platform_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

pub fn device_display_name(device: &Device) -> String {
    match device.description() {
        Ok(desc) => {
            let name = desc.name().trim();
            let qualifier = desc
                .driver()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| desc.manufacturer().map(str::trim).filter(|s| !s.is_empty()))
                .or_else(|| {
                    desc.extended()
                        .first()
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                });
            if let Some(q) = qualifier {
                if !name.to_ascii_lowercase().contains(&q.to_ascii_lowercase()) {
                    return format!("{name} ({q})");
                }
            }
            name.to_string()
        }
        Err(_) => "Unknown Device".to_string(),
    }
}

pub fn device_stable_id(device: &Device, fallback_name: &str) -> String {
    device
        .id()
        .map(|id| id.to_string())
        .unwrap_or_else(|_| fallback_name.to_string())
}

fn build_device_info(device: &Device, is_default: bool, is_input: bool) -> AudioDeviceInfo {
    let name = device_display_name(device);
    let id = device_stable_id(device, &name);

    let (default_sample_rate, supports_48khz) = if is_input {
        let def_rate = device.default_input_config().ok().map(|c| c.sample_rate());
        let has_48k = device
            .supported_input_configs()
            .ok()
            .map(|mut it| {
                it.any(|r| r.min_sample_rate() <= DSP_SAMPLE_RATE && r.max_sample_rate() >= DSP_SAMPLE_RATE)
            })
            .unwrap_or(def_rate == Some(DSP_SAMPLE_RATE));
        (def_rate, has_48k)
    } else {
        let def_rate = device.default_output_config().ok().map(|c| c.sample_rate());
        let has_48k = device
            .supported_output_configs()
            .ok()
            .map(|mut it| {
                it.any(|r| r.min_sample_rate() <= DSP_SAMPLE_RATE && r.max_sample_rate() >= DSP_SAMPLE_RATE)
            })
            .unwrap_or(def_rate == Some(DSP_SAMPLE_RATE));
        (def_rate, has_48k)
    };

    let is_clearmic = is_clearmic_name(&name);
    let is_blackhole = is_blackhole_name(&name);
    let is_vbcable_input = is_vbcable_input_name(&name);
    let is_vbcable_output = is_vbcable_output_name(&name);
    let desc_is_virtual = device
        .description()
        .map(|d| d.device_type() == cpal::DeviceType::Virtual)
        .unwrap_or(false);
    let is_virtual = desc_is_virtual
        || is_clearmic
        || is_blackhole
        || is_vbcable_input
        || is_vbcable_output
        || name.to_ascii_lowercase().contains("soundflower")
        || name.to_ascii_lowercase().contains("loopback")
        || name.to_ascii_lowercase().contains("stereo mix");

    AudioDeviceInfo {
        id,
        is_default,
        is_virtual,
        is_clearmic,
        is_blackhole,
        is_vbcable_input,
        is_vbcable_output,
        is_builtin_speaker: !is_input && is_builtin_speaker_name(&name),
        is_builtin_mic: is_input && is_builtin_mic_name(&name),
        default_sample_rate,
        supports_48khz,
        name,
    }
}

/// Enumerates all audio input and output devices on the default host.
pub fn list_devices() -> Result<AudioDeviceList, AudioEngineError> {
    let host = cpal::default_host();
    list_devices_for_host(&host)
}

pub fn list_devices_for_host(host: &Host) -> Result<AudioDeviceList, AudioEngineError> {
    let default_in = host.default_input_device();
    let default_in_id = default_in
        .as_ref()
        .and_then(|d| d.id().ok().map(|id| id.to_string()));
    let default_in_name = default_in.as_ref().map(device_display_name);

    let default_out = host.default_output_device();
    let default_out_id = default_out
        .as_ref()
        .and_then(|d| d.id().ok().map(|id| id.to_string()));
    let default_out_name = default_out.as_ref().map(device_display_name);

    let mut inputs = Vec::new();
    if let Ok(iter) = host.input_devices() {
        for dev in iter {
            let name = device_display_name(&dev);
            let id = device_stable_id(&dev, &name);
            let is_default = default_in_id
                .as_deref()
                .map(|def| def == id)
                .unwrap_or_else(|| default_in_name.as_deref() == Some(name.as_str()));
            inputs.push(build_device_info(&dev, is_default, true));
        }
    }

    let mut outputs = Vec::new();
    if let Ok(iter) = host.output_devices() {
        for dev in iter {
            let name = device_display_name(&dev);
            let id = device_stable_id(&dev, &name);
            let is_default = default_out_id
                .as_deref()
                .map(|def| def == id)
                .unwrap_or_else(|| default_out_name.as_deref() == Some(name.as_str()));
            outputs.push(build_device_info(&dev, is_default, false));
        }
    }

    // Prefer bundled ClearMic virtual mic, falling back to BlackHole 2ch.
    let clearmic_device = outputs
        .iter()
        .find(|d| d.is_clearmic)
        .map(AudioDeviceInfo::to_ref);

    // Prefer exact "BlackHole 2ch" over generic "BlackHole*".
    let blackhole_device = outputs
        .iter()
        .find(|d| is_blackhole_2ch_name(&d.name))
        .or_else(|| outputs.iter().find(|d| d.is_blackhole))
        .map(AudioDeviceInfo::to_ref);

    let vbcable_device = outputs
        .iter()
        .find(|d| d.is_vbcable_input)
        .map(AudioDeviceInfo::to_ref);

    Ok(AudioDeviceList {
        platform: current_platform_name().to_string(),
        inputs,
        outputs,
        clearmic_detected: clearmic_device.is_some(),
        clearmic_device,
        blackhole_detected: blackhole_device.is_some(),
        blackhole_device,
        vbcable_device,
    })
}

/// Resolves an input `cpal::Device` by stable ID first, falling back to name.
pub fn resolve_input_device(host: &Host, target: &DeviceRef) -> Option<Device> {
    let devices: Vec<Device> = host.input_devices().ok()?.collect();
    resolve_device_from_list(devices, target)
}

/// Resolves an output `cpal::Device` by stable ID first, falling back to name.
pub fn resolve_output_device(host: &Host, target: &DeviceRef) -> Option<Device> {
    let devices: Vec<Device> = host.output_devices().ok()?.collect();
    resolve_device_from_list(devices, target)
}

fn resolve_device_from_list(devices: Vec<Device>, target: &DeviceRef) -> Option<Device> {
    if let Some(target_id) = target.id.as_deref() {
        if !target_id.is_empty() {
            if let Some(idx) = devices.iter().position(|d| {
                d.id()
                    .ok()
                    .map(|id| id.to_string() == target_id)
                    .unwrap_or(false)
            }) {
                return Some(devices.into_iter().nth(idx).unwrap());
            }
        }
    }

    let needle = target.name.trim();
    if needle.is_empty() {
        return None;
    }
    let idx = devices
        .iter()
        .position(|d| device_display_name(d).trim().eq_ignore_ascii_case(needle))?;
    Some(devices.into_iter().nth(idx).unwrap())
}

// ---------------------------------------------------------------------------
// Stream configuration negotiation
// ---------------------------------------------------------------------------

fn format_priority(fmt: SampleFormat) -> u8 {
    match fmt {
        SampleFormat::F32 => 4,
        SampleFormat::I16 => 3,
        SampleFormat::U16 => 2,
        SampleFormat::I32 => 1,
        _ => 0,
    }
}

fn pick_best_sample_rate(min_rate: u32, max_rate: u32) -> u32 {
    if min_rate <= DSP_SAMPLE_RATE && DSP_SAMPLE_RATE <= max_rate {
        DSP_SAMPLE_RATE
    } else if max_rate < DSP_SAMPLE_RATE {
        max_rate
    } else {
        min_rate
    }
}

fn rate_distance_score(rate: u32) -> u64 {
    let diff = (rate as i64 - DSP_SAMPLE_RATE as i64).unsigned_abs();
    // Slight preference for 44.1 kHz+ over low HFP rates when equal distance.
    let penalty = if rate < 44_100 { 20_000 } else { 0 };
    diff + penalty
}

/// Negotiates an input stream config preferring 48 kHz, `F32`, mono/stereo, and
/// the requested fixed buffer size.
pub fn choose_input_config(
    device: &Device,
    requested_buffer_frames: u32,
) -> Result<NegotiatedConfig, AudioEngineError> {
    let default_cfg = device.default_input_config().ok();
    let best = device.supported_input_configs().ok().and_then(|ranges| {
        ranges
            .filter(|r| format_priority(r.sample_format()) > 0)
            .map(|r| {
                let rate = pick_best_sample_rate(r.min_sample_rate(), r.max_sample_rate());
                let ch = r.channels();
                let ch_score: u8 = match ch {
                    1 => 3,
                    2 => 2,
                    _ => 1,
                };
                let fmt_score = format_priority(r.sample_format());
                let is_48k = u8::from(rate == DSP_SAMPLE_RATE);
                (
                    (is_48k, fmt_score, ch_score, u64::MAX - rate_distance_score(rate)),
                    NegotiatedConfig {
                        config: StreamConfig {
                            channels: ch,
                            sample_rate: rate,
                            buffer_size: BufferSize::Fixed(requested_buffer_frames),
                        },
                        sample_format: r.sample_format(),
                    },
                )
            })
            .max_by_key(|(score, _)| *score)
            .map(|(_, cfg)| cfg)
    });

    if let Some(cfg) = best {
        return Ok(cfg);
    }

    if let Some(def) = default_cfg {
        return Ok(NegotiatedConfig {
            config: StreamConfig {
                channels: def.channels(),
                sample_rate: def.sample_rate(),
                buffer_size: BufferSize::Fixed(requested_buffer_frames),
            },
            sample_format: def.sample_format(),
        });
    }

    Err(AudioEngineError::NoSupportedConfig(device_display_name(
        device,
    )))
}

/// Negotiates an output stream config preferring 48 kHz, `F32`, stereo (else mono),
/// and the requested fixed buffer size.
pub fn choose_output_config(
    device: &Device,
    requested_buffer_frames: u32,
) -> Result<NegotiatedConfig, AudioEngineError> {
    let default_cfg = device.default_output_config().ok();
    let best = device.supported_output_configs().ok().and_then(|ranges| {
        ranges
            .filter(|r| format_priority(r.sample_format()) > 0)
            .map(|r| {
                let rate = pick_best_sample_rate(r.min_sample_rate(), r.max_sample_rate());
                let ch = r.channels();
                let ch_score: u8 = match ch {
                    2 => 3,
                    1 => 2,
                    _ => 1,
                };
                let fmt_score = format_priority(r.sample_format());
                let is_48k = u8::from(rate == DSP_SAMPLE_RATE);
                (
                    (is_48k, fmt_score, ch_score, u64::MAX - rate_distance_score(rate)),
                    NegotiatedConfig {
                        config: StreamConfig {
                            channels: ch,
                            sample_rate: rate,
                            buffer_size: BufferSize::Fixed(requested_buffer_frames),
                        },
                        sample_format: r.sample_format(),
                    },
                )
            })
            .max_by_key(|(score, _)| *score)
            .map(|(_, cfg)| cfg)
    });

    if let Some(cfg) = best {
        return Ok(cfg);
    }

    if let Some(def) = default_cfg {
        return Ok(NegotiatedConfig {
            config: StreamConfig {
                channels: def.channels(),
                sample_rate: def.sample_rate(),
                buffer_size: BufferSize::Fixed(requested_buffer_frames),
            },
            sample_format: def.sample_format(),
        });
    }

    Err(AudioEngineError::NoSupportedConfig(device_display_name(
        device,
    )))
}
