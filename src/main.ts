import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  applyPreset,
  atkQuadToValue,
  atkValueToQuad,
  cloneAtkDefaults,
  defaultSpectralForEngine,
  formatAtkSoftness,
  PRESET_CAPTIONS,
} from "./presets";
import type {
  AppSettings,
  AtkExpanderParams,
  AudioDeviceInfo,
  AudioDeviceList,
  BootstrapPayload,
  DeviceRef,
  EngineStatus,
  ExpanderMode,
  MeterSnapshot,
  MonitorMode,
  NeuralEngine,
  Preset,
  StateChangedPayload,
} from "./types";

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

interface AtkStageEls {
  enabled: HTMLInputElement;
  sliders: HTMLElement;
  attack: HTMLInputElement;
  attackVal: HTMLElement;
  release: HTMLInputElement;
  releaseVal: HTMLElement;
  thr: HTMLInputElement;
  thrVal: HTMLElement;
  slope: HTMLInputElement;
  slopeVal: HTMLElement;
  softness: HTMLInputElement;
  softnessVal: HTMLElement;
}

function getAtkStageEls(prefix: "atk1" | "atk2"): AtkStageEls {
  return {
    enabled: $<HTMLInputElement>(`${prefix}-enabled`),
    sliders: $(`${prefix}-sliders`),
    attack: $<HTMLInputElement>(`${prefix}-attack`),
    attackVal: $(`${prefix}-attack-val`),
    release: $<HTMLInputElement>(`${prefix}-release`),
    releaseVal: $(`${prefix}-release-val`),
    thr: $<HTMLInputElement>(`${prefix}-thr`),
    thrVal: $(`${prefix}-thr-val`),
    slope: $<HTMLInputElement>(`${prefix}-slope`),
    slopeVal: $(`${prefix}-slope-val`),
    softness: $<HTMLInputElement>(`${prefix}-softness`),
    softnessVal: $(`${prefix}-softness-val`),
  };
}

const els = {
  appShell: document.querySelector<HTMLElement>(".app")!,
  brandDot: $("brand-dot"),
  statusText: $("status-text"),
  refreshBtn: $<HTMLButtonElement>("refresh-devices-btn"),
  quitBtn: $<HTMLButtonElement>("quit-app-btn"),
  errorBanner: $("error-banner"),
  errorText: $("error-text"),
  macosMicHint: $("macos-mic-hint"),
  reconnectBtn: $<HTMLButtonElement>("reconnect-btn"),
  warningBanner: $("warning-banner"),
  warningText: $("warning-text"),
  dismissWarningBtn: $<HTMLButtonElement>("dismiss-warning-btn"),

  micSelect: $<HTMLSelectElement>("mic-select"),
  nrPill: $("nr-pill"),
  meterLevelFill: $("meter-level-fill"),

  cleanToggle: $<HTMLInputElement>("clean-toggle"),
  cleanSubtitle: $("clean-subtitle"),
  presetButtons: Array.from(document.querySelectorAll<HTMLButtonElement>("#preset-group .seg-btn")),
  engineRow: $("engine-row"),
  engineButtons: Array.from(
    document.querySelectorAll<HTMLButtonElement>("#neural-engine-group .seg-btn"),
  ),
  engineLoadingBadge: $("engine-loading-badge"),
  calibrateBtn: $<HTMLButtonElement>("calibrate-btn"),
  calBtnLabel: $("cal-btn-label"),
  calMeta: $("cal-meta"),
  resetCalBtn: $<HTMLButtonElement>("reset-cal-btn"),

  monitorToggle: $<HTMLInputElement>("monitor-toggle"),
  monitorSelect: $<HTMLSelectElement>("monitor-select"),
  monitorVol: $<HTMLInputElement>("monitor-vol"),
  monitorVolVal: $("monitor-vol-val"),
  monitorModeButtons: Array.from(
    document.querySelectorAll<HTMLButtonElement>("#monitor-mode-group .seg-btn"),
  ),

  macFooter: $("mac-footer"),
  macReady: $("mac-blackhole-ready"),
  virtualMicPillLabel: $("virtual-mic-pill-label"),
  virtualMicTipName: $("virtual-mic-tip-name"),
  bhPillBtn: $<HTMLButtonElement>("bh-pill-btn"),
  bhPopover: $("bh-popover"),
  macMissing: $("mac-blackhole-missing"),
  downloadBlackholeBtn: $<HTMLButtonElement>("download-blackhole-btn"),
  copyBrewBtn: $<HTMLButtonElement>("copy-brew-btn"),
  recheckBlackholeBtn: $<HTMLButtonElement>("recheck-blackhole-btn"),

  drawerToggle: $<HTMLButtonElement>("drawer-toggle"),
  drawerPanel: $("drawer-panel"),
  ftInputGain: $<HTMLInputElement>("ft-input-gain"),
  ftInputGainVal: $("ft-input-gain-val"),
  ftSpectral: $<HTMLInputElement>("ft-spectral"),
  ftSpectralVal: $("ft-spectral-val"),
  ftAgcToggle: $<HTMLInputElement>("ft-agc-toggle"),
  ftAgcHint: $("ft-agc-hint"),
  ftLpfToggle: $<HTMLInputElement>("ft-lpf-toggle"),
  ftLivingToggle: $<HTMLInputElement>("ft-living-toggle"),
  ftLivingThrReadout: $("ft-living-thr-readout"),
  ftHold: $<HTMLInputElement>("ft-hold"),
  ftHoldVal: $("ft-hold-val"),
  ftRnnoiseToggle: $<HTMLInputElement>("ft-rnnoise-toggle"),
  ftRnnoiseMixGroup: $("ft-rnnoise-mix-group"),
  ftRnnoise: $<HTMLInputElement>("ft-rnnoise"),
  ftRnnoiseVal: $("ft-rnnoise-val"),
  ftDfnetAttenGroup: $("ft-dfnet-atten-group"),
  ftDfnetAtten: $<HTMLInputElement>("ft-dfnet-atten"),
  ftDfnetAttenVal: $("ft-dfnet-atten-val"),

  expanderModeButtons: Array.from(
    document.querySelectorAll<HTMLButtonElement>("#expander-mode-group .seg-btn"),
  ),
  smoothExpanderGroup: $("ft-smooth-expander-group"),
  ftExpThr: $<HTMLInputElement>("ft-exp-thr"),
  ftExpThrVal: $("ft-exp-thr-val"),
  ftExpRatio: $<HTMLInputElement>("ft-exp-ratio"),
  ftExpRatioVal: $("ft-exp-ratio-val"),

  atkSection: $("ft-atk-section"),
  atkOrderButtons: Array.from(
    document.querySelectorAll<HTMLButtonElement>("#atk-order-group .seg-btn"),
  ),
  resetAtkBtn: $<HTMLButtonElement>("reset-atk-btn"),
  atk1: getAtkStageEls("atk1"),
  atk2: getAtkStageEls("atk2"),

  bufferButtons: Array.from(document.querySelectorAll<HTMLButtonElement>("#buffer-group .seg-btn")),
  bufferFallbackHint: $("buffer-fallback-hint"),
  windowsDevOutput: $("windows-dev-output"),
  discordSelect: $<HTMLSelectElement>("discord-select"),
  autostartToggle: $<HTMLInputElement>("autostart-toggle"),
  audioHealthLine: $("audio-health-line"),
};

let devices: AudioDeviceList | null = null;
let settings: AppSettings | null = null;
let status: EngineStatus | null = null;
let localError: string | null = null;
let warningDismissed = false;
let lastWarningText: string | null = null;
let dspSaveTimer: number | null = null;
let monSaveTimer: number | null = null;

function dbToRatio(db: number): number {
  const clamped = Math.max(-60, Math.min(0, db));
  return (clamped + 60) / 60;
}

function refFromSelect(select: HTMLSelectElement, list: AudioDeviceInfo[]): DeviceRef | null {
  const val = select.value;
  if (!val) return null;
  const hit = list.find((d) => d.id === val);
  if (!hit) return null;
  return { id: hit.id || null, name: hit.name };
}

function findMatchingId(list: AudioDeviceInfo[], ref: DeviceRef | null): string {
  if (!ref) return "";
  if (ref.id) {
    const byId = list.find((d) => d.id === ref.id);
    if (byId) return byId.id;
  }
  const byName = list.find((d) => d.name.trim().toLowerCase() === ref.name.trim().toLowerCase());
  return byName ? byName.id : "";
}

function populateSelect(
  select: HTMLSelectElement,
  list: AudioDeviceInfo[],
  selectedRef: DeviceRef | null,
  options: { allowNone?: boolean; noneLabel?: string; tagVirtual?: boolean } = {},
) {
  select.innerHTML = "";
  if (options.allowNone) {
    const noneOpt = document.createElement("option");
    noneOpt.value = "";
    noneOpt.textContent = options.noneLabel ?? "None";
    select.appendChild(noneOpt);
  }

  for (const dev of list) {
    const opt = document.createElement("option");
    opt.value = dev.id;
    let label = dev.name;
    if (options.tagVirtual && dev.is_vbcable_input) {
      label += " [Recommended]";
    } else if (options.tagVirtual && (dev.is_clearmic || dev.is_blackhole)) {
      label += " [Discord]";
    } else if (dev.is_default && !dev.is_virtual) {
      label += " (Default)";
    }
    opt.textContent = label;
    select.appendChild(opt);
  }

  select.value = findMatchingId(list, selectedRef);
}

function renderAtkStage(ui: AtkStageEls, stage: AtkExpanderParams) {
  ui.enabled.checked = stage.enabled;
  ui.sliders.classList.toggle("disabled", !stage.enabled);

  ui.attack.value = String(atkValueToQuad(stage.attack_ms));
  ui.attackVal.textContent = `${stage.attack_ms.toFixed(1)} ms`;

  ui.release.value = String(atkValueToQuad(stage.release_ms));
  ui.releaseVal.textContent = `${stage.release_ms.toFixed(1)} ms`;

  ui.thr.value = String(stage.threshold_db);
  ui.thrVal.textContent = `${stage.threshold_db.toFixed(1)} dB`;

  ui.slope.value = String(atkValueToQuad(stage.slope));
  ui.slopeVal.textContent = stage.slope.toFixed(1);

  ui.softness.value = String(Math.round(stage.softness * 100));
  ui.softnessVal.textContent = formatAtkSoftness(stage.softness);
}

function renderDevices() {
  if (!devices || !settings) return;

  const isMac = devices.platform === "macos";
  document.body.classList.toggle("platform-macos", isMac);

  populateSelect(els.micSelect, devices.inputs, settings.input_device);
  populateSelect(els.monitorSelect, devices.outputs, settings.monitor_output_device);

  if (isMac) {
    els.macFooter.classList.remove("hidden");
    els.windowsDevOutput.classList.add("hidden");
    const hasClearMic = devices.clearmic_detected;
    const hasBlackHole = devices.blackhole_detected;
    if (hasClearMic || hasBlackHole) {
      els.macReady.classList.remove("hidden");
      els.macMissing.classList.add("hidden");
      if (hasClearMic) {
        els.virtualMicPillLabel.textContent = "ClearMic virtual mic ready · Pick in Discord";
        els.virtualMicTipName.textContent = "ClearMic";
      } else {
        els.virtualMicPillLabel.textContent = "BlackHole 2ch active · Pick in Discord";
        els.virtualMicTipName.textContent = "BlackHole 2ch";
      }
    } else {
      els.macReady.classList.add("hidden");
      els.macMissing.classList.remove("hidden");
      els.bhPopover.classList.add("hidden");
      els.bhPillBtn.setAttribute("aria-expanded", "false");
    }
  } else {
    els.macFooter.classList.add("hidden");
    els.windowsDevOutput.classList.remove("hidden");
    populateSelect(els.discordSelect, devices.outputs, settings.discord_output_device, {
      allowNone: true,
      noneLabel: "None (Monitor Only)",
      tagVirtual: true,
    });
  }
}

function renderSettings() {
  if (!settings) return;

  els.cleanToggle.checked = settings.clean_voice_enabled;
  els.cleanSubtitle.textContent = settings.clean_voice_enabled
    ? PRESET_CAPTIONS[settings.preset]
    : "Bypassed — raw microphone audio";

  for (const btn of els.presetButtons) {
    btn.classList.toggle("active", btn.dataset.preset === settings.preset);
  }

  els.monitorToggle.checked = settings.monitor_enabled;
  const volPct = Math.round(settings.monitor_volume * 100);
  els.monitorVol.value = String(volPct);
  els.monitorVolVal.textContent = `${volPct}%`;
  for (const btn of els.monitorModeButtons) {
    btn.classList.toggle("active", btn.dataset.mode === settings.monitor_mode);
  }

  const p = settings.dsp_params;
  els.ftInputGain.value = String(p.input_gain_db);
  els.ftInputGainVal.textContent = `${p.input_gain_db >= 0 ? "+" : ""}${p.input_gain_db.toFixed(1)} dB`;

  const specPct = Math.round((p.spectral_strength ?? 0.0) * 100);
  els.ftSpectral.value = String(specPct);
  els.ftSpectralVal.textContent = `${specPct}%`;

  els.ftAgcToggle.checked = p.auto_level_enabled ?? false;
  els.ftLpfToggle.checked = p.de_hiss_lpf_enabled ?? false;
  els.ftLivingToggle.checked = p.living_auto_threshold ?? true;

  const holdMs = Math.round(p.hold_ms ?? 260);
  els.ftHold.value = String(holdMs);
  els.ftHoldVal.textContent = `${holdMs} ms`;

  els.ftRnnoiseToggle.checked = p.rnnoise_enabled;
  const engine: NeuralEngine = p.neural_engine ?? "deep_filter_net3";
  const isStudio = engine === "deep_filter_net3";
  els.engineRow.classList.toggle("disabled", !settings.clean_voice_enabled || !p.rnnoise_enabled);
  for (const btn of els.engineButtons) {
    btn.classList.toggle("active", btn.dataset.engine === engine);
  }

  els.ftRnnoiseMixGroup.classList.toggle("hidden", isStudio);
  els.ftRnnoiseMixGroup.classList.toggle("disabled", !p.rnnoise_enabled);
  const rnnPct = Math.round(p.rnnoise_strength * 100);
  els.ftRnnoise.value = String(rnnPct);
  els.ftRnnoiseVal.textContent = `${rnnPct}%`;

  els.ftDfnetAttenGroup.classList.toggle("hidden", !isStudio);
  els.ftDfnetAttenGroup.classList.toggle("disabled", !p.rnnoise_enabled);
  const attenLim = Math.round(p.dfnet3_atten_lim_db ?? 28);
  els.ftDfnetAtten.value = String(attenLim);
  els.ftDfnetAttenVal.textContent = attenLim >= 98 ? "Unlimited" : `${attenLim} dB`;

  // Expander engine & ATK dual sections
  const isAtk = p.expander_mode === "atk_dual";
  for (const btn of els.expanderModeButtons) {
    btn.classList.toggle("active", btn.dataset.expMode === p.expander_mode);
  }
  els.smoothExpanderGroup.classList.toggle("hidden", isAtk);
  els.atkSection.classList.toggle("hidden", !isAtk);

  els.ftExpThr.value = String(Math.round(p.expander_threshold_db));
  els.ftExpThrVal.textContent = `${Math.round(p.expander_threshold_db)} dB`;

  els.ftExpRatio.value = String(p.expander_ratio);
  els.ftExpRatioVal.textContent = `${p.expander_ratio.toFixed(1)}:1`;

  for (const btn of els.atkOrderButtons) {
    const isBefore = btn.dataset.order === "before";
    btn.classList.toggle("active", p.atk_before_rnnoise === isBefore);
  }
  renderAtkStage(els.atk1, p.atk_stage1);
  renderAtkStage(els.atk2, p.atk_stage2);

  for (const btn of els.bufferButtons) {
    btn.classList.toggle("active", Number(btn.dataset.buffer) === settings.buffer_size);
  }
}

function renderStatus() {
  if (!status) return;

  const activeErr = localError ?? status.error;
  const isStalled = status.stalled;
  const isMac = devices?.platform === "macos";

  if (activeErr || isStalled) {
    els.brandDot.className = "status-dot error";
    els.statusText.textContent = isStalled ? "Stalled" : "Error";
    els.errorBanner.classList.remove("hidden");
    els.errorText.textContent = isStalled
      ? "No microphone audio received for 2s (device disconnected or switched profile)."
      : activeErr ?? "Audio stream error";
    els.macosMicHint.classList.toggle("hidden", !isMac);
  } else if (status.running) {
    const rateKhz = status.input_rate
      ? `${(status.input_rate / 1000).toFixed(status.input_rate % 1000 === 0 ? 0 : 1)} kHz`
      : "Live";
    if (status.resampling_active) {
      els.brandDot.className = "status-dot resampling";
      els.statusText.textContent = `${rateKhz} · Resampling`;
    } else {
      els.brandDot.className = "status-dot live";
      els.statusText.textContent = rateKhz;
    }
    els.errorBanner.classList.add("hidden");
  } else {
    els.brandDot.className = "status-dot";
    els.statusText.textContent = "Stopped";
    els.errorBanner.classList.add("hidden");
  }

  els.bufferFallbackHint.classList.toggle("hidden", !status.used_default_buffer_fallback);

  if (status.warning !== lastWarningText) {
    lastWarningText = status.warning;
    warningDismissed = false;
  }
  if (status.warning && !warningDismissed) {
    els.warningText.textContent = status.warning;
    els.warningBanner.classList.remove("hidden");
  } else {
    els.warningBanner.classList.add("hidden");
  }
}

function renderMeters(m: MeterSnapshot) {
  els.meterLevelFill.style.transform = `scaleX(${dbToRatio(m.output_db).toFixed(3)})`;

  const nrActive = (settings?.clean_voice_enabled ?? false) && m.noise_reduction_db >= 1.5;
  els.nrPill.classList.toggle("hidden", !nrActive);
  if (nrActive) {
    els.nrPill.textContent = `-${m.noise_reduction_db.toFixed(0)} dB`;
  }

  // Update Studio (DFNet3) availability & lazy-loading pill.
  for (const btn of els.engineButtons) {
    if (btn.dataset.engine === "deep_filter_net3") {
      btn.disabled = !m.dfnet3_available;
      btn.title = m.dfnet3_available
        ? "~40 ms latency · best for keyboards, TV & background voices"
        : "Studio (DFNet3) was not compiled into this build";
    }
  }
  els.engineLoadingBadge.classList.toggle("hidden", !m.dfnet3_loading);

  // Update Living Calibration pill & live readouts.
  if (m.calibration_active) {
    const secsLeft = Math.max(1, Math.ceil((1 - m.calibration_progress) * 2));
    els.calibrateBtn.classList.add("calibrating");
    els.calibrateBtn.classList.remove("calibrated");
    els.calBtnLabel.textContent = `Stay quiet… ${secsLeft}s`;
    els.calMeta.textContent = `${Math.round(m.calibration_progress * 100)}%`;
    els.resetCalBtn.classList.add("hidden");
  } else if (m.calibrated) {
    els.calibrateBtn.classList.remove("calibrating");
    els.calibrateBtn.classList.add("calibrated");
    els.calBtnLabel.textContent = "Re-calibrate (2s)";
    const floorStr = m.noise_floor_db > -90 ? `${Math.round(m.noise_floor_db)} dB floor` : "Calibrated";
    els.calMeta.textContent = floorStr;
    els.resetCalBtn.classList.remove("hidden");
  } else {
    els.calibrateBtn.classList.remove("calibrating", "calibrated");
    els.calBtnLabel.textContent = "Calibrate Noise (2s)";
    els.calMeta.textContent =
      m.noise_floor_db > -88 ? `Auto · ${Math.round(m.noise_floor_db)} dB` : "Auto-adapting";
    els.resetCalBtn.classList.add("hidden");
  }

  if (settings?.dsp_params.living_auto_threshold) {
    els.ftLivingThrReadout.textContent = `Live threshold: ${Math.round(m.adapted_threshold_db)} dB (≥14 dB below voice)`;
  } else {
    els.ftLivingThrReadout.textContent = "Manual threshold mode";
  }

  if (settings?.dsp_params.auto_level_enabled && Math.abs(m.auto_gain_db) >= 0.3) {
    els.ftAgcHint.textContent = `Speech boost: ${m.auto_gain_db >= 0 ? "+" : ""}${m.auto_gain_db.toFixed(1)} dB (silence untouched)`;
  } else {
    els.ftAgcHint.textContent = "Lifts quiet speech only · never boosts hiss";
  }

  const rateLabel = status?.input_rate
    ? `${(status.input_rate / 1000).toFixed(status.input_rate % 1000 === 0 ? 0 : 1)} kHz`
    : "—";
  els.audioHealthLine.textContent = `${rateLabel} · Underruns: ${m.underrun_count} · Overruns: ${m.overrun_count}`;
  els.audioHealthLine.classList.toggle("warn", m.underrun_count > 0 || m.overrun_count > 0);

  if (
    status &&
    (m.input_stalled !== status.stalled || (m.stream_error && m.stream_error !== status.error))
  ) {
    status.stalled = m.input_stalled;
    if (m.stream_error) status.error = m.stream_error;
    renderStatus();
  }
}

async function applyRoutingNow() {
  if (!devices || !settings) return;
  localError = null;
  const req = {
    input_device: settings.input_device,
    discord_output_device: settings.discord_output_device,
    monitor_output_device: settings.monitor_output_device,
    monitor_enabled: settings.monitor_enabled,
    buffer_size: settings.buffer_size,
  };
  try {
    status = await invoke<EngineStatus>("set_routing", { req });
    renderDevices();
    renderStatus();
  } catch (err) {
    localError = String(err);
    renderStatus();
  }
}

function scheduleDspSave() {
  if (!settings) return;
  if (dspSaveTimer !== null) window.clearTimeout(dspSaveTimer);
  dspSaveTimer = window.setTimeout(() => {
    if (!settings) return;
    invoke("update_dsp_params", {
      preset: settings.preset,
      params: settings.dsp_params,
    }).catch((err) => {
      localError = String(err);
      renderStatus();
    });
  }, 40);
}

function scheduleMonitorControlsSave() {
  if (!settings) return;
  if (monSaveTimer !== null) window.clearTimeout(monSaveTimer);
  monSaveTimer = window.setTimeout(() => {
    if (!settings) return;
    invoke("set_monitor_controls", {
      volume: settings.monitor_volume,
      mode: settings.monitor_mode,
    }).catch((err) => {
      localError = String(err);
      renderStatus();
    });
  }, 40);
}

async function refreshDevices() {
  try {
    devices = await invoke<AudioDeviceList>("list_audio_devices");
    renderDevices();
    renderStatus();
  } catch (err) {
    localError = String(err);
    renderStatus();
  }
}

function wireAtkStage(
  ui: AtkStageEls,
  stageKey: "atk_stage1" | "atk_stage2",
  markCustomAndSave: () => void,
) {
  ui.enabled.addEventListener("change", () => {
    if (!settings) return;
    settings.dsp_params[stageKey].enabled = ui.enabled.checked;
    markCustomAndSave();
  });

  ui.attack.addEventListener("input", () => {
    if (!settings) return;
    const val = atkQuadToValue(Number(ui.attack.value));
    settings.dsp_params[stageKey].attack_ms = val;
    ui.attackVal.textContent = `${val.toFixed(1)} ms`;
    settings.preset = "custom";
    els.cleanSubtitle.textContent = PRESET_CAPTIONS.custom;
    for (const btn of els.presetButtons) btn.classList.remove("active");
    scheduleDspSave();
  });

  ui.release.addEventListener("input", () => {
    if (!settings) return;
    const val = atkQuadToValue(Number(ui.release.value));
    settings.dsp_params[stageKey].release_ms = val;
    ui.releaseVal.textContent = `${val.toFixed(1)} ms`;
    settings.preset = "custom";
    els.cleanSubtitle.textContent = PRESET_CAPTIONS.custom;
    for (const btn of els.presetButtons) btn.classList.remove("active");
    scheduleDspSave();
  });

  ui.thr.addEventListener("input", () => {
    if (!settings) return;
    const val = Number(ui.thr.value);
    settings.dsp_params[stageKey].threshold_db = val;
    ui.thrVal.textContent = `${val.toFixed(1)} dB`;
    settings.preset = "custom";
    els.cleanSubtitle.textContent = PRESET_CAPTIONS.custom;
    for (const btn of els.presetButtons) btn.classList.remove("active");
    scheduleDspSave();
  });

  ui.slope.addEventListener("input", () => {
    if (!settings) return;
    const val = atkQuadToValue(Number(ui.slope.value));
    settings.dsp_params[stageKey].slope = val;
    ui.slopeVal.textContent = val.toFixed(1);
    settings.preset = "custom";
    els.cleanSubtitle.textContent = PRESET_CAPTIONS.custom;
    for (const btn of els.presetButtons) btn.classList.remove("active");
    scheduleDspSave();
  });

  ui.softness.addEventListener("input", () => {
    if (!settings) return;
    const val = Number(ui.softness.value) / 100;
    settings.dsp_params[stageKey].softness = val;
    ui.softnessVal.textContent = formatAtkSoftness(val);
    settings.preset = "custom";
    els.cleanSubtitle.textContent = PRESET_CAPTIONS.custom;
    for (const btn of els.presetButtons) btn.classList.remove("active");
    scheduleDspSave();
  });
}

function wireEvents() {
  els.refreshBtn.addEventListener("click", () => void refreshDevices());
  els.quitBtn.addEventListener("click", () => {
    void invoke("quit_app");
  });

  els.calibrateBtn.addEventListener("click", () => {
    invoke("calibrate_noise_floor").catch((err) => {
      localError = String(err);
      renderStatus();
    });
  });

  els.resetCalBtn.addEventListener("click", () => {
    invoke("reset_noise_calibration").catch((err) => {
      localError = String(err);
      renderStatus();
    });
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && devices?.platform === "macos") {
      void invoke("hide_popover");
    }
  });

  els.autostartToggle.addEventListener("change", async () => {
    const desired = els.autostartToggle.checked;
    try {
      const actual = await invoke<boolean>("set_autostart_enabled", { enabled: desired });
      els.autostartToggle.checked = actual;
    } catch (err) {
      els.autostartToggle.checked = !desired;
      localError = String(err);
      renderStatus();
    }
  });

  els.bhPillBtn.addEventListener("click", () => {
    const expanded = els.bhPillBtn.getAttribute("aria-expanded") === "true";
    els.bhPillBtn.setAttribute("aria-expanded", String(!expanded));
    els.bhPopover.classList.toggle("hidden", expanded);
  });

  els.recheckBlackholeBtn.addEventListener("click", async () => {
    await refreshDevices();
    const virt = devices?.clearmic_device ?? devices?.blackhole_device ?? null;
    if (devices?.platform === "macos" && virt && settings) {
      settings.discord_output_device = virt;
      await applyRoutingNow();
    }
  });

  els.downloadBlackholeBtn.addEventListener("click", () => {
    void invoke("open_blackhole_download");
  });

  els.copyBrewBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText("brew install --cask blackhole-2ch");
      const orig = els.copyBrewBtn.textContent;
      els.copyBrewBtn.textContent = "Copied: brew install --cask blackhole-2ch";
      window.setTimeout(() => {
        els.copyBrewBtn.textContent = orig;
      }, 1600);
    } catch {
      els.copyBrewBtn.textContent = "brew install --cask blackhole-2ch";
    }
  });

  els.dismissWarningBtn.addEventListener("click", () => {
    warningDismissed = true;
    els.warningBanner.classList.add("hidden");
  });

  els.reconnectBtn.addEventListener("click", async () => {
    localError = null;
    try {
      devices = await invoke<AudioDeviceList>("list_audio_devices");
      status = await invoke<EngineStatus>("reconnect_audio");
      renderDevices();
      renderStatus();
    } catch (err) {
      localError = String(err);
      renderStatus();
    }
  });

  els.micSelect.addEventListener("change", () => {
    if (!devices || !settings) return;
    settings.input_device = refFromSelect(els.micSelect, devices.inputs);
    void applyRoutingNow();
  });

  els.discordSelect.addEventListener("change", () => {
    if (!devices || !settings) return;
    settings.discord_output_device = refFromSelect(els.discordSelect, devices.outputs);
    void applyRoutingNow();
  });

  els.monitorSelect.addEventListener("change", async () => {
    if (!devices || !settings) return;
    settings.monitor_output_device = refFromSelect(els.monitorSelect, devices.outputs);
    if (settings.monitor_enabled) {
      try {
        localError = null;
        status = await invoke<EngineStatus>("set_monitor_enabled", {
          enabled: true,
          monitorOutput: settings.monitor_output_device,
        });
        renderStatus();
      } catch (err) {
        localError = String(err);
        renderStatus();
      }
    } else {
      void applyRoutingNow();
    }
  });

  els.cleanToggle.addEventListener("change", () => {
    if (!settings) return;
    settings.clean_voice_enabled = els.cleanToggle.checked;
    settings.dsp_params.clean_voice_enabled = els.cleanToggle.checked;
    renderSettings();
    invoke("set_clean_voice", { enabled: settings.clean_voice_enabled }).catch((err) => {
      localError = String(err);
      renderStatus();
    });
  });

  for (const btn of els.presetButtons) {
    btn.addEventListener("click", () => {
      if (!settings) return;
      const preset = btn.dataset.preset as Exclude<Preset, "custom">;
      settings.preset = preset;
      settings.dsp_params = applyPreset(settings.dsp_params, preset);
      renderSettings();
      scheduleDspSave();
    });
  }

  for (const btn of els.engineButtons) {
    btn.addEventListener("click", () => {
      if (!settings || btn.disabled) return;
      const nextEngine = btn.dataset.engine as NeuralEngine;
      if (settings.dsp_params.neural_engine === nextEngine) return;
      settings.dsp_params.neural_engine = nextEngine;
      // On standard presets, pair Studio (DFNet3) with clean full-band 0% spectral
      // and LPF off; enable gentle spectral pre-de-hiss / LPF only in Strong/ATK Fast.
      if (settings.preset !== "custom" && settings.preset !== "light") {
        settings.dsp_params.spectral_strength = defaultSpectralForEngine(
          settings.preset,
          nextEngine,
        );
        settings.dsp_params.de_hiss_lpf_enabled =
          settings.preset === "strong" && nextEngine === "rnnoise";
      }
      renderSettings();
      scheduleDspSave();
    });
  }

  els.monitorToggle.addEventListener("change", async () => {
    if (!settings) return;
    const next = els.monitorToggle.checked;
    localError = null;
    try {
      status = await invoke<EngineStatus>("set_monitor_enabled", {
        enabled: next,
        monitorOutput: settings.monitor_output_device,
      });
      settings.monitor_enabled = next;
      renderStatus();
    } catch (err) {
      settings.monitor_enabled = false;
      els.monitorToggle.checked = false;
      localError = String(err);
      renderStatus();
    }
  });

  els.monitorVol.addEventListener("input", () => {
    if (!settings) return;
    const pct = Number(els.monitorVol.value);
    settings.monitor_volume = pct / 100;
    els.monitorVolVal.textContent = `${pct}%`;
    scheduleMonitorControlsSave();
  });

  for (const btn of els.monitorModeButtons) {
    btn.addEventListener("click", () => {
      if (!settings) return;
      settings.monitor_mode = btn.dataset.mode as MonitorMode;
      renderSettings();
      scheduleMonitorControlsSave();
    });
  }

  // Fine-Tune drawer
  els.drawerToggle.addEventListener("click", () => {
    const expanded = els.drawerToggle.getAttribute("aria-expanded") === "true";
    els.drawerToggle.setAttribute("aria-expanded", String(!expanded));
    els.drawerPanel.classList.toggle("hidden", expanded);
  });

  const markCustomAndSave = () => {
    if (!settings) return;
    settings.preset = "custom";
    renderSettings();
    scheduleDspSave();
  };

  els.ftInputGain.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.input_gain_db = Number(els.ftInputGain.value);
    els.ftInputGainVal.textContent = `${settings.dsp_params.input_gain_db >= 0 ? "+" : ""}${settings.dsp_params.input_gain_db.toFixed(1)} dB`;
    scheduleDspSave();
  });

  els.ftSpectral.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.spectral_strength = Number(els.ftSpectral.value) / 100;
    markCustomAndSave();
  });

  els.ftAgcToggle.addEventListener("change", () => {
    if (!settings) return;
    settings.dsp_params.auto_level_enabled = els.ftAgcToggle.checked;
    markCustomAndSave();
  });

  els.ftLpfToggle.addEventListener("change", () => {
    if (!settings) return;
    settings.dsp_params.de_hiss_lpf_enabled = els.ftLpfToggle.checked;
    markCustomAndSave();
  });

  els.ftLivingToggle.addEventListener("change", () => {
    if (!settings) return;
    settings.dsp_params.living_auto_threshold = els.ftLivingToggle.checked;
    markCustomAndSave();
  });

  els.ftHold.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.hold_ms = Number(els.ftHold.value);
    markCustomAndSave();
  });

  els.ftRnnoiseToggle.addEventListener("change", () => {
    if (!settings) return;
    settings.dsp_params.rnnoise_enabled = els.ftRnnoiseToggle.checked;
    if (settings.dsp_params.rnnoise_enabled && settings.dsp_params.rnnoise_strength < 0.05) {
      settings.dsp_params.rnnoise_strength = 0.9;
    }
    markCustomAndSave();
  });

  els.ftRnnoise.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.rnnoise_strength = Number(els.ftRnnoise.value) / 100;
    markCustomAndSave();
  });

  els.ftDfnetAtten.addEventListener("input", () => {
    if (!settings) return;
    const lim = Number(els.ftDfnetAtten.value);
    settings.dsp_params.dfnet3_atten_lim_db = lim;
    els.ftDfnetAttenVal.textContent = lim >= 98 ? "Unlimited" : `${lim} dB`;
    scheduleDspSave();
  });

  for (const btn of els.expanderModeButtons) {
    btn.addEventListener("click", () => {
      if (!settings) return;
      settings.dsp_params.expander_mode = btn.dataset.expMode as ExpanderMode;
      markCustomAndSave();
    });
  }

  for (const btn of els.atkOrderButtons) {
    btn.addEventListener("click", () => {
      if (!settings) return;
      settings.dsp_params.atk_before_rnnoise = btn.dataset.order === "before";
      markCustomAndSave();
    });
  }

  els.resetAtkBtn.addEventListener("click", () => {
    if (!settings) return;
    const defaults = cloneAtkDefaults();
    settings.dsp_params.expander_mode = "atk_dual";
    settings.dsp_params.atk_before_rnnoise = false;
    settings.dsp_params.rnnoise_enabled = true;
    settings.dsp_params.rnnoise_strength = 1.0;
    settings.dsp_params.spectral_strength = defaultSpectralForEngine(
      "atk",
      settings.dsp_params.neural_engine ?? "rnnoise",
    );
    settings.dsp_params.living_auto_threshold = true;
    settings.dsp_params.auto_level_enabled = true;
    settings.dsp_params.hold_ms = 190;
    settings.dsp_params.atk_stage1 = defaults.atk_stage1;
    settings.dsp_params.atk_stage2 = defaults.atk_stage2;
    settings.preset = "atk";
    renderSettings();
    scheduleDspSave();
  });

  wireAtkStage(els.atk1, "atk_stage1", markCustomAndSave);
  wireAtkStage(els.atk2, "atk_stage2", markCustomAndSave);

  els.ftExpThr.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.expander_threshold_db = Number(els.ftExpThr.value);
    markCustomAndSave();
  });

  els.ftExpRatio.addEventListener("input", () => {
    if (!settings) return;
    settings.dsp_params.expander_ratio = Number(els.ftExpRatio.value);
    markCustomAndSave();
  });

  for (const btn of els.bufferButtons) {
    btn.addEventListener("click", () => {
      if (!settings) return;
      const next = Number(btn.dataset.buffer);
      if (settings.buffer_size === next) return;
      settings.buffer_size = next;
      renderSettings();
      void applyRoutingNow();
    });
  }
}

async function init() {
  wireEvents();

  await listen<MeterSnapshot>("metering", (ev) => {
    renderMeters(ev.payload);
  });

  await listen<StateChangedPayload>("state-changed", (ev) => {
    settings = ev.payload.settings;
    status = ev.payload.status;
    renderSettings();
    renderStatus();
  });

  await listen("popover-shown", () => {
    els.appShell.classList.remove("popover-enter");
    void els.appShell.offsetWidth;
    els.appShell.classList.add("popover-enter");
    void refreshDevices();
  });

  try {
    const boot = await invoke<BootstrapPayload>("bootstrap");
    devices = boot.devices;
    settings = boot.settings;
    status = boot.status;
    renderDevices();
    renderSettings();
    renderStatus();
  } catch (err) {
    localError = String(err);
    els.errorBanner.classList.remove("hidden");
    els.errorText.textContent = localError;
  }

  try {
    const enabled = await invoke<boolean>("get_autostart_enabled");
    els.autostartToggle.checked = enabled;
  } catch {
    // Autostart may be unavailable in unpackaged dev sessions.
  }
}

document.addEventListener("DOMContentLoaded", () => {
  void init();
});
