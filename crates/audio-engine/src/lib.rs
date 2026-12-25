//! Cross-platform lock-free real-time audio engine for ClearMic.
//!
//! Built on `cpal` 0.17, `ringbuf` 0.4, `rubato` 0.16, and `dsp-core`.

pub mod devices;
pub mod params;
pub mod resampler;
pub mod worker;

pub use devices::{
    choose_input_config, choose_output_config, find_device_info, is_blackhole_2ch_name,
    is_blackhole_name, is_builtin_mic_name, is_builtin_speaker_name, is_clearmic_name,
    is_vbcable_input_name, is_vbcable_output_name, is_virtual_loopback_input_name, list_devices,
    validate_routing, AudioDeviceInfo, AudioDeviceList, DeviceRef, NegotiatedConfig,
    RoutingSelection, RoutingValidation,
};
pub use params::{
    sanitize_buffer_size, MeterSnapshot, MonitorMode, SharedMeters, SharedParams, StreamKind,
};
pub use resampler::MonoResampler;
pub use worker::{StallWatchdog, STALL_TIMEOUT};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{BufferSize, Device, Sample, SampleFormat, Stream, StreamConfig};
use dsp_core::{db_to_linear, DfNet3Denoiser, DspParams, NeuralEngine, SoftLimiter, DSP_SAMPLE_RATE};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use worker::{spawn_worker, MonitorWorkerSwap, WorkerConfig, WorkerHandle};

const INPUT_RB_CAPACITY: usize = 32_768;
const OUTPUT_RB_CAPACITY: usize = 32_768;
const CMD_RB_CAPACITY: usize = 4;
const GARBAGE_RB_CAPACITY: usize = 8;

/// Errors returned by [`AudioEngine`] control operations.
#[derive(Debug, Error)]
pub enum AudioEngineError {
    #[error("No microphone device selected")]
    NoInputSelected,
    #[error("Device not found: {0}")]
    DeviceNotFound(String),
    #[error("No supported stream configuration for \"{0}\"")]
    NoSupportedConfig(String),
    #[error("Routing blocked: {0}")]
    RoutingBlocked(String),
    #[error("Audio stream error: {0}")]
    StreamError(String),
    #[error("Resampler error: {0}")]
    ResamplerError(String),
    #[error("Worker error: {0}")]
    WorkerError(String),
}

/// Complete device & latency routing configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoutingConfig {
    pub input: Option<DeviceRef>,
    pub discord_output: Option<DeviceRef>,
    pub monitor_output: Option<DeviceRef>,
    pub monitor_enabled: bool,
    pub buffer_size: u32,
}

/// Live audio engine status surfaced to the UI.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineStatus {
    pub running: bool,
    pub input_active: bool,
    pub discord_active: bool,
    pub monitor_active: bool,
    pub input_rate: Option<u32>,
    pub discord_rate: Option<u32>,
    pub monitor_rate: Option<u32>,
    pub buffer_size: u32,
    pub resampling_active: bool,
    pub used_default_buffer_fallback: bool,
    pub stalled: bool,
    pub error: Option<String>,
    pub warning: Option<String>,
}

/// Pure helper: downmixes an interleaved multi-channel frame slice to mono `f32`.
#[inline]
pub fn downmix_to_mono_f32<T: Sample>(data: &[T], channels: usize, out: &mut [f32]) -> usize
where
    f32: cpal::FromSample<T>,
{
    let ch = channels.max(1);
    let frames = (data.len() / ch).min(out.len());
    let inv_ch = 1.0 / (ch as f32);
    for (f, dst) in out.iter_mut().take(frames).enumerate() {
        let base = f * ch;
        let mut sum = 0.0_f32;
        for c in 0..ch {
            let s: f32 = data[base + c].to_sample();
            sum += if s.is_finite() { s } else { 0.0 };
        }
        *dst = sum * inv_ch;
    }
    frames
}

/// Pure helper: duplicates a mono `f32` sample across all output channels of one frame.
#[inline]
pub fn write_mono_to_frame<T: Sample>(mono: f32, frame: &mut [T])
where
    T: cpal::FromSample<f32>,
{
    let clean = if mono.is_finite() { mono } else { 0.0 };
    let out = T::from_sample(clean);
    for ch in frame.iter_mut() {
        *ch = out;
    }
}

/// Dual-output real-time audio engine controller.
pub struct AudioEngine {
    shared_params: Arc<SharedParams>,
    shared_meters: Arc<SharedMeters>,

    input_stream: Option<Stream>,
    discord_stream: Option<Stream>,
    monitor_stream: Option<Stream>,
    worker: Option<WorkerHandle>,

    // Lock-free command/garbage queues to hot-swap monitor ringbuffers cleanly.
    in_cmd_prod: Option<HeapProd<Option<HeapProd<f32>>>>,
    in_garbage_cons: Option<HeapCons<Option<HeapProd<f32>>>>,
    worker_cmd_prod: Option<HeapProd<Option<MonitorWorkerSwap>>>,
    worker_garbage_cons: Option<HeapCons<Option<MonitorWorkerSwap>>>,

    // Lazy off-RT DeepFilterNet3 loader & lock-free handoff (cached across device restarts).
    cached_dfnet3: Arc<Mutex<Option<Box<DfNet3Denoiser>>>>,
    dfnet_cmd_prod: Arc<Mutex<Option<HeapProd<Box<DfNet3Denoiser>>>>>,
    dfnet_garbage_cons: Option<HeapCons<Box<DfNet3Denoiser>>>,
    active_worker_thread: Arc<Mutex<Option<thread::Thread>>>,
    dfnet3_loaded_in_worker: Arc<AtomicBool>,
    dfnet3_init_in_flight: Arc<AtomicBool>,

    last_routing: Option<RoutingConfig>,
    input_rate: Option<u32>,
    discord_rate: Option<u32>,
    monitor_rate: Option<u32>,
    buffer_size: u32,
    used_default_buffer_fallback: bool,
    warning: Option<String>,
}

impl AudioEngine {
    pub fn new(initial_dsp: DspParams) -> Self {
        Self {
            shared_params: Arc::new(SharedParams::new(initial_dsp)),
            shared_meters: Arc::new(SharedMeters::new()),
            input_stream: None,
            discord_stream: None,
            monitor_stream: None,
            worker: None,
            in_cmd_prod: None,
            in_garbage_cons: None,
            worker_cmd_prod: None,
            worker_garbage_cons: None,
            cached_dfnet3: Arc::new(Mutex::new(None)),
            dfnet_cmd_prod: Arc::new(Mutex::new(None)),
            dfnet_garbage_cons: None,
            active_worker_thread: Arc::new(Mutex::new(None)),
            dfnet3_loaded_in_worker: Arc::new(AtomicBool::new(false)),
            dfnet3_init_in_flight: Arc::new(AtomicBool::new(false)),
            last_routing: None,
            input_rate: None,
            discord_rate: None,
            monitor_rate: None,
            buffer_size: 256,
            used_default_buffer_fallback: false,
            warning: None,
        }
    }

    pub fn params(&self) -> Arc<SharedParams> {
        Arc::clone(&self.shared_params)
    }

    pub fn meters(&self) -> Arc<SharedMeters> {
        Arc::clone(&self.shared_meters)
    }

    pub fn meter_snapshot(&self) -> MeterSnapshot {
        self.shared_meters.snapshot()
    }

    /// Triggers a lock-free 2-second noise-floor calibration on the active DSP worker.
    pub fn calibrate_noise_floor(&self) {
        self.shared_params.trigger_calibration();
    }

    /// Clears any locked calibration fingerprint and returns to pure auto-tracking.
    pub fn reset_noise_calibration(&self) {
        self.shared_params.trigger_reset_calibration();
    }

    /// Lazily initializes `DeepFilterNet3` off the real-time thread and hands it
    /// to the active DSP worker via a lock-free SPSC ring buffer.
    ///
    /// While loading, audio continues uninterrupted on `RNNoise`. Once loaded,
    /// the model stays cached across device/buffer restarts.
    pub fn ensure_dfnet3_loaded(&mut self) {
        if !DfNet3Denoiser::is_available() {
            return;
        }
        if self.dfnet3_loaded_in_worker.load(Ordering::Acquire) {
            return;
        }

        // If a cached model is ready (e.g., from a previous routing), send it right away.
        let cached = self.cached_dfnet3.lock().ok().and_then(|mut g| g.take());
        if let Some(model) = cached {
            let mut pending = Some(model);
            if let Ok(mut tx_guard) = self.dfnet_cmd_prod.lock() {
                if let Some(tx) = tx_guard.as_mut() {
                    if let Some(m) = pending.take() {
                        match tx.try_push(m) {
                            Ok(()) => {
                                self.dfnet3_loaded_in_worker.store(true, Ordering::Release);
                                if let Ok(t_guard) = self.active_worker_thread.lock() {
                                    if let Some(t) = t_guard.as_ref() {
                                        t.unpark();
                                    }
                                }
                                return;
                            }
                            Err(returned) => {
                                // Queue full or unavailable: return back to cache.
                                pending = Some(returned);
                            }
                        }
                    }
                }
            }
            if let Some(m) = pending {
                if let Ok(mut g) = self.cached_dfnet3.lock() {
                    *g = Some(m);
                }
            }
            return;
        }

        // Spawn one-shot background loader thread if not already running.
        if self
            .dfnet3_init_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        self.shared_meters.set_dfnet3_loading(true);
        let in_flight = Arc::clone(&self.dfnet3_init_in_flight);
        let loaded_flag = Arc::clone(&self.dfnet3_loaded_in_worker);
        let cached_slot = Arc::clone(&self.cached_dfnet3);
        let tx_slot = Arc::clone(&self.dfnet_cmd_prod);
        let worker_thread_slot = Arc::clone(&self.active_worker_thread);
        let meters = Arc::clone(&self.shared_meters);

        let spawned = thread::Builder::new()
            .name("clearmic-dfnet3-init".to_string())
            .spawn(move || {
                match DfNet3Denoiser::new() {
                    Ok(model) => {
                        let boxed = Box::new(model);
                        let mut delivered = false;
                        if let Ok(mut tx_guard) = tx_slot.lock() {
                            if let Some(tx) = tx_guard.as_mut() {
                                match tx.try_push(boxed) {
                                    Ok(()) => {
                                        delivered = true;
                                        loaded_flag.store(true, Ordering::Release);
                                    }
                                    Err(returned) => {
                                        if let Ok(mut c) = cached_slot.lock() {
                                            *c = Some(returned);
                                        }
                                    }
                                }
                            } else if let Ok(mut c) = cached_slot.lock() {
                                *c = Some(boxed);
                                delivered = true;
                            }
                        } else if let Ok(mut c) = cached_slot.lock() {
                            *c = Some(boxed);
                        }
                        if delivered {
                            if let Ok(t_guard) = worker_thread_slot.lock() {
                                if let Some(t) = t_guard.as_ref() {
                                    t.unpark();
                                }
                            }
                        }
                    }
                    Err(_err) => {
                        // Graceful fallback: stay on Fast (RNNoise) if initialization fails.
                    }
                }
                meters.set_dfnet3_loading(false);
                in_flight.store(false, Ordering::Release);
            });

        if spawned.is_err() {
            self.shared_meters.set_dfnet3_loading(false);
            self.dfnet3_init_in_flight.store(false, Ordering::Release);
        }
    }

    pub fn status(&self) -> EngineStatus {
        let resampling_active = self
            .input_rate
            .map(|r| r != DSP_SAMPLE_RATE)
            .unwrap_or(false)
            || self
                .discord_rate
                .map(|r| r != DSP_SAMPLE_RATE)
                .unwrap_or(false)
            || self
                .monitor_rate
                .map(|r| r != DSP_SAMPLE_RATE)
                .unwrap_or(false);

        EngineStatus {
            running: self.input_stream.is_some() && self.worker.is_some(),
            input_active: self.input_stream.is_some(),
            discord_active: self.discord_stream.is_some(),
            monitor_active: self.monitor_stream.is_some(),
            input_rate: self.input_rate,
            discord_rate: self.discord_rate,
            monitor_rate: self.monitor_rate,
            buffer_size: self.buffer_size,
            resampling_active,
            used_default_buffer_fallback: self.used_default_buffer_fallback,
            stalled: self.shared_meters.input_stalled(),
            error: self.shared_meters.stream_error(),
            warning: self.warning.clone(),
        }
    }

    /// Validates and applies full audio routing (tearing down and rebuilding active streams).
    pub fn apply_routing(
        &mut self,
        mut cfg: RoutingConfig,
    ) -> Result<EngineStatus, AudioEngineError> {
        cfg.buffer_size = sanitize_buffer_size(cfg.buffer_size);
        self.stop();
        self.shared_meters.clear_errors_and_stall();
        self.shared_meters.reset_levels();
        self.shared_meters.reset_counters();
        self.used_default_buffer_fallback = false;
        self.warning = None;

        let inventory = devices::list_devices()?;
        let validation = devices::validate_routing(
            &inventory.inputs,
            &inventory.outputs,
            &RoutingSelection {
                input: cfg.input.clone(),
                discord_output: cfg.discord_output.clone(),
                monitor_output: cfg.monitor_output.clone(),
                monitor_enabled: cfg.monitor_enabled,
            },
        );
        if !validation.ok {
            return Err(AudioEngineError::RoutingBlocked(
                validation
                    .blocked_reason
                    .unwrap_or_else(|| "Invalid audio device pairing".to_string()),
            ));
        }
        self.warning = validation.warning;
        self.last_routing = Some(cfg.clone());
        self.buffer_size = cfg.buffer_size;

        let Some(input_ref) = cfg.input.as_ref() else {
            self.shared_params.set_monitor_enabled(cfg.monitor_enabled);
            self.shared_params.set_direct_raw_monitor(false);
            return Ok(self.status());
        };

        let host = cpal::default_host();
        let input_dev = devices::resolve_input_device(&host, input_ref)
            .ok_or_else(|| AudioEngineError::DeviceNotFound(input_ref.name.clone()))?;
        let in_neg = devices::choose_input_config(&input_dev, cfg.buffer_size)?;
        let input_rate = in_neg.config.sample_rate;

        // Optional Discord output stream (with BufferSize::Default fallback).
        let (discord_stream, discord_prod, discord_rate, disc_fallback) =
            if let Some(disc_ref) = cfg.discord_output.as_ref() {
                let disc_dev = devices::resolve_output_device(&host, disc_ref)
                    .ok_or_else(|| AudioEngineError::DeviceNotFound(disc_ref.name.clone()))?;
                let disc_neg = devices::choose_output_config(&disc_dev, cfg.buffer_size)?;
                let rate = disc_neg.config.sample_rate;
                let (stream, prod, fb) = build_discord_output_stream(
                    &disc_dev,
                    disc_neg,
                    Arc::clone(&self.shared_meters),
                    cfg.buffer_size,
                )?;
                (Some(stream), Some(prod), Some(rate), fb)
            } else {
                (None, None, None, false)
            };
        self.used_default_buffer_fallback |= disc_fallback;

        // Optional initial Monitor output stream.
        let (
            monitor_stream,
            monitor_rate,
            initial_in_raw_prod,
            initial_worker_mon,
            mon_fallback,
        ) = if cfg.monitor_enabled {
            if let Some(mon_ref) = cfg.monitor_output.as_ref() {
                let built = Self::build_monitor_pipeline(
                    &host,
                    mon_ref,
                    input_rate,
                    cfg.buffer_size,
                    Arc::clone(&self.shared_params),
                    Arc::clone(&self.shared_meters),
                )?;
                (
                    Some(built.stream),
                    Some(built.rate),
                    built.direct_raw_prod,
                    Some(built.worker_swap),
                    built.used_default_fallback,
                )
            } else {
                (None, None, None, None, false)
            }
        } else {
            (None, None, None, None, false)
        };
        self.used_default_buffer_fallback |= mon_fallback;

        let direct_raw = monitor_rate.map(|r| r == input_rate).unwrap_or(false);
        self.shared_params
            .set_monitor_enabled(monitor_stream.is_some());
        self.shared_params.set_direct_raw_monitor(direct_raw);

        // Input -> DSP worker ring buffer.
        let (input_prod, input_cons) = HeapRb::<f32>::new(INPUT_RB_CAPACITY).split();

        // Lock-free command/garbage channels for live monitor toggling.
        let (in_cmd_prod, in_cmd_cons) =
            HeapRb::<Option<HeapProd<f32>>>::new(CMD_RB_CAPACITY).split();
        let (in_garbage_prod, in_garbage_cons) =
            HeapRb::<Option<HeapProd<f32>>>::new(GARBAGE_RB_CAPACITY).split();
        let (worker_cmd_prod, worker_cmd_cons) =
            HeapRb::<Option<MonitorWorkerSwap>>::new(CMD_RB_CAPACITY).split();
        let (worker_garbage_prod, worker_garbage_cons) =
            HeapRb::<Option<MonitorWorkerSwap>>::new(GARBAGE_RB_CAPACITY).split();
        let (dfnet_cmd_prod, dfnet_cmd_cons) =
            HeapRb::<Box<DfNet3Denoiser>>::new(2).split();
        let (dfnet_garbage_prod, dfnet_garbage_cons) =
            HeapRb::<Box<DfNet3Denoiser>>::new(2).split();

        let initial_dfnet3 = self.cached_dfnet3.lock().ok().and_then(|mut g| g.take());
        let had_initial_dfnet3 = initial_dfnet3.is_some();

        // Spawn DSP worker thread before starting the input stream so we can wake it.
        let worker = spawn_worker(WorkerConfig {
            input_rate,
            discord_rate,
            input_cons,
            discord_prod,
            initial_monitor: initial_worker_mon,
            monitor_cmd_cons: worker_cmd_cons,
            monitor_garbage_prod: worker_garbage_prod,
            initial_dfnet3,
            dfnet_cmd_cons,
            dfnet_garbage_prod,
            shared_params: Arc::clone(&self.shared_params),
            shared_meters: Arc::clone(&self.shared_meters),
        })
        .map_err(AudioEngineError::WorkerError)?;

        let worker_parked = worker.parked_flag();
        let worker_thread = worker.thread().cloned();
        if let Ok(mut g) = self.active_worker_thread.lock() {
            *g = worker_thread.clone();
        }
        self.dfnet3_loaded_in_worker
            .store(had_initial_dfnet3, Ordering::Release);
        if let Ok(mut g) = self.dfnet_cmd_prod.lock() {
            *g = Some(dfnet_cmd_prod);
        }
        self.dfnet_garbage_cons = Some(dfnet_garbage_cons);

        // Try fixed buffer size first; on fallback recreate ring endpoints cleanly on control thread.
        let (input_stream, in_fallback) = match build_input_stream_once(
            &input_dev,
            &in_neg.config,
            in_neg.sample_format,
            InputCbState {
                input_prod,
                raw_prod: initial_in_raw_prod,
                cmd_cons: in_cmd_cons,
                garbage_prod: in_garbage_prod,
                shared_params: Arc::clone(&self.shared_params),
                shared_meters: Arc::clone(&self.shared_meters),
                worker_parked: Arc::clone(&worker_parked),
                worker_thread: worker_thread.clone(),
                mono_buf: [0.0; 1024],
            },
        ) {
            Ok(stream) => {
                self.in_cmd_prod = Some(in_cmd_prod);
                self.in_garbage_cons = Some(in_garbage_cons);
                self.worker = Some(worker);
                (stream, false)
            }
            Err(_first_err) => {
                // Tear down worker from failed fixed-buffer attempt and recover any cached DFNet3.
                drop(worker);
                drop(in_cmd_prod);
                drop(in_garbage_cons);
                if let Ok(mut g) = self.dfnet_cmd_prod.lock() {
                    *g = None;
                }
                if let Ok(mut g) = self.active_worker_thread.lock() {
                    *g = None;
                }
                self.drain_garbage();

                // Recreate monitor pipeline only if needed so direct_raw_prod is fresh.
                let (fresh_mon_stream, fresh_mon_rate, fresh_raw_prod, fresh_worker_mon) =
                    if cfg.monitor_enabled {
                        if let Some(mon_ref) = cfg.monitor_output.as_ref() {
                            let built = Self::build_monitor_pipeline(
                                &host,
                                mon_ref,
                                input_rate,
                                cfg.buffer_size,
                                Arc::clone(&self.shared_params),
                                Arc::clone(&self.shared_meters),
                            )?;
                            (
                                Some(built.stream),
                                Some(built.rate),
                                built.direct_raw_prod,
                                Some(built.worker_swap),
                            )
                        } else {
                            (None, None, None, None)
                        }
                    } else {
                        (None, None, None, None)
                    };

                // Also recreate discord producer if discord stream is active.
                let (fresh_disc_stream, fresh_disc_prod) =
                    if let Some(disc_ref) = cfg.discord_output.as_ref() {
                        let disc_dev = devices::resolve_output_device(&host, disc_ref)
                            .ok_or_else(|| AudioEngineError::DeviceNotFound(disc_ref.name.clone()))?;
                        let disc_neg = devices::choose_output_config(&disc_dev, cfg.buffer_size)?;
                        let (s, p, _) = build_discord_output_stream(
                            &disc_dev,
                            disc_neg,
                            Arc::clone(&self.shared_meters),
                            cfg.buffer_size,
                        )?;
                        (Some(s), Some(p))
                    } else {
                        (None, None)
                    };

                // Replace previous discord/monitor streams before restarting worker.
                self.discord_stream = fresh_disc_stream;
                self.monitor_stream = fresh_mon_stream;
                self.monitor_rate = fresh_mon_rate;

                let (ip, ic) = HeapRb::<f32>::new(INPUT_RB_CAPACITY).split();
                let (icp, icc) = HeapRb::<Option<HeapProd<f32>>>::new(CMD_RB_CAPACITY).split();
                let (igp, igc) =
                    HeapRb::<Option<HeapProd<f32>>>::new(GARBAGE_RB_CAPACITY).split();
                let (wcp, wcc) =
                    HeapRb::<Option<MonitorWorkerSwap>>::new(CMD_RB_CAPACITY).split();
                let (wgp, wgc) =
                    HeapRb::<Option<MonitorWorkerSwap>>::new(GARBAGE_RB_CAPACITY).split();
                let (dcp, dcc) = HeapRb::<Box<DfNet3Denoiser>>::new(2).split();
                let (dgp, dgc) = HeapRb::<Box<DfNet3Denoiser>>::new(2).split();
                let fb_initial_df = self.cached_dfnet3.lock().ok().and_then(|mut g| g.take());
                let fb_had_df = fb_initial_df.is_some();

                let fb_worker = spawn_worker(WorkerConfig {
                    input_rate,
                    discord_rate,
                    input_cons: ic,
                    discord_prod: fresh_disc_prod,
                    initial_monitor: fresh_worker_mon,
                    monitor_cmd_cons: wcc,
                    monitor_garbage_prod: wgp,
                    initial_dfnet3: fb_initial_df,
                    dfnet_cmd_cons: dcc,
                    dfnet_garbage_prod: dgp,
                    shared_params: Arc::clone(&self.shared_params),
                    shared_meters: Arc::clone(&self.shared_meters),
                })
                .map_err(AudioEngineError::WorkerError)?;

                let fb_parked = fb_worker.parked_flag();
                let fb_thread = fb_worker.thread().cloned();
                if let Ok(mut g) = self.active_worker_thread.lock() {
                    *g = fb_thread.clone();
                }
                self.dfnet3_loaded_in_worker
                    .store(fb_had_df, Ordering::Release);
                if let Ok(mut g) = self.dfnet_cmd_prod.lock() {
                    *g = Some(dcp);
                }
                self.dfnet_garbage_cons = Some(dgc);
                let fallback_cfg = StreamConfig {
                    buffer_size: BufferSize::Default,
                    ..in_neg.config.clone()
                };
                let stream = build_input_stream_once(
                    &input_dev,
                    &fallback_cfg,
                    in_neg.sample_format,
                    InputCbState {
                        input_prod: ip,
                        raw_prod: fresh_raw_prod,
                        cmd_cons: icc,
                        garbage_prod: igp,
                        shared_params: Arc::clone(&self.shared_params),
                        shared_meters: Arc::clone(&self.shared_meters),
                        worker_parked: fb_parked,
                        worker_thread: fb_thread,
                        mono_buf: [0.0; 1024],
                    },
                )
                .map_err(|e| AudioEngineError::StreamError(format!("Input stream: {e}")))?;

                self.in_cmd_prod = Some(icp);
                self.in_garbage_cons = Some(igc);
                self.worker_cmd_prod = Some(wcp);
                self.worker_garbage_cons = Some(wgc);
                self.worker = Some(fb_worker);
                self.input_stream = Some(stream);
                self.input_rate = Some(input_rate);
                self.discord_rate = discord_rate;
                self.used_default_buffer_fallback = true;
                if self.shared_params.neural_engine() == NeuralEngine::DeepFilterNet3 {
                    self.ensure_dfnet3_loaded();
                }
                return Ok(self.status());
            }
        };

        self.used_default_buffer_fallback |= in_fallback;
        self.input_stream = Some(input_stream);
        self.discord_stream = discord_stream;
        self.monitor_stream = monitor_stream;
        self.worker_cmd_prod = Some(worker_cmd_prod);
        self.worker_garbage_cons = Some(worker_garbage_cons);
        self.input_rate = Some(input_rate);
        self.discord_rate = discord_rate;
        self.monitor_rate = monitor_rate;
        if self.shared_params.neural_engine() == NeuralEngine::DeepFilterNet3 {
            self.ensure_dfnet3_loaded();
        }

        Ok(self.status())
    }

    /// Toggles headphone self-monitoring ON or OFF without tearing down the
    /// active microphone or Discord output streams.
    pub fn set_monitor_enabled(
        &mut self,
        enabled: bool,
        monitor_output: Option<DeviceRef>,
    ) -> Result<EngineStatus, AudioEngineError> {
        self.drain_garbage();
        self.shared_meters.clear_monitor_error();

        if let Some(last) = self.last_routing.as_mut() {
            last.monitor_enabled = enabled;
            if monitor_output.is_some() {
                last.monitor_output = monitor_output.clone();
            }
        }

        let sel = RoutingSelection {
            input: self.last_routing.as_ref().and_then(|c| c.input.clone()),
            discord_output: self
                .last_routing
                .as_ref()
                .and_then(|c| c.discord_output.clone()),
            monitor_output: monitor_output.or_else(|| {
                self.last_routing
                    .as_ref()
                    .and_then(|c| c.monitor_output.clone())
            }),
            monitor_enabled: enabled,
        };
        let inventory = devices::list_devices()?;
        let validation = devices::validate_routing(&inventory.inputs, &inventory.outputs, &sel);
        if !validation.ok {
            return Err(AudioEngineError::RoutingBlocked(
                validation
                    .blocked_reason
                    .unwrap_or_else(|| "Invalid monitor device".to_string()),
            ));
        }
        self.warning = validation.warning;

        let Some(input_rate) = self.input_rate else {
            self.shared_params.set_monitor_enabled(enabled);
            return Ok(self.status());
        };

        if !enabled {
            self.shared_params.set_monitor_enabled(false);
            self.shared_params.set_direct_raw_monitor(false);
            if let Some(tx) = self.in_cmd_prod.as_mut() {
                let _ = tx.try_push(None);
            }
            if let Some(tx) = self.worker_cmd_prod.as_mut() {
                let _ = tx.try_push(None);
            }
            if let Some(w) = self.worker.as_ref() {
                w.wake();
            }
            self.monitor_stream = None;
            self.monitor_rate = None;
            self.drain_garbage();
            return Ok(self.status());
        }

        let Some(mon_ref) = sel.monitor_output.as_ref() else {
            return Err(AudioEngineError::DeviceNotFound(
                "No headphones device selected".to_string(),
            ));
        };

        // Disable previous monitor producers before opening the replacement stream.
        self.shared_params.set_monitor_enabled(false);
        self.shared_params.set_direct_raw_monitor(false);
        if let Some(tx) = self.in_cmd_prod.as_mut() {
            let _ = tx.try_push(None);
        }
        if let Some(tx) = self.worker_cmd_prod.as_mut() {
            let _ = tx.try_push(None);
        }
        self.monitor_stream = None;

        let host = cpal::default_host();
        let built = Self::build_monitor_pipeline(
            &host,
            mon_ref,
            input_rate,
            self.buffer_size,
            Arc::clone(&self.shared_params),
            Arc::clone(&self.shared_meters),
        )?;
        self.used_default_buffer_fallback |= built.used_default_fallback;
        let direct_raw = built.rate == input_rate;

        if let Some(tx) = self.in_cmd_prod.as_mut() {
            let _ = tx.try_push(built.direct_raw_prod);
        }
        if let Some(tx) = self.worker_cmd_prod.as_mut() {
            let _ = tx.try_push(Some(built.worker_swap));
        }
        self.shared_params.set_direct_raw_monitor(direct_raw);
        self.shared_params.set_monitor_enabled(true);
        self.monitor_stream = Some(built.stream);
        self.monitor_rate = Some(built.rate);
        if let Some(w) = self.worker.as_ref() {
            w.wake();
        }
        self.drain_garbage();

        Ok(self.status())
    }

    /// Rebuilds active streams from the last valid routing configuration.
    pub fn reconnect(&mut self) -> Result<EngineStatus, AudioEngineError> {
        let Some(cfg) = self.last_routing.clone() else {
            return Ok(self.status());
        };
        self.apply_routing(cfg)
    }

    /// Stops all streams and shuts down the DSP worker cleanly.
    pub fn stop(&mut self) {
        self.shared_params.set_monitor_enabled(false);
        self.shared_params.set_direct_raw_monitor(false);
        self.input_stream = None;
        self.discord_stream = None;
        self.monitor_stream = None;
        if let Some(mut w) = self.worker.take() {
            w.stop();
        }
        if let Ok(mut g) = self.dfnet_cmd_prod.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.active_worker_thread.lock() {
            *g = None;
        }
        self.drain_garbage();
        self.dfnet3_loaded_in_worker.store(false, Ordering::Release);
        self.in_cmd_prod = None;
        self.in_garbage_cons = None;
        self.worker_cmd_prod = None;
        self.worker_garbage_cons = None;
        self.dfnet_garbage_cons = None;
        self.input_rate = None;
        self.discord_rate = None;
        self.monitor_rate = None;
        self.shared_meters.set_input_stalled(false);
        self.shared_meters.reset_levels();
    }

    fn drain_garbage(&mut self) {
        if let Some(gc) = self.in_garbage_cons.as_mut() {
            while gc.try_pop().is_some() {}
        }
        if let Some(gc) = self.worker_garbage_cons.as_mut() {
            while gc.try_pop().is_some() {}
        }
        if let Some(gc) = self.dfnet_garbage_cons.as_mut() {
            while let Some(returned) = gc.try_pop() {
                if let Ok(mut slot) = self.cached_dfnet3.lock() {
                    *slot = Some(returned);
                }
            }
        }
    }

    fn build_monitor_pipeline(
        host: &cpal::Host,
        mon_ref: &DeviceRef,
        input_rate: u32,
        buffer_size: u32,
        shared_params: Arc<SharedParams>,
        shared_meters: Arc<SharedMeters>,
    ) -> Result<BuiltMonitor, AudioEngineError> {
        let mon_dev = devices::resolve_output_device(host, mon_ref)
            .ok_or_else(|| AudioEngineError::DeviceNotFound(mon_ref.name.clone()))?;
        let mon_neg = devices::choose_output_config(&mon_dev, buffer_size)?;
        let mon_rate = mon_neg.config.sample_rate;

        let dsp_to_mon = MonoResampler::new(DSP_SAMPLE_RATE, mon_rate)
            .map_err(|e| AudioEngineError::ResamplerError(e.to_string()))?;
        let raw_to_mon = MonoResampler::new(DSP_SAMPLE_RATE, mon_rate)
            .map_err(|e| AudioEngineError::ResamplerError(e.to_string()))?;

        let (stream, proc_prod, raw_prod, used_default_fallback) = build_monitor_output_stream(
            &mon_dev,
            mon_neg,
            shared_params,
            shared_meters,
            buffer_size,
        )?;

        let (direct_raw_prod, worker_raw_prod) = if mon_rate == input_rate {
            (Some(raw_prod), None)
        } else {
            (None, Some(raw_prod))
        };

        Ok(BuiltMonitor {
            stream,
            rate: mon_rate,
            direct_raw_prod,
            worker_swap: MonitorWorkerSwap {
                proc_prod: Some(proc_prod),
                raw_prod: worker_raw_prod,
                dsp_to_mon,
                raw_to_mon,
            },
            used_default_fallback,
        })
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

struct BuiltMonitor {
    stream: Stream,
    rate: u32,
    direct_raw_prod: Option<HeapProd<f32>>,
    worker_swap: MonitorWorkerSwap,
    used_default_fallback: bool,
}

// ---------------------------------------------------------------------------
// Input callback (0-alloc, 0-mutex, 0-log)
// ---------------------------------------------------------------------------

struct InputCbState {
    input_prod: HeapProd<f32>,
    raw_prod: Option<HeapProd<f32>>,
    cmd_cons: HeapCons<Option<HeapProd<f32>>>,
    garbage_prod: HeapProd<Option<HeapProd<f32>>>,
    shared_params: Arc<SharedParams>,
    shared_meters: Arc<SharedMeters>,
    worker_parked: Arc<AtomicBool>,
    worker_thread: Option<thread::Thread>,
    mono_buf: [f32; 1024],
}

impl InputCbState {
    #[inline]
    fn handle<T: Sample>(&mut self, data: &[T], channels: usize)
    where
        f32: cpal::FromSample<T>,
    {
        while let Some(next_raw) = self.cmd_cons.try_pop() {
            let old = std::mem::replace(&mut self.raw_prod, next_raw);
            let _ = self.garbage_prod.try_push(old);
        }

        let ch = channels.max(1);
        let total_frames = data.len() / ch;
        let mut frame_offset = 0;

        let direct_raw = self.shared_params.direct_raw_monitor()
            && self.shared_params.monitor_enabled()
            && self.shared_params.monitor_mode() == MonitorMode::Raw;
        let raw_gain = if direct_raw {
            db_to_linear(self.shared_params.input_gain_db().clamp(-24.0, 24.0))
        } else {
            1.0
        };

        while frame_offset < total_frames {
            let max_frames = self.mono_buf.len().min(total_frames - frame_offset);
            let start = frame_offset * ch;
            let end = (frame_offset + max_frames) * ch;
            let n = downmix_to_mono_f32(&data[start..end], ch, &mut self.mono_buf);

            let pushed = self.input_prod.push_slice(&self.mono_buf[..n]);
            if pushed < n {
                self.shared_meters.add_input_overruns((n - pushed) as u64);
            }

            if direct_raw {
                if let Some(raw_prod) = self.raw_prod.as_mut() {
                    if (raw_gain - 1.0).abs() > 1e-4 {
                        for s in self.mono_buf[..n].iter_mut() {
                            *s *= raw_gain;
                        }
                    }
                    let _ = raw_prod.push_slice(&self.mono_buf[..n]);
                }
            }

            frame_offset += n;
        }

        self.shared_meters.add_input_heartbeat(total_frames as u64);

        if self.worker_parked.swap(false, Ordering::AcqRel) {
            if let Some(t) = self.worker_thread.as_ref() {
                t.unpark();
            }
        }
    }
}

fn build_input_stream_once(
    device: &Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    mut state: InputCbState,
) -> Result<Stream, String> {
    let channels = config.channels as usize;
    let err_meters = Arc::clone(&state.shared_meters);
    let err_cb = move |err: cpal::StreamError| {
        err_meters.record_stream_error(StreamKind::Input, err.to_string());
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| state.handle(data, channels),
            err_cb,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| state.handle(data, channels),
            err_cb,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| state.handle(data, channels),
            err_cb,
            None,
        ),
        SampleFormat::I32 => device.build_input_stream(
            config,
            move |data: &[i32], _| state.handle(data, channels),
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported input sample format: {other:?}")),
    }
    .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Discord output callback (0-alloc, 0-mutex, 0-log, drift guard)
// ---------------------------------------------------------------------------

fn build_discord_output_stream(
    device: &Device,
    neg: NegotiatedConfig,
    meters: Arc<SharedMeters>,
    buffer_size: u32,
) -> Result<(Stream, HeapProd<f32>, bool), AudioEngineError> {
    let (prod, cons) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();
    match build_discord_output_once(
        device,
        &neg.config,
        neg.sample_format,
        cons,
        Arc::clone(&meters),
        buffer_size,
    ) {
        Ok(stream) => Ok((stream, prod, false)),
        Err(_first_err) => {
            let (prod_fb, cons_fb) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();
            let fallback_cfg = StreamConfig {
                buffer_size: BufferSize::Default,
                ..neg.config.clone()
            };
            let stream = build_discord_output_once(
                device,
                &fallback_cfg,
                neg.sample_format,
                cons_fb,
                meters,
                buffer_size,
            )
            .map_err(|e| AudioEngineError::StreamError(format!("Discord output stream: {e}")))?;
            Ok((stream, prod_fb, true))
        }
    }
}

struct DiscordCbState {
    cons: HeapCons<f32>,
    channels: usize,
    prime_fill: usize,
    max_fill: usize,
    target_fill: usize,
    primed: bool,
    last_sample: f32,
    meters: Arc<SharedMeters>,
}

impl DiscordCbState {
    #[inline]
    fn render<T: Sample>(&mut self, data: &mut [T])
    where
        T: cpal::FromSample<f32>,
    {
        let ch = self.channels;
        let out_frames = data.len() / ch;

        // Generous clock-drift guard so normal OS jitter never trims samples.
        let occ = self.cons.occupied_len();
        if occ > self.max_fill {
            self.cons.skip(occ - self.target_fill);
        }

        // Initial / recovery priming prevents sputtering on uneven startup callbacks.
        if !self.primed {
            if self.cons.occupied_len() < self.prime_fill {
                for f in 0..out_frames {
                    write_mono_to_frame(0.0, &mut data[f * ch..(f + 1) * ch]);
                }
                self.meters.add_discord_heartbeat(out_frames as u64);
                return;
            }
            self.primed = true;
        }

        let mut had_underrun = false;
        for f in 0..out_frames {
            let s = match self.cons.try_pop() {
                Some(v) if v.is_finite() => {
                    self.last_sample = v;
                    v
                }
                _ => {
                    had_underrun = true;
                    // Smooth fade-out prevents clicks on underrun.
                    self.last_sample *= 0.85;
                    if self.last_sample.abs() < 1e-5 {
                        self.last_sample = 0.0;
                    }
                    self.last_sample
                }
            };
            write_mono_to_frame(SoftLimiter::process_sample(s), &mut data[f * ch..(f + 1) * ch]);
        }

        if had_underrun {
            self.primed = false;
            self.meters.add_discord_underrun();
        }
        self.meters.add_discord_heartbeat(out_frames as u64);
    }
}

fn build_discord_output_once(
    device: &Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    cons: HeapCons<f32>,
    meters: Arc<SharedMeters>,
    buffer_size: u32,
) -> Result<Stream, String> {
    let err_meters = Arc::clone(&meters);
    let mut state = DiscordCbState {
        cons,
        channels: config.channels.max(1) as usize,
        prime_fill: (buffer_size as usize * 2).max(960),
        max_fill: (buffer_size as usize * 12).max(4_800),
        target_fill: (buffer_size as usize * 3).max(1_440),
        primed: false,
        last_sample: 0.0,
        meters,
    };

    let err_cb = move |err: cpal::StreamError| {
        err_meters.record_stream_error(StreamKind::Discord, err.to_string());
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            config,
            move |data: &mut [f32], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            config,
            move |data: &mut [i16], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            config,
            move |data: &mut [u16], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::I32 => device.build_output_stream(
            config,
            move |data: &mut [i32], _| state.render(data),
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported Discord output format: {other:?}")),
    }
    .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Monitor output callback (0-alloc, 0-mutex, 0-log, volume smoothing + clip)
// ---------------------------------------------------------------------------

fn build_monitor_output_stream(
    device: &Device,
    neg: NegotiatedConfig,
    shared_params: Arc<SharedParams>,
    shared_meters: Arc<SharedMeters>,
    buffer_size: u32,
) -> Result<(Stream, HeapProd<f32>, HeapProd<f32>, bool), AudioEngineError> {
    let (proc_prod, proc_cons) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();
    let (raw_prod, raw_cons) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();

    match build_monitor_output_once(
        device,
        &neg.config,
        neg.sample_format,
        proc_cons,
        raw_cons,
        Arc::clone(&shared_params),
        Arc::clone(&shared_meters),
        buffer_size,
    ) {
        Ok(stream) => Ok((stream, proc_prod, raw_prod, false)),
        Err(_first_err) => {
            let (pp, pc) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();
            let (rp, rc) = HeapRb::<f32>::new(OUTPUT_RB_CAPACITY).split();
            let fallback_cfg = StreamConfig {
                buffer_size: BufferSize::Default,
                ..neg.config.clone()
            };
            let stream = build_monitor_output_once(
                device,
                &fallback_cfg,
                neg.sample_format,
                pc,
                rc,
                shared_params,
                shared_meters,
                buffer_size,
            )
            .map_err(|e| AudioEngineError::StreamError(format!("Headphones stream: {e}")))?;
            Ok((stream, pp, rp, true))
        }
    }
}

struct MonitorCbState {
    proc_cons: HeapCons<f32>,
    raw_cons: HeapCons<f32>,
    channels: usize,
    prime_fill_proc: usize,
    max_fill_proc: usize,
    target_fill_proc: usize,
    prime_fill_raw: usize,
    max_fill_raw: usize,
    target_fill_raw: usize,
    last_mode: MonitorMode,
    primed: bool,
    smoothed_vol: f32,
    last_sample: f32,
    shared_params: Arc<SharedParams>,
    shared_meters: Arc<SharedMeters>,
}

impl MonitorCbState {
    #[inline]
    fn render<T: Sample>(&mut self, data: &mut [T])
    where
        T: cpal::FromSample<f32>,
    {
        let ch = self.channels;
        let out_frames = data.len() / ch;
        let mode = self.shared_params.monitor_mode();
        let target_vol = self.shared_params.monitor_volume();

        if mode != self.last_mode {
            self.last_mode = mode;
            self.primed = false;
            self.last_sample = 0.0;
        }

        // Keep the inactive ring empty so switching Raw <-> Processed never plays stale audio.
        let (active, prime_fill, max_fill, target_fill) = match mode {
            MonitorMode::Processed => {
                let inactive_occ = self.raw_cons.occupied_len();
                if inactive_occ > 0 {
                    self.raw_cons.skip(inactive_occ);
                }
                (
                    &mut self.proc_cons,
                    self.prime_fill_proc,
                    self.max_fill_proc,
                    self.target_fill_proc,
                )
            }
            MonitorMode::Raw => {
                let inactive_occ = self.proc_cons.occupied_len();
                if inactive_occ > 0 {
                    self.proc_cons.skip(inactive_occ);
                }
                (
                    &mut self.raw_cons,
                    self.prime_fill_raw,
                    self.max_fill_raw,
                    self.target_fill_raw,
                )
            }
        };

        let occ = active.occupied_len();
        if occ > max_fill {
            active.skip(occ - target_fill);
        }

        if !self.primed {
            if active.occupied_len() < prime_fill {
                for f in 0..out_frames {
                    write_mono_to_frame(0.0, &mut data[f * ch..(f + 1) * ch]);
                }
                self.shared_meters.add_monitor_heartbeat(out_frames as u64);
                return;
            }
            self.primed = true;
        }

        let mut had_underrun = false;
        for f in 0..out_frames {
            // Smooth volume changes to prevent zipper noise.
            self.smoothed_vol = self.smoothed_vol * 0.995 + target_vol * 0.005;

            let s = match active.try_pop() {
                Some(v) if v.is_finite() => {
                    self.last_sample = v;
                    v
                }
                _ => {
                    had_underrun = true;
                    self.last_sample *= 0.85;
                    if self.last_sample.abs() < 1e-5 {
                        self.last_sample = 0.0;
                    }
                    self.last_sample
                }
            };
            let gained = SoftLimiter::process_sample(s * self.smoothed_vol);
            write_mono_to_frame(gained, &mut data[f * ch..(f + 1) * ch]);
        }

        if had_underrun {
            self.primed = false;
            self.shared_meters.add_monitor_underrun();
        }
        self.shared_meters.add_monitor_heartbeat(out_frames as u64);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_monitor_output_once(
    device: &Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    proc_cons: HeapCons<f32>,
    raw_cons: HeapCons<f32>,
    shared_params: Arc<SharedParams>,
    shared_meters: Arc<SharedMeters>,
    buffer_size: u32,
) -> Result<Stream, String> {
    let err_meters = Arc::clone(&shared_meters);
    let smoothed_vol = shared_params.monitor_volume();
    let initial_mode = shared_params.monitor_mode();
    let mut state = MonitorCbState {
        proc_cons,
        raw_cons,
        channels: config.channels.max(1) as usize,
        prime_fill_proc: (buffer_size as usize * 2).max(960),
        max_fill_proc: (buffer_size as usize * 12).max(4_800),
        target_fill_proc: (buffer_size as usize * 3).max(1_440),
        prime_fill_raw: (buffer_size as usize).max(256),
        max_fill_raw: (buffer_size as usize * 8).max(2_400),
        target_fill_raw: (buffer_size as usize * 2).max(512),
        last_mode: initial_mode,
        primed: false,
        smoothed_vol,
        last_sample: 0.0,
        shared_params,
        shared_meters,
    };

    let err_cb = move |err: cpal::StreamError| {
        err_meters.record_stream_error(StreamKind::Monitor, err.to_string());
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            config,
            move |data: &mut [f32], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            config,
            move |data: &mut [i16], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            config,
            move |data: &mut [u16], _| state.render(data),
            err_cb,
            None,
        ),
        SampleFormat::I32 => device.build_output_stream(
            config,
            move |data: &mut [i32], _| state.render(data),
            err_cb,
            None,
        ),
        other => return Err(format!("Unsupported monitor output format: {other:?}")),
    }
    .map_err(|e| e.to_string())?;

    stream.play().map_err(|e| e.to_string())?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::time::{Duration, Instant};

    fn fake_device(id: &str, name: &str) -> AudioDeviceInfo {
        let is_clearmic = is_clearmic_name(name);
        let is_blackhole = is_blackhole_name(name);
        let is_vbcable_input = is_vbcable_input_name(name);
        let is_vbcable_output = is_vbcable_output_name(name);
        AudioDeviceInfo {
            id: id.to_string(),
            name: name.to_string(),
            is_default: false,
            is_virtual: is_clearmic || is_blackhole || is_vbcable_input || is_vbcable_output,
            is_clearmic,
            is_blackhole,
            is_vbcable_input,
            is_vbcable_output,
            is_builtin_speaker: is_builtin_speaker_name(name),
            is_builtin_mic: is_builtin_mic_name(name),
            default_sample_rate: Some(48_000),
            supports_48khz: true,
        }
    }

    #[test]
    fn resampler_passthrough_and_44100_48000_roundtrip() {
        // 1. Pass-through at 48 kHz
        let mut pt = MonoResampler::new(48_000, 48_000).unwrap();
        assert!(!pt.is_active());
        let src = vec![0.25_f32; 256];
        let mut out_pt = Vec::new();
        pt.process_push(&src, |c| out_pt.extend_from_slice(c));
        assert_eq!(out_pt, src);

        // 2. 44.1 kHz -> 48 kHz -> 44.1 kHz 1 kHz tone roundtrip
        let mut up = MonoResampler::new(44_100, 48_000).unwrap();
        let mut down = MonoResampler::new(48_000, 44_100).unwrap();
        assert!(up.is_active());
        assert!(down.is_active());

        let len = 44_100 / 2; // 0.5 s
        let input: Vec<f32> = (0..len)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / 44_100.0).sin() * 0.5)
            .collect();

        let mut mid = Vec::new();
        for chunk in input.chunks(100) {
            up.process_push(chunk, |c| mid.extend_from_slice(c));
        }

        let mut roundtrip = Vec::new();
        for chunk in mid.chunks(120) {
            down.process_push(chunk, |c| roundtrip.extend_from_slice(c));
        }

        assert!(mid.iter().all(|s| s.is_finite()));
        assert!(roundtrip.iter().all(|s| s.is_finite()));
        assert!(
            mid.len() > (len as f32 * 48_000.0 / 44_100.0 * 0.96) as usize,
            "unexpected upsampled length: {}",
            mid.len()
        );

        let settle = 4_000;
        let out_rms = (roundtrip[settle..]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum::<f64>()
            / (roundtrip.len() - settle) as f64)
            .sqrt() as f32;
        let expected_rms = 0.5 / 2.0_f32.sqrt();
        let delta_db = 20.0 * (out_rms / expected_rms).log10();
        assert!(
            delta_db.abs() < 0.75,
            "expected roundtrip RMS within ±0.75 dB, got {delta_db:+.3} dB"
        );
    }

    #[test]
    fn channel_downmix_and_stereo_upmix() {
        let stereo = [1.0_f32, 0.0, 0.5, 0.5, -0.4, -0.8, f32::NAN, 0.4];
        let mut mono = [0.0_f32; 4];
        let n = downmix_to_mono_f32(&stereo, 2, &mut mono);
        assert_eq!(n, 4);
        assert!((mono[0] - 0.5).abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
        assert!((mono[2] + 0.6).abs() < 1e-6);
        assert!((mono[3] - 0.2).abs() < 1e-6);

        let mut frame = [0.0_f32; 2];
        write_mono_to_frame(0.75, &mut frame);
        assert_eq!(frame, [0.75, 0.75]);

        let mut frame_i16 = [0_i16; 2];
        write_mono_to_frame(0.5, &mut frame_i16);
        assert!(frame_i16[0] > 16_000 && frame_i16[0] == frame_i16[1]);
    }

    #[test]
    fn virtual_device_detection_macos_and_windows() {
        assert!(is_clearmic_name("ClearMic"));
        assert!(is_clearmic_name("ClearMic (ClearMic)"));
        assert!(is_clearmic_name("clearmic"));
        assert!(!is_clearmic_name("MacBook Pro Microphone"));
        assert!(is_virtual_loopback_input_name("ClearMic"));

        assert!(is_blackhole_name("BlackHole 2ch"));
        assert!(is_blackhole_2ch_name("BlackHole 2ch"));
        assert!(is_blackhole_name("BlackHole 16ch"));
        assert!(!is_blackhole_2ch_name("BlackHole 16ch"));
        assert!(is_virtual_loopback_input_name("BlackHole 2ch"));

        assert!(is_vbcable_input_name("CABLE Input (VB-Audio Virtual Cable)"));
        assert!(is_vbcable_output_name("CABLE Output (VB-Audio Virtual Cable)"));
        assert!(is_virtual_loopback_input_name(
            "CABLE Output (VB-Audio Virtual Cable)"
        ));
        assert!(!is_virtual_loopback_input_name("HyperX QuadCast S"));
        assert!(!is_virtual_loopback_input_name("MacBook Pro Microphone"));

        assert!(is_builtin_speaker_name("MacBook Pro Speakers"));
        assert!(is_builtin_speaker_name("Speakers (Realtek(R) Audio)"));
        assert!(is_builtin_mic_name("MacBook Pro Microphone"));
    }

    #[test]
    fn feedback_loop_guard_blocks_and_warns_properly() {
        let inputs = vec![
            fake_device("mic-1", "MacBook Pro Microphone"),
            fake_device("cm-in", "ClearMic"),
            fake_device("bh-in", "BlackHole 2ch"),
            fake_device("airpods-in", "AirPods Pro"),
            fake_device("usb-in", "Blue Yeti"),
        ];
        let outputs = vec![
            fake_device("spk-1", "MacBook Pro Speakers"),
            fake_device("cm-out", "ClearMic"),
            fake_device("bh-out", "BlackHole 2ch"),
            fake_device("airpods-out", "AirPods Pro"),
            fake_device("hp-1", "WH-1000XM5 Headphones"),
        ];

        // 0. Block ClearMic virtual mic as Mic input.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(Some("cm-in".into()), "ClearMic")),
                discord_output: Some(DeviceRef::new(Some("cm-out".into()), "ClearMic")),
                monitor_output: None,
                monitor_enabled: false,
            },
        );
        assert!(!r.ok);
        assert!(r.blocked_reason.unwrap().contains("virtual loopback"));

        // 1. Block BlackHole as Mic input.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(Some("bh-in".into()), "BlackHole 2ch")),
                discord_output: Some(DeviceRef::new(Some("bh-out".into()), "BlackHole 2ch")),
                monitor_output: None,
                monitor_enabled: false,
            },
        );
        assert!(!r.ok);
        assert!(r.blocked_reason.unwrap().contains("virtual loopback"));

        // 2. Block Discord output == Monitor output when monitor enabled.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(Some("usb-in".into()), "Blue Yeti")),
                discord_output: Some(DeviceRef::new(Some("hp-1".into()), "WH-1000XM5 Headphones")),
                monitor_output: Some(DeviceRef::new(Some("hp-1".into()), "WH-1000XM5 Headphones")),
                monitor_enabled: true,
            },
        );
        assert!(!r.ok);

        // 3. Block built-in mic + built-in speakers while monitoring.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(
                    Some("mic-1".into()),
                    "MacBook Pro Microphone",
                )),
                discord_output: Some(DeviceRef::new(Some("bh-out".into()), "BlackHole 2ch")),
                monitor_output: Some(DeviceRef::new(
                    Some("spk-1".into()),
                    "MacBook Pro Speakers",
                )),
                monitor_enabled: true,
            },
        );
        assert!(!r.ok);

        // 4. Warn (non-blocking) when a headset shares a name on macOS CoreAudio.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(Some("airpods-in".into()), "AirPods Pro")),
                discord_output: Some(DeviceRef::new(Some("bh-out".into()), "BlackHole 2ch")),
                monitor_output: Some(DeviceRef::new(Some("airpods-out".into()), "AirPods Pro")),
                monitor_enabled: true,
            },
        );
        assert!(r.ok);
        assert!(r.warning.is_some());

        // 5. Clean valid routing passes with no warning.
        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(DeviceRef::new(Some("usb-in".into()), "Blue Yeti")),
                discord_output: Some(DeviceRef::new(Some("bh-out".into()), "BlackHole 2ch")),
                monitor_output: Some(DeviceRef::new(Some("hp-1".into()), "WH-1000XM5 Headphones")),
                monitor_enabled: true,
            },
        );
        assert!(r.ok);
        assert!(r.warning.is_none());
    }

    #[test]
    fn usb_mic_headphone_jack_is_allowed_for_monitoring() {
        let inputs = vec![fake_device(
            "wasapi:{0.0.1.00000000}.{4636e402-8d1a-490d-b05a-e029959dd12c}",
            "Microphone (fifine Microphone)",
        )];
        let outputs = vec![
            fake_device(
                "wasapi:{0.0.0.00000000}.{75b95756-5f2a-4d77-8a3b-4969f505e3ff}",
                "CABLE Input (VB-Audio Virtual Cable)",
            ),
            fake_device(
                "wasapi:{0.0.0.00000000}.{e7235b19-0558-4407-9a3a-6ff37bfa7fff}",
                "Speakers (fifine Microphone)",
            ),
        ];

        let r = validate_routing(
            &inputs,
            &outputs,
            &RoutingSelection {
                input: Some(inputs[0].to_ref()),
                discord_output: Some(outputs[0].to_ref()),
                monitor_output: Some(outputs[1].to_ref()),
                monitor_enabled: true,
            },
        );
        assert!(
            r.ok,
            "USB mic headphone jack labeled Speakers (...) must never be hard-blocked: {:?}",
            r.blocked_reason
        );
        assert!(r.blocked_reason.is_none());
    }

    #[test]
    fn device_matching_prefers_stable_id_then_name() {
        let devs = vec![
            fake_device("id-aaa", "USB Audio"),
            fake_device("id-bbb", "USB Audio"),
        ];

        // Exact stable ID wins even when two devices share the same display name.
        let hit = find_device_info(&devs, &DeviceRef::new(Some("id-bbb".into()), "USB Audio"))
            .unwrap();
        assert_eq!(hit.id, "id-bbb");

        // Stale ID falls back cleanly to case-insensitive display name.
        let fallback =
            find_device_info(&devs, &DeviceRef::new(Some("id-gone".into()), "usb audio")).unwrap();
        assert_eq!(fallback.id, "id-aaa");
    }

    #[test]
    fn stall_watchdog_flags_and_clears() {
        let t0 = Instant::now();
        let mut wd = StallWatchdog::new(0, t0, Duration::from_secs(2));

        assert!(!wd.check(0, t0 + Duration::from_millis(1_500)));
        assert!(wd.check(0, t0 + Duration::from_millis(2_000)));
        assert!(wd.check(0, t0 + Duration::from_millis(3_000)));

        // Any new frame clears the stalled flag immediately.
        assert!(!wd.check(256, t0 + Duration::from_millis(3_100)));
        assert!(!wd.check(256, t0 + Duration::from_millis(4_500)));
        assert!(wd.check(256, t0 + Duration::from_millis(5_200)));
    }
}
