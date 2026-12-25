use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use dsp_core::{db_to_linear, DfNet3Denoiser, DspChain, DSP_SAMPLE_RATE, RNNOISE_FRAME_SIZE};
use ringbuf::traits::{Consumer, Observer, Producer};
use ringbuf::{HeapCons, HeapProd};

use crate::params::{MonitorMode, SharedMeters, SharedParams};
use crate::resampler::MonoResampler;

/// Duration without any input callback heartbeat before flagging the stream stalled.
/// Particularly important on macOS CoreAudio when AirPods/Bluetooth disconnect silently.
pub const STALL_TIMEOUT: Duration = Duration::from_millis(2_000);

/// Pure watchdog helper tracking input callback heartbeat progress.
#[derive(Debug, Clone)]
pub struct StallWatchdog {
    last_heartbeat: u64,
    last_progress: Instant,
    timeout: Duration,
    stalled: bool,
}

impl StallWatchdog {
    pub fn new(initial_heartbeat: u64, now: Instant, timeout: Duration) -> Self {
        Self {
            last_heartbeat: initial_heartbeat,
            last_progress: now,
            timeout,
            stalled: false,
        }
    }

    /// Evaluates heartbeat progress and returns whether the stream is currently stalled.
    pub fn check(&mut self, current_heartbeat: u64, now: Instant) -> bool {
        if current_heartbeat != self.last_heartbeat {
            self.last_heartbeat = current_heartbeat;
            self.last_progress = now;
            self.stalled = false;
        } else if now.saturating_duration_since(self.last_progress) >= self.timeout {
            self.stalled = true;
        }
        self.stalled
    }
}

/// Lock-free monitor reconfiguration bundle sent from the control thread to the DSP worker.
pub struct MonitorWorkerSwap {
    pub proc_prod: Option<HeapProd<f32>>,
    pub raw_prod: Option<HeapProd<f32>>,
    pub dsp_to_mon: MonoResampler,
    pub raw_to_mon: MonoResampler,
}

/// Active DSP worker thread handle.
pub struct WorkerHandle {
    stop_flag: Arc<AtomicBool>,
    parked: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn parked_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.parked)
    }

    pub fn thread(&self) -> Option<&thread::Thread> {
        self.join.as_ref().map(JoinHandle::thread)
    }

    pub fn wake(&self) {
        if self.parked.swap(false, Ordering::AcqRel) {
            if let Some(j) = self.join.as_ref() {
                j.thread().unpark();
            }
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            j.thread().unpark();
            let _ = j.join();
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct WorkerConfig {
    pub input_rate: u32,
    pub discord_rate: Option<u32>,
    pub input_cons: HeapCons<f32>,
    pub discord_prod: Option<HeapProd<f32>>,
    pub initial_monitor: Option<MonitorWorkerSwap>,
    pub monitor_cmd_cons: HeapCons<Option<MonitorWorkerSwap>>,
    pub monitor_garbage_prod: HeapProd<Option<MonitorWorkerSwap>>,
    pub initial_dfnet3: Option<Box<DfNet3Denoiser>>,
    pub dfnet_cmd_cons: HeapCons<Box<DfNet3Denoiser>>,
    pub dfnet_garbage_prod: HeapProd<Box<DfNet3Denoiser>>,
    pub shared_params: Arc<SharedParams>,
    pub shared_meters: Arc<SharedMeters>,
}

/// Spawns the dedicated real-time DSP worker thread.
///
/// The hot loop performs zero heap allocations, zero mutex locks, and zero logging.
pub fn spawn_worker(cfg: WorkerConfig) -> Result<WorkerHandle, String> {
    let mut in_to_48k = MonoResampler::new(cfg.input_rate, DSP_SAMPLE_RATE)
        .map_err(|e| format!("Input resampler init failed: {e}"))?;
    let mut dsp_to_discord = match cfg.discord_rate {
        Some(rate) => MonoResampler::new(DSP_SAMPLE_RATE, rate)
            .map_err(|e| format!("Discord resampler init failed: {e}"))?,
        None => MonoResampler::PassThrough,
    };

    let stop_flag = Arc::new(AtomicBool::new(false));
    let parked = Arc::new(AtomicBool::new(false));

    let stop_clone = Arc::clone(&stop_flag);
    let parked_clone = Arc::clone(&parked);

    let join = thread::Builder::new()
        .name("clearmic-dsp".to_string())
        .spawn(move || {
            let mut input_cons = cfg.input_cons;
            let mut discord_prod = cfg.discord_prod;
            let mut monitor = cfg.initial_monitor;
            let mut monitor_cmd_cons = cfg.monitor_cmd_cons;
            let mut monitor_garbage_prod = cfg.monitor_garbage_prod;
            let mut dfnet_cmd_cons = cfg.dfnet_cmd_cons;
            let mut dfnet_garbage_prod = cfg.dfnet_garbage_prod;
            let shared_params = cfg.shared_params;
            let shared_meters = cfg.shared_meters;

            let mut dsp_chain = DspChain::new();
            if let Some(df3) = cfg.initial_dfnet3 {
                let _ = dsp_chain.install_dfnet3(df3);
            }
            let mut last_cal_epoch = shared_params.calibration_epoch();
            let mut last_reset_cal_epoch = shared_params.reset_calibration_epoch();
            let mut frame_480 = [0.0_f32; RNNOISE_FRAME_SIZE];
            let mut frame_fill = 0usize;
            let mut in_scratch = [0.0_f32; 512];
            let mut raw_scratch = [0.0_f32; 512];

            let mut watchdog = StallWatchdog::new(
                shared_meters.input_heartbeat_frames(),
                Instant::now(),
                STALL_TIMEOUT,
            );

            while !stop_clone.load(Ordering::Acquire) {
                // Apply lock-free monitor stream reconfiguration if pending.
                while let Some(next_mon) = monitor_cmd_cons.try_pop() {
                    let old_mon = std::mem::replace(&mut monitor, next_mon);
                    // Send replaced monitor handles back to control thread to avoid
                    // deallocating on the DSP hot thread.
                    let _ = monitor_garbage_prod.try_push(old_mon);
                }

                // Install lazily loaded DeepFilterNet3 model with zero RT allocations.
                while let Some(next_df) = dfnet_cmd_cons.try_pop() {
                    if let Some(old_df) = dsp_chain.install_dfnet3(next_df) {
                        let _ = dfnet_garbage_prod.try_push(old_df);
                    }
                }

                // Apply lock-free calibration start / reset requests from UI.
                let cal_ep = shared_params.calibration_epoch();
                if cal_ep != last_cal_epoch {
                    last_cal_epoch = cal_ep;
                    dsp_chain.start_calibration();
                }
                let reset_ep = shared_params.reset_calibration_epoch();
                if reset_ep != last_reset_cal_epoch {
                    last_reset_cal_epoch = reset_ep;
                    dsp_chain.reset_calibration();
                }

                let drained = input_cons.pop_slice(&mut in_scratch);
                if drained > 0 {
                    let dsp_params = shared_params.load_dsp_params();
                    let monitor_on = shared_params.monitor_enabled();
                    let monitor_mode = shared_params.monitor_mode();
                    let direct_raw = shared_params.direct_raw_monitor();
                    let raw_gain = db_to_linear(dsp_params.input_gain_db.clamp(-24.0, 24.0));

                    in_to_48k.process_push(&in_scratch[..drained], |chunk_48k| {
                        // Raw monitor path when sample rates differ (bypasses RNNoise 10 ms framing).
                        if monitor_on && monitor_mode == MonitorMode::Raw && !direct_raw {
                            if let Some(mon) = monitor.as_mut() {
                                if let Some(raw_prod) = mon.raw_prod.as_mut() {
                                    let mut pos = 0;
                                    while pos < chunk_48k.len() {
                                        let n = raw_scratch.len().min(chunk_48k.len() - pos);
                                        for i in 0..n {
                                            let s = chunk_48k[pos + i];
                                            raw_scratch[i] =
                                                if s.is_finite() { s * raw_gain } else { 0.0 };
                                        }
                                        mon.raw_to_mon.process_push(&raw_scratch[..n], |out| {
                                            let _ = raw_prod.push_slice(out);
                                        });
                                        pos += n;
                                    }
                                }
                            }
                        }

                        // Accumulate into 480-sample (10 ms @ 48 kHz) RNNoise frames.
                        let mut offset = 0;
                        while offset < chunk_48k.len() {
                            let take = (RNNOISE_FRAME_SIZE - frame_fill).min(chunk_48k.len() - offset);
                            frame_480[frame_fill..frame_fill + take]
                                .copy_from_slice(&chunk_48k[offset..offset + take]);
                            frame_fill += take;
                            offset += take;

                            if frame_fill == RNNOISE_FRAME_SIZE {
                                frame_fill = 0;
                                let meter = dsp_chain.process_frame_480(&mut frame_480, &dsp_params);
                                shared_meters.store_frame_smoothed(meter);

                                // Route cleaned signal to Discord virtual output.
                                if let Some(d_prod) = discord_prod.as_mut() {
                                    dsp_to_discord.process_push(&frame_480, |out| {
                                        let _ = d_prod.push_slice(out);
                                    });
                                }

                                // Route cleaned signal to Headphones when in Processed mode.
                                if monitor_on && monitor_mode == MonitorMode::Processed {
                                    if let Some(mon) = monitor.as_mut() {
                                        if let Some(proc_prod) = mon.proc_prod.as_mut() {
                                            mon.dsp_to_mon.process_push(&frame_480, |out| {
                                                let _ = proc_prod.push_slice(out);
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    });
                }

                // Update CoreAudio / Bluetooth silent-stall watchdog.
                let hb = shared_meters.input_heartbeat_frames();
                let stalled = watchdog.check(hb, Instant::now());
                shared_meters.set_input_stalled(stalled);

                if drained == 0 && input_cons.is_empty() && !stop_clone.load(Ordering::Acquire) {
                    parked_clone.store(true, Ordering::Release);
                    // Double-check to prevent lost wakeups between pop and park.
                    if input_cons.is_empty()
                        && monitor_cmd_cons.is_empty()
                        && dfnet_cmd_cons.is_empty()
                        && !stop_clone.load(Ordering::Acquire)
                    {
                        thread::park_timeout(Duration::from_millis(50));
                    }
                    parked_clone.store(false, Ordering::Relaxed);
                }
            }

            // Return monitor and cached DFNet3 model to control thread so restarts stay instant.
            if let Some(old_mon) = monitor.take() {
                let _ = monitor_garbage_prod.try_push(Some(old_mon));
            }
            if let Some(cached_df) = dsp_chain.take_dfnet3() {
                let _ = dfnet_garbage_prod.try_push(cached_df);
            }
        })
        .map_err(|e| format!("Failed to spawn DSP worker thread: {e}"))?;

    Ok(WorkerHandle {
        stop_flag,
        parked,
        join: Some(join),
    })
}
