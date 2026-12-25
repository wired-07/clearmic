//! Real-time DeepFilterNet3 (`Studio`) neural denoiser wrapper.
//!
//! Uses pure-Rust `deep_filter` (`tract` ONNX inference + embedded 7.98 MB
//! `DeepFilterNet3_onnx.tar.gz`) behind the optional `dfnet3` Cargo feature.
//! Operates on exact 480-sample (10 ms @ 48 kHz) mono frames with zero heap
//! allocations in the hot `process_frame` path.
//!
//! When compiled without `--features dfnet3`, compiles as a clean zero-cost
//! stub reporting `DfNet3Denoiser::is_available() == false`.

use crate::RNNOISE_FRAME_SIZE;

#[cfg(feature = "dfnet3")]
use crate::linear_to_db;

/// Per-frame telemetry returned by [`DfNet3Denoiser::process_frame`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DfNet3FrameInfo {
    /// Smooth speech presence probability in `[0.0, 1.0]` mapped from DFNet3's
    /// neural Local SNR (`lsnr`) output.
    pub vad_prob: f32,
    /// Raw DeepFilterNet3 Local SNR estimate in dB (`-15.0..=35.0`).
    pub lsnr_db: f32,
    /// Broadband frame attenuation delta in dB (`>= 0.0`).
    pub reduction_db: f32,
}

#[cfg(feature = "dfnet3")]
mod inner {
    use std::sync::mpsc;
    use std::thread;

    use df::tract::{DfParams, DfTract, RuntimeParams};
    use ndarray::{ArrayView2, ArrayViewMut2};

    use super::{linear_to_db, DfNet3FrameInfo, RNNOISE_FRAME_SIZE};

    /// Pure-Rust real-time DeepFilterNet3 core (48 kHz, 480-sample hop).
    ///
    /// Kept strictly confined to a dedicated worker thread because `DfTract`
    /// holds `!Send` internals (`Rc<Tensor>` and `Box<dyn OpState>`).
    struct DfNet3Core {
        model: DfTract,
        in_buf: [f32; RNNOISE_FRAME_SIZE],
        out_buf: [f32; RNNOISE_FRAME_SIZE],
        last_atten_lim_db: f32,
        smoothed_vad: f32,
    }

    impl DfNet3Core {
        /// Loads the embedded DeepFilterNet3 ONNX model and initializes `tract` plans.
        fn new() -> Result<Self, String> {
            let df_params = DfParams::default();
            // Keep post_filter OFF (upstream default) and cap default attenuation at 28 dB
            // for natural, broadcast-grade studio voice instead of robotic stripping.
            // Clean-speech bypass (`max_db_erb_thresh = 25 dB`, `max_db_df_thresh = 18 dB`)
            // skips unnecessary processing on high-SNR studio mics for lossless reconstruction.
            // Do NOT call `model.init()` again here: `DfTract::new()` already calls it once,
            // and upstream `DfTract::init()` forgets to clear `rolling_spec_buf_x`.
            let runtime_params = RuntimeParams::default_with_ch(1)
                .with_atten_lim(28.0)
                .with_thresholds(-10.0, 25.0, 18.0);
            let model = DfTract::new(df_params, &runtime_params)
                .map_err(|e| format!("Failed to initialize DeepFilterNet3: {e:#}"))?;

            Ok(Self {
                model,
                in_buf: [0.0; RNNOISE_FRAME_SIZE],
                out_buf: [0.0; RNNOISE_FRAME_SIZE],
                last_atten_lim_db: 28.0,
                smoothed_vad: 0.0,
            })
        }

        /// Flushes internal GRU states and rolling STFT buffers by feeding 8 silent
        /// frames (zero allocations) without calling `model.init()`, which upstream
        /// forgets to clear `rolling_spec_buf_x` in (causing split-band double voice).
        fn flush_silence(&mut self) {
            self.in_buf.fill(0.0);
            for _ in 0..8 {
                self.out_buf.fill(0.0);
                if let (Ok(noisy), Ok(enh)) = (
                    ArrayView2::from_shape((1, RNNOISE_FRAME_SIZE), &self.in_buf),
                    ArrayViewMut2::from_shape((1, RNNOISE_FRAME_SIZE), &mut self.out_buf),
                ) {
                    let _ = self.model.process(noisy, enh);
                }
            }
            self.out_buf.fill(0.0);
            self.smoothed_vad = 0.0;
        }

        /// Processes one 480-sample (10 ms @ 48 kHz) mono frame in place.
        fn process_frame(
            &mut self,
            frame: &mut [f32; RNNOISE_FRAME_SIZE],
            atten_lim_db: f32,
        ) -> DfNet3FrameInfo {
            let clamped_lim = if atten_lim_db.is_finite() {
                atten_lim_db.clamp(6.0, 100.0)
            } else {
                100.0
            };
            if (clamped_lim - self.last_atten_lim_db).abs() > 0.1 {
                self.model.set_atten_lim(clamped_lim);
                self.last_atten_lim_db = clamped_lim;
            }

            let mut in_sq = 0.0_f64;
            for i in 0..RNNOISE_FRAME_SIZE {
                // Clamp slightly under 1.0 to avoid DfTract's clipping warning log on hot peaks.
                let s = if frame[i].is_finite() {
                    frame[i].clamp(-0.999, 0.999)
                } else {
                    0.0
                };
                self.in_buf[i] = s;
                in_sq += (s as f64) * (s as f64);
            }
            self.out_buf.fill(0.0);

            let lsnr_db = match (
                ArrayView2::from_shape((1, RNNOISE_FRAME_SIZE), &self.in_buf),
                ArrayViewMut2::from_shape((1, RNNOISE_FRAME_SIZE), &mut self.out_buf),
            ) {
                (Ok(noisy_view), Ok(enh_view)) => self
                    .model
                    .process(noisy_view, enh_view)
                    .unwrap_or(-15.0)
                    .clamp(-15.0, 35.0),
                _ => {
                    self.out_buf.copy_from_slice(&self.in_buf);
                    0.0
                }
            };

            let mut out_sq = 0.0_f64;
            for i in 0..RNNOISE_FRAME_SIZE {
                let y = self.out_buf[i];
                let clean = if y.is_finite() { y } else { 0.0 };
                frame[i] = clean;
                out_sq += (clean as f64) * (clean as f64);
            }

            // Map DFNet3 Local SNR (-15 dB silence .. +35 dB clean speech) to [0.0, 1.0]
            // speech-presence probability with asymmetric smoothing for Living Hybrid stages.
            let raw_vad = ((lsnr_db + 4.0) / 18.0).clamp(0.0, 1.0);
            let alpha = if raw_vad > self.smoothed_vad {
                0.65
            } else {
                0.25
            };
            self.smoothed_vad = (self.smoothed_vad + (raw_vad - self.smoothed_vad) * alpha)
                .clamp(0.0, 1.0);

            let in_rms = (in_sq / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
            let out_rms = (out_sq / RNNOISE_FRAME_SIZE as f64).sqrt() as f32;
            let reduction_db = if in_rms > 1e-6 {
                (linear_to_db(in_rms) - linear_to_db(out_rms)).max(0.0)
            } else {
                0.0
            };

            DfNet3FrameInfo {
                vad_prob: self.smoothed_vad,
                lsnr_db,
                reduction_db,
            }
        }
    }

    enum DfCmd {
        Process {
            frame: [f32; RNNOISE_FRAME_SIZE],
            atten_lim_db: f32,
        },
        Flush,
        Shutdown,
    }

    struct DfReply {
        frame: [f32; RNNOISE_FRAME_SIZE],
        info: DfNet3FrameInfo,
    }

    /// Thread-confined actor handle wrapping [`DfNet3Core`].
    ///
    /// Naturally `Send` with zero `unsafe`, communicating over bounded
    /// `sync_channel(1)` queues so audio frames never allocate in steady state.
    pub struct DfNet3Denoiser {
        cmd_tx: Option<mpsc::SyncSender<DfCmd>>,
        reply_rx: mpsc::Receiver<DfReply>,
        worker: Option<thread::JoinHandle<()>>,
    }

    impl DfNet3Denoiser {
        #[inline]
        pub fn is_available() -> bool {
            true
        }

        /// Spawns the dedicated `clearmic-dfnet3` thread and loads the embedded
        /// DeepFilterNet3 ONNX model.
        ///
        /// Call off the real-time audio thread (takes ~150–400 ms once).
        pub fn new() -> Result<Self, String> {
            let (cmd_tx, cmd_rx) = mpsc::sync_channel::<DfCmd>(1);
            let (reply_tx, reply_rx) = mpsc::sync_channel::<DfReply>(1);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

            let handle = thread::Builder::new()
                .name("clearmic-dfnet3".to_string())
                .spawn(move || {
                    let mut core = match DfNet3Core::new() {
                        Ok(core) => core,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    if ready_tx.send(Ok(())).is_err() {
                        return;
                    }

                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            DfCmd::Process {
                                mut frame,
                                atten_lim_db,
                            } => {
                                let info = core.process_frame(&mut frame, atten_lim_db);
                                if reply_tx.send(DfReply { frame, info }).is_err() {
                                    break;
                                }
                            }
                            DfCmd::Flush => core.flush_silence(),
                            DfCmd::Shutdown => break,
                        }
                    }
                })
                .map_err(|e| format!("Failed to spawn DeepFilterNet3 worker thread: {e}"))?;

            match ready_rx.recv() {
                Ok(Ok(())) => Ok(Self {
                    cmd_tx: Some(cmd_tx),
                    reply_rx,
                    worker: Some(handle),
                }),
                Ok(Err(e)) => {
                    let _ = handle.join();
                    Err(e)
                }
                Err(_) => {
                    let _ = handle.join();
                    Err("DeepFilterNet3 worker exited unexpectedly during initialization".into())
                }
            }
        }

        /// Resets internal GRU states and rolling STFT buffers so switching engines
        /// never leaks stale audio.
        pub fn flush_silence(&mut self) {
            if let Some(tx) = self.cmd_tx.as_ref() {
                let _ = tx.send(DfCmd::Flush);
            }
        }

        /// Processes one 480-sample (10 ms @ 48 kHz) mono frame in place.
        pub fn process_frame(
            &mut self,
            frame: &mut [f32; RNNOISE_FRAME_SIZE],
            atten_lim_db: f32,
        ) -> DfNet3FrameInfo {
            let Some(tx) = self.cmd_tx.as_ref() else {
                return DfNet3FrameInfo::default();
            };
            if tx
                .send(DfCmd::Process {
                    frame: *frame,
                    atten_lim_db,
                })
                .is_err()
            {
                return DfNet3FrameInfo::default();
            }
            match self.reply_rx.recv() {
                Ok(reply) => {
                    *frame = reply.frame;
                    reply.info
                }
                Err(_) => DfNet3FrameInfo::default(),
            }
        }
    }

    impl Drop for DfNet3Denoiser {
        fn drop(&mut self) {
            if let Some(tx) = self.cmd_tx.take() {
                let _ = tx.send(DfCmd::Shutdown);
                drop(tx);
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(not(feature = "dfnet3"))]
mod inner {
    use super::{DfNet3FrameInfo, RNNOISE_FRAME_SIZE};

    /// Stub DeepFilterNet3 wrapper compiled when `dfnet3` feature is disabled.
    pub struct DfNet3Denoiser;

    impl DfNet3Denoiser {
        #[inline]
        pub fn is_available() -> bool {
            false
        }

        pub fn new() -> Result<Self, String> {
            Err("DeepFilterNet3 support was not enabled at compile time (feature `dfnet3`)".into())
        }

        pub fn flush_silence(&mut self) {}

        pub fn process_frame(
            &mut self,
            _frame: &mut [f32; RNNOISE_FRAME_SIZE],
            _atten_lim_db: f32,
        ) -> DfNet3FrameInfo {
            DfNet3FrameInfo::default()
        }
    }
}

pub use inner::DfNet3Denoiser;

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<DfNet3Denoiser>();
};
