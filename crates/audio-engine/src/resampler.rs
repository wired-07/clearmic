use rubato::{
    Resampler, ResamplerConstructionError, SincFixedIn, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

/// Chunk size fed to `SincFixedIn` (128 frames ≈ 2.7 ms @ 48 kHz).
pub const RESAMPLER_CHUNK_SIZE: usize = 128;

/// Pre-allocated mono sample-rate converter with zero-cost pass-through when
/// `from_rate == to_rate`.
///
/// Performs zero heap allocations during `process_push`.
pub enum MonoResampler {
    PassThrough,
    Sinc {
        resampler: SincFixedIn<f32>,
        in_buf: Vec<Vec<f32>>,
        out_buf: Vec<Vec<f32>>,
        pending: [f32; RESAMPLER_CHUNK_SIZE],
        pending_len: usize,
    },
}

impl MonoResampler {
    /// Creates a new mono resampler from `from_rate` Hz to `to_rate` Hz.
    pub fn new(from_rate: u32, to_rate: u32) -> Result<Self, ResamplerConstructionError> {
        let from_rate = from_rate.max(8_000);
        let to_rate = to_rate.max(8_000);

        if from_rate == to_rate {
            return Ok(Self::PassThrough);
        }

        let ratio = (to_rate as f64) / (from_rate as f64);
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: 0.92,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };

        let resampler =
            SincFixedIn::<f32>::new(ratio, 1.5, params, RESAMPLER_CHUNK_SIZE, 1)?;
        let in_buf = vec![vec![0.0_f32; RESAMPLER_CHUNK_SIZE]];
        let out_buf = resampler.output_buffer_allocate(true);

        Ok(Self::Sinc {
            resampler,
            in_buf,
            out_buf,
            pending: [0.0; RESAMPLER_CHUNK_SIZE],
            pending_len: 0,
        })
    }

    /// Returns true if this resampler actually converts sample rates.
    #[inline]
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Sinc { .. })
    }

    /// Processes incoming mono samples and invokes `emit` with converted chunks.
    ///
    /// Zero heap allocations occur in the hot path.
    #[inline]
    pub fn process_push(&mut self, input: &[f32], mut emit: impl FnMut(&[f32])) {
        match self {
            Self::PassThrough => {
                if !input.is_empty() {
                    emit(input);
                }
            }
            Self::Sinc {
                resampler,
                in_buf,
                out_buf,
                pending,
                pending_len,
            } => {
                let mut offset = 0;
                while offset < input.len() {
                    let take = (RESAMPLER_CHUNK_SIZE - *pending_len).min(input.len() - offset);
                    pending[*pending_len..*pending_len + take]
                        .copy_from_slice(&input[offset..offset + take]);
                    *pending_len += take;
                    offset += take;

                    if *pending_len == RESAMPLER_CHUNK_SIZE {
                        in_buf[0].copy_from_slice(pending);
                        *pending_len = 0;
                        if let Ok((_frames_in, frames_out)) =
                            resampler.process_into_buffer(in_buf, out_buf, None)
                        {
                            if frames_out > 0 {
                                emit(&out_buf[0][..frames_out]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Clears internal filter and pending sample buffers.
    pub fn reset(&mut self) {
        if let Self::Sinc {
            resampler,
            pending,
            pending_len,
            ..
        } = self
        {
            resampler.reset();
            pending.fill(0.0);
            *pending_len = 0;
        }
    }
}
