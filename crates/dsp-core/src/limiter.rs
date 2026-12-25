/// Soft-knee asymptotic limiter / safety clipper guaranteeing output never
/// exceeds 0 dBFS and sanitizing any non-finite (`NaN`/`Inf`) samples.
#[derive(Debug, Clone, Copy, Default)]
pub struct SoftLimiter;

impl SoftLimiter {
    /// Unity linear pass-through ceiling (`-1.0 dBFS`).
    pub const KNEE_START: f32 = 0.891_250_9;
    /// Absolute maximum output magnitude (`-0.043 dBFS < 0 dBFS`).
    pub const CEILING: f32 = 0.995;
    const HEADROOM: f32 = Self::CEILING - Self::KNEE_START;

    /// Processes a single sample.
    #[inline]
    pub fn process_sample(x: f32) -> f32 {
        if !x.is_finite() {
            return 0.0;
        }
        let abs_x = x.abs();
        if abs_x <= Self::KNEE_START {
            return x;
        }
        let excess = abs_x - Self::KNEE_START;
        let shaped = Self::KNEE_START + Self::HEADROOM * (excess / Self::HEADROOM).tanh();
        let limited = shaped.min(Self::CEILING);
        limited.copysign(x)
    }

    /// Processes a block of samples in place.
    #[inline]
    pub fn process_block(samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = Self::process_sample(*s);
        }
    }
}
