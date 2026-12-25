use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// 2nd-order Butterworth high-pass biquad filter (Direct Form II Transposed).
///
/// Uses `f64` coefficients and state variables for numerical stability at low
/// cutoff frequencies relative to 48 kHz, with denormal flushing.
#[derive(Debug, Clone)]
pub struct BiquadHpf {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadHpf {
    /// Creates a new 2nd-order Butterworth high-pass filter.
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let fs = sample_rate.max(1.0) as f64;
        let fc = (cutoff_hz as f64).clamp(1.0, fs * 0.45);
        let q = FRAC_1_SQRT_2;

        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Processes a single mono sample in real time (zero allocations).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x as f64 } else { 0.0 };
        let y = self.b0 * x + self.z1;
        let mut z1 = self.b1 * x - self.a1 * y + self.z2;
        let mut z2 = self.b2 * x - self.a2 * y;

        // Flush denormals to avoid CPU spikes on silent input.
        if z1.abs() < 1e-30 {
            z1 = 0.0;
        }
        if z2.abs() < 1e-30 {
            z2 = 0.0;
        }

        self.z1 = z1;
        self.z2 = z2;
        y as f32
    }

    /// Processes a block of mono samples in place.
    #[inline]
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Clears filter delay state.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// 2nd-order Butterworth low-pass biquad filter (Direct Form II Transposed).
///
/// Used at 14 kHz to gently roll off harsh ultrasonic headset preamp hiss
/// (14–24 kHz) while preserving crisp speech sibilants (6–12 kHz).
#[derive(Debug, Clone)]
pub struct BiquadLpf {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadLpf {
    /// Creates a new 2nd-order Butterworth low-pass filter.
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let fs = sample_rate.max(1.0) as f64;
        let fc = (cutoff_hz as f64).clamp(100.0, fs * 0.45);
        let q = FRAC_1_SQRT_2;

        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Processes a single mono sample in real time (zero allocations).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x as f64 } else { 0.0 };
        let y = self.b0 * x + self.z1;
        let mut z1 = self.b1 * x - self.a1 * y + self.z2;
        let mut z2 = self.b2 * x - self.a2 * y;

        if z1.abs() < 1e-30 {
            z1 = 0.0;
        }
        if z2.abs() < 1e-30 {
            z2 = 0.0;
        }

        self.z1 = z1;
        self.z2 = z2;
        y as f32
    }

    /// Processes a block of mono samples in place.
    #[inline]
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Clears filter delay state.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}
