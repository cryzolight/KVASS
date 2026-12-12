//! KVASS, 2026-12-12. Ported from GIMZZY Optimized V2.3.
//! Partitioned convolution for the title's mono DSP streams.
//!
//! The split spectra, packed real FFT and silence skip are adapted from
//! ByBogdy/victory-bogdy #118, also present in v1.8.0, GPL-3.0-or-later.
//! The title supplies bins 0..1023, interleaved per partition. The original
//! zero Nyquist bin, discarded imaginary DC and overlap-save gain are kept.

use std::sync::OnceLock;

#[cfg(test)]
#[path = "conv/reference.rs"]
mod reference;
#[cfg(test)]
#[path = "conv/tests.rs"]
mod tests;

pub const BLOCK: usize = 1024;
const PARTITION_WORDS: usize = 2 * BLOCK;
const MARKER: u32 = 0xFFFF_ACE1;
const SCALE: f32 = 1.0 / BLOCK as f32;


/// Tables of the real-input transform (`the even/odd packing`]).
struct RealPlan {
    /// 10-bit reversal: a decimation-in-frequency FFT leaves bin `k` at
    /// `rev[k]`.
    rev: [u16; BLOCK],
    /// Per stage of half size `h` (at `h - 1`, `h` of them): `e^{-2πik/2h}`
    /// (forward) and `e^{+2πik/2h}` (inverse), real and imaginary parts.
    fw_re: Vec<f32>,
    fw_im: Vec<f32>,
    iw_im: Vec<f32>,
    /// `e^{-iπk/1024}` for the unpacking (its conjugate packs).
    post_re: Vec<f32>,
    post_im: Vec<f32>,
}

fn real_plan() -> &'static RealPlan {
    static PLAN: OnceLock<RealPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut rev = [0u16; BLOCK];
        let shift = u16::BITS - BLOCK.trailing_zeros();
        for (i, r) in rev.iter_mut().enumerate() {
            *r = (i as u16).reverse_bits() >> shift;
        }
        let (mut fw_re, mut fw_im) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        let mut iw_im = vec![0.0f32; BLOCK];
        let mut h = 1usize;
        while h < BLOCK {
            for k in 0..h {
                let angle = std::f64::consts::PI * (k as f64) / (h as f64);
                let (sin, cos) = angle.sin_cos();
                fw_re[h - 1 + k] = cos as f32;
                fw_im[h - 1 + k] = -sin as f32;
                iw_im[h - 1 + k] = sin as f32;
            }
            h <<= 1;
        }
        let (mut post_re, mut post_im) = (vec![0.0f32; BLOCK], vec![0.0f32; BLOCK]);
        for k in 0..BLOCK {
            let angle = std::f64::consts::PI * (k as f64) / (BLOCK as f64);
            let (sin, cos) = angle.sin_cos();
            post_re[k] = cos as f32;
            post_im[k] = -sin as f32;
        }
        RealPlan { rev, fw_re, fw_im, iw_im, post_re, post_im }
    })
}

/// In-place radix-2 decimation-in-frequency FFT of `BLOCK` points in
/// split form (natural order in, bit-reversed out, unnormalized), with the
/// twiddles `w_re`/`w_im`. `upper_zero`: the second half of the input is
/// zero and is not read (the first stage is then a copy and a twiddle).
/// Each butterfly's inner loop runs over contiguous arrays, so it
/// vectorizes once a stage's half is 8 or more.
fn fft_dif_split(
    re: &mut [f32; BLOCK],
    im: &mut [f32; BLOCK],
    w_re: &[f32],
    w_im: &[f32],
    upper_zero: bool,
) {
    let mut half = BLOCK / 2;
    if upper_zero {
        let (lo_r, hi_r) = re.split_at_mut(half);
        let (lo_i, hi_i) = im.split_at_mut(half);
        let (tr, ti) = (&w_re[half - 1..2 * half - 1], &w_im[half - 1..2 * half - 1]);
        for k in 0..half {
            let (ar, ai) = (lo_r[k], lo_i[k]);
            hi_r[k] = ar * tr[k] - ai * ti[k];
            hi_i[k] = ar * ti[k] + ai * tr[k];
        }
        half /= 2;
    }
    while half >= 4 {
        let step = 2 * half;
        let (tr, ti) = (&w_re[half - 1..step - 1], &w_im[half - 1..step - 1]);
        for (br, bi) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
            let (lo_r, hi_r) = br.split_at_mut(half);
            let (lo_i, hi_i) = bi.split_at_mut(half);
            let lanes = lo_r.iter_mut().zip(lo_i.iter_mut()).zip(hi_r.iter_mut().zip(hi_i.iter_mut()));
            for (((lr, li), (hr, hi)), (&wr, &wi)) in lanes.zip(tr.iter().zip(ti)) {
                let (ar, ai, cr, ci) = (*lr, *li, *hr, *hi);
                *lr = ar + cr;
                *li = ai + ci;
                let (dr, di) = (ar - cr, ai - ci);
                *hr = dr * wr - di * wi;
                *hi = dr * wi + di * wr;
            }
        }
        half /= 2;
    }
    // The last two stages (halves 2 and 1) together, four points a block:
    // their twiddles are 1 and `w_im[2]` times i (∓i), so no multiplies.
    let sign = w_im[2];
    for (b_r, b_i) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (x0r, x1r, x2r, x3r) = (b_r[0], b_r[1], b_r[2], b_r[3]);
        let (x0i, x1i, x2i, x3i) = (b_i[0], b_i[1], b_i[2], b_i[3]);
        let (a0r, a0i) = (x0r + x2r, x0i + x2i);
        let (a1r, a1i) = (x1r + x3r, x1i + x3i);
        let (a2r, a2i) = (x0r - x2r, x0i - x2i);
        // (x1 - x3) * (sign * i)
        let (dr, di) = (x1r - x3r, x1i - x3i);
        let (a3r, a3i) = (-di * sign, dr * sign);
        b_r[0] = a0r + a1r;
        b_i[0] = a0i + a1i;
        b_r[1] = a0r - a1r;
        b_i[1] = a0i - a1i;
        b_r[2] = a2r + a3r;
        b_i[2] = a2i + a3i;
        b_r[3] = a2r - a3r;
        b_i[3] = a2i - a3i;
    }
}

/// The first `BLOCK` bins of the 2048-point DFT of `input` (1024
/// samples, then 1024 zeros) into `out_re`/`out_im`, through a 1024-point
/// complex FFT of the even and odd samples in `zr`/`zi` (scratch).
fn forward_real(
    input: &[f32; BLOCK],
    zr: &mut [f32; BLOCK],
    zi: &mut [f32; BLOCK],
    out_re: &mut [f32; BLOCK],
    out_im: &mut [f32; BLOCK],
) {
    let plan = real_plan();
    for n in 0..BLOCK / 2 {
        zr[n] = input[2 * n];
        zi[n] = input[2 * n + 1];
    }
    fft_dif_split(zr, zi, &plan.fw_re, &plan.fw_im, true);
    for k in 0..BLOCK {
        let a = plan.rev[k] as usize;
        let b = plan.rev[(BLOCK - k) & (BLOCK - 1)] as usize;
        let (pr, pi) = (zr[a], zi[a]);
        // conj(Z[N/2 - k])
        let (cr, ci) = (zr[b], -zi[b]);
        let (er, ei) = (0.5 * (pr + cr), 0.5 * (pi + ci));
        // (Z[k] - conj(Z[N/2 - k])) / 2i
        let (or, oi) = (0.5 * (pi - ci), -0.5 * (pr - cr));
        let (wr, wi) = (plan.post_re[k], plan.post_im[k]);
        out_re[k] = er + (wr * or - wi * oi);
        out_im[k] = ei + (wr * oi + wi * or);
    }
}

/// The real parts of the unnormalized 2048-point inverse DFT of the
/// spectrum `x_re`/`x_im` (bins 0..1024; bin 1024 zero, bin 0's imaginary
/// part dropped, the rest mirrored conjugate) as V1.5's complex inverse
/// gives them: afterwards sample `n` is at `zr[rev[n / 2]]` (even `n`) or
/// `zi[rev[n / 2]]` (odd `n`).
fn inverse_real(
    x_re: &[f32; BLOCK],
    x_im: &[f32; BLOCK],
    zr: &mut [f32; BLOCK],
    zi: &mut [f32; BLOCK],
) {
    let plan = real_plan();
    for k in 0..BLOCK {
        let (ar, ai) = if k == 0 { (x_re[0], 0.0) } else { (x_re[k], x_im[k]) };
        // conj(X[N/2 - k]); X[N/2] is zero.
        let (br, bi) = if k == 0 { (0.0, 0.0) } else { (x_re[BLOCK - k], -x_im[BLOCK - k]) };
        let (er, ei) = (ar + br, ai + bi);
        let (dr, di) = (ar - br, ai - bi);
        // (X[k] - conj(X[N/2 - k])) e^{+iπk/1024}
        let (c, s) = (plan.post_re[k], -plan.post_im[k]);
        let (or, oi) = (dr * c - di * s, dr * s + di * c);
        zr[k] = er - oi;
        zi[k] = ei + or;
    }
    fft_dif_split(zr, zi, &plan.fw_re, &plan.iw_im, false);
}

#[derive(Clone)]
struct Spectrum {
    re: [f32; BLOCK],
    im: [f32; BLOCK],
}

impl Spectrum {
    const ZERO: Self = Self { re: [0.0; BLOCK], im: [0.0; BLOCK] };

    fn add_product(&mut self, x: &Self, h: &Self) {
        for bin in 0..BLOCK {
            self.re[bin] += x.re[bin] * h.re[bin] - x.im[bin] * h.im[bin];
            self.im[bin] += x.re[bin] * h.im[bin] + x.im[bin] * h.re[bin];
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn add_product_avx2(&mut self, x: &Self, h: &Self) {
        use std::arch::x86_64::*;
        for bin in (0..BLOCK).step_by(8) {
            // SAFETY: eight lanes fit in each array and unaligned loads
            // and stores are valid. The caller selected AVX2 at runtime.
            unsafe {
                let xr = _mm256_loadu_ps(x.re.as_ptr().add(bin));
                let xi = _mm256_loadu_ps(x.im.as_ptr().add(bin));
                let hr = _mm256_loadu_ps(h.re.as_ptr().add(bin));
                let hi = _mm256_loadu_ps(h.im.as_ptr().add(bin));
                let re = self.re.as_mut_ptr().add(bin);
                let im = self.im.as_mut_ptr().add(bin);
                let product_re = _mm256_sub_ps(_mm256_mul_ps(xr, hr), _mm256_mul_ps(xi, hi));
                let product_im = _mm256_add_ps(_mm256_mul_ps(xr, hi), _mm256_mul_ps(xi, hr));
                _mm256_storeu_ps(re, _mm256_add_ps(_mm256_loadu_ps(re), product_re));
                _mm256_storeu_ps(im, _mm256_add_ps(_mm256_loadu_ps(im), product_im));
            }
        }
    }
}

type MultiplyAccumulate = unsafe fn(&mut Spectrum, &Spectrum, &Spectrum);

fn select_mac() -> MultiplyAccumulate {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return Spectrum::add_product_avx2;
    }
    Spectrum::add_product
}

#[derive(Clone)]
struct RingSlot {
    spectrum: Spectrum,
    active: bool,
}

pub struct Convolver {
    ir: Vec<Spectrum>,
    ring: Vec<RingSlot>,
    pos: usize,
    active: usize,
    /// For an IR with non-finite bins, keep IEEE zero times infinity/NaN.
    can_skip: bool,
    mac: MultiplyAccumulate,
    work: Box<Spectrum>,
    acc: Box<Spectrum>,
}

impl Convolver {
    pub fn new(ir: &[f32]) -> Option<Self> {
        Self::with_mac(ir, select_mac())
    }

    fn with_mac(ir: &[f32], mac: MultiplyAccumulate) -> Option<Self> {
        let mut parts = ir.chunks_exact(PARTITION_WORDS);
        if parts.clone().next_back().is_some_and(|part| part[0].to_bits() == MARKER) {
            parts.next_back();
        }
        let count = parts.len();
        if count == 0 {
            return None;
        }
        let mut can_skip = true;
        let ir = parts.map(|part| {
            can_skip &= part.iter().all(|sample| sample.is_finite());
            Spectrum {
                re: std::array::from_fn(|b| part[2 * b]),
                im: std::array::from_fn(|b| part[2 * b + 1]),
            }
        }).collect();

        // Avoid allocating the lookup tables during the first audio command.
        real_plan();
        Some(Self {
            ir,
            ring: vec![RingSlot { spectrum: Spectrum::ZERO, active: false }; count],
            pos: 0,
            active: 0,
            can_skip,
            mac,
            work: Box::new(Spectrum::ZERO),
            acc: Box::new(Spectrum::ZERO),
        })
    }

    pub fn process(&mut self, input: &[f32; BLOCK], gains: [f32; 2], output: &mut [f32]) {
        let head = self.pos;
        let slot = &mut self.ring[head];
        let active = !self.can_skip || input.iter().any(|&sample| sample != 0.0);
        self.active = self.active - usize::from(slot.active) + usize::from(active);
        slot.active = active;
        if active {
            forward_real(input, &mut self.work.re, &mut self.work.im, &mut slot.spectrum.re, &mut slot.spectrum.im);
        }
        self.pos = (head + 1) % self.ring.len();

        let [g0, g1] = gains;
        let gain = |i: usize| g0 + (g1 - g0) * i as f32 / BLOCK as f32;
        let output = &mut output[..BLOCK];
        if self.can_skip && self.active == 0 {
            // Keep the gain operation for non-finite gain ramps.
            for (i, out) in output.iter_mut().enumerate() {
                *out = 0.0 * gain(i);
            }
            return;
        }
        self.acc.re.fill(0.0);
        self.acc.im.fill(0.0);
        let history = self.ring[..=head].iter().rev().chain(self.ring[head + 1..].iter().rev());
        for (slot, ir) in history.zip(&self.ir) {
            if slot.active || !self.can_skip {
                // SAFETY: selected once at construction with CPU/OS AVX2 detection.
                unsafe { (self.mac)(&mut self.acc, &slot.spectrum, ir) };
            }
        }

        inverse_real(&self.acc.re, &self.acc.im, &mut self.work.re, &mut self.work.im);
        let rev = &real_plan().rev;
        for (i, pair) in output.chunks_exact_mut(2).enumerate() {
            let at = rev[BLOCK / 2 + i] as usize;
            pair[0] = self.work.re[at] * SCALE * gain(2 * i);
            pair[1] = self.work.im[at] * SCALE * gain(2 * i + 1);
        }
    }
}

// VODKA v0.6.0 partition-order regression test.
#[cfg(test)]
#[test]
fn convolution_keeps_partition_order_as_ring_wraps() {
    let weights = [0.5, 0.25, -0.125];
    let mut ir = vec![0.0; PARTITION_WORDS * (weights.len() + 1)];
    for (i, &weight) in weights.iter().enumerate() {
        ir[i * PARTITION_WORDS] = weight;
    }
    ir[weights.len() * PARTITION_WORDS] = f32::from_bits(MARKER);
    let mut convolver = Convolver::new(&ir).unwrap();
    let inputs = [1.0, 3.0, -2.0, 0.0, 5.0, -4.0, 0.5, 1.0];
    let mut output = [0.0; BLOCK];
    for (i, &value) in inputs.iter().enumerate() {
        convolver.process(&[value; BLOCK], [0.5, 1.0], &mut output);
        let expected: f32 = weights
            .iter()
            .zip(inputs[..=i].iter().rev())
            .map(|(w, x)| w * x)
            .sum();
        for (j, &sample) in output.iter().enumerate() {
            let gain = 0.5 + 0.5 * j as f32 / BLOCK as f32;
            assert!(
                (sample - expected * gain).abs() < 1e-5,
                "block {i}, sample {j}"
            );
        }
    }
}
