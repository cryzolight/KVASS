//! Original VODKA 0.6.0 complex FFT for differential tests only.
use std::sync::OnceLock;

/// Frames in one block.
pub const BLOCK: usize = 1024;
/// The transform's size, and the floats in one impulse response
/// partition (bins 0..1024, interleaved re/im).
const N: usize = 2 * BLOCK;
/// The first word of a trailing partition that is not response.
const MARKER: u32 = 0xFFFF_ACE1;

const FFT_LOG2: u32 = N.trailing_zeros();
const IFFT_SCALE: f32 = 2.0 / N as f32;

struct FftPlan {
    bit_rev: [u16; N],
    fwd_re: Vec<f32>,
    fwd_im: Vec<f32>,
    inv_re: Vec<f32>,
    inv_im: Vec<f32>,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev = [0; N];
        let shift = u16::BITS - FFT_LOG2;
        for i in 0..N {
            bit_rev[i] = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_re = Vec::with_capacity(N - 1);
        let mut fwd_im = Vec::with_capacity(N - 1);
        let mut inv_re = Vec::with_capacity(N - 1);
        let mut inv_im = Vec::with_capacity(N - 1);
        for stage in 0..FFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re.push(c);
                fwd_im.push(-s);
                inv_re.push(c);
                inv_im.push(s);
            }
        }
        FftPlan {
            bit_rev,
            fwd_re,
            fwd_im,
            inv_re,
            inv_im,
        }
    })
}

#[inline(always)]
fn fft_butterfly_block(
    are: &mut [f32],
    aim: &mut [f32],
    bre: &mut [f32],
    bim: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        are[k] = ar + tr;
        aim[k] = ai + ti;
        bre[k] = ar - tr;
        bim[k] = ai - ti;
    }
}

/// In-place radix-2 DIT FFT over split real/imaginary arrays (unnormalized for
/// both forward and inverse) so butterfly stages auto-vectorize cleanly.
fn fft(re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
    let plan = fft_plan();
    for i in 0..N {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let (tw_re, tw_im) = if inverse {
        (plan.inv_re.as_slice(), plan.inv_im.as_slice())
    } else {
        (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
    };
    // Stage 0 (half = 1): twiddle is (1.0, 0.0).
    for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let (ar, br) = (rc[0], rc[1]);
        let (ai, bi) = (ic[0], ic[1]);
        rc[0] = ar + br;
        rc[1] = ar - br;
        ic[0] = ai + bi;
        ic[1] = ai - bi;
    }
    // Stage 1 (half = 2): two butterflies per 4-element block.
    let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
        let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
        let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
        rc[0] = a0r + t0r;
        ic[0] = a0i + t0i;
        rc[2] = a0r - t0r;
        ic[2] = a0i - t0i;
        rc[1] = a1r + t1r;
        ic[1] = a1i + t1i;
        rc[3] = a1r - t1r;
        ic[3] = a1i - t1i;
    }
    for stage in 2..FFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw_re[(half - 1)..(half - 1 + half)];
        let wi = &tw_im[(half - 1)..(half - 1 + half)];
        for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
            let (are, bre) = rc.split_at_mut(half);
            let (aim, bim) = ic.split_at_mut(half);
            fft_butterfly_block(are, aim, bre, bim, wr, wi);
        }
    }
}

pub struct Convolver {
    ir_re: Vec<f32>,
    ir_im: Vec<f32>,
    num_partitions: usize,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    ring_head: usize,
    fft_re: Box<[f32; N]>,
    fft_im: Box<[f32; N]>,
}

impl Convolver {
    /// From the title's impulse response, excluding its trailing marker.
    pub fn new(ir_slice: &[f32]) -> Option<Self> {
        let mut num_partitions = ir_slice.len() / N;
        if num_partitions > 0 && ir_slice[(num_partitions - 1) * N].to_bits() == MARKER {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_re = Vec::with_capacity(num_partitions * BLOCK);
        let mut ir_im = Vec::with_capacity(num_partitions * BLOCK);
        for p in 0..num_partitions {
            let part = &ir_slice[p * N..(p + 1) * N];
            for b in 0..BLOCK {
                ir_re.push(part[2 * b]);
                ir_im.push(part[2 * b + 1]);
            }
        }
        Some(Self {
            ir_re,
            ir_im,
            num_partitions,
            ring_re: vec![0.0; num_partitions * BLOCK],
            ring_im: vec![0.0; num_partitions * BLOCK],
            ring_head: 0,
            fft_re: Box::new([0.0; N]),
            fft_im: Box::new([0.0; N]),
        })
    }

    pub fn process(&mut self, input: &[f32; BLOCK], gains: [f32; 2], output: &mut [f32]) {
        self.fft_re[..BLOCK].copy_from_slice(&input[..BLOCK]);
        self.fft_re[BLOCK..].fill(0.0);
        self.fft_im.fill(0.0);

        fft(&mut self.fft_re, &mut self.fft_im, false);

        let head = self.ring_head;
        let head_offset = head * BLOCK;
        self.ring_re[head_offset..head_offset + BLOCK].copy_from_slice(&self.fft_re[..BLOCK]);
        self.ring_im[head_offset..head_offset + BLOCK].copy_from_slice(&self.fft_im[..BLOCK]);

        let split = head_offset + BLOCK;
        let (ring_re_first, ring_re_second) = self.ring_re.split_at(split);
        let (ring_im_first, ring_im_second) = self.ring_im.split_at(split);
        let (ir_re_first, ir_re_second) = self.ir_re.split_at(split);
        let (ir_im_first, ir_im_second) = self.ir_im.split_at(split);

        let acc_re = &mut self.fft_re[..BLOCK];
        let acc_im = &mut self.fft_im[..BLOCK];
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        for (rr, ri, ir, ii) in [
            (ring_re_first, ring_im_first, ir_re_first, ir_im_first),
            (ring_re_second, ring_im_second, ir_re_second, ir_im_second),
        ] {
            for (((xr, xi), ir_p), ii_p) in rr
                .chunks_exact(BLOCK)
                .rev()
                .zip(ri.chunks_exact(BLOCK).rev())
                .zip(ir.chunks_exact(BLOCK))
                .zip(ii.chunks_exact(BLOCK))
            {
                for b in 0..BLOCK {
                    let (xr, xi, ir_v, ii_v) = (xr[b], xi[b], ir_p[b], ii_p[b]);
                    acc_re[b] += xr * ir_v - xi * ii_v;
                    acc_im[b] += xr * ii_v + xi * ir_v;
                }
            }
        }

        self.ring_head = if head + 1 == self.num_partitions {
            0
        } else {
            head + 1
        };

        self.fft_re[BLOCK] = 0.0;
        self.fft_im[BLOCK] = 0.0;
        for b in 1..BLOCK {
            self.fft_re[N - b] = self.fft_re[b];
            self.fft_im[N - b] = -self.fft_im[b];
        }

        fft(&mut self.fft_re, &mut self.fft_im, true);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK as f32);
        for (i, (dst, &re)) in output[..BLOCK]
            .iter_mut()
            .zip(&self.fft_re[BLOCK..N])
            .enumerate()
        {
            let gain = gain_start + gain_step * (i as f32);
            *dst = re * IFFT_SCALE * gain;
        }
    }
}
