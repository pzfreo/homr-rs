//! Four rows by sixteen columns, preserving ascending-K fused accumulation.
// Keep the upstream MLAS coefficient literals verbatim for numerical auditing.
#![allow(clippy::excessive_precision)]
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "wasm32")]
use std::arch::wasm32::*;
#[cfg(target_arch = "aarch64")]
type V = float32x4_t;
#[cfg(target_arch = "wasm32")]
type V = v128;
#[cfg(x86_simd)]
use std::arch::x86_64::*;
#[cfg(x86_simd)]
type V = __m256;
/// The lanes of V: 8 on x86 (AVX), 4 elsewhere.
#[cfg(x86_simd)]
const W: usize = 8;
#[cfg(not(x86_simd))]
const W: usize = 4;
#[inline(always)]
unsafe fn zero() -> V {
    #[cfg(target_arch = "aarch64")]
    {
        vdupq_n_f32(0.0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        f32x4_splat(0.0)
    }
    #[cfg(x86_simd)]
    {
        _mm256_setzero_ps()
    }
}
#[inline(always)]
unsafe fn load(p: *const f32) -> V {
    #[cfg(target_arch = "aarch64")]
    {
        vld1q_f32(p)
    }
    #[cfg(target_arch = "wasm32")]
    {
        v128_load(p.cast())
    }
    #[cfg(x86_simd)]
    {
        _mm256_loadu_ps(p)
    }
}
#[inline(always)]
unsafe fn store(p: *mut f32, v: V) {
    #[cfg(target_arch = "aarch64")]
    {
        vst1q_f32(p, v)
    }
    #[cfg(target_arch = "wasm32")]
    {
        v128_store(p.cast(), v)
    }
    #[cfg(x86_simd)]
    {
        _mm256_storeu_ps(p, v)
    }
}
#[cfg(not(any(
    all(target_arch = "wasm32", not(target_feature = "relaxed-simd")),
    x86_simd
)))]
#[inline(always)]
unsafe fn madd(a: f32, b: V, c: V) -> V {
    #[cfg(target_arch = "aarch64")]
    {
        vfmaq_n_f32(c, b, a)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        f32x4_relaxed_madd(f32x4_splat(a), b, c)
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
#[inline(always)]
fn rounded_fma(sum: v128, a: v128, b: v128, c: v128) -> v128 {
    // The product is exact in f64. TwoSum recovers the addition residual;
    // round-to-odd retains its sticky direction before narrowing to f32.
    // This avoids both double rounding and a cold call in the inner loop.
    let product = f64x2_mul(a, b);
    let v = f64x2_sub(sum, product);
    let error = f64x2_add(f64x2_sub(product, f64x2_sub(sum, v)), f64x2_sub(c, v));
    let even = i64x2_eq(v128_and(sum, i64x2_splat(1)), i64x2_splat(0));
    let nonzero = f64x2_ne(error, f64x2_splat(0.0));
    let same_sign = i64x2_eq(
        v128_and(v128_xor(sum, error), i64x2_splat(i64::MIN)),
        i64x2_splat(0),
    );
    let direction = v128_bitselect(i64x2_splat(1), i64x2_splat(-1), same_sign);
    let finite = f64x2_lt(f64x2_abs(sum), f64x2_splat(f64::INFINITY));
    let correction = v128_and(direction, v128_and(even, v128_and(nonzero, finite)));
    let odd = i64x2_add(sum, correction);
    f64x2_promote_low_f32x4(f32x4_demote_f64x2_zero(odd))
}

#[cfg(test)]
pub(super) fn test_fma(a: f32, b: f32, c: f32) -> [f32; W] {
    let mut out = [0.0; W];
    unsafe {
        store(out.as_mut_ptr(), maddv(splat(a), splat(b), splat(c)));
    }
    out
}
#[inline(always)]
unsafe fn splat(x: f32) -> V {
    #[cfg(target_arch = "aarch64")]
    {
        vdupq_n_f32(x)
    }
    #[cfg(target_arch = "wasm32")]
    {
        f32x4_splat(x)
    }
    #[cfg(x86_simd)]
    {
        _mm256_set1_ps(x)
    }
}
macro_rules! binary {
    ($name:ident,$neon:ident,$wasm:ident,$x86:ident) => {
        #[inline(always)]
        unsafe fn $name(a: V, b: V) -> V {
            #[cfg(target_arch = "aarch64")]
            {
                $neon(a, b)
            }
            #[cfg(target_arch = "wasm32")]
            {
                $wasm(a, b)
            }
            #[cfg(x86_simd)]
            {
                $x86(a, b)
            }
        }
    };
}
binary!(add, vaddq_f32, f32x4_add, _mm256_add_ps);
binary!(sub, vsubq_f32, f32x4_sub, _mm256_sub_ps);
binary!(mul, vmulq_f32, f32x4_mul, _mm256_mul_ps);
binary!(div, vdivq_f32, f32x4_div, _mm256_div_ps);
// (x86's min and max differ from Arm's only for NaN, and the order of two zeros: neither
// reaches them, which compare a magnitude with a positive constant, or 0 - x with -88.4)
binary!(min, vminq_f32, f32x4_min, _mm256_min_ps);
binary!(max, vmaxq_f32, f32x4_max, _mm256_max_ps);
#[inline(always)]
unsafe fn maddv(a: V, b: V, c: V) -> V {
    #[cfg(target_arch = "aarch64")]
    {
        vfmaq_f32(c, a, b)
    }
    #[cfg(x86_simd)]
    {
        _mm256_fmadd_ps(a, b, c)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    if unfused() {
        f32x4_add(f32x4_mul(a, b), c)
    } else {
        let high = |v| i32x4_shuffle::<2, 3, 2, 3>(v, v);
        let lo = f64x2_add(
            f64x2_mul(f64x2_promote_low_f32x4(a), f64x2_promote_low_f32x4(b)),
            f64x2_promote_low_f32x4(c),
        );
        let hi = f64x2_add(
            f64x2_mul(
                f64x2_promote_low_f32x4(high(a)),
                f64x2_promote_low_f32x4(high(b)),
            ),
            f64x2_promote_low_f32x4(high(c)),
        );
        let lo = rounded_fma(
            lo,
            f64x2_promote_low_f32x4(a),
            f64x2_promote_low_f32x4(b),
            f64x2_promote_low_f32x4(c),
        );
        let hi = rounded_fma(
            hi,
            f64x2_promote_low_f32x4(high(a)),
            f64x2_promote_low_f32x4(high(b)),
            f64x2_promote_low_f32x4(high(c)),
        );
        i32x4_shuffle::<0, 1, 4, 5>(f32x4_demote_f64x2_zero(lo), f32x4_demote_f64x2_zero(hi))
    }
}
#[inline(always)]
unsafe fn horner(x: V, c: &[f32]) -> V {
    let mut p = splat(c[0]);
    for &v in &c[1..] {
        p = maddv(p, x, splat(v));
    }
    p
}
#[inline(always)]
unsafe fn erf_vec(v: V) -> V {
    #[cfg(target_arch = "aarch64")]
    let abs = vabsq_f32(v);
    #[cfg(target_arch = "wasm32")]
    let abs = f32x4_abs(v);
    #[cfg(x86_simd)]
    let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), v);
    let a = min(abs, splat(3.925));
    let small = maddv(
        horner(
            mul(a, a),
            &[
                -5.99104969e-4,
                4.99339588e-3,
                -2.67667342e-2,
                1.12818025e-1,
                -3.76124859e-1,
                1.28379151e-1,
            ],
        ),
        a,
        a,
    );
    let p = horner(
        a,
        &[
            1.72948930e-5,
            -3.83208680e-4,
            3.88393435e-3,
            -2.42545605e-2,
            1.06777847e-1,
            6.34846687e-1,
            1.28717512e-1,
        ],
    );
    let x = max(sub(zero(), maddv(p, a, a)), splat(-88.3762626647949));
    let biased = maddv(x, splat(std::f32::consts::LOG2_E), splat(12582912.0));
    let m = sub(biased, splat(12582912.0));
    let r = maddv(m, splat(-6.93145752e-1), x);
    let r = maddv(m, splat(-1.42860677e-6), r);
    #[cfg(target_arch = "aarch64")]
    let scale = vreinterpretq_f32_u32(vaddq_u32(
        vshlq_n_u32::<23>(vreinterpretq_u32_f32(biased)),
        vdupq_n_u32(0x3f800000),
    ));
    #[cfg(target_arch = "wasm32")]
    let scale = i32x4_add(i32x4_shl(biased, 23), i32x4_splat(0x3f800000));
    #[cfg(x86_simd)]
    let scale = _mm256_castsi256_ps(_mm256_add_epi32(
        _mm256_slli_epi32::<23>(_mm256_castps_si256(biased)),
        _mm256_set1_epi32(0x3f800000),
    ));
    let exp = mul(
        horner(
            r,
            &[
                1.38319808e-3,
                8.37550033e-3,
                4.16689515e-2,
                1.66664466e-1,
                4.99999851e-1,
                1.0,
                1.0,
            ],
        ),
        scale,
    );
    let big = sub(splat(1.0), exp);
    #[cfg(target_arch = "aarch64")]
    {
        let result = vbslq_f32(vcgtq_f32(a, splat(0.921875)), big, small);
        vreinterpretq_f32_u32(vorrq_u32(
            vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x80000000)),
            vreinterpretq_u32_f32(result),
        ))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let result = v128_bitselect(big, small, f32x4_gt(a, splat(0.921875)));
        v128_or(v128_and(v, i32x4_splat(i32::MIN)), result)
    }
    #[cfg(x86_simd)]
    {
        let result = _mm256_blendv_ps(small, big, _mm256_cmp_ps::<_CMP_GT_OS>(a, splat(0.921875)));
        _mm256_or_ps(_mm256_and_ps(v, _mm256_set1_ps(-0.0)), result)
    }
}
pub(super) unsafe fn activation(x: &mut [f32], gelu: bool) {
    let n = x.len() / W * W;
    for i in (0..n).step_by(W) {
        let value = load(x.as_ptr().add(i));
        let result = if gelu {
            // As 617's encoder graph: x * ((erf(x / sqrt 2) + 1) * 0.5), unfused.
            mul(
                value,
                mul(
                    add(
                        erf_vec(div(value, splat(std::f32::consts::SQRT_2))),
                        splat(1.0),
                    ),
                    splat(0.5),
                ),
            )
        } else {
            erf_vec(value)
        };
        store(x.as_mut_ptr().add(i), result);
    }
    for v in &mut x[n..] {
        *v = if gelu {
            super::kernels::gelu(*v)
        } else {
            super::kernels::erf(*v)
        };
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn depthwise_into(
    padded: &[f32],
    w: usize,
    c: usize,
    packed: &[f32],
    bias: &[f32],
    kernel: usize,
    pad: usize,
    first_pixel: usize,
    out: &mut [f32],
) {
    let pw = w + 2 * pad;
    let whole = c / W * W;
    for pixel in 0..out.len() / c {
        let y = (first_pixel + pixel) / w;
        let xx = (first_pixel + pixel) % w;
        // (channels past the last whole vector: the same chain, one at a time)
        for ch in whole..c {
            let mut sum = 0.0f32;
            for ky in 0..kernel {
                for kx in 0..kernel {
                    sum = padded[((y + ky) * pw + xx + kx) * c + ch]
                        .mul_add(packed[(ky * kernel + kx) * c + ch], sum);
                }
            }
            out[pixel * c + ch] = sum + bias[ch];
        }
        for ch in (0..whole).step_by(W) {
            let mut sum = zero();
            for ky in 0..kernel {
                for kx in 0..kernel {
                    sum = maddv(
                        load(padded.as_ptr().add(((y + ky) * pw + xx + kx) * c + ch)),
                        load(packed.as_ptr().add((ky * kernel + kx) * c + ch)),
                        sum,
                    );
                }
            }
            store(
                out.as_mut_ptr().add(pixel * c + ch),
                add(sum, load(bias.as_ptr().add(ch))),
            );
        }
    }
}
/// Plain multiply-then-add in the encoder's products, in place of the exactly
/// rounded fused one, where WebAssembly has no relaxed SIMD (Safari): several
/// times faster, but no longer homr's results bit for bit (as onnxruntime-web's
/// aren't). For a host that prefers speed to exactness; off unless set
/// (`encoder_set_unfused`). One flag for every thread: they share memory.
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
pub(crate) static UNFUSED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
pub(super) fn unfused() -> bool {
    UNFUSED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) unsafe fn product(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    {
        if unfused() {
            product_tiles(a, b, out, m, k, n, bias, |a, b, c| {
                f32x4_add(f32x4_mul(f32x4_splat(a), b), c)
            });
        } else {
            product_strict(a, b, out, m, k, n, bias);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::sme::available() {
        crate::sme::product(a, b, out, m, k, n, bias, super::threads());
    } else {
        product_threads(a, b, out, m, k, n, bias);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    product_tiles(a, b, out, m, k, n, bias, |a, b, c| madd(a, b, c));
    #[cfg(x86_simd)]
    product_threads(a, b, out, m, k, n, bias);
}

/// `product_tiles` with its 4-row tiles shared among `super::threads()` threads, in
/// whole tiles: each value is the same chain whatever the number of threads.
#[cfg(any(target_arch = "aarch64", x86_simd))]
unsafe fn product_threads(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    let tiles = m / 4;
    let threads = super::threads().clamp(1, tiles.max(1));
    if threads == 1 || k == 0 || n == 0 {
        return product_4x16(a, b, out, m, k, n, bias);
    }
    let rows = tiles.div_ceil(threads) * 4;
    std::thread::scope(|s| {
        for (a, out) in a.chunks(rows * k).zip(out.chunks_mut(rows * n)) {
            s.spawn(move || {
                let m = out.len() / n;
                // SAFETY: each chunk is whole 4-row tiles of A and out (m is a multiple of 4).
                unsafe { product_4x16(a, b, out, m, k, n, bias) }
            });
        }
    });
}

/// `product`'s 4x16 tiles, as this processor does them best.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn product_4x16(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    product_tiles(a, b, out, m, k, n, bias, |a, b, c| madd(a, b, c))
}
/// x86 has 16 vector registers, not Arm's 32: B is first copied out in 16-column strips
/// (each k x 16, contiguous), then six rows at a time (12 sums in 8-wide registers, 2 loads,
/// 1 broadcast; a block's last rows four at a time, or two) run down a strip, four K a step.
/// K is taken in chunks and the rows in blocks, so a block of A stays in the second-level
/// cache while every strip passes over it (A streamed from memory once a strip had held
/// fc2 to a third of the processor's speed). Each value is the same fused chain over
/// ascending K, from its bias or zero, carried on from one chunk to the next.
#[cfg(x86_simd)]
#[inline(always)]
unsafe fn product_4x16(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    const KC: usize = 256;
    const MC: usize = 120;
    if m == 0 || n == 0 {
        return; // nothing to write
    }
    if k == 0 {
        // no products: each value its bias, or zero
        for row in out[..m * n].chunks_exact_mut(n) {
            match bias {
                Some(bias) => row.copy_from_slice(&bias[..n]),
                None => row.fill(0.0),
            }
        }
        return;
    }
    let strips = n / 16;
    let mut packed = vec![0.0f32; k * n];
    for s in 0..strips {
        for p in 0..k {
            packed[(s * k + p) * 16..][..16].copy_from_slice(&b[p * n + s * 16..][..16]);
        }
    }
    for k0 in (0..k).step_by(KC) {
        let kc = KC.min(k - k0);
        for r0 in (0..m).step_by(MC) {
            let end = m.min(r0 + MC);
            for s in 0..strips {
                let strip = &packed[(s * k + k0) * 16..][..kc * 16];
                let at = (s * 16, k, n, k0, kc);
                let mut row = r0;
                while row + 6 <= end {
                    rows_x86::<6>(a, strip, out, row, at, bias);
                    row += 6;
                }
                while row + 4 <= end {
                    rows_x86::<4>(a, strip, out, row, at, bias);
                    row += 4;
                }
                while row + 2 <= end {
                    rows_x86::<2>(a, strip, out, row, at, bias);
                    row += 2;
                }
            }
        }
    }
}
/// R rows of `product_4x16`'s strip (the columns from col, of n), for K from k0 to
/// k0 + kc of k: from the bias or zero at k0 = 0, otherwise from the sums so far in `out`.
#[cfg(x86_simd)]
#[inline(always)]
unsafe fn rows_x86<const R: usize>(
    a: &[f32],
    strip: &[f32],
    out: &mut [f32],
    row: usize,
    (col, k, n, k0, kc): (usize, usize, usize, usize, usize),
    bias: Option<&[f32]>,
) {
    let o = out.as_mut_ptr().add(row * n + col);
    let mut acc: [[__m256; 2]; R] = std::array::from_fn(|r| {
        std::array::from_fn(|j| match (k0, bias) {
            (0, Some(bias)) => _mm256_loadu_ps(bias.as_ptr().add(col + 8 * j)),
            (0, None) => _mm256_setzero_ps(),
            _ => _mm256_loadu_ps(o.add(r * n + 8 * j)),
        })
    });
    let a = a.as_ptr().add(row * k + k0);
    let w = strip.as_ptr();
    let step = |acc: &mut [[__m256; 2]; R], p: usize| {
        let w0 = _mm256_loadu_ps(w.add(p * 16));
        let w1 = _mm256_loadu_ps(w.add(p * 16 + 8));
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = _mm256_broadcast_ss(&*a.add(r * k + p));
            acc[0] = _mm256_fmadd_ps(x, w0, acc[0]);
            acc[1] = _mm256_fmadd_ps(x, w1, acc[1]);
        }
    };
    let mut p = 0;
    while p + 4 <= kc {
        step(&mut acc, p);
        step(&mut acc, p + 1);
        step(&mut acc, p + 2);
        step(&mut acc, p + 3);
        p += 4;
    }
    while p < kc {
        step(&mut acc, p);
        p += 1;
    }
    for (r, acc) in acc.iter().enumerate() {
        _mm256_storeu_ps(o.add(r * n), acc[0]);
        _mm256_storeu_ps(o.add(r * n + 8), acc[1]);
    }
}
/// Four rows by sixteen columns, ascending K, with the given multiply-add.
#[cfg(not(x86_simd))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn product_tiles(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    madd: impl Fn(f32, V, V) -> V,
) {
    for row in (0..m).step_by(4) {
        for col in (0..n).step_by(16) {
            let mut acc = [zero(); 16];
            if let Some(bias) = bias {
                for r in 0..4 {
                    for j in 0..4 {
                        *acc.get_unchecked_mut(r * 4 + j) = load(bias.as_ptr().add(col + j * 4));
                    }
                }
            }
            for p in 0..k {
                for j in 0..4 {
                    let weights = load(b.as_ptr().add(p * n + col + j * 4));
                    for r in 0..4 {
                        let dst = acc.get_unchecked_mut(r * 4 + j);
                        *dst = madd(*a.get_unchecked((row + r) * k + p), weights, *dst);
                    }
                }
            }
            for r in 0..4 {
                for j in 0..4 {
                    store(
                        out.as_mut_ptr().add((row + r) * n + col + j * 4),
                        *acc.get_unchecked(r * 4 + j),
                    );
                }
            }
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
unsafe fn product_strict(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    // This range guard is a proof, not a corpus-specific arithmetic shortcut:
    // operands >=2^-40 have a 2^-63 grid, products a 2^-126 grid. Rounding
    // preserves that grid. With K<=65536 and operands <=2^40, every accumulator
    // is finite and either zero or normal. Only double-rounding ties need repair.
    let bounded = |x: &[f32]| {
        x.iter()
            .all(|v| *v == 0.0 || (v.abs() >= 2.0f32.powi(-40) && v.abs() <= 2.0f32.powi(40)))
    };
    if k <= 65536 && bounded(a) && bounded(b) && bias.is_none_or(bounded) {
        product_normal_batched(a, b, out, m, k, n, bias);
    } else {
        product_strict_inner::<false>(a, b, out, m, k, n, bias);
    }
}

// The dynamic scheduler scans immutable weights once per job. Each chunk still
// checks its own A values, so it uses exactly the same proven arithmetic guard.
#[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
pub(super) fn bounded_weights(b: &[f32], k: usize, bias: Option<&[f32]>) -> bool {
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        k <= 65536 && bounded_values(b) && bias.is_none_or(bounded_values)
    }
    #[cfg(target_feature = "relaxed-simd")]
    {
        let _ = (b, k, bias);
        false
    }
}

#[cfg(all(
    target_arch = "wasm32",
    feature = "encoder-threads",
    not(target_feature = "relaxed-simd")
))]
fn bounded_values(x: &[f32]) -> bool {
    x.iter()
        .all(|v| *v == 0.0 || (v.abs() >= 2.0f32.powi(-40) && v.abs() <= 2.0f32.powi(40)))
}

/// `weights_bounded` may only be true after bounded_weights on these B/bias/K.
#[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn product_prechecked(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    weights_bounded: bool,
) {
    #[cfg(not(target_feature = "relaxed-simd"))]
    if unfused() {
        product(a, b, out, m, k, n, bias);
    } else if weights_bounded && bounded_values(a) {
        product_normal_batched(a, b, out, m, k, n, bias);
    } else {
        product_strict_inner::<false>(a, b, out, m, k, n, bias);
    }
    #[cfg(target_feature = "relaxed-simd")]
    {
        let _ = weights_bounded;
        product(a, b, out, m, k, n, bias);
    }
}
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
#[inline(always)]
fn round_normal(sum: v128, a: v128, b: v128, c: v128) -> v128 {
    let halfway = i64x2_eq(
        v128_and(sum, i64x2_splat(0x1fffffff)),
        i64x2_splat(0x10000000),
    );
    if v128_any_true(halfway) {
        rounded_fma(sum, a, b, c)
    } else {
        f64x2_promote_low_f32x4(f32x4_demote_f64x2_zero(sum))
    }
}
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
unsafe fn product_strict_inner<const NORMAL: bool>(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    for row in 0..m {
        for col in (0..n).step_by(4) {
            let init = if let Some(bias) = bias {
                v128_load(bias.as_ptr().add(col).cast())
            } else {
                f32x4_splat(0.0)
            };
            let mut lo = f64x2_promote_low_f32x4(init);
            let mut hi = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(init, init));
            for p in 0..k {
                let a = f64x2_splat(*a.get_unchecked(row * k + p) as f64);
                let bv = v128_load(b.as_ptr().add(p * n + col).cast());
                let bl = f64x2_promote_low_f32x4(bv);
                let bh = f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(bv, bv));
                let sl = f64x2_add(f64x2_mul(a, bl), lo);
                let sh = f64x2_add(f64x2_mul(a, bh), hi);
                if NORMAL {
                    lo = round_normal(sl, a, bl, lo);
                    hi = round_normal(sh, a, bh, hi);
                } else {
                    lo = rounded_fma(sl, a, bl, lo);
                    hi = rounded_fma(sh, a, bh, hi);
                }
            }
            v128_store(
                out.as_mut_ptr().add(row * n + col).cast(),
                i32x4_shuffle::<0, 1, 4, 5>(
                    f32x4_demote_f64x2_zero(lo),
                    f32x4_demote_f64x2_zero(hi),
                ),
            );
        }
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
unsafe fn product_normal_batched(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) {
    for row in (0..m).step_by(2) {
        for col in (0..n).step_by(8) {
            let mut acc = [[f64x2_splat(0.0); 2]; 4];
            if let Some(bias) = bias {
                for r in 0..2 {
                    for j in 0..2 {
                        let v = v128_load(bias.as_ptr().add(col + j * 4).cast());
                        acc[r * 2 + j] = [
                            f64x2_promote_low_f32x4(v),
                            f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v)),
                        ];
                    }
                }
            }
            for p in 0..k {
                let scalar = [
                    f64x2_splat(*a.get_unchecked(row * k + p) as f64),
                    f64x2_splat(*a.get_unchecked((row + 1) * k + p) as f64),
                ];
                let mut weights = [[f64x2_splat(0.0); 2]; 2];
                for (j, weight) in weights.iter_mut().enumerate() {
                    let v = v128_load(b.as_ptr().add(p * n + col + j * 4).cast());
                    *weight = [
                        f64x2_promote_low_f32x4(v),
                        f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v)),
                    ];
                }
                let mut sums = [[f64x2_splat(0.0); 2]; 4];
                let mut half = i64x2_splat(0);
                for r in 0..2 {
                    for j in 0..2 {
                        for lane in 0..2 {
                            let v = f64x2_add(
                                f64x2_mul(scalar[r], weights[j][lane]),
                                acc[r * 2 + j][lane],
                            );
                            sums[r * 2 + j][lane] = v;
                            half = v128_or(
                                half,
                                i64x2_eq(
                                    v128_and(v, i64x2_splat(0x1fffffff)),
                                    i64x2_splat(0x10000000),
                                ),
                            );
                        }
                    }
                }
                if v128_any_true(half) {
                    for r in 0..2 {
                        for j in 0..2 {
                            for lane in 0..2 {
                                acc[r * 2 + j][lane] = rounded_fma(
                                    sums[r * 2 + j][lane],
                                    scalar[r],
                                    weights[j][lane],
                                    acc[r * 2 + j][lane],
                                );
                            }
                        }
                    }
                } else {
                    for j in 0..4 {
                        for lane in 0..2 {
                            acc[j][lane] =
                                f64x2_promote_low_f32x4(f32x4_demote_f64x2_zero(sums[j][lane]));
                        }
                    }
                }
            }
            for r in 0..2 {
                for j in 0..2 {
                    let v = acc[r * 2 + j];
                    v128_store(
                        out.as_mut_ptr().add((row + r) * n + col + j * 4).cast(),
                        i32x4_shuffle::<0, 1, 4, 5>(
                            f32x4_demote_f64x2_zero(v[0]),
                            f32x4_demote_f64x2_zero(v[1]),
                        ),
                    );
                }
            }
        }
    }
}

#[cfg(all(test, any(target_arch = "aarch64", x86_simd)))]
mod tests {
    #[test]
    fn threads_with_nothing_to_share() {
        let _turn = super::super::THREADS_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        super::super::set_threads(2);
        // k = 0: each value is its bias (none here, so zero)
        let mut out = vec![1.0; 8 * 16];
        unsafe { super::product_threads(&[], &[], &mut out, 8, 0, 16, None) };
        assert!(out.iter().all(|&v| v == 0.0));
        // n = 0: nothing to write
        let mut none: Vec<f32> = Vec::new();
        unsafe { super::product_threads(&[0.0; 24], &[], &mut none, 8, 3, 0, None) };
        super::super::set_threads(1);
    }
}
