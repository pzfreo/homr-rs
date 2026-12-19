//! Ordered float32 kernels. Arithmetic follows ORT/MLAS (MIT, Microsoft).
#![allow(clippy::too_many_arguments)]

fn elements(dims: &[usize]) -> usize {
    dims.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("kernel shape overflow")
}

#[inline]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    {
        if super::simd::unfused() {
            a * b + c
        } else {
            libm::fmaf(a, b, c)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        use std::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_relaxed_madd(
            f32x4_splat(a),
            f32x4_splat(b),
            f32x4_splat(c),
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    crate::decoder::activation::fma(a, b, c)
}
/// GELU as 617's encoder graph has it, which onnxruntime runs unfused:
/// x * ((erf(x / sqrt 2) + 1) * 0.5).
pub fn gelu(x: f32) -> f32 {
    x * ((erf(x / std::f32::consts::SQRT_2) + 1.0) * 0.5)
}
pub fn erf(x: f32) -> f32 {
    crate::decoder::activation::erf(x)
}
pub fn gelu_in_place(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
    if !x.is_empty() && x.len().is_multiple_of(4) {
        super::parallel::activation(x, true);
        return;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd))]
    {
        unsafe { super::simd::activation(x, true) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd)))]
    for v in x {
        *v = gelu(*v);
    }
}
pub fn erf_in_place(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
    if !x.is_empty() && x.len().is_multiple_of(4) {
        super::parallel::activation(x, false);
        return;
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd))]
    {
        unsafe { super::simd::activation(x, false) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd)))]
    for v in x {
        *v = erf(*v);
    }
}

/// Native Welford variance and fused affine transform; input/output are NHWC.
pub fn layer_norm(
    x: &[f32],
    channels: usize,
    scale: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Vec<f32> {
    assert!(channels > 0);
    assert_eq!(scale.len(), channels);
    assert_eq!(bias.len(), channels);
    assert!(x.len().is_multiple_of(channels));
    let mut out = vec![0.0; x.len()];
    #[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
    if !x.is_empty() {
        super::parallel::norm(x, channels, scale, bias, epsilon, &mut out);
        return out;
    }
    norm_into(x, channels, scale, bias, epsilon, &mut out);
    out
}

pub(super) fn norm_into(
    x: &[f32],
    channels: usize,
    scale: &[f32],
    bias: &[f32],
    epsilon: f32,
    out: &mut [f32],
) {
    for (row, dst) in x.chunks_exact(channels).zip(out.chunks_exact_mut(channels)) {
        let (mut mean, mut m2) = (0.0, 0.0);
        for (i, &v) in row.iter().enumerate() {
            let delta = v - mean;
            mean += delta / (i + 1) as f32;
            m2 = fma(delta, v - mean, m2);
        }
        let std = (m2 / channels as f32 + epsilon).sqrt();
        for j in 0..channels {
            dst[j] = fma((row[j] - mean) / std, scale[j], bias[j]);
        }
    }
}

/// B is row-major KxN. Products accumulate in ascending K, then bias is added.
pub fn matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    product(a, b, m, k, n, bias, false)
}
fn product(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    bias_start: bool,
) -> Vec<f32> {
    assert_eq!(a.len(), elements(&[m, k]));
    assert_eq!(b.len(), elements(&[k, n]));
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    let mut out = vec![0.0; elements(&[m, n])];
    #[cfg(any(target_arch = "wasm32", target_arch = "aarch64", x86_simd))]
    if m.is_multiple_of(4) && n.is_multiple_of(16) {
        #[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
        if m > 0 && n > 0 {
            super::parallel::product(
                a,
                b,
                &mut out,
                m,
                k,
                n,
                if bias_start { bias } else { None },
            );
        } else {
            unsafe {
                super::simd::product(
                    a,
                    b,
                    &mut out,
                    m,
                    k,
                    n,
                    if bias_start { bias } else { None },
                );
            }
        }
        // SAFETY: lengths and tile divisibility are checked above.
        #[cfg(not(all(target_arch = "wasm32", feature = "encoder-threads")))]
        unsafe {
            super::simd::product(
                a,
                b,
                &mut out,
                m,
                k,
                n,
                if bias_start { bias } else { None },
            );
        }
        if !bias_start {
            if let Some(bias) = bias {
                for row in out.chunks_exact_mut(n) {
                    for (v, b) in row.iter_mut().zip(bias) {
                        *v += b;
                    }
                }
            }
        }
        return out;
    }
    if bias_start {
        if let Some(b) = bias {
            for row in out.chunks_exact_mut(n) {
                row.copy_from_slice(b);
            }
        }
    }
    for i in 0..m {
        for p in 0..k {
            let v = a[i * k + p];
            for j in 0..n {
                out[i * n + j] = fma(v, b[p * n + j], out[i * n + j]);
            }
        }
    }
    if !bias_start {
        if let Some(bias) = bias {
            for row in out.chunks_exact_mut(n) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
    }
    out
}

/// Ordinary convolution with NCHW ONNX weights, NHWC activation storage.
pub fn conv(
    x: &[f32],
    h: usize,
    w: usize,
    c: usize,
    weights: &[f32],
    bias: &[f32],
    n: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
) -> Vec<f32> {
    assert!(kernel > 0 && stride > 0);
    let padding = pad.checked_mul(2).expect("kernel shape overflow");
    let ph = h.checked_add(padding).expect("kernel shape overflow");
    let pw = w.checked_add(padding).expect("kernel shape overflow");
    assert!(kernel <= ph && kernel <= pw);
    assert_eq!(x.len(), elements(&[h, w, c]));
    assert_eq!(weights.len(), elements(&[n, c, kernel, kernel]));
    assert_eq!(bias.len(), n);
    let oh = (ph - kernel) / stride + 1;
    let ow = (pw - kernel) / stride + 1;
    let k = elements(&[c, kernel, kernel]);
    let m = elements(&[oh, ow]);
    let mut patches = vec![0.0; elements(&[m, k])];
    for y in 0..oh {
        for xx in 0..ow {
            for ch in 0..c {
                for ky in 0..kernel {
                    for kx in 0..kernel {
                        let iy = y * stride + ky;
                        let ix = xx * stride + kx;
                        if iy >= pad && iy < h + pad && ix >= pad && ix < w + pad {
                            patches[(y * ow + xx) * k + (ch * kernel + ky) * kernel + kx] =
                                x[((iy - pad) * w + ix - pad) * c + ch];
                        }
                    }
                }
            }
        }
    }
    let mut b = vec![0.0; elements(&[k, n])];
    for j in 0..n {
        for p in 0..k {
            b[p * n + j] = weights[j * k + p];
        }
    }
    if c == 1 {
        return product(&patches, &b, oh * ow, k, n, Some(bias), true);
    }
    // MLAS segmented convolution forms independent 128-term sums, then adds
    // them in order. It applies bias after the last segment (not before).
    let mut result = vec![0.0; oh * ow * n];
    for start in (0..k).step_by(128) {
        let count = (k - start).min(128);
        let mut a = Vec::with_capacity(oh * ow * count);
        for row in patches.chunks_exact(k) {
            a.extend_from_slice(&row[start..start + count]);
        }
        let partial = product(
            &a,
            &b[start * n..(start + count) * n],
            oh * ow,
            count,
            n,
            None,
            false,
        );
        for (out, v) in result.iter_mut().zip(partial) {
            *out += v;
        }
    }
    for row in result.chunks_exact_mut(n) {
        for (v, b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
    result
}

pub fn depthwise(
    x: &[f32],
    h: usize,
    w: usize,
    c: usize,
    weights: &[f32],
    bias: &[f32],
    kernel: usize,
    pad: usize,
) -> Vec<f32> {
    let padding = pad.checked_mul(2).expect("kernel shape overflow");
    assert_eq!(
        kernel,
        padding.checked_add(1).expect("kernel shape overflow")
    );
    elements(&[
        h.checked_add(padding).expect("kernel shape overflow"),
        w.checked_add(padding).expect("kernel shape overflow"),
        c,
    ]);
    assert_eq!(x.len(), elements(&[h, w, c]));
    assert_eq!(weights.len(), elements(&[c, kernel, kernel]));
    assert_eq!(bias.len(), c);
    #[cfg(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd))]
    if c.is_multiple_of(4) {
        let pw = w + padding;
        let mut padded = vec![0.0; (h + padding) * pw * c];
        for y in 0..h {
            padded[((y + pad) * pw + pad) * c..((y + pad) * pw + pad + w) * c]
                .copy_from_slice(&x[y * w * c..(y + 1) * w * c]);
        }
        let mut packed = vec![0.0; weights.len()];
        for ch in 0..c {
            for k in 0..kernel * kernel {
                packed[k * c + ch] = weights[ch * kernel * kernel + k];
            }
        }
        let mut out = vec![0.0; x.len()];
        #[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
        if h > 0 && w > 0 && c > 0 {
            super::parallel::depthwise(&padded, &packed, bias, &mut out, h, w, c, kernel, pad);
            return out;
        }
        // SAFETY: shapes and channel divisibility checked above; preparation
        // contains all padding and every output pixel is owned by this call.
        unsafe {
            super::simd::depthwise_into(&padded, w, c, &packed, bias, kernel, pad, 0, &mut out);
        }
        return out;
    }
    let mut out = vec![0.0; x.len()];
    for y in 0..h {
        for xx in 0..w {
            for ch in 0..c {
                let mut sum = 0.0;
                for ky in 0..kernel {
                    for kx in 0..kernel {
                        let iy = y + ky;
                        let ix = xx + kx;
                        let v = if iy >= pad && iy < h + pad && ix >= pad && ix < w + pad {
                            x[((iy - pad) * w + ix - pad) * c + ch]
                        } else {
                            0.0
                        };
                        sum = fma(v, weights[(ch * kernel + ky) * kernel + kx], sum);
                    }
                }
                out[(y * w + xx) * c + ch] = sum + bias[ch];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn halfway_fma_is_not_double_rounded() {
        let a = f32::from_bits(0x3f800001);
        let b = f32::from_bits(0x3f7ffffe);
        let c = 16777218.0f32;
        assert_ne!(
            ((a as f64 * b as f64 + c as f64) as f32).to_bits(),
            c.to_bits()
        );
        assert_eq!(fma(a, b, c).to_bits(), c.to_bits());
        #[cfg(any(target_arch = "aarch64", target_arch = "wasm32", x86_simd))]
        for v in super::super::simd::test_fma(a, b, c) {
            assert_eq!(v.to_bits(), c.to_bits());
        }
    }
    #[test]
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    fn unfused_switch_rounds_plainly_then_exactly_again() {
        use std::sync::atomic::Ordering::Relaxed;
        let a = f32::from_bits(0x3f800001);
        let b = f32::from_bits(0x3f7ffffe);
        let c = 16777218.0f32;
        let plain = a * b + c; // the product rounds to 1 first: 16777220
        assert_ne!(plain.to_bits(), c.to_bits());
        let product = || {
            let mut out = [0.0f32; 64];
            unsafe {
                super::super::simd::product(&[a; 4], &[b; 16], &mut out, 4, 1, 16, Some(&[c; 16]))
            };
            out
        };
        super::super::simd::UNFUSED.store(true, Relaxed);
        let (scalar, vector, gemm) = (
            fma(a, b, c),
            super::super::simd::test_fma(a, b, c),
            product(),
        );
        super::super::simd::UNFUSED.store(false, Relaxed);
        assert_eq!(scalar.to_bits(), plain.to_bits());
        assert!(vector
            .iter()
            .chain(&gemm)
            .all(|v| v.to_bits() == plain.to_bits()));
        assert_eq!(fma(a, b, c).to_bits(), c.to_bits());
        assert!(product().iter().all(|v| v.to_bits() == c.to_bits()));
    }
    #[test]
    fn convolution_and_gemm_have_different_bias_schedules() {
        let a = f32::from_bits(0x3f800001);
        let b = f32::from_bits(0x3f7ffffe);
        let bias = [16777218.0f32; 16];
        let conv = conv(&[a; 4], 1, 4, 1, &[b; 16], &bias, 16, 1, 1, 0);
        assert!(conv.iter().all(|v| v.to_bits() == 16777218.0f32.to_bits()));
        let mm = matmul(&[a; 4], &[b; 16], 4, 1, 16, Some(&bias));
        assert!(mm.iter().all(|v| v.to_bits() == 16777220.0f32.to_bits()));
    }
    #[test]
    fn tiny_convolution_uses_general_rounding_path() {
        let tiny = f32::from_bits(1);
        let result = conv(&[tiny; 4], 1, 4, 1, &[0.5; 16], &[tiny; 16], 16, 1, 1, 0);
        // minsub + minsub/2 is halfway, rounding to the even second subnormal.
        assert!(result.iter().all(|v| v.to_bits() == 2));
    }
    #[test]
    #[should_panic(expected = "kernel shape overflow")]
    fn rejects_wrapped_matrix_dimensions_before_simd() {
        matmul(&[], &[0.0; 32], usize::MAX / 2 + 1, 2, 16, None);
    }
    #[test]
    fn empty_products() {
        // (n = 0 is a multiple of 16: the vector paths see it too)
        assert!(matmul(&[], &[], 4, 0, 0, None).is_empty());
        assert!(matmul(&[0.0; 12], &[], 4, 3, 0, None).is_empty());
        assert!(matmul(&[], &[0.0; 48], 0, 3, 16, None).is_empty());
    }
    #[test]
    fn threads_share_rows_without_changing_a_value() {
        let (m, k, n) = (40, 37, 48); // 10 tiles: uneven shares for 3 threads
        let mut x = 0x9e37_79b9u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * 2f32.powi((x % 24) as i32 - 12)
        };
        let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
        let bias: Vec<f32> = (0..n).map(|_| next()).collect();
        let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let _turn = crate::encoder::THREADS_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::encoder::set_threads(1);
        let one = bits(matmul(&a, &b, m, k, n, Some(&bias)));
        crate::encoder::set_threads(3);
        let three = bits(matmul(&a, &b, m, k, n, Some(&bias)));
        crate::encoder::set_threads(1);
        assert_eq!(one, three);
    }
}
