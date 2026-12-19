//! Matrix products (the encoder's) and convolutions (segnet's) on Arm's Scalable Matrix
//! Extension (SME), where the processor has it (Apple M4 and later, natively): each 32x32
//! block of the output is four 16x16 ZA tiles, and FMOPA adds one outer product per K
//! value. FMOPA rounds each product-sum once, as FMLA does, so every value is the same
//! fused multiply-add chain as the NEON kernels', in the same order: the bits are the same.
//! (Except a NaN's payload: ZA arithmetic always gives the default NaN, where NEON passes
//! an input NaN's payload on. Any NaN stays a NaN.)
use std::arch::asm;
use std::sync::OnceLock;

/// The processor can run streaming SME code with a 512-bit vector length (16 floats),
/// which the kernel's layout assumes. Apple's chips always do. On Linux the process's
/// streaming length is the kernel's default (often 32 bytes) unless something set it, so
/// there SME is usually not used: untested there. Set HOMR_NO_SME (to anything) to not use it.
pub(crate) fn available() -> bool {
    static SME: OnceLock<bool> = OnceLock::new();
    *SME.get_or_init(|| {
        if std::env::var_os("HOMR_NO_SME").is_some() || !has_sme() {
            return false;
        }
        let bytes: u64;
        // SAFETY: RDSVL only reads the streaming vector length (SME is present).
        unsafe {
            asm!(".arch_extension sme", "rdsvl {0}, #1", out(reg) bytes, options(nomem, nostack))
        };
        bytes == 64
    })
}

#[cfg(target_os = "macos")]
fn has_sme() -> bool {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            len: *mut usize,
            new: *const std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut v: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    // SAFETY: a NUL-terminated name and an int-sized buffer.
    let ok = unsafe {
        sysctlbyname(
            c"hw.optional.arm.FEAT_SME".as_ptr(),
            (&mut v as *mut i32).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    ok == 0 && v == 1
}
#[cfg(target_os = "linux")]
fn has_sme() -> bool {
    extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP2: u64 = 26;
    const HWCAP2_SME: u64 = 1 << 23;
    // SAFETY: getauxval only reads the process's auxiliary vector.
    unsafe { getauxval(AT_HWCAP2) & HWCAP2_SME != 0 }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn has_sme() -> bool {
    false
}

/// out = a [m x k] * b [k x n], each value's chain starting from `bias` (if given) or
/// zero. Row blocks are shared among `threads` threads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn product(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    threads: usize,
) {
    assert!(available(), "sme::product without SME");
    assert!(
        a.len() == m * k && b.len() == k * n && out.len() == m * n,
        "sme::product: lengths"
    );
    assert!(
        bias.is_none_or(|b| b.len() == n),
        "sme::product: bias length"
    );
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for row in out.chunks_exact_mut(n) {
            match bias {
                Some(b) => row.copy_from_slice(b),
                None => row.fill(0.0),
            }
        }
        return;
    }
    let panels = n.div_ceil(32);
    // B in 32-column panels, [panel][K][32], zero beyond n.
    let mut packed = vec![0.0f32; panels * k * 32];
    for panel in 0..panels {
        let (col, cols) = (panel * 32, 32.min(n - panel * 32));
        for p in 0..k {
            packed[(panel * k + p) * 32..][..cols].copy_from_slice(&b[p * n + col..][..cols]);
        }
    }
    // Each panel's starting values, the same for every row.
    let mut starts = vec![0.0f32; panels * 32 * 32];
    if let Some(bias) = bias {
        for panel in 0..panels {
            let (col, cols) = (panel * 32, 32.min(n - panel * 32));
            for r in 0..32 {
                starts[(panel * 32 + r) * 32..][..cols].copy_from_slice(&bias[col..][..cols]);
            }
        }
    }
    let blocks = m.div_ceil(32);
    let threads = threads.clamp(1, blocks);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out_addr = out.as_mut_ptr() as usize;
    let work = || {
        let mut tiles = vec![0.0f32; k * 32];
        let mut block_out = [0.0f32; 32 * 32];
        loop {
            let block = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if block >= blocks {
                break;
            }
            let (row, rows) = (block * 32, 32.min(m - block * 32));
            // A's rows in this block, [K][32], zero beyond m.
            tiles.fill(0.0);
            for r in 0..rows {
                for (p, v) in a[(row + r) * k..][..k].iter().enumerate() {
                    tiles[p * 32 + r] = *v;
                }
            }
            for panel in 0..panels {
                let (col, cols) = (panel * 32, 32.min(n - panel * 32));
                // SAFETY: tiles and the panel hold k x 32 floats, starts and block_out
                // 32 x 32; SME is available (checked by the caller).
                unsafe {
                    block32(
                        tiles.as_ptr(),
                        packed.as_ptr().add(panel * k * 32),
                        k,
                        starts.as_ptr().add(panel * 32 * 32),
                        block_out.as_mut_ptr(),
                    )
                };
                for r in 0..rows {
                    // SAFETY: rows of this block belong to this thread alone, in bounds.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add((row + r) * n + col),
                            cols,
                        )
                    };
                    dst.copy_from_slice(&block_out[r * 32..][..cols]);
                }
            }
        }
    };
    if threads == 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(work);
            }
            work();
        });
    }
}

/// One 32x32 block: ZA starts from `start` (32x32, row-major), then for each of the k
/// steps adds the outer product of a[p][0..32] (rows) and b[p][0..32] (columns); the
/// result goes to `out` (32x32, row-major). za0: rows 0-15 x columns 0-15, za1: rows
/// 0-15 x 16-31, za2: 16-31 x 0-15, za3: 16-31 x 16-31.
unsafe fn block32(a: *const f32, b: *const f32, k: usize, start: *const f32, out: *mut f32) {
    asm!(
        ".arch_extension sme",
        "smstart",
        "ptrue p0.s",
        // ZA from start: row r of za0/za1 is start row r, of za2/za3 start row r + 16
        "mov w12, #0",
        "mov x10, {start}",
        "1:",
        "ld1w {{za0h.s[w12, 0]}}, p0/z, [x10]",
        "add x11, x10, #64",
        "ld1w {{za1h.s[w12, 0]}}, p0/z, [x11]",
        "add x11, x10, #2048",
        "ld1w {{za2h.s[w12, 0]}}, p0/z, [x11]",
        "add x11, x11, #64",
        "ld1w {{za3h.s[w12, 0]}}, p0/z, [x11]",
        "add x10, x10, #128",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.lt 1b",
        // the outer products, ascending K
        "2:",
        "ld1w {{z0.s}}, p0/z, [{a}]",
        "ld1w {{z1.s}}, p0/z, [{a}, #1, mul vl]",
        "ld1w {{z2.s}}, p0/z, [{b}]",
        "ld1w {{z3.s}}, p0/z, [{b}, #1, mul vl]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s",
        "add {a}, {a}, #128",
        "add {b}, {b}, #128",
        "subs {k}, {k}, #1",
        "b.ne 2b",
        // ZA to out, the same layout as start
        "mov w12, #0",
        "mov x10, {out}",
        "3:",
        "st1w {{za0h.s[w12, 0]}}, p0, [x10]",
        "add x11, x10, #64",
        "st1w {{za1h.s[w12, 0]}}, p0, [x11]",
        "add x11, x10, #2048",
        "st1w {{za2h.s[w12, 0]}}, p0, [x11]",
        "add x11, x11, #64",
        "st1w {{za3h.s[w12, 0]}}, p0, [x11]",
        "add x10, x10, #128",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.lt 3b",
        "smstop",
        a = inout(reg) a => _,
        b = inout(reg) b => _,
        k = inout(reg) k => _,
        start = in(reg) start,
        out = in(reg) out,
        out("x10") _, out("x11") _, out("x12") _,
        // entering and leaving streaming mode zeroes every vector and predicate register
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
        out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _,
        out("p6") _, out("p7") _, out("p8") _, out("p9") _, out("p10") _, out("p11") _,
        out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack),
    );
}

/// A convolution's weights for `conv_block`: [block of 32 output channels][K][32], K being
/// (input channel, ky, kx) in that order, zero beyond `oc`. `weights` is [oc][K].
pub(crate) fn pack_conv(weights: &[f32], oc: usize, kk: usize) -> Vec<f32> {
    let blocks = oc.div_ceil(32);
    let mut packed = vec![0.0f32; blocks * kk * 32];
    for o in 0..oc {
        for (t, w) in weights[o * kk..][..kk].iter().enumerate() {
            packed[((o / 32) * kk + t) * 32 + o % 32] = *w;
        }
    }
    packed
}

/// 32 output channels by two 16-column stretches of output, each value from zero the fused
/// chain over K of weight x input: `w` is one block of `pack_conv` ([K][32]), `seg0` and
/// `seg1` the input for K = 0 of each stretch, `offs[t]` how far on (in floats) the 16
/// inputs for K = t are. `out` gets [32 channels][32]: stretch 0's 16 columns, then 1's.
///
/// # Safety
/// SME is available; `w` holds kk x 32 floats, every `seg + offs[t]` 16, `out` 32 x 32.
pub(crate) unsafe fn conv_block(
    w: *const f32,
    seg0: *const f32,
    seg1: *const f32,
    offs: *const usize,
    kk: usize,
    out: *mut f32,
) {
    asm!(
        ".arch_extension sme",
        "smstart",
        "ptrue p0.s",
        "zero {{za}}",
        "2:",
        "ldr x13, [{offs}], #8",
        "ld1w {{z0.s}}, p0/z, [{w}]",
        "ld1w {{z1.s}}, p0/z, [{w}, #1, mul vl]",
        "ld1w {{z2.s}}, p0/z, [{seg0}, x13, lsl #2]",
        "ld1w {{z3.s}}, p0/z, [{seg1}, x13, lsl #2]",
        "fmopa za0.s, p0/m, p0/m, z0.s, z2.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z3.s",
        "fmopa za2.s, p0/m, p0/m, z1.s, z2.s",
        "fmopa za3.s, p0/m, p0/m, z1.s, z3.s",
        "add {w}, {w}, #128",
        "subs {kk}, {kk}, #1",
        "b.ne 2b",
        "mov w12, #0",
        "mov x10, {out}",
        "3:",
        "st1w {{za0h.s[w12, 0]}}, p0, [x10]",
        "add x11, x10, #64",
        "st1w {{za1h.s[w12, 0]}}, p0, [x11]",
        "add x11, x10, #2048",
        "st1w {{za2h.s[w12, 0]}}, p0, [x11]",
        "add x11, x11, #64",
        "st1w {{za3h.s[w12, 0]}}, p0, [x11]",
        "add x10, x10, #128",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.lt 3b",
        "smstop",
        w = inout(reg) w => _,
        offs = inout(reg) offs => _,
        kk = inout(reg) kk => _,
        seg0 = in(reg) seg0,
        seg1 = in(reg) seg1,
        out = in(reg) out,
        out("x10") _, out("x11") _, out("x12") _, out("x13") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
        out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
        out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
        out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _, out("p4") _, out("p5") _,
        out("p6") _, out("p7") _, out("p8") _, out("p9") _, out("p10") _, out("p11") _,
        out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_bits_as_fused_chains() {
        if !available() {
            return;
        }
        let mut x = 0x2545_f491u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * 2f32.powi((x % 40) as i32 - 20)
        };
        // edges: rows and columns not multiples of 32, K of 1, uneven thread shares
        for &(m, k, n, threads) in &[
            (4, 1, 16, 1),
            (36, 37, 48, 1),
            (100, 96, 80, 3),
            (64, 384, 32, 2),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
            let bias: Vec<f32> = (0..n).map(|_| next()).collect();
            for bias in [None, Some(&bias[..])] {
                let mut out = vec![f32::NAN; m * n];
                product(&a, &b, &mut out, m, k, n, bias, threads);
                for i in 0..m {
                    for j in 0..n {
                        let mut c = bias.map_or(0.0, |b| b[j]);
                        for p in 0..k {
                            c = a[i * k + p].mul_add(b[p * n + j], c);
                        }
                        assert_eq!(
                            c.to_bits(),
                            out[i * n + j].to_bits(),
                            "{m}x{k}x{n} at {i},{j}"
                        );
                    }
                }
            }
        }
    }
}
