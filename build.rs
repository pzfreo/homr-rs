// `x86_simd`: an x86-64 build for processors with AVX2 and FMA (-C target-cpu=x86-64-v3 or
// later, or native on such a machine), which gets the vector kernels. Other x86-64 builds
// keep the plain loops, much slower; without the fma feature segnet's and the relation
// models' sums are also unfused there, so their last bits can differ from Arm's.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(x86_simd)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);
    if arch == "x86_64" && has("avx2") && has("fma") {
        println!("cargo::rustc-cfg=x86_simd");
    }
}
