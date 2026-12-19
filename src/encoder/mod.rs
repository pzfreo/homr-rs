//! Fixed-graph execution of homr's float32 ConvNeXt encoder.
#[cfg(any(all(target_arch = "wasm32", feature = "encoder-threads"), test))]
mod chunks;
pub mod gpu;
pub mod kernels;
#[cfg(all(target_arch = "wasm32", feature = "encoder-threads"))]
mod parallel;
#[cfg(any(target_arch = "wasm32", target_arch = "aarch64", x86_simd))]
mod simd;
#[cfg(target_arch = "wasm32")]
mod wasm;

use crate::onnx::Graph;

static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
/// Threads the encoder's matrix products use natively (default 1). Each value is
/// computed the same way whatever the number: the threads share rows, not sums.
pub fn set_threads(n: usize) {
    THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}
// (tests that set the thread count take turns: the count is shared, and tests run side by side)
#[cfg(test)]
pub(crate) static THREADS_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(any(target_arch = "aarch64", x86_simd))]
pub(crate) fn threads() -> usize {
    THREADS.load(std::sync::atomic::Ordering::Relaxed)
}
pub const IMAGE_VALUES: usize = 256 * 1280;
pub const CONTEXT_VALUES: usize = 1280 * 512;

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
    epsilon: f32,
}
/// The node of type `op` whose weight (second input) is the tensor `weight`.
fn uses<'a>(g: &'a Graph, op: &str, weight: &str) -> Result<&'a crate::onnx::Node, String> {
    g.nodes
        .iter()
        .find(|n| n.op == op && n.inputs.get(1).is_some_and(|w| w == weight))
        .ok_or_else(|| format!("encoder {op} missing: {weight}"))
}
/// A block's layer scale: the constant of the first Mul after the Gemm adding `fc2_bias`.
fn layer_scale(g: &Graph, fc2_bias: &str) -> Result<Vec<f32>, String> {
    let mut node = g
        .nodes
        .iter()
        .find(|n| n.op == "Gemm" && n.inputs.get(2).is_some_and(|b| b == fc2_bias))
        .ok_or("encoder fc2 missing")?;
    for _ in 0..4 {
        let out = node.outputs.first().ok_or("encoder node output")?;
        node = g
            .nodes
            .iter()
            .find(|n| n.inputs.iter().any(|i| i == out))
            .ok_or("encoder layer scale missing")?;
        if node.op == "Mul" {
            let k = node
                .inputs
                .iter()
                .find(|i| g.tensors.contains_key(*i))
                .ok_or("layer scale constant")?;
            return g.tensor(k)?.floats();
        }
    }
    Err("encoder layer scale missing".into())
}
impl Norm {
    fn load(g: &Graph, weight: &str, c: usize) -> Result<Self, String> {
        let n = uses(g, "LayerNormalization", weight)?;
        let scale = g.tensor(&n.inputs[1])?.floats()?;
        let bias = g.tensor(&n.inputs[2])?.floats()?;
        if scale.len() != c || bias.len() != c {
            return Err("encoder norm shape".into());
        }
        Ok(Self {
            scale,
            bias,
            epsilon: *n.floats.get("epsilon").ok_or("encoder norm epsilon")?,
        })
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        kernels::layer_norm(x, self.scale.len(), &self.scale, &self.bias, self.epsilon)
    }
}
struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
    k: usize,
    n: usize,
}
impl Linear {
    /// The Gemm (x * weights + bias, nothing transposed or scaled) that adds `bias`.
    fn load(g: &Graph, bias: &str, k: usize, n: usize) -> Result<Self, String> {
        let node = g
            .nodes
            .iter()
            .find(|x| x.op == "Gemm" && x.inputs.get(2).is_some_and(|b| b == bias))
            .ok_or_else(|| format!("encoder matrix missing: {bias}"))?;
        if node.ints.get("transA").is_some_and(|v| *v != [0])
            || node.ints.get("transB").is_some_and(|v| *v != [0])
            || node.floats.get("alpha").is_some_and(|v| *v != 1.0)
            || node.floats.get("beta").is_some_and(|v| *v != 1.0)
        {
            return Err("encoder matrix attributes".into());
        }
        let t = g.tensor(&node.inputs[1])?;
        if t.dims != [k, n] {
            return Err("encoder matrix shape".into());
        }
        let bias = g.tensor(bias)?.floats()?;
        if bias.len() != n {
            return Err("encoder matrix bias".into());
        }
        Ok(Self {
            weights: t.floats()?,
            bias,
            k,
            n,
        })
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        kernels::matmul(
            x,
            &self.weights,
            x.len() / self.k,
            self.k,
            self.n,
            Some(&self.bias),
        )
    }
}
struct Conv {
    weights: Vec<f32>,
    bias: Vec<f32>,
    c: usize,
    n: usize,
    k: usize,
    stride: usize,
    pad: usize,
}
impl Conv {
    #[allow(clippy::too_many_arguments)]
    fn load(
        g: &Graph,
        weight: &str,
        c: usize,
        n: usize,
        k: usize,
        stride: usize,
        pad: usize,
        depthwise: bool,
    ) -> Result<Self, String> {
        let node = uses(g, "Conv", weight)?;
        let t = g.tensor(&node.inputs[1])?;
        if t.dims != [n, if depthwise { 1 } else { c }, k, k]
            || node.ints.get("strides") != Some(&vec![stride as i64; 2])
            || node.ints.get("pads") != Some(&vec![pad as i64; 4])
        {
            return Err("encoder convolution shape/attributes".into());
        }
        let bias = g.tensor(&node.inputs[2])?.floats()?;
        if bias.len() != n {
            return Err("encoder conv bias".into());
        }
        Ok(Self {
            weights: t.floats()?,
            bias,
            c,
            n,
            k,
            stride,
            pad,
        })
    }
    fn run(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        kernels::conv(
            x,
            h,
            w,
            self.c,
            &self.weights,
            &self.bias,
            self.n,
            self.k,
            self.stride,
            self.pad,
        )
    }
    fn depthwise(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        kernels::depthwise(x, h, w, self.c, &self.weights, &self.bias, self.k, self.pad)
    }
}
struct Block {
    name: String,
    dw: Conv,
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
    gamma: Vec<f32>,
}
struct Stage {
    down: Option<(Norm, Conv)>,
    blocks: Vec<Block>,
}
/// Loads upstream float32 ONNX weights at runtime; no weights are embedded.
pub struct Encoder {
    stem: Conv,
    norm: Norm,
    stages: Vec<Stage>,
    projection: Linear,
    position: Vec<f32>,
}
impl Encoder {
    pub fn from_onnx(bytes: &[u8]) -> Result<Self, String> {
        #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
        if !crate::decoder::fused_simd_supported() {
            return Err("encoder requires fused relaxed SIMD on this artifact".into());
        }
        let g = Graph::read(bytes)?;
        let mut inventory = std::collections::HashMap::new();
        for n in &g.nodes {
            *inventory.entry(n.op.as_str()).or_insert(0) += 1;
        }
        for (op, count) in [
            ("Conv", 18),
            ("Gemm", 31),
            ("LayerNormalization", 18),
            ("Erf", 15),
            ("Transpose", 37),
            ("Add", 31),
            ("Div", 15),
            ("Mul", 45),
            ("Reshape", 33),
        ] {
            if inventory.remove(op) != Some(count) {
                return Err(format!("unsupported encoder graph: {op}"));
            }
        }
        if !inventory.is_empty() {
            return Err("unsupported encoder operators".into());
        }
        let stem = Conv::load(&g, "model.stem.0.weight", 1, 96, 4, 4, 0, false)?;
        let norm = Norm::load(&g, "model.stem.1.weight", 96)?;
        let mut stages = Vec::new();
        for (stage, (c, depth)) in [(96, 3), (192, 3), (384, 9)].into_iter().enumerate() {
            let down = if stage == 0 {
                None
            } else {
                Some((
                    Norm::load(
                        &g,
                        &format!("model.stages.{stage}.downsample.0.weight"),
                        c / 2,
                    )?,
                    Conv::load(
                        &g,
                        &format!("model.stages.{stage}.downsample.1.weight"),
                        c / 2,
                        c,
                        2,
                        2,
                        0,
                        false,
                    )?,
                ))
            };
            let mut blocks = Vec::new();
            for b in 0..depth {
                let name = format!("/stages.{stage}/blocks/blocks.{b}");
                let w = format!("model.stages.{stage}.blocks.{b}");
                let gamma = layer_scale(&g, &format!("{w}.mlp.fc2.bias"))?;
                if gamma.len() != c {
                    return Err("encoder layer scale shape".into());
                }
                blocks.push(Block {
                    dw: Conv::load(&g, &format!("{w}.conv_dw.weight"), c, c, 7, 1, 3, true)?,
                    norm: Norm::load(&g, &format!("{w}.norm.weight"), c)?,
                    fc1: Linear::load(&g, &format!("{w}.mlp.fc1.bias"), c, c * 4)?,
                    fc2: Linear::load(&g, &format!("{w}.mlp.fc2.bias"), c * 4, c)?,
                    gamma,
                    name,
                });
            }
            stages.push(Stage { down, blocks });
        }
        let projection = Linear::load(&g, "proj.bias", 384, 512)?;
        // The positional encoding: the one constant of the context's size.
        let position = g
            .tensors
            .keys()
            .map(|k| g.tensor(k))
            .find(|t| {
                t.as_ref()
                    .is_ok_and(|t| t.dims.iter().product::<usize>() == CONTEXT_VALUES)
            })
            .ok_or("encoder positional encoding missing")??
            .floats()?;
        if position.len() != CONTEXT_VALUES {
            return Err("encoder positional shape".into());
        }
        Ok(Self {
            stem,
            norm,
            stages,
            projection,
            position,
        })
    }
    pub fn encode(&self, image: &[f32]) -> Result<Vec<f32>, String> {
        self.encode_observed(image, |name, data, h, w| {
            #[cfg(all(target_arch = "wasm32", feature = "encoder-trace"))]
            unsafe {
                trace(name.as_ptr(), name.len(), data.as_ptr(), data.len(), h, w);
            }
            let _ = (data, h, w);
            #[cfg(all(target_arch = "wasm32", feature = "encoder-profile"))]
            unsafe {
                mark(phase(name) as u32);
            }
            let _ = name;
        })
    }
    /// Diagnostics receive NHWC buffers without additional arithmetic or copies.
    pub fn encode_observed(
        &self,
        image: &[f32],
        mut observe: impl FnMut(&str, &[f32], usize, usize),
    ) -> Result<Vec<f32>, String> {
        if image.len() != IMAGE_VALUES || image.iter().any(|v| !v.is_finite()) {
            return Err("encoder expects finite [1,1,256,1280] image".into());
        }
        let (mut h, mut w) = (64, 320);
        let mut x = self.stem.run(image, 256, 1280);
        observe("/stem/stem.0/Conv", &x, h, w);
        x = self.norm.run(&x);
        observe("/stem/stem.1/LayerNormalization_output_0", &x, h, w);
        for (s, stage) in self.stages.iter().enumerate() {
            if let Some((norm, conv)) = &stage.down {
                x = norm.run(&x);
                observe(
                    &format!("/stages.{s}/downsample/downsample.0/LayerNormalization_output_0"),
                    &x,
                    h,
                    w,
                );
                x = conv.run(&x, h, w);
                h /= 2;
                w /= 2;
                observe(
                    &format!("/stages.{s}/downsample/downsample.1/Conv_output_0"),
                    &x,
                    h,
                    w,
                );
            }
            for b in &stage.blocks {
                let mut y = b.dw.depthwise(&x, h, w);
                observe(&format!("{}/conv_dw/Conv_output_0", b.name), &y, h, w);
                y = b.norm.run(&y);
                observe(
                    &format!("{}/norm/LayerNormalization_output_0", b.name),
                    &y,
                    h,
                    w,
                );
                y = b.fc1.run(&y);
                observe(&format!("{}/mlp/fc1/Add_output_0", b.name), &y, h, w);
                kernels::gelu_in_place(&mut y);
                observe(&format!("{}/mlp/act/Mul_1_output_0", b.name), &y, h, w);
                y = b.fc2.run(&y);
                observe(&format!("{}/mlp/fc2/Add_output_0", b.name), &y, h, w);
                for (i, v) in y.iter_mut().enumerate() {
                    *v *= b.gamma[i % b.gamma.len()];
                }
                observe(&format!("{}/Mul", b.name), &y, h, w);
                for (v, r) in y.iter_mut().zip(x) {
                    *v += r;
                }
                x = y;
                observe(&format!("{}/Add", b.name), &x, h, w);
            }
        }
        let mut result = self.projection.run(&x);
        observe("/proj/Add_output_0", &result, h, w);
        for (v, p) in result.iter_mut().zip(&self.position) {
            *v += p;
        }
        observe("output", &result, h, w);
        Ok(result)
    }
}

/// Stable phase IDs used only by the optional instruction benchmark hook.
pub fn phase(name: &str) -> usize {
    if name == "output" {
        10
    } else if name.contains("/stem/stem.0") {
        0
    } else if name.contains("downsample.1") {
        1
    } else if name.contains("conv_dw") {
        2
    } else if name.contains("LayerNormalization") {
        3
    } else if name.contains("fc1") {
        4
    } else if name.contains("fc2") {
        6
    } else if name.contains("/act/") {
        5
    } else if name.contains("/proj/") {
        9
    } else if name.ends_with("/Mul") {
        7
    } else {
        8
    }
}
pub const PHASE_NAMES: [&str; 11] = [
    "stem_conv",
    "downsample_conv",
    "depthwise",
    "norm",
    "fc1",
    "gelu",
    "fc2",
    "scale",
    "residual",
    "projection",
    "position",
];
#[cfg(all(target_arch = "wasm32", feature = "encoder-profile"))]
#[link(wasm_import_module = "encoder_profile")]
extern "C" {
    fn mark(phase: u32);
}

#[cfg(all(target_arch = "wasm32", feature = "encoder-trace"))]
#[link(wasm_import_module = "encoder_trace")]
extern "C" {
    fn trace(name: *const u8, name_len: usize, data: *const f32, len: usize, h: usize, w: usize);
}
