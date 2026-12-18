//! homr's staff relation models (homr/staff_relations.py): two small CNNs which look at crops
//! of the page around two staffs. `staff_pieces_h1` decides whether two staffs in a row are
//! pieces of one staff (crop 5 x 40 x 192 and 5 features), `staff_relations_pdmx2` whether two
//! staffs one above the other are separate, in the same system or a grand staff (crop
//! 5 x 96 x 96). The graph is read from the ONNX file and checked: convolutions (with their
//! ReLU), max-pools, a flatten, the features appended, and dense layers (Gemm, ReLU).
//!
//! The convolutions are segnet's (`segnet::Conv`): float32 sums over the input channels and
//! kernel positions in order, fused multiply-adds where the hardware has them, and the bias
//! added last. onnxruntime sums in its own order, so the last bits can differ; `check_pages`
//! reports how far the probabilities are from homr's.

use crate::onnx::Graph;
use crate::segnet::Conv;

/// a * b + c, fused where the hardware does it in one instruction.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

enum Layer {
    Conv(Box<Conv>),
    /// Square, no padding, floor mode, of a (channels, height, width) input
    MaxPool {
        c: usize,
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
    },
}

/// A Gemm with transB (y = x W^T + b), and the ReLU after it, if any.
struct Dense {
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
    relu: bool,
}

pub struct RelationNet {
    /// The crop: channels, height, width
    pub input: (usize, usize, usize),
    /// The number of features appended to the flattened crop (0 if the model has none)
    pub features: usize,
    pub classes: usize,
    layers: Vec<Layer>,
    dense: Vec<Dense>,
}

impl RelationNet {
    /// The model in `bytes`, which reads crops of `input` (channels, height, width).
    pub fn from_onnx(bytes: &[u8], input: (usize, usize, usize)) -> Result<RelationNet, String> {
        let g = Graph::read(bytes)?;
        let mut layers: Vec<Layer> = Vec::new();
        let mut dense: Vec<Dense> = Vec::new();
        let (mut c, mut h, mut w) = input;
        let mut current = "crop".to_string();
        let mut flat: Option<usize> = None;
        let mut with_features = false;
        let ints = |n: &crate::onnx::Node, k: &str| n.ints.get(k).cloned().unwrap_or_default();
        for n in &g.nodes {
            let first = n.inputs.first().map(String::as_str).unwrap_or("");
            let out = n.outputs.first().ok_or("a node without an output")?.clone();
            let reads_current = first == current;
            match n.op.as_str() {
                "Conv" if reads_current && flat.is_none() => {
                    let wt = g.tensor(n.inputs.get(1).ok_or("a convolution without weights")?)?;
                    let b = g.tensor(n.inputs.get(2).ok_or("a convolution without bias")?)?;
                    let (pads, strides) = (ints(n, "pads"), ints(n, "strides"));
                    if wt.dims.len() != 4
                        || wt.dims[2] != wt.dims[3]
                        || wt.dims[1] != c
                        || n.ints.get("group").is_some_and(|g| g != &[1])
                        || ints(n, "dilations").iter().any(|&d| d != 1)
                        || strides.iter().any(|&s| s != 1)
                        || pads.len() != 4
                        || pads.iter().any(|&p| p != pads[0])
                        || pads[0] < 0
                        || 2 * pads[0] as usize + 1 != wt.dims[2]
                    {
                        return Err(format!("{}: a convolution other than 'same'", n.name));
                    }
                    let (oc, k) = (wt.dims[0], wt.dims[2]);
                    let conv = Conv::new(
                        &wt.floats()?,
                        &b.floats()?,
                        c,
                        oc,
                        k,
                        1,
                        pads[0] as usize,
                        h,
                        w,
                    );
                    (h, w) = (conv.oh, conv.ow);
                    c = oc;
                    layers.push(Layer::Conv(Box::new(conv)));
                }
                "Relu" if reads_current => match (flat, layers.last_mut(), dense.last_mut()) {
                    (None, Some(Layer::Conv(conv)), _) if !conv.relu => conv.relu = true,
                    (Some(_), _, Some(d)) if !d.relu => d.relu = true,
                    _ => {
                        return Err(format!(
                            "{}: a ReLU which follows no convolution or dense layer",
                            n.name
                        ))
                    }
                },
                "MaxPool" if reads_current && flat.is_none() => {
                    let (k, s, pads) =
                        (ints(n, "kernel_shape"), ints(n, "strides"), ints(n, "pads"));
                    if k.len() != 2
                        || k[0] != k[1]
                        || k[0] < 1
                        || s.len() != 2
                        || s[0] != s[1]
                        || s[0] < 1
                        || pads.iter().any(|&p| p != 0)
                        || n.ints.get("ceil_mode").is_some_and(|c| c != &[0])
                        || ints(n, "dilations").iter().any(|&d| d != 1)
                        || h < k[0] as usize
                        || w < k[0] as usize
                    {
                        return Err(format!(
                            "{}: a max-pool other than square, unpadded, floor mode",
                            n.name
                        ));
                    }
                    let (k, stride) = (k[0] as usize, s[0] as usize);
                    layers.push(Layer::MaxPool { c, h, w, k, stride });
                    (h, w) = ((h - k) / stride + 1, (w - k) / stride + 1);
                }
                "Flatten" if reads_current && flat.is_none() => {
                    if ints(n, "axis") != [1] && n.ints.contains_key("axis") {
                        return Err(format!("{}: a flatten other than from axis 1", n.name));
                    }
                    flat = Some(c * h * w);
                }
                "Concat" if reads_current && flat.is_some() && dense.is_empty() => {
                    if ints(n, "axis") != [1] || n.inputs.len() != 2 || n.inputs[1] != "features" {
                        return Err(format!(
                            "{}: a concatenation other than of the features",
                            n.name
                        ));
                    }
                    with_features = true;
                }
                "Gemm" if reads_current && flat.is_some() => {
                    let alpha = n.floats.get("alpha").copied().unwrap_or(1.0);
                    let beta = n.floats.get("beta").copied().unwrap_or(1.0);
                    if ints(n, "transB") != [1]
                        || ints(n, "transA").iter().any(|&t| t != 0)
                        || alpha != 1.0
                        || beta != 1.0
                    {
                        return Err(format!("{}: a Gemm other than x W^T + b", n.name));
                    }
                    let wt = g.tensor(n.inputs.get(1).ok_or("a Gemm without weights")?)?;
                    let b = g.tensor(n.inputs.get(2).ok_or("a Gemm without bias")?)?;
                    if wt.dims.len() != 2 || b.dims.iter().product::<usize>() != wt.dims[0] {
                        return Err(format!("{}: a Gemm with weights of {:?}", n.name, wt.dims));
                    }
                    let inputs = match dense.last() {
                        Some(d) => d.outputs,
                        None => flat.unwrap_or(0),
                    };
                    let extra = wt.dims[1].checked_sub(inputs);
                    let ok = match (dense.is_empty(), with_features) {
                        (true, true) => extra.is_some_and(|e| e > 0),
                        _ => extra == Some(0),
                    };
                    if !ok {
                        return Err(format!(
                            "{}: a Gemm of {} inputs reads {inputs}",
                            n.name, wt.dims[1]
                        ));
                    }
                    dense.push(Dense {
                        inputs: wt.dims[1],
                        outputs: wt.dims[0],
                        weights: wt.floats()?,
                        bias: b.floats()?,
                        relu: false,
                    });
                }
                other => {
                    return Err(format!(
                        "staff relation graph: unsupported {other} ({})",
                        n.name
                    ))
                }
            }
            current = out;
        }
        if current != "logits" || dense.is_empty() {
            return Err("staff relation graph: doesn't end in a dense layer giving logits".into());
        }
        let features = if with_features {
            dense[0].inputs - flat.unwrap_or(0)
        } else {
            0
        };
        let classes = dense[dense.len() - 1].outputs;
        Ok(RelationNet {
            input,
            features,
            classes,
            layers,
            dense,
        })
    }

    /// The logits for one crop (channels x height x width) and its features.
    pub fn logits(&self, crop: &[f32], features: &[f32]) -> Result<Vec<f32>, String> {
        let (c, h, w) = self.input;
        if crop.len() != c * h * w || features.len() != self.features {
            return Err(format!(
                "staff relation model: a crop of {} values and {} features, not {} and {}",
                crop.len(),
                features.len(),
                c * h * w,
                self.features
            ));
        }
        let mut x = crop.to_vec();
        for layer in &self.layers {
            x = match layer {
                Layer::Conv(conv) => {
                    let mut out = vec![0f32; conv.oc * conv.oh * conv.ow];
                    conv.run(&x, &mut out);
                    out
                }
                &Layer::MaxPool { c, h, w, k, stride } => {
                    let (oh, ow) = ((h - k) / stride + 1, (w - k) / stride + 1);
                    let mut out = vec![0f32; c * oh * ow];
                    for ch in 0..c {
                        for y in 0..oh {
                            for xo in 0..ow {
                                let mut m = f32::NEG_INFINITY;
                                for ky in 0..k {
                                    for kx in 0..k {
                                        m = m.max(
                                            x[(ch * h + y * stride + ky) * w + xo * stride + kx],
                                        );
                                    }
                                }
                                out[(ch * oh + y) * ow + xo] = m;
                            }
                        }
                    }
                    out
                }
            };
        }
        x.extend_from_slice(features);
        for d in &self.dense {
            x = (0..d.outputs)
                .map(|o| {
                    let row = &d.weights[o * d.inputs..][..d.inputs];
                    let mut acc = 0f32;
                    for (a, b) in x.iter().zip(row) {
                        acc = fma(*a, *b, acc);
                    }
                    let v = acc + d.bias[o];
                    if d.relu {
                        v.max(0.0)
                    } else {
                        v
                    }
                })
                .collect();
        }
        Ok(x)
    }

    /// The probabilities of the classes, as homr's StaffRelationModel.predict: a float32
    /// softmax, exp(logits - max) / sum.
    pub fn probabilities(&self, crop: &[f32], features: &[f32]) -> Result<Vec<f32>, String> {
        Ok(softmax(&self.logits(crop, features)?))
    }
}

/// numpy's float32 softmax of one row: exp(l - max) / sum, the sum taken left to right.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|&l| (l - m).exp()).collect();
    let sum = e.iter().fold(0f32, |s, &v| s + v);
    e.iter().map(|&v| v / sum).collect()
}
