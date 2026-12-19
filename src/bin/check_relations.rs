//! The staff relation models in Rust (relnet.rs) against onnxruntime, on homr's own crops:
//! tools/dump_canvases.py with CROPS=1 writes them (crops-h.bin, crops-v.bin) and the
//! probabilities homr got for them (systems.json). Reports per model how many probabilities
//! are bit-identical, the largest difference, and every pair where a decision homr takes from
//! them comes out differently (exit status 1 then).
//!   check_relations <staff_pieces.onnx> <staff_relations.onnx> <canvas dumps> [pages...]
use homr_rs::relations::{PIECES_INPUT, RELATIONS_INPUT};
use homr_rs::relnet::RelationNet;
use serde_json::Value;
use std::fs;
use std::path::Path;

fn floats(path: &Path) -> Vec<f32> {
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn rows(v: &Value) -> Vec<Vec<f32>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        })
        .collect()
}

/// The decisions homr takes from one pair's probabilities.
fn decisions(p: &[f32], horizontal: bool) -> Vec<bool> {
    if horizontal {
        vec![p[1] > 0.5]
    } else {
        let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        vec![
            p[0] < 0.5,
            p[2] == max && p[0] < 0.5,
            p[0] > (1.0f64 - 0.9) as f32,
        ]
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pieces = RelationNet::from_onnx(&fs::read(&args[1]).unwrap(), PIECES_INPUT).unwrap();
    let relations = RelationNet::from_onnx(&fs::read(&args[2]).unwrap(), RELATIONS_INPUT).unwrap();
    let dir = Path::new(&args[3]);
    let mut names: Vec<String> = if args.len() > 4 {
        args[4..].to_vec()
    } else {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect()
    };
    names.sort();
    let mut bad = 0;
    for (key, net, horizontal) in [("h", &pieces, true), ("v", &relations, false)] {
        let (mut pairs, mut identical, mut values, mut worst) = (0, 0, 0, 0f32);
        let mut worst_at = String::new();
        let (c, h, w) = net.input;
        let size = c * h * w;
        for name in &names {
            let d = dir.join(name);
            let crops = d.join(format!("crops-{key}.bin"));
            if !crops.exists() {
                continue;
            }
            let rec: Value =
                serde_json::from_str(&fs::read_to_string(d.join("systems.json")).unwrap()).unwrap();
            let part = &rec[if horizontal { "horizontal" } else { "vertical" }];
            if part["probabilities"].is_null() {
                continue;
            }
            let want = rows(&part["probabilities"]);
            let feats = if horizontal {
                rows(&part["features"])
            } else {
                vec![vec![]; want.len()]
            };
            let crops = floats(&crops);
            assert_eq!(
                crops.len(),
                want.len() * size,
                "{name}: crops and probabilities"
            );
            for (k, want) in want.iter().enumerate() {
                let got = net
                    .probabilities(&crops[k * size..][..size], &feats[k])
                    .unwrap();
                pairs += 1;
                for (a, b) in got.iter().zip(want) {
                    values += 1;
                    identical += (a.to_bits() == b.to_bits()) as usize;
                    let diff = (a - b).abs();
                    if diff > worst {
                        worst = diff;
                        worst_at = format!("{name} pair {k}");
                    }
                }
                if decisions(&got, horizontal) != decisions(want, horizontal) {
                    bad += 1;
                    println!("DECISION {key} {name} pair {k}: rust {got:?}, homr {want:?}");
                }
            }
        }
        println!(
            "{}: {pairs} pairs, {identical} of {values} probabilities bit-identical, largest difference {worst:e} ({worst_at})",
            if horizontal { "staff pieces" } else { "staff relations" }
        );
    }
    if bad > 0 {
        println!("{bad} decisions differ");
        std::process::exit(1);
    }
}
