//! Whole pages against homr: from the decoded image to the MusicXML, all in Rust (autocrop,
//! resize, CLAHE, tiles, masks, page analysis, system repair, staff images, the Rust encoder
//! and decoder, voices, MusicXML), except the segmentation network, whose class maps of the
//! tiles come from native homr (tools/dump_segnet.py), unless SEGNET=<segnet.onnx> is set: then
//! the Rust network segments the page (THREADS=<n> threads) and nothing but the decoder's
//! input comes from homr.
//! Compared with native homr's masks and with the MusicXML it wrote (tools/run_corpus.py); a page
//! homr fails on must fail here. Exit status 1 if a page differs.
//!
//! The page side is compared step by step with what tools/dump_canvases.py recorded of homr
//! (systems.json): the single staffs, the staff pieces model's pairs, features and
//! probabilities and the staffs it joins, the staff relation model's pairs and probabilities,
//! the systems it groups (staffs, grand staffs, certain), the systems after repair_systems,
//! and the region of the page each staff image is cut from. Staff grids are compared exactly;
//! the models' probabilities by the decisions homr takes from them (their largest difference is
//! reported). With CROPS=1 dumps, the models' inputs are compared too. A page whose staffs
//! differ only in y positions and angles, by less than 1e-9 px, and gives the same systems
//! counts as CLOSE, not identical: the libm crate's tan differs from the system's (numpy's) in
//! the last bit; build with `--features system-tan` to compare exactly.
//! PAGES_ONLY=1 stops there: no transformer and no MusicXML (the encoder, decoder and homr
//! output arguments are not read, pass -).
//!
//! The contrast-adjusted page (CLAHE) differs from native homr's in a few pixels, by one level:
//! native OpenCV fuses multiply-adds. The staff images are cut from that page, so for the pass or
//! fail the steps after it read homr's page; how many pixels our own CLAHE differs by, and by how
//! much, is reported (OWN_CLAHE=1 also runs the page with our own).
//!   check_pages <segnet dumps> <homr output dir> <staff image dumps> <encoder.onnx> <decoder.onnx>
//!     <staff_pieces.onnx> <staff_relations.onnx> [pages...]
//! (SAVE_DIR=<dir> keeps the MusicXML of pages which differ, our crops for the relation
//! models and our staff images which differ)
//!
//! The staff images the transformer reads are cut from the page by a warp which can differ from
//! native homr's in a few pixels (counted per page and in total); the encoder reads homr's own
//! staff images (tools/dump_canvases.py) for the pass or fail (OWN_CANVAS=1 reads ours).
use homr_rs::braces::MultiStaff;
use homr_rs::decoder::Decoder;
use homr_rs::encoder::Encoder;
use homr_rs::musicxml::generate_xml;
use homr_rs::page::{analyse_page_steps, PageMasks};
use homr_rs::preprocess::{
    autocrop, bgr_to_gray, clahe, masks, merge_tiles, postprocess, resize_image, tile_input,
    tile_origins, Bgr,
};
use homr_rs::relations::{Grouping, RelationModels};
use homr_rs::score::{parse_staffs_with, symbol_center, PageMapping};
use homr_rs::segnet::Segnet;
use homr_rs::staff::Staff;
use homr_rs::staff_image::{prepare_staff, staff_region, to_model_input};
use homr_rs::systems::repair_systems;
use homr_rs::tokens::{is_lower, Symbol, Vocab};
use homr_rs::warp::Gray;
use serde_json::Value;
use std::fs;
use std::path::Path;

/// The class maps of a page's tiles, spread over threads (THREADS, 8 by default).
fn segment_threads(net: &Segnet, page: &Gray) -> Vec<Vec<u8>> {
    let origins = tile_origins(page.h, page.w);
    let threads: usize = std::env::var("THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(8);
    let per = origins.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = origins
            .chunks(per)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(y, x)| net.classes(&tile_input(page, y, x)).unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    })
}

/// A mask against homr's. With the Rust segmentation (`noise` given) a few pixels may differ,
/// where two classes are almost tied and the sums round differently from onnxruntime's:
/// those are counted, and the page passes if its MusicXML is homr's.
fn differs(
    label: &str,
    ours: &[u8],
    theirs: &[u8],
    problems: &mut Vec<String>,
    noise: Option<&mut usize>,
) {
    if ours.len() != theirs.len() {
        problems.push(format!("{label}: {} vs {} bytes", ours.len(), theirs.len()));
    } else {
        let n = ours.iter().zip(theirs).filter(|(a, b)| a != b).count();
        match noise {
            Some(total) => {
                *total += n;
                // a few pixels are near-ties; more than 1 in 100,000 is a segmentation bug
                if n * 100_000 > ours.len() {
                    problems.push(format!("{label}: {n} of {} differ", ours.len()));
                }
            }
            None if n > 0 => problems.push(format!("{label}: {n} of {} differ", ours.len())),
            None => {}
        }
    }
}

/// A staff as homr's dump has it: grid points (x, ys, angle) and whether it is a grand staff.
type StaffShape = (Vec<(f64, Vec<f64>, f64)>, bool);

fn staff_shape(s: &Staff, grand: bool) -> StaffShape {
    (
        s.grid.iter().map(|p| (p.x, p.y.clone(), p.angle)).collect(),
        grand,
    )
}

fn staff_json(v: &Value) -> StaffShape {
    let grid = v["grid"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p[0].as_f64().unwrap(),
                p[1].as_array()
                    .unwrap()
                    .iter()
                    .map(|y| y.as_f64().unwrap())
                    .collect(),
                p[2].as_f64().unwrap(),
            )
        })
        .collect();
    (grid, v["grand"].as_bool().unwrap())
}

/// Staffs which differ only in their y positions and angles, by less than this many pixels,
/// count as close: np.tan is the system's, geom::tan the libm crate's (without the
/// `system-tan` feature), one bit apart for some angles, ~1e-13 px on a staff.
const CLOSE: f64 = 1e-9;

/// How far apart two lists of staffs are: the largest difference of a y position or angle, if
/// they have the same points at the same x and the same grand staffs; None otherwise.
fn distance(got: &[StaffShape], want: &[StaffShape]) -> Option<f64> {
    if got.len() != want.len() {
        return None;
    }
    let mut worst = 0f64;
    for (g, w) in got.iter().zip(want) {
        if g.1 != w.1 || g.0.len() != w.0.len() {
            return None;
        }
        for (a, b) in g.0.iter().zip(&w.0) {
            if a.0 != b.0 || a.1.len() != b.1.len() {
                return None;
            }
            for (y, z) in a.1.iter().zip(&b.1) {
                worst = worst.max((y - z).abs());
            }
            worst = worst.max((a.2 - b.2).abs());
        }
    }
    Some(worst)
}

/// Compares staffs: exact, or close (noted in `near`), else a problem.
fn compare_staffs(
    label: &str,
    got: &[StaffShape],
    want: &[StaffShape],
    problems: &mut Vec<String>,
    near: &mut f64,
) -> bool {
    match distance(got, want) {
        Some(0.0) => true,
        Some(d) if d < CLOSE => {
            *near = near.max(d);
            true
        }
        _ => {
            problems.push(format!(
                "{label} differ ({} here, {} in homr{})",
                got.len(),
                want.len(),
                first_difference(got, want)
            ));
            false
        }
    }
}

fn compare_systems(
    label: &str,
    got: &[SystemShape],
    want: &[SystemShape],
    problems: &mut Vec<String>,
    near: &mut f64,
) {
    let flat = |s: &[SystemShape]| s.iter().flat_map(|x| x.0.clone()).collect::<Vec<_>>();
    if layout(got) != layout(want) {
        problems.push(format!(
            "{label}: {} here, {} in homr",
            layout(got),
            layout(want)
        ));
    } else {
        compare_staffs(label, &flat(got), &flat(want), problems, near);
    }
}

/// Where two lists of staffs first differ: ", staff k: ..." (empty if they have different lengths).
fn first_difference(got: &[StaffShape], want: &[StaffShape]) -> String {
    if got.len() != want.len() {
        return String::new();
    }
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        if g == w {
            continue;
        }
        if g.0.len() != w.0.len() {
            return format!(
                ", staff {k}: {} points from x {} here, {} from x {} in homr",
                g.0.len(),
                g.0.first().map_or(f64::NAN, |p| p.0),
                w.0.len(),
                w.0.first().map_or(f64::NAN, |p| p.0)
            );
        }
        for (a, b) in g.0.iter().zip(&w.0) {
            if a != b {
                return format!(", staff {k}: {a:?} here, {b:?} in homr");
            }
        }
        return format!(", staff {k}: grand {} here", g.1);
    }
    String::new()
}

fn staffs_json(v: &Value) -> Vec<StaffShape> {
    v.as_array().unwrap().iter().map(staff_json).collect()
}

type SystemShape = (Vec<StaffShape>, bool);

fn systems_json(v: &Value) -> Vec<SystemShape> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| (staffs_json(&m["staffs"]), m["certain"].as_bool().unwrap()))
        .collect()
}

fn systems_shape(multi: &[MultiStaff]) -> Vec<SystemShape> {
    multi
        .iter()
        .map(|m| {
            (
                m.staffs
                    .iter()
                    .zip(&m.grand)
                    .map(|(s, &g)| staff_shape(s, g))
                    .collect(),
                m.certain,
            )
        })
        .collect()
}

/// staffs per system, G for a grand staff, * for certain: "[S S G]* [G]"
fn layout(systems: &[SystemShape]) -> String {
    systems
        .iter()
        .map(|(s, c)| {
            let inner: Vec<&str> = s.iter().map(|x| if x.1 { "G" } else { "S" }).collect();
            format!("[{}]{}", inner.join(" "), if *c { "*" } else { "" })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn pairs_json(v: &Value) -> Vec<(usize, usize)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p[0].as_u64().unwrap() as usize,
                p[1].as_u64().unwrap() as usize,
            )
        })
        .collect()
}

fn rows_f32(v: &Value) -> Vec<Vec<f32>> {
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

/// The decisions homr takes from a pair's probabilities: pieces of one staff (horizontal), or
/// not separate, grand staff candidate, not sure (vertical).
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

/// Totals over all pages.
#[derive(Default)]
struct Totals {
    probabilities: usize,
    identical_probabilities: usize,
    worst_probability: f32,
    crop_values: usize,
    crop_values_differ: usize,
    canvas_pixels: usize,
    canvas_pixels_differ: usize,
    canvas_max: u8,
    canvases_differ: usize,
    staffs_read: usize,
}

/// The page side against homr's record (systems.json): adds the problems found. Gives how far
/// apart close staffs are (0 if they are identical).
fn compare_steps(
    rec: &Value,
    dir: &Path,
    single: &[Staff],
    g: &Grouping,
    repaired: &[MultiStaff],
    problems: &mut Vec<String>,
    totals: &mut Totals,
) -> f64 {
    let want_single = staffs_json(&rec["single"]);
    let got_single: Vec<StaffShape> = single.iter().map(|s| staff_shape(s, false)).collect();
    let mut near = 0f64;
    if !compare_staffs(
        "single staffs",
        &got_single,
        &want_single,
        problems,
        &mut near,
    ) {
        return near;
    }
    for (key, horizontal) in [("horizontal", true), ("vertical", false)] {
        let part = &rec[key];
        let want_pairs = if part.is_null() {
            vec![]
        } else {
            pairs_json(&part["pairs"])
        };
        let (pairs, crops, probabilities) = if horizontal {
            (
                &g.horizontal.pairs,
                &g.horizontal.crops,
                &g.horizontal.probabilities,
            )
        } else {
            (
                &g.vertical.pairs,
                &g.vertical.crops,
                &g.vertical.probabilities,
            )
        };
        if &want_pairs != pairs {
            problems.push(format!(
                "{key} pairs: {pairs:?} here, {want_pairs:?} in homr"
            ));
            return near;
        }
        if want_pairs.is_empty() {
            continue;
        }
        if horizontal {
            let want_features = rows_f32(&part["features"]);
            // close staffs give features a float32 step or so apart
            if want_features != g.horizontal.features && near == 0.0 {
                problems.push(format!(
                    "features: {:?} here, {want_features:?} in homr",
                    g.horizontal.features
                ));
            }
        }
        let crop_file = dir.join(format!("crops-{}.bin", if horizontal { "h" } else { "v" }));
        if let Ok(bytes) = fs::read(&crop_file) {
            let theirs: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let ours: Vec<f32> = crops.iter().flatten().copied().collect();
            if let Some(save) = std::env::var_os("SAVE_DIR") {
                // our crops beside homr's, as float32
                let out = Path::new(&save).join(dir.file_name().unwrap());
                fs::create_dir_all(&out).unwrap();
                let bytes: Vec<u8> = ours.iter().flat_map(|v| v.to_le_bytes()).collect();
                fs::write(out.join(crop_file.file_name().unwrap()), bytes).unwrap();
            }
            if ours.len() != theirs.len() {
                problems.push(format!(
                    "{key} crops: {} values, homr {}",
                    ours.len(),
                    theirs.len()
                ));
            } else {
                let n = ours
                    .iter()
                    .zip(&theirs)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                totals.crop_values += ours.len();
                totals.crop_values_differ += n;
                if n > 0 && near == 0.0 {
                    let worst = ours
                        .iter()
                        .zip(&theirs)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    problems.push(format!(
                        "{key} crops: {n} of {} values differ, by up to {worst:e}",
                        ours.len()
                    ));
                }
            }
        }
        let want = rows_f32(&part["probabilities"]);
        for (k, (a, b)) in probabilities.iter().zip(&want).enumerate() {
            for (x, y) in a.iter().zip(b) {
                totals.probabilities += 1;
                totals.identical_probabilities += (x.to_bits() == y.to_bits()) as usize;
                totals.worst_probability = totals.worst_probability.max((x - y).abs());
            }
            if decisions(a, horizontal) != decisions(b, horizontal) {
                problems.push(format!(
                    "{key} pair {k}: probabilities {a:?} here, {b:?} in homr"
                ));
            }
        }
    }
    if rec["joined"].is_null() {
        return near;
    }
    let want_joined = staffs_json(&rec["joined"]);
    let got_joined: Vec<StaffShape> = g.joined.iter().map(|s| staff_shape(s, false)).collect();
    if !compare_staffs(
        "joined staffs",
        &got_joined,
        &want_joined,
        problems,
        &mut near,
    ) {
        return near;
    }
    if rec["grouped"].is_null() {
        return near;
    }
    let want = systems_json(&rec["grouped"]);
    compare_systems(
        "systems",
        &systems_shape(&g.systems),
        &want,
        problems,
        &mut near,
    );
    if !rec["repaired"].is_null() {
        let want = systems_json(&rec["repaired"]);
        compare_systems(
            "repaired systems",
            &systems_shape(repaired),
            &want,
            problems,
            &mut near,
        );
    }
    near
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (seg, refs) = (Path::new(&args[1]), Path::new(&args[2]));
    let canvases = Path::new(&args[3]);
    let pages_only = std::env::var_os("PAGES_ONLY").is_some();
    let transformer = (!pages_only).then(|| {
        (
            Encoder::from_onnx(&fs::read(&args[4]).unwrap()).unwrap(),
            Decoder::from_onnx(&fs::read(&args[5]).unwrap()).unwrap(),
        )
    });
    let models =
        RelationModels::from_onnx(&fs::read(&args[6]).unwrap(), &fs::read(&args[7]).unwrap())
            .unwrap();
    let vocab = Vocab::default();
    // SEGNET=<segnet.onnx>: segment in Rust too, instead of reading homr's class maps
    let segnet =
        std::env::var_os("SEGNET").map(|path| Segnet::from_onnx(&fs::read(path).unwrap()).unwrap());
    let mut names: Vec<String> = if args.len() > 8 {
        args[8..].to_vec()
    } else {
        fs::read_dir(seg)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect()
    };
    names.sort();
    let (mut same, mut same_err, mut diff, mut skipped, mut close) = (0, 0, 0, 0, 0);
    let mut mask_noise = 0usize;
    let mut totals = Totals::default();
    for name in names {
        let d = seg.join(&name);
        let rec_path = canvases.join(&name).join("systems.json");
        let ref_path = refs.join(format!("{name}.json"));
        if !d.join("segnet.json").exists() || (!pages_only && !ref_path.exists()) {
            skipped += 1;
            continue;
        }
        let rec: Option<Value> = fs::read_to_string(&rec_path)
            .ok()
            .map(|s| serde_json::from_str(&s).unwrap());
        if pages_only && rec.is_none() {
            skipped += 1;
            continue;
        }
        let meta: Value =
            serde_json::from_str(&fs::read_to_string(d.join("segnet.json")).unwrap()).unwrap();
        let shape: Vec<usize> = meta["image_shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let image = Bgr {
            h: shape[0],
            w: shape[1],
            data: fs::read(d.join("image.bin")).unwrap(),
        };
        let homr: Option<Value> = (!pages_only)
            .then(|| serde_json::from_str(&fs::read_to_string(&ref_path).unwrap()).unwrap());
        let want_xml = if pages_only {
            None
        } else {
            fs::read_to_string(refs.join(format!("{name}.musicxml"))).ok()
        };

        let mut problems: Vec<String> = Vec::new();
        let (cropped, crop) = autocrop(&image);
        let pre = bgr_to_gray(&resize_image(&cropped));
        let mut gray = clahe(&pre);
        let (h, w) = (gray.h, gray.w);
        let n = meta["tiles"].as_u64().unwrap() as usize;
        if tile_origins(h, w).len() != n {
            problems.push(format!("{} tiles, homr {n}", tile_origins(h, w).len()));
        }
        let tiles = fs::read(d.join("tiles.bin")).unwrap();
        if tiles.len() != n * 320 * 320 {
            diff += 1;
            println!(
                "DIFF {name}: tiles.bin holds {} bytes, {n} tiles need {}",
                tiles.len(),
                n * 320 * 320
            );
            continue;
        }
        let classes: Vec<Vec<u8>> = match &segnet {
            Some(net) => segment_threads(net, &gray),
            None => tiles
                .as_chunks::<{ 320 * 320 }>()
                .0
                .iter()
                .map(|c| c.to_vec())
                .collect(),
        };
        let m = postprocess(masks(&merge_tiles(&classes, h, w), h, w), &mut gray);
        for (label, ours) in [
            ("staff", &m.staff),
            ("symbols", &m.symbols),
            ("notehead", &m.notehead),
            ("clefs_keys", &m.clefs_keys),
            ("stems_rest", &m.stems_rest),
        ] {
            differs(
                label,
                ours,
                &fs::read(d.join(format!("final_{label}.bin"))).unwrap(),
                &mut problems,
                segnet.is_some().then_some(&mut mask_noise),
            );
        }
        // our CLAHE against homr's (native, fused multiply-adds): how many pixels, by how much
        let homr_page = fs::read(d.join("final_preprocessed.bin")).unwrap();
        if homr_page.len() != gray.data.len() {
            diff += 1;
            println!(
                "DIFF {name}: preprocessed: {} vs {} bytes",
                gray.data.len(),
                homr_page.len()
            );
            continue;
        }
        let off: Vec<u8> = gray
            .data
            .iter()
            .zip(&homr_page)
            .map(|(a, b)| a.abs_diff(*b))
            .filter(|d| *d > 0)
            .collect();
        let clahe_note = format!(
            "our CLAHE differs in {} pixels, by at most {}",
            off.len(),
            off.iter().max().unwrap_or(&0)
        );
        if off.iter().any(|d| *d > 1) {
            problems.push(format!("preprocessed: {clahe_note}"));
        }
        if std::env::var_os("OWN_CLAHE").is_none() {
            gray.data = homr_page;
        }
        let pm = PageMasks {
            h,
            w,
            preprocessed: &gray.data,
            notehead: &m.notehead,
            symbols: &m.symbols,
            staff: &m.staff,
            clefs_keys: &m.clefs_keys,
            stem_rests: &m.stems_rest,
        };
        let mapping = PageMapping {
            cropped: (cropped.h, cropped.w),
            preprocessed: (h, w),
            crop: (crop.0 as f64, crop.1 as f64),
        };
        // the page side: homr's process_image up to parse_staffs, then the staffs read
        let steps = analyse_page_steps(&pm, &models);
        let repaired = steps
            .as_ref()
            .map_err(|e| e.clone())
            .and_then(|(_, g)| repair_systems(g.systems.clone()));
        let homr_failed_before_reading = rec
            .as_ref()
            .is_some_and(|r| r["repaired"].is_null() && !r["error"].is_null());
        let mut near = 0f64;
        match (&rec, &steps, &repaired) {
            (Some(r), Ok((single, g)), Ok(rep)) if !homr_failed_before_reading => {
                near = compare_steps(
                    r,
                    &canvases.join(&name),
                    single,
                    g,
                    rep,
                    &mut problems,
                    &mut totals,
                )
            }
            (Some(r), Ok((single, g)), _) if !r["single"].is_null() => {
                // homr stopped on the way: the steps it took must agree, then we must stop too
                near = compare_steps(
                    r,
                    &canvases.join(&name),
                    single,
                    g,
                    &[],
                    &mut problems,
                    &mut totals,
                );
                if repaired.is_ok() {
                    problems.push(format!("homr stopped ({}), the Rust did not", r["error"]));
                }
            }
            (Some(r), Err(e), _) if r["single"].is_null() || r["repaired"].is_null() => {
                if r["error"].is_null() {
                    problems.push(format!("the Rust failed ({e}), homr did not"));
                }
            }
            (Some(r), _, Err(e)) => {
                problems.push(format!("the Rust failed ({e}), homr: {}", r["error"]))
            }
            (Some(r), Ok(_), Ok(_)) => {
                problems.push(format!("homr stopped ({}), the Rust did not", r["error"]))
            }
            _ => {}
        }
        let want_regions: Vec<Vec<i64>> = rec
            .as_ref()
            .and_then(|r| r["regions"].as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect()
            })
            .collect();
        let (mut read, mut regions_differ, mut page_pixels, mut page_max) = (0, 0, 0usize, 0u8);
        let mut first_region = String::new();
        let image: &Gray = &gray;
        let got: Result<String, String> = repaired.and_then(|multi| {
            if multi.is_empty() {
                return Err("No staffs found".into());
            }
            let voices = parse_staffs_with(multi, &mut |_, staff, grand, regions| {
                let region = staff_region(staff, regions);
                if let Some(r) = want_regions.get(read).filter(|r| r.as_slice() != region) {
                    if regions_differ == 0 {
                        first_region = format!(", staff {read}: {region:?} here, {r:?} in homr");
                    }
                    regions_differ += 1;
                }
                read += 1;
                let prepared = prepare_staff(staff, image, regions)?;
                // homr's staff image for this staff, if dumped: ours is compared with it
                let theirs = fs::read(
                    canvases
                        .join(&name)
                        .join(format!("canvas-{}.bin", read - 1)),
                )
                .ok();
                let canvas = &prepared.canvas;
                let mut used = Gray {
                    w: canvas.w,
                    h: canvas.h,
                    data: canvas.data.clone(),
                };
                if let Some(theirs) = theirs.filter(|t| t.len() == canvas.data.len()) {
                    let mut n = 0;
                    for (a, b) in canvas.data.iter().zip(&theirs) {
                        n += (a != b) as usize;
                        page_max = page_max.max(a.abs_diff(*b));
                    }
                    page_pixels += n;
                    totals.canvases_differ += (n > 0) as usize;
                    if let Some(save) = std::env::var_os("SAVE_DIR").filter(|_| n > 0) {
                        // our staff image, where it differs from homr's
                        let out = Path::new(&save).join(&name);
                        fs::create_dir_all(&out).unwrap();
                        fs::write(out.join(format!("canvas-{}.bin", read - 1)), &canvas.data)
                            .unwrap();
                    }
                    totals.canvas_pixels += theirs.len();
                    if std::env::var_os("OWN_CANVAS").is_none() {
                        used.data = theirs;
                    }
                }
                let Some((encoder, decoder)) = &transformer else {
                    return Ok(vec![]);
                };
                let context = encoder.encode(&to_model_input(&used))?;
                let steps = decoder.generate(&context)?;
                let mut result: Vec<Symbol> =
                    steps.iter().filter_map(|s| s.symbol(&vocab)).collect();
                if !grand {
                    result.retain(|s| !is_lower(&s.position));
                }
                for s in &mut result {
                    if let Some(c) = symbol_center(s) {
                        s.image_coordinates = Some(mapping.apply(prepared.mapping.to_page(c)));
                    }
                }
                Ok(result)
            })?;
            if pages_only {
                return Ok(String::new());
            }
            generate_xml(&voices, "")
        });
        totals.staffs_read += read;
        totals.canvas_pixels_differ += page_pixels;
        totals.canvas_max = totals.canvas_max.max(page_max);
        if rec.is_some() && read != want_regions.len() {
            problems.push(format!("{read} staffs read, homr {}", want_regions.len()));
        } else if regions_differ > 0 {
            problems.push(format!(
                "{regions_differ} staff regions differ{first_region}"
            ));
        }
        if !pages_only {
            match (&want_xml, &got) {
                (Some(want), Ok(xml)) if xml == want => {}
                (Some(want), Ok(xml)) => {
                    let at = xml
                        .bytes()
                        .zip(want.bytes())
                        .position(|(a, b)| a != b)
                        .unwrap_or(xml.len().min(want.len()));
                    problems.push(format!(
                        "MusicXML differs from byte {at} (rust {} bytes, homr {})",
                        xml.len(),
                        want.len()
                    ));
                    if let Some(dir) = std::env::var_os("SAVE_DIR") {
                        fs::create_dir_all(&dir).unwrap();
                        fs::write(Path::new(&dir).join(format!("{name}.rust.musicxml")), xml)
                            .unwrap();
                    }
                }
                (Some(_), Err(e)) => problems.push(format!("the Rust failed ({e}), homr read it")),
                (None, Ok(_)) => problems.push(format!(
                    "homr failed ({}), the Rust read it",
                    homr.as_ref().unwrap()["error"]
                )),
                (None, Err(_)) => {}
            }
        } else if let Some(r) = &rec {
            // homr's error while it read the staffs (its staff images), if any
            match (&got, r["error"].is_null()) {
                (Ok(_), false) => {
                    problems.push(format!("homr failed ({}), the Rust did not", r["error"]))
                }
                (Err(e), true) if !r["repaired"].is_null() => {
                    problems.push(format!("the Rust failed ({e}), homr did not"))
                }
                _ => {}
            }
        }
        let homr_failed = if pages_only {
            rec.as_ref().is_some_and(|r| !r["error"].is_null())
        } else {
            want_xml.is_none()
        };
        let canvas_note =
            format!("staff images: {page_pixels} pixels differ, by at most {page_max}");
        if problems.is_empty() && near > 0.0 {
            close += 1;
            println!(
                "CLOSE {name}: staffs up to {near:e} px apart, the same systems ({clahe_note}; {canvas_note})"
            );
        } else if problems.is_empty() {
            if homr_failed {
                same_err += 1;
            } else {
                same += 1;
            }
            println!("SAME {name} ({clahe_note}; {canvas_note})");
        } else {
            diff += 1;
            println!("DIFF {name}: {} ({canvas_note})", problems.join("; "));
        }
    }
    println!(
        "{same} pages identical, {close} close, {same_err} both fail, {diff} different, {skipped} skipped; {} staffs read",
        totals.staffs_read
    );
    if segnet.is_some() {
        println!("the Rust segmentation's masks differ from homr's in {mask_noise} pixels");
    }
    println!(
        "staff relation models: {} of {} probabilities bit-identical, largest difference {:e}",
        totals.identical_probabilities, totals.probabilities, totals.worst_probability
    );
    if totals.crop_values > 0 {
        println!(
            "the models' crops: {} of {} values differ",
            totals.crop_values_differ, totals.crop_values
        );
    }
    println!(
        "our staff images differ from homr's in {} of {} pixels ({} of {} staff images), by at most {} grey levels",
        totals.canvas_pixels_differ,
        totals.canvas_pixels,
        totals.canvases_differ,
        totals.staffs_read,
        totals.canvas_max
    );
    if diff > 0 {
        std::process::exit(1);
    }
}
