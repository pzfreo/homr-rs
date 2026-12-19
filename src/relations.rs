//! homr's staff_relations.py (homr 1.0): how neighboring staffs relate. Two small CNNs
//! (relnet.rs) look at crops of the page which follow the staff lines: one joins staffs in a
//! row which are pieces of one staff, the other decides for two staffs one above the other
//! whether they are separate systems, in the same system or a grand staff. The staffs are then
//! grouped into systems (MultiStaffs), which homr 1.0 does only this way.
//!
//! numpy and OpenCV are followed step by step: np.interp (fused multiply-add, as native
//! arm64 numpy), np.linspace, cv2.resize INTER_AREA and cv2.remap (warp.rs). np.polyfit, used
//! for the features of the staff pieces model only, is a least-squares fit computed here
//! in another way than LAPACK, which can differ in the last bits.

use crate::braces::{median, merge_staffs, unit_size, MultiStaff};
use crate::relnet::RelationNet;
use crate::staff::{Staff, StaffPoint};
use crate::warp::{remap_linear, resize_area, Gray, Plane};

pub const SEPARATE: usize = 0;
pub const GRAND_STAFF: usize = 2;
pub const SAME_STAFF: usize = 1;
/// Probability above which the model is sure that two staffs are in the same system
const CERTAIN_PROBABILITY: f64 = 0.9;

/// Resolution of the crops in pixels per unit size (distance of two staff lines)
const PIXELS_PER_UNIT: f64 = 4.0;
/// Units left of the staffs and of the start of the staffs in the crop
const MARGIN_UNITS: f64 = 10.0;
const START_UNITS: usize = 14;
/// Rows of the crop: 3 units above, upper staff, gap, lower staff, 3 units below
const STAFF_ROWS: usize = 16;
const OUTER_ROWS: usize = 12;
const GAP_ROWS: usize = 40;
const CROP_HEIGHT: usize = 2 * (OUTER_ROWS + STAFF_ROWS) + GAP_ROWS;
const CROP_WIDTH: usize = (MARGIN_UNITS as usize + START_UNITS) * PIXELS_PER_UNIT as usize;
const CHANNELS: usize = 5;
/// The crop the staff relation model reads (channels, height, width)
pub const RELATIONS_INPUT: (usize, usize, usize) = (CHANNELS, CROP_HEIGHT, CROP_WIDTH);

/// Columns of the end of the left staff, of the gap and of the start of the right staff
const END_UNITS: f64 = 16.0;
const HORIZONTAL_END_WIDTH: usize = END_UNITS as usize * PIXELS_PER_UNIT as usize;
const HORIZONTAL_GAP_WIDTH: usize = 64;
const HORIZONTAL_CROP_WIDTH: usize = 2 * HORIZONTAL_END_WIDTH + HORIZONTAL_GAP_WIDTH;
const HORIZONTAL_CROP_HEIGHT: usize = 2 * OUTER_ROWS + STAFF_ROWS;
/// The crop the staff pieces model reads (channels, height, width)
pub const PIECES_INPUT: (usize, usize, usize) =
    (CHANNELS, HORIZONTAL_CROP_HEIGHT, HORIZONTAL_CROP_WIDTH);

/// The two models: staff pieces (staff_pieces_h1) and staff relations (staff_relations_pdmx2).
pub struct RelationModels {
    pub pieces: RelationNet,
    pub relations: RelationNet,
}

impl RelationModels {
    pub fn from_onnx(pieces: &[u8], relations: &[u8]) -> Result<RelationModels, String> {
        let pieces = RelationNet::from_onnx(pieces, PIECES_INPUT)?;
        let relations = RelationNet::from_onnx(relations, RELATIONS_INPUT)?;
        if pieces.classes != 2
            || pieces.features != 5
            || relations.classes != 3
            || relations.features != 0
        {
            return Err("staff relation models: not the staff pieces (2 classes, 5 features) and staff relations (3 classes) models".into());
        }
        Ok(RelationModels { pieces, relations })
    }
}

/// What the page analysis reads: the contrast-adjusted page and the segmentation masks
/// (0 or 1), all h x w.
pub struct PageLayers<'a> {
    pub h: usize,
    pub w: usize,
    pub preprocessed: &'a [u8],
    pub staff: &'a [u8],
    pub symbols: &'a [u8],
    pub stems_rest: &'a [u8],
    pub clefs_keys: &'a [u8],
}

/// numpy's binary_search_with_guess: the last j with xp[j] <= key as numpy finds it (-1 below
/// xp[0], len above xp[len - 1]), starting from the previous answer. A staff's points can be
/// out of order in x (a joined staff), and then where it looks first decides.
fn search_with_guess(key: f64, arr: &[f64], guess: isize) -> isize {
    const LIKELY_IN_CACHE_SIZE: isize = 8;
    let len = arr.len() as isize;
    let at = |i: isize| arr[i as usize];
    let (mut imin, mut imax) = (0isize, len);
    if key > at(len - 1) {
        return len;
    } else if key < at(0) {
        return -1;
    }
    if len <= 4 {
        let mut i = 1;
        while i < len && key >= at(i) {
            i += 1;
        }
        return i - 1;
    }
    let guess = guess.min(len - 3).max(1);
    if key < at(guess) {
        if key < at(guess - 1) {
            imax = guess - 1;
            if guess > LIKELY_IN_CACHE_SIZE && key >= at(guess - LIKELY_IN_CACHE_SIZE) {
                imin = guess - LIKELY_IN_CACHE_SIZE;
            }
        } else {
            return guess - 1;
        }
    } else if key < at(guess + 1) {
        return guess;
    } else if key < at(guess + 2) {
        return guess + 1;
    } else {
        imin = guess + 2;
        if guess < len - LIKELY_IN_CACHE_SIZE - 1 && key < at(guess + LIKELY_IN_CACHE_SIZE) {
            imax = guess + LIKELY_IN_CACHE_SIZE;
        }
    }
    while imin < imax {
        let imid = imin + ((imax - imin) >> 1);
        if key >= at(imid) {
            imin = imid + 1;
        } else {
            imax = imid;
        }
    }
    imin - 1
}

/// np.interp(x, xp, fp) as native numpy computes it (arr_interp): numpy's search, carrying its
/// guess from one x to the next, and slope * (x - xp[j]) + fp[j], fused.
fn interp_all(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let (left, right) = (fp[0], fp[n - 1]);
    if n == 1 {
        return x
            .iter()
            .map(|&v| {
                if v < xp[0] {
                    left
                } else if v > xp[0] {
                    right
                } else {
                    fp[0]
                }
            })
            .collect();
    }
    let mut j: isize = 0;
    x.iter()
        .map(|&v| {
            if v.is_nan() {
                return v;
            }
            j = search_with_guess(v, xp, j);
            if j == -1 {
                return left;
            }
            if j == n as isize {
                return right;
            }
            let k = j as usize;
            if k == n - 1 || xp[k] == v {
                return fp[k];
            }
            let slope = (fp[k + 1] - fp[k]) / (xp[k + 1] - xp[k]);
            let mut r = slope.mul_add(v - xp[k], fp[k]);
            if r.is_nan() {
                // if we get nan in one direction, try the other
                r = slope.mul_add(v - xp[k + 1], fp[k + 1]);
                if r.is_nan() && fp[k] == fp[k + 1] {
                    r = fp[k];
                }
            }
            r
        })
        .collect()
}

fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    interp_all(&[x], xp, fp)[0]
}

/// np.linspace(start, stop, num)
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num)
        .map(|i| {
            let i = i as f64;
            if step == 0.0 {
                i / div * delta + start
            } else {
                i * step + start
            }
        })
        .collect();
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// _line_at: the y of a staff line at each x, constant beyond the ends of the staff.
/// `line` counts from the top; usize::MAX is the last line.
fn line_at(staff: &Staff, line: usize, x: &[f64]) -> Vec<f64> {
    let xs: Vec<f64> = staff.grid.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = staff
        .grid
        .iter()
        .map(|p| {
            if line == usize::MAX {
                p.y[p.y.len() - 1]
            } else {
                p.y[line]
            }
        })
        .collect();
    interp_all(x, &xs, &ys)
}

const LAST: usize = usize::MAX;

/// page_channels: the page (inverted) and the segmentation as five channels in [0, 1], scaled
/// down to PIXELS_PER_UNIT. Returns the channels and the scale.
fn page_channels(page: &PageLayers, unit_size: f64) -> (Vec<Plane>, f64) {
    let scale = (PIXELS_PER_UNIT / unit_size).min(1.0);
    let size = |n: usize| ((n as f64 * scale).round_ties_even() as usize).max(1);
    let (sw, sh) = (size(page.w), size(page.h));
    let inverted: Vec<u8> = page.preprocessed.iter().map(|&v| 255 - v).collect();
    let mask = |m: &[u8]| -> Vec<u8> { m.iter().map(|&v| v.wrapping_mul(255)).collect() };
    let layers = [
        inverted,
        mask(page.staff),
        mask(page.symbols),
        mask(page.stems_rest),
        mask(page.clefs_keys),
    ];
    let planes = layers
        .into_iter()
        .map(|data| {
            let g = resize_area(
                &Gray {
                    w: page.w,
                    h: page.h,
                    data,
                },
                sw,
                sh,
            );
            Plane {
                w: sw,
                h: sh,
                data: g.data.iter().map(|&v| v as f32 / 255.0).collect(),
            }
        })
        .collect();
    (planes, scale)
}

/// _remap of every channel: the crop (channels x rows x columns) at the page positions (rows *
/// columns, in page coordinates) times scale.
fn remap_crop(page: &[Plane], scale: f64, xs: &[f64], rows: &[Vec<f64>]) -> Vec<f32> {
    let map_x: Vec<f32> = rows
        .iter()
        .flat_map(|_| xs.iter().map(|&x| (x * scale) as f32))
        .collect();
    let map_y: Vec<f32> = rows
        .iter()
        .flat_map(|r| r.iter().map(|&y| (y * scale) as f32))
        .collect();
    page.iter()
        .flat_map(|p| remap_linear(p, &map_x, &map_y))
        .collect()
}

/// The rows between anchors (row index -> y at each column), interpolated linearly.
fn rows_between(anchor_rows: &[usize], anchor_ys: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut rows = Vec::new();
    for i in 0..anchor_rows.len() - 1 {
        let (start, end) = (anchor_rows[i], anchor_rows[i + 1]);
        for r in start..end {
            let share = (r - start) as f64 / (end - start) as f64;
            rows.push(
                anchor_ys[i]
                    .iter()
                    .zip(&anchor_ys[i + 1])
                    .map(|(a, b)| a + share * (b - a))
                    .collect(),
            );
        }
    }
    rows
}

fn cumsum(v: &[usize]) -> Vec<usize> {
    v.iter()
        .scan(0, |s, &x| {
            *s += x;
            Some(*s)
        })
        .collect()
}

/// pair_crop: the left margin and the start of two vertically neighboring staffs.
fn pair_crop(page: &[Plane], scale: f64, upper: &Staff, lower: &Staff) -> Vec<f32> {
    let unit = (unit_size(upper) + unit_size(lower)) / 2.0;
    let left = upper.min_x.min(lower.min_x);
    let x: Vec<f64> = (0..CROP_WIDTH)
        .map(|i| left + (i as f64 / PIXELS_PER_UNIT - MARGIN_UNITS) * unit)
        .collect();
    let (upper_top, upper_bottom) = (line_at(upper, 0, &x), line_at(upper, LAST, &x));
    let (lower_top, lower_bottom) = (line_at(lower, 0, &x), line_at(lower, LAST, &x));
    let three = 3.0 * unit;
    let anchor_ys = vec![
        upper_top.iter().map(|y| y - three).collect(),
        upper_top,
        upper_bottom,
        lower_top,
        lower_bottom.clone(),
        lower_bottom.iter().map(|y| y + three).collect(),
    ];
    let anchor_rows = cumsum(&[0, OUTER_ROWS, STAFF_ROWS, GAP_ROWS, STAFF_ROWS, OUTER_ROWS]);
    let rows = rows_between(&anchor_rows, &anchor_ys);
    remap_crop(page, scale, &x, &rows)
}

fn overlaps_horizontally(upper: &Staff, lower: &Staff) -> bool {
    let overlap = upper.max_x.min(lower.max_x) - upper.min_x.max(lower.min_x);
    overlap > 0.3 * (upper.max_x - upper.min_x).min(lower.max_x - lower.min_x)
}

/// vertical_pairs: each staff with the next staff below it, among those which overlap
/// horizontally.
pub fn vertical_pairs(staffs: &[Staff]) -> Vec<(usize, usize)> {
    let mut order: Vec<usize> = (0..staffs.len()).collect();
    order.sort_by(|&a, &b| staffs[a].min_y.partial_cmp(&staffs[b].min_y).unwrap());
    let mut pairs = Vec::new();
    for (position, &i) in order.iter().enumerate() {
        let mut best: Option<usize> = None;
        for &j in &order[position + 1..] {
            // the first of the nearest, as Python's min
            if overlaps_horizontally(&staffs[i], &staffs[j])
                && staffs[j].min_y > staffs[i].min_y
                && best.is_none_or(|b| staffs[j].min_y < staffs[b].min_y)
            {
                best = Some(j);
            }
        }
        if let Some(j) = best {
            pairs.push((i, j));
        }
    }
    pairs
}

fn median_unit(staffs: &[Staff]) -> f64 {
    median(staffs.iter().map(unit_size).collect())
}

/// What the staff relation model was given and gave, per vertical pair.
pub struct VerticalPairs {
    pub pairs: Vec<(usize, usize)>,
    pub crops: Vec<Vec<f32>>,
    pub probabilities: Vec<Vec<f32>>,
}

/// page_inputs and the model: the vertical pairs of a page with their crops and probabilities.
pub fn vertical_relations(
    page: &PageLayers,
    staffs: &[Staff],
    model: &RelationNet,
) -> Result<VerticalPairs, String> {
    let pairs = vertical_pairs(staffs);
    if pairs.is_empty() {
        return Ok(VerticalPairs {
            pairs,
            crops: vec![],
            probabilities: vec![],
        });
    }
    let (channels, scale) = page_channels(page, median_unit(staffs));
    let crops: Vec<Vec<f32>> = pairs
        .iter()
        .map(|&(i, j)| pair_crop(&channels, scale, &staffs[i], &staffs[j]))
        .collect();
    let probabilities = crops
        .iter()
        .map(|c| model.probabilities(c, &[]))
        .collect::<Result<_, _>>()?;
    Ok(VerticalPairs {
        pairs,
        crops,
        probabilities,
    })
}

/// _select_grand_staffs: indices of the pairs which form grand staffs, each staff in at most one.
fn select_grand_staffs(pairs: &[(usize, usize)], probabilities: &[Vec<f32>]) -> Vec<usize> {
    let mut candidates: Vec<usize> = (0..pairs.len())
        .filter(|&k| {
            let p = &probabilities[k];
            let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            p[GRAND_STAFF] == max && p[SEPARATE] < 0.5
        })
        .collect();
    // sorted(key=-p[GRAND_STAFF]): stable
    candidates.sort_by(|&a, &b| {
        probabilities[b][GRAND_STAFF]
            .partial_cmp(&probabilities[a][GRAND_STAFF])
            .unwrap()
    });
    let mut used: Vec<usize> = Vec::new();
    let mut selected = Vec::new();
    for k in candidates {
        let (i, j) = pairs[k];
        if used.contains(&i) || used.contains(&j) {
            continue;
        }
        used.extend([i, j]);
        selected.push(k);
    }
    selected
}

/// _merge_grand_staff: Staff.merge keeps the x positions both grids have. If they have fewer
/// than two, the lower staff is resampled to the grid of the upper one. Gives the staff and
/// whether it is a grand staff (it isn't if the upper staff has no point over the lower one:
/// then the lower staff is dropped, as homr does).
fn merge_grand_staff(upper: &Staff, lower: &Staff) -> Result<(Staff, bool), String> {
    let rounded = |s: &Staff| -> std::collections::HashSet<i64> {
        s.grid
            .iter()
            .map(|p| crate::npmath::py_round(p.x))
            .collect()
    };
    if rounded(upper).intersection(&rounded(lower)).count() >= 2 {
        return Ok((merge_staffs(upper, lower)?, true));
    }
    let points: Vec<StaffPoint> = upper
        .grid
        .iter()
        .filter(|p| lower.min_x <= p.x && p.x <= lower.max_x)
        .cloned()
        .collect();
    if points.is_empty() {
        return Ok((upper.clone(), false));
    }
    let x: Vec<f64> = points.iter().map(|p| p.x).collect();
    let lines: Vec<Vec<f64>> = (0..lower.grid[0].y.len())
        .map(|line| line_at(lower, line, &x))
        .collect();
    let resampled = Staff::from_grid(
        points
            .iter()
            .enumerate()
            .map(|(k, p)| StaffPoint {
                x: p.x,
                y: lines.iter().map(|l| l[k]).collect(),
                angle: p.angle,
            })
            .collect(),
    )?;
    let cut = Staff::from_grid(points)?;
    Ok((merge_staffs(&cut, &resampled)?, true))
}

/// group_staffs: joins the staffs of a pair into one system if the model doesn't see them as
/// separate, and merges the pairs which it sees as grand staffs. A system of several staffs
/// is certain if the model is sure that all its pairs belong together.
pub fn group_staffs(
    staffs: &[Staff],
    pairs: &[(usize, usize)],
    probabilities: &[Vec<f32>],
) -> Result<Vec<MultiStaff>, String> {
    let mut system_of: Vec<usize> = (0..staffs.len()).collect();
    fn find(system_of: &[usize], mut i: usize) -> usize {
        while system_of[i] != i {
            i = system_of[i];
        }
        i
    }
    for (&(i, j), p) in pairs.iter().zip(probabilities) {
        if p[SEPARATE] < 0.5 {
            let (ri, rj) = (find(&system_of, i), find(&system_of, j));
            system_of[rj] = ri;
        }
    }
    let grand: Vec<(usize, usize)> = select_grand_staffs(pairs, probabilities)
        .into_iter()
        .map(|k| pairs[k])
        .collect();
    // {upper: lower}: a later pair with the same upper staff replaces an earlier one
    let lower_of = |i: usize| grand.iter().rev().find(|g| g.0 == i).map(|g| g.1);
    let is_lower = |i: usize| grand.iter().any(|g| g.1 == i);
    // systems in the order their first staff appears
    let mut systems: Vec<(usize, Vec<(Staff, bool)>)> = Vec::new();
    for (i, staff) in staffs.iter().enumerate() {
        if is_lower(i) {
            continue;
        }
        let entry = match lower_of(i) {
            Some(j) => merge_grand_staff(staff, &staffs[j])?,
            None => (staff.clone(), false),
        };
        let root = find(&system_of, i);
        match systems.iter_mut().find(|s| s.0 == root) {
            Some(s) => s.1.push(entry),
            None => systems.push((root, vec![entry])),
        }
    }
    let uncertain: Vec<usize> = pairs
        .iter()
        .zip(probabilities)
        .filter(|(&(i, j), p)| {
            find(&system_of, i) == find(&system_of, j)
                // numpy compares a float32 with a Python float in float32
                && p[SEPARATE] > (1.0 - CERTAIN_PROBABILITY) as f32
        })
        .map(|(&(i, _), _)| find(&system_of, i))
        .collect();
    let mut result: Vec<MultiStaff> = systems
        .into_iter()
        .map(|(root, mut system)| {
            let certain = system.len() > 1 && !uncertain.contains(&root);
            // MultiStaff sorts its staffs by their top (stable)
            system.sort_by(|a, b| a.0.min_y.partial_cmp(&b.0.min_y).unwrap());
            MultiStaff {
                grand: system.iter().map(|s| s.1).collect(),
                staffs: system.into_iter().map(|s| s.0).collect(),
                certain,
            }
        })
        .collect();
    result.sort_by(|a, b| a.staffs[0].min_y.partial_cmp(&b.staffs[0].min_y).unwrap());
    Ok(result)
}

/// np.polyfit(xs, ys, 1): slope and intercept, by least squares around the mean.
fn polyfit1(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    let slope = sxy / sxx;
    (slope, my - slope * mx)
}

/// _center_at: the y of the center line at x, extrapolated beyond the ends of the staff along
/// the slope of its last 20 units.
fn center_at(staff: &Staff, x: f64) -> f64 {
    let xs: Vec<f64> = staff.grid.iter().map(|p| p.x).collect();
    let ys: Vec<f64> = staff
        .grid
        .iter()
        .map(|p| (p.y[0] + p.y[p.y.len() - 1]) / 2.0)
        .collect();
    let n = xs.len();
    if (xs[0] <= x && x <= xs[n - 1]) || n < 2 {
        return interp(x, &xs, &ys);
    }
    let reach = 20.0 * unit_size(staff);
    let right = x > xs[n - 1];
    let mut near: Vec<usize> = (0..n)
        .filter(|&i| {
            if right {
                xs[i] >= xs[n - 1] - reach
            } else {
                xs[i] <= xs[0] + reach
            }
        })
        .collect();
    if near.len() < 2 {
        near = if right {
            vec![n - 2, n - 1]
        } else {
            vec![0, 1]
        };
    }
    let (slope, intercept) = polyfit1(
        &near.iter().map(|&i| xs[i]).collect::<Vec<_>>(),
        &near.iter().map(|&i| ys[i]).collect::<Vec<_>>(),
    );
    slope * x + intercept
}

/// _offset: vertical offset of the right staff, both extrapolated to the middle of the gap.
fn offset(left: &Staff, right: &Staff) -> f64 {
    let middle = (left.max_x + right.min_x) / 2.0;
    center_at(right, middle) - center_at(left, middle)
}

/// is_same_row: the right staff starts right of the start of the left one, at about the
/// same height.
fn is_same_row(left: &Staff, right: &Staff) -> bool {
    if right.min_x <= left.min_x || right.max_x <= left.max_x {
        return false;
    }
    let unit = (unit_size(left) + unit_size(right)) / 2.0;
    offset(left, right).abs() < 4.0 * unit
}

/// horizontal_pairs: each staff with the closest staff right of it in the same row.
pub fn horizontal_pairs(staffs: &[Staff]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for (i, left) in staffs.iter().enumerate() {
        let mut best: Option<usize> = None;
        for (j, staff) in staffs.iter().enumerate() {
            if j != i
                && is_same_row(left, staff)
                && best.is_none_or(|b| staff.min_x < staffs[b].min_x)
            {
                best = Some(j);
            }
        }
        if let Some(j) = best {
            pairs.push((i, j));
        }
    }
    pairs
}

/// horizontal_crop: the end of the left staff, the gap and the start of the right staff. The
/// rows follow the lines of the left staff, then of the right staff, and blend between them in
/// the gap.
fn horizontal_crop(page: &[Plane], scale: f64, left: &Staff, right: &Staff) -> Vec<f32> {
    let unit = (unit_size(left) + unit_size(right)) / 2.0;
    let share: Vec<f64> = (0..HORIZONTAL_END_WIDTH)
        .map(|i| i as f64 / HORIZONTAL_END_WIDTH as f64)
        .collect();
    let mut x: Vec<f64> = share
        .iter()
        .map(|s| left.max_x + (s - 1.0) * END_UNITS * unit)
        .collect();
    x.extend(linspace(left.max_x, right.min_x, HORIZONTAL_GAP_WIDTH));
    x.extend(share.iter().map(|s| right.min_x + s * END_UNITS * unit));
    let mut blend = vec![0.0; HORIZONTAL_END_WIDTH];
    blend.extend(linspace(0.0, 1.0, HORIZONTAL_GAP_WIDTH));
    blend.extend(vec![1.0; HORIZONTAL_END_WIDTH]);
    let mix = |a: Vec<f64>, b: Vec<f64>| -> Vec<f64> {
        blend
            .iter()
            .zip(a.iter().zip(&b))
            .map(|(t, (a, b))| (1.0 - t) * a + t * b)
            .collect()
    };
    let tops = mix(line_at(left, 0, &x), line_at(right, 0, &x));
    let bottoms = mix(line_at(left, LAST, &x), line_at(right, LAST, &x));
    let three = 3.0 * unit;
    let anchor_ys = vec![
        tops.iter().map(|y| y - three).collect(),
        tops,
        bottoms.clone(),
        bottoms.iter().map(|y| y + three).collect(),
    ];
    let anchor_rows = cumsum(&[0, OUTER_ROWS, STAFF_ROWS, OUTER_ROWS]);
    let rows = rows_between(&anchor_rows, &anchor_ys);
    remap_crop(page, scale, &x, &rows)
}

/// horizontal_pair_features
fn horizontal_features(left: &Staff, right: &Staff) -> Vec<f32> {
    let unit = (unit_size(left) + unit_size(right)) / 2.0;
    vec![
        (offset(left, right) / unit) as f32,
        ((right.min_x - left.max_x) / unit / 10.0) as f32,
        (unit_size(left) / unit_size(right)).ln() as f32,
        ((left.max_x - left.min_x) / unit / 100.0) as f32,
        ((right.max_x - right.min_x) / unit / 100.0) as f32,
    ]
}

/// join_pieces: one staff from two pieces in a row; where they overlap the left one is used.
fn join_pieces(left: &Staff, right: &Staff) -> Result<Staff, String> {
    let mut grid = left.grid.clone();
    grid.extend(right.grid.iter().filter(|p| p.x > left.max_x).cloned());
    Staff::from_grid(grid)
}

/// join_staff_pieces: joins the pairs which the model sees as pieces of the same staff.
fn join_staff_pieces(
    staffs: &[Staff],
    pairs: &[(usize, usize)],
    probabilities: &[Vec<f32>],
) -> Result<Vec<Staff>, String> {
    // {i: j}: a later pair with the same left staff replaces an earlier one
    let right_of = |i: usize| -> Option<usize> {
        pairs
            .iter()
            .zip(probabilities)
            .rev()
            .find(|((l, _), p)| *l == i && p[SAME_STAFF] > 0.5)
            .map(|((_, r), _)| *r)
    };
    let mut order: Vec<usize> = (0..staffs.len()).collect();
    order.sort_by(|&a, &b| staffs[a].min_x.partial_cmp(&staffs[b].min_x).unwrap());
    let mut used = vec![false; staffs.len()];
    let mut result: Vec<Staff> = Vec::new();
    for i in order {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut staff = staffs[i].clone();
        let mut j = i;
        while let Some(next) = right_of(j).filter(|&n| !used[n]) {
            j = next;
            used[j] = true;
            staff = join_pieces(&staff, &staffs[j])?;
        }
        result.push(staff);
    }
    result.sort_by(|a, b| a.min_y.partial_cmp(&b.min_y).unwrap());
    Ok(result)
}

/// What the staff pieces model was given and gave, per horizontal pair.
pub struct HorizontalPairs {
    pub pairs: Vec<(usize, usize)>,
    pub crops: Vec<Vec<f32>>,
    pub features: Vec<Vec<f32>>,
    pub probabilities: Vec<Vec<f32>>,
}

/// join_pieces_with_model: joins staffs which the model sees as pieces of one staff. Gives
/// the staffs and the model's pairs.
pub fn join_pieces_with_model(
    page: &PageLayers,
    staffs: Vec<Staff>,
    model: &RelationNet,
) -> Result<(Vec<Staff>, HorizontalPairs), String> {
    let pairs = horizontal_pairs(&staffs);
    if pairs.is_empty() {
        let none = HorizontalPairs {
            pairs,
            crops: vec![],
            features: vec![],
            probabilities: vec![],
        };
        return Ok((staffs, none));
    }
    let (channels, scale) = page_channels(page, median_unit(&staffs));
    let crops: Vec<Vec<f32>> = pairs
        .iter()
        .map(|&(i, j)| horizontal_crop(&channels, scale, &staffs[i], &staffs[j]))
        .collect();
    let features: Vec<Vec<f32>> = pairs
        .iter()
        .map(|&(i, j)| horizontal_features(&staffs[i], &staffs[j]))
        .collect();
    let probabilities = crops
        .iter()
        .zip(&features)
        .map(|(c, f)| model.probabilities(c, f))
        .collect::<Result<Vec<_>, _>>()?;
    let joined = join_staff_pieces(&staffs, &pairs, &probabilities)?;
    Ok((
        joined,
        HorizontalPairs {
            pairs,
            crops,
            features,
            probabilities,
        },
    ))
}

/// Every step of main.group_staffs, for comparing with homr.
pub struct Grouping {
    pub horizontal: HorizontalPairs,
    pub joined: Vec<Staff>,
    pub vertical: VerticalPairs,
    pub systems: Vec<MultiStaff>,
}

/// main.group_staffs: joins staff pieces, then groups the staffs into systems and grand staffs.
pub fn group_staffs_steps(
    page: &PageLayers,
    staffs: Vec<Staff>,
    models: &RelationModels,
) -> Result<Grouping, String> {
    let (joined, horizontal) = join_pieces_with_model(page, staffs, &models.pieces)?;
    let vertical = vertical_relations(page, &joined, &models.relations)?;
    let systems = group_staffs(&joined, &vertical.pairs, &vertical.probabilities)?;
    Ok(Grouping {
        horizontal,
        joined,
        vertical,
        systems,
    })
}
