//! homr/staff_detection.py: detect_staff and everything it calls, with
//! Partsong's speed patches (omr/runner.py: _find_staff_anchors_fast).

use crate::braces::{median, unit_size};
use crate::geom::{min_area_rect, RBox, NO_FRAGMENT};
use crate::npmath::*;

pub const LINES: usize = 5;
const X_TOLERANCE: f64 = 10.0; // staff_line_segment_x_tolerance

pub struct Fragments<'a> {
    pub boxes: &'a [RBox],
    pub contours: &'a [Vec<[i32; 2]>],
}

#[derive(Clone, Debug)]
pub struct StaffPoint {
    pub x: f64,
    pub y: Vec<f64>,
    pub angle: f64,
}

#[derive(Clone, Debug)]
pub struct Staff {
    pub grid: Vec<StaffPoint>,
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    /// For a grand staff: the two staffs merged into it (homr drops them;
    /// apps that second-guess the pairing, like Partsong, need them).
    pub halves: Option<Box<(Staff, Staff)>>,
}

impl Staff {
    pub fn from_grid(grid: Vec<StaffPoint>) -> Result<Staff, String> {
        Staff::new(grid)
    }
    fn new(grid: Vec<StaffPoint>) -> Result<Staff, String> {
        if grid.is_empty() {
            return Err("empty staff grid (homr raises IndexError)".into());
        }
        let min_y = grid
            .iter()
            .map(|p| p.y.iter().cloned().fold(f64::INFINITY, f64::min))
            .fold(f64::INFINITY, f64::min);
        let max_y = grid
            .iter()
            .map(|p| p.y.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(Staff {
            min_x: grid[0].x,
            max_x: grid[grid.len() - 1].x,
            min_y,
            max_y,
            grid,
            halves: None,
        })
    }
}

/// StaffLineSegment: fragments joined into one staff line, left to right.
#[derive(Clone, Debug)]
struct Segment {
    frags: Vec<usize>,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Segment {
    fn new(mut frags: Vec<usize>, f: &Fragments) -> Segment {
        let b = f.boxes;
        let min_x = frags
            .iter()
            .map(|&i| b[i].cx - b[i].w / 2.0)
            .fold(f64::INFINITY, f64::min);
        let max_x = frags
            .iter()
            .map(|&i| b[i].cx + b[i].w / 2.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = frags
            .iter()
            .map(|&i| b[i].cy - b[i].h / 2.0)
            .fold(f64::INFINITY, f64::min);
        let max_y = frags
            .iter()
            .map(|&i| b[i].cy + b[i].h / 2.0)
            .fold(f64::NEG_INFINITY, f64::max);
        frags.sort_by(|&p, &q| b[p].cx.partial_cmp(&b[q].cx).unwrap());
        Segment {
            frags,
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }
    fn merge(&self, other: &Segment, f: &Fragments) -> Segment {
        let mut lines = self.frags.clone();
        for &g in &other.frags {
            if !lines.contains(&g) {
                lines.push(g);
            }
        }
        Segment::new(lines, f)
    }
    fn get_at(&self, x: f64, f: &Fragments) -> Option<usize> {
        self.frags.iter().copied().find(|&i| {
            let b = &f.boxes[i];
            x >= b.cx - b.w / 2.0 - X_TOLERANCE && x <= b.cx + b.w / 2.0 + X_TOLERANCE
        })
    }
    fn contains_all(&self, other: &Segment) -> bool {
        other.frags.iter().all(|g| self.frags.contains(g))
    }
}

#[derive(Clone, Debug)]
struct Anchor {
    lines: Vec<Segment>,
    symbol: RBox,
    avg_unit: f64,
    zone: (i64, i64),
}

impl Anchor {
    fn new(lines: Vec<Segment>, symbol: RBox, f: &Fragments) -> Anchor {
        let mut ys: Vec<f64> = lines
            .iter()
            .map(|l| f.boxes[l.frags[0]].center_at(symbol.cx))
            .collect();
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let deltas: Vec<f64> = ys.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let avg_unit = if deltas.is_empty() {
            0.0
        } else {
            np_mean(&deltas)
        };
        let max_y = lines
            .iter()
            .map(|l| l.max_y)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = lines.iter().map(|l| l.min_y).fold(f64::INFINITY, f64::min);
        let zone = (
            py_int(min_y - 5.0 * avg_unit),
            py_int(max_y + 5.0 * avg_unit),
        );
        Anchor {
            lines,
            symbol,
            avg_unit,
            zone,
        }
    }
}

struct RawStaff {
    lines: Vec<Segment>,
    anchors: Vec<usize>,
    rect: RBox,
}

impl RawStaff {
    fn new(lines: Vec<Segment>, anchors: Vec<usize>, f: &Fragments) -> RawStaff {
        let mut pts: Vec<[i32; 2]> = Vec::new();
        for l in &lines {
            for &g in &l.frags {
                pts.extend_from_slice(&f.contours[g]);
            }
        }
        RawStaff {
            rect: min_area_rect(&pts),
            lines,
            anchors,
        }
    }
    fn min_x(&self) -> f64 {
        self.rect.cx - self.rect.w / 2.0
    }
    fn max_x(&self) -> f64 {
        self.rect.cx + self.rect.w / 2.0
    }
    fn min_y(&self) -> f64 {
        self.rect.cy - self.rect.h / 2.0
    }
    fn max_y(&self) -> f64 {
        self.rect.cy + self.rect.h / 2.0
    }
    fn merge(&self, other: &RawStaff, f: &Fragments) -> RawStaff {
        let lines = self
            .lines
            .iter()
            .enumerate()
            .map(|(i, l)| other.lines[i].merge(l, f))
            .collect();
        let mut anchors = self.anchors.clone();
        anchors.extend_from_slice(&other.anchors);
        RawStaff::new(lines, anchors, f)
    }
}

fn connect_staff_lines(lines: &[usize], unit: f64, f: &Fragments) -> Vec<Segment> {
    let b = f.boxes;
    let mut order: Vec<usize> = lines.to_vec();
    order.sort_by(|&p, &q| b[q].left_x().partial_cmp(&b[p].left_x()).unwrap()); // right to left, stable
    let mut result: Vec<Vec<usize>> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let mut last_cleanup = 0.0;
    let max_gap = 5.0 * unit;
    while let Some(cur) = order.pop() {
        let x = b[cur].left_x();
        if x - last_cleanup > max_gap {
            active.retain(|&r| x - b[*result[r].last().unwrap()].right_x() < max_gap);
            last_cleanup = x;
        }
        if b[cur].w < unit / 5.0 {
            continue;
        }
        let mut connected = false;
        for &r in &active {
            let last = *result[r].last().unwrap();
            if b[last].is_overlapping_extrapolated(&b[cur], unit) {
                result[r].push(cur);
                connected = true;
            }
        }
        if !connected {
            result.push(vec![cur]);
            active.push(result.len() - 1);
        }
    }
    result.sort_by(|p, q| b[p[0]].cy.partial_cmp(&b[q[0]].cy).unwrap());
    result.into_iter().map(|l| Segment::new(l, f)).collect()
}

fn line_y_at(line: &Segment, x: f64, f: &Fragments) -> f64 {
    let g = line.get_at(x, f).unwrap_or(line.frags[0]);
    f.boxes[g].center_at(x)
}

fn are_lines_crossing(lines: &[Segment], f: &Fragments) -> bool {
    for i in 0..lines.len() {
        for j in i + 1..lines.len() {
            let start = lines[i].min_x.max(lines[j].min_x);
            let stop = lines[i].max_x.min(lines[j].max_x);
            if start >= stop {
                continue;
            }
            let ds = line_y_at(&lines[i], start, f) - line_y_at(&lines[j], start, f);
            let dt = line_y_at(&lines[i], stop, f) - line_y_at(&lines[j], stop, f);
            if ds == 0.0 || dt == 0.0 || (ds > 0.0) != (dt > 0.0) {
                return true;
            }
        }
    }
    false
}

fn are_lines_parallel(lines: &[Segment], unit: f64, f: &Fragments) -> bool {
    let all: Vec<usize> = lines.iter().flat_map(|l| l.frags.iter().copied()).collect();
    if all.is_empty() {
        return false;
    }
    let angles: Vec<f64> = all.iter().map(|&g| f.boxes[g].angle).collect();
    let avg = np_mean(&angles);
    !all.iter()
        .any(|&g| (f.boxes[g].angle - avg).abs() > 10.0 && f.boxes[g].w > 2.0 * unit)
}

fn begins_or_ends_on_one_staff_line(
    sym: &RBox,
    lines: &[Segment],
    unit: f64,
    f: &Fragments,
) -> bool {
    lines.iter().any(|l| match l.get_at(sym.cx, f) {
        Some(g) => (f.boxes[g].center_at(sym.cx) - sym.cy).abs() < unit,
        None => false,
    })
}

fn find_staff_anchors_for(
    lines: &[usize],
    center: &RBox,
    are_clefs: bool,
    f: &Fragments,
    out: &mut Vec<Anchor>,
) {
    let shifts: &[f64] = if are_clefs {
        &[-10.0, 0.0, 10.0, 30.0, 60.0, 80.0]
    } else {
        &[-10.0, -5.0, 0.0, 5.0, 10.0]
    };
    for &dx in shifts {
        let sym = if dx == 0.0 {
            center.clone()
        } else {
            center.move_x(dx)
        };
        let unit = py_round(sym.h / 4.0) as f64;
        let thick = sym.taller(unit);
        let overlapping: Vec<usize> = lines
            .iter()
            .copied()
            .filter(|&g| f.boxes[g].is_intersecting(&thick))
            .collect();
        let mut connected = connect_staff_lines(&overlapping, unit, f);
        if connected.len() > LINES {
            connected.retain(|l| (l.max_x - l.min_x) > 2.0 * unit);
        }
        if connected.len() != LINES {
            continue;
        }
        if !are_lines_parallel(&connected, unit, f) || are_lines_crossing(&connected, f) {
            continue;
        }
        if !are_clefs && !begins_or_ends_on_one_staff_line(&sym, &connected, unit, f) {
            continue;
        }
        out.push(Anchor::new(connected, sym, f));
    }
}

/// find_staff_anchors with Partsong's prefilter: only fragments near enough
/// to touch any moved/taller copy of the symbol are tested exactly.
fn find_staff_anchors(
    lines: &[usize],
    symbols: &[RBox],
    are_clefs: bool,
    f: &Fragments,
) -> Vec<Anchor> {
    let mut out = Vec::new();
    let shift = if are_clefs { 80.0 } else { 10.0 };
    for s in symbols {
        let unit = py_round(s.h / 4.0) as f64;
        let near: Vec<usize> = lines
            .iter()
            .copied()
            .filter(|&g| {
                let b = &f.boxes[g];
                let d = ((b.cx - s.cx).powi(2) + (b.cy - s.cy).powi(2)).sqrt();
                d <= b.w.max(b.h) + s.w.max(s.h) + unit.abs() + shift + 1.0
            })
            .collect();
        find_staff_anchors_for(&near, s, are_clefs, f, &mut out);
    }
    out
}

pub fn find_peaks(x: &[f64], height: f64, distance: f64, prominence: f64) -> Vec<i64> {
    let n = x.len();
    if n < 3 {
        return vec![];
    }
    let mut peaks: Vec<usize> = Vec::new();
    let mut i = 1;
    while i < n - 1 {
        if x[i] >= x[i - 1] {
            let mut j = i;
            while j < n - 1 && x[j] == x[j + 1] {
                j += 1;
            }
            if j < n - 1 && x[j] > x[j + 1] {
                peaks.push((i + j) / 2);
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    peaks.retain(|&p| x[p] >= height);
    peaks.retain(|&p| {
        let mut left_min = x[p];
        for k in (0..p).rev() {
            if x[k] > x[p] {
                break;
            }
            left_min = left_min.min(x[k]);
        }
        let mut right_min = x[p];
        for k in p + 1..n {
            if x[k] > x[p] {
                break;
            }
            right_min = right_min.min(x[k]);
        }
        x[p] - left_min.max(right_min) >= prominence
    });
    if peaks.len() > 1 {
        // np.argsort(x[peaks])[::-1]: highest first. numpy's sort isn't stable: which of
        // several equal peaks comes first is decided by its introsort.
        let heights: Vec<f64> = peaks.iter().map(|&p| x[p]).collect();
        let mut order: Vec<usize> = np_argsort(&heights).into_iter().map(|i| peaks[i]).collect();
        order.reverse();
        let mut keep: Vec<usize> = Vec::new();
        for p in order {
            if keep
                .iter()
                .all(|&k| (k as f64 - p as f64).abs() >= distance)
            {
                keep.push(p);
            }
        }
        keep.sort();
        peaks = keep;
    }
    peaks.into_iter().map(|p| p as i64).collect()
}

fn find_horizontal_lines(
    image: &[u8],
    h: usize,
    w: usize,
    zone: (i64, i64),
    unit: f64,
) -> Result<Vec<Vec<i64>>, String> {
    let mut count = vec![0.0f64; h + 2];
    for y in 0..h {
        let row = &image[y * w..(y + 1) * w];
        count[y + 1] = row[zone.0 as usize..zone.1 as usize]
            .iter()
            .filter(|&&v| v > 0)
            .count() as f64;
    }
    let mean = np_mean(&count);
    let std = np_std(&count);
    if std == 0.0 {
        return Ok(vec![]);
    }
    let norm: Vec<f64> = count.iter().map(|&c| (c - mean) / std).collect();
    let centers: Vec<i64> = find_peaks(&norm, 0.0, 0.7 * unit, 1.0)
        .into_iter()
        .map(|c| c - 1)
        .collect();
    if centers.len() < LINES {
        return Ok(vec![]);
    }
    // filter_line_peaks: only its grouping is used
    let mut gaps: Vec<f64> = centers.windows(2).map(|p| (p[1] - p[0]) as f64).collect();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let take = 5.max(py_round(centers.len() as f64 * 0.2)) as usize;
    let smallest = &gaps[..take.min(gaps.len())];
    let approx = if smallest.is_empty() {
        f64::NAN
    } else {
        np_mean(smallest)
    };
    let max_gap = approx * 1.5;
    let mut ext: Vec<f64> = vec![centers[0] as f64 - max_gap - 1.0];
    ext.extend(centers.iter().map(|&c| c as f64));
    let mut groups: Vec<i64> = Vec::new();
    let mut group = -1;
    for i in 1..ext.len() {
        if ext[i] - ext[i - 1] > max_gap {
            group += 1;
        }
        groups.push(group);
    }
    let mut order: Vec<i64> = Vec::new();
    let mut grouped: std::collections::HashMap<i64, Vec<i64>> = std::collections::HashMap::new();
    for (i, &c) in centers.iter().enumerate() {
        if !grouped.contains_key(&groups[i]) {
            order.push(groups[i]);
        }
        grouped.entry(groups[i]).or_default().push(c);
    }
    Ok(order
        .into_iter()
        .filter_map(|g| {
            let mut v = grouped.remove(&g).unwrap();
            (v.len() == LINES).then(|| {
                v.sort();
                v
            })
        })
        .collect())
}

/// _find_five_line_groups: boxes around groups of five staff lines found in
/// the pixel columns of each zone.
fn find_five_line_groups(
    image: &[u8],
    h: usize,
    w: usize,
    zones: &[(i64, i64)],
    unit: f64,
) -> Result<Vec<RBox>, String> {
    let mut result = Vec::new();
    for &zone in zones {
        for group in find_horizontal_lines(image, h, w, zone, unit)? {
            let (min_y, max_y) = (group[0], group[LINES - 1]);
            let center_y = (min_y + max_y) as f64 / 2.0;
            let center_x = zone.0 as f64 + (zone.1 - zone.0) as f64 / 2.0;
            result.push(RBox::new(
                py_int(center_x) as f64,
                py_int(center_y) as f64,
                (zone.1 - zone.0) as f64,
                (max_y - min_y) as f64,
                0.0,
                NO_FRAGMENT,
            ));
        }
    }
    Ok(result)
}

fn predict_other_anchors_from_clefs(
    clefs: &[Anchor],
    image: &[u8],
    h: usize,
    w: usize,
) -> Result<Vec<RBox>, String> {
    if clefs.is_empty() {
        return Ok(vec![]);
    }
    let avg_unit = np_mean(&clefs.iter().map(|a| a.avg_unit).collect::<Vec<_>>());
    // init_zone
    let mut ranges: Vec<(i64, i64)> = clefs
        .iter()
        .map(|c| {
            (
                py_int(c.symbol.left_x()).max(0),
                py_int(c.symbol.right_x() + 10.0).min(w as i64),
            )
        })
        .collect();
    ranges.sort_by_key(|r| r.0);
    let mut zones: Vec<(i64, i64)> = Vec::new();
    for r in ranges {
        match zones.last_mut() {
            Some(last) if r.0 < last.1 => last.1 = r.1,
            _ => zones.push(r),
        }
    }
    let zones: Vec<(i64, i64)> = zones.into_iter().map(|z| (z.0, z.1.max(z.0))).collect();
    let result = find_five_line_groups(image, h, w, &zones, avg_unit)?;
    Ok(result
        .into_iter()
        .filter(|r| !clefs.iter().any(|c| r.is_overlapping(&c.symbol)))
        .collect())
}

fn find_raw_staffs(anchors: &[Anchor], f: &Fragments) -> Vec<RawStaff> {
    let mut staffs: Vec<RawStaff> = Vec::new();
    let all: Vec<usize> = (0..f.boxes.len()).collect();
    for (ai, anchor) in anchors.iter().enumerate() {
        let existing = staffs.iter().position(|s| {
            anchor
                .lines
                .iter()
                .enumerate()
                .any(|(i, al)| s.lines[i].contains_all(al))
        });
        let frags: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&g| {
                f.boxes[g].cy >= anchor.zone.0 as f64 && f.boxes[g].cy <= anchor.zone.1 as f64
            })
            .collect();
        let connected = connect_staff_lines(&frags, anchor.avg_unit, f);
        let lines: Vec<Segment> = anchor
            .lines
            .iter()
            .map(|al| {
                let m: Vec<&Segment> = connected.iter().filter(|l| l.contains_all(al)).collect();
                if m.len() == 1 {
                    m[0].clone()
                } else {
                    al.clone()
                }
            })
            .collect();
        let new = RawStaff::new(lines, vec![ai], f);
        match existing {
            Some(k) => {
                let old = staffs.remove(k);
                staffs.push(old.merge(&new, f));
            }
            None => staffs.push(new),
        }
    }
    staffs
}

fn remove_duplicate_staffs(staffs: Vec<RawStaff>) -> Vec<RawStaff> {
    let mut result: Vec<RawStaff> = Vec::new();
    for s in staffs {
        let overlapping: Vec<usize> = (0..result.len())
            .filter(|&k| s.rect.is_overlapping(&result[k].rect))
            .collect();
        if overlapping.is_empty() {
            result.push(s);
        } else if overlapping.len() == 1 && result[overlapping[0]].anchors.len() < s.anchors.len() {
            result.remove(overlapping[0]);
            result.push(s);
        }
    }
    result
}

fn resample_segment(
    anchor: &Anchor,
    staff: &RawStaff,
    xs: impl Iterator<Item = i64>,
    f: &Fragments,
) -> Vec<StaffPoint> {
    let x0 = anchor.symbol.cx;
    let firsts: Vec<&RBox> = anchor.lines.iter().map(|l| &f.boxes[l.frags[0]]).collect();
    let mut prev = StaffPoint {
        x: x0,
        y: firsts.iter().map(|b| b.center_at(x0)).collect(),
        angle: np_mean(&firsts.iter().map(|b| b.angle).collect::<Vec<_>>()),
    };
    let half = 0.5 * anchor.avg_unit;
    let mut out = Vec::new();
    for xi in xs {
        let x = xi as f64;
        let lines: Vec<Option<usize>> = staff.lines.iter().map(|l| l.get_at(x, f)).collect();
        let mut c: Vec<Option<f64>> = lines
            .iter()
            .map(|g| g.map(|g| f.boxes[g].center_at(x)))
            .collect();
        let values: Vec<f64> = c.iter().flatten().copied().collect();
        if values.is_empty() {
            continue;
        }
        let deltas: Vec<f64> = values.windows(2).map(|p| p[1] - p[0]).collect();
        for (i, d) in deltas.iter().enumerate() {
            if *d < half {
                c[i] = None; // homr indexes by position among the found values (kept as is)
                c[i + 1] = None;
            }
        }
        for (i, &py) in prev.y.iter().enumerate() {
            if let Some(v) = c[i] {
                if (v - py).abs() > half {
                    c[i] = None;
                }
            }
        }
        let n = c.len();
        let mut prev_center: i64 = -1;
        for i in (0..n).chain((0..n).rev()) {
            if c[i].is_some() {
                prev_center = i as i64;
            } else if prev_center >= 0 {
                if let Some(v) = c[prev_center as usize] {
                    c[i] = Some(v + anchor.avg_unit * (i as i64 - prev_center) as f64);
                }
            }
        }
        if c.iter().any(|v| v.is_none()) {
            continue;
        }
        let angles: Vec<f64> = lines.iter().flatten().map(|&g| f.boxes[g].angle).collect();
        prev = StaffPoint {
            x,
            y: c.into_iter().flatten().collect(),
            angle: np_mean(&angles),
        };
        out.push(prev.clone());
    }
    out
}

fn resample_staff(staff: &RawStaff, anchors: &[Anchor], f: &Fragments) -> Result<Staff, String> {
    let mut l2r: Vec<&Anchor> = staff.anchors.iter().map(|&a| &anchors[a]).collect();
    l2r.sort_by(|a, b| a.symbol.cx.partial_cmp(&b.symbol.cx).unwrap());
    let rtd = |v: f64| py_round(v / 10.0) * 10;
    let start = py_floordiv(staff.min_x(), 10.0) * 10.0;
    let stop = (py_floordiv(staff.max_x(), 10.0) + 1.0) * 10.0;
    let mut grid = Vec::new();
    let mut x = start;
    for (i, a) in l2r.iter().enumerate() {
        let to_left = py_range(rtd(x), rtd(a.symbol.cx), 10);
        let (rs, re) = if i + 1 < l2r.len() {
            (
                py_int(a.symbol.cx),
                py_int((a.symbol.cx + l2r[i + 1].symbol.cx) / 2.0),
            )
        } else {
            (rtd(a.symbol.cx), rtd(stop))
        };
        x = re as f64;
        let mut left = resample_segment(a, staff, to_left.into_iter().rev(), f);
        left.reverse();
        grid.extend(left);
        grid.extend(resample_segment(
            a,
            staff,
            py_range(rs, re, 10).into_iter(),
            f,
        ));
    }
    Staff::new(grid)
}

fn filter_unusual_anchors(anchors: Vec<Anchor>) -> Vec<Anchor> {
    if anchors.is_empty() {
        return anchors;
    }
    let units: Vec<f64> = anchors.iter().map(|a| a.avg_unit).collect();
    let (mean, std) = (np_mean(&units), np_std(&units));
    anchors
        .into_iter()
        .filter(|a| {
            (a.avg_unit - mean).abs().partial_cmp(&(3.0 * std)) != Some(std::cmp::Ordering::Greater)
        })
        .collect()
}

/// The ink of the page: the staff mask, and the symbols mask when there is one.
struct Ink<'a> {
    staff: &'a [u8],
    symbols: Option<&'a [u8]>,
    h: usize,
    w: usize,
}

impl Ink<'_> {
    fn at(&self, y: usize, x: usize) -> bool {
        let i = y * self.w + x;
        self.staff[i] > 0 || self.symbols.is_some_and(|s| s[i] > 0)
    }
}

/// A numpy slice end: clipped to the size, negative counting from the end.
fn slice_end(e: i64, n: usize) -> usize {
    if e < 0 {
        (e + n as i64).max(0) as usize
    } else {
        (e as usize).min(n)
    }
}

/// True if most columns between the staffs have ink: the lines or symbols on them.
/// The gutter between the pages of a book is empty, even if the staffs of both
/// pages line up.
fn gap_has_ink(left: &RawStaff, right: &RawStaff, ink: &Ink) -> bool {
    let x0 = py_int(left.max_x()).max(0);
    let x1 = py_int(right.min_x());
    let y0 = py_int(left.min_y().min(right.min_y())).max(0);
    let y1 = py_int(left.max_y().max(right.max_y()));
    if x1 <= x0 {
        return true;
    }
    let (x0, x1) = ((x0 as usize).min(ink.w), slice_end(x1, ink.w));
    let (y0, y1) = ((y0 as usize).min(ink.h), slice_end(y1, ink.h));
    if x1 <= x0 {
        return false; // no columns: the mean of nothing is NaN
    }
    let with_ink = (x0..x1).filter(|&x| (y0..y1).any(|y| ink.at(y, x))).count();
    with_ink as f64 / (x1 - x0) as f64 >= 0.5
}

/// True if right continues left in the same row: a short gap and the lines line
/// up. One line may be off, the line tracking sometimes jumps to a neighboring line.
fn continues(left: &RawStaff, right: &RawStaff, anchors: &[Anchor], f: &Fragments) -> bool {
    let units: Vec<f64> = left
        .anchors
        .iter()
        .chain(&right.anchors)
        .map(|&a| anchors[a].avg_unit)
        .collect();
    let unit = np_mean(&units);
    let gap = right.min_x() - left.max_x();
    if unit <= 0.0 || gap < 0.0 || gap > 15.0 * unit {
        return false;
    }
    // homr zips the lines strictly; every staff has exactly five (an anchor has no other count)
    debug_assert_eq!(left.lines.len(), right.lines.len());
    let mut lines_which_line_up = 0;
    for (l, r) in left.lines.iter().zip(&right.lines) {
        let left_end = &f.boxes[*l.frags.last().unwrap()];
        let right_start = &f.boxes[r.frags[0]];
        let left_y = left_end.center_at(l.max_x);
        let right_y = right_start.center_at(r.min_x);
        if (left_y - right_y).abs() <= unit / 2.0 {
            lines_which_line_up += 1;
        }
    }
    lines_which_line_up >= LINES - 1
}

/// The line tracking breaks a staff in two if symbols cover its lines over a long
/// distance, e.g. at a clef change. This merges the two parts again, if the gap
/// between them has ink.
fn merge_staffs_in_same_row(
    staffs: Vec<RawStaff>,
    anchors: &[Anchor],
    ink: &Ink,
    f: &Fragments,
) -> Vec<RawStaff> {
    let mut result = staffs;
    result.sort_by(|a, b| a.min_x().partial_cmp(&b.min_x()).unwrap());
    let mut i = 0;
    while i < result.len() {
        let right = (i + 1..result.len()).find(|&j| {
            continues(&result[i], &result[j], anchors, f)
                && gap_has_ink(&result[i], &result[j], ink)
        });
        let Some(j) = right else {
            i += 1;
            continue;
        };
        let merged = result[i].merge(&result[j], f);
        // result.remove(right): the first staff with the same box (not necessarily j)
        let same =
            |a: &RBox, b: &RBox| (a.cx, a.cy, a.w, a.h, a.angle) == (b.cx, b.cy, b.w, b.h, b.angle);
        let k = result
            .iter()
            .position(|s| same(&s.rect, &result[j].rect))
            .unwrap();
        result.remove(k);
        if i < result.len() {
            result[i] = merged;
        }
    }
    result
}

/// The horizontal range (left, right) of the long staffs on the page. The median,
/// as single staffs can be connected to staffs of a neighbor page.
fn main_column(extents: &[(f64, f64)]) -> (f64, f64) {
    let longest = extents
        .iter()
        .map(|(l, r)| r - l)
        .fold(f64::NEG_INFINITY, f64::max);
    let long: Vec<(f64, f64)> = extents
        .iter()
        .copied()
        .filter(|(l, r)| r - l >= 0.75 * longest)
        .collect();
    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    };
    (
        median(long.iter().map(|e| e.0).collect()),
        median(long.iter().map(|e| e.1).collect()),
    )
}

fn share_in_column(left: f64, right: f64, column: (f64, f64)) -> f64 {
    let inside = right.min(column.1) - left.max(column.0);
    if right > left {
        inside / (right - left)
    } else {
        0.0
    }
}

/// _left_page: the staffs of the left page, if the photo shows two pages side by side: two
/// columns of at least two staffs each, with an empty gutter between them and of similar width.
/// And the staffs right of the gutter, which homr drops (empty for one page).
fn left_page(staffs: Vec<Staff>) -> (Vec<Staff>, Vec<Staff>) {
    const MIN_STAFFS_PER_PAGE: usize = 2;
    let unit = median(staffs.iter().map(unit_size).collect());
    let mut splits: Vec<f64> = staffs.iter().map(|s| s.max_x).collect();
    splits.sort_by(|a, b| a.partial_cmp(b).unwrap());
    splits.dedup();
    for split in splits {
        let (left, right): (Vec<&Staff>, Vec<&Staff>) =
            staffs.iter().partition(|s| s.max_x <= split);
        if left.len() < MIN_STAFFS_PER_PAGE || right.len() < MIN_STAFFS_PER_PAGE {
            continue;
        }
        let right_start = right.iter().map(|s| s.min_x).fold(f64::INFINITY, f64::min);
        if right_start - split < 2.0 * unit {
            continue;
        }
        let left_width = median(left.iter().map(|s| s.max_x - s.min_x).collect());
        let right_width = median(right.iter().map(|s| s.max_x - s.min_x).collect());
        if left_width >= right_width / 2.0 {
            return staffs.into_iter().partition(|s| s.max_x <= split);
        }
    }
    (staffs, vec![])
}

/// Removes staffs of a neighbor page, e.g. in a photo of a book. If two pages are fully
/// visible, only the left one is kept. Staffs of a partly visible page are much shorter
/// than the staffs of the page and mostly beside them. The right page's staffs, where two
/// were visible, come second.
fn filter_neighbor_page(staffs: Vec<Staff>) -> (Vec<Staff>, Vec<Staff>) {
    if staffs.is_empty() {
        return (staffs, vec![]);
    }
    let (staffs, right) = left_page(staffs);
    let extents: Vec<(f64, f64)> = staffs.iter().map(|s| (s.min_x, s.max_x)).collect();
    let column = main_column(&extents);
    let min_width = (column.1 - column.0) / 2.0;
    let staffs = staffs
        .into_iter()
        .filter(|s| {
            s.max_x - s.min_x >= min_width || share_in_column(s.min_x, s.max_x, column) >= 0.5
        })
        .collect();
    (staffs, right)
}

/// Positions across the page, as fraction of its width, to search for staffs without clef
const SLICES_ACROSS_PAGE: [f64; 5] = [0.2, 0.35, 0.5, 0.65, 0.8];

/// Finds staffs whose clef and bar lines were missed, e.g. in a blurry photo, by
/// their staff lines alone. Only keeps staffs in the column of the other staffs and
/// where no staff is yet, as lines shining through the paper can create shifted
/// duplicates. Their anchors are appended to `anchors`.
fn find_staffs_without_clef(
    raw: &[RawStaff],
    clef_anchors: &[Anchor],
    image: &[u8],
    h: usize,
    w: usize,
    f: &Fragments,
    anchors: &mut Vec<Anchor>,
) -> Result<Vec<RawStaff>, String> {
    if raw.is_empty() || clef_anchors.is_empty() {
        return Ok(vec![]);
    }
    let unit = np_mean(&clef_anchors.iter().map(|a| a.avg_unit).collect::<Vec<_>>());
    let slice_width = 10.max(py_int(2.0 * unit));
    let zones: Vec<(i64, i64)> = SLICES_ACROSS_PAGE
        .iter()
        .map(|fr| {
            let start = py_int(fr * w as f64);
            (start, (w as i64).min(start + slice_width))
        })
        .collect();
    // only where no staff is yet (homr 1.0)
    let boxes: Vec<RBox> = find_five_line_groups(image, h, w, &zones, unit)?
        .into_iter()
        .filter(|b| !raw.iter().any(|s| b.is_overlapping(&s.rect)))
        .collect();
    let all: Vec<usize> = (0..f.boxes.len()).collect();
    let found = filter_unusual_anchors(find_staff_anchors(&all, &boxes, true, f));
    let candidates = remove_duplicate_staffs(find_raw_staffs(&found, f));
    let extents: Vec<(f64, f64)> = raw.iter().map(|s| (s.min_x(), s.max_x())).collect();
    let column = main_column(&extents);
    let min_width = (column.1 - column.0) / 2.0;
    let offset = anchors.len();
    anchors.extend(found);
    Ok(candidates
        .into_iter()
        .filter(|c| {
            c.max_x() - c.min_x() >= min_width
                && share_in_column(c.min_x(), c.max_x(), column) >= 0.9
                && !raw.iter().any(|s| c.rect.is_overlapping(&s.rect))
        })
        .map(|mut c| {
            for a in &mut c.anchors {
                *a += offset;
            }
            c
        })
        .collect())
}

/// Estimates the unit size from the staff lines around clefs. Fallback for
/// images without noteheads, e.g. a staff with only rests.
pub fn estimate_unit_size_from_clefs(f: &Fragments, clefs: &[RBox]) -> Option<f64> {
    let all: Vec<usize> = (0..f.boxes.len()).collect();
    let anchors = find_staff_anchors(&all, clefs, true, f);
    if anchors.is_empty() {
        return None;
    }
    let mut units: Vec<f64> = anchors.iter().map(|a| a.avg_unit).collect();
    units.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = units.len();
    Some(if n % 2 == 1 {
        units[n / 2]
    } else {
        (units[n / 2 - 1] + units[n / 2]) / 2.0
    })
}

fn filter_edge_of_vision(staffs: Vec<Staff>, h: usize, w: usize) -> Vec<Staff> {
    let widths: Vec<f64> = staffs.iter().map(|s| s.max_x - s.min_x).collect();
    let usual = np_mean(&widths);
    let (h, w) = (h as f64, w as f64);
    staffs
        .into_iter()
        .filter(|s| {
            if s.max_y >= h || s.min_y < 0.0 {
                return false;
            }
            let shorter = (s.max_x - s.min_x) < usual / 2.0;
            let edge = s.min_x < 0.01 * w || s.max_x > 0.99 * w;
            !(edge && shorter)
        })
        .collect()
}

/// Intermediate results, for comparing with homr step by step.
#[derive(Default, Debug)]
pub struct Mid {
    pub others: Vec<[f64; 5]>,
    pub anchors: Vec<([f64; 5], f64, i64, i64)>,
    pub raw: Vec<(f64, f64, f64, f64, usize, [f64; 5])>,
}

/// homr's detect_staff. `image` is the segmentation's staff mask (h x w).
pub fn detect_staff(
    image: &[u8],
    symbols: Option<&[u8]>,
    h: usize,
    w: usize,
    f: &Fragments,
    clefs: &[RBox],
    bars: &[RBox],
) -> Result<Vec<Staff>, String> {
    Ok(detect_staff_pages(image, symbols, h, w, f, clefs, bars)?.0)
}

/// detect_staff, and the staffs it leaves out because they are on the right one of two pages
/// side by side (not in homr, which drops them): for a caller that reads each page by itself.
pub fn detect_staff_pages(
    image: &[u8],
    symbols: Option<&[u8]>,
    h: usize,
    w: usize,
    f: &Fragments,
    clefs: &[RBox],
    bars: &[RBox],
) -> Result<(Vec<Staff>, Vec<Staff>), String> {
    detect_staff_mid(image, symbols, h, w, f, clefs, bars, &mut None)
}

fn b5(b: &RBox) -> [f64; 5] {
    [b.cx, b.cy, b.w, b.h, b.angle]
}

#[allow(clippy::too_many_arguments)]
pub fn detect_staff_mid(
    image: &[u8],
    symbols: Option<&[u8]>,
    h: usize,
    w: usize,
    f: &Fragments,
    clefs: &[RBox],
    bars: &[RBox],
    mid: &mut Option<Mid>,
) -> Result<(Vec<Staff>, Vec<Staff>), String> {
    let all: Vec<usize> = (0..f.boxes.len()).collect();
    let clef_anchors = find_staff_anchors(&all, clefs, true, f);
    let others = predict_other_anchors_from_clefs(&clef_anchors, image, h, w)?;
    if let Some(m) = mid.as_mut() {
        m.others = others.iter().map(b5).collect();
    }
    let mut anchors = clef_anchors.clone();
    anchors.extend(find_staff_anchors(&all, &others, true, f));
    anchors.extend(find_staff_anchors(&all, bars, false, f));
    let mut anchors = filter_unusual_anchors(anchors);
    if let Some(m) = mid.as_mut() {
        m.anchors = anchors
            .iter()
            .map(|a| (b5(&a.symbol), a.avg_unit, a.zone.0, a.zone.1))
            .collect();
    }
    let raw = remove_duplicate_staffs(find_raw_staffs(&anchors, f));
    let ink = Ink {
        staff: image,
        symbols,
        h,
        w,
    };
    let mut raw = merge_staffs_in_same_row(raw, &anchors, &ink, f);
    let without_clef = find_staffs_without_clef(&raw, &clef_anchors, image, h, w, f, &mut anchors)?;
    raw.extend(without_clef);
    if let Some(m) = mid.as_mut() {
        m.raw = raw
            .iter()
            .map(|s| {
                (
                    s.min_x(),
                    s.max_x(),
                    s.rect.cy - s.rect.h / 2.0,
                    s.rect.cy + s.rect.h / 2.0,
                    s.anchors.len(),
                    b5(&s.rect),
                )
            })
            .collect();
    }
    let staffs = raw
        .iter()
        .map(|s| resample_staff(s, &anchors, f))
        .collect::<Result<Vec<_>, _>>()?;
    let staffs = filter_edge_of_vision(staffs, h, w);
    let (mut staffs, mut right) = filter_neighbor_page(staffs);
    staffs.sort_by(|a, b| a.min_y.partial_cmp(&b.min_y).unwrap());
    right.sort_by(|a, b| a.min_y.partial_cmp(&b.min_y).unwrap());
    Ok((staffs, right))
}

/// For debugging: the fragments each moved copy of `sym` touches, and how they connect.
pub fn debug_symbol(sym: &RBox, f: &Fragments) -> Vec<(f64, Vec<usize>, Vec<Vec<usize>>)> {
    let all: Vec<usize> = (0..f.boxes.len()).collect();
    [-10.0, -5.0, 0.0, 5.0, 10.0]
        .iter()
        .map(|&dx| {
            let m = if dx == 0.0 {
                sym.clone()
            } else {
                sym.move_x(dx)
            };
            let unit = py_round(m.h / 4.0) as f64;
            let thick = m.taller(unit);
            let ov: Vec<usize> = all
                .iter()
                .copied()
                .filter(|&g| f.boxes[g].is_intersecting(&thick))
                .collect();
            let con = connect_staff_lines(&ov, unit, f)
                .into_iter()
                .map(|s| s.frags)
                .collect();
            (dx, ov, con)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staff(x0: f64, x1: f64, y: f64) -> Staff {
        let grid = (0..=((x1 - x0) / 10.0) as usize)
            .map(|i| StaffPoint {
                x: x0 + 10.0 * i as f64,
                y: (0..5).map(|l| y + 10.0 * l as f64).collect(),
                angle: 0.0,
            })
            .collect();
        Staff::from_grid(grid).unwrap()
    }
    fn starts(staffs: &[Staff]) -> Vec<(f64, f64)> {
        staffs.iter().map(|s| (s.min_x, s.min_y)).collect()
    }

    #[test]
    fn the_right_page_is_left_out_and_handed_back() {
        let page = |x0: f64| (0..3).map(move |i| staff(x0, x0 + 800.0, 100.0 + 200.0 * i as f64));
        let (left, right) = filter_neighbor_page(page(100.0).chain(page(1100.0)).collect());
        assert_eq!(
            starts(&left),
            [(100.0, 100.0), (100.0, 300.0), (100.0, 500.0)]
        );
        assert_eq!(
            starts(&right),
            [(1100.0, 100.0), (1100.0, 300.0), (1100.0, 500.0)]
        );
        // one page, one of its lines in two pieces: all of it, and nothing beside it
        let one = page(100.0).chain([staff(100.0, 400.0, 700.0), staff(500.0, 900.0, 700.0)]);
        let (left, right) = filter_neighbor_page(one.collect());
        assert_eq!((left.len(), right.len()), (5, 0));
    }
}
