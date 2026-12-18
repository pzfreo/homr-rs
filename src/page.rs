//! homr's page analysis (main.detect_single_staffs and group_staffs, homr 1.0) from the
//! segmentation masks to MultiStaffs.

use crate::braces::MultiStaff;
use crate::geom::{RBox, NO_FRAGMENT};
use crate::relations::{group_staffs_steps, Grouping, PageLayers, RelationModels};
use crate::staff::{detect_staff, Fragments, Staff};
use crate::symbols::{page_symbols, Masks};

pub struct PageMasks<'a> {
    pub h: usize,
    pub w: usize,
    /// the contrast-adjusted page (predictions.preprocessed), which the staff relation
    /// models see besides the masks
    pub preprocessed: &'a [u8],
    pub notehead: &'a [u8],
    pub symbols: &'a [u8],
    pub staff: &'a [u8],
    pub clefs_keys: &'a [u8],
    pub stem_rests: &'a [u8],
}

/// detect_single_staffs: the staffs of the page, top to bottom, before they are grouped.
/// (The bar lines and notes homr adds to them don't change them: they only matter to its
/// number recognition, which isn't ported.)
pub fn single_staffs(m: &PageMasks) -> Result<Vec<Staff>, String> {
    let s = page_symbols(&Masks {
        h: m.h,
        w: m.w,
        notehead: m.notehead,
        staff: m.staff,
        clefs_keys: m.clefs_keys,
        stem_rests: m.stem_rests,
    })?;
    let boxes: Vec<RBox> = s
        .fragments
        .iter()
        .enumerate()
        .map(|(i, f)| f.to_rbox(i))
        .collect();
    let contours: Vec<Vec<[i32; 2]>> = s.fragments.iter().map(|f| f.contour.clone()).collect();
    let clefs: Vec<RBox> = s
        .clefs_keys
        .iter()
        .map(|c| c.to_rbox(NO_FRAGMENT))
        .collect();
    let bars: Vec<RBox> = s.bar_lines.iter().map(|c| c.to_rbox(NO_FRAGMENT)).collect();
    let staffs = detect_staff(
        m.staff,
        Some(m.symbols),
        m.h,
        m.w,
        &Fragments {
            boxes: &boxes,
            contours: &contours,
        },
        &clefs,
        &bars,
    )?;
    if staffs.is_empty() {
        return Err("No staffs found".into());
    }
    Ok(staffs)
}

/// The page analysis step by step: the single staffs and how the staff relation models
/// group them.
pub fn analyse_page_steps(
    m: &PageMasks,
    models: &RelationModels,
) -> Result<(Vec<Staff>, Grouping), String> {
    let staffs = single_staffs(m)?;
    let layers = PageLayers {
        h: m.h,
        w: m.w,
        preprocessed: m.preprocessed,
        staff: m.staff,
        symbols: m.symbols,
        stems_rest: m.stem_rests,
        clefs_keys: m.clefs_keys,
    };
    let grouping = group_staffs_steps(&layers, staffs.clone(), models)?;
    Ok((staffs, grouping))
}

/// detect_staffs_in_image: the staffs of the page grouped into systems (before
/// repair_systems).
pub fn analyse_page(m: &PageMasks, models: &RelationModels) -> Result<Vec<MultiStaff>, String> {
    Ok(analyse_page_steps(m, models)?.1.systems)
}
