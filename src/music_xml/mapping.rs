//! homr/music_xml/mapping.py: tokens -> what the generator writes. (The inverse tables,
//! which only homr's MusicXML reader uses for training, aren't ported.)

/// Notation(container, tag): container "" for a direct child of <notations>
pub fn articulation(token: &str) -> Option<(&'static str, &'static str)> {
    Some(match token {
        "fermata" => ("", "fermata"),
        "arpeggiate" => ("", "arpeggiate"),
        "accent" => ("articulations", "accent"),
        "accentStrong" => ("articulations", "strong-accent"),
        "mordent" => ("articulations", "mordent"),
        "staccato" => ("articulations", "staccato"),
        "staccatissimo" => ("articulations", "staccatissimo"),
        "tenuto" => ("articulations", "tenuto"),
        "breathMark" => ("articulations", "breath-mark"),
        "caesura" => ("articulations", "caesura"),
        "doit" => ("articulations", "doit"),
        "trill" => ("ornaments", "trill-mark"),
        "turn" => ("ornaments", "inverted-turn"),
        "tremolo" => ("ornaments", "tremolo"),
        _ => return None,
    })
}

/// BEAMS
pub fn beam(token: &str) -> Option<&'static str> {
    Some(match token {
        "beamStart" => "begin",
        "beamContinue" => "continue",
        "beamStop" => "end",
        _ => return None,
    })
}

/// BEAMS_PER_TYPE.get(type, 0)
pub fn beams_per_type(ty: &str) -> i64 {
    match ty {
        "eighth" => 1,
        "16th" => 2,
        "32nd" => 3,
        "64th" => 4,
        "128th" => 5,
        _ => 0,
    }
}

/// DURATION_NAMES[kern]
pub fn duration_name(kern: i64) -> Result<&'static str, String> {
    Ok(match kern {
        0 => "breve",
        1 => "whole",
        2 => "half",
        4 => "quarter",
        8 => "eighth",
        16 => "16th",
        32 => "32nd",
        64 => "64th",
        128 => "128th",
        _ => return Err(format!("KeyError: {kern}")),
    })
}

/// LIFT_TO_ALTER[lift]
pub fn lift_to_alter(lift: &str) -> Result<i64, String> {
    Ok(match lift {
        "N" => 0,
        "#" => 1,
        "##" => 2,
        "b" => -1,
        "bb" => -2,
        _ => return Err(format!("KeyError: '{lift}'")),
    })
}

/// ALTER_TO_ACCIDENTAL: the first spelling of each alter in ACCIDENTAL_TO_LIFT
pub fn alter_to_accidental(alter: i64) -> Result<&'static str, String> {
    Ok(match alter {
        1 => "sharp",
        -1 => "flat",
        0 => "natural",
        2 => "double-sharp",
        -2 => "flat-flat",
        _ => return Err(format!("KeyError: {alter}")),
    })
}

/// BAR_STYLES.get(rhythm, default)
pub fn bar_style(rhythm: &str, default: &'static str) -> &'static str {
    match rhythm {
        "bolddoublebarline" => "heavy-heavy",
        "doublebarline" => "light-light",
        _ => default,
    }
}
