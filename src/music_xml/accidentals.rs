//! homr/music_xml/accidentals.py: printed accidentals, from the sounding pitches of the model.

use super::mapping;
use super::model::*;

fn key_signature_alters(fifths: i64) -> Vec<(char, i64)> {
    if fifths > 0 {
        "FCGDAEB"
            .chars()
            .take(fifths as usize)
            .map(|c| (c, 1))
            .collect()
    } else if fifths < 0 {
        "BEADGCF"
            .chars()
            .take((-fifths) as usize)
            .map(|c| (c, -1))
            .collect()
    } else {
        vec![]
    }
}

/// Adds printed signs to the notes, without changing sounding pitches.
pub fn add_accidentals(part: &mut Part) -> Result<(), String> {
    let mut key_alters: Vec<(char, i64)> = vec![];
    for measure in &mut part.measures {
        for item in &measure.items {
            if let Item::Key(key) = item {
                key_alters = key_signature_alters(key.fifths);
            }
        }
        add_measure_accidentals(measure, &key_alters)?;
    }
    Ok(())
}

/// A sign holds until the end of the measure for its staff, step and octave.
fn add_measure_accidentals(
    measure: &mut Measure,
    key_alters: &[(char, i64)],
) -> Result<(), String> {
    // A note tied into the first measure of a new line restates its sign
    let new_line = measure
        .items
        .iter()
        .any(|i| matches!(i, Item::NewSystem(_)));
    type PitchKey = (i64, String, String);
    let mut active: Vec<(PitchKey, i64)> = Vec::new();
    let mut printed: Vec<(i64, PitchKey, i64)> = Vec::new();
    // Grace notes share the onset of the note they precede, but sound first
    let mut order = measure.note_indices();
    order.sort_by_key(|&i| {
        let n = measure.note(i);
        (n.start, !n.is_grace)
    });
    for i in order {
        let note = measure.note_mut(i);
        let Some(pitch) = &note.pitch else { continue };
        if note.ties.contains(&"stop") && !(new_line && note.start == 0) {
            continue;
        }
        let step = pitch.step.clone();
        let pitch_key: PitchKey = (note.staff, step.clone(), pitch.octave.clone());
        let alter = pitch.alter.unwrap_or(0);
        let key_alter = key_alters
            .iter()
            .find(|(c, _)| step.chars().eq(std::iter::once(*c)))
            .map(|(_, a)| *a)
            .unwrap_or(0);
        let current = active
            .iter()
            .find(|(k, _)| *k == pitch_key)
            .map(|(_, a)| *a)
            .unwrap_or(key_alter);
        if alter != current {
            // Two voices on the same note at the same time share one sign
            let unison = (note.start, pitch_key.clone(), alter);
            if note.is_grace || !printed.contains(&unison) {
                note.accidental = Some(mapping::alter_to_accidental(alter)?);
                if !note.is_grace {
                    printed.push(unison);
                }
            }
        }
        match active.iter_mut().find(|(k, _)| *k == pitch_key) {
            Some(entry) => entry.1 = alter,
            None => active.push((pitch_key, alter)),
        }
    }
    Ok(())
}
