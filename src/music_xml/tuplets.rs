//! homr/music_xml/tuplets.py: where tuplets start and stop, per voice once the voices
//! are final.

use super::model::*;
use crate::rational::Frac;

/// A chord of a run of tuplet chords: its tuplet notes (item indices), start and duration
/// in whole notes.
type Run = Vec<(Vec<usize>, Frac, Frac)>;

/// A tuplet ends with the chord which ends on the beat grid again, e.g. after three
/// eighth triplets or a quarter and an eighth triplet. Counting by time rather than by
/// notes keeps a voice in phase whose tuplet begins with a rest in another voice.
pub fn mark_tuplets(part: &mut Part) {
    let whole = 4 * part.divisions;
    if whole <= 0 {
        return;
    }
    for measure in &mut part.measures {
        let mut by_voice: Vec<(i64, Vec<Vec<usize>>)> = Vec::new();
        for chord in measure.chords() {
            let first = measure.note(chord[0]);
            if first.is_grace {
                continue;
            }
            match by_voice.iter_mut().find(|(v, _)| *v == first.voice) {
                Some((_, chords)) => chords.push(chord),
                None => by_voice.push((first.voice, vec![chord])),
            }
        }
        for (_, mut chords) in by_voice {
            let mut run: Run = Vec::new();
            let mut run_format: Option<(i64, i64)> = None;
            chords.sort_by_key(|c| measure.note(c[0]).start); // stable
            for chord in chords {
                let tuplet: Vec<usize> = chord
                    .iter()
                    .copied()
                    .filter(|&i| measure.note(i).time_modification.is_some())
                    .collect();
                let chord_format = tuplet
                    .first()
                    .and_then(|&i| measure.note(i).time_modification);
                if chord_format != run_format && !run.is_empty() {
                    mark_run(measure, &run);
                    run.clear();
                }
                run_format = chord_format;
                if let Some(&first_tuplet) = tuplet.first() {
                    let start = Frac::new(measure.note(chord[0]).start, whole);
                    let duration =
                        Frac::new(measure.note(first_tuplet).duration.unwrap_or(0), whole);
                    run.push((tuplet, start, duration));
                }
            }
            if !run.is_empty() {
                mark_run(measure, &run);
            }
        }
    }
}

/// Splits consecutive tuplet chords into tuplets. A tuplet ends once its own notes add
/// up to a duration without a tuplet, e.g. three eighth triplets or a quarter and an
/// eighth triplet. That keeps working if an earlier note has a wrong length. If that
/// leaves notes over, e.g. if the tuplet starts with a rest in another voice, a tuplet
/// ends where it reaches the beat grid instead. Notes left over form an incomplete tuplet.
fn mark_run(measure: &mut Measure, run: &Run) {
    let by_length = split(run, |_, total, _| total);
    let by_grid = split(run, |_, _, end| end);
    let (mut tuplets, left_over) = if by_length.1.len() <= by_grid.1.len() {
        by_length
    } else {
        by_grid
    };
    if !left_over.is_empty() {
        tuplets.push((left_over[0], *left_over.last().unwrap()));
    }
    for (first, last) in tuplets {
        for &i in &run[first].0 {
            measure.note_mut(i).tuplets.push("start");
        }
        for &i in &run[last].0 {
            measure.note_mut(i).tuplets.push("stop");
        }
    }
}

/// The complete tuplets as (first, last) index into the run and the indices left over.
type Split = (Vec<(usize, usize)>, Vec<usize>);

fn split(run: &Run, measure: impl Fn(Frac, Frac, Frac) -> Frac) -> Split {
    let mut tuplets = Vec::new();
    let mut pending: Vec<usize> = Vec::new();
    let mut total = Frac::ZERO;
    for (index, (_, start, duration)) in run.iter().enumerate() {
        pending.push(index);
        total = total + *duration;
        let denominator = measure(*start, total, *start + *duration).d;
        if denominator & (denominator - 1) == 0 {
            // a power of two: on the beat grid
            tuplets.push((pending[0], index));
            pending.clear();
            total = Frac::ZERO;
        }
    }
    (tuplets, pending)
}
