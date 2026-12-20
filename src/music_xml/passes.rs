//! homr/music_xml/passes.py: passes which complete the model after all tokens are laid
//! out, in the order of PASSES.

use super::accidentals::add_accidentals;
use super::builder::get_xml_voice;
use super::mapping;
use super::model::*;
use super::tuplets::mark_tuplets;
use crate::rational::Frac;

/// PASSES = [rebalance_voices, convert_ties, add_accidentals, add_stems, convert_beams,
/// mark_tuplets]
pub fn complete(part: &mut Part) -> Result<(), String> {
    rebalance_voices(part);
    close_overlong_gaps(part);
    convert_ties(part);
    add_accidentals(part)?;
    add_stems(part);
    convert_beams(part);
    mark_tuplets(part);
    Ok(())
}

/// Not in homr. A measure read longer than its time signature, with silences inside a
/// voice (between two of its notes), has them closed up: the voice's later notes move
/// earlier. Tokens say which notes start together, not when (tokens.rs set_start_times),
/// so a note left out of the group it starts with waits for the earliest sounding note
/// to end. Editions barred between the staves only (Mensurstriche), where a voice's note
/// carries on over the barline, are read like this: a bar of 2/2 read as 7 beats, its
/// alto silent for a beat after each of its notes. A measure of the right length is left
/// alone, where such a silence is more likely meant (a unison printed as one note), and
/// so is a voice that fits its measure when another voice runs over (a misread length
/// there). A voice's silence before its first note is kept. A dynamic, octave shift or
/// clef at a moved note's time moves with it; one later than the measure's new end comes
/// back to it.
fn close_overlong_gaps(part: &mut Part) {
    let mut length = None; // of a measure, in divisions, from the last time signature
    for measure in &mut part.measures {
        for item in &measure.items {
            if let Item::Time(t) = item {
                length = match (t.beats.parse::<i64>(), t.beat_type.parse::<i64>()) {
                    (Ok(beats), Ok(beat_type)) if beat_type > 0 => {
                        Some(beats * part.divisions * 4 / beat_type)
                    }
                    _ => None,
                };
            }
        }
        let Some(length) = length else { continue };
        let end = measure.notes().iter().map(|n| n.end()).max().unwrap_or(0);
        if measure.is_rest_filler || end <= length {
            continue;
        }
        let mut moved: Vec<(i64, i64, i64)> = Vec::new(); // staff, old start, new start
        let mut voices: Vec<(i64, i64)> =
            measure.notes().iter().map(|n| (n.staff, n.voice)).collect();
        voices.sort();
        voices.dedup();
        for (staff, voice) in voices {
            let mut indices: Vec<usize> = measure
                .note_indices()
                .into_iter()
                .filter(|&i| (measure.note(i).staff, measure.note(i).voice) == (staff, voice))
                .collect();
            indices.sort_by_key(|&i| measure.note(i).start); // stable: grace notes stay before theirs
            if indices
                .iter()
                .map(|&i| measure.note(i).end())
                .max()
                .unwrap_or(0)
                <= length
            {
                continue; // this voice fits its measure: its silences are meant
            }
            let mut free: Option<i64> = None; // when the voice's notes so far have ended
            let mut shift = 0;
            let mut last_start = None;
            for i in indices {
                let start = measure.note(i).start;
                if last_start != Some(start) {
                    // the first note at a new time: a silence before it is closed
                    if let Some(f) = free {
                        shift = (start - f).max(0);
                    }
                    last_start = Some(start);
                }
                let note = measure.note_mut(i);
                if shift > 0 {
                    moved.push((staff, note.start, note.start - shift));
                }
                note.start -= shift;
                free = Some(free.unwrap_or(0).max(note.end()));
            }
        }
        if moved.is_empty() {
            continue;
        }
        let end = measure.notes().iter().map(|n| n.end()).max().unwrap_or(0);
        for item in &mut measure.items {
            let (staff, time) = match item {
                Item::Dynamics(d) => (d.staff, &mut d.time),
                Item::OctaveShift(o) => (o.staff, &mut o.time),
                Item::Clef(c) => (c.staff, &mut c.time),
                _ => continue,
            };
            if let Some(&(_, _, to)) = moved
                .iter()
                .find(|(s, from, _)| *s == staff && *from == *time)
            {
                *time = to;
            } else if *time > end {
                *time = end;
            }
        }
    }
}

/// Stable, non-overlapping voices per staff for each measure.
fn rebalance_voices(part: &mut Part) {
    for measure in &mut part.measures {
        if !measure.is_rest_filler {
            rebalance_measure(measure);
        }
    }
}

fn same_event(a: &Note, b: &Note) -> bool {
    (a.staff, a.start, a.end()) == (b.staff, b.start, b.end())
}

fn rebalance_measure(measure: &mut Measure) {
    let mut events: Vec<Vec<usize>> = Vec::new();
    for i in measure.note_indices() {
        let note = measure.note(i);
        let last = events.last().map(|e| measure.note(e[0]));
        if note.is_chord && last.is_some_and(|last| same_event(last, note)) {
            events.last_mut().unwrap().push(i);
        } else {
            events.push(vec![i]);
        }
    }
    let mut by_staff: Vec<(i64, Vec<Vec<usize>>)> = Vec::new();
    for event in events {
        let staff = measure.note(event[0]).staff;
        match by_staff.iter_mut().find(|(s, _)| *s == staff) {
            Some((_, v)) => v.push(event),
            None => by_staff.push((staff, vec![event])),
        }
    }
    for (staff, mut staff_events) in by_staff {
        let mut active: Vec<(i64, i64)> = Vec::new(); // end and voice
        staff_events.sort_by_key(|e| {
            let first = measure.note(e[0]);
            (first.start, first.end())
        });
        for event in staff_events {
            let first = measure.note(event[0]);
            let (start, end, is_second) = (first.start, first.end(), first.is_second_voice());
            active.retain(|(e, _)| *e > start);
            let used: Vec<i64> = active.iter().map(|(_, v)| *v).collect();
            // The second voice of the model (e.g. upper2) prefers the second voice
            let mut voice = if is_second { 2 } else { 1 };
            if used.contains(&voice) {
                voice = (1..).find(|v| !used.contains(v)).unwrap();
            }
            active.push((end, voice));
            for i in event {
                measure.note_mut(i).voice = get_xml_voice(staff, voice - 1);
            }
        }
    }
}

/// A chord: its measure and the item indices of its notes.
type Chord = (usize, Vec<usize>);

/// The model learns slurs and ties as one class, so a tie reaches us as a slur.
/// A slur is a tie when it joins a chord to the next chord of its own voice and
/// both notes have the same pitch. Ties cross barlines, so this runs per part.
fn convert_ties(part: &mut Part) {
    // (staff, voice) -> the measure and item indices of the last chord
    let mut previous: Vec<((i64, i64), Chord)> = Vec::new();
    for m in 0..part.measures.len() {
        for event in part.measures[m].chords() {
            let first = part.measures[m].note(event[0]);
            let key = (first.staff, first.voice);
            let entry = (m, event.clone());
            let before = match previous.iter_mut().find(|(k, _)| *k == key) {
                Some((_, value)) => Some(std::mem::replace(value, entry)),
                None => {
                    previous.push((key, entry));
                    None
                }
            };
            if let Some(before) = before {
                tie_event(part, before, (m, event));
            }
        }
    }
}

fn note_at(part: &Part, (m, i): (usize, usize)) -> &Note {
    part.measures[m].note(i)
}

fn note_at_mut(part: &mut Part, (m, i): (usize, usize)) -> &mut Note {
    part.measures[m].note_mut(i)
}

fn slur_index(note: &Note, ty: &str) -> Option<usize> {
    note.slurs.iter().position(|s| s.ty == ty)
}

fn pitch_key(note: &Note) -> Option<String> {
    note.pitch.as_ref().map(Pitch::key)
}

/// Each slurred note looks for its own pitch in the next chord: the model marks the
/// notehead which the curve touches, not the whole chord.
fn tie_event(part: &mut Part, before: (usize, Vec<usize>), after: (usize, Vec<usize>)) {
    let before: Vec<(usize, usize)> = before.1.iter().map(|&i| (before.0, i)).collect();
    let after: Vec<(usize, usize)> = after.1.iter().map(|&i| (after.0, i)).collect();
    let mut is_tied = false;
    for &start_at in &before {
        let start_note = note_at(part, start_at);
        let Some(begin) = slur_index(start_note, "start") else {
            continue;
        };
        let Some(start_key) = pitch_key(start_note) else {
            continue;
        };
        for &stop_at in &after {
            let stop_note = note_at(part, stop_at);
            if pitch_key(stop_note).as_ref() != Some(&start_key) {
                continue;
            }
            let Some(end) = slur_index(stop_note, "stop") else {
                continue;
            };
            // list.remove(x) removes the first slur equal to x: x is the first of its type
            note_at_mut(part, start_at).slurs.remove(begin);
            note_at_mut(part, stop_at).slurs.remove(end);
            note_at_mut(part, start_at).ties.insert(0, "start");
            note_at_mut(part, stop_at).ties.insert(0, "stop");
            is_tied = true;
            break;
        }
    }
    if is_tied && before.len() > 1 && after.len() > 1 {
        // A tied chord is engraved with a tie on every held notehead
        let mut after_by_pitch: Vec<(String, (usize, usize))> = Vec::new();
        for &at in &after {
            if let Some(key) = pitch_key(note_at(part, at)) {
                match after_by_pitch.iter_mut().find(|(k, _)| *k == key) {
                    Some(entry) => entry.1 = at,
                    None => after_by_pitch.push((key, at)),
                }
            }
        }
        for &start_at in &before {
            let Some(key) = pitch_key(note_at(part, start_at)) else {
                continue;
            };
            let Some(&(_, held)) = after_by_pitch.iter().find(|(k, _)| *k == key) else {
                continue;
            };
            if note_at(part, start_at).ties.contains(&"start")
                || note_at(part, held).ties.contains(&"stop")
            {
                continue;
            }
            note_at_mut(part, start_at).ties.insert(0, "start");
            note_at_mut(part, held).ties.insert(0, "stop");
        }
    }
}

/// Where a staff has two voices in a measure, the first has stems up, the second down.
fn add_stems(part: &mut Part) {
    for measure in &mut part.measures {
        let notes: Vec<usize> = measure
            .note_indices()
            .into_iter()
            .filter(|&i| !measure.note(i).is_rest())
            .collect();
        let mut staffs: Vec<i64> = notes.iter().map(|&i| measure.note(i).staff).collect();
        staffs.sort();
        staffs.dedup();
        for staff in staffs {
            let on_staff: Vec<usize> = notes
                .iter()
                .copied()
                .filter(|&i| measure.note(i).staff == staff)
                .collect();
            let kinds: Vec<bool> = on_staff
                .iter()
                .map(|&i| measure.note(i))
                .filter(|n| n.position.as_deref().is_some_and(|p| !p.is_empty()))
                .map(|n| n.is_second_voice())
                .collect();
            if !(kinds.contains(&true) && kinds.contains(&false)) {
                continue;
            }
            for i in on_staff {
                let note = measure.note_mut(i);
                note.stem = Some(if note.is_second_voice() { "down" } else { "up" });
            }
        }
    }
}

struct BeamEvent {
    /// the measure and the item indices of the chord's notes
    measure: usize,
    notes: Vec<usize>,
    is_grace: bool,
    state: Option<&'static str>,
    /// measure and time within it
    start: (usize, i64),
    end: (usize, i64),
    position: String,
    staff: i64,
}

type BeamKey = (String, bool);

/// Turns the primary beam states into complete beams. Groups are formed per
/// position of the model rather than per voice; rests don't interrupt a group and it
/// can cross a barline. A beam which continues on the other staff joins the open
/// group there. Secondary beams and hooks follow from the durations.
fn convert_beams(part: &mut Part) {
    let events = beam_events(part);
    // a dict in insertion order: event indices per key
    let mut open_groups: Vec<(BeamKey, Vec<usize>)> = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();

    fn close(
        open_groups: &mut Vec<(BeamKey, Vec<usize>)>,
        groups: &mut Vec<Vec<usize>>,
        key: &BeamKey,
    ) {
        if let Some(at) = open_groups.iter().position(|(k, _)| k == key) {
            let (_, group) = open_groups.remove(at);
            if group.len() >= 2 {
                groups.push(group);
            }
        }
    }

    for (index, event) in events.iter().enumerate() {
        let key: BeamKey = (event.position.clone(), event.is_grace);
        let first = part.measures[event.measure].note(event.notes[0]);
        if event.state.is_none() || beam_count(first) == 0 {
            close(&mut open_groups, &mut groups, &key);
            continue;
        }
        let is_open = open_groups.iter().any(|(k, _)| *k == key);
        if event.state == Some("begin") {
            close(&mut open_groups, &mut groups, &key);
        } else if !is_open {
            if let Some(other) = cross_staff_group(&open_groups, &events, event) {
                open_groups
                    .iter_mut()
                    .find(|(k, _)| *k == other)
                    .unwrap()
                    .1
                    .push(index);
                if event.state == Some("end") {
                    close(&mut open_groups, &mut groups, &other);
                }
                continue;
            }
        }
        match open_groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, group)) => group.push(index),
            None => open_groups.push((key.clone(), vec![index])),
        }
        if event.state == Some("end") {
            close(&mut open_groups, &mut groups, &key);
        }
    }
    let keys: Vec<BeamKey> = open_groups.iter().map(|(k, _)| k.clone()).collect();
    for key in keys {
        close(&mut open_groups, &mut groups, &key);
    }
    for group in groups {
        let group: Vec<&BeamEvent> = group.iter().map(|&i| &events[i]).collect();
        join_voice(part, &group);
        let notes: Vec<(usize, usize)> = group.iter().map(|e| (e.measure, e.notes[0])).collect();
        write_beams(part, &notes);
    }
}

/// A beam is drawn within one voice. A beam across staves belongs to the voice of the
/// staff with most of its notes, the notes on the other staff are cross-staff notes.
/// On a tie it's the lower staff, so that a passage of such beams keeps one voice.
fn join_voice(part: &mut Part, group: &[&BeamEvent]) {
    let mut staves: Vec<(i64, usize)> = Vec::new();
    for event in group {
        match staves.iter_mut().find(|(s, _)| *s == event.staff) {
            Some(entry) => entry.1 += 1,
            None => staves.push((event.staff, 1)),
        }
    }
    let main = staves
        .iter()
        .max_by_key(|(staff, count)| (*count, *staff))
        .unwrap()
        .0;
    let main_event = group.iter().find(|e| e.staff == main).unwrap();
    let voice = part.measures[main_event.measure]
        .note(main_event.notes[0])
        .voice;
    for event in group {
        for &i in &event.notes {
            part.measures[event.measure].note_mut(i).voice = voice;
        }
    }
}

fn beam_events(part: &Part) -> Vec<BeamEvent> {
    let mut events = Vec::new();
    for (measure_no, measure) in part.measures.iter().enumerate() {
        for chord in measure.chords() {
            let first = measure.note(chord[0]);
            let state = chord
                .iter()
                .find_map(|&i| measure.note(i).beam_state.filter(|s| !s.is_empty()));
            let Some(position) = &first.position else {
                continue;
            };
            if first.is_rest() {
                continue;
            }
            events.push(BeamEvent {
                measure: measure_no,
                is_grace: first.is_grace,
                state,
                start: (measure_no, first.start),
                end: (measure_no, first.end()),
                position: position.clone(),
                staff: first.staff,
                notes: chord,
            });
        }
    }
    events.sort_by_key(|e| e.start); // stable
    events
}

/// The open group on the other staff which the event can continue, if there is one.
fn cross_staff_group(
    open_groups: &[(BeamKey, Vec<usize>)],
    events: &[BeamEvent],
    event: &BeamEvent,
) -> Option<BeamKey> {
    // The other staff is the staff of the group's first note: its last one can be on
    // this staff already, joined from here
    let candidates: Vec<&BeamKey> = open_groups
        .iter()
        .filter(|(key, group)| {
            key.1 == event.is_grace
                && events[group[0]].staff != event.staff
                && events[*group.last().unwrap()].end <= event.start
        })
        .map(|(key, _)| key)
        .collect();
    (candidates.len() == 1).then(|| candidates[0].clone())
}

fn beam_count(note: &Note) -> i64 {
    mapping::beams_per_type(note.ty.unwrap_or(""))
}

fn write_beams(part: &mut Part, notes: &[(usize, usize)]) {
    let counts: Vec<i64> = notes
        .iter()
        .map(|&(m, i)| beam_count(part.measures[m].note(i)))
        .collect();
    for (index, &(m, i)) in notes.iter().enumerate() {
        for level in 1..=counts[index] {
            let has_previous = index > 0 && counts[index - 1] >= level;
            let has_next = index < notes.len() - 1 && counts[index + 1] >= level;
            let beam = if has_previous && has_next {
                "continue"
            } else if has_previous {
                "end"
            } else if has_next {
                "begin"
            } else if index == 0 {
                "forward hook"
            } else {
                "backward hook"
            };
            part.measures[m].note_mut(i).beams.push((level, beam));
        }
    }
}

/// A part with nothing in its first measure gets a whole-measure rest there. If
/// another part has a shorter first measure, it's a pickup and the rest has to be
/// as short. A first measure without any notes or rests gets such a rest too.
pub fn shorten_measure_rests_in_pickup(parts: &mut [Part]) {
    if parts
        .iter()
        .any(|p| p.measures.is_empty() || p.divisions <= 0)
    {
        return;
    }
    let played: Vec<Frac> = parts
        .iter()
        .filter(|p| p.measures[0].notes().iter().any(|n| !n.is_rest()))
        .map(|p| Frac::new(p.measures[0].end(), p.divisions))
        .collect();
    let Some(&pickup) = played.iter().max() else {
        return;
    };
    for part in parts.iter_mut() {
        let duration = (pickup * Frac::int(part.divisions)).trunc().max(1);
        let has_two_staves = part.has_two_staves;
        let divisions = part.divisions;
        let measure = &mut part.measures[0];
        let notes = measure.note_indices();
        if notes.is_empty() {
            let staffs: &[i64] = if has_two_staves { &[1, 2] } else { &[1] };
            for &staff in staffs {
                let voice = if staff == 1 { 1 } else { 5 };
                measure.items.push(Item::Note(Box::new(Note {
                    staff,
                    voice,
                    is_measure_rest: true,
                    duration: Some(duration),
                    ..Default::default()
                })));
            }
            continue;
        }
        let only_measure_rests = notes.iter().all(|&i| measure.note(i).is_measure_rest);
        if only_measure_rests && Frac::new(measure.end(), divisions) > pickup {
            for i in notes {
                measure.note_mut(i).duration = Some(duration);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(voice: i64, start: i64, duration: i64) -> Item {
        let pitch = Some(Pitch {
            step: "C".into(),
            octave: "4".into(),
            alter: None,
        });
        Item::Note(Box::new(Note {
            staff: 1,
            voice,
            pitch,
            start,
            duration: Some(duration),
            ..Default::default()
        }))
    }
    fn starts(measure: &Measure, voice: i64) -> Vec<i64> {
        measure
            .notes()
            .iter()
            .filter(|n| n.voice == voice)
            .map(|n| n.start)
            .collect()
    }
    fn part(measures: Vec<Vec<Item>>) -> Part {
        let mut part = Part::new("P1".into(), false);
        part.divisions = 2;
        for (i, mut items) in measures.into_iter().enumerate() {
            if i == 0 {
                items.insert(
                    0,
                    Item::Time(Time {
                        beats: "2".into(),
                        beat_type: "2".into(),
                        time: 0,
                    }),
                );
            }
            let mut m = Measure::new(i as i64 + 1);
            m.items = items;
            part.measures.push(m);
        }
        part
    }

    #[test]
    fn an_overlong_measure_has_its_voices_silences_closed() {
        // Es ist ein Ros (Praetorius), barred between the staves: 2/2 read as 7 beats.
        let mut p = part(vec![
            vec![note(1, 0, 8)],
            vec![
                note(2, 0, 3),
                note(1, 3, 4),
                note(2, 7, 1),
                note(2, 8, 4),
                note(1, 12, 2),
            ],
        ]);
        close_overlong_gaps(&mut p);
        assert_eq!(starts(&p.measures[1], 2), vec![0, 3, 4]);
        assert_eq!(starts(&p.measures[1], 1), vec![3, 7]); // (the silence before its first note kept)
    }

    #[test]
    fn a_voice_that_fits_is_left_alone_when_another_runs_over() {
        // 4/4 read as 5 beats from voice 1's last note; voice 2's beat-3 silence is meant.
        let mut p = part(vec![vec![
            note(1, 0, 4),
            note(1, 4, 6),
            note(2, 0, 4),
            note(2, 6, 2),
        ]]);
        p.measures[0].items[0] = Item::Time(Time {
            beats: "4".into(),
            beat_type: "4".into(),
            time: 0,
        });
        close_overlong_gaps(&mut p);
        assert_eq!(starts(&p.measures[0], 2), vec![0, 6]);
    }

    #[test]
    fn a_dynamic_moves_with_its_note() {
        let mut p = part(vec![vec![note(2, 0, 3), note(2, 7, 1), note(2, 8, 4)]]);
        p.measures[0].items.push(Item::Dynamics(Dynamics {
            staff: 1,
            marks: vec![],
            time: 7,
        }));
        close_overlong_gaps(&mut p);
        let time = p.measures[0].items.iter().find_map(|i| {
            if let Item::Dynamics(d) = i {
                Some(d.time)
            } else {
                None
            }
        });
        assert_eq!(time, Some(3));
    }

    #[test]
    fn a_measure_of_the_right_length_is_left_alone() {
        let mut p = part(vec![vec![note(1, 0, 8), note(2, 0, 2), note(2, 4, 4)]]);
        close_overlong_gaps(&mut p);
        assert_eq!(starts(&p.measures[0], 2), vec![0, 4]);
    }
}
