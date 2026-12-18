//! homr/music_xml/writer.py: model -> MusicXML, in the order of the MusicXML 4.0 schema.

use super::model::*;
use crate::musicxml::{Child, Tree};

fn sub(
    t: &mut Tree,
    parent: usize,
    tag: &str,
    text: Option<String>,
    attrs: &[(&str, &str)],
) -> usize {
    let e = t.sub(parent, tag, attrs);
    t.els[e].text = text;
    e
}

fn sub_text(t: &mut Tree, parent: usize, tag: &str, text: impl ToString) -> usize {
    sub(t, parent, tag, Some(text.to_string()), &[])
}

pub fn write_part(t: &mut Tree, part: &Part) -> usize {
    let xml = t.el("part", &[("id", &part.id)]);
    for (number, measure) in part.measures.iter().enumerate() {
        let element = t.sub(xml, "measure", &[("number", &measure.number.to_string())]);
        let mut writer = MeasureWriter {
            xml: element,
            cursor: 0,
            header: None,
        };
        if number == 0 {
            writer.header = Some((part.divisions, part.has_two_staves));
        }
        writer.write(t, measure);
    }
    xml
}

/// Writes one voice after the other, as MusicXML readers expect: each voice in the
/// order of time, with a backup to the start of the measure before the next one and a
/// forward over gaps. Attributes go into the first voice at their time, directions into
/// the first voice of their staff.
struct MeasureWriter {
    xml: usize,
    cursor: i64,
    /// divisions and two staves
    header: Option<(i64, bool)>,
}

impl MeasureWriter {
    fn write(&mut self, t: &mut Tree, measure: &Measure) {
        for item in &measure.items {
            if let Item::NewSystem(_) = item {
                t.sub(self.xml, "print", &[("new-system", "yes")]);
            }
        }
        let barlines: Vec<&Barline> = measure
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Barline(b) => Some(b),
                _ => None,
            })
            .collect();
        for barline in barlines.iter().filter(|b| b.location == "left") {
            write_barline(t, self.xml, barline);
        }
        for voice in voices(measure) {
            self.move_to(t, 0);
            // Attributes at the same time are one <attributes>
            let mut start = 0;
            while start < voice.len() {
                let mut end = start + 1;
                if voice[start].is_attribute() {
                    while end < voice.len()
                        && voice[end].is_attribute()
                        && voice[end].time() == voice[start].time()
                    {
                        end += 1;
                    }
                }
                self.write_items(t, &voice[start..end]);
                start = end;
            }
        }
        let right: Vec<&&Barline> = barlines.iter().filter(|b| b.location != "left").collect();
        if !right.is_empty() {
            // a barline ends the measure
            self.move_to(t, self.cursor.max(measure.end()));
        }
        for barline in right {
            write_barline(t, self.xml, barline);
        }
    }

    fn write_items(&mut self, t: &mut Tree, items: &[&Item]) {
        let item = items[0];
        if let Item::Note(note) = item {
            if !note.is_chord {
                self.move_to(t, note.start);
                self.cursor = note.end();
            }
            write_note(t, self.xml, note);
            return;
        }
        self.move_to(t, item.time());
        match item {
            Item::Dynamics(d) => write_dynamics(t, self.xml, d),
            Item::OctaveShift(o) => write_octave_shift(t, self.xml, o),
            _ => {
                write_attributes(t, self.xml, items, self.header);
                self.header = None;
            }
        }
    }

    fn move_to(&mut self, t: &mut Tree, time: i64) {
        if time < self.cursor {
            let backup = t.sub(self.xml, "backup", &[]);
            sub_text(t, backup, "duration", self.cursor - time);
        } else if time > self.cursor {
            let forward = t.sub(self.xml, "forward", &[]);
            sub_text(t, forward, "duration", time - self.cursor);
        }
        self.cursor = time;
    }
}

/// The notes of each voice, and the other items, in the order to write them: by time,
/// what isn't a note before the notes at its time. Voice numbers belong to the part,
/// a voice of a cross-staff beam has notes on both staves.
fn voices(measure: &Measure) -> Vec<Vec<&Item>> {
    let mut notes: Vec<&Item> = measure
        .items
        .iter()
        .filter(|i| matches!(i, Item::Note(_)))
        .collect();
    notes.sort_by_key(|i| i.note().unwrap().voice); // stable
    let mut voices: Vec<Vec<&Item>> = Vec::new();
    let mut last_voice = None;
    for item in notes {
        let voice = item.note().unwrap().voice;
        if last_voice != Some(voice) {
            voices.push(vec![]);
            last_voice = Some(voice);
        }
        voices.last_mut().unwrap().push(item);
    }
    if voices.is_empty() {
        voices.push(vec![]);
    }
    let mut first_on_staff: Vec<(i64, usize)> = Vec::new();
    for (index, voice) in voices.iter().enumerate() {
        for item in voice {
            let staff = item.note().unwrap().staff;
            if !first_on_staff.iter().any(|(s, _)| *s == staff) {
                first_on_staff.push((staff, index));
            }
        }
    }
    for item in &measure.items {
        match item {
            Item::Dynamics(Dynamics { staff, .. })
            | Item::OctaveShift(OctaveShift { staff, .. }) => {
                let index = first_on_staff
                    .iter()
                    .find(|(s, _)| s == staff)
                    .map(|(_, i)| *i)
                    .unwrap_or(0);
                voices[index].push(item);
            }
            _ if item.is_attribute() => voices[0].push(item),
            _ => {}
        }
    }
    for voice in &mut voices {
        // Stable: graces stay before their note, chord notes after their first note
        voice.sort_by_key(|i| match i {
            Item::Note(n) => (n.start, 1),
            _ => (i.time(), 0),
        });
    }
    voices
}

fn write_note(t: &mut Tree, parent: usize, note: &Note) {
    let xml = t.sub(parent, "note", &[]);
    if note.is_grace {
        t.sub(xml, "grace", &[]);
    }
    if note.is_chord {
        t.sub(xml, "chord", &[]);
    }
    match &note.pitch {
        None => {
            if note.is_measure_rest {
                t.sub(xml, "rest", &[("measure", "yes")]);
            } else {
                t.sub(xml, "rest", &[]);
            }
        }
        Some(pitch) => {
            let p = t.sub(xml, "pitch", &[]);
            sub_text(t, p, "step", &pitch.step);
            if let Some(alter) = pitch.alter {
                sub_text(t, p, "alter", alter);
            }
            sub_text(t, p, "octave", &pitch.octave);
        }
    }
    if let Some(duration) = note.duration {
        sub_text(t, xml, "duration", duration);
    }
    for tie in &note.ties {
        t.sub(xml, "tie", &[("type", tie)]);
    }
    sub_text(t, xml, "voice", note.voice);
    if let Some(ty) = note.ty {
        sub_text(t, xml, "type", ty);
    }
    for _ in 0..note.dots {
        t.sub(xml, "dot", &[]);
    }
    if let Some(accidental) = note.accidental {
        sub_text(t, xml, "accidental", accidental);
    }
    if let Some((actual, normal)) = note.time_modification {
        let tm = t.sub(xml, "time-modification", &[]);
        sub_text(t, tm, "actual-notes", actual);
        sub_text(t, tm, "normal-notes", normal);
    }
    if let Some(stem) = note.stem {
        sub_text(t, xml, "stem", stem);
    }
    sub_text(t, xml, "staff", note.staff);
    for (number, beam) in &note.beams {
        sub(
            t,
            xml,
            "beam",
            Some(beam.to_string()),
            &[("number", &number.to_string())],
        );
    }
    write_notations(t, xml, note);
    if let Some((x, y)) = note.image_position {
        t.els[xml]
            .children
            .push(Child::Comment(format!(" imgpos: {x}, {y} ")));
    }
    for comment in &note.comments {
        t.els[xml].children.push(Child::Comment(comment.clone()));
    }
}

fn write_notations(t: &mut Tree, note_xml: usize, note: &Note) {
    let any = !note.ties.is_empty()
        || !note.slurs.is_empty()
        || !note.tuplets.is_empty()
        || !note.ornaments.is_empty()
        || !note.articulations.is_empty()
        || !note.direct.is_empty();
    if !any && !note.has_tremolo {
        return;
    }
    let xml = t.sub(note_xml, "notations", &[]);
    for tie in &note.ties {
        t.sub(xml, "tied", &[("type", tie)]);
    }
    for slur in &note.slurs {
        // {"number": ...} if slur.number (0 is falsy)
        match slur.number.filter(|n| *n != 0) {
            Some(number) => t.sub(
                xml,
                "slur",
                &[("type", slur.ty), ("number", &number.to_string())],
            ),
            None => t.sub(xml, "slur", &[("type", slur.ty)]),
        };
    }
    for tuplet in &note.tuplets {
        t.sub(xml, "tuplet", &[("type", tuplet)]);
    }
    if !note.ornaments.is_empty() || note.has_tremolo {
        let ornaments = t.sub(xml, "ornaments", &[]);
        for tag in &note.ornaments {
            t.sub(ornaments, tag, &[]);
        }
        if note.has_tremolo {
            sub(
                t,
                ornaments,
                "tremolo",
                Some("3".into()),
                &[("type", "single")],
            );
        }
    }
    if !note.articulations.is_empty() {
        let articulations = t.sub(xml, "articulations", &[]);
        for tag in &note.articulations {
            t.sub(articulations, tag, &[]);
        }
    }
    for tag in &note.direct {
        t.sub(xml, tag, &[]);
    }
}

fn write_attributes(t: &mut Tree, parent: usize, items: &[&Item], header: Option<(i64, bool)>) {
    let xml = t.sub(parent, "attributes", &[]);
    if let Some((divisions, _)) = header {
        sub_text(t, xml, "divisions", divisions);
    }
    for item in items {
        if let Item::Key(key) = item {
            let k = match key.staff.filter(|s| *s != 0) {
                Some(staff) => t.sub(xml, "key", &[("number", &staff.to_string())]),
                None => t.sub(xml, "key", &[]),
            };
            sub_text(t, k, "fifths", key.fifths);
        }
    }
    for item in items {
        if let Item::Time(time) = item {
            let time_xml = t.sub(xml, "time", &[]);
            sub_text(t, time_xml, "beats", &time.beats);
            sub_text(t, time_xml, "beat-type", &time.beat_type);
        }
    }
    if let Some((_, true)) = header {
        sub_text(t, xml, "staves", 2);
        sub_text(t, xml, "part-symbol", "brace");
    }
    for item in items {
        if let Item::Clef(clef) = item {
            let clef_xml = t.sub(xml, "clef", &[("number", &clef.staff.to_string())]);
            sub_text(t, clef_xml, "sign", &clef.sign);
            sub_text(t, clef_xml, "line", &clef.line);
            if clef.octave_change != 0 {
                sub_text(t, clef_xml, "clef-octave-change", clef.octave_change);
            }
        }
    }
    for item in items {
        if let Item::MultipleRest(rest) = item {
            let style = t.sub(xml, "measure-style", &[]);
            sub_text(t, style, "multiple-rest", rest.measures);
        }
    }
}

fn write_dynamics(t: &mut Tree, parent: usize, dynamics: &Dynamics) {
    let direction = t.sub(parent, "direction", &[("placement", "below")]);
    let direction_type = t.sub(direction, "direction-type", &[]);
    let xml = t.sub(direction_type, "dynamics", &[]);
    for (tag, text) in &dynamics.marks {
        sub(t, xml, tag, text.clone(), &[]);
    }
    sub_text(t, direction, "staff", dynamics.staff);
}

fn write_octave_shift(t: &mut Tree, parent: usize, shift: &OctaveShift) {
    let direction = t.sub(parent, "direction", &[("placement", shift.placement)]);
    let direction_type = t.sub(direction, "direction-type", &[]);
    let staff = shift.staff.to_string();
    t.sub(
        direction_type,
        "octave-shift",
        &[("type", shift.ty), ("size", "8"), ("number", &staff)],
    );
    sub_text(t, direction, "staff", shift.staff);
}

/// At most one style, ending and repeat each, the last one set.
fn write_barline(t: &mut Tree, parent: usize, barline: &Barline) {
    let xml = t.sub(parent, "barline", &[("location", barline.location)]);
    let last = |kind: fn(&BarlineChild) -> bool| barline.children.iter().rev().find(|c| kind(c));
    if let Some(BarlineChild::BarStyle(style)) = last(|c| matches!(c, BarlineChild::BarStyle(_))) {
        sub_text(t, xml, "bar-style", style);
    }
    if let Some(BarlineChild::Ending(ty, number)) = last(|c| matches!(c, BarlineChild::Ending(..)))
    {
        t.sub(
            xml,
            "ending",
            &[("type", ty), ("number", &number.to_string())],
        );
    }
    if let Some(BarlineChild::Repeat(direction)) = last(|c| matches!(c, BarlineChild::Repeat(_))) {
        t.sub(xml, "repeat", &[("direction", direction)]);
    }
}
