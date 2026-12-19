//! homr/music_xml/builder.py: tokens -> model, one handler per kind of token group.

use super::mapping;
use super::model::*;
use super::tokens::{
    division_and_measure_lengths, group_into_chords, py_int, starts_with_time_signature,
    time_signature_length, time_signature_of, SymbolChord, TimeSignature,
};
use crate::rational::Frac;
use crate::tokens::{
    is_lower, octaves_of_clef, octaves_of_shift, split_slur_and_beam, transpose_octaves, Symbol,
    EMPTY, NONOTE, OCTAVE_SHIFT_STOP,
};

pub type XmlResult<T> = Result<T, String>;

/// constants.duration_of_quarter
const DURATION_OF_QUARTER: i64 = 16;

pub fn get_staff(symbol: &Symbol) -> i64 {
    if is_lower(&symbol.position) {
        2
    } else {
        1
    }
}

/// Voice numbers are part-global: staff 1 has voices 1-4, staff 2 voices 5-8.
pub fn get_xml_voice(staff_num: i64, rhythmic_layer: i64) -> i64 {
    (staff_num - 1) * 4 + rhythmic_layer + 1
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Notes,
    MultiRest,
    MeasureRest,
    Newline,
    Clef,
    Key,
    Time,
    Barline,
    Volta,
    Marking,
    Unsupported,
}

/// The handler for a group, by its first symbol.
fn kind_of(group: &SymbolChord) -> Kind {
    let symbol = &group.symbols[0];
    let rhythm = symbol.rhythm.as_str();
    if rhythm.starts_with("note") || rhythm.starts_with("rest") {
        return if group.symbols.len() == 1 && rhythm.ends_with('m') {
            Kind::MultiRest
        } else {
            Kind::Notes
        };
    }
    if rhythm == "measureRest" {
        return Kind::MeasureRest;
    }
    if rhythm == "newline" {
        return Kind::Newline;
    }
    if rhythm.starts_with("clef") {
        return Kind::Clef;
    }
    if rhythm.starts_with("keySignature") {
        return Kind::Key;
    }
    if rhythm.starts_with("timeSignature") {
        return Kind::Time;
    }
    if group.is_barline() {
        return Kind::Barline;
    }
    if ["voltaStart", "voltaStop", "voltaDiscontinue"]
        .iter()
        .any(|p| rhythm.starts_with(p))
    {
        return Kind::Volta;
    }
    if rhythm.starts_with("dynamic")
        || rhythm.starts_with("octaveShift")
        || symbol.articulation.starts_with("dynamic")
    {
        return Kind::Marking;
    }
    Kind::Unsupported
}

/// Which measure a barline ends (close_or_reuse_measure).
#[derive(Clone, Copy, PartialEq)]
enum Ending {
    Current,
    Last,
}

/// Lays out the token groups of one part into measures. Each kind of group has
/// a handler, the state between groups lives on the builder.
pub struct PartBuilder<'a> {
    part: &'a mut Part,
    groups: Vec<SymbolChord>,
    division: i64,
    nominators: Vec<Frac>,
    leading_length: Frac,
    nominator: Frac,
    inherited_time: Option<TimeSignature>,
    beats: i64,
    time_signature_no: usize,
    volta_number: i64,
    last_volta_measure: i64,
    clef_octaves: Vec<(i64, i64)>,
    /// a dict in insertion order: the stops are written in it
    shift_octaves: Vec<(i64, i64)>,
    /// of the current group, in divisions
    time: i64,
    /// measures a multi-measure rest still covers
    rest_measures: i64,
    measure: Measure,
    note_comments: Option<fn(&Symbol) -> Vec<String>>,
}

impl<'a> PartBuilder<'a> {
    pub fn new(
        voice: &[Symbol],
        part: &'a mut Part,
        inherited_time: Option<TimeSignature>,
        note_comments: Option<fn(&Symbol) -> Vec<String>>,
    ) -> PartBuilder<'a> {
        let groups = group_into_chords(voice);
        let (division, nominators, leading_length) = division_and_measure_lengths(&groups);
        let mut nominator = leading_length;
        // Without a printed time signature at its start, a page continues in the previous
        // page's one: the model reads only the beat type, so an estimate from the measure
        // lengths can't tell 2/2 from 4/4, and would bring a time change at every page.
        let inherited_length = time_signature_length(inherited_time.as_ref());
        let inherited_time = match inherited_length {
            Some(length) if !starts_with_time_signature(&groups) => {
                nominator = length;
                inherited_time
            }
            _ => None,
        };
        part.divisions = division / 4;
        PartBuilder {
            part,
            groups,
            division,
            nominators,
            leading_length,
            nominator,
            inherited_time,
            beats: 4 * DURATION_OF_QUARTER,
            time_signature_no: 0,
            volta_number: 1,
            last_volta_measure: -10,
            clef_octaves: vec![],
            shift_octaves: vec![],
            time: 0,
            rest_measures: 0,
            measure: Measure::new(1),
            note_comments,
        }
    }

    pub fn build(mut self) -> XmlResult<()> {
        let groups = std::mem::take(&mut self.groups);
        for (index, group) in groups.iter().enumerate() {
            self.time = self.divisions(group.start, 0);
            match kind_of(group) {
                Kind::Notes => self.on_notes(group)?,
                Kind::MultiRest => self.on_multi_rest(group)?,
                Kind::MeasureRest => self.on_measure_rest(group),
                Kind::Newline => self.on_newline(index, groups.len()),
                Kind::Clef => self.on_clef(group)?,
                Kind::Key => self.on_key(group)?,
                Kind::Time => self.on_time(group)?,
                Kind::Barline => self.on_barline(group),
                Kind::Volta => self.on_volta(group),
                Kind::Marking => self.on_marking(group)?,
                Kind::Unsupported => {} // eprint("Symbol isn't supported yet")
            }
        }
        if self.measure.has_notes() || self.part.measures.is_empty() {
            let mut measure = std::mem::take(&mut self.measure);
            self.stop_octave_shifts(&mut measure);
            self.measure = measure;
            self.close_measure();
        } else {
            let mut last = self.part.measures.pop().unwrap();
            self.stop_octave_shifts(&mut last);
            self.part.measures.push(last);
        }
        let first = &mut self.part.measures[0];
        if !first.items.iter().any(|i| matches!(i, Item::Time(_))) {
            let (beats, beat_type) = match &self.inherited_time {
                Some((beats, beat_type)) => (beats.clone(), beat_type.clone()),
                None => {
                    let (beats, beat_type) =
                        time_signature_of("timeSignature/4", self.leading_length)?;
                    (beats.to_string(), beat_type.to_string())
                }
            };
            first.items.push(Item::Time(Time {
                beats,
                beat_type,
                time: 0,
            }));
        }
        Ok(())
    }

    fn close_measure(&mut self) {
        self.mark_whole_measure_rests();
        let measure = std::mem::take(&mut self.measure);
        // MusicXML writes a multi-measure rest as that many measures
        let mut number = measure.number;
        self.part.measures.push(measure);
        for _ in 0..self.rest_measures {
            number += 1;
            let mut filler = Measure::new(number);
            filler.is_rest_filler = true;
            self.add_measure_rests(&mut filler);
            self.part.measures.push(filler);
        }
        self.rest_measures = 0;
        self.measure = Measure::new(number + 1);
    }

    /// The measure which a barline ends: the current one, or the last if this has no notes.
    fn close_or_reuse_measure(&self) -> Option<Ending> {
        if self.measure.has_notes() {
            return Some(Ending::Current);
        }
        (!self.part.measures.is_empty()).then_some(Ending::Last)
    }

    fn ending_measure(&mut self, ending: Ending) -> &mut Measure {
        match ending {
            Ending::Current => &mut self.measure,
            Ending::Last => self.part.measures.last_mut().unwrap(),
        }
    }

    fn on_notes(&mut self, group: &SymbolChord) -> XmlResult<()> {
        for chord in group.into_positions() {
            let notes = self.note_chord(&chord)?;
            self.measure
                .items
                .extend(notes.into_iter().map(|n| Item::Note(Box::new(n))));
        }
        Ok(())
    }

    fn on_multi_rest(&mut self, group: &SymbolChord) -> XmlResult<()> {
        if self
            .measure
            .items
            .iter()
            .any(|i| matches!(i, Item::MultipleRest(_)))
        {
            return Ok(()); // eprint("Measure already has a multi rest")
        }
        let rhythm = &group.symbols[0].rhythm;
        let count = rhythm
            .split('_')
            .nth(1)
            .ok_or("IndexError: list index out of range")?;
        let duration = py_int(&count.replace('m', ""))?;
        self.measure.items.push(Item::MultipleRest(MultipleRest {
            measures: duration,
            time: self.time,
        }));
        if duration > 0 {
            let mut measure = std::mem::take(&mut self.measure);
            self.add_measure_rests(&mut measure);
            self.measure = measure;
            self.rest_measures = duration - 1;
        }
        Ok(())
    }

    fn on_measure_rest(&mut self, group: &SymbolChord) {
        let mut rests: Vec<&Symbol> = group.symbols.iter().collect();
        rests.sort_by_key(|s| get_staff(s)); // stable
        for rest in rests {
            let note = self.measure_rest(get_staff(rest));
            self.measure.items.push(Item::Note(Box::new(note)));
        }
    }

    fn on_newline(&mut self, index: usize, count: usize) {
        // An octave shift ends with its staff, the next staff repeats it if it continues
        let mut measure = std::mem::take(&mut self.measure);
        self.stop_octave_shifts(&mut measure);
        self.measure = measure;
        if index != count - 1 {
            self.measure.items.push(Item::NewSystem(self.time));
        }
    }

    fn on_clef(&mut self, group: &SymbolChord) -> XmlResult<()> {
        for clef in &group.symbols {
            if clef.rhythm.starts_with("clef") {
                let sign_and_line: Vec<char> = clef
                    .rhythm
                    .split('_')
                    .nth(1)
                    .ok_or("IndexError: list index out of range")?
                    .chars()
                    .collect();
                if sign_and_line.len() < 2 {
                    return Err("IndexError: string index out of range".into());
                }
                let octaves = octaves_of_clef(&clef.rhythm);
                let staff = get_staff(clef);
                self.measure.items.push(Item::Clef(Clef {
                    staff,
                    sign: sign_and_line[0].to_string(),
                    line: sign_and_line[1].to_string(),
                    octave_change: octaves,
                    time: self.time,
                }));
                set(&mut self.clef_octaves, staff, octaves);
            }
        }
        Ok(())
    }

    fn on_key(&mut self, group: &SymbolChord) -> XmlResult<()> {
        let fifths = group.symbols[0]
            .rhythm
            .split('_')
            .nth(1)
            .ok_or("IndexError: list index out of range")?;
        let fifths = py_int(fifths)?;
        self.measure.items.push(Item::Key(Key {
            fifths,
            staff: None,
            time: self.time,
        }));
        Ok(())
    }

    fn on_time(&mut self, group: &SymbolChord) -> XmlResult<()> {
        self.nominator = self.nominators[self.time_signature_no.min(self.nominators.len() - 1)];
        self.time_signature_no += 1;
        let (beats, denominator) = time_signature_of(&group.symbols[0].rhythm, self.nominator)?;
        self.beats = beats;
        if denominator == 0 {
            return Err("ZeroDivisionError: Fraction(beats, 0)".into());
        }
        self.nominator = Frac::new(beats, denominator);
        self.measure.items.push(Item::Time(Time {
            beats: beats.to_string(),
            beat_type: denominator.to_string(),
            time: self.time,
        }));
        Ok(())
    }

    /// Barlines and repeats. A sign which ends a measure goes to its right barline and
    /// closes it. If the measure has no notes yet (the sign is at the start of a line, or
    /// right after another one) it belongs to the measure before. The first measure is
    /// kept even without notes: it's a pickup in which this part has nothing, and
    /// dropping it would shift the part.
    fn on_barline(&mut self, group: &SymbolChord) {
        let rhythm = group.rhythm();
        let (right, left): (Option<Vec<BarlineChild>>, Vec<BarlineChild>) = match rhythm {
            "repeatStart" => (None, vec![BarlineChild::Repeat("forward")]),
            "repeatEnd" => (Some(vec![BarlineChild::Repeat("backward")]), vec![]),
            "repeatEndStart" => (
                Some(vec![BarlineChild::Repeat("backward")]),
                vec![BarlineChild::Repeat("forward")],
            ),
            _ => (Some(bar_style(rhythm)), vec![]),
        };
        if let Some(right) = right {
            let is_empty_pickup = rhythm.contains("barline") && self.part.measures.is_empty();
            let ending = if is_empty_pickup {
                Some(Ending::Current)
            } else {
                self.close_or_reuse_measure()
            };
            if let Some(ending) = ending {
                if !right.is_empty() {
                    add_signs(self.ending_measure(ending).barline_mut("right"), &right);
                }
            }
            if ending == Some(Ending::Current) {
                self.close_measure();
            }
        } else if self.measure.has_notes() {
            self.close_measure(); // the repeated section starts with the next measure
        }
        if !left.is_empty() {
            add_signs(self.measure.barline_mut("left"), &left);
        }
    }

    fn on_volta(&mut self, group: &SymbolChord) {
        if group.rhythm().starts_with("voltaStart") {
            if self.measure.number == self.last_volta_measure + 1 {
                self.volta_number += 1;
            } else {
                self.volta_number = 1;
            }
            let number = self.volta_number;
            self.measure
                .barline_mut("left")
                .children
                .push(BarlineChild::Ending("start", number));
            return;
        }
        // A stop comes after the barline which ended the volta's last measure
        if let Some(ending) = self.close_or_reuse_measure() {
            let kind = if group.rhythm().starts_with("voltaStop") {
                "stop"
            } else {
                "discontinue"
            };
            let number = self.volta_number;
            let stopped = self.ending_measure(ending);
            let stopped_number = stopped.number;
            stopped
                .barline_mut("right")
                .children
                .push(BarlineChild::Ending(kind, number));
            self.last_volta_measure = stopped_number;
        }
    }

    fn on_marking(&mut self, group: &SymbolChord) -> XmlResult<()> {
        for marking in &group.symbols {
            if marking.rhythm.starts_with("octaveShift") {
                self.octave_shift(marking);
            } else {
                self.dynamic(marking)?;
            }
        }
        Ok(())
    }

    fn divisions(&self, duration: Frac, minimum: i64) -> i64 {
        (duration * Frac::int(self.division)).trunc().max(minimum)
    }

    /// A rest which fills the measure, e.g. in a staff which is hidden in a system.
    fn measure_rest(&self, staff: i64) -> Note {
        Note {
            staff,
            voice: 1,
            is_measure_rest: true,
            duration: Some(self.divisions(self.nominator, 1)),
            ..Default::default()
        }
    }

    /// A whole rest alone in its staff fills the measure in any meter, e.g. 9/8.
    fn mark_whole_measure_rests(&mut self) {
        let duration = self.divisions(self.nominator, 1);
        let mut staffs: Vec<i64> = self.measure.notes().iter().map(|n| n.staff).collect();
        staffs.sort();
        staffs.dedup();
        for staff in staffs {
            let notes: Vec<usize> = self
                .measure
                .note_indices()
                .into_iter()
                .filter(|&i| {
                    let n = self.measure.note(i);
                    n.staff == staff && !n.is_grace
                })
                .collect();
            if notes.len() != 1 {
                continue;
            }
            let rest = self.measure.note_mut(notes[0]);
            let is_whole_rest = rest.is_rest() && rest.ty == Some("whole") && rest.dots == 0;
            if is_whole_rest && rest.time_modification.is_none() {
                rest.is_measure_rest = true;
                rest.start = 0;
                rest.duration = Some(duration);
            }
        }
    }

    fn add_measure_rests(&self, measure: &mut Measure) {
        let staffs: &[i64] = if self.part.has_two_staves {
            &[1, 2]
        } else {
            &[1]
        };
        for &staff in staffs {
            measure
                .items
                .push(Item::Note(Box::new(self.measure_rest(staff))));
        }
    }

    fn dynamic(&mut self, symbol: &Symbol) -> XmlResult<()> {
        let mut marks: Vec<(String, Option<String>)> = Vec::new();
        if symbol.rhythm.starts_with("dynamic") {
            let (_, name) = symbol
                .rhythm
                .split_once('_')
                .ok_or("IndexError: list index out of range")?;
            // dynamic_empty is a modifier-only marking (e.g. "più"), not a MusicXML element
            if name != "empty" {
                marks.push((name.to_string(), None));
            }
        }
        if symbol.articulation.starts_with("dynamic") {
            let (_, text) = symbol
                .articulation
                .split_once('_')
                .ok_or("IndexError: list index out of range")?;
            marks.push(("other-dynamics".into(), Some(text.replace("piu", "più"))));
        }
        if !marks.is_empty() {
            self.measure.items.push(Item::Dynamics(Dynamics {
                staff: get_staff(symbol),
                marks,
                time: self.time,
            }));
        }
        Ok(())
    }

    fn octave_shift(&mut self, symbol: &Symbol) {
        let staff = get_staff(symbol);
        if get(&self.shift_octaves, staff) != 0 {
            self.measure.items.push(Item::OctaveShift(OctaveShift {
                staff,
                ty: "stop",
                placement: "above",
                time: self.time,
            }));
            set(&mut self.shift_octaves, staff, 0);
        }
        if symbol.rhythm == OCTAVE_SHIFT_STOP {
            return;
        }
        let octaves = octaves_of_shift(&symbol.rhythm);
        if octaves == 0 {
            return; // eprint("Unknown octave shift")
        }
        // MusicXML names the direction in which the notes are printed: 8va is down
        let (ty, placement) = if octaves > 0 {
            ("down", "above")
        } else {
            ("up", "below")
        };
        self.measure.items.push(Item::OctaveShift(OctaveShift {
            staff,
            ty,
            placement,
            time: self.time,
        }));
        set(&mut self.shift_octaves, staff, octaves);
    }

    /// A shift stops after the last note of its measure.
    fn stop_octave_shifts(&mut self, measure: &mut Measure) {
        for &(staff, octaves) in &self.shift_octaves {
            if octaves != 0 {
                let time = measure.end();
                measure.items.push(Item::OctaveShift(OctaveShift {
                    staff,
                    ty: "stop",
                    placement: "above",
                    time,
                }));
            }
        }
        self.shift_octaves.clear();
    }

    /// The notes of one position: a chord per duration, rests after the notes.
    fn note_chord(&self, chord: &SymbolChord) -> XmlResult<Vec<Note>> {
        let start = self.divisions(chord.start, 0);
        let mut result = Vec::new();
        for (layer, (layer_duration, symbols)) in group_notes(&chord.symbols).iter().enumerate() {
            let is_rest = |s: &Symbol| s.pitch == EMPTY || s.pitch == NONOTE;
            let notes: Vec<&Symbol> = symbols.iter().copied().filter(|s| !is_rest(s)).collect();
            let rests: Vec<&Symbol> = symbols.iter().copied().filter(|s| is_rest(s)).collect();
            for (i, note) in notes.iter().enumerate() {
                result.push(self.note(note, layer as i64, i > 0, start)?);
            }
            // A grace note without pitch would be a rest which takes no time.
            // The dataset has a few groups with several rests, take the first.
            if !rests.is_empty() && *layer_duration > Frac::ZERO {
                result.push(self.note(rests[0], layer as i64, false, start)?);
            }
        }
        Ok(result)
    }

    fn note(&self, symbol: &Symbol, layer: i64, is_chord: bool, start: i64) -> XmlResult<Note> {
        let staff = get_staff(symbol);
        let duration = symbol.duration();
        let mut note = Note {
            staff,
            voice: get_xml_voice(staff, layer),
            is_chord,
            start,
            ..Default::default()
        };
        note.is_grace = symbol.rhythm.contains('G');
        note.position = Some(symbol.position.clone());
        if symbol.pitch == EMPTY {
            note.is_measure_rest = duration.fraction.n == 0;
        } else if symbol.pitch == NONOTE {
            // eprint("WARNING note without pitch")
        } else {
            let octaves = get(&self.clef_octaves, staff) + get(&self.shift_octaves, staff);
            let sounding = transpose_octaves(&symbol.pitch, octaves);
            let mut chars = sounding.chars();
            let step = chars
                .next()
                .ok_or("IndexError: string index out of range")?;
            let mut pitch = Pitch {
                step: step.to_string(),
                octave: chars.as_str().to_string(),
                alter: None,
            };
            if symbol.lift == NONOTE {
                // eprint("WARNING note with invalid lift")
            } else if symbol.lift != EMPTY {
                pitch.alter = Some(mapping::lift_to_alter(&symbol.lift)?);
            }
            note.pitch = Some(pitch);
        }
        if note.is_grace {
            note.ty = Some(mapping::duration_name(duration.kern)?);
        } else if duration.fraction.n > 0 {
            note.duration = Some(
                (duration.fraction * Frac::int(self.division))
                    .trunc()
                    .max(1),
            );
            let kern = if duration.kern == 0 { 1 } else { duration.kern };
            note.ty = Some(mapping::duration_name(kern)?);
        } else {
            note.duration = Some(self.beats);
            note.ty = Some(mapping::duration_name(0)?);
        }
        note.dots = duration.dots;
        if duration.actual_notes != duration.normal_notes {
            note.time_modification = Some((duration.actual_notes, duration.normal_notes));
        }
        let (slurs, beam) = split_slur_and_beam(&symbol.slur);
        if let Some(state) = mapping::beam(&beam) {
            if note.pitch.is_some() {
                note.beam_state = Some(state); // completed by passes::convert_beams
            }
        }
        add_articulations(&mut note, &symbol.articulation)?;
        add_slurs(&mut note, &slurs, staff)?;
        if let Some((x, y)) = symbol.image_coordinates {
            note.image_position = Some((py_round_int(x), py_round_int(y)));
        }
        if let Some(f) = self.note_comments {
            note.comments = f(symbol);
        }
        Ok(note)
    }
}

/// Python's round() of a float to an int (half to even), as for imgpos.
fn py_round_int(v: f64) -> i64 {
    v.round_ties_even() as i64
}

fn get(map: &[(i64, i64)], staff: i64) -> i64 {
    map.iter()
        .find(|(s, _)| *s == staff)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

fn set(map: &mut Vec<(i64, i64)>, staff: i64, value: i64) {
    match map.iter_mut().find(|(s, _)| *s == staff) {
        Some(entry) => entry.1 = value,
        None => map.push((staff, value)),
    }
}

fn add_articulations(note: &mut Note, articulations: &str) -> XmlResult<()> {
    if articulations.starts_with("dynamic") {
        return Ok(());
    }
    for articulation in articulations.split('_') {
        if articulation.is_empty() {
            continue;
        }
        if articulation == NONOTE {
            continue; // eprint("WARNING note without valid articulation")
        }
        let Some((container, tag)) = mapping::articulation(articulation) else {
            return Err(format!(
                "ValueError: Unsupported articulation {articulation}"
            ));
        };
        if container.is_empty() {
            note.direct.push(tag);
        } else if container == "articulations" {
            note.articulations.push(tag);
        } else if articulation == "tremolo" {
            note.has_tremolo = true;
        } else {
            note.ornaments.push(tag);
        }
    }
    Ok(())
}

fn add_slurs(note: &mut Note, slurs: &str, number: i64) -> XmlResult<()> {
    if slurs == NONOTE || slurs == EMPTY || slurs.is_empty() {
        return Ok(()); // a nonote: eprint("WARNING note without valid articulation")
    }
    let types: &[&'static str] = match slurs {
        "slurStart" => &["start"],
        "slurStop" => &["stop"],
        "slurStart_slurStop" => &["stop", "start"],
        _ => return Err(format!("ValueError: Unsupported slur {slurs}")),
    };
    note.slurs.extend(types.iter().map(|&ty| Slur {
        ty,
        number: Some(number),
    }));
    Ok(())
}

/// No style for a plain barline, it comes with every measure.
fn bar_style(rhythm: &str) -> Vec<BarlineChild> {
    if rhythm == "barline" {
        vec![]
    } else {
        vec![BarlineChild::BarStyle(mapping::bar_style(
            rhythm,
            "light-light",
        ))]
    }
}

fn add_signs(barline: &mut Barline, signs: &[BarlineChild]) {
    for sign in signs {
        if matches!(sign, BarlineChild::Repeat(_))
            && barline
                .children
                .iter()
                .any(|c| matches!(c, BarlineChild::Repeat(_)))
        {
            continue; // eprint("barline already has a repeat")
        }
        barline.children.push(sign.clone());
    }
}

fn group_notes(notes: &[Symbol]) -> Vec<(Frac, Vec<&Symbol>)> {
    let mut groups: Vec<(Frac, Vec<&Symbol>)> = Vec::new();
    let max_duration = notes
        .iter()
        .map(|n| n.duration().fraction)
        .max()
        .unwrap_or(Frac::ZERO);
    for note in notes {
        let mut duration = note.duration().fraction;
        if note.rhythm.contains('G') {
            duration = Frac::ZERO;
        } else if duration.n == 0 {
            duration = max_duration;
        }
        match groups.iter_mut().find(|(d, _)| *d == duration) {
            Some((_, v)) => v.push(note),
            None => groups.push((duration, vec![note])),
        }
    }
    groups.sort_by_key(|(d, _)| *d);
    groups
}
