//! homr/music_xml/model.py: a typed model of MusicXML. The builder creates it from
//! tokens, the passes complete it and the writer writes it. Notes know when they start,
//! the writer adds the backups and forwards. (homr's reader, which fills the fields
//! marked "read" there for training, isn't ported: the generator never sets them.)

#[derive(Clone, Debug, PartialEq)]
pub struct Pitch {
    pub step: String,
    pub octave: String,
    pub alter: Option<i64>,
}

impl Pitch {
    pub fn key(&self) -> String {
        let alter = self.alter.map(|a| a.to_string()).unwrap_or_default();
        format!("{}|{}|{}", self.step, alter, self.octave)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Slur {
    pub ty: &'static str,
    pub number: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct Note {
    pub staff: i64,
    pub voice: i64,
    /// None for a rest
    pub pitch: Option<Pitch>,
    pub is_chord: bool,
    pub is_grace: bool,
    pub is_measure_rest: bool,
    pub duration: Option<i64>,
    pub ty: Option<&'static str>,
    pub dots: i64,
    pub accidental: Option<&'static str>,
    pub time_modification: Option<(i64, i64)>,
    /// Position of the model, e.g. upper2. None for rests which fill a measure.
    pub position: Option<String>,
    /// the primary beam as the model predicted it
    pub beam_state: Option<&'static str>,
    pub beams: Vec<(i64, &'static str)>,
    pub stem: Option<&'static str>,
    pub has_tremolo: bool,
    // <notations>, in this order
    pub ties: Vec<&'static str>,
    pub direct: Vec<&'static str>,
    pub tuplets: Vec<&'static str>,
    pub articulations: Vec<&'static str>,
    /// tags; the generator gives them no attributes or text
    pub ornaments: Vec<&'static str>,
    pub slurs: Vec<Slur>,
    pub image_position: Option<(i64, i64)>,
    /// in divisions from the start of the measure
    pub start: i64,
    /// An app's comments after the image position (XmlOptions::note_comments); homr has none.
    pub comments: Vec<String>,
}

impl Note {
    pub fn end(&self) -> i64 {
        self.start + self.duration.unwrap_or(0)
    }
    pub fn is_rest(&self) -> bool {
        self.pitch.is_none()
    }
    pub fn is_second_voice(&self) -> bool {
        self.position.as_deref().unwrap_or("").ends_with('2')
    }
}

#[derive(Clone, Debug)]
pub struct Clef {
    pub staff: i64,
    pub sign: String,
    pub line: String,
    pub octave_change: i64,
    pub time: i64,
}

#[derive(Clone, Debug)]
pub struct Key {
    pub fifths: i64,
    /// None for all staves
    pub staff: Option<i64>,
    pub time: i64,
}

#[derive(Clone, Debug)]
pub struct Time {
    pub beats: String,
    pub beat_type: String,
    pub time: i64,
}

#[derive(Clone, Debug)]
pub struct MultipleRest {
    pub measures: i64,
    pub time: i64,
}

#[derive(Clone, Debug)]
pub struct Dynamics {
    pub staff: i64,
    /// tag and text
    pub marks: Vec<(String, Option<String>)>,
    pub time: i64,
}

#[derive(Clone, Debug)]
pub struct OctaveShift {
    pub staff: i64,
    pub ty: &'static str,
    pub placement: &'static str,
    pub time: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BarlineChild {
    BarStyle(&'static str),
    Ending(&'static str, i64),
    Repeat(&'static str),
}

#[derive(Clone, Debug)]
pub struct Barline {
    pub location: &'static str,
    pub children: Vec<BarlineChild>,
}

#[derive(Clone, Debug)]
pub enum Item {
    Note(Box<Note>),
    Clef(Clef),
    Key(Key),
    Time(Time),
    MultipleRest(MultipleRest),
    Dynamics(Dynamics),
    OctaveShift(OctaveShift),
    NewSystem(i64),
    Barline(Barline),
}

impl Item {
    /// Attribute = Clef | Key | Time | MultipleRest
    pub fn is_attribute(&self) -> bool {
        matches!(
            self,
            Item::Clef(_) | Item::Key(_) | Item::Time(_) | Item::MultipleRest(_)
        )
    }
    /// item.time (not for notes)
    pub fn time(&self) -> i64 {
        match self {
            Item::Note(n) => n.start,
            Item::Clef(c) => c.time,
            Item::Key(k) => k.time,
            Item::Time(t) => t.time,
            Item::MultipleRest(r) => r.time,
            Item::Dynamics(d) => d.time,
            Item::OctaveShift(o) => o.time,
            Item::NewSystem(t) => *t,
            Item::Barline(_) => 0,
        }
    }
    pub fn note(&self) -> Option<&Note> {
        match self {
            Item::Note(n) => Some(n),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Measure {
    pub number: i64,
    pub items: Vec<Item>,
    /// Added for a multi-measure rest, its voices aren't rebalanced
    pub is_rest_filler: bool,
}

impl Measure {
    pub fn new(number: i64) -> Measure {
        Measure {
            number,
            ..Default::default()
        }
    }
    /// The indices of the notes among the items.
    pub fn note_indices(&self) -> Vec<usize> {
        (0..self.items.len())
            .filter(|&i| matches!(self.items[i], Item::Note(_)))
            .collect()
    }
    pub fn notes(&self) -> Vec<&Note> {
        self.items.iter().filter_map(Item::note).collect()
    }
    pub fn has_notes(&self) -> bool {
        self.items.iter().any(|i| matches!(i, Item::Note(_)))
    }
    pub fn note(&self, index: usize) -> &Note {
        match &self.items[index] {
            Item::Note(n) => n,
            _ => panic!("not a note"),
        }
    }
    pub fn note_mut(&mut self, index: usize) -> &mut Note {
        match &mut self.items[index] {
            Item::Note(n) => n,
            _ => panic!("not a note"),
        }
    }
    /// The notes (as item indices), a chord as one list.
    pub fn chords(&self) -> Vec<Vec<usize>> {
        let mut result: Vec<Vec<usize>> = Vec::new();
        for i in self.note_indices() {
            if self.note(i).is_chord && !result.is_empty() {
                result.last_mut().unwrap().push(i);
            } else {
                result.push(vec![i]);
            }
        }
        result
    }
    /// Where the last note ends.
    pub fn end(&self) -> i64 {
        self.notes().iter().map(|n| n.end()).max().unwrap_or(0)
    }
    /// The barline at `location` (its item index), added if there's none.
    pub fn barline(&mut self, location: &'static str) -> usize {
        for (i, item) in self.items.iter().enumerate() {
            if let Item::Barline(b) = item {
                if b.location == location {
                    return i;
                }
            }
        }
        self.items.push(Item::Barline(Barline {
            location,
            children: vec![],
        }));
        self.items.len() - 1
    }
    pub fn barline_mut(&mut self, location: &'static str) -> &mut Barline {
        let i = self.barline(location);
        match &mut self.items[i] {
            Item::Barline(b) => b,
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Part {
    pub id: String,
    pub has_two_staves: bool,
    pub measures: Vec<Measure>,
    /// per quarter note
    pub divisions: i64,
}

impl Part {
    pub fn new(id: String, has_two_staves: bool) -> Part {
        Part {
            id,
            has_two_staves,
            measures: vec![],
            divisions: 0,
        }
    }
}
