//! homr's MusicXML generator (music_xml_generator.py; the model, builder, passes and
//! writer are in crate::music_xml), with a minimal element tree that serialises exactly
//! as Python's xml.etree.ElementTree does.

// ---------- a minimal ElementTree ----------

#[derive(Clone, Debug)]
pub enum Child {
    E(usize),
    Comment(String),
}

#[derive(Clone, Debug, Default)]
pub struct El {
    pub tag: String,
    pub attrs: Vec<(String, String)>,
    pub text: Option<String>,
    pub children: Vec<Child>,
}

#[derive(Default)]
pub struct Tree {
    pub els: Vec<El>,
}

impl Tree {
    pub fn el(&mut self, tag: &str, attrs: &[(&str, &str)]) -> usize {
        self.els.push(El {
            tag: tag.into(),
            attrs: attrs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            text: None,
            children: vec![],
        });
        self.els.len() - 1
    }
    pub fn sub(&mut self, parent: usize, tag: &str, attrs: &[(&str, &str)]) -> usize {
        let e = self.el(tag, attrs);
        self.els[parent].children.push(Child::E(e));
        e
    }
    pub fn sub_text(&mut self, parent: usize, tag: &str, text: &str) -> usize {
        let e = self.sub(parent, tag, &[]);
        self.els[e].text = Some(text.into());
        e
    }
    pub fn append(&mut self, parent: usize, child: usize) {
        self.els[parent].children.push(Child::E(child));
    }
    pub fn insert(&mut self, parent: usize, index: usize, child: usize) {
        let i = index.min(self.els[parent].children.len());
        self.els[parent].children.insert(i, Child::E(child));
    }
    pub fn remove(&mut self, parent: usize, child: usize) {
        let pos = self.els[parent]
            .children
            .iter()
            .position(|c| matches!(c, Child::E(e) if *e == child))
            .expect("remove: not a child");
        self.els[parent].children.remove(pos);
    }
    /// child elements (comments excluded: they don't match tags; but list(el) includes them)
    pub fn elems(&self, e: usize) -> Vec<usize> {
        self.els[e]
            .children
            .iter()
            .filter_map(|c| if let Child::E(i) = c { Some(*i) } else { None })
            .collect()
    }
    pub fn len(&self, e: usize) -> usize {
        self.els[e].children.len()
    }
    pub fn find(&self, e: usize, tag: &str) -> Option<usize> {
        self.elems(e).into_iter().find(|&c| self.els[c].tag == tag)
    }
    pub fn findall(&self, e: usize, tag: &str) -> Vec<usize> {
        self.elems(e)
            .into_iter()
            .filter(|&c| self.els[c].tag == tag)
            .collect()
    }
    pub fn findtext(&self, e: usize, tag: &str, default: &str) -> String {
        match self.find(e, tag) {
            Some(c) => self.els[c].text.clone().unwrap_or_default(),
            None => default.into(),
        }
    }
    pub fn get(&self, e: usize, attr: &str) -> Option<&str> {
        self.els[e]
            .attrs
            .iter()
            .find(|(k, _)| k == attr)
            .map(|(_, v)| v.as_str())
    }
    /// list(element).index(child)
    pub fn index_of(&self, parent: usize, child: usize) -> usize {
        self.els[parent]
            .children
            .iter()
            .position(|c| matches!(c, Child::E(e) if *e == child))
            .unwrap()
    }

    pub fn serialize(&self, e: usize, out: &mut String) {
        let el = &self.els[e];
        out.push('<');
        out.push_str(&el.tag);
        for (k, v) in &el.attrs {
            out.push_str(&format!(" {k}=\"{}\"", escape_attrib(v)));
        }
        let has_text = el.text.as_deref().is_some_and(|t| !t.is_empty());
        if has_text || !el.children.is_empty() {
            out.push('>');
            if has_text {
                out.push_str(&escape_cdata(el.text.as_deref().unwrap()));
            }
            for c in &el.children {
                match c {
                    Child::E(i) => self.serialize(*i, out),
                    Child::Comment(t) => {
                        out.push_str("<!--");
                        out.push_str(t);
                        out.push_str("-->");
                    }
                }
            }
            out.push_str("</");
            out.push_str(&el.tag);
            out.push('>');
        } else {
            out.push_str(" />");
        }
    }
}

fn escape_cdata(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn escape_attrib(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\r', "&#13;")
        .replace('\n', "&#10;")
        .replace('\t', "&#09;")
}

/// ET.ElementTree(root).write(f, encoding="unicode", xml_declaration=True)
pub fn to_document(tree: &Tree, root: usize) -> String {
    let mut s = String::from("<?xml version='1.0' encoding='utf-8'?>\n");
    tree.serialize(root, &mut s);
    s
}

// ---------- the generator (music_xml_generator.py) ----------

pub use crate::music_xml::builder::XmlResult;
pub use crate::music_xml::tokens::TimeSignature;
use crate::music_xml::{builder::PartBuilder, model::Part, passes, writer::write_part};
use crate::tokens::{is_lower, Symbol};

/// Departures from homr's writer an app can ask for (all off: homr's output).
#[derive(Clone, Copy, Debug, Default)]
pub struct XmlOptions {
    /// Comments to write in each note after its image position.
    pub note_comments: Option<fn(&Symbol) -> Vec<String>>,
}

/// generate_xml(XmlGeneratorArguments(), voices, title) as homr writes it to a file.
pub fn generate_xml(voices: &[Vec<Symbol>], title: &str) -> XmlResult<String> {
    generate_xml_with(voices, title, XmlOptions::default())
}

pub fn generate_xml_with(
    voices: &[Vec<Symbol>],
    title: &str,
    opts: XmlOptions,
) -> XmlResult<String> {
    generate_xml_inherited(voices, title, &[], opts)
}

/// generate_xml(XmlGeneratorArguments(), voices, title, inherited_times).
/// inherited_times: the time signature in force at the end of the previous page, per
/// part, for a page that continues a score (last_time_signatures of the previous page's
/// file). A part that doesn't start with a time signature continues in it, instead of
/// one inferred from its measure lengths. (homr's large_page, metronome and tempo
/// arguments aren't ported: they're off unless asked for on its command line.)
pub fn generate_xml_inherited(
    voices: &[Vec<Symbol>],
    title: &str,
    inherited_times: &[Option<TimeSignature>],
    opts: XmlOptions,
) -> XmlResult<String> {
    let mut t = Tree::default();
    let root = t.el("score-partwise", &[("version", "4.0")]);
    let work = t.sub(root, "work", &[]);
    t.sub_text(work, "work-title", title);
    let ident = t.sub(root, "identification", &[]);
    let enc = t.sub(ident, "encoding", &[]);
    t.sub_text(enc, "software", "homr");
    t.sub(root, "defaults", &[]);
    let mut parts: Vec<Part> = voices
        .iter()
        .enumerate()
        .map(|(index, staff)| {
            Part::new(
                format!("P{}", index + 1),
                staff.iter().any(|s| is_lower(&s.position)),
            )
        })
        .collect();
    build_part_list(&mut t, root, &parts);
    for (index, (part, staff)) in parts.iter_mut().zip(voices).enumerate() {
        let inherited = inherited_times.get(index).cloned().flatten();
        PartBuilder::new(staff, part, inherited, opts.note_comments).build()?;
        passes::complete(part)?;
    }
    passes::shorten_measure_rests_in_pickup(&mut parts);
    for part in &parts {
        let xml = write_part(&mut t, part);
        t.append(root, xml);
    }
    Ok(to_document(&t, root))
}

/// Single-staff parts are a voice, two-staff parts a piano.
fn build_part_list(t: &mut Tree, root: usize, parts: &[Part]) {
    let pl = t.sub(root, "part-list", &[]);
    for (i, part) in parts.iter().enumerate() {
        let id = &part.id;
        let (name, sound, program) = if part.has_two_staves {
            ("Piano", "keyboard.piano", 1)
        } else {
            ("Voice", "voice", 54)
        };
        let sp = t.sub(pl, "score-part", &[("id", id)]);
        t.sub_text(sp, "part-name", name);
        let si = t.sub(sp, "score-instrument", &[("id", &format!("{id}-I1"))]);
        t.sub_text(si, "instrument-name", name);
        t.sub_text(si, "instrument-sound", sound);
        let mi = t.sub(sp, "midi-instrument", &[("id", &format!("{id}-I1"))]);
        t.sub_text(mi, "midi-channel", &(i + 1).to_string());
        t.sub_text(mi, "midi-program", &program.to_string());
        t.sub_text(mi, "volume", "100");
        t.sub_text(mi, "pan", "0");
    }
}

/// last_time_signatures: the last time signature of each part of a file this generator
/// wrote, e.g. to continue a score on the next page (generate_xml_inherited).
pub fn last_time_signatures(xml: &str) -> Vec<Option<TimeSignature>> {
    fn text(element: &str, tag: &str) -> String {
        // findtext(tag, ""): the generator writes <beats>..</beats> without attributes
        let open = format!("<{tag}>");
        match element.find(&open) {
            Some(at) => {
                let rest = &element[at + open.len()..];
                unescape(&rest[..rest.find('<').unwrap_or(rest.len())])
            }
            None => String::new(),
        }
    }
    fn unescape(s: &str) -> String {
        s.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&amp;", "&")
    }
    let mut result = Vec::new();
    for part in xml.split("<part id=").skip(1) {
        let part = part.split("</part>").next().unwrap_or(part);
        let last = part.rfind("<time>").map(|at| {
            let time = &part[at..];
            &time[..time.find("</time>").unwrap_or(time.len())]
        });
        result.push(last.map(|time| (text(time, "beats"), text(time, "beat-type"))));
    }
    result
}
