//! homr/music_xml/tokens.py: the tokens of a part as groups of symbols which start
//! together, each with its start in the measure, and the division and measure lengths
//! found from them.

use crate::rational::Frac;
use crate::tokens::{sort_token_chords, Symbol};

/// (beats, beat type) as text, e.g. ("3", "4")
pub type TimeSignature = (String, String);

pub fn is_timed(symbol: &Symbol) -> bool {
    symbol.rhythm.starts_with("note") || symbol.rhythm.starts_with("rest")
}

/// In whole notes, 0 for grace notes.
pub fn length(symbol: &Symbol) -> Frac {
    symbol.duration().fraction
}

#[derive(Clone, Debug)]
pub struct SymbolChord {
    pub symbols: Vec<Symbol>,
    /// in whole notes from the start of the measure
    pub start: Frac,
}

impl SymbolChord {
    pub fn new(symbols: Vec<Symbol>) -> SymbolChord {
        SymbolChord {
            symbols,
            start: Frac::ZERO,
        }
    }
    pub fn rhythm(&self) -> &str {
        self.symbols
            .first()
            .map(|s| s.rhythm.as_str())
            .unwrap_or("")
    }
    pub fn is_barline(&self) -> bool {
        self.rhythm().contains("barline") || self.rhythm().contains("repeat")
    }
    pub fn is_notes(&self) -> bool {
        !self.symbols.is_empty() && is_timed(&self.symbols[0]) && !self.is_multi_rest()
    }
    pub fn is_multi_rest(&self) -> bool {
        self.symbols.len() == 1 && self.rhythm().starts_with("rest") && self.rhythm().ends_with('m')
    }
    /// Notes and rests which take time, grace notes don't.
    pub fn timed(&self) -> Vec<&Symbol> {
        self.symbols
            .iter()
            .filter(|s| is_timed(s) && length(s) > Frac::ZERO)
            .collect()
    }
    pub fn into_positions(&self) -> Vec<SymbolChord> {
        let mut keys: Vec<&str> = Vec::new();
        let mut buckets: Vec<Vec<Symbol>> = Vec::new();
        for symbol in &self.symbols {
            match keys.iter().position(|k| *k == symbol.position) {
                Some(i) => buckets[i].push(symbol.clone()),
                None => {
                    keys.push(&symbol.position);
                    buckets.push(vec![symbol.clone()]);
                }
            }
        }
        let mut chords: Vec<SymbolChord> = buckets
            .into_iter()
            .map(|symbols| SymbolChord {
                symbols,
                start: self.start,
            })
            .collect();
        // Voices of only rests go first
        chords.sort_by_key(|c| !c.symbols.iter().all(|s| s.rhythm.starts_with("rest")));
        chords
    }
}

/// Groups with their start times.
pub fn group_into_chords(voice: &[Symbol]) -> Vec<SymbolChord> {
    let groups: Vec<SymbolChord> = sort_token_chords(voice)
        .into_iter()
        .map(SymbolChord::new)
        .collect();
    let mut groups = split_mixed_chords(groups);
    set_start_times(&mut groups);
    groups
}

/// Tokens say which notes start together, not when. A group starts when the earliest
/// still-sounding note ends (that is how training data is grouped), but not before the
/// earlier notes of its own positions (voices) have ended.
fn set_start_times(groups: &mut [SymbolChord]) {
    let mut time = Frac::ZERO;
    let mut sounding: Vec<Frac> = Vec::new();
    let mut voice_free: Vec<(String, Frac)> = Vec::new();
    for group in groups.iter_mut() {
        if group.is_barline() {
            group.start = time;
            time = Frac::ZERO;
            sounding.clear();
            voice_free.clear();
            continue;
        }
        let timed: Vec<Symbol> = if group.is_notes() {
            group.timed().into_iter().cloned().collect()
        } else {
            vec![]
        };
        let free_of = |position: &str, voice_free: &[(String, Frac)]| {
            voice_free
                .iter()
                .find(|(p, _)| p == position)
                .map(|(_, f)| *f)
                .unwrap_or(Frac::ZERO)
        };
        let free = timed
            .iter()
            .map(|s| free_of(&s.position, &voice_free))
            .max()
            .unwrap_or(Frac::ZERO);
        time = time.max(free);
        sounding.retain(|end| *end > time);
        group.start = time;
        if timed.is_empty() {
            continue;
        }
        // A position can hold notes of different lengths, the shortest one frees it
        let mut by_length: Vec<&Symbol> = timed.iter().collect();
        // sorted(timed, key=length, reverse=True): stable, the longest first
        by_length.sort_by_key(|s| std::cmp::Reverse(length(s)));
        for symbol in by_length {
            let free = time + length(symbol);
            match voice_free.iter_mut().find(|(p, _)| *p == symbol.position) {
                Some(entry) => entry.1 = free,
                None => voice_free.push((symbol.position.clone(), free)),
            }
        }
        sounding.extend(timed.iter().map(|s| time + length(s)));
        time = *sounding.iter().min().unwrap();
        sounding.retain(|end| *end > time);
    }
}

const BEFORE_NOTES_ORDER: [&str; 3] = ["clef", "keySignature", "timeSignature"];

/// The transformer sometimes joins a clef, key, time signature or barline to a chord
/// of notes, e.g. a clef change in one staff on the beat where the other staff plays.
/// Split it: clefs, keys and time signatures go before the notes (in the order they
/// have at the start of a line), barlines and repeats after them.
fn split_mixed_chord(symbols: &[Symbol]) -> Vec<Vec<Symbol>> {
    let notes: Vec<Symbol> = symbols.iter().filter(|s| is_timed(s)).cloned().collect();
    if notes.is_empty() || notes.len() == symbols.len() {
        return vec![symbols.to_vec()];
    }
    let others: Vec<&Symbol> = symbols.iter().filter(|s| !is_timed(s)).collect();
    let is_after = |s: &Symbol| s.rhythm.contains("barline") || s.rhythm.contains("repeat");
    let mut before: Vec<(&str, Vec<Symbol>)> = Vec::new();
    for s in &others {
        if is_after(s) {
            continue;
        }
        let kind = s
            .rhythm
            .split('_')
            .next()
            .unwrap()
            .split('/')
            .next()
            .unwrap();
        match before.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, v)) => v.push((*s).clone()),
            None => before.push((kind, vec![(*s).clone()])),
        }
    }
    let rank = |kind: &str| {
        BEFORE_NOTES_ORDER
            .iter()
            .position(|k| *k == kind)
            .unwrap_or(BEFORE_NOTES_ORDER.len())
    };
    before.sort_by_key(|(k, _)| rank(k)); // stable
    let mut parts: Vec<Vec<Symbol>> = before.into_iter().map(|(_, v)| v).collect();
    parts.push(notes);
    parts.extend(
        others
            .iter()
            .filter(|s| is_after(s))
            .map(|s| vec![(*s).clone()]),
    );
    parts
}

pub fn split_mixed_chords(groups: Vec<SymbolChord>) -> Vec<SymbolChord> {
    let mut result: Vec<SymbolChord> = Vec::new();
    let mut split_barline = false;
    for group in groups {
        let parts = split_mixed_chord(&group.symbols);
        if split_barline && group.is_barline() && parts.len() == 1 {
            // The barline split off the previous chord and this one are the same barline:
            // keep one, preferring a repeat or double barline over a plain barline.
            if group.rhythm() == "barline" && result.last().unwrap().rhythm() != "barline" {
                split_barline = false;
                continue;
            }
            result.pop();
        }
        let n = parts.len();
        result.extend(parts.into_iter().map(SymbolChord::new));
        split_barline = n > 1 && result.last().unwrap().is_barline();
    }
    result
}

fn lcm(a: i64, b: i64) -> i64 {
    let (mut x, mut y) = (a.abs(), b.abs());
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a * b).abs() / x
}

/// np.median of fractions (the mean of the two middle ones for an even count).
pub fn median(mut v: Vec<Frac>) -> Frac {
    v.sort();
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / Frac::int(2)
    }
}

/// The division, one measure length per time signature, estimated from the measures
/// up to the next time signature, and the length of the measures before the first time
/// signature. Measures before the first one also count towards it.
pub fn division_and_measure_lengths(groups: &[SymbolChord]) -> (i64, Vec<Frac>, Frac) {
    let mut lengths = vec![Frac::new(1, 4)];
    for g in groups.iter().filter(|g| g.is_notes()) {
        lengths.extend(g.timed().into_iter().map(length));
    }
    let division = lengths.iter().fold(1, |c, d| lcm(c, d.d));
    let mut segments: Vec<Vec<Frac>> = vec![vec![]];
    let mut leading: Vec<Frac> = Vec::new();
    let mut has_time_signature = false;
    let mut end = Frac::ZERO;
    for group in groups {
        if group.rhythm().starts_with("timeSignature") {
            if end > Frac::ZERO {
                segments.last_mut().unwrap().push(end);
                end = Frac::ZERO;
            }
            if has_time_signature {
                segments.push(vec![]);
            } else {
                leading = segments[0].clone();
            }
            has_time_signature = true;
        } else if group.is_barline() {
            if end > Frac::ZERO {
                segments.last_mut().unwrap().push(end);
            }
            end = Frac::ZERO;
        } else if group.is_notes() {
            for s in group.timed() {
                end = end.max(group.start + length(s));
            }
        }
    }
    if end > Frac::ZERO {
        segments.last_mut().unwrap().push(end);
    }
    let all_measures: Vec<Frac> = segments.iter().flatten().copied().collect();
    if all_measures.is_empty() {
        return (division, vec![Frac::int(1); segments.len()], Frac::int(1));
    }
    // A time signature without measures after it, e.g. a courtesy one at the end of a
    // system, belongs to the measures of the next one
    let mut result = Vec::new();
    let mut following = median(all_measures);
    for segment in segments.iter().rev() {
        if !segment.is_empty() {
            following = median(segment.clone());
        }
        result.push(following);
    }
    result.reverse();
    let leading_length = if leading.is_empty() {
        result[0]
    } else {
        median(leading)
    };
    (division, result, leading_length)
}

/// round(fraction): to the nearest integer, half to even.
fn round_half_even(f: Frac) -> i64 {
    let floor = f.n.div_euclid(f.d);
    let twice_rest = 2 * f.n.rem_euclid(f.d);
    if twice_rest < f.d || (twice_rest == f.d && floor % 2 == 0) {
        floor
    } else {
        floor + 1
    }
}

/// Python's int() of a token's digits.
pub fn py_int(text: &str) -> Result<i64, String> {
    text.trim()
        .parse::<i64>()
        .map_err(|_| format!("ValueError: invalid literal for int() with base 10: '{text}'"))
}

/// Beats and beat type of a time signature token, e.g. timeSignature3/4. Without a
/// numerator, e.g. timeSignature/4, the beats come from the measure length. If it's no
/// whole number of beats, the beat type gets smaller, so that the measures still fit.
pub fn time_signature_of(rhythm: &str, measure_length: Frac) -> Result<(i64, i64), String> {
    let rest = rhythm.strip_prefix("timeSignature").unwrap_or(rhythm);
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.len() != 2 {
        return Err(format!(
            "ValueError: expected 2 values to unpack, got {}",
            parts.len()
        ));
    }
    let (numerator, denominator) = (parts[0], py_int(parts[1])?);
    if !numerator.is_empty() {
        return Ok((py_int(numerator)?, denominator));
    }
    for candidate in [denominator, 2 * denominator, 4 * denominator] {
        let beats = measure_length * Frac::int(candidate);
        if beats.d == 1 && candidate <= 16 {
            return Ok((beats.trunc().max(1), candidate));
        }
    }
    // An unusual length, likely a wrong estimate
    Ok((
        round_half_even(measure_length * Frac::int(denominator)).max(1),
        denominator,
    ))
}

/// Whether a time signature comes before the first note, rest or barline.
pub fn starts_with_time_signature(groups: &[SymbolChord]) -> bool {
    for group in groups {
        let rhythm = group.rhythm();
        if rhythm.starts_with("timeSignature") {
            return true;
        }
        if rhythm.starts_with("note")
            || rhythm.starts_with("rest")
            || rhythm.starts_with("measureRest")
            || group.is_barline()
        {
            return false;
        }
    }
    false
}

pub fn time_signature_length(time: Option<&TimeSignature>) -> Option<Frac> {
    let (beats, beat_type) = time?;
    let (Ok(beats), Ok(beat_type)) = (py_int(beats), py_int(beat_type)) else {
        return None;
    };
    if beat_type == 0 {
        return None;
    }
    let result = Frac::new(beats, beat_type);
    (result > Frac::ZERO).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_half_to_even() {
        assert_eq!(round_half_even(Frac::new(5, 2)), 2);
        assert_eq!(round_half_even(Frac::new(7, 2)), 4);
        assert_eq!(round_half_even(Frac::new(7, 3)), 2);
        assert_eq!(round_half_even(Frac::new(8, 3)), 3);
    }

    #[test]
    fn time_signature_without_numerator_fits_the_measures() {
        assert_eq!(
            time_signature_of("timeSignature/4", Frac::new(3, 4)),
            Ok((3, 4))
        );
        assert_eq!(
            time_signature_of("timeSignature/4", Frac::new(3, 8)),
            Ok((3, 8))
        );
        assert_eq!(
            time_signature_of("timeSignature6/8", Frac::new(1, 1)),
            Ok((6, 8))
        );
    }
}
