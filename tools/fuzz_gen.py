"""python tools/fuzz_gen.py <homr dir> <out dir> <count> <seed>   (TRIPLETS=1: plain notes which are triplets)
(needs record_decoder.py's Python dependencies)
Random symbol lists in the shapes the transformer produces (tuplets with and without
their numbers, several voices and staffs, grace notes, dynamics, multi-measure rests,
joined clefs and barlines, changing time signatures, beams in the slur branch, octave
clefs and octave shifts, the articulation combinations of the 617 model, time signatures
with a numerator as homr's digit reader gives them, breves, empty first measures...),
run through homr's remove_duplicated_symbols, restore_unmarked_triplets and generate_xml
(some with inherited time signatures, as for the next page of a score). Each case dir
gets voices.json (the input and what the functions gave) and <name>.musicxml or error.txt."""
import io, json, os, random, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from homr_setup import load
main = load(os.path.abspath(sys.argv[1]))
import xml.etree.ElementTree as ET
from homr.transformer.vocabulary import EncodedSymbol, remove_duplicated_symbols
from homr.triplet_restoration import restore_unmarked_triplets
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
out, count, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
N = "."; E = "_"
PITCHES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "G3", "A3", "C3", "E2"]
LIFTS = [E, E, E, "#", "b", "N", "##", "bb"]
ARTS = [E, E, E, E, "staccato", "accent", "accentStrong", "fermata", "tenuto", "accent_fermata", "accentStrong_staccato", "trill", "tremolo",
        "accent_accentStrong_tremolo", "accent_arpeggiate_staccatissimo", "accent_fermata_trill", "fermata_mordent_staccato_trill",
        "fermata_staccatissimo", "mordent_staccato", "mordent_trill", "breathMark", "turn", "arpeggiate", "staccatissimo"]
SLURS = [E, E, E, E, "slurStart", "slurStop", "slurStart_slurStop"]
BEAMS = ["beamStart", "beamContinue", "beamStop"]
CLEFS_UPPER = ["clef_G2", "clef_G2", "clef_G2", "clef_G2_8vb", "clef_G2_8va", "clef_C3", "clef_C4"]
CLEFS_LOWER = ["clef_F4", "clef_F4", "clef_F4", "clef_F4_8vb", "clef_F4_8va", "clef_G2"]
PLAIN = ["4", "8", "8", "8", "16", "2", "4.", "8.", "1"]
TUPLET = ["12", "6", "24", "20", "10", "7", "18", "11"]
DYN = ["p", "mp", "mf", "f", "ff", "pp", "sfz", "fp", "empty"]
MOD = ["piu", "dolce", "poco", "sempre"]

def sym(r, pitch=N, lift=N, art=N, slur=N, pos=N):
    return EncodedSymbol(r, pitch, lift, art, slur, pos)

def note(rng, dur, pos, rest=False, grace=False):
    r = ("rest_" if rest else "note_") + dur + ("G" if grace else "")
    if rest:
        s = sym(r, E, E, E, E, pos)
    else:
        slur = rng.choice(SLURS)
        if rng.random() < 0.35:  # a beam state, alone or with a slur
            beam = rng.choice(BEAMS)
            slur = beam if slur == E else beam + "_" + slur
        s = sym(r, rng.choice(PITCHES), rng.choice(LIFTS), rng.choice(ARTS), slur, pos)
    if rng.random() < 0.5:
        s.image_coordinates = (rng.uniform(0, 3000), rng.uniform(0, 3000))
    return s

def chord(rng, symbols):
    out = []
    for i, s in enumerate(symbols):
        if i: out.append(EncodedSymbol("chord"))
        out.append(s)
    return out

def beamed_run(rng, pos, grace=False):
    """Eighths or sixteenths with beam states, as the 617 model gives them (sometimes wrong)."""
    d = rng.choice(["8", "16", "8", "8.", "12", "32"])
    n = rng.randint(2, 5)
    out = []
    for i in range(n):
        s = note(rng, d, pos, grace=grace, rest=rng.random() < 0.08)
        if s.pitch != E:
            state = "beamStart" if i == 0 else "beamStop" if i == n - 1 else "beamContinue"
            if rng.random() < 0.1:
                state = rng.choice(BEAMS)
            if rng.random() < 0.15 and pos.startswith(("upper", "lower")):  # crosses to the other staff
                s.position = rng.choice(["upper", "lower"])
            slur = s.slur.split("_")
            slurs = [p for p in slur if p not in BEAMS and p != E]
            s.slur = state + ("_" + "_".join(slurs) if slurs else "")
        out += chord(rng, [s])
    return out

def time_signature(rng):
    if rng.random() < 0.2:  # read by homr's digit reader
        return EncodedSymbol(f"timeSignature{rng.choice([2, 3, 4, 6, 9, 12])}/{rng.choice([2, 4, 8])}")
    return EncodedSymbol(f"timeSignature/{rng.choice([4, 4, 8, 2, 16, 1])}")

def make(rng):
    grand = rng.random() < 0.5
    positions = ["upper", "upper2"] + (["lower", "lower2"] if grand else [])
    voice = []
    if rng.random() < 0.1:
        voice.append(EncodedSymbol("barline"))  # an empty first measure
    elif rng.random() < 0.1:  # a short pickup
        voice += [sym("clef_G2", E, E, E, E, "upper"), EncodedSymbol("keySignature_0"), time_signature(rng)]
        voice += chord(rng, [note(rng, rng.choice(["16", "32", "8"]), "upper")])
        voice.append(EncodedSymbol("barline"))
    for line in range(rng.randint(1, 3)):
        voice += [sym(rng.choice(CLEFS_UPPER), E, E, E, E, "upper")]
        if grand:
            voice += [EncodedSymbol("chord"), sym(rng.choice(CLEFS_LOWER), E, E, E, E, "lower")]
        voice.append(EncodedSymbol(f"keySignature_{rng.randint(-7, 7)}"))
        if (line == 0 and rng.random() < 0.85) or rng.random() < 0.3:
            voice.append(time_signature(rng))
        for m in range(rng.randint(1, 5)):
            r = rng.random()
            if r < 0.07:
                voice.append(EncodedSymbol(rng.choice(["rest_2m", "rest_2m", f"rest_{rng.randint(3, 10)}m"])))
            elif r < 0.09:
                voice.append(EncodedSymbol(rng.choice(["rest_2m", "rest_1", "rest_0"])))
                voice += chord(rng, [note(rng, "4", "upper")])
            elif r < 0.12 and grand:
                voice += [sym("measureRest", pos="upper"), EncodedSymbol("chord"), sym("measureRest", pos="lower")]
            else:
                for beat in range(rng.randint(1, 6)):
                    k = rng.random()
                    pos = rng.choice(positions[:2] if k < 0.8 else positions)
                    if k < 0.25:       # a triplet or other tuplet, numbered
                        d = rng.choice(TUPLET if rng.random() < 0.3 else TUPLET[:3])
                        n = {"12": 3, "6": 3, "24": 3, "20": 5, "10": 5, "7": 7, "18": 9, "11": 11}[d]
                        for _ in range(n if rng.random() < 0.85 else rng.randint(1, n + 1)):
                            voice += chord(rng, [note(rng, d, pos, rest=rng.random() < 0.1)])
                    elif k < 0.45:     # a triplet read as plain notes (no number)
                        d = rng.choice(["8", "8", "4", "16"])
                        for _ in range(3):
                            voice += chord(rng, [note(rng, d, pos)])
                    elif k < 0.55:     # a chord of several notes
                        voice += chord(rng, [note(rng, rng.choice(PLAIN), rng.choice(positions)) for _ in range(rng.randint(2, 4))])
                    elif k < 0.62:     # grace note(s) then a note
                        voice += chord(rng, [note(rng, rng.choice(["8", "16"]), pos, grace=True, rest=rng.random() < 0.3)])
                        voice += chord(rng, [note(rng, rng.choice(PLAIN), pos)])
                    elif k < 0.68:     # a dynamic
                        d = sym("dynamic_" + rng.choice(DYN), E, E, E if rng.random() < 0.7 else "dynamic_" + rng.choice(MOD), E, rng.choice(["upper", "lower"] if grand else ["upper"]))
                        voice += chord(rng, [d])
                    elif k < 0.70:     # beamed notes
                        voice += beamed_run(rng, pos, grace=rng.random() < 0.1)
                    elif k < 0.73:     # an octave shift, or its end
                        shift = rng.choice(["octaveShift_8va", "octaveShift_8vb", "octaveShiftStop"])
                        voice += chord(rng, [sym(shift, E, E, E, E, rng.choice(["upper", "lower"] if grand else ["upper"]))])
                    elif k < 0.75:     # a clef change, a key or time change in the line
                        voice += chord(rng, [rng.choice([sym(rng.choice(CLEFS_UPPER), E, E, E, E, "upper"), sym(rng.choice(CLEFS_LOWER), E, E, E, E, "lower"),
                                                         EncodedSymbol(f"keySignature_{rng.randint(-7, 7)}"), time_signature(rng)])])
                    elif k < 0.76:     # a whole rest or breve alone
                        voice += chord(rng, [note(rng, rng.choice(["1", "0", "1"]), pos, rest=rng.random() < 0.7)])
                    elif k < 0.77:     # two voices on one altered note
                        pitch, lift = rng.choice(PITCHES), rng.choice(["#", "b", "N"])
                        pair = [note(rng, "4", "upper"), note(rng, "4", "upper2")]
                        for s in pair:
                            s.pitch, s.lift = pitch, lift
                        if rng.random() < 0.5:  # and another alter between them (upper2 comes first)
                            pair = [sym("note_4", pitch, lift, E, E, "upper2"), sym("note_2", pitch, "N" if lift != "N" else "#", E, E, "upper2"),
                                    sym("note_4", pitch, lift, E, E, "upper")]
                        voice += chord(rng, pair)
                    elif k < 0.785:    # a chord tied to the same chord
                        pitches = rng.sample(PITCHES, rng.randint(2, 3))
                        first = [sym("note_4", p, rng.choice(LIFTS), E, E, pos) for p in pitches]
                        second = [sym("note_4", p, first[i].lift, E, E, pos) for i, p in enumerate(pitches)]
                        first[0].slur, second[0].slur = "slurStart", "slurStop"
                        voice += chord(rng, first) + chord(rng, second)
                    elif k < 0.79:     # a clef or key joined to a note
                        voice += chord(rng, [note(rng, "4", "upper"), sym("clef_G2", E, E, E, E, "upper")] if rng.random() < 0.5 else [note(rng, "4", "upper"), EncodedSymbol(rng.choice(["barline", "doublebarline", "repeatEnd"]))])
                    else:
                        voice += chord(rng, [note(rng, rng.choice(PLAIN), pos, rest=rng.random() < 0.15)])
            b = rng.choice(["barline", "barline", "barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart", "voltaStart", "voltaStop", "voltaDiscontinue"])
            voice.append(EncodedSymbol(b))
        if rng.random() < 0.1:  # an octave shift continued to the end of the staff
            voice += chord(rng, [sym("octaveShift_8va", E, E, E, E, "upper")])
            voice += chord(rng, [note(rng, "4", "upper")])
        voice.append(EncodedSymbol("newline"))
    return voice

def ser(v):
    return [{"rhythm": s.rhythm, "pitch": s.pitch, "lift": s.lift, "articulation": s.articulation, "slur": s.slur,
             "position": s.position, "image_coordinates": list(s.image_coordinates) if s.image_coordinates else None} for s in v]

def attempt(fn):
    try:
        return fn(), None
    except BaseException as e:  # noqa
        return None, f"{type(e).__name__}: {e}"

def make_triplets(rng):
    """Plain notes which are really triplets, against a longer note in another voice."""
    voice = [sym("clef_G2", E, E, E, E, "upper"), EncodedSymbol("chord"), sym("clef_F4", E, E, E, E, "lower"),
             EncodedSymbol("keySignature_0"), EncodedSymbol("timeSignature/4")]
    unit = rng.choice(["8", "8", "16", "4"])
    long_ = {"8": "4", "16": "8", "4": "2"}[unit]
    for m in range(rng.randint(3, 8)):
        for beat in range(rng.randint(1, 4)):
            if rng.random() < 0.75:
                for i in range(3):
                    top = note(rng, unit, rng.choice(["upper", "upper", "upper2"]), rest=rng.random() < 0.08)
                    if i == 0:
                        voice += chord(rng, [top, note(rng, long_, "lower")])
                    else:
                        voice += chord(rng, [top])
            else:
                voice += chord(rng, [note(rng, long_, "upper"), note(rng, long_, "lower")])
        voice.append(EncodedSymbol("barline"))
    voice.append(EncodedSymbol("newline"))
    return voice

rng = random.Random(seed)
stats = {"ok": 0, "error": 0}
for n in range(count):
    d = os.path.join(out, f"fuzz-{seed}-{n}"); os.makedirs(d, exist_ok=True)
    voices = [make_triplets(rng) if os.environ.get('TRIPLETS') else make(rng) for _ in range(rng.choice([1, 1, 2]))]
    if len(voices) == 2 and rng.random() < 0.2:
        # a very short pickup in one part, nothing in the other part's first measure
        pickup = [sym("clef_G2", E, E, E, E, "upper"), EncodedSymbol("keySignature_0"), EncodedSymbol("timeSignature/4")]
        voices[0] = pickup + chord(rng, [note(rng, rng.choice(["32", "64", "16"]), "upper")]) + [EncodedSymbol("barline")] + voices[0]
        voices[1] = [EncodedSymbol("barline")] + voices[1]
    case = {"title": "", "voices": [ser(v) for v in voices]}
    inherited = None
    if rng.random() < 0.25:  # the next page of a score
        inherited = [rng.choice([None, ("3", "4"), ("2", "2"), ("6", "8"), ("4", "4"), ("0", "4"), ("", "4")]) for _ in voices]
        if rng.random() < 0.2:
            inherited = inherited[:1]
    case["inherited_times"] = inherited
    case["remove_duplicated_symbols"] = []; case["restore_unmarked_triplets"] = []
    for v in voices:
        for name, fn in (("remove_duplicated_symbols", remove_duplicated_symbols), ("restore_unmarked_triplets", restore_unmarked_triplets)):
            res, err = attempt(lambda: fn(v))
            case[name].append({"in": ser(v), "out": ser(res) if res is not None else None, "error": err})
    # generate_xml on the cleaned-up voices, as homr does, or (a quarter of the cases) on
    # the raw ones, which reach rules the clean-up hides, e.g. two notes of one pitch in
    # one position
    raw = rng.random() < 0.25
    cleaned = []
    for v in voices:
        r, e = attempt(lambda: restore_unmarked_triplets(remove_duplicated_symbols(v)))
        cleaned.append(r if r is not None and not raw else v)
    case["voices"] = [ser(v) for v in cleaned]
    def run():
        root = generate_xml(XmlGeneratorArguments(False, None, None), cleaned, "", inherited)
        buf = io.StringIO(); ET.ElementTree(root).write(buf, encoding="unicode", xml_declaration=True)
        return buf.getvalue()
    xml, err = attempt(run)
    json.dump(case, open(os.path.join(d, "voices.json"), "w"))
    if xml is not None:
        open(os.path.join(d, f"fuzz-{seed}-{n}.musicxml"), "w").write(xml); stats["ok"] += 1
    else:
        open(os.path.join(d, "error.txt"), "w").write(err); stats["error"] += 1
print(stats)
