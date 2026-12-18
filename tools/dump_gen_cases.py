"""python tools/dump_gen_cases.py <homr dir> <out dir> <page images...>
(needs record_decoder.py's Python dependencies)
Runs homr on each page and, at generate_xml, saves the voices it was given, the title,
the inherited time signatures and the MusicXML file it wrote (or error.txt if the
generator failed), so the Rust generator can be compared on the same input.

CHAIN=1 python tools/dump_gen_cases.py <homr dir> <out dir>
Makes cases for pages read as one score (main.run_homr): each page of a score continues in
the time signatures the previous page's file ends in (last_time_signatures). Runs only the
generator, on the voices saved above, in a new case dir <page>+chained, where the previous
page gives a time signature."""
import io, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from homr_setup import config, load
main = load(os.path.abspath(sys.argv[1]))
import xml.etree.ElementTree as ET
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml, last_time_signatures
from homr.transformer.vocabulary import EncodedSymbol
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
captured = {}
def ser(v):
    return [{"rhythm": s.rhythm, "pitch": s.pitch, "lift": s.lift, "articulation": s.articulation,
             "slur": s.slur, "position": s.position,
             "image_coordinates": list(s.image_coordinates) if s.image_coordinates else None} for s in v]
def de(v):
    result = []
    for s in v:
        symbol = EncodedSymbol(s["rhythm"], s["pitch"], s["lift"], s["articulation"], s["slur"], s["position"])
        if s["image_coordinates"] is not None:
            symbol.image_coordinates = tuple(s["image_coordinates"])
        result.append(symbol)
    return result

if os.environ.get("CHAIN"):
    pages = sorted(d for d in os.listdir(out) if "+" not in d and os.path.exists(os.path.join(out, d, "voices.json")))
    series = {}
    for page in pages:
        m = re.match(r"(.*)-(\d+)$", page)
        if m:
            series.setdefault(m[1], []).append((int(m[2]), page))
    made = 0
    for name, numbered in series.items():
        numbered.sort()
        for (no_before, before), (no, page) in zip(numbered, numbered[1:]):
            xml_before = os.path.join(out, before, before + ".musicxml")
            if no != no_before + 1 or not os.path.exists(xml_before):
                continue
            times = last_time_signatures(ET.parse(xml_before).getroot())
            if not any(times):
                continue
            case = json.load(open(os.path.join(out, page, "voices.json")))
            d = os.path.join(out, page + "+chained"); os.makedirs(d, exist_ok=True)
            chained = {"voices": case["voices"], "title": case["title"], "inherited_times": times,
                       "inherited_from": os.path.join("..", before, before + ".musicxml")}
            json.dump(chained, open(os.path.join(d, "voices.json"), "w"))
            try:
                root = generate_xml(XmlGeneratorArguments(False, None, None), [de(v) for v in case["voices"]], case["title"], times)
                buf = io.StringIO(); ET.ElementTree(root).write(buf, encoding="unicode", xml_declaration=True)
                open(os.path.join(d, page + "+chained.musicxml"), "w").write(buf.getvalue())
            except Exception as e:
                open(os.path.join(d, "error.txt"), "w").write(f"{type(e).__name__}: {e}")
            made += 1
    print("chained cases", made)
    sys.exit(0)

import homr.staff_parsing as sp
for name in ("remove_duplicated_symbols", "restore_unmarked_triplets"):
    def wrap(fn, name=name):
        def w(symbols, *a, **k):
            result = fn(symbols, *a, **k)
            captured.setdefault(name, []).append({"in": ser(symbols), "out": ser(result)})
            return result
        return w
    setattr(sp, name, wrap(getattr(sp, name)))
orig = main.generate_xml
def spy(args, staffs, title, inherited_times=None):
    captured["voices"] = [ser(v) for v in staffs]
    captured["title"] = title
    captured["inherited_times"] = inherited_times
    try:
        return orig(args, staffs, title, inherited_times)
    except Exception as e:
        captured["generator_error"] = f"{type(e).__name__}: {e}"
        raise
main.generate_xml = spy
cfg = config(main)
for img in sys.argv[3:]:
    name = os.path.splitext(os.path.basename(img))[0]
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "voices.json")) or os.path.exists(os.path.join(d, "homr-failed.txt")): continue
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, os.path.basename(img)); shutil.copy(img, tmp)
    captured.clear()
    try:
        main.process_image(tmp, cfg, XmlGeneratorArguments(False, None, None))
    except Exception as e:
        os.remove(tmp)
        if "generator_error" in captured:
            open(os.path.join(d, "error.txt"), "w").write(captured["generator_error"])
            json.dump(captured, open(os.path.join(d, "voices.json"), "w"))
            print(name, "GENERATOR ERROR", e, flush=True); continue
        # homr failed before the generator (e.g. no staffs): nothing to compare
        open(os.path.join(d, "homr-failed.txt"), "w").write(f"{type(e).__name__}: {e}")
        print(name, "ERROR", e, flush=True); continue
    json.dump(captured, open(os.path.join(d, "voices.json"), "w"))
    os.remove(tmp)
    print(name, "ok", flush=True)
