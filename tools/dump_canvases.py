"""python tools/dump_canvases.py <homr dir> <out dir> <page images...>
The staff images (the 256 x 1280 canvases the transformer reads) homr cuts from each page,
natively, in the order it reads them: <out dir>/<page>/canvas-<i>.bin (uint8) and canvases.json.
The transformer itself is replaced by a stand-in which reads nothing, so this is quick.
`check_pages` feeds these to the Rust encoder and compares its own staff images with them.

Also homr's page side, step by step, in systems.json: the single staffs
(detect_single_staffs), the staff pieces model (pairs, features, probabilities) and the
staffs it joins, the staff relation model (pairs, probabilities) and the systems it groups,
the systems after repair_systems (what parse_staffs reads), the region each staff image is
cut from, and homr's error if it stops. CROPS=1 also writes the models' inputs
(crops-h.bin, crops-v.bin: float32, pairs x 5 x 40 x 192 and pairs x 5 x 96 x 96)."""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from homr_setup import config, load

main = load(os.path.abspath(sys.argv[1]))
import homr.staff_parsing as sp  # noqa: E402
import homr.staff_relations as sr  # noqa: E402
from homr.music_xml_generator import XmlGeneratorArguments  # noqa: E402

out = sys.argv[2]
seen = []
record = {}
crops = {}


def staff_json(s):
    return {"grid": [[float(p.x), [float(y) for y in p.y], float(p.angle)] for p in s.grid],
            "grand": bool(s.is_grandstaff)}


def systems_json(systems):
    return [{"staffs": [staff_json(s) for s in ms.staffs], "certain": bool(ms.certain)} for ms in systems]


def stand_in(staff_image, staff, config):
    seen.append(np.ascontiguousarray(staff_image, dtype=np.uint8))
    return []


def wrap(module, name, spy):
    original = getattr(module, name)
    setattr(module, name, lambda *a, **k: spy(original, *a, **k))


def single_spy(original, *a, **k):
    result = original(*a, **k)
    record["single"] = [staff_json(s) for s in result.staffs]
    return result


def horizontal_inputs_spy(original, page, scale, staffs, pairs):
    c, f = original(page, scale, staffs, pairs)
    crops["h"] = c
    record["horizontal"] = {"pairs": [list(p) for p in pairs], "features": f.tolist(), "scale": scale}
    return c, f


def join_spy(original, staffs, pairs, probabilities):
    result = original(staffs, pairs, probabilities)
    record["horizontal"]["probabilities"] = np.asarray(probabilities).tolist()
    return result


def join_model_spy(original, predictions, staffs):
    result = original(predictions, staffs)
    record["joined"] = [staff_json(s) for s in result]
    return result


def page_inputs_spy(original, predictions, staffs):
    pairs, c = original(predictions, staffs)
    crops["v"] = c
    record["vertical"] = {"pairs": [list(p) for p in pairs]}
    return pairs, c


def group_spy(original, staffs, pairs, probabilities):
    result = original(staffs, pairs, probabilities)
    record["vertical"]["probabilities"] = np.asarray(probabilities).tolist()
    record["grouped"] = systems_json(result)
    return result


def repair_spy(original, debug, systems):
    result = original(debug, systems)
    record["repaired"] = systems_json(result)
    return result


def region_spy(original, staff, regions):
    result = original(staff, regions)
    record.setdefault("regions", []).append([int(v) for v in result])
    return result


sp.parse_staff_tromr = stand_in
wrap(main, "detect_single_staffs", single_spy)
wrap(sr, "horizontal_inputs", horizontal_inputs_spy)
wrap(sr, "join_staff_pieces", join_spy)
wrap(sr, "join_pieces_with_model", join_model_spy)
wrap(sr, "page_inputs", page_inputs_spy)
wrap(sr, "group_staffs", group_spy)
wrap(main, "repair_systems", repair_spy)
wrap(sp, "_calculate_region", region_spy)
cfg = config(main)
for path in sys.argv[3:]:
    name = os.path.splitext(os.path.basename(path))[0]
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    del seen[:]
    record.clear()
    crops.clear()
    # homr writes its MusicXML (and a teaser image) next to the image it is given: work on a copy
    copy = os.path.join(d, os.path.basename(path))
    shutil.copyfile(path, copy)
    try:
        main.process_image(copy, cfg, XmlGeneratorArguments(False, None, None))
    except Exception as e:  # nothing was read, or homr fails on the page: the canvases it did cut are kept
        record["error"] = str(e).splitlines()[-1] if str(e) else type(e).__name__
        record["error_type"] = type(e).__name__
        print(name, "homr stopped:", record["error"], flush=True)
    for leftover in os.listdir(d):  # the image copy, homr's output, canvases of an earlier run
        os.remove(os.path.join(d, leftover))
    for i, canvas in enumerate(seen):
        canvas.tofile(os.path.join(d, f"canvas-{i}.bin"))
    json.dump({"canvases": [list(c.shape) for c in seen]}, open(os.path.join(d, "canvases.json"), "w"))
    json.dump(record, open(os.path.join(d, "systems.json"), "w"))
    if os.environ.get("CROPS"):
        for key, c in crops.items():
            np.ascontiguousarray(c, dtype=np.float32).tofile(os.path.join(d, f"crops-{key}.bin"))
    print(name, len(seen), flush=True)
