"""Leave-one-sensor-out SIVED split: every image of the held-out sensor goes to test; the other sensors keep
their scene-grouped train / val assignment and their scene-split test images move to train (the test set is
the held-out sensor only, so they cannot leak).  The held-out sensor is never seen in training -> the closest
stand-in SIVED offers for "new data from a different sensor".
    python scripts/make_loso_split.py MiniSAR   # -> configs/splits/sived_loso_minisar{.json,_scene_trainval.txt}
"""
import json
import sys
from collections import Counter
from pathlib import Path

held = sys.argv[1]
src = Path(sys.argv[2] if len(sys.argv) > 2 else "configs/splits/sived_scene_split.json")
split = json.loads(src.read_text())
sensors = {k.split("_")[0] for k in split}
assert held in sensors, f"{held} not in {sorted(sensors)}"
out = {k: "test" if k.split("_")[0] == held else ("train" if v == "test" else v) for k, v in sorted(split.items())}
dst = src.parent / f"sived_loso_{held.lower()}.json"
with open(dst, "w", newline="\n") as f:
    f.write(json.dumps(out, indent=1) + "\n")
# held-out images the scene-split models trained on: excluded in the {scene_test} subset of the LOSO bench, so
# the scene-split models (reference) are compared only on images they did not see
seen = [k for k, v in sorted(split.items()) if k.split("_")[0] == held and v != "test"]
with open(dst.with_name(f"sived_loso_{held.lower()}_scene_trainval.txt"), "w", newline="\n") as f:
    f.write("# held-out-sensor images in train/val of the scene split\n" + "".join(k + "\n" for k in seen))
print(dst, sorted(Counter((k.split("_")[0], v) for k, v in out.items()).items()), "| scene train/val:", len(seen))
