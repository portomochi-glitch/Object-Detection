"""Harmonise the labelled TEST images of a dataset config (src/sarvd/harmonize.py) and write a test manifest that
points to the harmonised images, so ``sarvd bench`` / ``sarvd eval`` measure what harmonisation buys on a new
sensor.  Labels are not used by the harmonisation (geometry is unchanged, so the original labels still apply).

    python scripts/harmonize_testset.py -c configs/colab_loso_minisar.yaml --sources MiniSAR \
        --out /content/data/processed/loso_minisar_harm_image --ref-sensor FARAD --anchor image
    # bench: engine entry  cfg: {data: {root: /content/data/processed/loso_minisar_harm_image}}

Use a ``--ref-sensor`` the model was trained on (leave-one-sensor-out: never the held-out sensor, and not
``all``, which contains it).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from sarvd.config import load_config
from sarvd.datasets import get_items
from sarvd.harmonize import harmonize

ap = argparse.ArgumentParser()
ap.add_argument("-c", "--config", required=True)
ap.add_argument("-o", "--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides")
ap.add_argument("--sources", nargs="+", required=True, help="source prefixes to harmonise, e.g. MiniSAR")
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="configs/harmonize/sived_reference.json")
ap.add_argument("--ref-sensor", default="FARAD", choices=["all", "FARAD", "MiniSAR", "MSTAR"])
ap.add_argument("--anchor", default="image", choices=["image", "dataset"])
ap.add_argument("--target-spacing", default="auto")
ap.add_argument("--kind", default="auto", choices=["auto", "complex", "amplitude", "db", "display"])
a = ap.parse_args()

cfg = load_config(a.config, a.set)
items = [it for src in cfg["data"]["sources"] for it in get_items(src) if it.split == "test"]
sel = [it for it in items if any(it.source.startswith(s) for s in a.sources)]
if not sel:
    raise SystemExit(f"no test images of {a.sources} in {a.config}")
sps = Counter(it.spacing for it in sel)
if len(sps) != 1 or None in sps:
    raise SystemExit(f"harmonise one pixel spacing at a time, got {dict(sps)}")
sp = next(iter(sps))
out = Path(a.out)
rep = harmonize([str(it.image) for it in sel], a.ref, out, pixel_spacing=sp, kind=a.kind,
                target_spacing=a.target_spacing, ref_sensor=a.ref_sensor, anchor_mode=a.anchor)
man = []
for it in sel:
    d = it.to_dict()
    d["image"] = str(out / "images" / f"{it.image.stem}.png")
    assert Path(d["image"]).exists(), d["image"]
    man.append(d)
(out / "test_manifest.json").write_text(json.dumps(man, indent=1))
print(f"{len(man)} harmonised test images -> {out / 'test_manifest.json'} | detector spacing chosen: "
      f"{rep['detector_spacing']:g} m | verdicts: {rep['compare']['verdict']}")
