"""Few-shot splits for the leave-one-sensor-out test: how many labelled images of a NEW sensor are needed?

Starts from the LOSO split (scripts/make_loso_split.py: every image of the held-out sensor is test) and moves
k held-out-sensor images to train, for each k in --ks.  The k images come from k DIFFERENT scenes (clusters of
overlapping chips from configs/splits/sived_overlap_report.json), never from the scene-split test scenes, and
the selections are nested (the 5 images are part of the 10, the 10 of the 20).

Fair test images (written to ..._fewshot_exclude.txt as an exclusion list for the bench ``subsets``): every
held-out-sensor image whose scene shares no ground with ANY selected image (largest k) - the scene-split test
images plus the untouched scenes.  So all k (and k = 0) are compared on the same images, none of which shares
ground with a labelled image.

    python scripts/make_fewshot_split.py MiniSAR --ks 5 10 20 --seed 0
    # -> configs/splits/sived_loso_minisar_k{5,10,20}.json, sived_loso_minisar_fewshot_exclude.txt
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("held")
ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--scene-split", default="configs/splits/sived_scene_split.json")
ap.add_argument("--overlap", default="configs/splits/sived_overlap_report.json")
a = ap.parse_args()

d = Path(a.scene_split).parent
scene = json.loads(Path(a.scene_split).read_text())
loso = json.loads((d / f"sived_loso_{a.held.lower()}.json").read_text())
imgs = sorted((k for k in scene if k.split("_")[0] == a.held), key=lambda s: int(s.split("_")[1]))

# scenes = connected components of overlapping chips (same as the scene split)
parent = {k: k for k in imgs}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for p in json.loads(Path(a.overlap).read_text())["pairs"]:
    if p["a"] in parent and p["b"] in parent:
        parent[find(p["a"])] = find(p["b"])
clusters = defaultdict(list)
for k in imgs:
    clusters[find(k)].append(k)
pool = sorted((c for c in clusters.values() if all(scene[k] != "test" for k in c)), key=lambda c: c[0])
kmax = max(a.ks)
assert kmax <= len(pool), f"only {len(pool)} non-test scenes for k={kmax}"
rng = random.Random(a.seed)
rng.shuffle(pool)
chosen = [rng.choice(sorted(c)) for c in pool[:kmax]]  # one image per scene, nested by order

for k in sorted(a.ks):
    out = dict(loso)
    for s in chosen[:k]:
        out[s] = "train"
    dst = d / f"sived_loso_{a.held.lower()}_k{k}.json"
    with open(dst, "w", newline="\n") as f:
        f.write(json.dumps(dict(sorted(out.items())), indent=1) + "\n")
    print(dst, "train images of", a.held, ":", chosen[:k])

touched = {s for c in pool[:kmax] for s in c}
fair = [k for k in imgs if k not in touched]
with open(d / f"sived_loso_{a.held.lower()}_fewshot_exclude.txt", "w", newline="\n") as f:
    f.write(f"# {a.held} images sharing a scene with the few-shot training images (k <= {kmax}, seed {a.seed}); "
            f"{len(fair)} fair test images remain\n" + "".join(k + "\n" for k in sorted(touched)))
print(f"{len(clusters)} scenes, {len(pool)} outside the scene test; fair test images: {len(fair)} "
      f"({sum(scene[k] == 'test' for k in fair)} scene-split test + {sum(scene[k] != 'test' for k in fair)} untouched)")
