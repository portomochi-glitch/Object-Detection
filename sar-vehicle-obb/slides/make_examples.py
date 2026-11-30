"""Example detection pictures for the deck, rendered from the detections the benchmarks saved.

    python slides/make_examples.py --runs "D:/My Drive/sarvd_runs" --sived <SIVED root> --harm <harmonised MiniSAR dir>         --farad FARAD_606 --minisar MiniSAR_74 [--scan]

Every panel: green = detection matching a labelled vehicle (rotated IoU >= 0.5), orange = false detection,
red = missed vehicle; detections at the operating threshold (0.25).  ``--scan`` prints per-image counts so a
TYPICAL image can be chosen (the change on the shown image should be close to the median change), not the best one.
Artifact images are regenerated exactly as in the benchmark (same scenario seed per image).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from sarvd.artifacts import apply_scenario  # noqa: E402
from sarvd.labels import read_dota  # noqa: E402

CONF, IOU = 0.25, 0.5
GREEN, ORANGE, RED = (40, 200, 60), (255, 150, 0), (235, 40, 40)
NAVY = "#0B1F33"
SCENE_BENCH = "scene_robust/bench/20261129-103749"
STRESS = "scene_robust/stress/20261129-110043"
ADAPT = "minisar_adapt/bench/20261129-234439"


def gt_of(sived: Path, stem: str):
    f = next(sived.glob(f"ImageSets/labelTxt/*/{stem}.txt"))
    return read_dota(f)[0], next(sived.glob(f"ImageSets/images/*/{stem}.jpg"))


def dets_of(path: Path):
    polys, scores = [], []
    for ln in path.read_text().splitlines():
        p = ln.split()
        if len(p) >= 10:
            polys.append(np.array(p[:8], float).reshape(4, 2))
            scores.append(float(p[-1]))
    keep = [i for i, s in enumerate(scores) if s >= CONF]
    order = sorted(keep, key=lambda i: -scores[i])
    return [polys[i] for i in order]


def match(dets, gts):
    """Greedy (score order) rotated-IoU matching -> tp flags per detection, found flags per gt."""
    G = [Polygon(g).buffer(0) for g in gts]
    found, tp = [False] * len(gts), []
    for d in dets:
        D = Polygon(d).buffer(0)
        best, bi = 0.0, -1
        for j, g in enumerate(G):
            if not found[j] and D.intersects(g):
                iou = D.intersection(g).area / max(D.union(g).area, 1e-9)
                if iou > best:
                    best, bi = iou, j
        if best >= IOU:
            found[bi] = True
            tp.append(True)
        else:
            tp.append(False)
    return tp, found


def render(u8, dets, gts, up=2):
    tp, found = match(dets, gts)
    vis = cv2.cvtColor(cv2.resize(u8, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2RGB)
    for g, f in zip(gts, found):
        if not f:
            cv2.polylines(vis, [np.round(g * up).astype(np.int32)], True, RED, 2, cv2.LINE_AA)
    for d, t in zip(dets, tp):
        cv2.polylines(vis, [np.round(d * up).astype(np.int32)], True, GREEN if t else ORANGE, 2, cv2.LINE_AA)
    return vis, sum(found), len(gts), len(tp) - sum(tp)


def counts(dets, gts):
    tp, found = match(dets, gts)
    return sum(found), len(gts), len(tp) - sum(tp)


def figure(panels, out: Path, cols=None, title_size=13, caption_size=12):
    """panels: list of (title, rgb image, (found, n_gt, fp)) laid out in a grid."""
    plt.rcParams["font.family"] = "Calibri"
    cols = cols or len(panels)
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.55 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (t, im, (f, n, fp)) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(t, fontsize=title_size, color=NAVY, fontweight="bold", pad=4)
        ax.text(0.5, -0.02, f"found {f} of {n}   ·   {fp} false", transform=ax.transAxes, ha="center", va="top",
                fontsize=caption_size, color=NAVY)
    fig.tight_layout(pad=0.4, h_pad=0.4 + caption_size / 4, w_pad=0.6)
    fig.savefig(out, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", out)


def scan(runs: Path, sived: Path, a):
    excl = {s.strip() for s in Path("configs/splits/sived_loso_minisar_fewshot_exclude.txt").read_text().splitlines()
            if s.strip() and not s.startswith("#")}
    fair = sorted(p.stem for p in (runs / ADAPT / "yolo26s_fs20/accuracy_0.25/dets").glob("MiniSAR_*.txt")
                  if p.stem not in excl)
    print("MiniSAR fair images: stem  n_gt | found as-is / +5 / +20 | false as-is / +5 / +20")
    for s in fair:
        g, _ = gt_of(sived, s)
        r = [counts(dets_of(runs / ADAPT / m / "accuracy_0.25/dets" / f"{s}.txt"), g.polys)
             for m in ("yolo26s_loso_robust", "yolo26s_fs5", "yolo26s_fs20")]
        print(f"  {s:12s} {len(g.polys):3d} | {r[0][0]:3d} {r[1][0]:3d} {r[2][0]:3d} | {r[0][2]:3d} {r[1][2]:3d} {r[2][2]:3d}")
    scene = json.loads(Path("configs/splits/sived_scene_split.json").read_text())
    print("FARAD scene-test images: stem n_gt | future_sensor found baseline / robust | false")
    for s in sorted(k for k, v in scene.items() if v == "test" and k.startswith("FARAD")):
        g, _ = gt_of(sived, s)
        if len(g.polys) < 8:
            continue
        r = [counts(dets_of(runs / STRESS / m / "robustness/future_sensor/dets" / f"{s}.txt"), g.polys)
             for m in ("yolo26s", "yolo26s_robust")]
        print(f"  {s:12s} {len(g.polys):3d} | {r[0][0]:3d} {r[1][0]:3d} | {r[0][2]:3d} {r[1][2]:3d}")


def corrupted(sived: Path, stem: str, scenario: str):
    acfg = yaml.safe_load(Path("configs/artifacts.yaml").read_text())
    g, img = gt_of(sived, stem)
    u8 = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    if scenario == "clean":
        return u8, g.polys
    seed = zlib.crc32(f"{acfg.get('seed', 0)}:{scenario}:{img.name}".encode())
    data, g2 = apply_scenario(u8, g, acfg["scenarios"][scenario] or [], seed=seed,
                              db_range=acfg.get("display_db_range", 50.0), azimuth_axis=acfg.get("azimuth_axis", 1))
    return data, g2.polys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sived", required=True)
    ap.add_argument("--harm", default=None, help="harmonised MiniSAR dir (scripts/harmonize_testset.py --anchor image)")
    ap.add_argument("--out", default="slides/figures")
    ap.add_argument("--minisar", default="MiniSAR_55")
    ap.add_argument("--farad", default="FARAD_101")
    ap.add_argument("--blind", nargs="+", default=["MiniSAR_66", "MiniSAR_83"],
                    help="MiniSAR scene-test images for the blind-test figure (a hard and an easy one)")
    ap.add_argument("--scan", action="store_true")
    a = ap.parse_args()
    runs, sived, out = Path(a.runs), Path(a.sived), Path(a.out)
    if a.scan:
        return scan(runs, sived, a)

    # 1. clean scene-split test image, three robust detectors at 0.25 m
    u8, g = corrupted(sived, a.farad, "clean")
    panels = []
    for m, t in (("yolo26s_robust", "YOLO26s-OBB"), ("rcn_r18_robust", "RotCenterNet-R18"),
                 ("rtmdet_r_s_ft_robust", "RTMDet-s fine-tune")):
        vis, *c = render(u8, dets_of(runs / SCENE_BENCH / m / "accuracy_0.25/dets" / f"{a.farad}.txt"), g)
        panels.append((t, vis, c))
    figure(panels, out / "ex_models_clean.png")

    # 2. artifacts: baseline vs robust YOLO26s on the same image
    panels = []
    scen = [("clean", "clean"), ("sl_pslr_m10", "sidelobes -10 dB"), ("amb_m8", "ghosts -8 dB"),
            ("future_sensor", "future sensor")]
    for m, who in (("yolo26s", "baseline"), ("yolo26s_robust", "robust")):
        for sc, t in scen:
            img, g = corrupted(sived, a.farad, sc)
            sub = "accuracy_0.25" if sc == "clean" else f"robustness/{sc}"
            vis, *c = render(img, dets_of(runs / STRESS / m / sub / "dets" / f"{a.farad}.txt"), g)
            panels.append((f"{who}: {t}", vis, c))
    figure(panels, out / "ex_artifacts.png", cols=4, title_size=16, caption_size=15)

    # 3. unseen sensor: MiniSAR image sharing no ground with any labelled image
    g, img = gt_of(sived, a.minisar)
    u8 = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    panels = []
    for m, t, im in (("yolo26s_loso_robust", "never seen (as is)", u8),
                     ("yolo26s_loso_robust_harm_img", "harmonised", None),
                     ("yolo26s_fs5", "+ 5 labelled images", u8), ("yolo26s_fs20", "+ 20 labelled images", u8)):
        if im is None:
            if not a.harm:
                continue
            im = cv2.imread(str(Path(a.harm) / "images" / f"{a.minisar}.png"), cv2.IMREAD_GRAYSCALE)
        vis, *c = render(im, dets_of(runs / ADAPT / m / "accuracy_0.25/dets" / f"{a.minisar}.txt"), g.polys)
        panels.append((t, vis, c))
    figure(panels, out / "ex_minisar_fewshot.png")

    # 4. blind test: MiniSAR scene-test images, models trained without MiniSAR vs the model that saw MiniSAR
    panels = []
    for stem in a.blind:
        g, img = gt_of(sived, stem)
        u8 = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        for m, t in (("yolo26s_loso", "never seen: baseline"), ("yolo26s_loso_robust", "never seen: robust"),
                     ("yolo26s_scene_robust", "MiniSAR in training")):
            vis, *c = render(u8, dets_of(runs / ADAPT / m / "accuracy_0.25/dets" / f"{stem}.txt"), g.polys)
            panels.append((t if stem == a.blind[0] else "", vis, c))
    figure(panels, out / "ex_minisar_blind.png", cols=3, title_size=17, caption_size=16)


if __name__ == "__main__":
    main()
