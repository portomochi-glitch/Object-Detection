"""DOTA-style rotated-box evaluation on full images (after tiling + merging).

AP uses exact polygon IoU (shapely), all-point interpolation (or VOC07 11-point),
``difficult`` ground truth is ignored (neither TP nor FN, matching detections are
not counted as FP).  Also reports P/R/F1 at the operating confidence threshold
and a breakdown per source (sensor / band).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import shapely

from .datasets import Item
from .geometry import to_shapely
from .io import read_image, to_uint8
from .labels import Objects, read_dota, write_dota


def _ap(rec: np.ndarray, prec: np.ndarray, use_07: bool = False) -> float:
    if use_07:
        return float(np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0 for t in np.arange(0, 1.1, 0.1)]))
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def evaluate(dets: dict[str, Objects], gts: dict[str, Objects], classes: list[str], iou_thr: float = 0.5,
             use_07: bool = False, op_conf: float = 0.25, class_map: dict | None = None) -> dict:
    """dets/gts: image_id -> Objects (pixel polys). Returns metrics dict."""
    class_map = class_map or {}
    norm = lambda n: str(class_map.get(n, class_map.get(str(n).lower(), n))).lower()  # noqa: E731
    res = {"per_class": {}}
    aps = []
    for cname in classes:
        cl = cname.lower()
        gt_geo, gt_diff, gt_used, n_pos = {}, {}, {}, 0
        for k, g in gts.items():
            m = np.array([norm(n) == cl for n in g.names], bool)
            gt_geo[k] = to_shapely(g.polys[m]) if m.any() else np.array([])
            gt_diff[k] = g.difficult[m] if m.any() else np.zeros(0, bool)
            gt_used[k] = np.zeros(int(m.sum()), bool)
            n_pos += int((~gt_diff[k]).sum())
        recs = []
        for k, d in dets.items():
            m = np.array([norm(n) == cl for n in d.names], bool)
            if not m.any():
                continue
            geo = to_shapely(d.polys[m])
            for g, s in zip(geo, d.scores[m]):
                recs.append((float(s), k, g))
        recs.sort(key=lambda r: -r[0])
        tp = np.zeros(len(recs))
        fp = np.zeros(len(recs))
        ign = np.zeros(len(recs), bool)
        for j, (s, k, g) in enumerate(recs):
            G = gt_geo.get(k, np.array([]))
            if len(G) == 0:
                fp[j] = 1
                continue
            inter = shapely.area(shapely.intersection(g, G))
            iou = inter / np.maximum(shapely.area(g) + shapely.area(G) - inter, 1e-9)
            b = int(np.argmax(iou))
            if iou[b] >= iou_thr:
                if gt_diff[k][b]:
                    ign[j] = True
                elif not gt_used[k][b]:
                    tp[j], gt_used[k][b] = 1, True
                else:
                    fp[j] = 1
            else:
                fp[j] = 1
        keep = ~ign
        scores = np.array([r[0] for r in recs])[keep] if recs else np.zeros(0)
        tp, fp = tp[keep], fp[keep]
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        rec = ctp / max(n_pos, 1)
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        ap = _ap(rec, prec, use_07) if len(tp) else 0.0
        at = scores >= op_conf
        TP, FP = int(tp[at].sum()), int(fp[at].sum())
        P = TP / max(TP + FP, 1)
        R = TP / max(n_pos, 1)
        f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        bi = int(np.argmax(f1s)) if len(f1s) else 0
        res["per_class"][cname] = dict(
            AP=ap, n_gt=n_pos, n_det=int(len(tp)), precision=P, recall=R, F1=2 * P * R / max(P + R, 1e-9),
            TP=TP, FP=FP, FN=n_pos - TP, best_F1=float(f1s[bi]) if len(f1s) else 0.0,
            best_F1_conf=float(scores[bi]) if len(scores) else None,
            FP_per_image=FP / max(len(gts), 1))
        aps.append(ap)
    res["mAP"] = float(np.mean(aps)) if aps else 0.0
    res["iou_thr"], res["op_conf"], res["n_images"] = iou_thr, op_conf, len(gts)
    return res


def run_eval(det, items: list[Item], out: Path, target_spacing: float | None, classes: list[str],
             class_map: dict, normalize: dict | None = None, iou_thr: float = 0.5, op_conf: float = 0.25,
             save_vis: int = 8, transform=None, tag: str = "", subsets: dict | None = None) -> dict:
    """Run tiled detection over ``items`` and evaluate. ``transform(img, objs, item)``
    can modify image/labels on the fly (used by the robustness study).
    ``subsets``: {name: set of image stems to EXCLUDE}; each adds ``res["subsets"][name]`` with the
    metrics (overall + per source) on the remaining images, re-using the same detections."""
    from .predict import draw

    out.mkdir(parents=True, exist_ok=True)
    (out / "dets").mkdir(exist_ok=True)
    dets, gts, by_src = {}, {}, defaultdict(list)
    for n, it in enumerate(items):
        img = read_image(it.image, pixel_spacing=it.spacing)
        gt, _ = read_dota(it.label) if it.label else (Objects(), {})
        if transform is not None:
            img, gt = transform(img, gt, it)
        o = det.detect(img, target_spacing, normalize)
        key = str(it.image)
        dets[key], gts[key] = o, gt
        by_src[it.source].append(key)
        write_dota(out / "dets" / f"{it.image.stem}.txt", o, with_scores=True)
        if n < save_vis:
            vis = draw(to_uint8(img.data, **(normalize or {})), o.subset(np.nonzero(o.scores >= op_conf)[0]), gt=gt)
            cv2.imwrite(str(out / f"vis_{it.image.stem}.png"), vis)
    res = evaluate(dets, gts, classes, iou_thr, op_conf=op_conf, class_map=class_map)
    res["per_source"] = {s: evaluate({k: dets[k] for k in ks}, {k: gts[k] for k in ks}, classes, iou_thr,
                                     op_conf=op_conf, class_map=class_map)["mAP"] for s, ks in by_src.items()}
    res["subsets"] = {}
    for name, exclude in (subsets or {}).items():
        keep = {k for k in dets if Path(k).stem not in exclude}
        sub = evaluate({k: dets[k] for k in keep}, {k: gts[k] for k in keep}, classes, iou_thr,
                       op_conf=op_conf, class_map=class_map)
        sub["n_images"] = len(keep)
        sub["per_source"] = {s: evaluate({k: dets[k] for k in ks if k in keep}, {k: gts[k] for k in ks if k in keep},
                                         classes, iou_thr, op_conf=op_conf, class_map=class_map)["mAP"]
                             for s, ks in by_src.items() if any(k in keep for k in ks)}
        res["subsets"][name] = sub
    res["target_spacing"], res["tag"] = target_spacing, tag
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


def write_summary(rows: list[dict], path: Path) -> None:
    """rows: flat dicts -> CSV + markdown table."""
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    path.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
