"""Independent check of a SIVED split with a different method from sived_leak_check.py.

Found 175 overlapping pairs the phase-correlation / vehicle scan of sived_leak_check.py had missed; the current
configs/splits files include them (``found_by: sift``).  Re-run after changing the split:
    python scripts/sived_split_verify.py data/raw/SIVED configs/splits/sived_scene_split.json \
        configs/splits/sived_overlap_report.json runs/split_verify.json
Expect: all known pairs recovered (sensitivity), CROSS-SPLIT: 0, few near-identical test vehicles.
Throttled (2 idle-priority single-thread workers); ~30 min on a laptop.

1. Ground overlap: SIFT + ratio test + RANSAC similarity transform for every image pair of the same
   sensor; candidates verified by NCC of the warped overlap. Run on ALL pairs, so the known overlapping
   pairs (now all inside one split) serve as a positive control for sensitivity.
2. Vehicle reuse: every labelled vehicle is rotated to a canonical orientation and cropped; test vehicles
   are compared (NCC, both 0/180 deg) against train/val vehicles of the same sensor.
usage: python verify_split.py SIVED_ROOT split.json overlap_report.json out.json
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)


def low_priority():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)  # IDLE_PRIORITY_CLASS
    except Exception:
        pass

ROOT, SPLIT, REPORT, OUT = sys.argv[1:5]
DIRS = {"train": "train", "valid": "val", "test": "test"}
MIN_INL, NCC_THR, MIN_OVL = 12, 0.5, 0.03

G = {}


def load():
    imgs = {}
    for d in DIRS:
        for f in sorted(__import__("pathlib").Path(ROOT, "ImageSets/images", d).glob("*.jpg")):
            lbl = __import__("pathlib").Path(ROOT, "ImageSets/labelTxt", d, f.stem + ".txt")
            polys = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) >= 9:
                        polys.append(np.array(p[:8], np.float32).reshape(4, 2))
            imgs[f.stem] = (cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), polys)
    return imgs


def feats(im):
    sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)
    eq = cv2.createCLAHE(2.0, (8, 8)).apply(im)
    kp, des = sift.detectAndCompute(eq, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, (None if des is None else np.clip(des, 0, 255).astype(np.uint8))


def init(feat_file=None):
    low_priority()
    cv2.setNumThreads(1)
    if feat_file is None:
        return
    import pickle
    G["fs"] = pickle.load(open(feat_file, "rb"))
    G["paths"] = {}
    for d in DIRS:
        for f in __import__("pathlib").Path(ROOT, "ImageSets/images", d).glob("*.jpg"):
            G["paths"][f.stem] = str(f)


def img(k):
    return cv2.imread(G["paths"][k], cv2.IMREAD_GRAYSCALE)


def ncc_masked(a, b, m):
    a, b = a[m].astype(np.float32), b[m].astype(np.float32)
    if a.size < 100 or a.std() < 3 or b.std() < 3:
        return 0.0
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def match(pair):
    a, b = pair
    (pa, da), (pb, db) = G["fs"][a], G["fs"][b]
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    good = [m for m, n in (x for x in bf.knnMatch(da.astype(np.float32), db.astype(np.float32), k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INL:
        return None
    src = pb[[m.trainIdx for m in good]]
    dst = pa[[m.queryIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl.sum() < MIN_INL:
        return None
    s = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.5 < s < 2.0:
        return None
    A, B = img(a), img(b)
    H, W = A.shape
    wb = cv2.warpAffine(B, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones_like(B), M, (W, H), flags=cv2.INTER_NEAREST).astype(bool)
    ovl = mask.mean()
    if ovl < MIN_OVL:
        return None
    return dict(a=a, b=b, inliers=int(inl.sum()), scale=round(s, 3), overlap=round(float(ovl), 3),
                ncc=round(ncc_masked(A, wb, mask), 3))


def vehicle_crops(ims):
    out = defaultdict(list)  # stem -> list of normalized vectors
    for k, (im, polys) in ims.items():
        for p in polys:
            (cx, cy), (w, h), ang = cv2.minAreaRect(p)
            if w < h:
                w, h, ang = h, w, ang + 90
            w, h = max(w, 4) * 1.3, max(h, 4) * 1.3
            R = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            R[0, 2] += w / 2 - cx; R[1, 2] += h / 2 - cy
            c = cv2.warpAffine(im, R, (int(round(w)), int(round(h))), flags=cv2.INTER_LINEAR)
            c = cv2.resize(c, (40, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
            v = [c.ravel(), c[::-1, ::-1].ravel()]
            v = [(x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-6) for x in v]
            if c.std() > 3:
                out[k].append(v)
    return out


if __name__ == "__main__":
    split = json.load(open(SPLIT))
    known = {tuple(sorted((p["a"], p["b"]))) for p in json.load(open(REPORT))["pairs"]}
    ims = load()
    assert set(ims) == set(split), (len(ims), len(split))
    import pickle
    low_priority()
    with Pool(2, initializer=init) as pool:
        fs = dict(zip(ims, pool.map(feats, [v[0] for v in ims.values()], chunksize=16)))
    feat_file = OUT + ".feats.pkl"
    pickle.dump(fs, open(feat_file, "wb")); del fs
    by = defaultdict(list)
    for k in ims:
        by[k.split("_")[0]].append(k)
    pairs = [p for ks in by.values() for p in combinations(sorted(ks), 2)
             if split[p[0]] != split[p[1]] or tuple(sorted(p)) in known]
    print("pairs", len(pairs), flush=True)
    with Pool(2, initializer=init, initargs=(feat_file,)) as pool:
        res = [r for r in pool.imap_unordered(match, pairs, chunksize=200) if r]
    hits = [r for r in res if r["ncc"] >= NCC_THR]
    for r in hits:
        r["cross"] = split[r["a"]] != split[r["b"]]
        r["splits"] = f'{split[r["a"]]}/{split[r["b"]]}'
        r["known"] = tuple(sorted((r["a"], r["b"]))) in known
    found_known = {tuple(sorted((r["a"], r["b"]))) for r in hits} & known
    cross = sorted([r for r in hits if r["cross"]], key=lambda r: -r["ncc"])
    print(f"verified overlaps: {len(hits)}  | known pairs recovered: {len(found_known)}/{len(known)}"
          f" | new (not in report): {sum(not r['known'] for r in hits)} | CROSS-SPLIT: {len(cross)}")
    for r in cross[:40]:
        print("  CROSS", r)

    # vehicle reuse
    vc = vehicle_crops(ims)
    veh = {}
    for sensor, ks in by.items():
        te = [(k, v) for k in ks if split[k] == "test" for v in vc[k]]
        tv = [(k, v) for k in ks if split[k] != "test" for v in vc[k]]
        tr_only = [(k, v) for k in ks if split[k] == "train" for v in vc[k]]
        if not te or not tv:
            continue
        T = np.stack([v[0] for _, v in te]); T2 = np.stack([v[1] for _, v in te])
        R = np.stack([v[0] for _, v in tv])
        sim = np.maximum(T @ R.T, T2 @ R.T)
        best = sim.max(1); arg = sim.argmax(1)
        # control: train vehicles vs other train images (should show the within-split duplicates)
        Tr = np.stack([v[0] for _, v in tr_only]); Tr2 = np.stack([v[1] for _, v in tr_only])
        img = np.array([k for k, _ in tr_only])
        s2 = np.maximum(Tr @ Tr.T, Tr2 @ Tr.T); s2[img[:, None] == img[None, :]] = -1
        veh[sensor] = dict(test_vehicles=len(te),
                           test_ge_0_95=int((best >= 0.95).sum()), test_ge_0_90=int((best >= 0.90).sum()),
                           test_median_best=round(float(np.median(best)), 3),
                           control_train_vs_train_ge_0_95=int((s2.max(1) >= 0.95).sum()),
                           control_train_vehicles=len(tr_only),
                           top=[(te[i][0], tv[arg[i]][0], round(float(best[i]), 3)) for i in np.argsort(-best)[:8]])
        print(sensor, {k: v for k, v in veh[sensor].items() if k != "top"}, "\n   top:", veh[sensor]["top"][:5])
    json.dump(dict(cross_split=cross, n_hits=len(hits), known=len(known), known_found=len(found_known),
                   new_pairs=[r for r in hits if not r["known"]], vehicles=veh), open(OUT, "w"), indent=1, default=str)
