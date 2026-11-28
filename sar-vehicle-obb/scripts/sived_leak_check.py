"""Find overlapping ground between SIVED images and build a scene-grouped split.

SIVED's official split was made per 512x512 chip, but FARAD / MiniSAR chips are overlapping cuts
of a few large scenes, so neighbouring chips that share ground (and the same parked vehicles)
land in both train and test. This script:

1. finds pairs of images of the same sensor that share ground, two ways, both verified by
   normalised cross-correlation (NCC) of the overlapping region:
   a. scan: phase correlation of every pair (finds small / medium shifts);
   b. vehicles: every labelled vehicle is matched against all vehicles of the same sensor; each
      near-identical vehicle patch proposes a shift (exhaustive for overlaps that contain vehicles,
      including the large shifts the windowed phase correlation misses, and cuts whose gain differs);
2. writes ``sived_test_overlap.txt``: official test images that share ground with train/val
   (exclude them to get a clean test subset of the official split);
3. groups overlapping images into connected clusters and splits whole clusters per sensor in the
   official proportions (seeded), balancing both the number of images and of vehicles per split
   -> ``sived_scene_split.json`` ({stem: train|val|test}); no two images in different splits share
   ground. Sensors without cross-split overlap keep the official split.

Usage (needs only numpy + opencv; ~30 min on a laptop CPU):
    python scripts/sived_leak_check.py data/raw/SIVED --out configs/splits
Re-split without re-scanning (reuses the pairs stored in the report, e.g. another --seed):
    python scripts/sived_leak_check.py data/raw/SIVED --out configs/splits --pairs configs/splits/sived_overlap_report.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPL = {"train": "train", "valid": "val", "test": "test"}


def load(root: Path) -> dict:
    imgs = {}
    for sd, sp in SPL.items():
        for f in sorted((root / "ImageSets/images" / sd).glob("*.jpg")):
            lbl = root / "ImageSets/labelTxt" / sd / f"{f.stem}.txt"
            nveh = sum(len(ln.split()) >= 9 for ln in lbl.read_text().splitlines()) if lbl.exists() else 0
            imgs[f.stem] = dict(split=sp, src=f.stem.split("_")[0], nveh=nveh, lbl=lbl,
                                im=cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
    if not imgs:
        raise SystemExit(f"no images under {root}/ImageSets/images/{{train,valid,test}}")
    return imgs


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel() - a.mean()
    b = b.astype(np.float32).ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def overlap_ncc(A, B, dy, dx, min_ovl):
    """NCC of A and B where A[y, x] ~ B[y - dy, x - dx]; returns (ncc, overlap fraction)."""
    H, W = A.shape
    y0, y1, x0, x1 = max(0, dy), min(H, H + dy), max(0, dx), min(W, W + dx)
    if y1 <= y0 or x1 <= x0:
        return 0.0, 0.0
    frac = (y1 - y0) * (x1 - x0) / (H * W)
    if frac < min_ovl:
        return 0.0, frac
    a, b = A[y0:y1, x0:x1], B[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    if a.std() < 3 or b.std() < 3:  # flat regions match trivially
        return 0.0, frac
    return ncc(a, b), frac


def find_edges(imgs: dict, ds: int, topk: int, min_ovl: float, thr: float) -> list[dict]:
    n = 512 // ds
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    F = {}
    for k, v in imgs.items():
        s = cv2.resize(v["im"], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
        F[k] = np.fft.fft2((s - s.mean()) * win).astype(np.complex64)
    by_src = defaultdict(list)
    for k, v in imgs.items():
        by_src[v["src"]].append(k)
    edges = {}
    for src, keys in by_src.items():
        R = np.stack([F[k] for k in keys])
        for qi, q in enumerate(keys):
            X = F[q][None] * np.conj(R)
            X /= np.abs(X) + 1e-9
            corr = np.real(np.fft.ifft2(X))
            corr[qi] = 0  # self
            peak = corr.reshape(len(keys), -1).max(1)
            for i in np.argsort(-peak)[:topk]:
                r = keys[i]
                pair = tuple(sorted((q, r)))
                if pair in edges:
                    continue
                py, px = np.unravel_index(corr[i].argmax(), (n, n))
                best = (0.0, 0.0, 0, 0)
                for sy in (py, py - n):
                    for sx in (px, px - n):
                        for ry in range(-ds + 1, ds):
                            for rx in range(-ds + 1, ds):
                                dy, dx = int(sy * ds + ry), int(sx * ds + rx)
                                c, frac = overlap_ncc(imgs[q]["im"], imgs[r]["im"], dy, dx, min_ovl)
                                if c > best[0]:
                                    best = (c, frac, dy, dx)
                if best[0] >= thr:
                    edges[pair] = dict(a=pair[0], b=pair[1], ncc=round(best[0], 3), overlap=round(best[1], 3), via="scan")
            if qi % 100 == 0:
                print(f"  {src}: {qi}/{len(keys)} images, {len(edges)} overlapping pairs so far", flush=True)
    return list(edges.values())


def vehicle_edges(imgs: dict, min_ovl: float, thr: float, patch: int = 32, veh_thr: float = 0.95,
                  refine: int = 3) -> list[dict]:
    """Pairs proposed by near-identical vehicle patches (NCC >= veh_thr of centred ``patch`` px
    crops), verified by NCC >= thr of the whole overlapping region at the implied shift."""
    P = patch
    by_src = defaultdict(list)  # src -> [(stem, cx, cy, normalised patch)]
    for k, v in imgs.items():
        if not v["lbl"].exists():
            continue
        pad = cv2.copyMakeBorder(v["im"], P, P, P, P, cv2.BORDER_REFLECT)
        for line in v["lbl"].read_text().splitlines():
            t = line.split()
            if len(t) < 9:
                continue
            try:
                cx, cy = np.array(t[:8], np.float32).reshape(4, 2).mean(0)
            except ValueError:
                continue
            x, y = int(round(cx)) + P // 2, int(round(cy)) + P // 2
            q = pad[y:y + P, x:x + P].astype(np.float32)
            if q.shape != (P, P) or q.std() < 3:
                continue
            by_src[v["src"]].append((k, float(cx), float(cy), ((q - q.mean()) / (q.std() * P)).ravel()))
    shifts = defaultdict(list)  # (a, b) -> implied (dy, dx) of b relative to a, per matching vehicle
    for src, vs in by_src.items():
        M = np.stack([q for *_, q in vs])
        stems = np.array([k for k, *_ in vs])
        for i0 in range(0, len(vs), 512):
            S = M[i0:i0 + 512] @ M.T
            for ii, jj in zip(*np.nonzero(S >= veh_thr)):
                (a, ax, ay, _), (b, bx, by, _) = vs[i0 + ii], vs[jj]
                if a < b and stems[jj] != a:
                    shifts[(a, b)].append((ay - by, ax - bx))
    edges = []
    for (a, b), sh in shifts.items():
        dy0, dx0 = (int(round(m)) for m in np.median(np.array(sh), 0))
        best = (0.0, 0.0, 0, 0)
        for ry in range(-refine, refine + 1):
            for rx in range(-refine, refine + 1):
                c, frac = overlap_ncc(imgs[a]["im"], imgs[b]["im"], dy0 + ry, dx0 + rx, min_ovl)
                if c > best[0]:
                    best = (c, frac, dy0 + ry, dx0 + rx)
        if best[0] >= thr:
            edges.append(dict(a=a, b=b, ncc=round(best[0], 3), overlap=round(best[1], 3), via="vehicles",
                              n_vehicles=len(sh)))
    print(f"  vehicles: {len(shifts)} image pairs with a near-identical vehicle, {len(edges)} verified overlapping")
    return edges


def clusters(keys: list[str], edges: list[dict]) -> list[list[str]]:
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        parent[find(e["a"])] = find(e["b"])
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    return sorted(groups.values(), key=lambda g: (-len(g), sorted(g)[0]))


def grouped_split(groups: list[list[str]], frac: dict, seed: int, weights=(len,), iters: int = 50000) -> dict:
    """Assign whole clusters to splits so that each split gets its target share ``frac`` of every
    weight (e.g. images and vehicles). Greedy start (biggest cluster to the split most below target),
    then seeded local search: move one cluster or swap two between splits when that lowers the
    squared share error summed over splits and weights."""
    rng = np.random.default_rng(seed)
    names = list(frac)
    W = np.array([[w(g) for w in weights] for g in groups], float)  # (clusters, weights)
    tot = np.maximum(W.sum(0), 1)
    target = np.array([frac[s] for s in names])[:, None] * tot      # (splits, weights)
    cost = lambda C: float((((C - target) / tot) ** 2).sum())
    lab = np.zeros(len(groups), int)
    C = np.zeros_like(target)
    for i in sorted(rng.permutation(len(groups)), key=lambda i: -(W[i] / tot).sum()):
        lab[i] = int(np.argmax(((target - C) / tot).sum(1)))
        C[lab[i]] += W[i]
    best = cost(C)
    for _ in range(iters):
        i = rng.integers(len(groups))
        if rng.random() < 0.5:  # move i to another split
            t = (lab[i] + rng.integers(1, len(names))) % len(names)
            C2 = C.copy(); C2[lab[i]] -= W[i]; C2[t] += W[i]
            if (c := cost(C2)) < best:
                best, C, lab[i] = c, C2, t
        else:  # swap i with a cluster j in another split
            j = rng.integers(len(groups))
            if lab[i] == lab[j]:
                continue
            C2 = C.copy(); d = W[j] - W[i]; C2[lab[i]] += d; C2[lab[j]] -= d
            if (c := cost(C2)) < best:
                best, C = c, C2
                lab[i], lab[j] = lab[j], lab[i]
    return {k: names[lab[i]] for i, g in enumerate(groups) for k in g}


def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF on Windows too (files sync to Linux)
        f.write(text)


def _veh(imgs: dict, keys: list[str], split_of) -> dict:
    c = Counter()
    for k in keys:
        c[split_of(k)] += imgs[k]["nveh"]
    return dict(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="SIVED folder (contains ImageSets/)")
    ap.add_argument("--out", default="configs/splits")
    ap.add_argument("--min-overlap", type=float, default=0.05, help="min shared area (fraction of image)")
    ap.add_argument("--ncc", type=float, default=0.90, help="min correlation on the shared area")
    ap.add_argument("--vehicle-ncc", type=float, default=0.60,
                    help="min correlation on the shared area for pairs proposed by a near-identical vehicle "
                         "(lower: the vehicle match is already strong evidence, and overlapping cuts can differ in gain)")
    ap.add_argument("--topk", type=int, default=12, help="candidates verified per image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balance", choices=["both", "vehicles", "images"], default="both",
                    help="what the scene-grouped split balances across train/val/test")
    ap.add_argument("--pairs", help="reuse the overlapping pairs of an earlier sived_overlap_report.json (no scan)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    imgs = load(root)
    print({s: sum(v["split"] == s for v in imgs.values()) for s in ("train", "val", "test")})
    if a.pairs:
        edges = [e | {"via": e.get("via", "scan")} for e in json.loads(Path(a.pairs).read_text())["pairs"]
                 if e.get("via", "scan") == "scan" and e["a"] in imgs and e["b"] in imgs]
        print(f"reusing {len(edges)} scanned overlapping pairs from {a.pairs}")
    else:
        edges = find_edges(imgs, ds=2, topk=a.topk, min_ovl=a.min_overlap, thr=a.ncc)
    known = {(e["a"], e["b"]) for e in edges}
    vedges = vehicle_edges(imgs, min_ovl=0.0, thr=a.vehicle_ncc)
    edges += [e for e in vedges if (e["a"], e["b"]) not in known]
    print(f"  {len(edges)} overlapping pairs in total ({len(edges) - len(known)} found only via vehicles)")
    cross = [e for e in edges if imgs[e["a"]]["split"] != imgs[e["b"]]["split"]]

    leaked_test = sorted({e[k] for e in cross for k in ("a", "b") if imgs[e[k]]["split"] == "test"},
                         key=lambda s: (s.split("_")[0], int(s.split("_")[1])))
    _write(out / "sived_test_overlap.txt",
        "# SIVED official-test images sharing ground with train/val (scripts/sived_leak_check.py)\n"
        + "\n".join(leaked_test) + "\n")

    split, report = {}, {}
    for src in sorted({v["src"] for v in imgs.values()}):
        keys = [k for k, v in imgs.items() if v["src"] == src]
        src_edges = [e for e in edges if imgs[e["a"]]["src"] == src]
        src_cross = [e for e in src_edges if e in cross]
        groups = clusters(keys, src_edges)
        if not src_cross:
            assign, how = {k: imgs[k]["split"] for k in keys}, "official (no cross-split overlap)"
        else:
            off = Counter(imgs[k]["split"] for k in keys)
            frac = {s: off[s] / len(keys) for s in ("train", "val", "test")}  # official image proportions
            nveh = lambda g: sum(imgs[k]["nveh"] for k in g)
            ws = (len, nveh) if a.balance == "both" else (nveh,) if a.balance == "vehicles" else (len,)
            assign, how = grouped_split(groups, frac, a.seed, weights=ws), f"scene-grouped ({a.balance} balanced)"
        split.update(assign)
        report[src] = dict(images=len(keys), overlapping_pairs=len(src_edges),
                           via_vehicles_only=sum(e["via"] == "vehicles" for e in src_edges), cross_split_pairs=len(src_cross),
                           clusters=len(groups), largest_clusters=[len(g) for g in groups[:8]], split=how,
                           official=dict(Counter(imgs[k]["split"] for k in keys)), new=dict(Counter(assign[k] for k in keys)),
                           official_vehicles=_veh(imgs, keys, lambda k: imgs[k]["split"]),
                           new_vehicles=_veh(imgs, keys, assign.get))
    # sanity: no overlapping pair may straddle splits in the new split
    bad = [e for e in edges if split[e["a"]] != split[e["b"]]]
    assert not bad, f"{len(bad)} overlapping pairs straddle the new split"
    _write(out / "sived_scene_split.json", json.dumps(dict(sorted(split.items())), indent=0))
    _write(out / "sived_overlap_report.json", json.dumps(dict(
        settings=vars(a) | {"root": str(root)}, per_sensor=report, official_test_overlapping=len(leaked_test),
        pairs=sorted(edges, key=lambda e: -e["overlap"])), indent=1))
    print(json.dumps(report, indent=1))
    print(f"official test images sharing ground with train/val: {len(leaked_test)} -> {out / 'sived_test_overlap.txt'}")
    print(f"scene-grouped split -> {out / 'sived_scene_split.json'}")


if __name__ == "__main__":
    main()
