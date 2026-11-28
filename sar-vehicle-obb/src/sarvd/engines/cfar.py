"""Classical baseline: CA-CFAR + morphology + size/shape gating (no deep learning).

Fully owned code, no third-party model licence, no training data required (though
``train`` grid-searches the thresholds on the validation tiles). Useful as the
"what does physics alone get you" reference in speed/accuracy comparisons, and it runs
anywhere (pure OpenCV/NumPy).

Pipeline per tile (uint8, at the target pixel spacing):
  1. uint8 display -> dB  (inverse of the log display model, ``db_range``)
  2. cell-averaging CFAR in the intensity domain: background = mean over a training
     ring (outer box minus guard box); detect where I > background * 10^(k_db/10)
  3. morphological closing (merges a vehicle's bright scatterers), opening (speckle)
  4. connected components -> min-area rectangle; keep blobs whose length / width (m)
     match vehicles at the current pixel spacing
  5. score = logistic of the mean excess over background (dB)
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from .base import Det, Engine, LicenseInfo, empty_det

DEFAULTS = dict(db_range=50.0, guard_m=6.0, train_m=16.0, k_db=9.0, close_m=1.2, open_px=1,
                min_len_m=2.5, max_len_m=12.0, min_wid_m=1.2, max_wid_m=4.5, max_aspect=6.0,
                score_mid_db=9.0, score_scale_db=3.0, fallback_spacing=0.25)


class CfarEngine(Engine):
    name = "cfar"
    license = LicenseInfo(code="your own (sarvd code; pick MIT/Apache)", weights="none (thresholds only)",
                          deploy_note="No third-party model licence. OpenCV is Apache-2.0, NumPy BSD.")

    def load(self, weights=None, device=None, **kw):
        self.p = dict(DEFAULTS)
        self.weights = str(weights) if weights else None
        if weights and Path(weights).is_file():
            self.p.update(json.loads(Path(weights).read_text()).get("params", {}))
        self.p.update((self.cfg.get("cfar") or {}).get("params") or {})
        self.p.update({k: v for k, v in (kw.get("params") or {}).items()})
        return self

    # ------------------------------------------------------------------ core
    def _px(self, metres: float) -> float:
        return metres / (self.spacing or self.p["fallback_spacing"])

    def predict(self, tiles, conf=0.25) -> list[Det]:
        return [self._detect(t, conf) for t in tiles]

    def _detect(self, tile: np.ndarray, conf: float) -> Det:
        p = self.p
        D = p["db_range"]
        inten = np.power(10.0, (tile.astype(np.float32) / 255.0 * D - D) / 10.0)
        g = max(1, int(round(self._px(p["guard_m"])))) | 1
        t = max(g + 2, int(round(self._px(p["train_m"])))) | 1
        s_out = cv2.boxFilter(inten, -1, (t, t), normalize=False, borderType=cv2.BORDER_REFLECT)
        s_in = cv2.boxFilter(inten, -1, (g, g), normalize=False, borderType=cv2.BORDER_REFLECT)
        bg = (s_out - s_in) / float(t * t - g * g) + 1e-12
        excess_db = 10.0 * np.log10(inten / bg + 1e-12)
        mask = (excess_db > p["k_db"]).astype(np.uint8)
        c = max(1, int(round(self._px(p["close_m"]))))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c + 1, 2 * c + 1)))
        if p["open_px"] > 0:
            o = int(p["open_px"])
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2 * o + 1, 2 * o + 1), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        sp = self.spacing or p["fallback_spacing"]
        polys, scores = [], []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 4:
                continue
            ys, xs = np.nonzero(lab == i)
            pts = np.stack([xs, ys], 1).astype(np.float32)
            (cx, cy), (w, h), a = cv2.minAreaRect(pts)
            w, h = w + 1, h + 1  # pixel extent
            L, W = max(w, h) * sp, min(w, h) * sp
            if not (p["min_len_m"] <= L <= p["max_len_m"] and p["min_wid_m"] <= W <= p["max_wid_m"]):
                continue
            if L / max(W, 1e-6) > p["max_aspect"]:
                continue
            ex = float(np.mean(excess_db[ys, xs]))
            s = 1.0 / (1.0 + np.exp(-(ex - p["score_mid_db"]) / p["score_scale_db"]))
            if s < conf:
                continue
            polys.append(cv2.boxPoints(((cx, cy), (w, h), a)))
            scores.append(s)
        if not polys:
            return empty_det()
        return np.array(polys, np.float32), np.array(scores, np.float32), np.zeros(len(polys), np.int64)

    # ------------------------------------------------------------------ "training"
    def train(self, cfg, data_yaml, grid: dict | None = None, max_tiles: int = 200, out: str | None = None,
              spacing: float | None = None, resume: str | bool | None = "auto", init_from: str | None = None,
              **overrides) -> Path:
        """Grid-search CFAR parameters on validation tiles (maximise AP50).
        Every evaluated combination is appended to ``params.progress.jsonl``; a restarted search skips them."""
        import yaml

        from ..resume import check_mode

        mode = check_mode("force" if resume is True else resume)
        out = Path(out or Path(cfg["train"].get("project", "runs/obb")) / "cfar" / "params.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        progress = out.with_suffix(".progress.jsonl")
        if mode == "fresh":
            progress.unlink(missing_ok=True)
        elif out.exists() and not progress.exists():
            print(f"[resume] CFAR search already finished -> {out} (use --resume fresh to redo)")
            return out
        done = {}
        if progress.exists():
            for line in progress.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done[json.dumps(r["combo"], sort_keys=True)] = r
            print(f"[resume] CFAR: {len(done)} combinations already evaluated")

        from ..evaluate import evaluate
        from ..labels import Objects

        d = yaml.safe_load(Path(data_yaml).read_text())
        root = Path(d["path"])
        imgs = sorted((root / d["val"]).glob("*.png"))
        rng = np.random.default_rng(0)
        if len(imgs) > max_tiles:
            imgs = [imgs[i] for i in sorted(rng.choice(len(imgs), max_tiles, replace=False))]
        tiles, gts, sps = [], {}, []
        for k, f in enumerate(imgs):
            tiles.append(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
            lbl = root / "labels" / Path(d["val"]).name / f"{f.stem}.txt"
            polys = []
            if lbl.exists():
                for line in lbl.read_text().split("\n"):
                    v = line.split()
                    if len(v) >= 9:
                        polys.append(np.array(v[1:9], np.float32).reshape(4, 2) * tiles[-1].shape[::-1])
            gts[str(k)] = Objects(np.array(polys, np.float32).reshape(-1, 4, 2), ["vehicle"] * len(polys),
                                  np.zeros(len(polys), bool))
            sps.append(_spacing_from_name(f.name, spacing))
        grid = grid or {"k_db": [4, 5, 6, 8], "close_m": [0.4, 0.8], "guard_m": [6.0, 10.0], "train_m": [24.0, 40.0]}
        self.load(init_from if init_from and str(init_from).endswith(".json") else None)
        base_p = dict(self.p)
        best, best_p = -1.0, None
        keys = list(grid)
        for r in done.values():
            if r["ap"] > best:
                best, best_p = r["ap"], {**base_p, **r["combo"]}
        for combo in itertools.product(*[grid[k] for k in keys]):
            cdict = dict(zip(keys, combo))
            if json.dumps(cdict, sort_keys=True) in done:
                continue
            self.p = {**base_p, **cdict}
            dets = {}
            for k, (t, sp) in enumerate(zip(tiles, sps)):
                self.spacing = sp
                P, S, C = self._detect(t, 0.01)
                dets[str(k)] = Objects(P, ["vehicle"] * len(P), np.zeros(len(P), bool), S)
            ap = evaluate(dets, gts, ["vehicle"])["mAP"]
            print(f"[cfar] {cdict} -> AP50 {ap:.3f}")
            with open(progress, "a") as f:
                f.write(json.dumps({"combo": cdict, "ap": ap}) + "\n")
            if ap > best:
                best, best_p = ap, dict(self.p)
        out.write_text(json.dumps({"engine": "cfar", "params": best_p, "val_AP50_tiles": best}, indent=1))
        progress.unlink(missing_ok=True)
        self.p = best_p
        print(f"[cfar] best tile AP50 {best:.3f} -> {out}")
        return out

    def info(self) -> dict:
        return {"params_M": 0.0, "file_MB": 0.0}


def _spacing_from_name(name: str, default: float | None) -> float | None:
    """Prepared tile names carry their spacing: ..._s0.250_... / pack_train_s0.250_..."""
    import re

    m = re.search(r"_s(\d+\.\d+)", name)
    return float(m.group(1)) if m else default
