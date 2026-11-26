"""Full-scene inference: resample to a chosen pixel spacing, tile with overlap,
batch-infer with any Ultralytics backend (.pt / .onnx / .engine), drop truncated
border detections, merge across tiles with rotated NMS, map back to native pixels."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import nms_rotated, transform_polys
from .io import SarImage, read_image, to_uint8
from .labels import Objects, write_dota
from .tiling import extract_tile, resample_to_spacing, tile_grid


def precision_kwargs(fp16: bool = False, int8: bool = False) -> dict:
    """Ultralytics >= 8.4 replaced half/int8 with ``quantize``; support both."""
    if not (fp16 or int8):
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": "int8" if int8 else 16}
    return {"int8": True} if int8 else {"half": True}


class TiledDetector:
    def __init__(self, weights: str, tile: int = 512, overlap: float = 0.5, conf: float = 0.25,
                 tile_iou: float = 0.5, merge_iou: float = 0.3, merge_method: str = "poly",
                 batch: int = 16, device=None, half: bool = False, drop_border_px: int = 3,
                 class_names: list[str] | None = None, fixed_batch: bool | None = None, max_det: int = 1000):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="obb")
        self.tile, self.overlap, self.conf = tile, overlap, conf
        self.tile_iou, self.merge_iou, self.merge_method = tile_iou, merge_iou, merge_method
        self.batch, self.device, self.half = batch, device, half
        self.drop_border_px = drop_border_px
        self.max_det = max_det
        # TensorRT/ONNX engines are often exported with a static batch -> pad last batch
        self.fixed_batch = fixed_batch if fixed_batch is not None else str(weights).endswith((".engine", ".onnx"))
        names = getattr(self.model, "names", None) or {}
        if class_names:
            self.class_names = list(class_names)
        else:
            self.class_names = [names[i] for i in sorted(names)] if names else ["vehicle"]

    # ------------------------------------------------------------------ core
    def detect_array(self, u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detect on a uint8 (H,W) image already at the target spacing.
        Returns polys (N,4,2), scores (N,), cls (N,) in that image's pixel coords."""
        h, w = u8.shape[:2]
        grid = tile_grid(h, w, self.tile, self.overlap)
        all_p, all_s, all_c = [], [], []
        for b in range(0, len(grid), self.batch):
            chunk = grid[b:b + self.batch]
            tiles = [cv2.cvtColor(extract_tile(u8, y0, x0, self.tile, 0), cv2.COLOR_GRAY2BGR) for y0, x0 in chunk]
            n_real = len(tiles)
            if self.fixed_batch and n_real < self.batch:
                tiles += [np.zeros_like(tiles[0])] * (self.batch - n_real)
            results = self.model.predict(tiles, imgsz=self.tile, conf=self.conf, iou=self.tile_iou, device=self.device,
                                         verbose=False, max_det=self.max_det, batch=len(tiles),
                                         **precision_kwargs(fp16=self.half))
            for (y0, x0), r in zip(chunk, results[:n_real]):
                if r.obb is None or len(r.obb) == 0:
                    continue
                p = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
                s = r.obb.conf.cpu().numpy()
                c = r.obb.cls.cpu().numpy().astype(int)
                if self.drop_border_px > 0:
                    keep = self._not_truncated(p, y0, x0, h, w)
                    p, s, c = p[keep], s[keep], c[keep]
                p = p + np.array([x0, y0], np.float32)
                all_p.append(p), all_s.append(s), all_c.append(c)
        if not all_p:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        P, S, C = np.concatenate(all_p), np.concatenate(all_s), np.concatenate(all_c)
        keep = nms_rotated(P, S, self.merge_iou, C, method=self.merge_method)
        return P[keep], S[keep], C[keep]

    def _not_truncated(self, p, y0, x0, H, W):
        """Drop boxes touching a tile edge that is *interior* to the scene - an
        overlapping neighbour tile sees the whole object."""
        t, m = self.tile, self.drop_border_px
        mn, mx = p.min(1), p.max(1)
        bad = np.zeros(len(p), bool)
        if x0 > 0:
            bad |= mn[:, 0] < m
        if y0 > 0:
            bad |= mn[:, 1] < m
        if x0 + t < W:
            bad |= mx[:, 0] > t - m
        if y0 + t < H:
            bad |= mx[:, 1] > t - m
        return ~bad

    def detect(self, img: SarImage, target_spacing: float | None, normalize: dict | None = None) -> Objects:
        """Detect on a SarImage; result polygons are in the image's native pixel grid."""
        u8 = to_uint8(img.data, **(normalize or {}))
        sy = sx = 1.0
        if target_spacing is not None:
            if img.spacing is None:
                raise ValueError(f"{img.path}: pixel spacing unknown - pass --pixel-spacing")
            u8, sy, sx = resample_to_spacing(u8, img.spacing, target_spacing)
        P, S, C = self.detect_array(u8)
        if len(P) and (sy != 1.0 or sx != 1.0):
            P = transform_polys(P, 1.0 / sy, 1.0 / sx)
        names = [self.class_names[c] if c < len(self.class_names) else str(c) for c in C]
        return Objects(P.astype(np.float32), names, np.zeros(len(P), bool), S.astype(np.float32))


# ---------------------------------------------------------------------- outputs
def draw(u8: np.ndarray, objs: Objects, color=(0, 255, 0), gt: Objects | None = None, thickness: int = 1) -> np.ndarray:
    vis = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR) if u8.ndim == 2 else u8.copy()
    if gt is not None:
        for p in gt.polys:
            cv2.polylines(vis, [np.round(p).astype(np.int32)], True, (0, 0, 255), thickness)
    for i, p in enumerate(objs.polys):
        cv2.polylines(vis, [np.round(p).astype(np.int32)], True, color, thickness)
        if objs.scores is not None:
            x, y = np.round(p.min(0)).astype(int)
            cv2.putText(vis, f"{objs.scores[i]:.2f}", (x, max(8, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return vis


def to_geojson(objs: Objects, img: SarImage) -> dict:
    """Polygons in map coordinates if the image is georeferenced, else pixel (x, y)."""
    feats = []
    tr = img.transform
    for i, p in enumerate(objs.polys):
        pts = [tuple(map(float, tr * (x, y))) if tr is not None else (float(x), float(y)) for x, y in p]
        pts.append(pts[0])
        props = {"class": objs.names[i], "score": float(objs.scores[i]) if objs.scores is not None else None}
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [pts]}, "properties": props})
    fc = {"type": "FeatureCollection", "features": feats,
          "properties": {"image": img.path, "pixel_spacing": img.spacing, "coords": "map" if tr is not None else "pixel"}}
    if img.crs is not None:
        fc["crs"] = {"type": "name", "properties": {"name": str(img.crs)}}
    return fc


def run_predict(det: TiledDetector, sources: list[Path], out: Path, pixel_spacing=None, target_spacing=None,
                normalize: dict | None = None, save_vis: bool = True, ground: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for src in sources:
        img = read_image(src, pixel_spacing=pixel_spacing, ground=ground)
        objs = det.detect(img, target_spacing, normalize)
        stem = Path(src).stem
        write_dota(out / f"{stem}.txt", objs, with_scores=True)
        (out / f"{stem}.geojson").write_text(json.dumps(to_geojson(objs, img)))
        if save_vis:
            cv2.imwrite(str(out / f"{stem}_det.png"), draw(to_uint8(img.data, **(normalize or {})), objs))
        print(f"{src}: {len(objs)} detections (spacing {img.spacing} -> {target_spacing})")
