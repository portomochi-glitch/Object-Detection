"""Oriented-box geometry: polygon <-> xywhr, clipping, rotated IoU and NMS."""
from __future__ import annotations

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon, box as shp_box


def poly_to_xywhr(polys: np.ndarray) -> np.ndarray:
    """(N,4,2) corner polygons -> (N,5) [cx, cy, w, h, theta(rad)] via minAreaRect."""
    polys = np.asarray(polys, dtype=np.float32).reshape(-1, 4, 2)
    out = np.zeros((len(polys), 5), dtype=np.float32)
    for i, p in enumerate(polys):
        (cx, cy), (w, h), a = cv2.minAreaRect(p)
        out[i] = (cx, cy, max(w, 1e-3), max(h, 1e-3), np.deg2rad(a))
    return out


def xywhr_to_poly(xywhr: np.ndarray) -> np.ndarray:
    xywhr = np.asarray(xywhr, dtype=np.float64).reshape(-1, 5)
    cx, cy, w, h, t = xywhr.T
    c, s = np.cos(t), np.sin(t)
    dx = np.stack([w / 2 * c, w / 2 * s], -1)
    dy = np.stack([-h / 2 * s, h / 2 * c], -1)
    ctr = np.stack([cx, cy], -1)
    return np.stack([ctr - dx - dy, ctr + dx - dy, ctr + dx + dy, ctr - dx + dy], 1).astype(np.float32)


def min_area_poly(points: np.ndarray) -> np.ndarray:
    """Minimum-area rectangle (4,2) around arbitrary points."""
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(points, dtype=np.float32))).astype(np.float32)


def transform_polys(polys: np.ndarray, sy: float = 1.0, sx: float = 1.0, oy: float = 0.0, ox: float = 0.0) -> np.ndarray:
    """Scale then offset polygon coordinates: x' = x*sx + ox, y' = y*sy + oy.

    For anisotropic scaling a rectangle becomes a parallelogram, so the result is
    re-fitted with a min-area rectangle when sx != sy.
    """
    p = np.asarray(polys, dtype=np.float32).reshape(-1, 4, 2).copy()
    p[..., 0] = p[..., 0] * sx + ox
    p[..., 1] = p[..., 1] * sy + oy
    if abs(sx - sy) > 1e-6 * max(sx, sy):
        p = np.stack([min_area_poly(q) for q in p]) if len(p) else p
    return p


def clip_poly_to_window(poly: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                        min_visible: float = 0.5) -> np.ndarray | None:
    """Clip one OBB to a window. Returns window-relative (4,2) poly or None if
    less than ``min_visible`` of its area falls inside."""
    pg = Polygon(poly)
    if not pg.is_valid:
        pg = pg.buffer(0)
    area = pg.area
    if area <= 0:
        return None
    inter = pg.intersection(shp_box(x0, y0, x1, y1))
    if inter.is_empty:
        return None
    frac = inter.area / area
    if frac < min_visible:
        return None
    if frac > 0.98:
        out = np.asarray(poly, dtype=np.float32)
    else:
        out = min_area_poly(np.asarray(inter.exterior.coords if hasattr(inter, "exterior") else inter.convex_hull.exterior.coords))
    out = out - np.array([x0, y0], dtype=np.float32)
    out[:, 0] = np.clip(out[:, 0], 0, x1 - x0)
    out[:, 1] = np.clip(out[:, 1], 0, y1 - y0)
    return out


# ----------------------------------------------------------------------------- IoU
def _cov(xywhr: np.ndarray):
    w2, h2, r = xywhr[:, 2] ** 2 / 12.0, xywhr[:, 3] ** 2 / 12.0, xywhr[:, 4]
    c, s = np.cos(r), np.sin(r)
    return w2 * c * c + h2 * s * s, w2 * s * s + h2 * c * c, (w2 - h2) * c * s


def probiou(a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Probabilistic IoU (Gaussian / Hellinger) between xywhr boxes, (N,5)x(M,5)->(N,M).

    Same formulation Ultralytics uses for OBB NMS; fast and smooth."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a1, b1, c1 = (v[:, None] for v in _cov(a))
    a2, b2, c2 = (v[None, :] for v in _cov(b))
    x1, y1 = a[:, 0:1], a[:, 1:2]
    x2, y2 = b[None, :, 0], b[None, :, 1]
    den = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps
    t1 = ((a1 + a2) * (y1 - y2) ** 2 + (b1 + b2) * (x1 - x2) ** 2) / den * 0.25
    t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / den * 0.5
    t3 = 0.5 * np.log(den / (4 * np.sqrt(np.clip(a1 * b1 - c1 ** 2, 0, None) * np.clip(a2 * b2 - c2 ** 2, 0, None)) + eps) + eps)
    bd = np.clip(t1 + t2 + t3, eps, 100.0)
    return 1.0 - np.sqrt(1.0 - np.exp(-bd) + eps)


def to_shapely(polys: np.ndarray) -> np.ndarray:
    polys = np.asarray(polys, dtype=np.float64).reshape(-1, 4, 2)
    geoms = shapely.polygons(polys)
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms[bad] = shapely.make_valid(geoms[bad])
    return geoms


def poly_iou_one_to_many(g: shapely.Geometry, gs: np.ndarray, areas_g: float, areas: np.ndarray) -> np.ndarray:
    inter = shapely.area(shapely.intersection(g, gs))
    return inter / np.maximum(areas_g + areas - inter, 1e-9)


def nms_rotated(polys: np.ndarray, scores: np.ndarray, iou_thr: float = 0.3, classes: np.ndarray | None = None,
                method: str = "poly") -> np.ndarray:
    """Greedy rotated NMS. Returns kept indices (sorted by score).

    ``method``: ``poly`` (exact polygon IoU, default) or ``probiou``.
    Memory is O(N); an axis-aligned pre-filter keeps it fast for large scenes.
    """
    polys = np.asarray(polys, dtype=np.float32).reshape(-1, 4, 2)
    n = len(polys)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.zeros(n, dtype=np.int64) if classes is None else np.asarray(classes).astype(np.int64)
    order = np.argsort(-scores, kind="stable")
    polys, classes = polys[order], classes[order]
    mins, maxs = polys.min(1), polys.max(1)
    if method == "probiou":
        xywhr = poly_to_xywhr(polys)
    else:
        geoms = to_shapely(polys)
        areas = shapely.area(geoms)
    alive = np.ones(n, dtype=bool)
    keep = []
    for i in range(n):
        if not alive[i]:
            continue
        keep.append(i)
        cand = np.nonzero(alive)[0]
        cand = cand[cand > i]
        if cand.size == 0:
            continue
        ov = (mins[cand, 0] <= maxs[i, 0]) & (maxs[cand, 0] >= mins[i, 0]) & \
             (mins[cand, 1] <= maxs[i, 1]) & (maxs[cand, 1] >= mins[i, 1]) & (classes[cand] == classes[i])
        cand = cand[ov]
        if cand.size == 0:
            continue
        if method == "probiou":
            iou = probiou(xywhr[i:i + 1], xywhr[cand])[0]
        else:
            iou = poly_iou_one_to_many(geoms[i], geoms[cand], areas[i], areas[cand])
        alive[cand[iou > iou_thr]] = False
    return order[np.asarray(keep, dtype=np.int64)]
