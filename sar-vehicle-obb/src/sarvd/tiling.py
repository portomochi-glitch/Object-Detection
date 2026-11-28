"""Pixel-spacing resampling, overlapping tiling and small-image packing."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import clip_poly_to_window, transform_polys
from .io import Spacing


# ----------------------------------------------------------------------------- resample
def resample_to_spacing(img: np.ndarray, src: Spacing, dst: float | Spacing) -> tuple[np.ndarray, float, float]:
    """Resample (H,W) image from ``src`` (row, col) m/px to ``dst`` m/px.

    Returns (resampled, sy, sx) where sy/sx are the actual row/col scale factors
    (new = old * s), needed to map labels / detections between the two grids.
    Complex data is resampled on real & imaginary parts separately.
    """
    dst = (dst, dst) if np.isscalar(dst) else dst
    h, w = img.shape[:2]
    fy, fx = src[0] / dst[0], src[1] / dst[1]
    nh, nw = max(1, int(round(h * fy))), max(1, int(round(w * fx)))
    if (nh, nw) == (h, w):
        return img, 1.0, 1.0
    interp = cv2.INTER_AREA if (fy < 1 and fx < 1) else cv2.INTER_LINEAR
    if np.iscomplexobj(img):
        re = cv2.resize(img.real.astype(np.float32), (nw, nh), interpolation=interp)
        im = cv2.resize(img.imag.astype(np.float32), (nw, nh), interpolation=interp)
        out = re + 1j * im
    else:
        src_dtype = img.dtype
        work = img if src_dtype in (np.uint8, np.uint16, np.float32) else img.astype(np.float32)
        out = cv2.resize(work, (nw, nh), interpolation=interp)
    return out, nh / h, nw / w


# ----------------------------------------------------------------------------- tiling
def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets covering ``length`` with ``tile`` windows and fractional ``overlap``.
    The last window is snapped to the end so the image border is always covered."""
    if length <= tile:
        return [0]
    stride = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tile_grid(h: int, w: int, tile: int, overlap: float) -> list[tuple[int, int]]:
    return [(y, x) for y in tile_starts(h, tile, overlap) for x in tile_starts(w, tile, overlap)]


def extract_tile(img: np.ndarray, y0: int, x0: int, tile: int, pad_value: float = 0) -> np.ndarray:
    """Crop a tile and pad to (tile, tile) - keeps pixel scale fixed (no resize)."""
    crop = img[y0:y0 + tile, x0:x0 + tile]
    if crop.shape[0] == tile and crop.shape[1] == tile:
        return crop
    out = np.full((tile, tile) + img.shape[2:], pad_value, dtype=img.dtype)
    out[:crop.shape[0], :crop.shape[1]] = crop
    return out


def objects_in_window(polys: np.ndarray, cls_ids: list[int], y0: int, x0: int, tile: int,
                      min_visible: float = 0.5) -> tuple[np.ndarray, list[int]]:
    """Clip objects to a tile window; returns tile-relative polys and classes."""
    out_p, out_c = [], []
    if len(polys) == 0:
        return np.zeros((0, 4, 2), np.float32), []
    mins, maxs = polys.min(1), polys.max(1)
    sel = (maxs[:, 0] > x0) & (mins[:, 0] < x0 + tile) & (maxs[:, 1] > y0) & (mins[:, 1] < y0 + tile)
    for i in np.nonzero(sel)[0]:
        q = clip_poly_to_window(polys[i], x0, y0, x0 + tile, y0 + tile, min_visible)
        if q is not None:
            out_p.append(q)
            out_c.append(cls_ids[i])
    return np.array(out_p, np.float32).reshape(-1, 4, 2), out_c


# ----------------------------------------------------------------------------- packing
@dataclass
class ShelfPacker:
    """Packs images smaller than a tile onto (tile x tile) canvases without resizing,
    so pixel spacing is preserved while avoiding mostly-empty padded tiles."""
    tile: int = 512
    gap: int = 0
    pad_value: int = 0
    canvas: np.ndarray | None = None
    polys: list = field(default_factory=list)
    cls: list = field(default_factory=list)
    x: int = 0
    y: int = 0
    shelf_h: int = 0
    n_items: int = 0

    def _new(self):
        self.canvas = np.full((self.tile, self.tile), self.pad_value, np.uint8)
        self.polys, self.cls, self.x, self.y, self.shelf_h, self.n_items = [], [], 0, 0, 0, 0

    def add(self, img: np.ndarray, polys: np.ndarray, cls_ids: list[int]):
        """Add one image; yields a finished canvas (img, polys, cls) when one fills up."""
        h, w = img.shape[:2]
        assert h <= self.tile and w <= self.tile
        done = None
        if self.canvas is None:
            self._new()
        if self.x + w > self.tile:  # next shelf
            self.x, self.y, self.shelf_h = 0, self.y + self.shelf_h + self.gap, 0
        if self.y + h > self.tile:  # canvas full
            done = self.flush()
            self._new()
        self.canvas[self.y:self.y + h, self.x:self.x + w] = img
        if len(polys):
            self.polys.extend(list(transform_polys(polys, 1, 1, self.y, self.x)))
            self.cls.extend(cls_ids)
        self.x += w + self.gap
        self.shelf_h = max(self.shelf_h, h)
        self.n_items += 1
        return done

    def flush(self):
        if self.canvas is None or self.n_items == 0:
            return None
        out = (self.canvas, np.array(self.polys, np.float32).reshape(-1, 4, 2), list(self.cls))
        self.canvas = None
        return out
