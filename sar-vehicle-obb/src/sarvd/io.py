"""Image I/O with pixel-spacing bookkeeping.

Supported inputs
----------------
* 8/16-bit PNG/JPG/BMP (detected or remapped imagery, e.g. SIVED chips)
* GeoTIFF / TIFF: real (amplitude, intensity, dB, uint8/uint16/float) or complex
  (CInt16 / CFloat32, or 2-band I/Q)
* SICD / NITF and other complex formats readable by ``sarpy`` (optional dependency)
* ``.npy`` arrays (real or complex)

Pixel spacing priority (metres / pixel, as ``(row, col)``):
  1. explicit user value (``--pixel-spacing 0.3`` or ``0.3,0.25``)
  2. sidecar ``<image>.json`` or TIFF ImageDescription JSON written by ``sarvd convert``
  3. GeoTIFF geotransform in a projected CRS (metres)
  4. SICD Grid.Row.SS / Grid.Col.SS (ground-projected approximately if requested)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
TIF_EXTS = {".tif", ".tiff"}
SICD_EXTS = {".ntf", ".nitf", ".nsf", ".sicd", ".h5", ".hdf5"}
ALL_EXTS = IMG_EXTS | TIF_EXTS | SICD_EXTS | {".npy"}

Spacing = tuple[float, float]


@dataclass
class SarImage:
    data: np.ndarray                    # (H, W) real or complex
    spacing: Spacing | None = None      # (row, col) metres / pixel
    path: str = ""
    transform: Any = None               # rasterio Affine if georeferenced
    crs: Any = None
    meta: dict = field(default_factory=dict)

    @property
    def is_complex(self) -> bool:
        return np.iscomplexobj(self.data)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[:2]


def parse_spacing(value: Any) -> Spacing | None:
    """'0.3' -> (0.3, 0.3); '0.3,0.25' -> (0.3, 0.25); (a, b) -> (a, b)."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return (float(value), float(value))
    if isinstance(value, str):
        parts = [p for p in value.replace("x", ",").split(",") if p.strip()]
        vals = [float(p) for p in parts]
    else:
        vals = [float(v) for v in value]
    if len(vals) == 1:
        return (vals[0], vals[0])
    if len(vals) == 2:
        return (vals[0], vals[1])
    raise ValueError(f"Cannot parse pixel spacing from {value!r}")


def _spacing_from_meta(meta: dict) -> Spacing | None:
    for rk, ck in (("pixel_spacing_row", "pixel_spacing_col"), ("row_spacing", "col_spacing")):
        if rk in meta and ck in meta:
            return (float(meta[rk]), float(meta[ck]))
    if "pixel_spacing" in meta:
        return parse_spacing(meta["pixel_spacing"])
    if "gsd" in meta:
        return parse_spacing(meta["gsd"])
    return None


def _read_sidecar(path: Path) -> dict:
    for cand in (path.with_suffix(path.suffix + ".json"), path.with_suffix(".json")):
        if cand.exists() and cand != path:
            try:
                return json.loads(cand.read_text())
            except json.JSONDecodeError:
                pass
    return {}


def _spacing_from_transform(transform, crs, shape) -> Spacing | None:
    if transform is None or crs is None:
        return None
    try:
        if crs.is_projected:
            # assume linear units are metres (true for UTM etc.)
            return (abs(transform.e), abs(transform.a))
        if crs.is_geographic:
            lat = transform.f + transform.e * shape[0] / 2
            m_per_deg = 111_320.0
            return (abs(transform.e) * m_per_deg, abs(transform.a) * m_per_deg * math.cos(math.radians(lat)))
    except Exception:  # pragma: no cover - defensive
        return None
    return None


def _read_tiff(path: Path) -> SarImage:
    meta: dict = {}
    transform = crs = None
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as ds:
            arr = ds.read()
            transform, crs = ds.transform, ds.crs
            tags = ds.tags()
            meta.update({k.lower(): v for k, v in tags.items()})
            if "tifftag_imagedescription" in meta:
                try:
                    meta.update(json.loads(meta["tifftag_imagedescription"]))
                except (json.JSONDecodeError, TypeError):
                    pass
            if transform is not None and transform.is_identity:
                transform = None
    except ImportError:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            arr = tf.asarray()
            desc = tf.pages[0].description
            if desc:
                try:
                    meta.update(json.loads(desc))
                except json.JSONDecodeError:
                    pass
        if arr.ndim == 3 and arr.shape[-1] in (2, 3, 4) and arr.shape[0] > 4:
            arr = np.moveaxis(arr, -1, 0)
        if arr.ndim == 2:
            arr = arr[None]
    data = _bands_to_2d(arr, meta)
    return SarImage(data=data, path=str(path), transform=transform, crs=crs, meta=meta)


def _bands_to_2d(arr: np.ndarray, meta: dict) -> np.ndarray:
    """(B,H,W) -> (H,W). 2 bands are treated as I/Q unless meta says otherwise."""
    if arr.ndim == 2:
        return arr
    if arr.shape[0] == 1:
        return arr[0]
    if arr.shape[0] == 2 and meta.get("bands", "iq") == "iq":
        return arr[0].astype(np.float32) + 1j * arr[1].astype(np.float32)
    # RGB(A) quicklook -> luminance
    return cv2.cvtColor(np.moveaxis(arr[:3], 0, -1), cv2.COLOR_RGB2GRAY)


def read_sicd(path: Path, ground: bool = False) -> SarImage:
    """Read complex data + spacing with sarpy (SICD, Capella, ICEYE, S1 SLC, RCM, ...)."""
    try:
        from sarpy.io.complex.converter import open_complex  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading SICD/complex products needs sarpy: pip install 'sarvd[complex]'") from e
    reader = open_complex(str(path))
    sicd = reader.get_sicds_as_tuple()[0]
    data = reader[:, :]
    if isinstance(data, (list, tuple)):
        data = data[0]
    row_ss, col_ss = float(sicd.Grid.Row.SS), float(sicd.Grid.Col.SS)
    plane = str(getattr(sicd.Grid, "ImagePlane", "SLANT") or "SLANT").upper()
    graze = float(sicd.SCPCOA.GrazeAng) if sicd.SCPCOA is not None and sicd.SCPCOA.GrazeAng else None
    meta = dict(row_ss=row_ss, col_ss=col_ss, image_plane=plane, graze_deg=graze,
                row_res=float(sicd.Grid.Row.ImpRespWid), col_res=float(sicd.Grid.Col.ImpRespWid),
                collector=getattr(sicd.CollectionInfo, "CollectorName", None))
    spacing = (row_ss, col_ss)
    if ground and plane == "SLANT" and graze:
        # first-order slant->ground: range spacing grows by 1/cos(graze); azimuth unchanged
        spacing = (row_ss / math.cos(math.radians(graze)), col_ss)
        meta["plane"] = "ground_approx"
    meta["pixel_spacing_row"], meta["pixel_spacing_col"] = spacing
    return SarImage(data=np.asarray(data), spacing=spacing, path=str(path), meta=meta)


def read_image(path: str | Path, pixel_spacing: Any = None, ground: bool = False) -> SarImage:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in IMG_EXTS:
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if data is None:
            raise IOError(f"Could not read {path}")
        if data.ndim == 3:
            data = cv2.cvtColor(data[..., :3], cv2.COLOR_BGR2GRAY)
        img = SarImage(data=data, path=str(path))
    elif ext in TIF_EXTS:
        img = _read_tiff(path)
    elif ext == ".npy":
        img = SarImage(data=np.load(path), path=str(path))
    elif ext in SICD_EXTS or path.is_dir():
        img = read_sicd(path, ground=ground)
    else:
        raise ValueError(f"Unsupported image type: {path}")

    img.meta.update(_read_sidecar(path))
    sp = parse_spacing(pixel_spacing) or _spacing_from_meta(img.meta) or img.spacing \
        or _spacing_from_transform(img.transform, img.crs, img.shape)
    img.spacing = sp
    return img


# --------------------------------------------------------------------------- display
def to_uint8(data: np.ndarray, method: str = "db_percentile", low_pct: float = 1.0,
             high_pct: float = 99.8, db_range: float | None = None, input_is_db: bool = False) -> np.ndarray:
    """Map SAR data (complex / amplitude / uint16 / float) to uint8 for the detector.

    uint8 input is returned unchanged.  ``method``:
      * ``db_percentile`` - 20*log10(|x|), stretch between percentiles (default)
      * ``db_range``      - 20*log10(|x|), top at ``high_pct`` percentile, fixed ``db_range`` dB window
      * ``linear_percentile`` - linear amplitude stretch between percentiles
      * ``sqrt``          - square-root (quarter-power of intensity) then percentile stretch
    """
    if data.dtype == np.uint8 and not np.iscomplexobj(data):
        return data
    amp = np.abs(data).astype(np.float32) if np.iscomplexobj(data) else data.astype(np.float32)
    finite = np.isfinite(amp)
    if not finite.all():
        amp = np.where(finite, amp, 0)
    sample = amp[:: max(1, amp.shape[0] // 512), :: max(1, amp.shape[1] // 512)].ravel()
    if method.startswith("db"):
        x = amp if input_is_db else 20.0 * np.log10(np.maximum(amp, 1e-6))
        s = sample if input_is_db else 20.0 * np.log10(np.maximum(sample, 1e-6))
        s = s[s > (-110 if not input_is_db else -np.inf)]
        hi = np.percentile(s, high_pct) if s.size else 0.0
        lo = (hi - db_range) if (method == "db_range" and db_range) else (np.percentile(s, low_pct) if s.size else -60.0)
    elif method == "sqrt":
        x, s = np.sqrt(amp), np.sqrt(sample)
        lo, hi = np.percentile(s, low_pct), np.percentile(s, high_pct)
    elif method == "linear_percentile":
        x, s = amp, sample
        lo, hi = np.percentile(s, low_pct), np.percentile(s, high_pct)
    else:
        raise ValueError(f"Unknown normalisation method {method}")
    out = (x - lo) / max(hi - lo, 1e-6) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def list_images(src: str | Path) -> list[Path]:
    src = Path(src)
    if src.is_file():
        return [src]
    if not src.exists():
        raise FileNotFoundError(src)
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in ALL_EXTS and not p.name.endswith(".json"))
