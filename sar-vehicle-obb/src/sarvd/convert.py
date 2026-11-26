"""Complex SAR (SICD / SLC / complex TIFF / npy) -> detected TIFF with pixel spacing.

Remaps (``--remap``):
  db        20*log10|x|, percentile stretch (default; matches detector normalisation)
  density   NGA/sarpy-style 'density' remap (log, anchored at the mean amplitude)
  nrl       linear below a knee (99th pct), log-compressed above (NRL-style)
  sqrt      |x|^0.5  (quarter-power of intensity), percentile stretch
  linear    |x| percentile stretch
  amplitude float32 |x| (no display remap - normalise later in sarvd)
  intensity float32 |x|^2
  sarpy:<name>  delegate to sarpy.visualization.remap (e.g. sarpy:nrl, sarpy:pedf)

Optional multilooking (``--looks R C``) averages intensity in RxC windows (reduces
speckle, coarsens spacing accordingly).  ``--ground`` records a first-order ground
range spacing (slant spacing / cos(graze)) - not a full orthorectification; use
sarpy.processing.ortho_rectify, umbra-py or SNAP for geocoded products.

The output TIFF stores pixel spacing in the ImageDescription JSON and a sidecar
``.json`` so ``sarvd predict`` picks it up automatically.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .io import SarImage, read_image


def _pct(x, lo=1.0, hi=99.8):
    s = x[:: max(1, x.shape[0] // 512), :: max(1, x.shape[1] // 512)].ravel() if x.ndim == 2 else x.ravel()
    return np.nanpercentile(s, lo), np.nanpercentile(s, hi)


def _stretch(x, lo, hi, bits):
    top = 255 if bits == 8 else 65535
    out = np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1) * top
    return out.astype(np.uint8 if bits == 8 else np.uint16)


def remap(data: np.ndarray, method: str = "db", bits: int = 8) -> np.ndarray:
    amp = np.abs(data).astype(np.float32)
    if method == "amplitude":
        return amp
    if method == "intensity":
        return amp ** 2
    if method.startswith("sarpy:"):
        from sarpy.visualization import remap as R  # type: ignore

        fn = R.get_registered_remap(method.split(":", 1)[1], bit_depth=bits)
        return fn(data)
    if method == "db":
        x = 20 * np.log10(np.maximum(amp, 1e-6))
        return _stretch(x, *_pct(np.where(x > -110, x, np.nan)), bits)
    if method == "sqrt":
        x = np.sqrt(amp)
        return _stretch(x, *_pct(x), bits)
    if method == "linear":
        return _stretch(amp, *_pct(amp), bits)
    if method == "density":
        # amplitude_to_density as in sarpy: dmin=30, mmult=40
        dmin, mmult = 30.0, 40.0
        mean = float(np.mean(amp[np.isfinite(amp)])) + 1e-12
        cl, ch = 0.8 * mean, mmult * 0.8 * mean
        slope = (255 - dmin) / np.log10(ch / cl)
        dens = slope * np.log10(np.maximum(amp, cl * 1e-3)) + (dmin - slope * np.log10(cl))
        return _stretch(dens, 0, 255, bits)
    if method == "nrl":
        knee_v = 0.8  # fraction of output range for the linear part
        p_lo, p_knee = _pct(amp, 1.0, 99.0)
        amax = float(amp.max()) + 1e-12
        lin = np.clip((amp - p_lo) / max(p_knee - p_lo, 1e-12), 0, 1) * knee_v
        logp = knee_v + (1 - knee_v) * np.log10(np.maximum(amp / p_knee, 1)) / max(np.log10(amax / p_knee), 1e-6)
        x = np.where(amp <= p_knee, lin, logp)
        return _stretch(x, 0, 1, bits)
    raise ValueError(f"Unknown remap {method}")


def multilook(data: np.ndarray, looks: tuple[int, int]) -> np.ndarray:
    lr, lc = looks
    if lr <= 1 and lc <= 1:
        return data
    inten = np.abs(data).astype(np.float32) ** 2
    h, w = (inten.shape[0] // lr) * lr, (inten.shape[1] // lc) * lc
    inten = inten[:h, :w].reshape(h // lr, lr, w // lc, lc).mean((1, 3))
    return np.sqrt(inten)


def convert(src: str | Path, out: str | Path, method: str = "db", bits: int = 8, looks=(1, 1),
            ground: bool = False, pixel_spacing=None, transpose: bool = False) -> Path:
    img: SarImage = read_image(src, pixel_spacing=pixel_spacing, ground=ground)
    data = img.data
    if transpose:  # e.g. SICD rows=range: transpose to put azimuth vertical if preferred
        data = data.T
    data = multilook(data, looks)
    spacing = img.spacing
    if spacing is not None:
        if transpose:
            spacing = (spacing[1], spacing[0])
        spacing = (spacing[0] * looks[0], spacing[1] * looks[1])
    arr = remap(data, method, bits)
    meta = {k: v for k, v in img.meta.items() if isinstance(v, (int, float, str, type(None)))}
    meta.update(source=str(src), remap=method, looks=list(looks), transposed=transpose)
    if spacing:
        meta.update(pixel_spacing_row=spacing[0], pixel_spacing_col=spacing[1])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import tifffile

    tifffile.imwrite(out, arr, description=json.dumps(meta), compression="zlib",
                     tile=(256, 256) if min(arr.shape) >= 256 else None)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"{src} -> {out}  {arr.shape} {arr.dtype}  spacing={spacing}")
    return out
