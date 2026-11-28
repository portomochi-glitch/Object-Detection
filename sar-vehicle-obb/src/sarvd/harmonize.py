"""Make NEW SAR imagery look like the SIVED training data before running the detector.

A detector trained on SIVED has learnt vehicles at certain sizes in pixels, a certain speckle texture
and a certain uint8 contrast. New data differs in all three; this module measures SIVED, measures the new
data, and converts the new data so the detector sees what it was trained on - without using labels.

Steps (``python scripts/harmonize_sar.py <command> ...``; details in docs/new_data.md):

``reference``  Measure SIVED training images exactly as the training pipeline sees them (resampled to each
               detector pixel spacing): uint8 histogram / quantiles, speckle texture (local std and
               autocorrelation width in homogeneous clutter), vehicle sizes in metres.  Run once.

``harmonize``  For every new product (SICD / complex or float TIFF / .npy / uint8 PNG):
   1. read data + pixel spacing (metadata, sidecar JSON or ``--pixel-spacing``; ``--ground`` projects SICD
      slant range to ground range so vehicles have their true size in metres);
   2. complex only: estimate the spectral weighting along range and azimuth; if the spectrum is flatter than
      a Taylor window (= weak or no weighting -> strong sidelobes) whiten it and apply a Taylor (-35 dB)
      window, i.e. bring the sidelobe level down to what weighted training data shows;
   3. detect (|s|) and convert to dB - the log domain turns multiplicative speckle into an additive term of
      constant spread, so ONE contrast window suits every scene;
   4. contrast = **anchored dB window**: u8 = 255 * clip((dB - anchor + a) / (a + b), 0, 1) ** gamma.
      The anchor is the median dB of each input file (``--anchor image``, default) or of all files together
      (``--anchor dataset``).  SIVED chips have a near-constant clipped fraction (~1.7 % black, 1-2 % white)
      while their median brightness varies a lot - i.e. SIVED was stretched once per SCENE and then cut into
      chips.  One file = one collection/scene -> ``image`` reproduces that; many chips cut from the same
      collection -> ``dataset`` (keeps a dark field darker than a town, as in SIVED).  (a, b, gamma) are shared by all
      images and fitted so that the uint8 quantiles AT THE DETECTOR SPACING match SIVED (clutter body
      weighted more than the bright tail, which is scene content);
   5. detector spacing: for every training spacing that does not need > 2x upsampling, compare speckle
      texture (local std, autocorrelation width) and quantiles with SIVED at that spacing and pick the
      best match (or force one with ``--target-spacing``).  The true spacing is kept in the sidecar, so
      vehicle sizes in metres stay correct whichever detector spacing is chosen;
   6. write ``images/<stem>.png`` (uint8, native grid) + ``images/<stem>.png.json`` (pixel spacing, chosen detector spacing,
      contrast parameters) - ``sarvd predict/eval`` resample them exactly like the training data - plus
      previews at the detector spacing and ``harmonize_report.json`` / ``harmonize_report.png``.

``selftest``   Proves the procedure on data with a known answer: SIVED test images are turned into a fake
               "other sensor" (unknown gain and dB scale, complex with random phase) and harmonised; the
               result must reproduce the original uint8 images far better than a per-image percentile stretch. Also checks that the apodization
               detects unweighted spectra and lowers a point target's sidelobes from -13 dB to Taylor level.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from .artifacts import display_to_amplitude, window_1d
from .io import list_images, read_image, to_uint8
from .tiling import resample_to_spacing

TRAIN_SPACINGS = (0.1, 0.15, 0.25, 0.35, 0.5)
SIVED_SPACING = {"MSTAR": 0.202, "FARAD": 0.1, "MiniSAR": 0.1}
MAX_UPSAMPLE = 2.0
QS = np.array([1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5])
QW = np.array([0.5, 1, 1, 1, 1, 1, 1, 1, 0.5, 0.25])  # bright tail = scene content -> weighted less
GOOD, OK = "good", "ok"


# =============================================================================== measurements
def hist_quantiles(hist: np.ndarray, qs=QS) -> np.ndarray:
    c = np.cumsum(hist, dtype=np.float64)
    c /= max(c[-1], 1.0)
    return np.array([float(np.searchsorted(c, q / 100.0)) for q in qs])


def texture_stats(img: np.ndarray, valid: np.ndarray | None = None, win: int = 32, max_windows: int = 300,
                  clip_u8: bool = False, seed: int = 0) -> dict | None:
    """Speckle texture of homogeneous clutter: median local std and autocorrelation (ACF) half-width.

    Homogeneous windows = typical brightness (block mean between its 20th and 80th percentile) and the
    40 % lowest std among those (no edges / targets).  The ACF half-width (lag where the normalised ACF
    falls below 0.5) measures how many pixels one resolution cell spans - it reveals oversampling /
    smoothing differences that the pixel spacing alone does not.
    """
    x = img.astype(np.float32)
    h, w = x.shape
    ny, nx = h // win, w // win
    if ny < 1 or nx < 1:
        return None
    blocks = x[:ny * win, :nx * win].reshape(ny, win, nx, win).transpose(0, 2, 1, 3).reshape(-1, win, win)
    keep = np.ones(len(blocks), bool)
    if valid is not None:
        vb = valid[:ny * win, :nx * win].reshape(ny, win, nx, win).transpose(0, 2, 1, 3).reshape(-1, win, win)
        keep &= vb.all((1, 2))
    if clip_u8:
        keep &= ((blocks <= 0.5) | (blocks >= 254.5)).mean((1, 2)) < 0.05
    blocks = blocks[keep]
    if len(blocks) < 4:
        return None
    mean, std = blocks.mean((1, 2)), blocks.std((1, 2))
    lo, hi = np.percentile(mean, [20, 80])
    cand = np.nonzero((mean >= lo) & (mean <= hi))[0]
    if len(cand) < 2:
        cand = np.arange(len(blocks))
    cand = cand[std[cand] <= np.percentile(std[cand], 40)]
    if len(cand) > max_windows:
        cand = np.random.default_rng(seed).choice(cand, max_windows, replace=False)
    z = blocks[cand] - mean[cand, None, None]
    p = np.abs(np.fft.rfft2(z, s=(2 * win, 2 * win))) ** 2
    acf = np.fft.irfft2(p, s=(2 * win, 2 * win))
    acf = (acf / np.maximum(acf[:, :1, :1], 1e-12)).mean(0)
    row, col = acf[:9, 0], acf[0, :9]

    def half(a):
        k = int(np.argmax(a < 0.5)) if (a < 0.5).any() else len(a) - 1
        return float(k - 1 + (a[k - 1] - 0.5) / max(a[k - 1] - a[k], 1e-9)) if k > 0 else 0.0

    return dict(local_std=float(np.median(std[cand])), acf_row=[round(float(v), 4) for v in row],
                acf_col=[round(float(v), 4) for v in col], acf_half_row=half(row), acf_half_col=half(col),
                n_windows=int(len(cand)))


def summarize(hist: np.ndarray, tex: list[dict]) -> dict:
    tex = [t for t in tex if t]
    out = dict(hist=[int(v) for v in hist], quantiles=hist_quantiles(hist).tolist(), n_pixels=int(hist.sum()))
    if tex:
        out.update(local_std=float(np.median([t["local_std"] for t in tex])),
                   acf_row=np.mean([t["acf_row"] for t in tex], 0).round(4).tolist(),
                   acf_col=np.mean([t["acf_col"] for t in tex], 0).round(4).tolist(),
                   acf_half_row=float(np.median([t["acf_half_row"] for t in tex])),
                   acf_half_col=float(np.median([t["acf_half_col"] for t in tex])))
    return out


def compare(new: dict, ref: dict) -> dict:
    """Distances between harmonised data and SIVED at the same detector spacing, with verdicts."""
    cn = np.cumsum(new["hist"]) / max(sum(new["hist"]), 1)
    cr = np.cumsum(ref["hist"]) / max(sum(ref["hist"]), 1)
    q_mae = float(np.mean(np.abs(np.array(new["quantiles"]) - np.array(ref["quantiles"]))))
    out = dict(quantile_mae=q_mae, wasserstein=float(np.abs(cn - cr).sum()), ks=float(np.abs(cn - cr).max()))
    if "local_std" in new and "local_std" in ref:
        out["speckle_std_ratio"] = new["local_std"] / max(ref["local_std"], 1e-6)
        an = math.sqrt(max(new["acf_half_row"], 1e-3) * max(new["acf_half_col"], 1e-3))
        ar = math.sqrt(max(ref["acf_half_row"], 1e-3) * max(ref["acf_half_col"], 1e-3))
        out["acf_width_ratio"] = an / ar
        out["texture_mismatch"] = float(np.mean([abs(math.log(out["speckle_std_ratio"])), abs(math.log(an / ar))]))
    out["score"] = out.get("texture_mismatch", 0.0) + q_mae / 100.0
    out["verdict"] = verdicts(out)
    return out


def _band(v, good, ok):
    return GOOD if v <= good else (OK if v <= ok else "BAD")


def _ratio_band(r, good=1.25, ok=1.5):
    r = max(r, 1 / r)
    return GOOD if r <= good else (OK if r <= ok else "BAD")


def verdicts(c: dict) -> dict:
    v = dict(quantiles=_band(c["quantile_mae"], 6, 12), histogram=_band(c["wasserstein"], 6, 12))
    if "speckle_std_ratio" in c:
        v["speckle_std"] = _ratio_band(c["speckle_std_ratio"])
        v["resolution_texture"] = _ratio_band(c["acf_width_ratio"])
    if "vehicle_length_ratio" in c:
        v["vehicle_size"] = _ratio_band(c["vehicle_length_ratio"], 1.18, 1.33)
    return v


ADVICE = {
    "quantiles": "contrast differs from SIVED: check that --kind is right (complex/amplitude/dB/display) and "
                 "that nodata borders are zero; try --no-gamma or --per-image",
    "histogram": "see 'quantiles'",
    "speckle_std": "speckle spread differs (number of looks / averaging): a coarser --target-spacing averages "
                   "more; large ratios also follow from wrong pixel-spacing metadata",
    "resolution_texture": "ratio > 1: new data smoother / more oversampled than SIVED at this spacing -> coarser "
                          "detector spacing; ratio < 1: sharper or aliased -> check the spacing metadata",
    "vehicle_size": "vehicles are not their SIVED size in metres (SIVED median: 5.3 m cars FARAD/MiniSAR, 7.7 m "
                    "MSTAR military; --ref-sensor FARAD for car scenes): check the pixel spacing first (slant vs "
                    "ground range? --ground for SICD); if it is right, look at the detector boxes - one box over "
                    "several parked cars, trucks or structures inflates the median",
}


# =============================================================================== reference
def vehicle_lengths_m(polys: list[np.ndarray], spacing: tuple[float, float]) -> list[tuple[float, float]]:
    out = []
    for p in polys:
        q = np.asarray(p, np.float32).reshape(4, 2) * np.array([spacing[1], spacing[0]], np.float32)
        (_, _), (a, b), _ = cv2.minAreaRect(q)
        out.append((max(a, b), min(a, b)))
    return out


def read_dota(path: Path) -> list[np.ndarray]:
    polys = []
    if path.exists():
        for ln in path.read_text().splitlines():
            p = ln.split()
            if len(p) >= 8:
                try:
                    polys.append(np.array(p[:8], np.float32).reshape(4, 2))
                except ValueError:
                    continue
    return polys


def _size_summary(lw: list[tuple[float, float]]) -> dict:
    if not lw:
        return {}
    a = np.array(lw)
    return dict(n=len(a), length_p10=float(np.percentile(a[:, 0], 10)), length_p50=float(np.median(a[:, 0])),
                length_p90=float(np.percentile(a[:, 0], 90)), width_p50=float(np.median(a[:, 1])))


def build_reference(sived_root: str | Path, spacings=TRAIN_SPACINGS, split: str = "train",
                    max_images: int | None = None, seed: int = 0) -> dict:
    root = Path(sived_root)
    sub = {"train": "train", "val": "valid", "test": "test"}[split]
    files = sorted((root / "ImageSets/images" / sub).glob("*.jpg"))
    if not files:
        raise SystemExit(f"no SIVED images under {root}/ImageSets/images/{sub}")
    if max_images and len(files) > max_images:
        files = sorted(np.random.default_rng(seed).choice(files, max_images, replace=False).tolist())
    acc: dict = {}
    sizes: dict = {"all": []}
    for i, f in enumerate(files):
        f = Path(f)
        sensor = f.stem.split("_")[0]
        sp0 = SIVED_SPACING.get(sensor, 0.1)
        u8 = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        lw = vehicle_lengths_m(read_dota(root / "ImageSets/labelTxt" / sub / f"{f.stem}.txt"), (sp0, sp0))
        sizes.setdefault(sensor, []).extend(lw)
        sizes["all"].extend(lw)
        for s in spacings:
            if sp0 / s > MAX_UPSAMPLE + 1e-6:
                continue
            ut, _, _ = resample_to_spacing(u8, (sp0, sp0), s)
            hist = np.bincount(ut.ravel(), minlength=256)
            tex = texture_stats(ut, clip_u8=True, seed=i)
            for key in (sensor, "all"):
                a = acc.setdefault(f"{s:g}", {}).setdefault(key, {"hist": np.zeros(256, np.int64), "tex": [], "n": 0})
                a["hist"] += hist
                a["tex"].append(tex)
                a["n"] += 1
        if (i + 1) % 200 == 0:
            print(f"  reference: {i + 1}/{len(files)} images", flush=True)
    ref = dict(meta=dict(source=str(root), split=split, n_images=len(files), spacings=[float(s) for s in spacings],
                         sived_spacing=SIVED_SPACING, max_upsample=MAX_UPSAMPLE),
               vehicle_m={k: _size_summary(v) for k, v in sizes.items()}, spacings={})
    for s, d in acc.items():
        ref["spacings"][s] = {k: dict(summarize(v["hist"], v["tex"]), n_images=v["n"]) for k, v in d.items()}
    return ref


# =============================================================================== complex: spectral weighting
def _largest_circular_run(mask: np.ndarray) -> tuple[int, int]:
    n = len(mask)
    if mask.all():
        return 0, n
    if not mask.any():
        return 0, 0
    first_false = int(np.argmin(mask))
    m = np.roll(mask, -first_false)  # starts with False -> no run wraps
    best, cur, start = (0, 0), 0, 0
    for i, v in enumerate(m):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[1]:
                best = (start, cur)
        else:
            cur = 0
    return (best[0] + first_false) % n, best[1]


def analyse_spectrum(cx: np.ndarray, axis: int, max_lines: int = 512, thr: float = 0.05) -> dict:
    """Mean power spectrum along ``axis``: occupied band, oversampling factor and edge/centre flatness.

    flatness = mean power at 10-20 % and 80-90 % of the band / power at its centre:
    ~1 unweighted (rect, PSLR -13 dB), ~0.2 Taylor-35, ~0.07 Hamming.
    """
    n, m = cx.shape[axis], cx.shape[1 - axis]
    take = np.linspace(0, m - 1, min(m, max_lines)).astype(int)
    lines = cx[:, take] if axis == 0 else cx[take, :]
    prof = (np.abs(np.fft.fft(lines, axis=axis)) ** 2).mean(axis=1 - axis)
    k = max(3, n // 64)
    prof = np.real(np.fft.ifft(np.fft.fft(prof) * np.fft.fft(np.r_[np.ones(k), np.zeros(n - k)] / k)))
    prof = np.roll(prof, -(k // 2))
    prof = np.maximum(prof / max(prof.max(), 1e-20), 0)
    start, length = _largest_circular_run(prof > thr)
    idx = (start + np.arange(length)) % n
    band = prof[idx]
    q = max(1, length // 10)
    edge = np.r_[band[q:2 * q], band[length - 2 * q:length - q]].mean() if length >= 10 else 1.0
    centre = band[4 * q:6 * q].mean() if length >= 10 else 1.0
    return dict(n=int(n), band_start=int(start), band_len=int(length), oversample=float(n / max(length, 1)),
                flatness=float(edge / max(centre, 1e-12)), profile=prof)


def reweight_spectrum(cx: np.ndarray, mode: str = "auto", window: str = "taylor", flat_thr: float = 0.35,
                      max_gain: float = 4.0, strip: int = 1024) -> tuple[np.ndarray, dict]:
    """Whiten the estimated spectral weighting and apply ``window`` (Taylor nbar 4, -35 dB by default).

    ``mode``: auto (only axes whose spectrum is flatter than ``flat_thr``, i.e. weaker weighting than the
    target -> stronger sidelobes), always, none.  Works on any existing weighting because the measured
    profile is divided out first; the gain is limited to ``max_gain`` near the band edges.
    """
    info = {}
    cx = np.asarray(cx, np.complex64)
    for axis, name in ((0, "rows"), (1, "cols")):
        st = analyse_spectrum(cx, axis)
        prof = st.pop("profile")
        st["applied"] = None
        if mode == "always" or (mode == "auto" and st["flatness"] > flat_thr):
            n = st["n"]
            idx = (st["band_start"] + np.arange(st["band_len"])) % n
            filt = np.zeros(n, np.float32)
            filt[idx] = window_1d(len(idx), window) / np.sqrt(np.maximum(prof[idx], 1.0 / max_gain ** 2))
            filt *= math.sqrt(prof[idx].sum() / max(float((filt[idx] ** 2 * prof[idx]).sum()), 1e-20))
            other = cx.shape[1 - axis]
            for j in range(0, other, strip):
                sl = (slice(None), slice(j, j + strip)) if axis == 0 else (slice(j, j + strip), slice(None))
                f = np.fft.fft(cx[sl], axis=axis)
                f *= filt[:, None] if axis == 0 else filt[None, :]
                cx[sl] = np.fft.ifft(f, axis=axis).astype(np.complex64)
            st["applied"] = window
            st["flatness_after"] = analyse_spectrum(cx, axis)["flatness"]
        info[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}
    return cx, info


def point_pslr_db(img_amp: np.ndarray) -> float:
    """Peak-sidelobe ratio along the peak's row and column of a point-target amplitude image."""
    y, x = np.unravel_index(int(np.argmax(img_amp)), img_amp.shape)
    peak, worst = float(img_amp[y, x]), 0.0
    for prof, c in ((img_amp[y, :], x), (img_amp[:, x], y)):
        i = c
        while i + 1 < len(prof) and prof[i + 1] < prof[i]:
            i += 1
        j = c
        while j - 1 >= 0 and prof[j - 1] < prof[j]:
            j -= 1
        side = np.r_[prof[:j], prof[i + 1:]]
        if side.size:
            worst = max(worst, float(side.max()))
    return 20 * math.log10(max(worst, 1e-12) / peak)


# =============================================================================== contrast
def to_db(data: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Log domain + valid mask. ``display`` (uint8 of unknown mapping) is used as pseudo-dB."""
    if kind == "display":
        return data.astype(np.float32), np.ones(data.shape, bool)
    if kind == "db":
        x = data.astype(np.float32)
        return x, np.isfinite(x)
    amp = np.abs(data).astype(np.float32) if np.iscomplexobj(data) else data.astype(np.float32)
    valid = np.isfinite(amp) & (amp > 0)
    x = (20.0 * np.log10(np.maximum(np.where(valid, amp, 1.0), 1e-30))).astype(np.float32)
    return x, valid


def anchor(x: np.ndarray, valid: np.ndarray) -> float:
    step = max(1, int(math.sqrt(x.size / 4e6)))
    v = x[::step, ::step][valid[::step, ::step]]
    return float(np.median(v)) if v.size else 0.0


def apply_window(x: np.ndarray, valid: np.ndarray, m: float, a: float, b: float, gamma: float = 1.0) -> np.ndarray:
    """Anchored dB window -> uint8 (nodata -> 0)."""
    t = np.clip((x - m + a) / (a + b), 0.0, 1.0)
    if gamma != 1.0:
        t = np.power(t, gamma)
    u = (t * 255.0 + 0.5).astype(np.uint8)
    u[~valid] = 0
    return u


def fit_window(d_q: np.ndarray, ref_q: np.ndarray, fit_gamma: bool = True) -> dict:
    """Grid search (a, b, gamma) so that the mapped anchored quantiles ``d_q`` match SIVED's ``ref_q``.

    Exact because the mapping is monotonic: quantiles of the mapped data = mapped quantiles.
    The grid is relative to the data spread, so it works in dB and in pseudo-dB (uint8) units alike.
    """
    span = max(float(d_q[-1] - d_q[0]), 1e-3)
    A = np.linspace(0.02, 1.5, 120) * span
    B = np.linspace(0.05, 2.0, 160) * span
    G = np.arange(0.6, 1.801, 0.05) if fit_gamma else np.array([1.0])
    t = np.clip((d_q[None, None, :] + A[:, None, None]) / (A[:, None, None] + B[None, :, None]), 0, 1)
    best = (np.inf, 0, 0, 1.0)
    for g in G:
        loss = (np.abs(255.0 * t ** g - ref_q) * QW).sum(-1) / QW.sum()
        i = np.unravel_index(int(np.argmin(loss)), loss.shape)
        if loss[i] < best[0]:
            best = (float(loss[i]), float(A[i[0]]), float(B[i[1]]), float(g))
    return dict(loss=best[0], a=best[1], b=best[2], gamma=best[3])


# =============================================================================== products
def load_product(path: Path, pixel_spacing=None, ground: bool = False, kind: str = "auto"):
    img = read_image(path, pixel_spacing=pixel_spacing, ground=ground)
    if img.spacing is None:
        raise SystemExit(f"{path}: pixel spacing unknown - pass --pixel-spacing ROW[,COL] or a sidecar JSON "
                         f"({path.name}.json with pixel_spacing_row / pixel_spacing_col)")
    data = img.data
    if kind == "auto":
        kind = "complex" if np.iscomplexobj(data) else ("display" if data.dtype == np.uint8 else "amplitude")
    return data, (float(img.spacing[0]), float(img.spacing[1])), kind, img.meta


def prepare_product(data, spacing, kind, apodize="auto", window="taylor") -> dict:
    info = dict(kind=kind, spacing=list(spacing))
    if kind == "complex":
        if apodize != "none":
            data, info["apodize"] = reweight_spectrum(data, mode=apodize, window=window)
        else:
            info["apodize"] = {n: {k: v for k, v in analyse_spectrum(data, ax).items() if k != "profile"}
                               for ax, n in ((0, "rows"), (1, "cols"))}
    x, valid = to_db(data, kind)
    return dict(x=x, valid=valid, m=anchor(x, valid), sp=tuple(spacing), info=info)


def dataset_anchor(prods: list[dict], max_samples: int = 2_000_000) -> float:
    """One median dB over all images (pooled crops) - keeps brightness differences between scenes."""
    v = np.concatenate([x[m] for p in prods for x, m in p["crops"]])
    if v.size > max_samples:
        v = np.random.default_rng(0).choice(v, max_samples, replace=False)
    return float(np.median(v)) if v.size else 0.0


def crops_of(p: dict, crop: int = 2048, n: int = 4, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    x, v = p["x"], p["valid"]
    h, w = x.shape
    if h <= crop and w <= crop:
        return [(x, v)]
    rng, out = np.random.default_rng(seed), []
    for _ in range(n * 10):
        y0, x0 = int(rng.integers(0, max(1, h - crop + 1))), int(rng.integers(0, max(1, w - crop + 1)))
        cv = v[y0:y0 + crop, x0:x0 + crop]
        if cv.mean() > 0.9:
            out.append((x[y0:y0 + crop, x0:x0 + crop].copy(), cv.copy()))
        if len(out) >= n:
            break
    return out or [(x[:crop, :crop].copy(), v[:crop, :crop].copy())]


def _resample_valid(v, sp, s):
    r, _, _ = resample_to_spacing(v.astype(np.float32), sp, s)
    return r > 0.99


def stats_at(items, s, fit) -> dict:
    """uint8 statistics at detector spacing ``s`` the PIPELINE way: map at native, then resample the uint8."""
    hist, tex = np.zeros(256, np.int64), []
    for k, (x, v, m, sp) in enumerate(items):
        u = apply_window(x, v, m, fit["a"], fit["b"], fit["gamma"])
        ut, _, _ = resample_to_spacing(u, sp, s)
        vt = _resample_valid(v, sp, s)
        hist += np.bincount(ut[vt], minlength=256)
        tex.append(texture_stats(ut, vt, clip_u8=True, seed=k))
    return summarize(hist, tex)


def fit_at(items, s, ref_s, fit_gamma=True, max_samples=2_000_000) -> tuple[dict, dict, dict]:
    ds = []
    for x, v, m, sp in items:
        xt, _, _ = resample_to_spacing(x, sp, s)
        vt = _resample_valid(v, sp, s)
        ds.append((xt - m)[vt])
    d = np.concatenate(ds) if ds else np.zeros(1)
    if d.size > max_samples:
        d = np.random.default_rng(0).choice(d, max_samples, replace=False)
    fit = fit_window(np.percentile(d, QS), np.array(ref_s["quantiles"]), fit_gamma)
    st = stats_at(items, s, fit)
    return fit, st, compare(st, ref_s)


def candidate_spacings(ref: dict, native: list[tuple[float, float]], forced=None) -> list[float]:
    if forced not in (None, "auto"):
        return [float(forced)]
    avail = sorted(float(s) for s in ref["spacings"])
    finest = max(min(sp) for sp in native)
    cands = [s for s in avail if finest / s <= MAX_UPSAMPLE + 1e-6]
    if not cands:
        raise SystemExit(f"native spacing {finest:g} m is > {MAX_UPSAMPLE}x coarser than every reference spacing "
                         f"{avail}: the detector was not trained on such coarse data")
    return cands


# =============================================================================== harmonize
def harmonize(inputs, ref_path, out_dir, pixel_spacing=None, ground=False, kind="auto", apodize="auto",
              window="taylor", target_spacing="auto", ref_sensor="all", fit_gamma=True, per_image=False,
              labels=None, weights=None, sived=None, seed=0, anchor_mode="image", params_from=None) -> dict:
    ref = json.loads(Path(ref_path).read_text())
    out = Path(out_dir)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)  # only detector inputs here (report/previews outside)
    files = [f for src in inputs for f in list_images(src)]
    if not files:
        raise SystemExit("no input images found")

    # ---- pass 1: read, apodize, dB; keep only crops for the fit (memory-safe for large SICDs)
    prods = []
    for i, f in enumerate(files):
        data, sp, k, meta = load_product(f, pixel_spacing, ground, kind)
        if meta.get("image_plane") == "SLANT" and not ground:
            print(f"  ! {f.name}: slant-plane SICD - range spacing is slant; add --ground for true vehicle sizes")
        p = prepare_product(data, sp, k, apodize, window)
        del data
        p["crops"] = crops_of(p, seed=seed + i)
        prods.append(dict(file=f, m=p["m"], sp=p["sp"], info=p["info"], crops=p["crops"],
                          shape=list(p["x"].shape)))
        print(f"  read {f.name}: {k}, spacing {sp[0]:.3f} x {sp[1]:.3f} m, {p['x'].shape[1]}x{p['x'].shape[0]} px"
              + (f", apodize {p['info']['apodize']['rows'].get('applied')}/{p['info']['apodize']['cols'].get('applied')}"
                 if k == "complex" else ""))
    if anchor_mode == "dataset":
        m_all = dataset_anchor(prods)
        for p in prods:
            p["m"] = m_all
        print(f"  anchor: dataset median {m_all:.2f} (dB or input units)")
    items = [(x, v, p["m"], p["sp"]) for p in prods for x, v in p["crops"]]

    # ---- pass 2: contrast fit + texture comparison at every candidate detector spacing
    table = []
    if params_from:  # reuse a fit made on a representative batch (operational use, single images)
        prev = json.loads(Path(params_from).read_text())
        s, fit = float(prev["detector_spacing"]), dict(prev["fit"])
        anchor_mode = prev.get("anchor", anchor_mode)
        st = stats_at(items, s, fit)
        table.append(dict(spacing=s, fit=fit, compare=compare(st, ref["spacings"][f"{s:g}"][ref_sensor]), stats=st))
        print(f"  using fit from {params_from}: spacing {s:g}, a={fit['a']:.2f} b={fit['b']:.2f} gamma={fit['gamma']:.2f}")
    for s in ([] if params_from else candidate_spacings(ref, [p["sp"] for p in prods], target_spacing)):
        ref_s = ref["spacings"][f"{s:g}"][ref_sensor]
        fit, st, cmp = fit_at(items, s, ref_s, fit_gamma)
        table.append(dict(spacing=s, fit=fit, compare={k: v for k, v in cmp.items()}, stats=st))
        print(f"  spacing {s:<5g} a={fit['a']:6.2f} b={fit['b']:6.2f} gamma={fit['gamma']:.2f} | "
              f"quantile MAE {cmp['quantile_mae']:5.1f} | speckle std x{cmp.get('speckle_std_ratio', float('nan')):.2f}"
              f" | ACF width x{cmp.get('acf_width_ratio', float('nan')):.2f} | score {cmp['score']:.3f}")
    best = min(table, key=lambda r: r["compare"]["score"])
    s, fit = best["spacing"], best["fit"]
    print(f"  -> detector spacing {s:g} m, window a={fit['a']:.2f} b={fit['b']:.2f} gamma={fit['gamma']:.2f}")

    # ---- pass 3: write outputs (re-read: nothing large is kept between images)
    final_items, size_lw, written = [], [], []
    for i, p in enumerate(prods):
        f = p["file"]
        data, sp, k, _ = load_product(f, pixel_spacing, ground, kind)
        q = prepare_product(data, sp, k, apodize, window)
        del data
        q["m"] = p["m"]
        fi = fit
        if per_image:
            fi = fit_at([(x, v, q["m"], q["sp"]) for x, v in crops_of(q, seed=seed + i)], s,
                        ref["spacings"][f"{s:g}"][ref_sensor], fit_gamma)[0]
        u = apply_window(q["x"], q["valid"], q["m"], fi["a"], fi["b"], fi["gamma"])
        png = out / "images" / f"{f.stem}.png"
        cv2.imwrite(str(png), u)
        side = dict(pixel_spacing_row=sp[0], pixel_spacing_col=sp[1], detector_spacing=s, source=str(f),
                    harmonize=dict(method="anchored_db_window", anchor=anchor_mode, anchor_value=q["m"], **{k2: fi[k2] for k2 in ("a", "b", "gamma")},
                                   kind=k, apodize=q["info"].get("apodize"), reference=str(ref_path), ref_sensor=ref_sensor))
        Path(str(png) + ".json").write_text(json.dumps(side, indent=1, default=float))
        ut, _, _ = resample_to_spacing(u, sp, s)
        cv2.imwrite(str(out / "previews" / f"{f.stem}_s{s:g}.png"), ut)
        written.append(str(png))
        for x, v in crops_of(dict(x=u.astype(np.float32), valid=q["valid"]), seed=seed + i):
            final_items.append((x.astype(np.uint8), v, sp))
        if labels:
            size_lw.extend(vehicle_lengths_m(read_dota(Path(labels) / f"{f.stem}.txt"), sp))

    # ---- report: final uint8 measured exactly as `sarvd predict` sees it
    hist, tex = np.zeros(256, np.int64), []
    for k, (u, v, sp) in enumerate(final_items):
        ut, _, _ = resample_to_spacing(u, sp, s)
        vt = _resample_valid(v, sp, s)
        hist += np.bincount(ut[vt], minlength=256)
        tex.append(texture_stats(ut, vt, clip_u8=True, seed=k))
    ref_s = ref["spacings"][f"{s:g}"][ref_sensor]
    final = summarize(hist, tex)
    cmp = compare(final, ref_s)
    ref_size = ref.get("vehicle_m", {}).get(ref_sensor, {})
    sizes = {}
    if size_lw:
        sizes["labels"] = _size_summary(size_lw)
    if weights:
        sizes["detector"] = _size_summary(detector_sizes(written, weights, s))
    for src, sz in sizes.items():
        if sz and ref_size:
            cmp[f"vehicle_length_ratio_{src}"] = sz["length_p50"] / ref_size["length_p50"]
    lab = cmp.get("vehicle_length_ratio_labels", cmp.get("vehicle_length_ratio_detector"))
    if lab is not None:
        cmp["vehicle_length_ratio"] = lab
    cmp["verdict"] = verdicts(cmp)
    report = dict(detector_spacing=s, fit=fit, anchor=anchor_mode, per_image=per_image, compare=cmp, sizes=sizes, ref_sizes=ref_size,
                  advice={k: ADVICE[k] for k, v in cmp["verdict"].items() if v != GOOD},
                  candidates=[{k: v for k, v in r.items() if k != "stats"} for r in table],
                  products=[dict(file=str(p["file"]), shape=p["shape"], **p["info"]) for p in prods],
                  outputs=written, final_stats={k: v for k, v in final.items() if k != "hist"})
    (out / "harmonize_report.json").write_text(json.dumps(report, indent=1, default=float))
    try:
        plot_report(out / "harmonize_report.png", ref_s, final, s, sorted((out / "previews").glob("*.png"))[:3], sived)
    except Exception as e:  # plotting is a convenience
        print(f"  (report figure skipped: {e})")
    print_verdicts(cmp, sizes, ref_size)
    print(f"  wrote {len(written)} images + sidecars to {out}  |  report: {out / 'harmonize_report.json'}")
    print(f"  run the detector at the chosen spacing, e.g.  sarvd predict -w best.pt {out / 'images'} --target-spacing {s:g}")
    return report


def detector_sizes(pngs, weights, s, conf=0.5) -> list[tuple[float, float]]:
    """Label-free spacing check: lengths (m) of confident detections; should match SIVED vehicle sizes."""
    from .predict import TiledDetector
    det, out = TiledDetector(weights, conf=conf), []
    for png in pngs:
        im = read_image(png)
        ut, _, _ = resample_to_spacing(im.data, im.spacing, s)
        polys, _, _ = det.detect_array(ut)
        out.extend(vehicle_lengths_m(list(polys), (s, s)))
    return out


def print_verdicts(cmp, sizes, ref_size):
    print("  ---- comparison with SIVED at the detector spacing ----")
    print(f"  quantile MAE {cmp['quantile_mae']:.1f} levels, histogram W1 {cmp['wasserstein']:.1f}, KS {cmp['ks']:.3f}")
    if "speckle_std_ratio" in cmp:
        print(f"  speckle std ratio {cmp['speckle_std_ratio']:.2f}, ACF width ratio {cmp['acf_width_ratio']:.2f}")
    for src, sz in sizes.items():
        if sz:
            print(f"  vehicle length ({src}) median {sz['length_p50']:.2f} m vs SIVED {ref_size.get('length_p50', float('nan')):.2f} m")
    for k, v in cmp["verdict"].items():
        print(f"  [{v:>4}] {k}" + (f"  -> {ADVICE[k]}" if v != GOOD else ""))


def plot_report(path, ref_s, new, s, previews, sived=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    hr = np.array(ref_s["hist"], float); hn = np.array(new["hist"], float)
    ax[0, 0].plot(hr / hr.sum(), label="SIVED (train)"); ax[0, 0].plot(hn / hn.sum(), label="harmonised")
    ax[0, 0].set(title=f"uint8 histogram at {s:g} m/px", xlabel="grey level"); ax[0, 0].legend()
    qr, qn = np.array(ref_s["quantiles"]), np.array(new["quantiles"])
    ax[0, 1].plot([0, 255], [0, 255], "k--", lw=1); ax[0, 1].plot(qr, qn, "o-")
    for q, a, b in zip(QS, qr, qn):
        ax[0, 1].annotate(f"p{q:g}", (a, b), fontsize=7)
    ax[0, 1].set(title="quantile-quantile (on the diagonal = same contrast)", xlabel="SIVED", ylabel="harmonised")
    if "acf_row" in ref_s and "acf_row" in new:
        for key, ls in (("acf_row", "-"), ("acf_col", "--")):
            ax[1, 0].plot(ref_s[key], "C0" + ls, label=f"SIVED {key}")
            ax[1, 0].plot(new[key], "C1" + ls, label=f"harmonised {key}")
        ax[1, 0].axhline(0.5, color="k", lw=0.5)
        ax[1, 0].set(title="speckle autocorrelation (resolution / oversampling)", xlabel="lag (px)"); ax[1, 0].legend()
    tiles = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in previews]
    tiles = [t[:256, :256] for t in tiles if t is not None]
    if sived:
        files = sorted((Path(sived) / "ImageSets/images/train").glob("*.jpg"))
        for f in np.random.default_rng(0).choice(files, min(3, len(files)), replace=False):
            sp0 = SIVED_SPACING.get(Path(f).stem.split("_")[0], 0.1)
            t, _, _ = resample_to_spacing(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (sp0, sp0), s)
            tiles.append(t[:256, :256])
    if tiles:
        tiles = [cv2.copyMakeBorder(t, 0, 256 - t.shape[0], 0, 256 - t.shape[1], cv2.BORDER_CONSTANT, value=0) for t in tiles]
        ax[1, 1].imshow(np.hstack(tiles[:6]) if len(tiles) <= 3 else np.vstack([np.hstack(tiles[:3]),
                        np.hstack((tiles[3:6] + [np.zeros((256, 256), np.uint8)] * 3)[:3])]), cmap="gray", vmin=0, vmax=255)
        ax[1, 1].set(title="top: harmonised previews" + (" | bottom: SIVED at same spacing" if sived else ""))
    ax[1, 1].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# =============================================================================== selftest
def selftest(sived_root, ref_path, n=24, spacing=0.25, seed=0) -> bool:
    ref = json.loads(Path(ref_path).read_text())
    rng = np.random.default_rng(seed)
    files = sorted((Path(sived_root) / "ImageSets/images/test").glob("*.jpg"))
    files = [Path(f) for f in rng.choice(files, min(n, len(files)), replace=False)]
    ok = True

    # 1) contrast: fake ONE other sensor (unknown dB scale k and gain G) and recover the SIVED look
    origs, prods = [], []
    k_db, gain = float(rng.uniform(0.6, 1.5)), 10 ** float(rng.uniform(-3, 3))
    for f in files:
        u8 = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        sp0 = SIVED_SPACING.get(f.stem.split("_")[0], 0.1)
        amp = display_to_amplitude(u8, 50.0) ** k_db * gain
        cx = (amp * np.exp(1j * rng.uniform(-np.pi, np.pi, amp.shape))).astype(np.complex64)
        p = prepare_product(cx, (sp0, sp0), "complex", apodize="none")
        p["baseline"] = to_uint8(cx)
        p["crops"] = [(p["x"], p["valid"])]
        origs.append(u8); prods.append(p)
    m_all = dataset_anchor(prods)
    ref_s = ref["spacings"][f"{spacing:g}"]["all"]
    fit, _, cmp = fit_at([(p["x"], p["valid"], m_all, p["sp"]) for p in prods], spacing, ref_s)
    mae, mae_base, r = [], [], []
    for o, p in zip(origs, prods):
        u = apply_window(p["x"], p["valid"], m_all, fit["a"], fit["b"], fit["gamma"]).astype(np.float32)
        mae.append(np.abs(u - o).mean()); mae_base.append(np.abs(p["baseline"].astype(np.float32) - o).mean())
        r.append(np.corrcoef(u.ravel(), o.ravel())[0, 1])
    c1 = np.mean(mae) < 5 and np.mean(r) > 0.99
    ok &= c1
    print(f"[{'PASS' if c1 else 'FAIL'}] contrast recovery on {len(files)} fake-sensor images: mean |u8 - SIVED| "
          f"{np.mean(mae):.1f} levels (naive db_percentile stretch: {np.mean(mae_base):.1f}), r={np.mean(r):.3f}, "
          f"fake sensor k={k_db:.2f} G={20 * math.log10(gain):+.0f} dB -> fit a={fit['a']:.1f} b={fit['b']:.1f} "
          f"gamma={fit['gamma']:.2f}, quantile MAE {cmp['quantile_mae']:.1f}")
    print("       (a per-image percentile stretch also scores well here only because the fakes inherit SIVED's "
          "hard 0/255 clipping, which the percentiles land on; real data has no such edges)")

    # 2) apodization: unweighted point target -> detected flat -> sidelobes to Taylor level; Taylor left alone
    nb = 1024
    w_rect = np.zeros(nb); w_rect[:int(nb * 0.7)] = 1.0
    w_rect = np.roll(w_rect, -int(nb * 0.35))
    spec = np.outer(w_rect, w_rect) * np.exp(-2j * np.pi * np.add.outer(np.fft.fftfreq(nb) * 0.3, np.fft.fftfreq(nb) * 0.3))
    pt = np.fft.fftshift(np.fft.ifft2(spec)).astype(np.complex64)  # point in the image centre
    pt += (rng.normal(size=pt.shape) + 1j * rng.normal(size=pt.shape)).astype(np.complex64) * 1e-6
    before = point_pslr_db(np.abs(pt))
    rew, info = reweight_spectrum(pt.copy(), mode="auto")
    after = point_pslr_db(np.abs(rew))
    c2 = info["rows"]["applied"] and info["cols"]["applied"] and before > -15 and after < -25
    _, info_t = reweight_spectrum(rew.copy(), mode="auto")
    c3 = not info_t["rows"]["applied"] and not info_t["cols"]["applied"]
    ok &= bool(c2) and c3
    print(f"[{'PASS' if c2 else 'FAIL'}] unweighted point target: flatness {info['rows']['flatness']:.2f} -> Taylor applied, "
          f"PSLR {before:.1f} dB -> {after:.1f} dB")
    print(f"[{'PASS' if c3 else 'FAIL'}] already-weighted data (flatness {info_t['rows']['flatness']:.2f}) left unchanged")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return bool(ok)


# =============================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="measure SIVED training images (run once)")
    r.add_argument("sived", help="SIVED root (contains ImageSets/)")
    r.add_argument("--out", default="configs/harmonize/sived_reference.json")
    r.add_argument("--spacings", type=float, nargs="+", default=list(TRAIN_SPACINGS))
    r.add_argument("--split", default="train", choices=["train", "val", "test"])
    r.add_argument("--max-images", type=int, default=None)
    h = sub.add_parser("harmonize", help="convert new products to SIVED-like uint8 + sidecars + report")
    h.add_argument("inputs", nargs="+", help="files or folders")
    h.add_argument("--ref", default="configs/harmonize/sived_reference.json")
    h.add_argument("--out", required=True)
    h.add_argument("--pixel-spacing", default=None, help="ROW[,COL] m/px if not in metadata / sidecar")
    h.add_argument("--ground", action="store_true", help="SICD: first-order slant->ground range projection")
    h.add_argument("--kind", default="auto", choices=["auto", "complex", "amplitude", "db", "display"])
    h.add_argument("--apodize", default="auto", choices=["auto", "always", "none"])
    h.add_argument("--window", default="taylor", choices=["taylor", "hamming", "hann"])
    h.add_argument("--target-spacing", default="auto", help="detector spacing in m/px, or auto")
    h.add_argument("--ref-sensor", default="all", choices=["all", "FARAD", "MiniSAR", "MSTAR"])
    h.add_argument("--no-gamma", action="store_true", help="fit a linear dB window only (a, b)")
    h.add_argument("--per-image", action="store_true", help="fit every image separately (not recommended)")
    h.add_argument("--params-from", default=None,
                   help="harmonize_report.json of an earlier run: reuse its spacing + window (no new fit)")
    h.add_argument("--anchor", default="image", choices=["image", "dataset"],
                   help="image: median per file = per scene, like SIVED (default); dataset: one median for all "
                        "files (chips cut from one collection)")
    h.add_argument("--labels", default=None, help="DOTA labels of the new images (vehicle-size check)")
    h.add_argument("--weights", default=None, help="detector weights for a label-free vehicle-size check")
    h.add_argument("--sived", default=None, help="SIVED root, to show SIVED tiles next to yours in the report")
    t = sub.add_parser("selftest", help="verify the procedure on SIVED-derived data with a known answer")
    t.add_argument("sived")
    t.add_argument("--ref", default="configs/harmonize/sived_reference.json")
    t.add_argument("--n", type=int, default=24)
    t.add_argument("--spacing", type=float, default=0.25)
    a = ap.parse_args(argv)
    if a.cmd == "reference":
        ref = build_reference(a.sived, a.spacings, a.split, a.max_images)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(ref))
        print(f"reference -> {a.out} ({ref['meta']['n_images']} images, spacings {sorted(ref['spacings'])})")
        for s, d in sorted(ref["spacings"].items(), key=lambda kv: float(kv[0])):
            al = d["all"]
            print(f"  {s:>5} m: quantiles p5/p50/p95 = {al['quantiles'][1]:.0f}/{al['quantiles'][4]:.0f}/"
                  f"{al['quantiles'][7]:.0f}, speckle std {al.get('local_std', float('nan')):.1f}, "
                  f"ACF half-width {al.get('acf_half_row', float('nan')):.2f}/{al.get('acf_half_col', float('nan')):.2f} px")
    elif a.cmd == "harmonize":
        harmonize(a.inputs, a.ref, a.out, a.pixel_spacing, a.ground, a.kind, a.apodize, a.window, a.target_spacing,
                  a.ref_sensor, not a.no_gamma, a.per_image, a.labels, a.weights, a.sived, anchor_mode=a.anchor,
                  params_from=a.params_from)
    else:
        sys.exit(0 if selftest(a.sived, a.ref, a.n, a.spacing) else 1)


if __name__ == "__main__":
    main()
