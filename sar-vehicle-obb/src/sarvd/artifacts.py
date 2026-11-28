"""SAR image-artifact simulation for robustness studies and training augmentation.

All artifacts are synthesised in the **complex image domain**:

* true complex input (SICD / SLC) is used directly;
* detected uint8 imagery (e.g. SIVED) is inverted to linear amplitude through an
  assumed log display mapping (``display_db_range``) and given a random phase
  (fully developed speckle assumption).  Results are mapped back with the same
  mapping, so un-touched pixels round-trip exactly.

Implemented effects (each a function ``f(cx, objs, rng, **params) -> (cx, objs)``):

``moving_targets``
    Radial (cross-track) velocity v_r displaces a target in azimuth by
    dx = R * v_r / V_platform ("train off the track"); along-track velocity and
    acceleration give a quadratic azimuth phase error => azimuth defocus/smear.
    Implemented as a linear + quadratic phase in the azimuth-frequency domain applied
    to the target's own signature, after removing it from its true position (filled
    with local clutter).  Labels follow the *apparent* (displaced) signature by
    default; heavily smeared targets are flagged ``difficult`` (ignored by AP).
``strong_scatterers``
    Bright point scatterers (corner reflectors, building corners, ...) near the
    vehicles. Their impulse response is generated from a band-limited, windowed
    spectrum so sidelobe level is physical: ``rect`` -13.3 dB PSLR (unweighted),
    ``hamming`` ~ -43 dB, ``taylor`` (nbar=4, sll=35 dB). Sidelobes form the classic
    '+' pattern along range and azimuth and can mask or mimic vehicles.
``reweight``
    For *true complex* input only: change the spectral weighting window, e.g.
    taylor -> rect, raising sidelobes of every strong target in the scene.
``rfi``
    Radio-frequency interference: ``narrowband`` = bright streaks along the range
    direction at given azimuth positions (optionally tilted for chirped emitters),
    ``broadband`` = raised noise floor over azimuth bursts.
``azimuth_ambiguity``
    Ghost copy of the scene shifted in azimuth by the ambiguity offset at the given
    AASR (e.g. -20 dB) - bright targets create false "vehicles".
``thermal_noise``
    Additive complex Gaussian noise at a given clutter-to-noise ratio (NESZ change).
``self_sidelobes``
    Detected-data analogue of ``reweight``: every bright scatterer already in the scene
    (vehicles included) gets range/azimuth sidelobes at a chosen PSLR, as if the data had
    been processed with weaker (or no) spectral weighting.
``resample_alias``
    Aliasing from decimation without an anti-alias filter (jagged edges, speckle moire).

Axis convention: ``azimuth_axis`` = 1 means azimuth runs along image columns (x) and
range along rows (y).  SICD arrays read by sarpy have rows = range, cols = azimuth.
"""
from __future__ import annotations

import math
from typing import Callable

import cv2
import numpy as np

from .labels import Objects

# ----------------------------------------------------------------------------- domain
def display_to_amplitude(u8: np.ndarray, db_range: float = 50.0) -> np.ndarray:
    """uint8 log-display -> linear amplitude in [10^(-db_range/20), 1]."""
    return np.power(10.0, ((u8.astype(np.float32) / 255.0) * db_range - db_range) / 20.0).astype(np.float32)


def amplitude_to_display(amp: np.ndarray, db_range: float = 50.0) -> np.ndarray:
    db = 20.0 * np.log10(np.maximum(amp, 1e-12))
    return np.clip(np.round((db + db_range) / db_range * 255.0), 0, 255).astype(np.uint8)


def to_complex(img: np.ndarray, rng: np.random.Generator, db_range: float = 50.0) -> tuple[np.ndarray, str]:
    if np.iscomplexobj(img):
        return img.astype(np.complex64), "complex"
    if img.dtype == np.uint8:
        amp, mode = display_to_amplitude(img, db_range), "display"
    else:
        amp, mode = np.abs(img).astype(np.float32), "amplitude"
    phase = rng.uniform(-np.pi, np.pi, size=amp.shape).astype(np.float32)
    return (amp * np.exp(1j * phase)).astype(np.complex64), mode


def from_complex(cx: np.ndarray, mode: str, db_range: float = 50.0) -> np.ndarray:
    if mode == "complex":
        return cx
    amp = np.abs(cx)
    return amplitude_to_display(amp, db_range) if mode == "display" else amp.astype(np.float32)


# ----------------------------------------------------------------------------- helpers
def _rand(rng, v, integer=False):
    """Scalar or [lo, hi] range -> sample."""
    if isinstance(v, (list, tuple)):
        return int(rng.integers(v[0], v[1] + 1)) if integer else float(rng.uniform(v[0], v[1]))
    return int(v) if integer else float(v)


def _median_amp(cx: np.ndarray) -> float:
    a = np.abs(cx[:: max(1, cx.shape[0] // 256), :: max(1, cx.shape[1] // 256)])
    return float(np.median(a)) + 1e-12


def _clutter(shape, mean_amp, rng) -> np.ndarray:
    """Rayleigh-amplitude, uniform-phase clutter with given mean amplitude."""
    sigma = mean_amp / math.sqrt(math.pi / 2)  # per-component std of a Rayleigh with this mean
    return (rng.normal(0, sigma, shape) + 1j * rng.normal(0, sigma, shape)).astype(np.complex64)


def window_1d(n_band: int, kind: str = "rect") -> np.ndarray:
    kind = kind.lower()
    if kind in ("rect", "uniform", "none"):
        return np.ones(n_band)
    if kind == "hamming":
        return np.hamming(n_band)
    if kind in ("hann", "hanning"):
        return np.hanning(n_band)
    if kind.startswith("taylor"):
        from scipy.signal.windows import taylor
        return taylor(n_band, nbar=4, sll=35, norm=False)
    raise ValueError(f"Unknown window {kind}")


def _spectral_window(n: int, bandwidth: float, kind: str) -> np.ndarray:
    """Length-n FFT-ordered window occupying ``bandwidth`` fraction of the band."""
    nb = max(3, int(round(n * bandwidth)))
    w = np.zeros(n)
    w[:nb] = window_1d(nb, kind)
    return np.fft.ifftshift(np.roll(w, (n - nb) // 2))


# ----------------------------------------------------------------------------- effects
def moving_targets(cx, objs: Objects, rng, fraction=0.5, shift_px=(10, 40), defocus_px=(0, 20),
                   azimuth_axis=1, label_mode="apparent", difficult_if_defocus_gt=1.0, **_):
    """Displace + defocus a random subset of labelled targets along azimuth."""
    if len(objs) == 0:
        return cx, objs
    objs = objs.copy()
    cx = cx.copy()
    if azimuth_axis == 0:
        cx = cx.T.copy()
        objs.polys = objs.polys[..., ::-1].copy()
    h, w = cx.shape
    mean_amp = _median_amp(cx)
    chosen = np.nonzero(rng.random(len(objs)) < fraction)[0]
    for i in chosen:
        poly = objs.polys[i]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        rows = np.nonzero(mask.any(1))[0]
        if rows.size == 0:
            continue
        r0, r1 = rows[0], rows[-1] + 1
        m = mask[r0:r1].astype(np.float32)
        tgt = cx[r0:r1] * m
        # remove the target from its true location -> local clutter
        cx[r0:r1] = cx[r0:r1] * (1 - m) + _clutter(m.shape, mean_amp, rng) * m
        shift = _rand(rng, shift_px) * rng.choice([-1, 1])
        defocus = _rand(rng, defocus_px)
        # local azimuth window containing target + shift + smear (avoids circular wrap)
        cols = np.nonzero(m.any(0))[0]
        c_lo = int(min(cols[0], cols[0] + shift) - defocus - 32)
        c_hi = int(max(cols[-1], cols[-1] + shift) + defocus + 33)
        n = int(2 ** np.ceil(np.log2(max(c_hi - c_lo, 16))))
        c_lo -= (n - (c_hi - c_lo)) // 2
        buf = np.zeros((r1 - r0, n), np.complex64)
        src_lo, src_hi = max(c_lo, 0), min(c_lo + n, w)
        buf[:, src_lo - c_lo:src_hi - c_lo] = tgt[:, src_lo:src_hi]
        f = np.fft.fftfreq(n).astype(np.float32)
        # Tukey taper = finite processed azimuth bandwidth; suppresses Fresnel ripples of the chirp
        from scipy.signal.windows import tukey
        taper = np.fft.ifftshift(tukey(n, 0.3)).astype(np.float32)
        phase = np.exp(-2j * np.pi * f * shift) * np.exp(1j * np.pi * defocus * f ** 2 * np.sign(rng.uniform(-1, 1)))
        moved = np.fft.ifft(np.fft.fft(buf, axis=1) * (phase * taper)[None, :], axis=1).astype(np.complex64)
        cx[r0:r1, src_lo:src_hi] += moved[:, src_lo - c_lo:src_hi - c_lo]
        length = float(np.ptp(poly[:, 0]))
        if label_mode == "apparent":
            objs.polys[i, :, 0] = np.clip(poly[:, 0] + shift, 0, w - 1)
            if defocus > difficult_if_defocus_gt * max(length, 1):
                objs.difficult[i] = True
        elif label_mode == "difficult":
            objs.difficult[i] = True
        # label_mode == "true": keep the true position
    if azimuth_axis == 0:
        cx = cx.T.copy()
        objs.polys = objs.polys[..., ::-1].copy()
    return cx, objs


def _add_psf(cx, y, x, amp, bandwidth, window, rng, patch=1024):
    """Add a windowed sinc impulse response centred at (y, x) (sub-pixel)."""
    h, w = cx.shape
    ph, pw = min(patch, h), min(patch, w)
    y0 = int(np.clip(round(y) - ph // 2, 0, h - ph))
    x0 = int(np.clip(round(x) - pw // 2, 0, w - pw))
    yy, xx = y - y0, x - x0
    wy, wx = _spectral_window(ph, bandwidth, window), _spectral_window(pw, bandwidth, window)
    fy, fx = np.fft.fftfreq(ph), np.fft.fftfreq(pw)
    sy = wy * np.exp(-2j * np.pi * fy * yy)
    sx = wx * np.exp(-2j * np.pi * fx * xx)
    psf_y, psf_x = np.fft.ifft(sy), np.fft.ifft(sx)
    psf = np.outer(psf_y, psf_x)
    psf *= amp / (np.abs(psf).max() + 1e-12) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    cx[y0:y0 + ph, x0:x0 + pw] += psf.astype(np.complex64)


def strong_scatterers(cx, objs: Objects, rng, n=(1, 4), sir_db=(35, 55), window="rect", bandwidth=0.8,
                      placement="near_targets", near_px=(15, 80), patch=1024, **_):
    """Inject bright point scatterers with physically-shaped sidelobes.

    ``sir_db``: peak amplitude relative to median clutter amplitude (dB).
    ``placement``: near_targets | random | brightest (boost existing bright points).
    """
    cx = cx.copy()
    h, w = cx.shape
    mean_amp = _median_amp(cx)
    k = _rand(rng, n, integer=True)
    pts = []
    if placement == "brightest":
        a = cv2.GaussianBlur(np.abs(cx).astype(np.float32), (0, 0), 1.0)
        flat = np.argsort(a.ravel())[::-1][: 50 * k]
        for idx in flat:
            y, x = divmod(int(idx), w)
            if all((y - py) ** 2 + (x - px) ** 2 > 400 for py, px in pts):
                pts.append((y, x))
            if len(pts) >= k:
                break
    else:
        for _ in range(k):
            if placement == "near_targets" and len(objs):
                c = objs.polys[rng.integers(len(objs))].mean(0)
                ang, dist = rng.uniform(0, 2 * np.pi), _rand(rng, near_px)
                y, x = c[1] + dist * math.sin(ang), c[0] + dist * math.cos(ang)
            else:
                y, x = rng.uniform(0, h), rng.uniform(0, w)
            pts.append((float(np.clip(y, 0, h - 1)), float(np.clip(x, 0, w - 1))))
    for y, x in pts:
        _add_psf(cx, y + rng.uniform(-0.5, 0.5), x + rng.uniform(-0.5, 0.5),
                 mean_amp * 10 ** (_rand(rng, sir_db) / 20), bandwidth, window, rng, patch)
    return cx, objs


def reweight(cx, objs, rng, from_window="taylor", to_window="rect", bandwidth=0.8, **_):
    """Change spectral weighting of TRUE complex data (raises/lowers all sidelobes)."""
    h, w = cx.shape
    out = np.fft.fft2(cx)
    for axis, n in ((0, h), (1, w)):
        src = _spectral_window(n, bandwidth, from_window)
        dst = _spectral_window(n, bandwidth, to_window)
        ratio = np.where(src > 1e-3, dst / np.maximum(src, 1e-3), 0.0)
        out *= ratio[:, None] if axis == 0 else ratio[None, :]
    return np.fft.ifft2(out).astype(np.complex64), objs


def rfi(cx, objs, rng, kind="narrowband", n_streaks=(1, 4), inr_db=(5, 20), width_px=(1, 4), tilt_deg=(-3, 3),
        n_bursts=(1, 2), burst_frac=(0.03, 0.15), azimuth_axis=1, **_):
    """Narrowband streaks along range and/or broadband azimuth noise bursts."""
    cx = cx.copy()
    if azimuth_axis == 0:
        cx = cx.T.copy()
    h, w = cx.shape  # rows = range, cols = azimuth
    mean_amp = _median_amp(cx)
    if kind in ("narrowband", "mixed"):
        for _ in range(_rand(rng, n_streaks, integer=True)):
            x0 = rng.uniform(0, w)
            sigma = max(0.5, _rand(rng, width_px) / 2.355)
            slope = math.tan(math.radians(_rand(rng, tilt_deg)))
            amp = mean_amp * 10 ** (_rand(rng, inr_db) / 20)
            y = np.arange(h)
            # slow amplitude modulation along range (pulse-to-pulse variation of the emitter)
            mod = cv2.GaussianBlur(rng.random((h, 1)).astype(np.float32), (1, 0), sigmaX=1, sigmaY=max(2, h / 40)).ravel()
            mod = 0.3 + 0.7 * (mod - mod.min()) / (np.ptp(mod) + 1e-9)
            xc = x0 + slope * (y - h / 2)
            K = int(math.ceil(4 * sigma))
            for k in range(-K, K + 1):
                cols = np.round(xc).astype(int) + k
                ok = (cols >= 0) & (cols < w)
                g = np.exp(-0.5 * ((cols - xc) / sigma) ** 2)
                val = amp * mod * g * np.exp(1j * rng.uniform(-np.pi, np.pi, h))
                cx[y[ok], cols[ok]] += val[ok].astype(np.complex64)
    if kind in ("broadband", "mixed"):
        for _ in range(_rand(rng, n_bursts, integer=True)):
            bw = max(1, int(_rand(rng, burst_frac) * w))
            c0 = int(rng.integers(0, max(1, w - bw)))
            amp = mean_amp * 10 ** (_rand(rng, inr_db) / 20)
            taper = np.hanning(bw + 2)[1:-1][None, :]
            noise = (rng.normal(size=(h, bw)) + 1j * rng.normal(size=(h, bw))) / math.sqrt(2)
            cx[:, c0:c0 + bw] += (amp * taper * noise).astype(np.complex64)
    if azimuth_axis == 0:
        cx = cx.T.copy()
    return cx, objs


def azimuth_ambiguity(cx, objs, rng, offset_px=(60, 200), aasr_db=(-22, -14), azimuth_axis=1, both_sides=True, **_):
    """Add azimuth-ambiguity ghosts (scene copies shifted along azimuth)."""
    off = _rand(rng, offset_px, integer=True)
    g = 10 ** (_rand(rng, aasr_db) / 20)
    ghost = np.roll(cx, off, axis=azimuth_axis) * g
    if both_sides:
        ghost = ghost + np.roll(cx, -off, axis=azimuth_axis) * g
    return (cx + ghost * np.exp(1j * rng.uniform(-np.pi, np.pi))).astype(np.complex64), objs


def thermal_noise(cx, objs, rng, cnr_db=(0, 10), **_):
    """Add complex Gaussian noise: clutter-to-noise ratio ``cnr_db``."""
    p = _median_amp(cx) ** 2 / 10 ** (_rand(rng, cnr_db) / 10)
    n = (rng.normal(size=cx.shape) + 1j * rng.normal(size=cx.shape)) * math.sqrt(p / 2)
    return (cx + n).astype(np.complex64), objs


# ----------------------------------------------------------------------------- self-sidelobes / aliasing
def psf_1d(oversample: float, half_len: int = 48, window: str = "rect") -> tuple[np.ndarray, np.ndarray]:
    """1-D impulse response sampled at ``oversample`` px per resolution cell, peak 1.

    Returns ``(h, core)``: ``core`` equals ``h`` inside the first nulls (the mainlobe) and 0 outside,
    so ``h - core`` is the sidelobe part only.
    """
    n_fft = 4096
    h = np.fft.fftshift(np.real(np.fft.ifft(_spectral_window(n_fft, 1.0 / max(oversample, 1.0), window))))
    c = n_fft // 2
    h = h[c - half_len:c + half_len + 1]
    h = h / h[half_len]
    a = np.abs(h)
    i = j = half_len
    while i + 1 < len(a) and a[i + 1] < a[i]:
        i += 1
    while j - 1 >= 0 and a[j - 1] < a[j]:
        j -= 1
    core = np.zeros_like(h)
    core[j:i + 1] = h[j:i + 1]
    return h.astype(np.float32), core.astype(np.float32)


def _fft_conv(s: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Linear (non-circular) 2-D convolution of complex ``s`` with real kernel ``k``, same size as ``s``."""
    h, w = s.shape
    kh, kw = k.shape
    fh, fw = cv2.getOptimalDFTSize(h + kh - 1), cv2.getOptimalDFTSize(w + kw - 1)

    def dft(re, im=None):
        z = np.zeros((fh, fw, 2), np.float32)
        z[:re.shape[0], :re.shape[1], 0] = re
        if im is not None:
            z[:im.shape[0], :im.shape[1], 1] = im
        return cv2.dft(z, flags=cv2.DFT_COMPLEX_OUTPUT)

    o = cv2.idft(cv2.mulSpectrums(dft(s.real, s.imag), dft(k), 0), flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT)
    o = o[kh // 2:kh // 2 + h, kw // 2:kw // 2 + w]
    return (o[..., 0] + 1j * o[..., 1]).astype(np.complex64)


def add_self_sidelobes(amp: np.ndarray, rng: np.random.Generator, pslr_db: float = -13.0, oversample: float = 1.5,
                       thr_db: float = 20.0, axes: str = "both", half_len: int = 48, max_points: int = 400,
                       window: str = "rect", local_win: int = 31) -> np.ndarray:
    """Give the image's OWN bright scatterers (vehicles, edges, corners) range/azimuth sidelobes.

    Detected imagery has already lost the sidelobes it would show under weaker spectral weighting.
    This re-creates them: every local maximum ``thr_db`` above the LOCAL clutter level (mean dB in a
    ``local_win`` window - only such points have visible sidelobes, plain speckle peaks do not) is a
    point scatterer (at most ``max_points``, brightest first), and the sidelobe part (mainlobe removed)
    of a separable impulse response with peak-sidelobe ratio ``pslr_db`` is added coherently (random
    phases -> realistic interference).  ``axes``: both | range (along rows) | azimuth (along columns).
    ``amp`` is linear amplitude (H, W).
    """
    a = amp.astype(np.float32)
    h, w = a.shape
    ldb = 20.0 * np.log10(np.maximum(a, 1e-12))
    local = cv2.blur(ldb, (local_win, local_win))
    peaks = (a >= cv2.dilate(a, np.ones((3, 3), np.uint8))) & (ldb - local > thr_db)
    ys, xs = np.nonzero(peaks)
    if len(ys) == 0:
        return a
    if len(ys) > max_points:
        keep = np.argpartition(a[ys, xs], -max_points)[-max_points:]
        ys, xs = ys[keep], xs[keep]
    hk, core = psf_1d(oversample, half_len, window)
    gain = 10 ** (pslr_db / 20) / (float(np.abs(hk - core).max()) + 1e-12)
    hy = hk if axes in ("both", "range") else core
    hx = hk if axes in ("both", "azimuth") else core
    kernel = (np.outer(hy, hx) - np.outer(core, core)) * gain
    pts = np.zeros((h, w), np.complex64)
    pts[ys, xs] = a[ys, xs] * np.exp(1j * rng.uniform(-np.pi, np.pi, len(ys)))
    bg = a * np.exp(1j * rng.uniform(-np.pi, np.pi, a.shape)).astype(np.complex64)
    return np.abs(bg + _fft_conv(pts, kernel)).astype(np.float32)


def alias_amp(amp: np.ndarray, factor: float = 2.0, up: str = "nearest") -> np.ndarray:
    """Resampling aliasing: decimate WITHOUT an anti-alias filter, then interpolate back (jaggies, moire)."""
    h, w = amp.shape
    small = cv2.resize(amp, (max(1, int(round(w / factor))), max(1, int(round(h / factor)))),
                       interpolation=cv2.INTER_NEAREST)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST if up == "nearest" else cv2.INTER_LINEAR)


def self_sidelobes(cx, objs, rng, pslr_db=(-16, -11), oversample=(1.2, 2.0), thr_db=(18, 25), axes="both",
                   half_len=48, azimuth_axis=1, **_):
    """Scene-wide sidelobes from existing bright scatterers (detected data; for SLC use ``reweight``)."""
    amp = np.abs(cx)
    if azimuth_axis == 0:
        amp = amp.T
    ax = axes if isinstance(axes, str) else str(rng.choice(list(axes)))
    out = add_self_sidelobes(amp, rng, _rand(rng, pslr_db), _rand(rng, oversample), _rand(rng, thr_db), ax,
                             int(half_len))
    if azimuth_axis == 0:
        out = out.T
    return (out * np.exp(1j * np.angle(cx))).astype(np.complex64), objs


def resample_alias(cx, objs, rng, factor=(1.5, 2.5), up=("nearest", "linear"), **_):
    """Aliasing from careless decimation (e.g. a product resampled without low-pass filtering)."""
    mode = up if isinstance(up, str) else str(rng.choice(list(up)))
    amp = alias_amp(np.abs(cx).astype(np.float32), _rand(rng, factor), mode)
    return (amp * np.exp(1j * rng.uniform(-np.pi, np.pi, amp.shape))).astype(np.complex64), objs


EFFECTS: dict[str, Callable] = {
    "moving_targets": moving_targets,
    "strong_scatterers": strong_scatterers,
    "reweight": reweight,
    "rfi": rfi,
    "azimuth_ambiguity": azimuth_ambiguity,
    "thermal_noise": thermal_noise,
    "self_sidelobes": self_sidelobes,
    "resample_alias": resample_alias,
}


def apply_scenario(img: np.ndarray, objs: Objects, steps: list[dict], seed: int | None = None,
                   db_range: float = 50.0, azimuth_axis: int = 1) -> tuple[np.ndarray, Objects]:
    """Apply a list of effect steps, e.g. ``[{type: rfi, kind: narrowband}]``."""
    if not steps:
        return img, objs
    rng = np.random.default_rng(seed)
    cx, mode = to_complex(img, rng, db_range)
    for step in steps:
        step = dict(step)
        kind = step.pop("type")
        if kind == "reweight" and mode != "complex":
            raise ValueError("'reweight' needs true complex input (SICD/SLC); use strong_scatterers on detected data")
        step.setdefault("azimuth_axis", azimuth_axis)
        p = step.pop("p", 1.0)
        if rng.random() > p:
            continue
        cx, objs = EFFECTS[kind](cx, objs, rng, **step)
    return from_complex(cx, mode, db_range), objs


# ----------------------------------------------------------------------------- physics helpers
def azimuth_shift_m(slant_range_m: float, v_radial_mps: float, v_platform_mps: float) -> float:
    """Azimuth displacement of a mover: dx = R * v_r / V."""
    return slant_range_m * v_radial_mps / v_platform_mps


def defocus_px_from_along_track(v_along_mps: float, aperture_time_s: float, az_spacing_m: float) -> float:
    """Approximate azimuth smear (pixels) from along-track target velocity v_a.

    The azimuth FM rate Ka = 2 V^2/(lambda R) is mismatched by dKa/Ka ~ 2 v_a / V; over an
    aperture of duration T the residual chirp spreads the response over
    dx ~ V * T * dKa/Ka = 2 * v_a * T metres (independent of R and lambda, first order).
    """
    return 2.0 * abs(v_along_mps) * aperture_time_s / az_spacing_m
