"""Online SAR-specific photometric augmentation for Ultralytics training.

Inserted into the Ultralytics transform pipeline just before ``Format`` (i.e. after
mosaic / random_perspective, so it is applied per final training sample). Works on
the uint8 detected image, internally going to linear amplitude through the same log
display model used by ``sarvd.artifacts`` so that operations are physically meaningful.

Augmentations (each with probability ``p``):
  * ``speckle``       multiplicative Gamma intensity noise, L looks in [lo, hi]
  * ``gain_db``       global radiometric offset (calibration / remap differences)
  * ``contrast``      dynamic-range scaling of the dB image around its median
  * ``gamma``         display-curve variation (different remap LUTs)
  * ``blur``          anisotropic Gaussian blur along range / azimuth
                      (coarser resolution at same pixel spacing, slight defocus)
  * ``noise_floor``   additive thermal noise (NESZ change), clutter-to-noise in dB
  * ``jpeg``          JPEG re-compression (SIVED is JPG; closes the domain gap to TIFF)
  * ``sidelobes``     the image's own bright scatterers get range/azimuth sidelobes at a random
                      PSLR (weaker spectral weighting than SIVED; see artifacts.add_self_sidelobes)
  * ``ambiguity``     azimuth/range ambiguity ghosts (PRF aliasing): image copies shifted by a
                      fraction of the tile at -22..-12 dB, added in intensity
  * ``alias``         resampling aliasing: decimation without anti-alias filter, interpolated back

The last three default to ``p: 0`` (off); configs/colab_scene_robust.yaml switches them on.

Geometric augmentation (scale jitter, slight rotation, flips, mosaic) is handled by
Ultralytics hyper-parameters - see ``train.hyp`` in configs/default.yaml.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .artifacts import add_self_sidelobes, alias_amp

ENV_KEY = "SARVD_SAR_AUG"

DEFAULTS = {
    "enabled": True,
    "db_range": 50.0,
    "speckle": {"p": 0.3, "looks": [1.0, 4.0]},
    "gain_db": {"p": 0.5, "range": [-4.0, 4.0]},
    "contrast": {"p": 0.4, "range": [0.8, 1.25]},
    "gamma": {"p": 0.3, "range": [0.75, 1.35]},
    "blur": {"p": 0.25, "sigma": [0.3, 1.2]},
    "noise_floor": {"p": 0.2, "cnr_db": [3.0, 15.0]},
    "jpeg": {"p": 0.2, "quality": [60, 95]},
    "sidelobes": {"p": 0.0, "pslr_db": [-22.0, -11.0], "oversample": [1.2, 2.5], "thr_db": [18.0, 28.0],
                  "axes": ["both", "range", "azimuth"]},
    "ambiguity": {"p": 0.0, "aasr_db": [-22.0, -12.0], "offset_frac": [0.1, 0.4]},
    "alias": {"p": 0.0, "factor": [1.5, 3.0]},
}


class SarPhotometric:
    """Callable on an Ultralytics ``labels`` dict (modifies ``labels['img']``)."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.cfg = {k: (dict(DEFAULTS[k], **cfg.get(k, {})) if isinstance(DEFAULTS[k], dict) else cfg.get(k, DEFAULTS[k]))
                    for k in DEFAULTS}
        self.rng = np.random.default_rng()

    def _on(self, name):
        c = self.cfg.get(name) or {}
        return c.get("p", 0) > 0 and self.rng.random() < c["p"]

    def apply_gray(self, g: np.ndarray) -> np.ndarray:
        r, c, D = self.rng, self.cfg, self.cfg["db_range"]
        db = g.astype(np.float32) / 255.0 * D - D  # display -> dB (0 dB = white)
        if self._on("speckle"):
            L = r.uniform(*c["speckle"]["looks"])
            db += 10.0 * np.log10(np.maximum(r.gamma(L, 1.0 / L, g.shape), 1e-6)).astype(np.float32)
        if self._on("sidelobes"):
            s = c["sidelobes"]
            amp = add_self_sidelobes(np.power(10.0, db / 20.0).astype(np.float32), r, r.uniform(*s["pslr_db"]),
                                     r.uniform(*s["oversample"]), r.uniform(*s["thr_db"]), str(r.choice(s["axes"])))
            db = (20.0 * np.log10(np.maximum(amp, 1e-12))).astype(np.float32)
        if self._on("ambiguity"):
            s = c["ambiguity"]
            axis = int(r.integers(2))
            off = max(1, int(r.uniform(*s["offset_frac"]) * g.shape[axis]))
            inten = np.power(10.0, db / 10.0)
            inten = inten + 10 ** (r.uniform(*s["aasr_db"]) / 10) * (np.roll(inten, off, axis) + np.roll(inten, -off, axis))
            db = (10.0 * np.log10(np.maximum(inten, 1e-12))).astype(np.float32)
        if self._on("noise_floor"):
            inten = np.power(10.0, db / 10.0)
            p_noise = np.median(inten) / 10 ** (r.uniform(*c["noise_floor"]["cnr_db"]) / 10)
            inten = inten + r.exponential(p_noise, g.shape).astype(np.float32)
            db = 10.0 * np.log10(np.maximum(inten, 1e-12))
        if self._on("blur"):
            sy, sx = r.uniform(*c["blur"]["sigma"]), r.uniform(*c["blur"]["sigma"])
            mode = r.integers(3)  # 0: both axes, 1: rows (range) only, 2: cols (azimuth) only
            if mode == 1:
                sx = 0.01
            elif mode == 2:
                sy = 0.01
            inten = cv2.GaussianBlur(np.power(10.0, db / 10.0), (0, 0), sigmaX=sx, sigmaY=sy)
            db = 10.0 * np.log10(np.maximum(inten, 1e-12))
        if self._on("alias"):
            f = r.uniform(*c["alias"]["factor"])
            db = alias_amp(np.asarray(db, np.float32), f, "nearest" if r.random() < 0.5 else "linear")
        if self._on("contrast"):
            med = float(np.median(db))
            db = med + (db - med) * r.uniform(*c["contrast"]["range"])
        if self._on("gain_db"):
            db = db + r.uniform(*c["gain_db"]["range"])
        out = np.clip((db + D) / D, 0, 1)
        if self._on("gamma"):
            out = np.power(out, r.uniform(*c["gamma"]["range"]))
        out = (out * 255.0 + 0.5).astype(np.uint8)
        if self._on("jpeg"):
            q = int(r.integers(*c["jpeg"]["quality"]))
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        return out

    def __call__(self, labels: dict) -> dict:
        if not self.cfg.get("enabled", True):
            return labels
        img = labels["img"]
        g = img[..., 0] if img.ndim == 3 else img
        g = self.apply_gray(g)
        labels["img"] = np.repeat(g[..., None], 3, axis=2) if img.ndim == 3 else g
        return labels


def set_env_config(cfg: dict | None) -> None:
    """Pass the aug config through an env var so DDP worker processes see it too."""
    os.environ[ENV_KEY] = json.dumps(cfg or {"enabled": False})


def env_config() -> dict | None:
    v = os.environ.get(ENV_KEY)
    return json.loads(v) if v else None


# ------------------------------------------------------------------ Ultralytics glue
try:  # define at import time so the class is picklable for dataloader workers
    from ultralytics.data.dataset import YOLODataset as _YD
    from ultralytics.models.yolo.obb import OBBTrainer as _OBBT

    class SarYOLODataset(_YD):
        def build_transforms(self, hyp=None):
            t = super().build_transforms(hyp)
            cfg = env_config()
            if self.augment and cfg and cfg.get("enabled", True):
                t.insert(-1, SarPhotometric(cfg))  # before Format
            return t

    class SarOBBTrainer(_OBBT):
        """OBB trainer that adds ``SarPhotometric`` to the training pipeline."""

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            if mode == "train" and type(ds) is _YD:
                ds.__class__ = SarYOLODataset
                ds.transforms = ds.build_transforms(self.args)
            return ds

    if any(k.startswith("SARVD_FM_") for k in os.environ):  # DDP subprocess with a custom FM backbone
        from .models.fm_backbone import _inject

        _inject()

except ImportError:  # pragma: no cover - ultralytics not installed
    SarYOLODataset = SarOBBTrainer = None  # type: ignore
