"""Detector engines behind one interface (see base.Engine).

    ultralytics  YOLO26/YOLO11-OBB           AGPL-3.0 (Enterprise licence available)
    native       sarvd RotCenterNet           your own code (+ torchvision BSD-3)
    mmrotate     RTMDet-R / Oriented R-CNN... Apache-2.0 (OpenMMLab, onedl fork)
    cfar         CA-CFAR + morphology         your own code (classical baseline)
"""
from __future__ import annotations

import importlib
from pathlib import Path

from .base import Engine, LicenseInfo  # noqa: F401

_REGISTRY = {
    "ultralytics": "sarvd.engines.ultralytics_engine:UltralyticsEngine",
    "native": "sarvd.engines.native:NativeEngine",
    "mmrotate": "sarvd.engines.mmrotate_engine:MMRotateEngine",
    "cfar": "sarvd.engines.cfar:CfarEngine",
}


def engine_class(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"unknown engine '{name}', choose from {list(_REGISTRY)}")
    mod, cls = _REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)


def get_engine(name: str, cfg: dict | None = None) -> Engine:
    return engine_class(name)(cfg)


_LFS_POINTER = b"version https://git-lfs.github.com/spec/"


def check_weights(weights) -> None:
    """Fail with a clear message when a weights file is a Git LFS pointer, i.e. the repo was cloned
    or copied without ``git lfs pull`` (otherwise the engines fail with an unreadable unpickling error)."""
    for w in weights if isinstance(weights, (list, tuple)) else [weights]:
        if w is None:
            continue
        p = Path(w)
        try:
            head = p.read_bytes()[:64] if p.is_file() and p.stat().st_size < 1024 else b""
        except OSError:
            continue
        if head.startswith(_LFS_POINTER):
            raise FileNotFoundError(
                f"{p} is a Git LFS pointer, not the model. On a PC with internet run "
                f"'git lfs install' and 'git lfs pull' in the repo, then copy the repo again (weights/README.md).")


def detect_engine(weights: str | Path | None) -> str:
    """Guess the engine from a weights path (explicit --engine always wins)."""
    if weights is None:
        return "cfar"
    w = str(weights)
    if w.endswith(".json"):
        return "cfar"
    if w.endswith(".pth") or Path(w).with_suffix(".py").exists():
        return "mmrotate"
    if w.endswith(".onnx"):
        try:
            import onnx

            meta = {p.key for p in onnx.load(w, load_external_data=False).metadata_props}
            return "native" if "in_mode" in meta else "ultralytics"
        except Exception:  # noqa: BLE001
            return "ultralytics"
    if w.endswith(".pt"):
        try:
            import torch

            ck = torch.load(w, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and ck.get("sarvd_engine"):
                return ck["sarvd_engine"]
        except Exception:  # noqa: BLE001
            pass
    return "ultralytics"


def licenses() -> dict[str, LicenseInfo]:
    out = {}
    for n in _REGISTRY:
        try:
            out[n] = engine_class(n).license
        except ImportError as e:  # optional deps missing
            out[n] = LicenseInfo("?", "?", f"not importable here: {e}")
    return out
