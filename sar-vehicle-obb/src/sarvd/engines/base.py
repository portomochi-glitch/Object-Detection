"""Engine interface: every detector framework plugs in behind the same API so the
tiling / merging / evaluation / benchmarking code is shared and comparisons are fair.

An engine sees fixed-size uint8 tiles (already resampled to the target pixel spacing)
and returns oriented boxes in tile pixel coordinates. Everything else - pixel spacing,
tiling, border handling, cross-tile rotated NMS, mapping back to the scene - is done by
``sarvd.predict.TiledDetector`` identically for all engines.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Det = tuple[np.ndarray, np.ndarray, np.ndarray]  # polys (N,4,2), scores (N,), cls (N,)


@dataclass(frozen=True)
class LicenseInfo:
    code: str            # licence of the framework code you run / ship
    weights: str         # licence of pretrained weights it starts from (if any)
    deploy_note: str     # what that means for offline / internal / commercial use


class Engine(ABC):
    name: str = "base"
    license: LicenseInfo = LicenseInfo("?", "?", "?")

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        self.spacing: float | None = None   # target pixel spacing (m/px), set by TiledDetector
        self.class_names: list[str] = list((self.cfg.get("data") or {}).get("classes", ["vehicle"]))
        self.device = None

    # ---------------------------------------------------------------- inference
    @abstractmethod
    def load(self, weights: str | Path, device=None, **kw) -> "Engine":
        ...

    @abstractmethod
    def predict(self, tiles: list[np.ndarray], conf: float = 0.25) -> list[Det]:
        """tiles: list of (T,T) uint8 arrays. Returns one Det per tile."""

    # ---------------------------------------------------------------- training / export
    def train(self, cfg: dict, data_yaml: str | Path, **overrides) -> Path:
        raise NotImplementedError(f"{self.name}: training not supported")

    def export(self, weights: str | Path, fmt: str = "onnx", **kw) -> Path:
        raise NotImplementedError(f"{self.name}: export not supported")

    def info(self) -> dict:
        """Static facts for the benchmark table (params, file size, ...)."""
        return {}

    def sync(self) -> None:
        """Block until queued device work is done (accurate timing)."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:  # pragma: no cover
            pass


def empty_det() -> Det:
    return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)


def count_params(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def file_mb(path: str | Path) -> float | None:
    p = Path(path)
    return round(p.stat().st_size / 1e6, 2) if p.is_file() else None
