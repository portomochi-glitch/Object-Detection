"""Annotation I/O: DOTA txt, SIVED VOC-xml metadata, Ultralytics YOLO-OBB txt."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Objects:
    """A set of oriented objects in pixel coordinates."""
    polys: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 2), np.float32))  # (N,4,2) x,y
    names: list[str] = field(default_factory=list)
    difficult: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    scores: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.polys)

    def subset(self, idx) -> "Objects":
        idx = np.asarray(idx, dtype=np.int64)
        return Objects(self.polys[idx], [self.names[i] for i in idx], self.difficult[idx],
                       None if self.scores is None else self.scores[idx])

    def copy(self) -> "Objects":
        return Objects(self.polys.copy(), list(self.names), self.difficult.copy(),
                       None if self.scores is None else self.scores.copy())


def read_dota(path: str | Path) -> tuple[Objects, dict]:
    """Read DOTA ``x1 y1 ... x4 y4 class difficult`` lines (header lines tolerated)."""
    polys, names, diff, scores, meta = [], [], [], [], {}
    path = Path(path)
    if not path.exists():
        return Objects(), meta
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line and len(line.split()) < 9:
            k, _, v = line.partition(":")
            meta[k.strip().lower()] = v.strip()
            continue
        p = line.split()
        if len(p) < 9:
            continue
        polys.append(np.array(p[:8], dtype=np.float32).reshape(4, 2))
        names.append(p[8])
        rest = p[9:]
        diff.append(bool(int(float(rest[0]))) if rest else False)
        if len(rest) > 1:
            scores.append(float(rest[1]))
    objs = Objects(np.array(polys, np.float32).reshape(-1, 4, 2), names, np.array(diff, bool),
                   np.array(scores, np.float32) if scores and len(scores) == len(polys) else None)
    return objs, meta


def write_dota(path: str | Path, objs: Objects, with_scores: bool = False) -> None:
    lines = []
    for i, (p, n) in enumerate(zip(objs.polys, objs.names)):
        coords = " ".join(f"{v:.1f}" for v in p.reshape(-1))
        d = int(objs.difficult[i]) if len(objs.difficult) else 0
        if with_scores and objs.scores is not None:
            lines.append(f"{coords} {n} {d} {objs.scores[i]:.4f}")
        else:
            lines.append(f"{coords} {n} {d}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def read_sived_xml(path: str | Path) -> dict:
    """Return metadata (source, band, resolution, polarization) from a SIVED xml."""
    root = ET.parse(path).getroot()
    out = {}
    for k in ("source", "band", "resolution", "polarization"):
        el = root.find(k)
        if el is not None and el.text:
            out[k] = el.text.strip()
    return out


def write_yolo_obb(path: str | Path, polys: np.ndarray, cls_ids: list[int], w: int, h: int) -> None:
    lines = []
    for p, c in zip(polys, cls_ids):
        q = np.asarray(p, np.float64).reshape(4, 2) / np.array([w, h])
        q = np.clip(q, 0.0, 1.0)
        lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in q.reshape(-1)))
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def map_class(name: str, class_map: dict, classes: list[str]) -> int | None:
    """Map a raw label to a class index (None = drop)."""
    n = class_map.get(name, class_map.get(name.lower(), name))
    if n is None:
        return None
    n = str(n)
    if n in classes:
        return classes.index(n)
    if n.lower() in classes:
        return classes.index(n.lower())
    return None
