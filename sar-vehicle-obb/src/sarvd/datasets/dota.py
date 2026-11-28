"""Generic DOTA-layout dataset adapter (RSAR, Mix MSTAR, your own labels, ...).

Expected layout (split folder names configurable)::

    <path>/<split>/images/*.{png,jpg,tif}
    <path>/<split>/labelTxt/*.txt          # DOTA: x1 y1 ... x4 y4 class difficult

Pixel spacing: ``pixel_spacing`` in config (scalar or [row, col]), else a DOTA
``gsd:`` header line, else a sidecar json, else ``None`` (no resampling - the
images are then used at native scale only).
"""
from __future__ import annotations

from pathlib import Path

from ..io import IMG_EXTS, TIF_EXTS, parse_spacing
from . import Item


def _gsd_from_header(lbl: Path):
    if not lbl.exists():
        return None
    for line in lbl.read_text().splitlines()[:3]:
        if line.lower().startswith("gsd:"):
            try:
                v = float(line.split(":", 1)[1])
                return (v, v) if v > 0 else None
            except ValueError:
                return None
    return None


def list_items(cfg: dict) -> list[Item]:
    root = Path(cfg["path"])
    splits = cfg.get("splits", {"train": "train", "val": "val", "test": "test"})
    img_dir, lbl_dir = cfg.get("images_dir", "images"), cfg.get("labels_dir", "labelTxt")
    override = parse_spacing(cfg.get("pixel_spacing"))
    name = cfg.get("name", root.name)
    items = []
    for split, folder in splits.items():
        idir = root / folder / img_dir
        if not idir.exists():
            continue
        for img in sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXTS | TIF_EXTS):
            lbl = root / folder / lbl_dir / f"{img.stem}.txt"
            sp = override or _gsd_from_header(lbl)
            items.append(Item(img, lbl if lbl.exists() else None, split, sp, name))
    return items
