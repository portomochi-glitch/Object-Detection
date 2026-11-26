"""Dataset adapters. Each adapter yields ``Item`` records with native pixel spacing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..io import Spacing


@dataclass
class Item:
    image: Path
    label: Path | None          # DOTA-format txt (pixel coords) or None for unlabeled
    split: str                  # train | val | test
    spacing: Spacing | None     # native (row, col) m/px; None = unknown (use as-is)
    source: str = ""            # sensor / sub-collection, used for per-source metrics

    def to_dict(self) -> dict:
        return dict(image=str(self.image), label=str(self.label) if self.label else None, split=self.split,
                    spacing=list(self.spacing) if self.spacing else None, source=self.source)

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(Path(d["image"]), Path(d["label"]) if d.get("label") else None, d["split"],
                    tuple(d["spacing"]) if d.get("spacing") else None, d.get("source", ""))


def get_items(source_cfg: dict) -> list[Item]:
    fmt = source_cfg.get("format", "dota").lower()
    if fmt == "sived":
        from .sived import list_items
    elif fmt == "dota":
        from .dota import list_items
    else:
        raise ValueError(f"Unknown dataset format {fmt}")
    return list_items(source_cfg)
