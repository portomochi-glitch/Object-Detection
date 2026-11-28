"""YAML config loading with dotted-key CLI overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _parse_value(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. ``overrides`` are ``a.b.c=value`` strings."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = deep_update(load_config(Path(path).parent / base), cfg)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:  # list items by index: data.sources.0.path=...
            node = node[int(p)] if isinstance(node, list) else node.setdefault(p, {})
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = _parse_value(val)
        else:
            node[last] = _parse_value(val)
    return resolve_workers(cfg)


def resolve_workers(cfg: dict) -> dict:
    """``workers: auto`` -> min(8, CPU cores), so one config suits a 2-core T4 VM and a 12-core A100 VM."""
    for sec in ("train", "native", "mmrotate"):
        node = cfg.get(sec)
        if isinstance(node, dict) and str(node.get("workers", "")).lower() == "auto":
            node["workers"] = min(8, os.cpu_count() or 2)
    return cfg
