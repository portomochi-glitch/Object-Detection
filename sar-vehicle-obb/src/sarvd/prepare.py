"""Build a multi-scale, tiled Ultralytics YOLO-OBB dataset from source datasets.

For every training image and every target pixel spacing in ``gsd.train_spacings``:
  1. (optional) inject SAR artifacts at native resolution (augmentation)
  2. resample image + labels to the target spacing (pixel spacing is preserved
     exactly - YOLO never rescales a tile because tiles are exactly ``tile`` px)
  3. if larger than a tile: cut ``tile`` x ``tile`` windows with ``train_overlap``
     (default 90 %), clip boxes, keep >= ``min_visible`` objects;
     if smaller: shelf-pack several images onto one tile canvas.
Validation tiles use ``val_overlap``. Test images are *not* tiled; a manifest is
written so ``sarvd eval`` can run full-image tiled inference + merging.

``data.repeat_train: {<source prefix>: N}`` processes every training image of that source N times (new
tile offsets, packing positions and artifact draws each time) - e.g. a few labelled images of a new sensor
next to the full training set (few-shot fine-tuning, configs/colab_loso_minisar_fewshot.yaml).
``test_only`` writes only the test manifest (no tiles), for benchmarking on a fresh machine.
"""
from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .artifacts import apply_scenario
from .datasets import Item, get_items
from .io import read_image, to_uint8
from .labels import Objects, map_class, read_dota, write_yolo_obb
from .tiling import ShelfPacker, extract_tile, objects_in_window, resample_to_spacing, tile_grid
from .geometry import transform_polys


def _load(item: Item, cfg: dict):
    img = read_image(item.image, pixel_spacing=item.spacing)
    u8 = to_uint8(img.data, **cfg.get("normalize", {}))
    objs, _ = read_dota(item.label) if item.label else (Objects(), {})
    return u8, objs, img.spacing


def _class_ids(objs: Objects, cfg: dict) -> tuple[np.ndarray, list[int]]:
    classes, cmap = cfg["data"]["classes"], cfg["data"].get("class_map", {})
    keep, ids = [], []
    for i, n in enumerate(objs.names):
        c = map_class(n, cmap, classes)
        if c is not None:
            keep.append(i)
            ids.append(c)
    return objs.polys[keep] if keep else np.zeros((0, 4, 2), np.float32), ids


def prepare(cfg: dict, out: str | Path | None = None, clean: bool = False, test_only: bool = False) -> Path:
    data_cfg, gsd_cfg, tcfg = cfg["data"], cfg["gsd"], cfg["tiling"]
    out = Path(out or data_cfg["root"])
    if clean and out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    items: list[Item] = []
    for src in data_cfg["sources"]:
        items += get_items(src)
    rng = random.Random(cfg.get("seed", 0))
    tile = int(tcfg["tile"])
    pad = int(tcfg.get("pad_value", 0))
    aug = cfg.get("augment_artifacts") or {}
    aug_scen = {}
    if aug.get("prob", 0) > 0:
        aug_scen = yaml.safe_load(Path(aug["config"]).read_text())["scenarios"]
        aug_names = [n for n in aug.get("scenarios", list(aug_scen)) if aug_scen.get(n)]

    repeat = data_cfg.get("repeat_train") or {}
    stats = defaultdict(int)
    test_manifest = []
    packers: dict[tuple, ShelfPacker] = {}

    def write(split, name, img, polys, cls):
        cv2.imwrite(str(out / "images" / split / f"{name}.png"), img)
        write_yolo_obb(out / "labels" / split / f"{name}.txt", polys, cls, img.shape[1], img.shape[0])
        stats[f"{split}_tiles"] += 1
        stats[f"{split}_objects"] += len(polys)

    for item in tqdm(items, desc="prepare"):
        if item.split == "test":
            test_manifest.append(item.to_dict())
            continue
        if test_only:
            continue
        split = item.split
        u8, objs, native = _load(item, cfg)
        polys0, cls0 = _class_ids(objs, cfg)
        spacings = gsd_cfg["train_spacings"] if native else [None]
        overlap = tcfg["train_overlap"] if split == "train" else tcfg["val_overlap"]
        reps = 1
        if split == "train":
            reps = max([int(n) for s, n in repeat.items() if item.source.startswith(s)] or [1])
            stats["repeated_train_images"] += reps - 1
        for rep, sp in ((r, sp) for r in range(reps) for sp in spacings):
            img, polys, cls = u8, polys0, cls0
            tag = "native" if sp is None else f"{sp:.3f}"
            if split == "train" and aug_scen and rng.random() < aug["prob"]:
                scen = rng.choice(aug_names)
                o = Objects(polys.copy(), [str(c) for c in cls], np.zeros(len(polys), bool))
                img, o = apply_scenario(img, o, aug_scen[scen], seed=rng.randrange(1 << 30),
                                        db_range=aug.get("display_db_range", 50.0),
                                        azimuth_axis=aug.get("azimuth_axis", 1))
                keep = ~o.difficult
                polys, cls = o.polys[keep], [int(c) for c, k in zip(o.names, keep) if k]
                tag += f"_{scen}"
            if sp is not None:
                up = max(native[0] / sp, native[1] / sp)
                if up > gsd_cfg.get("max_upsample", 2.0):
                    stats["skipped_upsample"] += 1
                    continue
                img, sy, sx = resample_to_spacing(img, native, sp)
                polys = transform_polys(polys, sy, sx) if len(polys) else polys
            # drop objects too small to be meaningful at this spacing
            if len(polys):
                short = np.linalg.norm(polys[:, 1] - polys[:, 0], axis=1)
                short = np.minimum(short, np.linalg.norm(polys[:, 2] - polys[:, 1], axis=1))
                ok = short >= gsd_cfg.get("min_object_px", 3)
                polys, cls = polys[ok], [c for c, k in zip(cls, ok) if k]
            h, w = img.shape[:2]
            stem = f"{item.source}_{item.image.stem}_s{tag}{f'_r{rep}' if rep else ''}".replace("/", "_")
            if h <= tile and w <= tile and tcfg.get("pack_small", True):
                key = (split, tag)
                pk = packers.setdefault(key, ShelfPacker(tile=tile, pad_value=pad))
                done = pk.add(img, polys, cls)
                if done is not None:
                    stats[f"pack_{split}_{tag}"] += 1
                    write(split, f"pack_{split}_s{tag}_{stats[f'pack_{split}_{tag}']:05d}", *done)
                continue
            grid = tile_grid(h, w, tile, overlap)
            tiles = []
            for (y0, x0) in grid:
                tp, tc = objects_in_window(polys, cls, y0, x0, tile, tcfg.get("min_visible", 0.5))
                tiles.append((y0, x0, tp, tc))
            pos = [t for t in tiles if len(t[2])]
            neg = [t for t in tiles if not len(t[2])]
            neg = rng.sample(neg, int(round(len(neg) * tcfg.get("empty_tile_keep", 0.1))))
            sel = pos + neg
            cap = None
            if split == "train":
                # 90 % overlap = ~100x redundancy; keep at most `tile_oversample` x the
                # non-overlapping tile count (random offsets -> translation diversity)
                k = tcfg.get("tile_oversample")
                cap = int(np.ceil(k * h * w / tile ** 2)) if k else None
                hard = tcfg.get("max_tiles_per_image")
                cap = min(c for c in (cap, hard) if c) if (cap or hard) else None
            if cap and len(sel) > cap:  # keep 90 % overlap but bound redundancy per image
                n_pos = min(len(pos), cap)
                sel = rng.sample(pos, n_pos) + rng.sample(neg, min(len(neg), cap - n_pos))
            for (y0, x0, tp, tc) in sel:
                write(split, f"{stem}_{y0}_{x0}", extract_tile(img, y0, x0, tile, pad), tp, tc)
    for (split, tag), pk in packers.items():
        done = pk.flush()
        if done is not None:
            stats[f"pack_{split}_{tag}"] += 1
            write(split, f"pack_{split}_s{tag}_{stats[f'pack_{split}_{tag}']:05d}", *done)

    names = {i: n for i, n in enumerate(data_cfg["classes"])}
    ds_yaml = out / "dataset.yaml"
    ds_yaml.write_text(yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                                       "names": names}, sort_keys=False))
    (out / "test_manifest.json").write_text(json.dumps(test_manifest, indent=1))
    (out / "prepare_stats.json").write_text(json.dumps(dict(stats), indent=1))
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("pack_")}, indent=1))
    print(f"Dataset yaml: {ds_yaml}\nTest manifest: {out / 'test_manifest.json'} ({len(test_manifest)} images)")
    return ds_yaml
