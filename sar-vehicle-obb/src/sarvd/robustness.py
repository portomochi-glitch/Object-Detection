"""Robustness study: evaluate a detector on the test set under simulated SAR artifacts.

For every scenario in ``configs/artifacts.yaml`` the test images are corrupted at
native resolution (deterministic seed per image), labels updated (moving targets
shift / become 'difficult'), then the standard tiled detect + merge + DOTA AP runs.
Outputs: per-scenario metrics.json, example visualisations, and a summary table.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import yaml

from .artifacts import apply_scenario
from .evaluate import run_eval, write_summary
from .io import SarImage


def run_robustness(det, items, out: Path, art_cfg_path: str | Path, target_spacing: float | None, classes, class_map,
                   normalize=None, scenarios: list[str] | None = None, op_conf: float = 0.25, save_vis: int = 4) -> list[dict]:
    acfg = yaml.safe_load(Path(art_cfg_path).read_text())
    scen = acfg["scenarios"]
    names = scenarios or list(scen)
    rows = []
    for name in names:
        steps = scen[name] or []

        def transform(img: SarImage, gt, item, steps=steps, name=name):
            seed = zlib.crc32(f"{acfg.get('seed', 0)}:{name}:{item.image.name}".encode())
            data, gt2 = apply_scenario(img.data, gt, steps, seed=seed, db_range=acfg.get("display_db_range", 50.0),
                                       azimuth_axis=acfg.get("azimuth_axis", 1))
            return SarImage(data=data, spacing=img.spacing, path=img.path, meta=img.meta), gt2

        res = run_eval(det, items, out / name, target_spacing, classes, class_map, normalize,
                       op_conf=op_conf, save_vis=save_vis, transform=transform, tag=name)
        c = next(iter(res["per_class"].values()))
        rows.append(dict(scenario=name, mAP50=res["mAP"], precision=c["precision"], recall=c["recall"],
                         F1=c["F1"], FP_per_image=c["FP_per_image"], n_gt=c["n_gt"]))
        print(f"[{name}] mAP50={res['mAP']:.3f}  P={c['precision']:.3f} R={c['recall']:.3f}")
    base = next((r["mAP50"] for r in rows if r["scenario"] == "clean"), None)
    if base:
        for r in rows:
            r["delta_mAP50"] = r["mAP50"] - base
    write_summary(rows, out / "robustness_summary")
    return rows
