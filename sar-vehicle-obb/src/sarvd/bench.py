"""Framework comparison: same data, same tiling/merging/evaluation, different engines.

    sarvd bench -c configs/bench.yaml

For every engine entry: (optionally) train if its weights are missing, then run the tasks:

  accuracy    full-image DOTA AP50 (+P/R/F1 at the operating threshold, AP per sensor)
              at each target pixel spacing                                  -> "which is most accurate, at which GSD"
  robustness  AP50 under SAR artifact scenarios (moving targets, sidelobes, RFI, ...)
  speed       ms per 512^2 tile at several batch sizes (pure model), and end-to-end
              seconds for a large scene (resample-free: tiling + inference + merge)
              plus peak GPU memory, parameter count, weights size

Outputs (runs/bench/<timestamp>/): summary.{md,csv,json}, speed_vs_accuracy.png,
per-engine folders with metrics/visualisations, and licences.md.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .config import deep_update, load_config
from .datasets import Item
from .engines import get_engine, licenses
from .evaluate import run_eval, write_summary
from .predict import TiledDetector
from .robustness import run_robustness


def _items(cfg, task) -> list[Item]:
    man = Path(task.get("manifest") or Path(cfg["data"]["root"]) / "test_manifest.json")
    items = [Item.from_dict(d) for d in json.loads(man.read_text())]
    if task.get("sources"):
        items = [it for it in items if any(s in it.source for s in task["sources"])]
    if task.get("limit"):
        step = max(1, len(items) // task["limit"])
        items = items[::step][: task["limit"]]
    return items


def _subsets(task) -> dict[str, set[str]]:
    """``subsets: {name: {exclude: <file of image stems, one per line, # comments>}}`` in an accuracy
    task -> extra AP columns ``AP50@<spacing>{name}`` computed on the remaining test images."""
    out = {}
    for name, spec in (task.get("subsets") or {}).items():
        stems = set(spec.get("exclude_stems") or [])
        if spec.get("exclude"):
            lines = Path(spec["exclude"]).read_text().splitlines()
            stems |= {ln.split("#")[0].strip() for ln in lines if ln.split("#")[0].strip()}
        out[name] = stems
    return out


def _speed(det: TiledDetector, items: list[Item], task: dict) -> dict:
    import torch

    from .io import read_image, to_uint8

    tile = det.tile
    imgs = [to_uint8(read_image(it.image, pixel_spacing=it.spacing).data) for it in items[:16]]
    rng = np.random.default_rng(0)
    pool = []
    for im in imgs:
        h, w = im.shape
        for _ in range(4):
            y, x = rng.integers(0, max(1, h - tile + 1)), rng.integers(0, max(1, w - tile + 1))
            t = np.zeros((tile, tile), np.uint8)
            c = im[y:y + tile, x:x + tile]
            t[:c.shape[0], :c.shape[1]] = c
            pool.append(t)
    det.engine.spacing = task.get("target_spacing")
    res = {}
    cuda = torch.cuda.is_available() and str(det.device) != "cpu"
    for bs in task.get("batch_sizes", [1, 8]):
        batch = [pool[i % len(pool)] for i in range(bs)]
        for _ in range(task.get("warmup", 3)):
            det.engine.predict(batch, det.conf)
        det.engine.sync()
        n = task.get("iters", 20)
        t0 = time.perf_counter()
        for _ in range(n):
            det.engine.predict(batch, det.conf)
        det.engine.sync()
        res[f"ms_tile_b{bs}"] = round((time.perf_counter() - t0) / (n * bs) * 1000, 2)
    # end-to-end large scene (tiles + inference + border filtering + rotated NMS)
    S = int(task.get("scene_px", 4096))
    scene = np.zeros((S, S), np.uint8)
    k = 0
    for y in range(0, S, imgs[0].shape[0]):
        for x in range(0, S, imgs[0].shape[1]):
            im = imgs[k % len(imgs)]
            k += 1
            scene[y:y + im.shape[0], x:x + im.shape[1]] = im[:S - y, :S - x]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    det.detect_array(scene[:tile * 2, :tile * 2])  # warm-up
    t0 = time.perf_counter()
    det.detect_array(scene)
    det.engine.sync()
    dt = time.perf_counter() - t0
    res.update(scene_px=f"{scene.shape[0]}x{scene.shape[1]}", scene_s=round(dt, 2),
               scene_Mpx_s=round(scene.size / 1e6 / dt, 2))
    res["peak_gpu_MB"] = round(torch.cuda.max_memory_allocated() / 1e6) if cuda else None
    return res


def _plot(rows: list[dict], x: str, y: str, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pts = [(r.get(x), r.get(y), r["id"]) for r in rows if r.get(x) is not None and r.get(y) is not None]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for xv, yv, label in pts:
        ax.scatter(xv, yv, s=40)
        ax.annotate(label, (xv, yv), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")
    ax.margins(x=0.3, y=0.15)
    ax.set_xlabel(f"{x} (log, lower is faster)")
    ax.set_ylabel(y)
    ax.grid(alpha=0.3)
    ax.set_title("Speed vs accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_bench(bench_path: str | Path, only: list[str] | None = None, train_missing: bool | None = None,
              fresh: bool = False) -> Path:
    """Unless ``fresh``, an interrupted bench (latest results folder without a DONE marker) is
    continued in place: engines already in its summary.json are skipped; training resumes too."""
    b = yaml.safe_load(Path(bench_path).read_text())
    base_cfg = load_config(b.get("config"))
    base_out = Path(b.get("out", "runs/bench"))
    prev = sorted(p for p in base_out.glob("2*") if p.is_dir()) if base_out.exists() else []
    if prev and not fresh and not (prev[-1] / "DONE").exists():
        out = prev[-1]
        print(f"[bench] continuing interrupted bench in {out}")
    else:
        out = base_out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    tasks = b.get("tasks", {})
    data_yaml = b.get("data_yaml") or str(Path(base_cfg["data"]["root"]) / "dataset.yaml")
    train_missing = b.get("train_missing", True) if train_missing is None else train_missing
    rows = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else []
    finished_ids = {r["id"] for r in rows}
    lic = licenses()
    for e in b["engines"]:
        if only and e["id"] not in only:
            continue
        if e["id"] in finished_ids:
            print(f"[bench] {e['id']} already benchmarked in {out.name}, skipping")
            continue
        eid, ename = e["id"], e["engine"]
        cfg = deep_update(base_cfg, e.get("cfg", {}))
        weights = e.get("weights")
        have = weights is not None and Path(weights).exists()
        if not have and (ename != "cfar" or e.get("train") is not None):
            if not train_missing or e.get("train") is None:
                print(f"[bench] skip {eid}: weights {weights} missing and no 'train' section / training disabled")
                continue
            print(f"[bench] training {eid} ({ename}) ...")
            weights = str(get_engine(ename, cfg).train(cfg, data_yaml, **(e.get("train") or {})))
        print(f"[bench] === {eid} ({ename}) weights={weights}")
        det = TiledDetector(weights, engine=ename, cfg=cfg, tile=cfg["tiling"]["tile"],
                            overlap=cfg["tiling"]["test_overlap"], conf=cfg["eval"].get("conf", 0.01),
                            merge_iou=cfg["predict"]["merge_iou"], batch=e.get("batch", b.get("batch", 8)),
                            device=b.get("device"), half=e.get("half", False), class_names=cfg["data"]["classes"])
        row = {"id": eid, "engine": ename, "license": lic[ename].code.split(" (")[0].split(";")[0]}
        row.update(det.engine.info())
        edir = out / eid
        op_conf = cfg["predict"]["conf"]
        if "accuracy" in tasks:
            t = tasks["accuracy"]
            items = _items(cfg, t)
            subsets = _subsets(t)
            for ts in t.get("target_spacings", [cfg["predict"]["target_spacing"]]):
                r = run_eval(det, items, edir / f"accuracy_{ts}", ts, cfg["data"]["classes"], cfg["data"].get("class_map", {}),
                             cfg.get("normalize"), cfg["eval"]["iou_thr"], op_conf, save_vis=t.get("save_vis", 4),
                             subsets=subsets)
                c = next(iter(r["per_class"].values()))
                row[f"AP50@{ts}"] = round(r["mAP"], 4)
                row[f"F1@{ts}"] = round(c["F1"], 4)
                row[f"bestF1@{ts}"] = round(c["best_F1"], 4)
                for s, v in r["per_source"].items():
                    row[f"AP50@{ts}[{s}]"] = round(v, 4)
                for name, sub in r["subsets"].items():
                    row[f"AP50@{ts}{{{name}}}"] = round(sub["mAP"], 4)
                    for s, v in sub["per_source"].items():
                        row[f"AP50@{ts}{{{name}}}[{s}]"] = round(v, 4)
        if "speed" in tasks:
            row.update(_speed(det, _items(cfg, tasks.get("accuracy", {})), tasks["speed"]))
        if "robustness" in tasks:
            t = tasks["robustness"]
            rr = run_robustness(det, _items(cfg, t), edir / "robustness", t.get("artifacts", "configs/artifacts.yaml"),
                                t.get("target_spacing", cfg["predict"]["target_spacing"]), cfg["data"]["classes"],
                                cfg["data"].get("class_map", {}), cfg.get("normalize"), t.get("scenarios"), op_conf=op_conf,
                                save_vis=t.get("save_vis", 2))
            for r in rr:
                row[f"rob_AP50[{r['scenario']}]"] = round(r["mAP50"], 4)
            deltas = [r.get("delta_mAP50") for r in rr if r["scenario"] != "clean" and r.get("delta_mAP50") is not None]
            row["rob_mean_dAP50"] = round(float(np.mean(deltas)), 4) if deltas else None
        rows.append(row)
        (out / "summary.json").write_text(json.dumps(rows, indent=1))
        del det
    # union of keys, stable order
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    rows_full = [{k: r.get(k) for k in keys} for r in rows]
    write_summary(rows_full, out / "summary")
    head = [k for k in ("id", "engine", "license", "params_M", "file_MB") if k in keys]
    head += [k for k in keys if (k.startswith("AP50@") and "[" not in k) or k.startswith("ms_tile_b")]
    head += [k for k in ("scene_s", "peak_gpu_MB", "rob_mean_dAP50") if k in keys]
    write_summary([{k: r.get(k) for k in head} for r in rows], out / "summary_compact")
    acc_keys = [k for k in keys if k.startswith("AP50@") and "[" not in k]
    spd_keys = [k for k in keys if k.startswith("ms_tile_b")]
    if acc_keys and spd_keys:
        _plot(rows_full, spd_keys[-1], acc_keys[0], out / "speed_vs_accuracy.png")
    (out / "licences.md").write_text(licences_markdown())
    if not only:
        (out / "DONE").write_text(datetime.now().isoformat())
    print(f"[bench] results -> {out}")
    return out


def licences_markdown() -> str:
    lines = ["| engine | code licence | weights | deployment note |", "|---|---|---|---|"]
    for n, li in licenses().items():
        lines.append(f"| {n} | {li.code} | {li.weights} | {li.deploy_note} |")
    return "\n".join(lines) + "\n"
