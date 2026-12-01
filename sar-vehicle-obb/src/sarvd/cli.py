"""Command-line interface:  sarvd <command> [options]

  download   fetch open datasets (sived)
  prepare    build the multi-scale tiled YOLO-OBB dataset
  train      train (YOLO26-OBB or your own FM backbone) with SAR augmentation
  predict    tiled inference on large scenes at a chosen pixel spacing
  eval       full-image DOTA mAP on the test manifest at one or more pixel spacings
  robustness evaluate under simulated SAR artifacts
  artifacts  preview artifact scenarios on one image
  convert    complex SAR (SICD/SLC/complex TIFF) -> detected TIFF with pixel spacing
  export     export weights to ONNX / TensorRT (Jetson)
  bench      compare engines (accuracy / robustness / speed) from configs/bench.yaml
  licenses   print the licence table of all engines

Engines (--engine): ultralytics (AGPL-3.0), native (own code), mmrotate (Apache-2.0), cfar (own code).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _common(p, cfg=True):
    if cfg:
        p.add_argument("-c", "--config", default=None, help="YAML config (default configs/default.yaml)")
        p.add_argument("-o", "--set", nargs="*", default=[], metavar="KEY=VAL", help="config overrides, e.g. train.epochs=50")


def _detector(args, cfg):
    from .predict import TiledDetector

    pc = cfg["predict"]
    return TiledDetector(args.weights, tile=cfg["tiling"]["tile"],
                         overlap=args.overlap if args.overlap is not None else cfg["tiling"]["test_overlap"],
                         conf=args.conf if args.conf is not None else pc["conf"], merge_iou=pc["merge_iou"],
                         merge_method=pc.get("merge_method", "poly"), batch=args.batch or pc["batch"],
                         device=args.device if args.device is not None else pc.get("device"), half=args.half,
                         drop_border_px=pc.get("drop_border_px", 3), class_names=cfg["data"]["classes"],
                         engine=args.engine, cfg=cfg)


def _test_items(args, cfg):
    from .datasets import Item

    if getattr(args, "images", None):
        from .io import list_images, parse_spacing

        sp = parse_spacing(args.pixel_spacing)
        lbl_dir = Path(args.labels) if args.labels else None
        return [Item(p, (lbl_dir / f"{p.stem}.txt") if lbl_dir else None, "test", sp, "custom") for p in list_images(args.images)]
    man = Path(args.manifest or Path(cfg["data"]["root"]) / "test_manifest.json")
    items = [Item.from_dict(d) for d in json.loads(man.read_text())]
    if getattr(args, "limit", None):  # quick checks: evenly spaced subset
        step = max(1, len(items) // args.limit)
        items = items[::step][: args.limit]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser("sarvd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download an open dataset")
    p.add_argument("name", choices=["sived"])
    p.add_argument("--dest", default="data/raw")

    p = sub.add_parser("prepare", help="build tiled multi-scale dataset")
    _common(p)
    p.add_argument("--out", default=None)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--test-only", action="store_true", help="only write test_manifest.json (no tiles)")

    p = sub.add_parser("train", help="train detector")
    _common(p)
    p.add_argument("--engine", default=None, choices=["ultralytics", "native", "mmrotate", "cfar"], help="default: config 'engine'")
    p.add_argument("--data", default=None, help="dataset.yaml (default <data.root>/dataset.yaml)")
    p.add_argument("--model", default=None, help="e.g. yolo26n-obb.pt / yolo26s-obb.pt / yolo11s-obb.pt")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--device", default=None)
    p.add_argument("--resume", default="auto", choices=["auto", "force", "fresh"],
                   help="auto: continue an unfinished run, skip a finished one (default); "
                        "force: must continue; fresh: archive the old run and start over")
    p.add_argument("--init-from", default=None, help="start a NEW run warm-started from these weights")

    def det_args(p):
        p.add_argument("-w", "--weights", default=None, help=".pt / .onnx / .engine / .pth / cfar .json")
        p.add_argument("--engine", default=None, choices=["ultralytics", "native", "mmrotate", "cfar"], help="default: guessed from weights")
        p.add_argument("--target-spacing", type=float, nargs="*", default=None,
                       help="pixel spacing (m) to run the detector at; several values for eval sweeps")
        p.add_argument("--conf", type=float, default=None)
        p.add_argument("--overlap", type=float, default=None, help="tile overlap at test time (default 0.5)")
        p.add_argument("--batch", type=int, default=None)
        p.add_argument("--device", default=None)
        p.add_argument("--half", action="store_true")

    p = sub.add_parser("predict", help="detect on images / large scenes")
    _common(p)
    det_args(p)
    p.add_argument("source", help="image file or folder (tif, png, jpg, ntf/SICD, npy)")
    p.add_argument("--pixel-spacing", default=None, help="native spacing m/px: '0.3' or 'row,col'. Overrides metadata")
    p.add_argument("--ground", action="store_true", help="SICD: use approx. ground-range spacing")
    p.add_argument("--out", default="runs/predict")
    p.add_argument("--no-vis", action="store_true")

    for name in ("eval", "robustness"):
        p = sub.add_parser(name, help="evaluate on test set" if name == "eval" else "evaluate under SAR artifacts")
        _common(p)
        det_args(p)
        p.add_argument("--manifest", default=None, help="test_manifest.json from prepare")
        p.add_argument("--images", default=None, help="alternatively: folder of test images ...")
        p.add_argument("--labels", default=None, help="... and folder of DOTA labels")
        p.add_argument("--pixel-spacing", default=None, help="native spacing for --images")
        p.add_argument("--out", default=f"runs/{name}")
        p.add_argument("--limit", type=int, default=None, help="evaluate an evenly spaced subset (quick checks)")
        if name == "robustness":
            p.add_argument("--artifacts", default="configs/artifacts.yaml")
            p.add_argument("--scenarios", nargs="*", default=None)

    p = sub.add_parser("artifacts", help="preview artifact scenarios on an image")
    p.add_argument("image")
    p.add_argument("--labels", default=None)
    p.add_argument("--artifacts", default="configs/artifacts.yaml")
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--out", default="runs/artifacts_preview")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("convert", help="complex SAR -> detected TIFF")
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--remap", default="db")
    p.add_argument("--bits", type=int, default=8, choices=[8, 16])
    p.add_argument("--looks", type=int, nargs=2, default=[1, 1], metavar=("ROW", "COL"))
    p.add_argument("--ground", action="store_true")
    p.add_argument("--pixel-spacing", default=None)
    p.add_argument("--transpose", action="store_true")

    p = sub.add_parser("export", help="export to onnx / engine (TensorRT)")
    p.add_argument("-w", "--weights", required=True)
    p.add_argument("--engine", default=None, choices=["ultralytics", "native", "mmrotate", "cfar"])
    p.add_argument("--format", default="engine", choices=["engine", "onnx", "openvino", "torchscript"])
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--half", action="store_true")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--data", default=None, help="dataset.yaml for INT8 calibration")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--device", default=0)
    p.add_argument("--workspace", type=float, default=None, help="TensorRT workspace GB")

    p = sub.add_parser("bench", help="compare engines")
    p.add_argument("-c", "--config", default="configs/bench.yaml")
    p.add_argument("--only", nargs="*", default=None, help="engine ids to run")
    p.add_argument("--no-train", action="store_true", help="skip engines without weights instead of training")
    p.add_argument("--fresh", action="store_true", help="new results folder instead of continuing an interrupted bench")

    sub.add_parser("licenses", help="licence table of the engines")

    args = ap.parse_args(argv)

    from .offline import apply_offline_env

    apply_offline_env()
    if getattr(args, "weights", None):
        from .engines import check_weights

        check_weights(args.weights)

    if args.cmd == "licenses":
        from .bench import licences_markdown

        print(licences_markdown())
        return

    if args.cmd == "bench":
        from .bench import run_bench

        run_bench(args.config, args.only, False if args.no_train else None, fresh=args.fresh)
        return

    if args.cmd == "download":
        from .datasets.sived import download

        download(args.dest)
        return

    if args.cmd == "convert":
        from .convert import convert

        convert(args.source, args.out, args.remap, args.bits, tuple(args.looks), args.ground, args.pixel_spacing, args.transpose)
        return

    if args.cmd == "export":
        from .engines import detect_engine, get_engine

        name = args.engine or detect_engine(args.weights)
        out = get_engine(name).export(args.weights, args.format, half=args.half, int8=args.int8, batch=args.batch,
                                      dynamic=args.dynamic, device=args.device, data=args.data, imgsz=args.imgsz,
                                      workspace=args.workspace)
        print(f"Exported ({name}): {out}\nNOTE: TensorRT engines are device-specific - build them on the Jetson itself.")
        return

    if args.cmd == "artifacts":
        import cv2
        import numpy as np
        import yaml

        from .artifacts import apply_scenario
        from .io import read_image, to_uint8
        from .labels import Objects, read_dota
        from .predict import draw

        acfg = yaml.safe_load(Path(args.artifacts).read_text())
        img = read_image(args.image)
        gt = read_dota(args.labels)[0] if args.labels else Objects()
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        panels = []
        for name in args.scenarios or list(acfg["scenarios"]):
            data, g2 = apply_scenario(img.data, gt, acfg["scenarios"][name] or [], seed=args.seed,
                                      db_range=acfg.get("display_db_range", 50.0), azimuth_axis=acfg.get("azimuth_axis", 1))
            vis = draw(to_uint8(data), Objects(), gt=g2)
            cv2.putText(vis, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imwrite(str(out / f"{Path(args.image).stem}_{name}.png"), vis)
            panels.append(vis)
        cols = 4
        while len(panels) % cols:
            panels.append(np.zeros_like(panels[0]))
        grid = np.vstack([np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)])
        cv2.imwrite(str(out / f"{Path(args.image).stem}_grid.png"), grid)
        print(f"Wrote previews to {out}")
        return

    from .config import load_config

    cfg = load_config(args.config, args.set)

    if args.cmd == "prepare":
        from .prepare import prepare

        prepare(cfg, args.out, args.clean, test_only=args.test_only)
    elif args.cmd == "train":
        from .engines import get_engine

        name = args.engine or cfg.get("engine", "ultralytics")
        data = args.data or str(Path(cfg["data"]["root"]) / "dataset.yaml")
        ov = dict(epochs=args.epochs, batch=args.batch, device=args.device, resume=args.resume,
                  init_from=args.init_from)
        if name == "ultralytics":
            ov.update(model=args.model)
        get_engine(name, cfg).train(cfg, data, **ov)
    elif args.cmd == "predict":
        from .io import list_images
        from .predict import run_predict

        ts = (args.target_spacing or [cfg["predict"].get("target_spacing")])[0]
        run_predict(_detector(args, cfg), list_images(args.source), Path(args.out), args.pixel_spacing, ts,
                    cfg.get("normalize"), not args.no_vis, args.ground)
    elif args.cmd == "eval":
        from .evaluate import run_eval, write_summary

        det = _detector(args, cfg)
        op_conf = cfg["predict"]["conf"]
        det.conf = args.conf if args.conf is not None else cfg["eval"].get("conf", 0.01)  # low conf for AP
        items = _test_items(args, cfg)
        rows = []
        for ts in args.target_spacing or [cfg["predict"].get("target_spacing")]:
            tag = f"spacing_{ts}" if ts else "native"
            r = run_eval(det, items, Path(args.out) / tag, ts, cfg["data"]["classes"], cfg["data"].get("class_map", {}),
                         cfg.get("normalize"), cfg["eval"]["iou_thr"], op_conf, tag=tag)
            c = next(iter(r["per_class"].values()))
            row = dict(target_spacing=ts, mAP50=r["mAP"], precision=c["precision"], recall=c["recall"], F1=c["F1"],
                       best_F1=c["best_F1"], best_F1_conf=c["best_F1_conf"] or 0.0)
            row.update({f"AP_{k}": v for k, v in r["per_source"].items()})
            rows.append(row)
        write_summary(rows, Path(args.out) / "eval_summary")
    elif args.cmd == "robustness":
        from .robustness import run_robustness

        det = _detector(args, cfg)
        op_conf = cfg["predict"]["conf"]
        det.conf = args.conf if args.conf is not None else cfg["eval"].get("conf", 0.01)
        ts = (args.target_spacing or [cfg["predict"].get("target_spacing")])[0]
        run_robustness(det, _test_items(args, cfg), Path(args.out), args.artifacts, ts, cfg["data"]["classes"],
                       cfg["data"].get("class_map", {}), cfg.get("normalize"), args.scenarios, op_conf=op_conf)


if __name__ == "__main__":
    main()
