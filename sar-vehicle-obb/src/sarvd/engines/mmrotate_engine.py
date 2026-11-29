"""MMRotate engine (Apache-2.0): Rotated RTMDet (RTMDet-R) via the maintained ``onedl-mmrotate`` fork.

Install (separate venv recommended; mmcv compiles C++/CUDA ops):
    pip install onedl-mmengine onedl-mmcv onedl-mmdetection onedl-mmrotate
On PyTorch >= 2.10 the onedl-mmcv sdist needs ``-std=c++17`` -> ``-std=c++20`` in setup.py
(see docs/frameworks.md); on Jetson build mmcv from source against the JetPack torch.

The prepared YOLO-OBB tiles (shared by all engines) are mirrored to DOTA layout
(``<root>/mmrotate/{train,val}/{images,annfiles}``) so data is identical across engines.
The RTMDet-R config is generated in code. ``mmrotate.pretrained``: ``dota`` fine-tunes the official
DOTA-trained Rotated RTMDet (Apache-2.0, downloaded once, or a local path), ``imagenet`` starts the
CSPNeXt backbone from ImageNet, ``null`` trains from scratch (offline). ``mmrotate.aug``: ``strong``
adds cached mosaic, scale jitter, small rotations and crops (official RTMDet-R recipe, adapted to
SAR) and switches back to the plain pipeline for the last ``close_mosaic`` epochs.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from ..geometry import xywhr_to_poly
from .base import Det, Engine, LicenseInfo, count_params, empty_det, file_mb

PRETRAINED = {  # official OpenMMLab checkpoints (Apache-2.0)
    "dota": {"s": "https://download.openmmlab.com/mmrotate/v1.0/rotated_rtmdet/rotated_rtmdet_s-3x-dota/"
                  "rotated_rtmdet_s-3x-dota-11f6ccf5.pth",
             "tiny": "https://download.openmmlab.com/mmrotate/v1.0/rotated_rtmdet/rotated_rtmdet_tiny-3x-dota/"
                     "rotated_rtmdet_tiny-3x-dota-9d821076.pth"},
    "imagenet": {"s": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/"
                      "cspnext-s_imagenet_600e.pth",
                 "tiny": "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/"
                         "cspnext-tiny_imagenet_600e.pth"},
}
IMAGENET_NORM = dict(mean=[103.53, 116.28, 123.675], std=[57.375, 57.12, 58.395])

RTMDET_SIZES = {  # deepen, widen, neck channels
    "tiny": (0.167, 0.375, [96, 192, 384], 96),
    "s": (0.33, 0.5, [128, 256, 512], 128),
    "m": (0.67, 0.75, [192, 384, 768], 192),
    "l": (1.0, 1.0, [256, 512, 1024], 256),
}


def _register_sar_transform():
    from mmcv.transforms import BaseTransform
    from mmrotate.registry import TRANSFORMS

    if "SarPhotometricMM" in TRANSFORMS.module_dict:
        return

    @TRANSFORMS.register_module()
    class SarPhotometricMM(BaseTransform):  # noqa: D401 - registry class
        def __init__(self, cfg: dict | None = None):
            from ..augment import SarPhotometric

            self.aug = SarPhotometric(cfg)

        def transform(self, results):
            img = results["img"]
            g = self.aug.apply_gray(img[..., 0] if img.ndim == 3 else img)
            results["img"] = np.repeat(g[..., None], 3, 2) if img.ndim == 3 else g
            return results


def yolo_tiles_to_dota(data_yaml: str | Path, out: str | Path | None = None) -> Path:
    """Mirror prepared YOLO-OBB tiles into DOTA layout for MMRotate (symlinked images)."""
    import yaml

    d = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(d["path"])
    names = d["names"] if isinstance(d["names"], dict) else dict(enumerate(d["names"]))
    out = Path(out or root / "mmrotate")
    for split in ("train", "val"):
        idir, odir = root / d[split], out / split
        ldir = root / "labels" / Path(d[split]).name
        (odir / "images").mkdir(parents=True, exist_ok=True)
        (odir / "annfiles").mkdir(parents=True, exist_ok=True)
        for img in idir.glob("*.png"):
            link = odir / "images" / img.name
            if not link.exists():
                try:
                    os.symlink(img.resolve(), link)
                except OSError:
                    shutil.copy2(img, link)
            h = w = None  # read lazily, only when the tile has labels
            lines = []
            lf = ldir / f"{img.stem}.txt"
            if lf.exists():
                for line in lf.read_text().splitlines():
                    v = line.split()
                    if len(v) >= 9:
                        if w is None:
                            import cv2

                            h, w = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE).shape[:2]
                        q = np.array(v[1:9], np.float64).reshape(4, 2) * [w, h]
                        sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
                        if min(sides[0], sides[1]) < MIN_BOX_PX:  # slivers from tile clipping -> NaN in rotated IoU
                            continue
                        lines.append(" ".join(f"{x:.1f}" for x in q.ravel()) + f" {names[int(v[0])]} 0")
            (odir / "annfiles" / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return out


def build_config(cfg: dict, dota_root: Path, classes: list[str], work_dir: Path, mcfg: dict):
    from mmengine.config import Config

    size = mcfg.get("size", "s")
    dep, wid, chans, neck = RTMDET_SIZES[size]
    tile = cfg["tiling"]["tile"]
    norm = dict(type="BN")
    sar_aug = cfg.get("sar_aug") or {}
    load = [dict(type="mmdet.LoadImageFromFile"),
            dict(type="mmdet.LoadAnnotations", with_bbox=True, box_type="qbox"),
            dict(type="ConvertBoxType", box_type_mapping=dict(gt_bboxes="rbox"))]
    flip = dict(type="mmdet.RandomFlip", prob=0.75, direction=["horizontal", "vertical", "diagonal"])
    tail = ([dict(type="SarPhotometricMM", cfg=sar_aug)] if sar_aug.get("enabled", True) and mcfg.get("sar_aug", True)
            else []) + [dict(type="mmdet.Pad", size=(tile, tile), pad_val=dict(img=(0, 0, 0))),
                        dict(type="mmdet.PackDetInputs")]
    basic_pipeline = load + [dict(type="mmdet.Resize", scale=(tile, tile), keep_ratio=True), flip] + tail
    strong = str(mcfg.get("aug", "basic")).lower() == "strong"
    if strong:  # official RTMDet-R "aug" recipe, SAR-adapted: no colour jitter / mixup, small rotations
        s_lo, s_hi = mcfg.get("scale_range", [0.75, 1.25])
        train_pipeline = load + [
            dict(type="mmdet.CachedMosaic", img_scale=(tile, tile), pad_val=0.0, max_cached_images=20, random_pop=False),
            dict(type="mmdet.RandomResize", resize_type="mmdet.Resize", scale=(2 * tile, 2 * tile),
                 ratio_range=(float(s_lo), float(s_hi)), keep_ratio=True),
            dict(type="RandomRotate", prob=0.5, angle_range=int(mcfg.get("rotate_deg", 10))),
            dict(type="mmdet.RandomCrop", crop_size=(tile, tile)),
            dict(type="mmdet.FilterAnnotations", min_gt_bbox_wh=(MIN_BOX_PX, MIN_BOX_PX), keep_empty=False),
            flip] + tail
    else:
        train_pipeline = basic_pipeline
    val_pipeline = [
        dict(type="mmdet.LoadImageFromFile"),
        dict(type="mmdet.Resize", scale=(tile, tile), keep_ratio=True),
        dict(type="mmdet.LoadAnnotations", with_bbox=True, box_type="qbox"),
        dict(type="ConvertBoxType", box_type_mapping=dict(gt_bboxes="rbox")),
        dict(type="mmdet.Pad", size=(tile, tile), pad_val=dict(img=(0, 0, 0))),
        dict(type="mmdet.PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
    ]
    test_pipeline = [dict(type="mmdet.LoadImageFromFile"),
                     dict(type="mmdet.Resize", scale=(tile, tile), keep_ratio=True),
                     dict(type="mmdet.Pad", size=(tile, tile), pad_val=dict(img=(0, 0, 0))),
                     dict(type="mmdet.PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))]
    metainfo = dict(classes=tuple(classes))

    def ds(split, pipeline, test_mode=False):
        return dict(type="DOTADataset", data_root=str(dota_root), ann_file=f"{split}/annfiles/",
                    data_prefix=dict(img_path=f"{split}/images/"), img_suffix="png", metainfo=metainfo,
                    filter_cfg=dict(filter_empty_gt=not test_mode), pipeline=pipeline, test_mode=test_mode)

    bs, workers = int(mcfg.get("batch", 8)), int(mcfg.get("workers", 4))
    epochs = int(mcfg.get("epochs", 72))
    lr = float(mcfg.get("lr") or 0.004 * bs / 32)
    n_train = sum(1 for f in (dota_root / "train" / "annfiles").glob("*.txt") if f.stat().st_size > 0)
    warmup = int(min(500, max(10, epochs * max(1, n_train // bs) // 10)))  # <= 10 % of training
    pre = mcfg.get("pretrained")
    pre_url = PRETRAINED.get(str(pre).lower(), {}).get(size, pre) if pre else None
    load_from = mcfg.get("load_from") or (pre_url if str(pre).lower() not in ("imagenet",) else None)
    backbone_init = (dict(type="Pretrained", prefix="backbone.", checkpoint=pre_url)
                     if pre and str(pre).lower() == "imagenet" else None)
    norm_cfg = IMAGENET_NORM if (pre or mcfg.get("load_from")) else dict(mean=[127.5] * 3, std=[64.0] * 3)
    hooks = _invalid_loss_hook() + (_ema_hook() if mcfg.get("ema", True) else [])
    if strong:
        close = int(mcfg.get("close_mosaic", 15))
        hooks.append(dict(type="mmdet.PipelineSwitchHook", switch_epoch=max(1, epochs - close),
                          switch_pipeline=basic_pipeline))
    c = dict(
        default_scope="mmrotate",
        model=dict(
            type="mmdet.RTMDet",
            data_preprocessor=dict(type="mmdet.DetDataPreprocessor", **norm_cfg,
                                   bgr_to_rgb=False, boxtype2tensor=False, batch_augments=None),
            backbone=dict(type="mmdet.CSPNeXt", arch="P5", expand_ratio=0.5, deepen_factor=dep, widen_factor=wid,
                          channel_attention=True, norm_cfg=norm, act_cfg=dict(type="SiLU"),
                          **({"init_cfg": backbone_init} if backbone_init else {})),
            neck=dict(type="mmdet.CSPNeXtPAFPN", in_channels=chans, out_channels=neck, num_csp_blocks=max(1, round(3 * dep)),
                      expand_ratio=0.5, norm_cfg=norm, act_cfg=dict(type="SiLU")),
            bbox_head=dict(type="RotatedRTMDetSepBNHead", num_classes=len(classes), in_channels=neck, stacked_convs=2,
                           feat_channels=neck, angle_version="le90",
                           anchor_generator=dict(type="mmdet.MlvlPointGenerator", offset=0, strides=[8, 16, 32]),
                           bbox_coder=dict(type="DistanceAnglePointCoder", angle_version="le90"),
                           loss_cls=dict(type="mmdet.QualityFocalLoss", use_sigmoid=True, beta=2.0, loss_weight=1.0),
                           # RotatedIoULoss needs CUDA ops; on CPU fall back to the pure-PyTorch KLD loss
                           loss_bbox=dict(type="RotatedIoULoss", mode="linear", loss_weight=2.0) if _cuda()
                           else dict(type="GDLoss", loss_type="kld", fun="log1p", tau=1.0, loss_weight=2.0),
                           with_objectness=False,
                           # KLD (CPU fallback) needs positive sizes from the start -> exp regression
                           exp_on_reg=size != "tiny" or not _cuda(), share_conv=True, pred_kernel_size=1,
                           use_hbbox_loss=False, scale_angle=False, loss_angle=None, norm_cfg=norm,
                           act_cfg=dict(type="SiLU")),
            train_cfg=dict(assigner=dict(type="mmdet.DynamicSoftLabelAssigner",
                                         iou_calculator=dict(type="RBboxOverlaps2D"), topk=13),
                           allowed_border=-1, pos_weight=-1, debug=False),
            test_cfg=dict(nms_pre=2000, min_bbox_size=0, score_thr=0.01, nms=dict(type="nms_rotated", iou_threshold=0.1),
                          max_per_img=1000)),
        train_dataloader=dict(batch_size=bs, num_workers=workers, persistent_workers=workers > 0,
                              sampler=dict(type="DefaultSampler", shuffle=True), batch_sampler=None,
                              dataset=ds("train", train_pipeline)),
        val_dataloader=dict(batch_size=1, num_workers=min(2, workers), persistent_workers=False, drop_last=False,
                            sampler=dict(type="DefaultSampler", shuffle=False), dataset=ds("val", val_pipeline, True)),
        test_dataloader=None,
        val_evaluator=dict(type="DOTAMetric", metric="mAP"),
        test_evaluator=None,
        train_cfg=dict(type="EpochBasedTrainLoop", max_epochs=epochs, val_interval=int(mcfg.get("val_every", 6))),
        val_cfg=dict(type="ValLoop"),
        test_cfg=None,
        # fp32 by default: RotatedIoULoss in fp16 + no clipping drove every earlier run to NaN (epoch 14-41)
        optim_wrapper=dict(type="AmpOptimWrapper" if mcfg.get("amp", False) and _cuda() else "OptimWrapper",
                           optimizer=dict(type="AdamW", lr=lr, weight_decay=0.05),
                           clip_grad=dict(max_norm=float(mcfg.get("clip_grad", 35.0)), norm_type=2),
                           paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True)),
        param_scheduler=[dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0, end=warmup),
                         dict(type="CosineAnnealingLR", eta_min=lr * 0.05, begin=epochs // 2, end=epochs,
                              T_max=epochs - epochs // 2, by_epoch=True, convert_to_iter_based=True)],
        default_hooks=dict(timer=dict(type="IterTimerHook"), logger=dict(type="LoggerHook", interval=50),
                           param_scheduler=dict(type="ParamSchedulerHook"),
                           # every epoch -> a cut session loses at most one epoch on resume
                           checkpoint=dict(type="CheckpointHook", interval=int(mcfg.get("ckpt_every", 1)),
                                           max_keep_ckpts=2, save_last=True, save_best="dota/mAP", rule="greater"),
                           sampler_seed=dict(type="DistSamplerSeedHook"), visualization=dict(type="mmdet.DetVisualizationHook")),
        custom_hooks=hooks,
        env_cfg=dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                     dist_cfg=dict(backend="nccl")),
        vis_backends=[dict(type="LocalVisBackend")],
        visualizer=dict(type="RotLocalVisualizer", vis_backends=[dict(type="LocalVisBackend")], name="visualizer"),
        log_processor=dict(type="LogProcessor", window_size=50, by_epoch=True),
        log_level="INFO", load_from=load_from, resume=False, work_dir=str(work_dir),
        test_pipeline_sarvd=test_pipeline,
    )
    return Config(c)


MIN_BOX_PX = 2.0


def _invalid_loss_hook() -> list[dict]:
    """Stop training with an error as soon as the loss is NaN / inf (instead of training on for hours)."""
    try:
        from mmdet.engine.hooks import CheckInvalidLossHook  # noqa: F401
    except ImportError:
        return []
    return [dict(type="mmdet.CheckInvalidLossHook", interval=50)]


def _ema_hook() -> list[dict]:
    """Exponential moving average of the weights (official RTMDet recipe). Validation, best-checkpoint
    selection and the saved weights use the EMA model, which removes the epoch-to-epoch swings of the raw
    weights under strong augmentation (seen as val mAP 0.79 -> 0.35 -> 0.79 without it)."""
    try:
        from mmdet.models.layers import ExpMomentumEMA  # noqa: F401
        from mmengine.hooks import EMAHook  # noqa: F401
    except ImportError:
        return []
    return [dict(type="EMAHook", ema_type="mmdet.ExpMomentumEMA", momentum=0.0002, update_buffers=True,
                 priority=49)]


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        return False


class MMRotateEngine(Engine):
    name = "mmrotate"
    license = LicenseInfo(
        code="Apache-2.0 (MMRotate/MMDetection/MMCV/MMEngine, onedl fork)",
        weights="Apache-2.0 model zoo (if you fine-tune from it) or none",
        deploy_note="Permissive: keep the licence/NOTICE files when redistributing. MMDeploy (Apache-2.0) for TensorRT.",
    )

    def load(self, weights, device=None, **kw):
        from mmdet.apis import init_detector
        from mmrotate.utils import register_all_modules

        register_all_modules()
        _register_sar_transform()
        self.weights = str(weights)
        cfg_path = Path(self.weights).with_suffix(".py")
        if not cfg_path.exists():
            cands = sorted(Path(self.weights).parent.glob("*.py"))
            if not cands:
                raise FileNotFoundError(f"MMRotate config (.py) not found next to {weights}")
            cfg_path = cands[0]
        dev = device if device not in (None, "") else ("cuda:0" if _cuda() else "cpu")
        dev = f"cuda:{dev}" if str(dev).isdigit() else dev
        from mmengine.config import Config

        conf = Config.fromfile(str(cfg_path))
        if conf.get("test_dataloader") is None:  # init_detector reads dataset meta from here
            conf.test_dataloader = dict(dataset=dict(conf.val_dataloader.dataset, pipeline=conf.test_pipeline_sarvd))
        self.model = init_detector(conf, self.weights, device=dev)
        self.class_names = list(self.model.dataset_meta.get("classes", self.class_names))
        return self

    def predict(self, tiles, conf=0.25) -> list[Det]:
        import torch
        from mmdet.apis import inference_detector
        from mmengine.dataset import Compose

        if not hasattr(self, "_pipe"):
            pipe = [dict(type="mmdet.LoadImageFromNDArray")] + list(self.model.cfg.test_pipeline_sarvd[1:])
            self._pipe = Compose(pipe)
        imgs = [np.repeat(t[..., None], 3, 2) for t in tiles]
        with torch.no_grad():
            res = inference_detector(self.model, imgs, test_pipeline=self._pipe)
        out = []
        for r in res:
            inst = r.pred_instances
            b = inst.bboxes
            b = (b.tensor if hasattr(b, "tensor") else b).cpu().numpy()
            s = inst.scores.cpu().numpy()
            k = s >= conf
            if not k.any():
                out.append(empty_det())
                continue
            out.append((xywhr_to_poly(b[k]), s[k].astype(np.float32), inst.labels.cpu().numpy()[k].astype(np.int64)))
        return out

    def train(self, cfg, data_yaml, resume: str | bool | None = "auto", init_from: str | None = None,
              **overrides) -> Path:
        """``resume``: auto | force | fresh (see sarvd.resume); ``init_from``: warm-start a new run
        (any MMRotate/MMDet checkpoint, e.g. DOTA-pretrained RTMDet-R)."""
        import yaml
        from mmengine.runner import Runner
        from mmrotate.utils import register_all_modules

        from ..resume import archive_run, check_mode

        mode = check_mode("force" if resume is True else resume)
        register_all_modules()
        _register_sar_transform()
        mcfg = dict(cfg.get("mmrotate", {}))
        mcfg.update({k: v for k, v in overrides.items() if v is not None})
        d = yaml.safe_load(Path(data_yaml).read_text())
        classes = [d["names"][k] for k in sorted(d["names"])] if isinstance(d["names"], dict) else list(d["names"])
        work = Path(mcfg.get("project", "runs/mmrotate")) / mcfg.get("name", f"rtmdet_r_{mcfg.get('size', 's')}")
        dst = work / "weights" / "best.pth"
        last_ptr = work / "last_checkpoint"
        can_resume = last_ptr.exists() and Path(last_ptr.read_text().strip()).exists()
        finished = (work / "FINISHED").exists()
        if mode != "fresh" and not init_from:
            if finished and dst.exists():
                print(f"[resume] {work.name} already finished -> {dst}\n"
                      "         use --resume fresh to retrain, or --init-from to continue in a new run")
                return dst
            if mode == "force" and not can_resume:
                raise FileNotFoundError(f"--resume force: no checkpoint to resume in {work}")
        else:
            can_resume = False
        if not can_resume and work.exists():
            archive_run(work)

        dota_root = yolo_tiles_to_dota(data_yaml)
        if init_from:
            mcfg["load_from"] = init_from
        conf = build_config(cfg, dota_root, classes, work, mcfg)
        if can_resume:
            conf.resume, conf.load_from = True, None  # mmengine picks up work_dir/last_checkpoint
            print(f"[resume] continuing {work.name} from {Path(last_ptr.read_text().strip()).name}")
        if not _cuda():
            conf.optim_wrapper.type = "OptimWrapper"
        runner = Runner.from_cfg(conf)
        runner.train()
        best = sorted(work.glob("best_*.pth")) or sorted(work.glob("epoch_*.pth"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best[-1], dst)
        conf.dump(str(dst.with_suffix(".py")))
        (work / "FINISHED").write_text(best[-1].name)
        print(f"[mmrotate] best -> {dst}")
        return dst

    def export(self, weights, fmt="onnx", **kw) -> Path:
        raise NotImplementedError(
            "Use MMDeploy (Apache-2.0): python mmdeploy/tools/deploy.py "
            "configs/mmrotate/rotated-detection_tensorrt-fp16_static-512x512.py <best.py> <best.pth> <img> "
            "--work-dir out --device cuda  (run on the Jetson for TensorRT)")

    def info(self) -> dict:
        return {"file_MB": file_mb(self.weights), "params_M": round(count_params(self.model) / 1e6, 2)}
