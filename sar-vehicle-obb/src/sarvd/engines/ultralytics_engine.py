"""Ultralytics YOLO-OBB engine (YOLO26 / YOLO11 / YOLOv8 OBB; .pt / .onnx / .engine)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .base import Det, Engine, LicenseInfo, count_params, empty_det, file_mb


def precision_kwargs(fp16: bool = False, int8: bool = False) -> dict:
    """Ultralytics >= 8.4 replaced half/int8 with ``quantize``; support both."""
    if not (fp16 or int8):
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": "int8" if int8 else 16}
    return {"int8": True} if int8 else {"half": True}


class UltralyticsEngine(Engine):
    name = "ultralytics"
    license = LicenseInfo(
        code="AGPL-3.0 (Ultralytics) - Enterprise licence available",
        weights="AGPL-3.0 (official yolo*-obb.pt and anything fine-tuned from them)",
        deploy_note="Fine for private R&D / evaluation. Distributing it, or offering it over a network, "
                    "triggers AGPL source release of the whole project incl. weights; Ultralytics also states "
                    "internal business use needs an Enterprise licence.",
    )

    def load(self, weights, device=None, half: bool = False, batch: int = 16, imgsz: int = 512, **kw):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights, task="obb")
        self.device, self.half, self.imgsz, self.batch = device, half, imgsz, batch
        self.tile_iou = kw.get("tile_iou", 0.5)
        self.max_det = kw.get("max_det", 1000)
        # static-batch TensorRT/ONNX engines need exactly `batch` inputs -> pad
        self.fixed_batch = kw.get("fixed_batch", self.weights.endswith((".engine", ".onnx")))
        names = getattr(self.model, "names", None) or {}
        if names and not self.cfg.get("data"):
            self.class_names = [names[i] for i in sorted(names)]
        return self

    def predict(self, tiles, conf=0.25) -> list[Det]:
        imgs = [cv2.cvtColor(t, cv2.COLOR_GRAY2BGR) for t in tiles]
        n = len(imgs)
        if self.fixed_batch and n < self.batch:
            imgs += [np.zeros_like(imgs[0])] * (self.batch - n)
        res = self.model.predict(imgs, imgsz=self.imgsz, conf=conf, iou=self.tile_iou, device=self.device,
                                 verbose=False, max_det=self.max_det, batch=len(imgs),
                                 **precision_kwargs(fp16=self.half))
        out = []
        for r in res[:n]:
            if r.obb is None or len(r.obb) == 0:
                out.append(empty_det())
                continue
            out.append((r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2).astype(np.float32),
                        r.obb.conf.cpu().numpy().astype(np.float32), r.obb.cls.cpu().numpy().astype(np.int64)))
        return out

    def train(self, cfg, data_yaml, **overrides) -> Path:
        from ..train import train

        return train(cfg, data_yaml, **overrides)

    def export(self, weights, fmt="onnx", half=False, int8=False, batch=8, dynamic=False, device=0, data=None,
               imgsz=512, workspace=None, **kw) -> Path:
        from ultralytics import YOLO

        args = dict(format=fmt, imgsz=imgsz, batch=batch, dynamic=dynamic, device=device,
                    **precision_kwargs(fp16=half, int8=int8))
        if data:
            args["data"] = data
        if workspace:
            args["workspace"] = workspace
        return Path(YOLO(str(weights), task="obb").export(**args))

    def info(self) -> dict:
        d = {"file_MB": file_mb(self.weights)}
        m = getattr(self.model, "model", None)
        if hasattr(m, "parameters"):
            d["params_M"] = round(count_params(m) / 1e6, 2)
        return d
