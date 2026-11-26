"""Training wrapper around Ultralytics YOLO-OBB with SAR augmentation and optional FM backbone."""
from __future__ import annotations

from pathlib import Path

from .augment import set_env_config


def train(cfg: dict, data_yaml: str | Path | None = None, **overrides) -> Path:
    from ultralytics import YOLO

    from .augment import SarOBBTrainer

    tcfg = dict(cfg["train"])
    tcfg.update({k: v for k, v in overrides.items() if v is not None})
    data_yaml = str(data_yaml or Path(cfg["data"]["root"]) / "dataset.yaml")
    hyp = dict(tcfg.pop("hyp", {}) or {})
    set_env_config(cfg.get("sar_aug"))

    fm = cfg.get("backbone") or {}
    model_name = tcfg.pop("model")
    extra = {}
    if fm.get("factory"):
        from .models.fm_backbone import build_model_yaml

        run_dir = Path(tcfg.get("project", "runs/obb")) / tcfg.get("name", "train")
        yaml_path = build_model_yaml(fm, run_dir.parent / f"{run_dir.name}_fm_model.yaml",
                                     nc=len(cfg["data"]["classes"]), scale=fm.get("neck_scale", "s"))
        print(f"Custom FM backbone -> {yaml_path}")
        model = YOLO(str(yaml_path), task="obb")
        extra["pretrained"] = False
        if fm.get("freeze", False):
            extra["freeze"] = [0]  # layer 0 == the foundation model
    else:
        model = YOLO(model_name, task="obb")

    args = dict(data=data_yaml, imgsz=cfg["tiling"]["tile"], **tcfg, **hyp, **extra)
    model.train(trainer=SarOBBTrainer, **args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return best
