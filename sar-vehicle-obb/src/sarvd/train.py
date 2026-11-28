"""Training wrapper around Ultralytics YOLO-OBB with SAR augmentation, optional FM backbone,
and automatic resume (see sarvd.resume)."""
from __future__ import annotations

from pathlib import Path

from .augment import set_env_config
from .resume import archive_run, check_mode, ultralytics_resumable


def train(cfg: dict, data_yaml: str | Path | None = None, resume: str | bool | None = "auto",
          init_from: str | None = None, **overrides) -> Path:
    from ultralytics import YOLO

    from .augment import SarOBBTrainer

    mode = check_mode("force" if resume is True else resume)
    tcfg = dict(cfg["train"])
    tcfg.update({k: v for k, v in overrides.items() if v is not None})
    tcfg.pop("resume", None)
    data_yaml = str(data_yaml or Path(cfg["data"]["root"]) / "dataset.yaml")
    hyp = dict(tcfg.pop("hyp", {}) or {})
    set_env_config(cfg.get("sar_aug"))
    project = Path(tcfg.get("project", "runs/obb")).resolve()
    tcfg["project"] = str(project)
    run_dir = project / tcfg.get("name", "train")
    best = run_dir / "weights" / "best.pt"

    fm = cfg.get("backbone") or {}
    if fm.get("factory"):
        from .models.fm_backbone import register

        register(fm, "SARFM")  # resumed FM checkpoints need the class registered

    # ---------------------------------------------------------------- resume / skip
    if mode != "fresh" and not init_from:
        state = ultralytics_resumable(run_dir)
        if state:
            ck, done, total = state
            print(f"[resume] continuing {run_dir.name} from {ck.name}: {done}/{total} epochs done")
            model = YOLO(str(ck), task="obb")
            keep = {k: tcfg[k] for k in ("batch", "device", "workers", "patience", "save_period") if k in tcfg}
            model.train(trainer=SarOBBTrainer, resume=True, data=data_yaml, **keep)
            return Path(model.trainer.save_dir) / "weights" / "best.pt"
        if mode == "force":
            raise FileNotFoundError(f"--resume force: no unfinished checkpoint in {run_dir / 'weights'}")
        if best.exists():
            print(f"[resume] {run_dir.name} already finished -> {best}\n"
                  "         use --resume fresh to retrain, or --init-from to continue training in a new run")
            return best
    if run_dir.exists():
        archive_run(run_dir)

    # ---------------------------------------------------------------- new run
    model_name = init_from or tcfg.pop("model")
    tcfg.pop("model", None)
    extra = {"exist_ok": True}
    if fm.get("factory") and not init_from:
        from .models.fm_backbone import build_model_yaml

        yaml_path = build_model_yaml(fm, project / f"{run_dir.name}_fm_model.yaml",
                                     nc=len(cfg["data"]["classes"]), scale=fm.get("neck_scale", "s"))
        print(f"Custom FM backbone -> {yaml_path}")
        model = YOLO(str(yaml_path), task="obb")
        extra["pretrained"] = False
    else:
        if init_from:
            print(f"[init] new run {run_dir.name} warm-started from {init_from}")
        model = YOLO(model_name, task="obb")
    if fm.get("factory") and fm.get("freeze", False):
        extra["freeze"] = [0]  # layer 0 == the foundation model

    args = dict(data=data_yaml, imgsz=cfg["tiling"]["tile"], **tcfg, **hyp, **extra)
    model.train(trainer=SarOBBTrainer, **args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return best
