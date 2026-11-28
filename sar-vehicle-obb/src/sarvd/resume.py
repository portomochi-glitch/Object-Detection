"""Resume / continue helpers shared by all engines.

Resume modes (``sarvd train --resume {auto,force,fresh}``, default ``auto``):
  auto   unfinished checkpoint in the run folder -> continue from its last saved epoch;
         finished run -> do nothing, return its best weights (safe to re-run a Colab cell);
         no run yet -> start training
  force  must continue an unfinished run; error if there is none
  fresh  archive any existing run folder to ``<name>_old_<timestamp>`` and start from scratch

Separately, ``--init-from <weights>`` starts a NEW run warm-started from earlier weights (e.g. to
train longer with a new schedule, fine-tune on new data, or carry on after a finished run).
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path

MODES = ("auto", "force", "fresh")


def archive_run(run_dir: str | Path) -> Path | None:
    """Move an existing run folder aside so a new run can use the same name."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    dst = run_dir.with_name(f"{run_dir.name}_old_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    shutil.move(str(run_dir), dst)
    print(f"[resume] archived previous run -> {dst}")
    return dst


def atomic_save(obj, path: str | Path) -> None:
    """torch.save via a temp file + rename, so a session cut mid-write never corrupts the checkpoint."""
    import torch

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def check_mode(mode: str | None) -> str:
    mode = (mode or "auto").lower()
    if mode in ("true", "yes", "1"):
        mode = "force"
    if mode not in MODES:
        raise ValueError(f"resume mode must be one of {MODES}, got {mode!r}")
    return mode


def ultralytics_resumable(run_dir: str | Path) -> tuple[Path, int, int] | None:
    """Return (checkpoint, epochs_done, epochs_total) for an unfinished Ultralytics run."""
    import torch

    wdir = Path(run_dir) / "weights"
    for name in ("last.pt", "best.pt"):  # best.pt also carries optimizer state while training
        ck_path = wdir / name
        if not ck_path.exists():
            continue
        try:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001 - truncated file after a hard stop
            print(f"[resume] {ck_path} unreadable ({e}); trying the next checkpoint")
            continue
        epoch = ck.get("epoch", -1)
        if epoch is not None and epoch >= 0 and ck.get("optimizer") is not None:
            total = int((ck.get("train_args") or {}).get("epochs", 0))
            return ck_path, int(epoch) + 1, total
        return None  # finished (optimizer stripped, epoch = -1)
    return None
