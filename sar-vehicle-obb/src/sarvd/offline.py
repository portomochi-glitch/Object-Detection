"""Offline mode: ``export SARVD_OFFLINE=1`` (or put ``offline: true`` in your shell profile).

Makes every library fail fast instead of trying the network, and points caches at the
local bundle created by ``scripts/offline_bundle.sh``:
  * Ultralytics: YOLO_OFFLINE=1 (no update checks, AMP check / font downloads skipped)
  * Hugging Face: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1
  * torchvision / torch.hub: TORCH_HOME=<bundle>/torch  (put resnet*.pth there)
All weights must then be given as local paths (configs already do this).
"""
from __future__ import annotations

import os
from pathlib import Path


def apply_offline_env() -> bool:
    if os.environ.get("SARVD_OFFLINE", "0").lower() not in ("1", "true", "yes"):
        return False
    bundle = Path(os.environ.get("SARVD_BUNDLE", "offline")).resolve()
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(bundle / "torch"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(bundle / "ultralytics_cfg"))
    return True
