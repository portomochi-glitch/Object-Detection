#!/usr/bin/env bash
# End-to-end: download SIVED -> multi-scale tiles -> train -> eval sweep -> robustness -> TensorRT
set -euo pipefail
pip install -e ".[geo,complex,download,dev]"
sarvd download sived --dest data/raw
sarvd prepare --clean
sarvd train                                   # configs/default.yaml (yolo26s-obb, 150 epochs)
W=runs/obb/sived_ms/weights/best.pt
sarvd eval -w $W --target-spacing 0.1 0.15 0.25 0.35 0.5
sarvd robustness -w $W --target-spacing 0.25
sarvd export -w $W --format onnx --batch 8    # build the .engine on the Jetson itself
