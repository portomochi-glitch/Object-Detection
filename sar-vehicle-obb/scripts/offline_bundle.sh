#!/usr/bin/env bash
# Build an OFFLINE bundle on a machine WITH internet, then copy it to the offline machine.
# Run it on the same OS / CPU architecture / Python version as the target (for a Jetson: run it ON
# a Jetson, or on any aarch64 box with the same JetPack Python).
#
#   scripts/offline_bundle.sh [OUT=offline] [TORCH_INDEX=https://download.pytorch.org/whl/cu124]
#
# Produces:
#   OUT/wheels/        every Python dependency (+ torch from TORCH_INDEX, + compiled mmcv if BUILD_MMCV=1)
#   OUT/weights/       yolo26{n,s,m}-obb.pt (AGPL-3.0) + yolo26n.pt (Ultralytics AMP self-check)
#   OUT/torch/hub/checkpoints/  torchvision ResNet18/34/50 ImageNet weights (BSD-3) for the native engine
#   OUT/data/SIVED.zip
#   + the repo's own trained models in weights/ (Git LFS) are pulled, see weights/README.md
# Offline machine:
#   pip install --no-index --find-links OUT/wheels -e ".[all,native,bench]"   (+ ".[mmrotate]" if built)
#   export SARVD_OFFLINE=1 SARVD_BUNDLE=$PWD/OUT
#   sarvd download sived --dest data/raw   # uses OUT/data/SIVED.zip if you copy it to data/raw/SIVED.zip
set -euo pipefail
OUT=${1:-offline}
TORCH_INDEX=${2:-https://download.pytorch.org/whl/cu124}
mkdir -p "$OUT"/{wheels,weights,torch/hub/checkpoints,data}

echo "== python wheels"
pip download -d "$OUT/wheels" --index-url "$TORCH_INDEX" torch torchvision
pip download -d "$OUT/wheels" numpy opencv-python-headless shapely scipy pyyaml tifffile tqdm \
    "ultralytics>=8.3.200" rasterio pyshp sarpy gdown pytest onnx onnxslim onnxruntime matplotlib \
    setuptools wheel ninja
if [ "${BUILD_MMCV:-0}" = "1" ]; then
  echo "== MMRotate stack (Apache-2.0); mmcv is compiled here"
  pip download -d "$OUT/wheels" onedl-mmengine onedl-mmdetection onedl-mmrotate terminaltables faster_coco_eval imaug
  bash scripts/build_mmcv.sh "$OUT/wheels"
fi

echo "== detector weights"
for m in yolo26n-obb yolo26s-obb yolo26m-obb yolo26n; do
  curl -fL -o "$OUT/weights/$m.pt" "https://github.com/ultralytics/assets/releases/download/v8.4.0/$m.pt" || \
    echo "WARN: could not fetch $m.pt"
done
TORCH_HOME="$PWD/$OUT/torch" python - <<'PY'
import torchvision
for n in ("resnet18", "resnet34", "resnet50"):
    torchvision.models.get_model_weights(n).DEFAULT.get_state_dict(progress=True)
print("torchvision weights cached")
PY
# Optional: MMRotate DOTA-pretrained RTMDet-R checkpoints (Apache-2.0): download from the
# rotated_rtmdet model-zoo table in the MMRotate repo into $OUT/weights/ and set mmrotate.load_from.

echo "== trained sarvd models (weights/, Git LFS)"
if git lfs version >/dev/null 2>&1; then
  git lfs pull || echo "WARN: 'git lfs pull' failed - weights/*.pt may still be LFS pointer files"
else
  echo "WARN: git-lfs not installed - install it and run 'git lfs pull' to get weights/*.pt"
fi
for f in weights/*.pt weights/*.onnx; do
  [ -f "$f" ] || continue
  if head -c 40 "$f" | grep -q "git-lfs"; then echo "WARN: $f is still an LFS pointer"; else echo "ok  $f"; fi
done

echo "== data"
curl -fL -o "$OUT/data/SIVED.zip" https://media.githubusercontent.com/media/CAESAR-Radi/SIVED/main/SIVED.zip || \
  echo "WARN: fetch SIVED manually (see docs/datasets.md)"
du -sh "$OUT"
echo "Done. Copy '$OUT' and this repo to the offline machine."
