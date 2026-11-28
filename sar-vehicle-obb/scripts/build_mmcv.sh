#!/usr/bin/env bash
# Build onedl-mmcv (needed by MMRotate) from source with its C++/CUDA ops.
# PyTorch >= 2.10 headers require C++20 but mmcv's setup.py pins c++14/17 -> patch it.
#   scripts/build_mmcv.sh [WHEEL_OUT_DIR]      (MAX_JOBS=1 if the compiler runs out of RAM)
set -euo pipefail
OUT=${1:-dist}
TMP=$(mktemp -d)
pip download --no-deps --no-binary :all: -d "$TMP" onedl-mmcv
tar xzf "$TMP"/onedl_mmcv-*.tar.gz -C "$TMP"
SRC=$(ls -d "$TMP"/onedl_mmcv-*/)
python - "$SRC/setup.py" <<'PY'
import re, sys, torch
p = sys.argv[1]
s = open(p).read()
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
if (major, minor) >= (2, 10):
    s = re.sub(r"c\+\+1[47]", "c++20", s)
    open(p, "w").write(s)
    print("patched mmcv setup.py for C++20")
PY
export MMCV_WITH_OPS=1 MAX_JOBS=${MAX_JOBS:-2}
# FORCE_CUDA=1 on GPU machines / Jetson (needs nvcc); CPU-only build otherwise
pip wheel --no-build-isolation --no-deps -w "$OUT" "$SRC"
echo "mmcv wheel -> $OUT"
