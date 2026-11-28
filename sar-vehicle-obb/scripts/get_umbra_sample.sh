#!/usr/bin/env bash
# Browse / fetch Umbra open SAR (CC BY 4.0). Requires AWS CLI; no account needed.
#   ./scripts/get_umbra_sample.sh                 # list top-level
#   ./scripts/get_umbra_sample.sh <s3-prefix>     # download a task folder (SICD .ntf + GEC .tif + json)
set -euo pipefail
B=s3://umbra-open-data-catalog
if [ $# -eq 0 ]; then aws s3 ls --no-sign-request $B/; exit; fi
aws s3 sync --no-sign-request "$B/$1" "data/umbra/$1" --exclude "*" --include "*.ntf" --include "*.json" --include "*GEC*.tif"
echo "Convert: sarvd convert data/umbra/$1/<file>.ntf data/umbra/scene_db.tif --remap db --ground"
