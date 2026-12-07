#!/usr/bin/env bash
# Part 4: build KileGPT-124M, count parameters, check initial loss, overfit one batch.
# Usage: bash part04/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part04/gpt_shapes.py "$@"
