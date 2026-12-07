#!/usr/bin/env bash
# Part 8: SFT with a chat template and loss masking (Qwen2.5-0.5B base and KileGPT).
# Usage: bash part08/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part08/sft.py "$@"
