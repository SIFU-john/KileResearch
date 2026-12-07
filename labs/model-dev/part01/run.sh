#!/usr/bin/env bash
# Part 1: Qwen2.5-0.5B base vs Instruct on the same prompts.
# Usage: bash part01/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part01/base_vs_instruct.py "$@"
