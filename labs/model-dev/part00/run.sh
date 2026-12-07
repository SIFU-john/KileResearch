#!/usr/bin/env bash
# Part 0: GPU check (versions, matmul TFLOPS) and the /workspace persistence check.
# Usage: bash part00/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part00/gpu_check.py "$@"
