#!/usr/bin/env bash
# Part 9: answer parser tests, reward function, eval of base / SFT / Instruct, pass@k.
# Usage: bash part09/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part09/rewards.py "$@"
