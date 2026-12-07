#!/usr/bin/env bash
# Part 3: train a 32k BPE tokenizer, compare with GPT-2, write token shards.
# Usage: bash part03/run.sh [--smoke] [extra flags]   (run from labs/model-dev, or anywhere)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="${KILE_WS:-/workspace}/kile_config.env"
[ -f "$CFG" ] && source "$CFG"
export HF_HOME="${HF_HOME:-${KILE_WS:-/workspace}/hf}"   # model/dataset cache on the volume
"${PYTHON:-python}" part03/train_tokenizer.py "$@"
