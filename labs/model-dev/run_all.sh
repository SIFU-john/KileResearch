#!/usr/bin/env bash
# Run every part in order on the pod (about a working day of GPU time; see RUNBOOK.md for each part).
# Usage: bash run_all.sh [--smoke]        Stops at the first failure: send that part's run.log back.
# Part 0's stop/start persistence check is manual and is not included here.
set -euo pipefail
cd "$(dirname "$0")"
for p in part00 timing part01 part02 part03 part04 part05 part06 part07 part08 part09 part10 part11 part12; do
  echo "================ $p ================"
  bash "$p/run.sh" "$@"
done
