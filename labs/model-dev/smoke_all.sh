#!/usr/bin/env bash
# CPU smoke test of the whole chain with tiny models and data (~10-15 min on a laptop).
# It checks the code runs end to end. It says nothing about speed, memory or results on an H100.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf ../../.smoke
export KILE_WS="$(cd ../.. && pwd)/.smoke/workspace"
bash run_all.sh --smoke
bash part00/run.sh --smoke --verify-persist
"${PYTHON:-python}" tests/test_units.py
"${PYTHON:-python}" check_placeholders.py --smoke
