#!/usr/bin/env bash
# One-time setup on a fresh RunPod pod (PyTorch template, 1x H100 80GB, network volume at /workspace).
# Safe to re-run. Usage:  bash labs/model-dev/setup_pod.sh
set -euo pipefail
cd "$(dirname "$0")"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok:', torch.cuda.is_available())"

pip install -q -r requirements.txt

# Keep Hugging Face downloads (models, datasets) on the network volume so they survive pod restarts.
mkdir -p /workspace/hf
grep -q "HF_HOME=/workspace/hf" ~/.bashrc 2>/dev/null || echo "export HF_HOME=/workspace/hf" >> ~/.bashrc
export HF_HOME=/workspace/hf

df -h /workspace | tail -1
echo "Setup done. Open a new shell (or run: export HF_HOME=/workspace/hf), then follow RUNBOOK.md."
