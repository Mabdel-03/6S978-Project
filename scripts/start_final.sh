#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
test -f frozen_candidates.json
test -f attempts/final_forecast.json
if test -e runs/final.pid && kill -0 "$(cat runs/final.pid)" 2>/dev/null; then
    echo 'Final evaluation is already running.' >&2
    exit 1
fi
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4
nohup venv/bin/python -u scripts/run_final_evaluation.py > runs/final.log 2>&1 < /dev/null &
echo "$!" > runs/final.pid
echo "Frozen final evaluation started with PID $!."
