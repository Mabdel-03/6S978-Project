#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1
nohup venv/bin/python -u scripts/cache_evo2.py > runs/cache.log 2>&1 < /dev/null &
echo "$!" > runs/cache.pid
echo "Encoder caching started with PID $!."
