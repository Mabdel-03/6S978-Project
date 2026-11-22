#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
if test -e runs/diagnosis/read_statistics.json; then
    echo 'Attention read is already complete; refusing to repeat it.' >&2
    exit 1
fi
if test -e runs/diagnosis.pid && kill -0 "$(cat runs/diagnosis.pid)" 2>/dev/null; then
    echo 'An attention read is already active.' >&2
    exit 1
fi
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export OMP_NUM_THREADS=2
nohup venv/bin/python -u scripts/diagnose_read.py > runs/diagnosis.log 2>&1 < /dev/null &
echo "$!" > runs/diagnosis.pid
echo "Dev-only attention read started with PID $!."
