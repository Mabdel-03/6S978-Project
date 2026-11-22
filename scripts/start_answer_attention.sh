#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
test -f runs/diagnosis/read_statistics.json
if test -e runs/diagnosis/answer_attention_statistics.json; then
    echo 'Answer-prefix attention is already complete; refusing to repeat it.' >&2
    exit 1
fi
if test -e runs/answer_attention.pid && kill -0 "$(cat runs/answer_attention.pid)" 2>/dev/null; then
    echo 'An answer-prefix attention read is already active.' >&2
    exit 1
fi
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export OMP_NUM_THREADS=2
nohup venv/bin/python -u scripts/diagnose_answer_attention.py > runs/answer_attention.log 2>&1 < /dev/null &
echo "$!" > runs/answer_attention.pid
echo "Dev-only answer-prefix attention started with PID $!."
