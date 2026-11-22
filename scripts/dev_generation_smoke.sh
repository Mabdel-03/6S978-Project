#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp OMP_NUM_THREADS=4
venv/bin/python -u scripts/run_inference.py --population dev --phase baseline --attempt 1 --limit 12 --conditions intact --output runs/setup/dev_vllm_predictions.jsonl
