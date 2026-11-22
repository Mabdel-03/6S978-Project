#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export OMP_NUM_THREADS=4
venv/bin/python -u scripts/benchmark_vllm.py
