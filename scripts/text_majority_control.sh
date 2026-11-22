#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
test -f frozen_eval.json
test ! -e runs/baseline/text_majority_control.json
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/opt/bioreason-analysis-venv/bin/python -u scripts/run_majority_control.py
