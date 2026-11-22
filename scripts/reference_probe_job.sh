#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
venv/bin/python -u scripts/prepare_reference_probe.py
/opt/bioreason-analysis-venv/bin/python -u scripts/run_reference_probe.py
