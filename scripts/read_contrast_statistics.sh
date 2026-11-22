#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 venv/bin/python scripts/read_contrast_statistics.py
