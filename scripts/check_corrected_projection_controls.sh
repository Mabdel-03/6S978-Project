#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 venv/bin/python scripts/check_corrected_projection_controls.py
