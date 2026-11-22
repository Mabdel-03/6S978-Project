#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 venv/bin/python -m unittest discover -s wsp_tests -p test_edit_precision.py -v
