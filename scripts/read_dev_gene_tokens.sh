#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 venv/bin/python scripts/read_dev_gene_tokens.py
