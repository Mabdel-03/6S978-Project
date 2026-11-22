#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
venv/bin/python scripts/download_checkpoint.py
