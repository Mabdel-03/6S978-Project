#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tail -n 12 runs/gpu_restore.log
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
