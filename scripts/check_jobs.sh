#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tail -n 4 runs/cache.log
tail -n 14 runs/baseline.log
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
df -h /data
