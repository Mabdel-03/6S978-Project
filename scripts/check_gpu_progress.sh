#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tail -n 25 runs/cache.log
df -h /data /
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
