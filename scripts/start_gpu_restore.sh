#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
nohup bash scripts/restore_gpu_runtime.sh > runs/gpu_restore.log 2>&1 < /dev/null &
echo "$!" > runs/gpu_restore.pid
echo "Runtime restoration running with PID $!."
