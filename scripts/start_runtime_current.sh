#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tar -xzf runtime_restore_bundle.tar.gz
nohup bash scripts/restore_runtime_current.sh > runs/gpu_restore.log 2>&1 < /dev/null &
echo "$!" > runs/gpu_restore.pid
echo "Pinned runtime restoration started with PID $!."
