#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
started=$(date -d "$(cat runs/evo2_install_started_at.txt)" +%s)
remaining=$((7100 - $(date +%s) + started))
if (( remaining <= 0 )); then echo 'Evo2 install deadline exhausted'; exit 1; fi
nohup timeout "$remaining" bash scripts/setup_gpu.sh >> runs/setup.log 2>&1 < /dev/null &
echo "Resumed setup with PID $!, ${remaining}s remain under the original deadline."
