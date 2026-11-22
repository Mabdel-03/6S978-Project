#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
nohup bash scripts/baseline_job.sh > runs/baseline.log 2>&1 < /dev/null &
echo "$!" > runs/baseline.pid
echo "Baseline job queued with PID $!."
