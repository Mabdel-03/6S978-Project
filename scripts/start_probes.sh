#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
nohup bash scripts/probe_job.sh > runs/probes_job.log 2>&1 < /dev/null &
echo "$!" > runs/probes_job.pid
echo "Fixed diagnostic probes queued with PID $!."
