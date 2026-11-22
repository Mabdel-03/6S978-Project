#!/usr/bin/env bash
set -euo pipefail
uptime
ps -eo pid,stat,comm,wchan:32 | head -n 28
timeout 8s stat /data/bioreason-wsp/runs/baseline/predictions.jsonl
timeout 8s stat /data/bioreason-wsp/cache/evo2_raw/identity.json
