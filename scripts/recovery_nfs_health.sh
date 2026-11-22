#!/usr/bin/env bash
set -euo pipefail
findmnt -no SOURCE,FSTYPE,OPTIONS /data
cat /proc/1929/stack || true
timeout 4s ls -ld /data/bioreason-wsp/cache /data/bioreason-wsp/cache/evo2_raw || true
timeout 4s ls -ld /data/bioreason-wsp/checkpoints/runtime || true
dmesg | tail -n 12
