#!/usr/bin/env bash
set -euo pipefail
ps -eo pid,stat,comm,wchan:32 | tail -n 18
ls -lh /tmp/bioreason_recovered_results.tar
cat /tmp/recovery_archive.log
timeout 4s stat /data/bioreason-wsp/cache/evo2_raw/identity.json || true
