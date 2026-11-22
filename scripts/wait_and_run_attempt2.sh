#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
while test ! -e runs/attempt1/complete; do
    if test -e runs/baseline/predictions.gate_failed.json; then
        echo 'Baseline replication failed; attempt 2 will not run.' >&2
        exit 1
    fi
    echo 'Waiting for attempt 1 to finish; attempt 2 starts from original weights.'
    sleep 30
done
exec bash scripts/attempt2_job.sh
