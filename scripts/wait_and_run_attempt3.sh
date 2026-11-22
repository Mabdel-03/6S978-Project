#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
while test ! -e runs/attempt2/complete; do
    if test -e runs/baseline/predictions.gate_failed.json; then
        echo 'Baseline replication failed; attempt 3 will not run.' >&2
        exit 1
    fi
    echo 'Waiting for attempt 2 to finish; attempt 3 starts from original weights.'
    sleep 30
done
exec bash scripts/attempt3_job.sh
