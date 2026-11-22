#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
while test ! -e frozen_eval.json; do
    if test -e runs/baseline/predictions.gate_failed.json; then
        echo 'Baseline replication gate failed; no edit constructed.' >&2
        exit 1
    fi
    if test -e runs/baseline.pid && ! kill -0 "$(cat runs/baseline.pid)" 2>/dev/null; then
        echo 'Baseline job stopped without freezing the harness; no edit constructed.' >&2
        exit 1
    fi
    echo 'Waiting for complete baseline replication and harness freeze.'
    sleep 30
done
if test -e runs/baseline/predictions.gate_failed.json; then
    echo 'Baseline replication gate failed; no edit constructed.' >&2
    exit 1
fi
exec bash scripts/attempt1_job.sh
