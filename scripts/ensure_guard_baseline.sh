#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
if test -f runs/baseline_guard/guard_metrics.json; then
    echo 'Reusing the original matched-cohort aggregate guard reference.'
    exit 0
fi
test ! -e runs/baseline_guard/predictions.jsonl
mkdir -p runs/baseline_guard
venv/bin/python -u scripts/run_inference.py --population guard --phase baseline --attempt "$1" --conditions intact --output runs/baseline_guard/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline_guard/predictions.jsonl --population guard --output runs/baseline_guard/guard_metrics.json
