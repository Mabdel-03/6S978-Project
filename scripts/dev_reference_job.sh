#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
test -f frozen_eval.json
test ! -e runs/baseline_dev/predictions.jsonl
mkdir -p runs/baseline_dev
venv/bin/python -u scripts/run_inference.py --population dev --phase baseline --attempt 1 --output runs/baseline_dev/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline_dev/predictions.jsonl --population dev --output runs/baseline_dev/dev_metrics.json
/opt/bioreason-analysis-venv/bin/python scripts/run_probes.py --features runs/baseline_dev/predictions.intact.features.npz --population dev --output runs/baseline_dev/dev_probes.json > runs/baseline_dev/dev_probes.log 2>&1
venv/bin/python -u scripts/run_inference.py --population dev --phase baseline --attempt 1 --conditions intact --output runs/baseline_dev/repeat_intact.jsonl
venv/bin/python scripts/check_dev_repeatability.py
echo 'Original dev reference complete with the same cohorts and chunking as edited dev runs.'
