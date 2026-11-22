#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4
venv/bin/python scripts/check_cache_provenance.py
venv/bin/python scripts/check_prompt_equivalence.py
mkdir -p runs/baseline
venv/bin/python -u scripts/run_inference.py --population all --phase baseline --output runs/baseline/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline/predictions.jsonl --population dev --output runs/baseline/dev_metrics.json
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline/predictions.jsonl --population held_out --output runs/baseline/held_out_metrics.json
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline/predictions.jsonl --population all --output runs/baseline/all_metrics.json
venv/bin/python scripts/freeze_eval.py
echo 'Baseline evaluation completed and harness frozen.'
