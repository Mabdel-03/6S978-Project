#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4
test -f frozen_eval.json
test -f runs/attempt1/complete
test ! -e attempts/attempt2/delta.pt
venv/bin/python scripts/make_gene_ablation_delta.py
venv/bin/python apply_delta.py --checkpoint checkpoints/runtime --delta attempts/attempt2/delta.pt --output /opt/bioreason-attempt2
venv/bin/python scripts/make_random_control.py --delta attempts/attempt2/delta.pt --output attempts/attempt2/random_delta.pt --distribution rademacher
venv/bin/python apply_delta.py --checkpoint checkpoints/runtime --delta attempts/attempt2/random_delta.pt --output /opt/bioreason-attempt2-random
venv/bin/python scripts/check_gene_edit.py --delta attempts/attempt2/delta.pt --checkpoint /opt/bioreason-attempt2 --output runs/attempt2/applied_verification.json
venv/bin/python scripts/check_gene_edit.py --delta attempts/attempt2/random_delta.pt --checkpoint /opt/bioreason-attempt2-random --output runs/attempt2/random_applied_verification.json
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt2_gene_ablation --attempt 2 --checkpoint /opt/bioreason-attempt2 --output runs/attempt2/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt2/predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt2/dev_metrics.json
venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt2/dev_metrics.json --output runs/attempt2/dev_selection.json
if venv/bin/python -c "import json,sys; sys.exit(not json.load(open('runs/attempt2/dev_selection.json'))['dev_qualified'])"; then
    bash scripts/ensure_guard_baseline.sh 2
    venv/bin/python -u scripts/run_inference.py --population guard --phase edit --candidate attempt2_gene_ablation --attempt 2 --conditions intact --checkpoint /opt/bioreason-attempt2 --output runs/attempt2/guard_predictions.jsonl
    /opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt2/guard_predictions.jsonl --population guard --output runs/attempt2/guard_metrics.json
    venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt2/dev_metrics.json --guard runs/attempt2/guard_metrics.json --output runs/attempt2/selection.json
fi
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt2_gene_ablation_random --attempt 2 --checkpoint /opt/bioreason-attempt2-random --output runs/attempt2/random_predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt2/random_predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt2/random_dev_metrics.json
for prefix in predictions random_predictions; do
    /opt/bioreason-analysis-venv/bin/python scripts/run_probes.py --features "runs/attempt2/${prefix}.intact.features.npz" --population dev --output "runs/attempt2/${prefix}_dev_probes.json" > "runs/attempt2/${prefix}_dev_probes.log" 2>&1
done
touch runs/attempt2/complete
echo 'Attempt 2 dev selection complete; no edited held-out or full-cohort queries were run.'
