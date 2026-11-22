#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4
test -f frozen_eval.json
test -f runs/attempt2/complete
test ! -e attempts/attempt3/delta.pt
venv/bin/python scripts/make_contrast_delta.py
venv/bin/python apply_delta.py --checkpoint checkpoints/original --delta attempts/attempt3/delta.pt --output attempts/attempt3/applied
venv/bin/python scripts/make_random_control.py --delta attempts/attempt3/delta.pt --output attempts/attempt3/random_delta.pt
venv/bin/python apply_delta.py --checkpoint checkpoints/original --delta attempts/attempt3/random_delta.pt --output attempts/attempt3/random_applied
venv/bin/python scripts/check_projection_edit.py --delta attempts/attempt3/delta.pt --projection attempts/attempt3/applied/dna_projection.pt --output runs/attempt3/applied_verification.json
venv/bin/python scripts/check_projection_edit.py --delta attempts/attempt3/random_delta.pt --projection attempts/attempt3/random_applied/dna_projection.pt --match runs/attempt3/applied_verification.json --output runs/attempt3/random_applied_verification.json
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt3_contrast --attempt 3 --projection attempts/attempt3/applied/dna_projection.pt --output runs/attempt3/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt3/predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt3/dev_metrics.json
venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt3/dev_metrics.json --output runs/attempt3/dev_selection.json
if venv/bin/python -c "import json,sys; sys.exit(not json.load(open('runs/attempt3/dev_selection.json'))['dev_qualified'])"; then
    bash scripts/ensure_guard_baseline.sh 3
    venv/bin/python -u scripts/run_inference.py --population guard --phase edit --candidate attempt3_contrast --attempt 3 --conditions intact --projection attempts/attempt3/applied/dna_projection.pt --output runs/attempt3/guard_predictions.jsonl
    /opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt3/guard_predictions.jsonl --population guard --output runs/attempt3/guard_metrics.json
    venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt3/dev_metrics.json --guard runs/attempt3/guard_metrics.json --output runs/attempt3/selection.json
fi
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt3_contrast_random --attempt 3 --projection attempts/attempt3/random_applied/dna_projection.pt --output runs/attempt3/random_predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt3/random_predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt3/random_dev_metrics.json
for prefix in predictions random_predictions; do
    /opt/bioreason-analysis-venv/bin/python scripts/run_probes.py --features "runs/attempt3/${prefix}.intact.features.npz" --population dev --output "runs/attempt3/${prefix}_dev_probes.json" > "runs/attempt3/${prefix}_dev_probes.log" 2>&1
done
touch runs/attempt3/complete
echo 'Attempt 3 dev selection complete; no edited held-out or full-cohort queries were run.'
