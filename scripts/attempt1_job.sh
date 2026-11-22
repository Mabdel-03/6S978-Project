#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export PYTHONPATH=/workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4
test -f frozen_eval.json
test -f runs/diagnosis/read_statistics.json
test ! -e attempts/attempt1/delta.pt
bash scripts/dev_reference_job.sh
venv/bin/python scripts/make_centering_delta.py
venv/bin/python apply_delta.py --checkpoint checkpoints/original --delta attempts/attempt1/delta.pt --output attempts/attempt1/applied
venv/bin/python scripts/make_random_control.py --delta attempts/attempt1/delta.pt --output attempts/attempt1/random_delta.pt
venv/bin/python apply_delta.py --checkpoint checkpoints/original --delta attempts/attempt1/random_delta.pt --output attempts/attempt1/random_applied
venv/bin/python scripts/check_projection_edit.py --delta attempts/attempt1/delta.pt --projection attempts/attempt1/applied/dna_projection.pt --output runs/attempt1/applied_verification.json
venv/bin/python scripts/check_projection_edit.py --delta attempts/attempt1/random_delta.pt --projection attempts/attempt1/random_applied/dna_projection.pt --match runs/attempt1/applied_verification.json --output runs/attempt1/random_applied_verification.json
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt1_centering --attempt 1 --projection attempts/attempt1/applied/dna_projection.pt --output runs/attempt1/predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt1/predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt1/dev_metrics.json
venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt1/dev_metrics.json --output runs/attempt1/dev_selection.json
if venv/bin/python -c "import json,sys; sys.exit(not json.load(open('runs/attempt1/dev_selection.json'))['dev_qualified'])"; then
    bash scripts/ensure_guard_baseline.sh 1
    venv/bin/python -u scripts/run_inference.py --population guard --phase edit --candidate attempt1_centering --attempt 1 --conditions intact --projection attempts/attempt1/applied/dna_projection.pt --output runs/attempt1/guard_predictions.jsonl
    /opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt1/guard_predictions.jsonl --population guard --output runs/attempt1/guard_metrics.json
    venv/bin/python scripts/record_dev_selection.py --metrics runs/attempt1/dev_metrics.json --guard runs/attempt1/guard_metrics.json --output runs/attempt1/selection.json
fi
venv/bin/python -u scripts/run_inference.py --population dev --phase edit --candidate attempt1_centering_random --attempt 1 --projection attempts/attempt1/random_applied/dna_projection.pt --output runs/attempt1/random_predictions.jsonl
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/attempt1/random_predictions.jsonl --baseline runs/baseline_dev/predictions.jsonl --population dev --output runs/attempt1/random_dev_metrics.json
for prefix in predictions random_predictions; do
    /opt/bioreason-analysis-venv/bin/python scripts/run_probes.py --features "runs/attempt1/${prefix}.intact.features.npz" --population dev --output "runs/attempt1/${prefix}_dev_probes.json" > "runs/attempt1/${prefix}_dev_probes.log" 2>&1
done
touch runs/attempt1/complete
echo 'Attempt 1 dev selection complete; no edited held-out or full-cohort queries were run.'
