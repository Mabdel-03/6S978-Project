#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export PYTHONPATH=/workspace/bioreason-wsp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/opt/bioreason-analysis-venv/bin/python - <<'PY'
from pathlib import Path
import time,zipfile
path=Path('runs/baseline/predictions.intact.features.npz')
while not (path.exists() and zipfile.is_zipfile(path)):
    if Path('runs/baseline/predictions.gate_failed.json').exists():
        raise RuntimeError('Baseline gate failed; diagnostic probe job stopped.')
    time.sleep(30)
print('Intact prompt features are complete; starting fixed diagnostic probes.',flush=True)
PY
for population in dev all held_out; do
    /opt/bioreason-analysis-venv/bin/python -u scripts/run_probes.py --features runs/baseline/predictions.intact.features.npz --population "$population" --output "runs/baseline/${population}_probes.json" > "runs/baseline/${population}_probes.log" 2>&1
done
echo 'All baseline diagnostic probes complete.'
