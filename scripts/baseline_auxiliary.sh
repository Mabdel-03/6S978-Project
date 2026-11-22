#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export PYTHONPATH=/workspace/bioreason-wsp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/opt/bioreason-analysis-venv/bin/python eval.py --predictions runs/baseline/predictions.jsonl --population guard --output runs/baseline/guard_metrics.json
/opt/bioreason-analysis-venv/bin/python - <<'PY'
import json
from pathlib import Path
import numpy as np
from eval import load_rows,populations,read_predictions,correct_vector
rows=populations(load_rows())['dev']
predictions=read_predictions('runs/baseline/predictions.jsonl')['intact']
labels=json.loads(Path('data/labels.json').read_text())
hits=correct_vector(rows,predictions,labels)
minority=np.array([row['minority_label'] for row in rows],dtype=bool)
result={'population':'dev','n':len(rows),'intact_accuracy':float(hits.mean()),'minority_n':int(minority.sum()),'minority_accuracy':float(hits[minority].mean())}
Path('runs/baseline/intact_dev_interim.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
PY
tail -n 3 runs/probes_job.log
if test -f runs/baseline/dev_probes.log; then
    tail -n 2 runs/baseline/dev_probes.log
fi
ls -lh runs/baseline/predictions.intact.features.npz
