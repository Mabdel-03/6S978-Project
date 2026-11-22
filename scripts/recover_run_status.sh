#!/usr/bin/env bash
set -euo pipefail
mountpoint -q /data
mkdir -p /workspace
if test ! -e /workspace/bioreason-wsp; then ln -s /data/bioreason-wsp /workspace/bioreason-wsp; fi
cd /workspace/bioreason-wsp
python3 -u - <<'PY'
from pathlib import Path
from collections import Counter
import json,zipfile
root=Path('.')
path=root/'runs/baseline/predictions.jsonl'
records=[json.loads(line) for line in path.read_text().splitlines()]
report={'predictions':len(records),'conditions':dict(Counter(row['condition'] for row in records)),
 'baseline_gate_failure':None,'frozen_eval_exists':(root/'frozen_eval.json').exists(),
 'intact_features_zip_complete':zipfile.is_zipfile(root/'runs/baseline/predictions.intact.features.npz')}
gate=root/'runs/baseline/predictions.gate_failed.json'
if gate.exists():
    report['baseline_gate_failure']=json.loads(gate.read_text())
report['completed_condition_scores']=[]
for line in (root/'runs/baseline.log').read_text().splitlines():
    if line.startswith('{'):
        try:
            item=json.loads(line)
            if item.get('population')=='all' and 'aggregate_accuracy' in item:
                report['completed_condition_scores'].append(item)
        except json.JSONDecodeError:
            pass
saved=root/'runs/runtime_restored.json'
if saved.exists():
    report['saved_runtime_identity']=json.loads(saved.read_text())
print(json.dumps(report,indent=2),flush=True)
PY
tail -n 12 runs/baseline.log
