#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
import json,time
from pathlib import Path
from collections import Counter
from eval import accuracy,load_rows
path=Path('runs/baseline/predictions.jsonl')
rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
print(json.dumps({'records':len(rows),'conditions':dict(Counter(row['condition'] for row in rows)),
 'harness_frozen':Path('frozen_eval.json').exists(),
 'mean_generated_tokens':sum(row['generated_tokens'] for row in rows)/len(rows) if rows else None,
 'length_limit_fraction':sum(row['finish_reason']=='length' for row in rows)/len(rows) if rows else None,
 'seconds_since_last_completed_chunk':time.time()-path.stat().st_mtime if path.exists() else None}))
labels=json.loads(Path('data/labels.json').read_text())
all_rows=load_rows()
for condition,count in Counter(row['condition'] for row in rows).items():
    if count == len(all_rows):
        predictions={row['example_id']:row['raw'] for row in rows if row['condition']==condition}
        print(json.dumps({'completed_condition':condition,'aggregate_accuracy':accuracy(all_rows,predictions,labels)}))
gate=Path('runs/baseline/predictions.gate_failed.json')
if gate.exists():
    print('BASELINE GATE FAILURE: '+gate.read_text())
for name in ('baseline','probes_job'):
    pidfile=Path(f'runs/{name}.pid')
    if pidfile.exists():
        pid=int(pidfile.read_text())
        status=Path(f'/proc/{pid}/status')
        state=next((line.split(':',1)[1].strip() for line in status.read_text().splitlines() if line.startswith('State:')),None) if status.exists() else 'stopped'
        print(json.dumps({'job':name,'pid':pid,'state':state}))
PY
tail -n 6 runs/baseline.log
