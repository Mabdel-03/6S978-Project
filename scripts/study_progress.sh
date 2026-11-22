#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
python3 - <<'PY'
import json,time
from collections import Counter
from pathlib import Path
root=Path('.')
print(json.dumps({'harness_frozen':(root/'frozen_eval.json').exists(),'candidates_frozen':(root/'frozen_candidates.json').exists()}))
for stage in ('baseline_dev','attempt1','attempt2','attempt3'):
    folder=root/'runs'/stage
    counts={}
    for name in ('predictions.jsonl','repeat_intact.jsonl','random_predictions.jsonl'):
        path=folder/name
        if path.exists():
            c=Counter()
            for line in path.read_text().splitlines():
                try:c[json.loads(line)['condition']]+=1
                except json.JSONDecodeError:pass
            counts[name]=dict(c)
    status={}
    for name in ('dev_selection.json','selection.json','repeatability.json'):
        if (folder/name).exists():status[name]=json.loads((folder/name).read_text())
    print(json.dumps({'stage':stage,'predictions':counts,'complete':(folder/'complete').exists(),'decisions':status}))
for name in ('attempt1','attempt2','attempt3','final'):
    pidfile=root/f'runs/{name}.pid'
    if not pidfile.exists():continue
    pid=int(pidfile.read_text());p=Path(f'/proc/{pid}/status')
    state=next((l.split(':',1)[1].strip() for l in p.read_text().splitlines() if l.startswith('State:')),'unknown') if p.exists() else 'stopped'
    print(json.dumps({'job':name,'pid':pid,'state':state}))
PY
for stage in attempt1 attempt2 attempt3; do
    echo "$stage latest log:"
    tail -n 2 "runs/${stage}.log"
done
