#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
from pathlib import Path
import json,psutil,time
parent=psutil.Process(int(Path('runs/baseline.pid').read_text()))
workers=[p for p in parent.children(recursive=True) if 'scripts/run_inference.py' in p.cmdline()]
if len(workers) != 1:
    raise RuntimeError('Expected one owned baseline worker; inspect processes before stopping.')
workers[0].terminate()
workers[0].wait(timeout=20)
events=[json.loads(line) for line in Path('forward_pass_log.jsonl').read_text().splitlines()]
run=next(e for e in reversed(events) if e.get('event')=='start' and e.get('phase')=='baseline')
with Path('forward_pass_log.jsonl').open('a') as f:
    f.write(json.dumps({'event':'interrupted','id':run['id'],'reason':'Slow SDPA backend; kernel performance check before freezing evaluation. No edited weights.'})+'\n')
archive=Path('runs/baseline_sdpa_setup')
archive.mkdir(exist_ok=True)
for file in Path('runs/baseline').glob('*'):
    file.rename(archive / file.name)
print('Slow unedited baseline stopped and partial artifacts archived.')
PY
