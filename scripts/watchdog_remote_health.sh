#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
from pathlib import Path
import json,os,time
root=Path('/data/bioreason-wsp')
mapping={
 'gpu_restore':['gpu_restore.log'],
 'baseline':['baseline.log','baseline/predictions.jsonl'],
 'probes_job':['probes_job.log','baseline/dev_probes.json','baseline/all_probes.json','baseline/held_out_probes.json'],
 'diagnosis':['diagnosis.log'],
 'answer_attention':['answer_attention.log'],
 'attempt1':['attempt1.log'], 'attempt2':['attempt2.log'], 'attempt3':['attempt3.log'],
 'final':['final.log'],
}
registry=root/'frozen_candidates.json'
if registry.exists():
    for name in json.loads(registry.read_text()).get('candidates',{}):
        if name.replace('_','').isalnum():
            mapping['final'].append(f'final/{name}/generation.log')
            for population in ('dev','held_out','all'):
                mapping['final'].append(f'final/{name}/{population}_probes.log')
active=[]
for name,logs in mapping.items():
    pidfile=root/f'runs/{name}.pid'
    if not pidfile.exists():
        continue
    try:
        pid=int(pidfile.read_text())
        proc=Path(f'/proc/{pid}')
        state=next(line.split(':',1)[1].strip() for line in (proc/'status').read_text().splitlines() if line.startswith('State:'))
        command=(proc/'cmdline').read_bytes()
        # Waiting pipeline stages do not count as compute progress. Their
        # predecessor must independently pass the process/log health check.
        if b'wait_and_run_attempt' in command:
            continue
        cwd=Path(os.readlink(proc/'cwd'))
        if state.startswith('Z') or not (cwd==root or root in cwd.parents):
            continue
        mtimes=[(root/'runs'/log).stat().st_mtime for log in logs if (root/'runs'/log).exists()]
        if mtimes and time.time()-max(mtimes)<600:
            active.append(name)
    except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,StopIteration):
        continue
print(json.dumps({'active_job':bool(active),'jobs':active}))
PY
