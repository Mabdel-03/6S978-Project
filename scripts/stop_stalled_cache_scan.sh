#!/usr/bin/env bash
set -euo pipefail
cd /root
python3 -u - <<'PY'
from pathlib import Path
import json,os,signal,subprocess
parent=int(Path('/data/bioreason-wsp/runs/gpu_restore.pid').read_text())
children=Path(f'/proc/{parent}/task/{parent}/children').read_text().split()
for child in children:
    comm=Path(f'/proc/{child}/comm').read_text().strip()
    stack=Path(f'/proc/{child}/stack').read_text()
    if comm.startswith('python') and 'nfs_readdir' in stack:
        os.kill(int(child),signal.SIGKILL)
        print(json.dumps({'stopped_readonly_directory_scan':int(child),'parent_restore_pid':parent}),flush=True)
for filename in ('cache/evo2_raw/identity.json','checkpoints/runtime/config.json'):
    try:
        result=subprocess.run(['stat','/data/bioreason-wsp/'+filename],capture_output=True,text=True,timeout=6)
        print(json.dumps({'filename':filename,'stat_returncode':result.returncode}),flush=True)
    except subprocess.TimeoutExpired:
        print(json.dumps({'filename':filename,'stat_timeout':True}),flush=True)
PY
