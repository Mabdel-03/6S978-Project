#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
python3 - <<'PY'
import hashlib,json,tarfile
from pathlib import Path
target=Path('/tmp/bioreason_primary_baseline.tar.gz')
if target.exists():raise RuntimeError('Primary baseline snapshot already exists.')
def keep(info):
    if info.name.endswith('.features.npz') and not info.name.endswith(('.intact.features.npz','reference_probe_165.features.npz')):return None
    return info
with tarfile.open(target,'w:gz',compresslevel=3) as archive:
    for name in ('runs/baseline','frozen_eval.json','runs/runtime_restored.json','runs/gpu_requirements_current.lock'):
        archive.add(name,arcname=name,filter=keep)
sha=hashlib.sha256()
with target.open('rb') as stream:
    for b in iter(lambda:stream.read(8*1024*1024),b''):sha.update(b)
result={'path':str(target),'bytes':target.stat().st_size,'sha256':sha.hexdigest()}
Path('runs/primary_baseline_snapshot.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
PY
