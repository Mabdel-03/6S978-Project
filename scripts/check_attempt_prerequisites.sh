#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
import torch
p=json.loads(Path('attempts/attempt1/proposal.json').read_text())
features=Path(p['source_features_path'])
if hashlib.sha256(features.read_bytes()).hexdigest()!=p['source_features_sha256']:
    raise RuntimeError('Original dev activation source does not match its declared hash.')
stats=json.loads(Path('runs/diagnosis/cached_projection_statistics.json').read_text())
moments=torch.load('runs/diagnosis/cached_projected_centroid.pt',map_location='cpu',weights_only=True)
norm=float(moments['projected_mean'].float().norm())
if abs(norm-p['predicted_delta_frobenius_norm'])>1e-5:
    raise RuntimeError('Cached centroid differs from the predeclared analytical edit.')
print(json.dumps({'source_features_sha256':p['source_features_sha256'],'cached_centroid_norm':norm,
                  'proposal_status':p['status'],'delta_exists':Path('attempts/attempt1/delta.pt').exists()}))
PY
bash -n scripts/attempt1_job.sh scripts/wait_and_run_attempt1.sh scripts/queue_attempt1.sh
