#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface PYTHONPATH=/workspace/bioreason-wsp
venv/bin/python scripts/check_cache_provenance.py
venv/bin/python - <<'PY'
from pathlib import Path
import json,torch,platform
audit=json.loads(Path('runs/cache_provenance_audit.json').read_text())
report={'gpu':torch.cuda.get_device_name(),'device_capability':list(torch.cuda.get_device_capability()),'hostname':platform.node(),'torch':torch.__version__,'recorded_cache_entries':audit['recorded_completed'],'cache_manifest_sha256':audit['manifest_sha256']}
Path('runs/runtime_restored.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
PY
if test -f runs/baseline/predictions.jsonl; then
    archive_name="runs/baseline_interrupted_$(date -u +%Y%m%dT%H%M%SZ)"
    test ! -e "$archive_name"
    mv -- runs/baseline "$archive_name"
    echo "Earlier partial baseline preserved in $archive_name."
fi
mkdir -p runs/baseline
cp runs/runtime_restored.json runs/baseline/runtime_identity.json
bash scripts/start_baseline.sh
bash scripts/start_probes.sh
echo 'Pinned runtime restored and fresh same-hardware baseline started.'
