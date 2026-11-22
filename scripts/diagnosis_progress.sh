#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tail -n 8 runs/diagnosis.log
if test -e runs/diagnosis/read_statistics.json; then
    venv/bin/python - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('runs/diagnosis/read_statistics.json').read_text())
print(json.dumps({key:r[key] for key in ('dev_queries','dev_genomes','projected_tokens','text_embedding_norm_quantiles_05_50_95')}))
PY
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
