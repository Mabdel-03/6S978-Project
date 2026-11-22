#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tail -n 8 runs/answer_attention.log
if test -e runs/diagnosis/answer_attention_statistics.json; then
    venv/bin/python - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('runs/diagnosis/answer_attention_statistics.json').read_text())
print(json.dumps({key:r[key] for key in ('eligible_queries','missing_explicit_answer_marker','eligible_genomes','generated_prefix_token_quantiles_05_50_95')}))
PY
fi
