#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
import json
from pathlib import Path
from eval import load_rows,populations
allowed={r['example_id'] for r in populations(load_rows())['dev']}
records=[json.loads(line) for line in Path('runs/attempt1/predictions.jsonl').read_text().splitlines()]
records=[r for r in records if r['condition']=='intact']
if len(records)!=96 or any(r['example_id'] not in allowed for r in records):
    raise RuntimeError('This read is restricted to completed dev outputs.')
print(json.dumps({'population':'dev','n':len(records),
 'mean_generated_tokens':sum(r['generated_tokens'] for r in records)/len(records),
 'length_limit_fraction':sum(r['finish_reason']=='length' for r in records)/len(records),
 'unique_visible_outputs':len({r['raw'] for r in records}),
 'first_three_fixed_order_excerpts':[r['raw'][:250] for r in records[:3]]},ensure_ascii=True))
PY
