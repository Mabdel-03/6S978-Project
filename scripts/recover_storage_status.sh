#!/usr/bin/env bash
set -euo pipefail
mountpoint -q /data
test -f /data/bioreason-wsp/cache/evo2_raw/identity.json
mkdir -p /workspace
if test ! -e /workspace/bioreason-wsp; then ln -s /data/bioreason-wsp /workspace/bioreason-wsp; fi
cd /workspace/bioreason-wsp
cp -n scripts/run_inference.py runs/baseline_runner_before_resume.py
python3 - <<'PY'
from pathlib import Path
from collections import Counter
import json
path=Path('runs/baseline/predictions.jsonl')
records=[json.loads(line) for line in path.read_text().splitlines()]
print(json.dumps({'recovered_predictions':len(records),'condition_counts':dict(Counter(row['condition'] for row in records)),
 'evo2_cache_entries':sum(1 for _ in Path('cache/evo2_raw').glob('*.pt')),
 'intact_feature_bytes':Path('runs/baseline/predictions.intact.features.npz').stat().st_size}))
events=[json.loads(line) for line in Path('forward_pass_log.jsonl').read_text().splitlines()]
closed={e['id'] for e in events if e.get('event')!='start' and 'id' in e}
for entry in events:
    if entry.get('event')=='start' and entry['id'] not in closed:
        with Path('forward_pass_log.jsonl').open('a') as stream:
            stream.write(json.dumps({'event':'interrupted_by_provider','id':entry['id'],
              'provider_terminated_at_utc':'2026-11-13T05:13:13.171000',
              'reason':'Original spot pod was confirmed TERMINATED by the authenticated provider API.'})+'\n')
        print(json.dumps({'interrupted_run':entry['id'],'condition':entry['condition'],'n_planned_queries':entry['n_queries']}))
PY
sha256sum scripts/run_inference.py runs/baseline_runner_before_resume.py
ls -lh runs/baseline/*probes.json runs/diagnosis/cached_projection_statistics.json
df -h /data
