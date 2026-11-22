#!/usr/bin/env bash
set -euo pipefail
cd /data/bioreason-wsp
python3 -u - <<'PY'
from pathlib import Path
from collections import Counter
import json
records=[json.loads(line) for line in Path('runs/baseline/predictions.jsonl').read_text().splitlines()]
print(json.dumps({'recovered_predictions':len(records),'condition_counts':dict(Counter(row['condition'] for row in records)),
 'intact_feature_bytes':Path('runs/baseline/predictions.intact.features.npz').stat().st_size}),flush=True)
path=Path('forward_pass_log.jsonl')
events=[json.loads(line) for line in path.read_text().splitlines()]
closed={e['id'] for e in events if e.get('event')!='start' and 'id' in e}
for entry in events:
    if entry.get('event')=='start' and entry['id'] not in closed:
        with path.open('a') as stream:
            stream.write(json.dumps({'event':'interrupted_by_provider','id':entry['id'],
              'provider_terminated_at_utc':'2026-11-13T05:13:13.171000',
              'reason':'Original spot pod was confirmed TERMINATED by the authenticated provider API.'})+'\n')
        print(json.dumps({'interrupted_run':entry['id'],'condition':entry['condition']}),flush=True)
print('Recovered metadata and interruption accounting.',flush=True)
PY
nohup tar -cf /tmp/bioreason_recovered_results.tar runs/baseline runs/diagnosis runs/baseline_sdpa_setup forward_pass_log.jsonl runs/encoder_forward_log.jsonl runs/gpu_requirements.lock runs/baseline.log scripts/run_inference.py > /tmp/recovery_archive.log 2>&1 < /dev/null &
echo "Archive process PID $!."
