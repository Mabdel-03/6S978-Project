"""Audit budget usage and final-condition uniqueness from the public run log."""
import argparse
from collections import Counter
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--log',default='forward_pass_log.jsonl')
parser.add_argument('--output',default='runs/forward_budget_audit.json')
args=parser.parse_args()
entries=[json.loads(line) for line in Path(args.log).read_text().splitlines()]
starts={}
ends={}
for event in entries:
    if event['event']=='start':
        if event['id'] in starts:
            raise RuntimeError('Duplicate forward-call ID.')
        starts[event['id']]=event
    elif 'id' in event:
        if event['id'] in ends:
            raise RuntimeError('Multiple terminal records for one forward call.')
        ends[event['id']]=event
budgets={}
for attempt in (1,2,3):
    calls=[r for r in starts.values() if r.get('attempt')==attempt and r['phase']!='final']
    dev=sum(r['population']=='dev' for r in calls)
    guard=sum(r['population']=='guard' for r in calls)
    if dev>50 or guard>5:
        raise RuntimeError('A development or guard budget was exceeded.')
    budgets[str(attempt)]={'dev_calls_including_failures':dev,'dev_limit':50,
                           'guard_calls_including_original_reference':guard,'guard_limit':5}
    if any(r['population'] not in ('dev','guard') for r in calls):
        raise RuntimeError('Attempt accessed held-out/full data outside the final phase.')
final=Counter((r['candidate'],r['condition']) for r in starts.values() if r['phase']=='final')
if any(count!=1 for count in final.values()):
    raise RuntimeError('A final candidate/condition was run more than once.')
result={'attempt_budgets':budgets,'total_logged_calls':len(starts),
        'outcomes':dict(Counter(ends[key]['event'] if key in ends else 'open' for key in starts)),
        'final_candidate_conditions':[{'candidate':name,'condition':condition,'calls':count} for (name,condition),count in sorted(final.items())],
        'failed_and_interrupted_calls_consume_budget':True}
Path(args.output).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
