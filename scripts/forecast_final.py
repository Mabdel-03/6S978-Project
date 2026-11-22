"""Conservative final-run forecast using the primary baseline's observed cost."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--root',default='.')
parser.add_argument('--hourly-rate',type=float,required=True)
args=parser.parse_args()
root=Path(args.root)
plan=json.loads((root/'attempts/final_plan.json').read_text())
entries=[json.loads(line) for line in (root/'forward_pass_log.jsonl').read_text().splitlines()]
completed={r['id']:r for r in entries if r.get('event')=='completed'}
def run_ids(path):
    return {json.loads(line)['run_id'] for line in path.read_text().splitlines()}
full_ids=run_ids(root/'runs/baseline/predictions.jsonl')
dev_ids=run_ids(root/'runs/baseline_dev/predictions.jsonl')
latest={}
dev_reference={}
edited={}
for r in entries:
    if r.get('event')=='start' and r['id'] in full_ids and r['id'] in completed:
        latest[r['condition']]=completed[r['id']]['elapsed_seconds']
    if r.get('event')=='start' and r['id'] in completed and r['population']=='dev' and r['n_queries']==96:
        if r['id'] in dev_ids:
            dev_reference[r['condition']]=completed[r['id']]['elapsed_seconds']
        elif r['phase']=='edit':
            edited.setdefault(r['candidate'],{})[r['condition']]=completed[r['id']]['elapsed_seconds']
if set(latest)!={'intact','shuffle_0','shuffle_1','shuffle_2','conflict'}:
    raise RuntimeError('A complete five-condition primary baseline is required for forecasting.')
models=2*len(plan['accepted'])
estimates={}
for item in plan['accepted']:
    for name in (item['name'],item['name']+'_random'):
        if set(edited.get(name,{}))!=set(latest) or set(dev_reference)!=set(latest):
            raise RuntimeError('Complete matched original/edit dev timings are required.')
        estimate=sum(latest[c]*max(1,edited[name][c]/dev_reference[c]) for c in latest)
        # Pad measured estimates by 20%, plus startup/scoring/probe overhead.
        estimates[name]=1.2*estimate+600
seconds=sum(estimates.values())
result={'accepted_edits':len(plan['accepted']),'models_including_controls':models,
        'observed_primary_baseline_seconds':latest,'padded_remaining_hours':seconds/3600,
        'per_model_padded_seconds':estimates,
        'padded_remaining_cost_usd':seconds/3600*args.hourly_rate,
        'hourly_rate_usd':args.hourly_rate,
        'not_a_spending_authorization':'Reconcile wallet/ledger and check deadline before starting final evaluation.'}
(root/'attempts/final_forecast.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
