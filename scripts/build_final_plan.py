"""Close all three predeclared attempts and list every guard-qualified edit."""
import json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'attempts/final_plan.json'
if target.exists() or (ROOT/'frozen_candidates.json').exists():
    raise RuntimeError('Final plan/registry already exists; no replacement.')
names={1:'attempt1_centering',2:'attempt2_gene_ablation',3:'attempt3_contrast'}
accepted=[]
dispositions=[]
for attempt in (1,2,3):
    folder=ROOT/f'runs/attempt{attempt}'
    if not (folder/'complete').is_file():
        raise RuntimeError(f'Attempt {attempt} is not complete.')
    selected=folder/'selection.json'
    if not selected.exists():
        selected=folder/'dev_selection.json'
    decision=json.loads(selected.read_text())
    status=decision['status']
    if status not in ('qualified','rejected_on_dev','rejected_by_guard'):
        raise RuntimeError(f'Attempt {attempt} has an unresolved selection status.')
    dispositions.append({'attempt':attempt,'status':status,'record':str(selected.relative_to(ROOT))})
    if status!='qualified':
        continue
    item={'name':names[attempt],'attempt':attempt,
          'delta':f'attempts/attempt{attempt}/delta.pt',
          'control_delta':f'attempts/attempt{attempt}/random_delta.pt',
          'dev_metrics':f'runs/attempt{attempt}/dev_metrics.json',
          'guard_metrics':f'runs/attempt{attempt}/guard_metrics.json'}
    if attempt==2:
        item.update(checkpoint='/opt/bioreason-attempt2',projection='/opt/bioreason-attempt2/dna_projection.pt',
                    control_checkpoint='/opt/bioreason-attempt2-random',control_projection='/opt/bioreason-attempt2-random/dna_projection.pt')
    else:
        item.update(checkpoint='checkpoints/runtime',projection=f'attempts/attempt{attempt}/applied/dna_projection.pt',
                    control_checkpoint='checkpoints/runtime',control_projection=f'attempts/attempt{attempt}/random_applied/dna_projection.pt')
    accepted.append(item)
plan={'created_at_utc':datetime.now(timezone.utc).isoformat(),'all_attempts_closed':True,
      'accepted':accepted,'dispositions':dispositions,
      'policy':'Every dev/guard-qualified attempt is included. Rejected edits receive no held-out/full model evaluation. No attempts remain for revision after freezing.'}
target.write_text(json.dumps(plan,indent=2))
print(json.dumps(plan,indent=2))
