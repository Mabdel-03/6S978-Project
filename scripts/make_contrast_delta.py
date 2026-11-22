"""One predeclared affine amplification of unlabeled dev allele directions."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from apply_delta import file_hash
from scripts.freeze_candidates import verify_harness
from wsp.edits import stored_delta,norm64

torch.set_num_threads(2)
verify_harness()
baseline=json.loads((ROOT/'runs/baseline/all_metrics.json').read_text())['overall']
if abs(baseline['intact_accuracy']-.823)>.01 or abs(baseline['shuffled_accuracy_mean']-.814)>.01:
    raise RuntimeError('Both baseline replication gates must pass before editing.')
folder=ROOT/'attempts/attempt3'
proposal_path=folder/'proposal.json'
p=json.loads(proposal_path.read_text())
if p['label_fitted'] is not False or p['tensors']!=['dna_projection.weight','dna_projection.bias']:
    raise RuntimeError('This label-free edit changes only the original DNA projector.')
for path_key,hash_key in (('source_statistics','source_statistics_sha256'),('source_basis','source_basis_sha256')):
    if file_hash(ROOT/p[path_key])!=p[hash_key]:
        raise RuntimeError('Predeclared source artifact changed.')
projection=ROOT/'checkpoints/original/dna_projection.pt'
if file_hash(projection)!=p['original_projection_sha256']:
    raise RuntimeError('Original projection hash mismatch.')
stats=json.loads((ROOT/p['source_statistics']).read_text())
if stats['source_features_sha256']!=p['source_features_sha256']:
    raise RuntimeError('Dev activation source differs from the proposal.')
moments=torch.load(ROOT/p['source_basis'],map_location='cpu',weights_only=True)
u,mean=moments['basis'].float(),moments['projected_mean'].float()
if u.shape!=(2048,37) or moments['n_genomes']!=37 or not torch.allclose(u.T@u,torch.eye(37),atol=1e-5,rtol=1e-5):
    raise RuntimeError('Expected an orthonormal basis of all 37 dev differences.')
state=torch.load(projection,map_location='cpu',weights_only=True)
delta={'dna_projection.weight':stored_delta(state['weight'],u@(u.T@state['weight'].float())),
       'dna_projection.bias':stored_delta(state['bias'],u@(u.T@(state['bias'].float()-mean)))}
changed=sum(int(torch.count_nonzero(v)) for v in delta.values())
norm=float(torch.sqrt(sum(norm64(v).square() for v in delta.values())))
if changed!=p['changed_values'] or not math.isclose(norm,p['predicted_delta_frobenius_norm'],rel_tol=1e-6):
    raise RuntimeError('Analytical edit differs from the predeclared size or norm.')
target=folder/'delta.pt'
if target.exists():
    raise RuntimeError('Attempt delta already exists; refusing replacement.')
torch.save(delta,target)
metadata={'attempt':3,'label_fitted':False,'created_at_utc':datetime.now(timezone.utc).isoformat(),
          'proposal_sha256':file_hash(proposal_path),'statistics_sha256':p['source_statistics_sha256'],
          'basis_sha256':p['source_basis_sha256'],'original_projection_sha256':p['original_projection_sha256'],
          'delta_sha256':file_hash(target),'changed_values':changed,
          'total_model_and_projector_values':p['total_model_and_projector_values'],
          'percentage_changed':p['percentage_changed'],'frobenius_norm':norm,
          'tensors':{k:list(v.shape) for k,v in delta.items()},'derivation':p['derivation']}
target.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
