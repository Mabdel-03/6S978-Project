"""One predeclared, label-free ablation of original gene-token embedding rows."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from safetensors import safe_open
from apply_delta import file_hash,tensor_hash
from scripts.freeze_candidates import verify_harness
from wsp.edits import norm64

verify_harness()
baseline=json.loads((ROOT/'runs/baseline/all_metrics.json').read_text())['overall']
if abs(baseline['intact_accuracy']-.823)>.01 or abs(baseline['shuffled_accuracy_mean']-.814)>.01:
    raise RuntimeError('Both baseline replication gates must pass before editing.')
folder=ROOT/'attempts/attempt2'
proposal_path=folder/'proposal.json'
proposal=json.loads(proposal_path.read_text())
if proposal['label_fitted'] is not False or proposal['tensors']!=['model.embed_tokens.weight']:
    raise RuntimeError('This predeclared edit changes only input embedding rows.')
statistics=ROOT/proposal['source_statistics']
if file_hash(statistics)!=proposal['source_statistics_sha256']:
    raise RuntimeError('Dev-only source statistics differ from the proposal.')
stats=json.loads(statistics.read_text())
ids=sorted({i for values in stats['gene_token_ids'].values() for i in values})
if ids!=proposal['token_ids'] or stats['population']!='dev':
    raise RuntimeError('Token support differs from the predeclared dev-only set.')
target=folder/'delta.pt'
if target.exists():
    raise RuntimeError('Attempt delta already exists; refusing replacement.')
name='model.embed_tokens.weight'
original=None
for shard in sorted((ROOT/'checkpoints/runtime').glob('*.safetensors')):
    with safe_open(shard,framework='pt',device='cpu') as f:
        if name in f.keys():
            original=f.get_tensor(name)
            break
if original is None:
    raise RuntimeError('Original input embedding tensor not found.')
delta=torch.zeros(original.shape,dtype=torch.float32)
delta[ids]=-original[ids].float()
changed=int(torch.count_nonzero(delta))
norm=float(norm64(delta))
if changed!=proposal['changed_values'] or not math.isclose(norm,proposal['predicted_delta_frobenius_norm'],rel_tol=1e-6):
    raise RuntimeError('Edit size or norm differs from the predeclared ablation.')
torch.save({name:delta},target)
metadata={'attempt':2,'label_fitted':False,'created_at_utc':datetime.now(timezone.utc).isoformat(),
          'proposal_sha256':file_hash(proposal_path),'statistics_sha256':file_hash(statistics),
          'delta_sha256':file_hash(target),'original_tensor_sha256':{name:tensor_hash(original)},
          'original_projection_sha256':file_hash(ROOT/'checkpoints/original/dna_projection.pt'),
          'tensors':{name:list(delta.shape)},'changed_values':changed,
          'total_model_and_projector_values':proposal['total_model_and_projector_values'],
          'percentage_changed':proposal['percentage_changed'],'frobenius_norm':norm,
          'derivation':proposal['derivation'],'token_ids':ids}
target.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
