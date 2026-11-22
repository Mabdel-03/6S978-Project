"""Weight/activation algebra on original cached dev features, with no forward."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from eval import load_rows,populations
from apply_delta import file_hash

rows=populations(load_rows())['dev']
source=ROOT/'runs/baseline_rtx6000_interrupted/predictions.intact.features.npz'
expected='9293fa20bbcf36f566cb79fc21e5992fdacd59b85613619cbf40c8ea63e70667'
if file_hash(source)!=expected:
    raise RuntimeError('Original activation archive differs from its hash.')
saved=np.load(source)
lookup={str(eid):i for i,eid in enumerate(saved['ids'])}
seen=set()
pairs=[]
for row in rows:
    if row['genome_id'] not in seen:
        seen.add(row['genome_id'])
        pairs.append(saved['projected'][lookup[row['example_id']]].reshape(2,-1))
pairs=np.array(pairs,dtype=np.float64)
difference=pairs[:,1]-pairs[:,0]
_,singular,vh=np.linalg.svd(difference,full_matrices=False)
rank=int(np.sum(singular>max(difference.shape)*np.finfo(np.float64).eps*singular[0]))
basis=torch.from_numpy(vh[:rank].T.copy()).float()
state=torch.load(ROOT/'checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
moments=torch.load(ROOT/'runs/diagnosis/cached_projected_centroid.pt',map_location='cpu',weights_only=True)
weight,bias=state['weight'].float(),state['bias'].float()
# Prospective matrix composition only: no delta file or checkpoint is written.
weight_update=basis@(basis.T@weight)
bias_update=basis@(basis.T@(bias-moments['projected_mean'].float()))
report={'source_features_sha256':expected,'dev_genomes':len(seen),'contrast_rank':rank,
        'singular_values':singular.tolist(),'top_direction_energy':float(singular[0]**2/np.sum(singular**2)),
        'contrast_norm_quantiles_05_50_95':np.quantile(np.linalg.norm(difference,axis=1),[.05,.5,.95]).tolist(),
        'mutation_to_genome_variation_energy':float(np.mean(np.sum(difference**2,axis=1))/np.mean(np.sum((pairs.mean(1)-pairs.mean((0,1)))**2,axis=1))),
        'changed_values':int(torch.count_nonzero(weight_update)+torch.count_nonzero(bias_update)),
        'predicted_delta_frobenius_norm':float(torch.sqrt(weight_update.square().sum()+bias_update.square().sum())),
        'original_projection_dtype':{k:str(v.dtype) for k,v in state.items()},
        'original_projection_sha256':file_hash(ROOT/'checkpoints/original/dna_projection.pt'),
        'derivation':'Affine map y -> mu + (I+UU^T)(y-mu), with U spanning all 37 unlabeled dev reference/variant mean differences.',
        'label_use':'None; only paired input roles, original projection weights and dev activation moments.',
        'additional_neural_forwards':0}
destination=ROOT/'runs/diagnosis/contrast_statistics.json'
if destination.exists():
    raise RuntimeError('Contrast read already recorded.')
destination.write_text(json.dumps(report,indent=2))
torch.save({'basis':basis,'projected_mean':moments['projected_mean'].float(),'n_genomes':len(seen)},ROOT/'runs/diagnosis/contrast_basis.pt')
print(json.dumps(report,indent=2))
