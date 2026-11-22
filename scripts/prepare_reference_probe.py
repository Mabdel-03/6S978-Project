"""Mean-pool existing intact Evo2 cache for the separate 165-row reference probe."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from eval import load_rows
from apply_delta import file_hash

torch.set_num_threads(2)
rows=sorted((r for r in load_rows() if r['genome_dependent']),key=lambda r:r['example_id'])
manifest=json.loads((ROOT/'data/private/cache_manifest.json').read_text())
destination=ROOT/'runs/baseline/reference_probe_165.features.npz'
if destination.exists():
    raise RuntimeError('Reference feature summaries already exist.')
pooled={}
raw=[]
for row in rows:
    pair=[]
    for key in manifest['references'][row['example_id']]['intact']:
        if key not in pooled:
            record=torch.load(ROOT/f'cache/evo2_raw/{key}.pt',map_location='cpu',weights_only=True)
            if record['sequence_sha256']!=key or record['layer']!='blocks.20.mlp.l3':
                raise RuntimeError('Frozen cache identity mismatch.')
            value=record['embedding']
            if value.ndim!=2 or value.shape[1]!=1920:
                raise RuntimeError('Unexpected Evo2 feature shape.')
            pooled[key]=value.float().mean(0).numpy()
        pair.append(pooled[key])
    raw.append(pair)
source=ROOT/'runs/baseline/predictions.intact.features.npz'
projected=np.load(source)
lookup={str(eid):i for i,eid in enumerate(projected['ids'])}
np.savez_compressed(destination,ids=np.array([r['example_id'] for r in rows]),raw=np.array(raw),
                    projected=projected['projected'][[lookup[r['example_id']] for r in rows]].reshape(len(rows),2,2048))
report={'queries':len(rows),'genomes':len({r['genome_id'] for r in rows}),'cached_sequences_read':len(pooled),
        'new_evo2_forwards':0,'new_qwen_forwards':0,'pooling':'Float32 token means of the existing BF16 frozen-cache values.',
        'original_projection_features_sha256':file_hash(source),'reference_features_sha256':file_hash(destination)}
(ROOT/'runs/baseline/reference_probe_165_provenance.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
