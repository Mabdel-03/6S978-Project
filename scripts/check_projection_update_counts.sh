#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 venv/bin/python - <<'PY'
import json,torch
from pathlib import Path
torch.set_num_threads(2)
original=torch.load('checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
m=torch.load('runs/diagnosis/cached_projected_centroid.pt',map_location='cpu',weights_only=True)
v=torch.load('runs/diagnosis/contrast_basis.pt',map_location='cpu',weights_only=True)
u,mu=v['basis'],v['projected_mean']
edits={1:{'bias':-m['projected_mean'].float()},
       3:{'weight':u@(u.T@original['weight'].float()),'bias':u@(u.T@(original['bias'].float()-mu))}}
output={}
for attempt,delta in edits.items():
    generator=torch.Generator().manual_seed(0)
    result={}
    for name,value in delta.items():
        mask=value!=0
        control=torch.zeros_like(value)
        control[mask]=torch.randn((int(mask.sum()),),generator=generator)
        control*=value.norm()/control.norm()
        result[name]={}
        for role,update in (('candidate',value),('random',control)):
            before=original[name].float()
            after=(before+update).to(original[name].dtype)
            actual=after.float()-before
            runtime=after.to(torch.bfloat16).float()-original[name].to(torch.bfloat16).float()
            result[name][role]={'intended_nonzero':int(torch.count_nonzero(update)),
                'stored_changed_values':int(torch.count_nonzero(actual)),
                'runtime_bf16_changed_values':int(torch.count_nonzero(runtime)),
                'intended_norm':float(update.norm()),'stored_update_norm':float(actual.norm()),
                'runtime_bf16_update_norm':float(runtime.norm())}
    output[str(attempt)]=result
Path('runs/diagnosis/projection_rounding_preflight.json').write_text(json.dumps(output,indent=2))
print(json.dumps(output,indent=2))
PY
