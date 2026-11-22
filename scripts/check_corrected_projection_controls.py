"""Check actual projector support/norm matching before any edit evaluation."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from wsp.edits import stored_delta,gaussian_control,norm64,add_update
torch.set_num_threads(2)
s=torch.load(ROOT/'checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
m=torch.load(ROOT/'runs/diagnosis/cached_projected_centroid.pt',map_location='cpu',weights_only=True)
v=torch.load(ROOT/'runs/diagnosis/contrast_basis.pt',map_location='cpu',weights_only=True)
u,mu=v['basis'],v['projected_mean']
edits={1:{'bias':-m['projected_mean'].float()},
       3:{'weight':stored_delta(s['weight'],u@(u.T@s['weight'].float())),
          'bias':stored_delta(s['bias'],u@(u.T@(s['bias'].float()-mu)))}}
report={}
for attempt,delta in edits.items():
    generator=torch.Generator().manual_seed(0)
    counts=0
    records={}
    for name,value in delta.items():
        control,steps=gaussian_control(value,s[name],generator)
        main_real=add_update(s[name],value).double()-s[name].double()
        random_real=add_update(s[name],control).double()-s[name].double()
        assert torch.equal(main_real!=0,random_real!=0)
        assert torch.allclose(norm64(main_real),norm64(random_real),rtol=1e-6,atol=1e-7)
        counts+=int(torch.count_nonzero(main_real))
        records[name]={'stored_changed_values':int(torch.count_nonzero(main_real)),
                       'candidate_stored_norm':float(norm64(main_real)),
                       'control_stored_norm':float(norm64(random_real)),
                       'relative_norm_error':float(abs(norm64(main_real)-norm64(random_real))/norm64(main_real)),
                       'control_minimum_steps':steps}
    report[str(attempt)]={'stored_changed_values':counts,'tensors':records,
                         'candidate_delta_norm':float(torch.sqrt(sum(norm64(d).square() for d in delta.values())))}
    p=json.loads((ROOT/f'attempts/attempt{attempt}/proposal.json').read_text())
    assert counts==p['changed_values']
destination=ROOT/'runs/diagnosis/projection_rounding_corrected.json'
destination.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
