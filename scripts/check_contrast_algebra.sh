#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
OMP_NUM_THREADS=2 venv/bin/python - <<'PY'
import json,torch
from pathlib import Path
s=torch.load('checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
m=torch.load('runs/diagnosis/contrast_basis.pt',map_location='cpu',weights_only=True)
u,mu=m['basis'].float(),m['projected_mean'].float()
w,b=s['weight'].float(),s['bias'].float()
x=torch.randn((1920,5),generator=torch.Generator().manual_seed(0))
dw=u@(u.T@w)
db=u@(u.T@(b-mu))
old=w@x+b[:,None]
new=(w+dw)@x+(b+db)[:,None]
expected=old+u@(u.T@(old-mu[:,None]))
assert torch.allclose(new,expected,atol=1e-5,rtol=1e-5)
test=torch.randn((2048,5),generator=torch.Generator().manual_seed(1))
parallel=u@(u.T@test)
orthogonal=test-parallel
parallel_after=parallel+u@(u.T@parallel)
orthogonal_after=orthogonal+u@(u.T@orthogonal)
assert torch.allclose(parallel_after,2*parallel,atol=1e-5,rtol=1e-5)
assert torch.allclose(orthogonal_after,orthogonal,atol=1e-5,rtol=1e-5)
r={'affine_composition_max_abs_error':float((new-expected).abs().max()),
   'difference_span_doubled':True,'orthogonal_components_unchanged':True,'neural_forwards':0}
Path('runs/diagnosis/contrast_algebra_check.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r))
PY
