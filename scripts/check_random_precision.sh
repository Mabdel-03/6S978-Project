#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
import json,torch
from pathlib import Path
from safetensors import safe_open
p=json.loads(Path('attempts/attempt2/proposal.json').read_text())
for path in Path('checkpoints/runtime').glob('*.safetensors'):
    with safe_open(path,framework='pt',device='cpu') as f:
        if 'model.embed_tokens.weight' in f.keys():
            v=f.get_slice('model.embed_tokens.weight')
            x=torch.stack([v[i:i+1][0] for i in p['token_ids']])
            break
signs=torch.randint(0,2,x.shape,generator=torch.Generator().manual_seed(0)).float()*2-1
update=x.float().abs()*signs
realized=(x.float()+update).to(torch.bfloat16).float()-x.to(torch.bfloat16).float()
assert torch.equal(realized,update.to(torch.bfloat16).float())
assert int(torch.count_nonzero(realized))==p['changed_values']
assert torch.equal(realized.square(),x.to(torch.bfloat16).float().square())
print(json.dumps({'rademacher_control_exact_after_bf16_quantization':True,'changed_values':int(torch.count_nonzero(realized)),'storage_dtype':str(x.dtype),'runtime_dtype':'torch.bfloat16'}))
PY
