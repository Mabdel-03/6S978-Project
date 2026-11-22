"""Verify the realized ablation/control on all selected embedding rows."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from safetensors import safe_open
from apply_delta import file_hash
from wsp.edits import norm64

parser=argparse.ArgumentParser()
parser.add_argument('--delta',required=True)
parser.add_argument('--checkpoint',required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
proposal=json.loads((ROOT/'attempts/attempt2/proposal.json').read_text())
ids=proposal['token_ids']
name='model.embed_tokens.weight'
def selected_rows(folder):
    for shard in sorted(Path(folder).glob('*.safetensors')):
        with safe_open(shard,framework='pt',device='cpu') as f:
            if name in f.keys():
                value=f.get_slice(name)
                return torch.stack([value[i:i+1][0] for i in ids]).float()
    raise RuntimeError('Input embedding tensor not found.')
before=selected_rows(ROOT/'checkpoints/runtime')
after=selected_rows(args.checkpoint)
expected=torch.load(args.delta,map_location='cpu',weights_only=True)[name][ids]
actual=after-before
if not torch.equal(actual,expected):
    raise RuntimeError('Realized quantized edit differs from its exact intended update.')
runtime_actual=after.to(torch.bfloat16).float()-before.to(torch.bfloat16).float()
if not torch.equal(runtime_actual,expected.to(torch.bfloat16).float()):
    raise RuntimeError('Runtime BF16 update differs from the rounded intended update.')
count=int(torch.count_nonzero(actual))
if count!=proposal['changed_values']:
    raise RuntimeError('Realized support count differs from the proposal.')
result={'changed_values':count,'realized_frobenius_norm':float(norm64(actual)),
        'runtime_bf16_changed_values':int(torch.count_nonzero(runtime_actual)),
        'runtime_bf16_frobenius_norm':float(norm64(runtime_actual)),
        'stored_update_exact':True,'runtime_update_equals_bf16_delta':True,
        'delta_sha256':file_hash(args.delta)}
target=Path(args.output)
if target.exists():
    raise RuntimeError('Refusing to replace an edit verification record.')
target.write_text(json.dumps(result,indent=2))
print(json.dumps(result))
