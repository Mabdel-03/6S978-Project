"""Verify saved projector tensors, support and norms before model evaluation."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from wsp.edits import add_update,norm64
from apply_delta import file_hash

parser=argparse.ArgumentParser()
parser.add_argument('--delta',required=True)
parser.add_argument('--projection',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--match')
args=parser.parse_args()
original=torch.load(ROOT/'checkpoints/original/dna_projection.pt',map_location='cpu',weights_only=True)
edited=torch.load(args.projection,map_location='cpu',weights_only=True)
delta=torch.load(args.delta,map_location='cpu',weights_only=True)
metadata=json.loads(Path(args.delta).with_suffix('.json').read_text())
if file_hash(args.delta)!=metadata['delta_sha256']:
    raise RuntimeError('Delta checksum differs from its metadata.')
report={'delta_sha256':metadata['delta_sha256'],'projection_sha256':file_hash(args.projection),'tensors':{}}
for name,before in original.items():
    key='dna_projection.'+name
    if key not in delta:
        if not torch.equal(before,edited[name]):
            raise RuntimeError('Unintended projector tensor change.')
        continue
    if not torch.equal(edited[name],add_update(before,delta[key])):
        raise RuntimeError('Saved projector does not implement its recorded delta.')
    actual=edited[name].double()-before.double()
    runtime=edited[name].to(torch.bfloat16).double()-before.to(torch.bfloat16).double()
    report['tensors'][key]={'stored_changed_values':int(torch.count_nonzero(actual)),
                          'stored_update_norm':float(norm64(actual)),
                          'runtime_bf16_changed_values':int(torch.count_nonzero(runtime)),
                          'runtime_bf16_update_norm':float(norm64(runtime))}
count=sum(v['stored_changed_values'] for v in report['tensors'].values())
if count!=metadata['changed_values']:
    raise RuntimeError('Actual stored parameter count differs from the recorded edit.')
report['stored_changed_values']=count
if args.match:
    reference=json.loads(Path(args.match).read_text())
    if set(report['tensors'])!=set(reference['tensors']):
        raise RuntimeError('Control tensor support differs from its candidate.')
    for key,value in report['tensors'].items():
        old=reference['tensors'][key]
        if value['stored_changed_values']!=old['stored_changed_values'] or abs(value['stored_update_norm']-old['stored_update_norm'])>1e-7+1e-6*old['stored_update_norm']:
            raise RuntimeError('Applied control support/norm differs from the candidate.')
    report['applied_support_and_norm_matched']=True
target=Path(args.output)
if target.exists():
    raise RuntimeError('Refusing to replace an applied-edit verification record.')
target.write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
