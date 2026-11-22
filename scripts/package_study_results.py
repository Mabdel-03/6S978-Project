"""Package study results and deltas, excluding raw cache and large checkpoints."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
target=Path('/tmp/bioreason_primary_results.tar.gz')
if target.exists():
    raise RuntimeError('Refusing to replace an existing completed-results archive.')
def included(info):
    name=info.name
    if '__pycache__' in name:
        return None
    if name.endswith('.features.npz') and not name.endswith(('.intact.features.npz','reference_probe_165.features.npz')):
        return None
    if name.startswith('runs/baseline_guard/') and name.endswith('.jsonl'):
        return None
    if 'guard_predictions' in name:
        return None
    return info

paths=['attempts','apply_delta.py','eval.py','wsp','scripts','frozen_eval.json','frozen_candidates.json','forward_pass_log.jsonl','runs/encoder_forward_log.jsonl',
       'runs/baseline','runs/baseline_dev','runs/baseline_guard','runs/attempt1','runs/attempt2','runs/attempt3',
       'runs/diagnosis','runs/final','runs/runtime_restored.json','runs/gpu_requirements_current.lock',
       'runs/forward_budget_audit.json','runs/cache_provenance_audit.json',
       'runs/baseline.log','runs/probes_job.log','runs/diagnosis.log','runs/answer_attention.log',
       'runs/attempt1.log','runs/attempt2.log','runs/attempt3.log','runs/final.log']
with tarfile.open(target,'w:gz',compresslevel=5) as archive:
    for name in paths:
        path=ROOT/name
        if path.exists():
            print(f'Packaging {name}',flush=True)
            archive.add(path,arcname=name,filter=included)
    for name in ('bioreason-attempt2','bioreason-attempt2-random'):
        path=Path('/opt')/name/'applied_delta.json'
        if path.exists():
            archive.add(path,arcname=f'attempts/attempt2/{name}_applied_delta.json')
digest=hashlib.sha256()
with target.open('rb') as stream:
    for block in iter(lambda:stream.read(8*1024*1024),b''):
        digest.update(block)
receipt={'archive_path':str(target),'bytes':target.stat().st_size,'sha256':digest.hexdigest(),
         'raw_evo2_cache_included':False,'large_qwen_checkpoints_included':False,
         'guard_individual_predictions_included':False}
(ROOT/'runs/primary_results_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
