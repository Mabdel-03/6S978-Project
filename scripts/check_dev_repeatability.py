"""Require matched original dev inputs and parsed predictions before editing."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval import load_rows,populations,label_of

def intact(path):
    result={}
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r['condition']=='intact':
            if r['example_id'] in result:
                raise RuntimeError('Duplicate intact dev prediction.')
            result[r['example_id']]=r
    return result
folder=ROOT/'runs/baseline_dev'
before=intact(folder/'predictions.jsonl')
after=intact(folder/'repeat_intact.jsonl')
ids={r['example_id'] for r in populations(load_rows())['dev']}
if set(before)!=ids or set(after)!=ids:
    raise RuntimeError('Repeatability check requires the same complete dev cohort.')
labels=json.loads((ROOT/'data/labels.json').read_text())
input_keys=('text_token_sha256','dna_tensor_sha256','dna_sequence_sha256','n_prompt_tokens')
same_input=sum(all(before[e][k]==after[e][k] for k in input_keys) for e in ids)
same_raw=sum(before[e]['raw']==after[e]['raw'] for e in ids)
same_label=sum(label_of(before[e]['raw'],labels)==label_of(after[e]['raw'],labels) for e in ids)
report={'n':len(ids),'identical_input_hashes':same_input,'identical_visible_generations':same_raw,
        'identical_parsed_labels':same_label,'required_for_editing':'All input hashes and parsed labels must reproduce; raw text differences are reported.',
        'passes':same_input==len(ids) and same_label==len(ids)}
(folder/'repeatability.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
if not report['passes']:
    raise RuntimeError('Original dev inputs or label predictions do not reproduce; stop before editing.')
