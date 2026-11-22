"""Inspect only dev gene-token embeddings and usage, without a model forward."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from eval import load_rows,populations

rows=populations(load_rows())['dev']
tokenizer=AutoTokenizer.from_pretrained(ROOT/'checkpoints/runtime')
genes=sorted({row['gene'] for row in rows})
per_gene={}
for gene in genes:
    text=f'effect of this {gene} allele'
    lo=text.index(gene)
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    per_gene[gene]=[i for i,(a,b) in zip(encoded['input_ids'],encoded['offset_mapping']) if a<lo+len(gene) and b>lo]
ids=sorted({i for values in per_gene.values() for i in values})
mat=None
for shard in sorted((ROOT/'checkpoints/runtime').glob('*.safetensors')):
    with safe_open(shard,framework='pt',device='cpu') as f:
        if 'model.embed_tokens.weight' in f.keys():
            s=f.get_slice('model.embed_tokens.weight')
            mat=torch.stack([s[i:i+1][0] for i in ids])
            break
if mat is None:
    raise RuntimeError('Embedding tensor not found.')
question_fraction=sum(bool(set(tokenizer(r['question'],add_special_tokens=False)['input_ids'])&set(ids)) for r in rows)/len(rows)
report={'population':'dev','queries':len(rows),'genes':genes,'gene_token_ids':per_gene,
        'tokens':{str(i):{'text':tokenizer.decode([i]),'embedding_norm':float(v.float().norm())} for i,v in zip(ids,mat)},
        'dev_question_fraction_with_selected_tokens':question_fraction,
        'values_if_all_rows_ablated':int(torch.count_nonzero(mat)),
        'label_use':'None: only dev gene metadata, tokenizer and original input embedding weights.',
        'additional_neural_forwards':0}
destination=ROOT/'runs/diagnosis/dev_gene_tokens.json'
if destination.exists():
    raise RuntimeError('Read already recorded.')
destination.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
