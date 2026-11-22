#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export OMP_NUM_THREADS=4 TORCHDYNAMO_DISABLE=0 BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1
export TORCHINDUCTOR_CACHE_DIR=/opt/bioreason-inductor-cache
venv/bin/python - <<'PY'
from pathlib import Path
import sys,time,json
sys.path.insert(0,str(Path.cwd()))
import torch
from transformers import AutoModelForCausalLM,GenerationConfig,StaticCache,CompileConfig
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from eval import load_rows,populations
builder=InputBuilder()
rows=populations(load_rows())['dev'][:12]
parts=[builder.build(row)[:2] for row in rows]
width=max(len(ids) for ids,_ in parts)
ids=torch.full((len(rows),width),151643,device='cuda',dtype=torch.long)
embeds=torch.zeros((len(rows),width,2048),device='cuda',dtype=torch.bfloat16)
mask=torch.zeros_like(ids)
for i,(token_ids,values) in enumerate(parts):
    ids[i,-len(token_ids):]=token_ids; embeds[i,-len(token_ids):]=values; mask[i,-len(token_ids):]=1
model=AutoModelForCausalLM.from_pretrained('checkpoints/runtime',dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
model.requires_grad_(False)
cache=StaticCache(config=model.config,max_cache_len=8192)
generation=GenerationConfig(do_sample=False,max_new_tokens=32,pad_token_id=151643,eos_token_id=[151645,151643],compile_config=CompileConfig(mode='reduce-overhead',fullgraph=True))
results={}
for label in ['compile_warmup','compiled_timed']:
    with torch.inference_mode():
        cache.reset()
    torch.cuda.synchronize(); start=time.monotonic()
    with ForwardLog(Path.cwd()).run(phase='diagnosis',population='dev',condition='setup_'+label,n_queries=len(rows),attempt=1,purpose='Static-cache compile throughput check; no accuracy scoring'):
        with torch.inference_mode():
            out=model.generate(input_ids=ids,inputs_embeds=embeds,attention_mask=mask,past_key_values=cache,generation_config=generation,use_model_defaults=False,do_sample=False)
    torch.cuda.synchronize()
    results[label]={'seconds':time.monotonic()-start,'new_token_columns':out.shape[1]-width}
    print(json.dumps({label:results[label]}),flush=True)
Path('runs/compile_benchmark.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
PY
