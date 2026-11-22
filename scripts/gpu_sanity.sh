#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1
venv/bin/python - <<'PY'
import inspect
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / 'vendor/bio-posttrain/BioReason'))
from bioreason.models.dl.chat_template_dl import CHAT_TEMPLATE
from wsp.runtime import ForwardLog
from eval import load_rows, populations

row = populations(load_rows())['dev'][0]
tokenizer = AutoTokenizer.from_pretrained('checkpoints/runtime')
tokenizer.chat_template = CHAT_TEMPLATE
content = [{'type':'dna','text':None},{'type':'dna','text':None},{'type':'text','text':row['question'].strip()}]
text = tokenizer.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
text = text.replace('<|dna_pad|>', '<|dna_pad|>' * 2048)
ids = tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids'].to('cuda')
model = AutoModelForCausalLM.from_pretrained('checkpoints/runtime',dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
model.requires_grad_(False)
seen=[]
hook = model.model.layers[0].register_forward_hook(lambda module,args,value: seen.append(tuple((value[0] if isinstance(value,tuple) else value).shape)))
with ForwardLog(Path.cwd()).run(phase='diagnosis',population='dev',condition='setup_zero_dna',n_queries=1,attempt=1,purpose='Two-token generation plumbing check; no accuracy scoring'):
    with torch.inference_mode():
        embeds=model.get_input_embeddings()(ids)
        embeds[ids == tokenizer.convert_tokens_to_ids('<|dna_pad|>')] = 0
        result=model.generate(input_ids=ids,inputs_embeds=embeds,attention_mask=torch.ones_like(ids),generation_config=GenerationConfig(do_sample=False,max_new_tokens=2,pad_token_id=151643,eos_token_id=[151645,151643]),use_model_defaults=False,do_sample=False,temperature=1.0,top_p=1.0,top_k=0,return_dict_in_generate=True,output_scores=True)
        generated=result.sequences
        greedy_verified=all(generated[0,ids.shape[1]+i].item() == score[0].argmax().item() for i,score in enumerate(result.scores))
hook.remove()
assert greedy_verified
print(json.dumps({'input_shape':list(ids.shape),'output_shape':list(generated.shape),'first_layer_shapes':seen,'prompt_echo_in_output':generated.shape[1] == ids.shape[1]+2,'greedy_argmax_verified':greedy_verified}))
PY
