"""Compare cached-input construction to the upstream processor, without Qwen inference."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/bio-posttrain/BioReason"))
from wsp.model_inputs import InputBuilder
from bioreason.models.evo2_tokenizer import Evo2Tokenizer
from bioreason.models.dl.processing_dl import DLProcessor
from vortex.model.tokenizer import CharLevelTokenizer
from eval import load_rows, populations

builder = InputBuilder()
dna_tokenizer = Evo2Tokenizer(CharLevelTokenizer(512))
processor = DLProcessor(tokenizer=builder.tokenizer, dna_tokenizer=dna_tokenizer)
checked = 0
for row in populations(load_rows())["dev"]:
    keys = builder.manifest["references"][row["example_id"]]["intact"]
    if not all((ROOT / f"cache/evo2_raw/{key}.pt").exists() for key in keys):
        continue
    sequences = [builder.manifest["sequences"][key] for key in keys]
    messages = [{"role": "user", "content": [{"type": "dna", "text": None}, {"type": "dna", "text": None}, {"type": "text", "text": row["question"].strip()}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    upstream = processor(text=[text], batch_dna_sequences=[sequences], return_tensors="pt", add_special_tokens=False, max_length_text=1280, max_length_dna=2048)
    ids, _, mask, _, _ = builder.build(row)
    if not torch.equal(ids.cpu(), upstream["input_ids"][0]):
        raise RuntimeError("Prompt token IDs differ from upstream preprocessing.")
    for index, key in enumerate(keys):
        cached = torch.load(ROOT / f"cache/evo2_raw/{key}.pt", weights_only=True)["input_ids"][0]
        upstream_ids = upstream["dna_tokenized"]["input_ids"][index]
        valid = int(upstream["dna_tokenized"]["attention_mask"][index].sum())
        if not torch.equal(cached, upstream_ids[:valid]):
            raise RuntimeError("Cached Evo2 token IDs differ from the upstream processor.")
    checked += 1
    if checked >= 8:
        break
if checked == 0:
    raise RuntimeError("No complete dev cache pairs available yet.")
print(json.dumps({"checked_dev_queries": checked, "prompt_ids_match_upstream": True, "evo2_ids_match_upstream": True}))
