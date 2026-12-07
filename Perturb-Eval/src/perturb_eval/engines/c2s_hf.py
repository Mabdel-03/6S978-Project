"""C2S HF reference worker (pe-vllm env: torch + transformers); G5 official example + HF-vs-vLLM greedy parity.

Modes
-----
celltype  The model card's "Running the model on predictive tasks" example: the cell-type prompt (card wording) for a
          supplied cell sentence, ``tokenizer(prompt)`` with the tokenizer's default special tokens, greedy
          ``generate(max_new_tokens=20)``, answer = text after the prompt. Input JSONL {id, sentence, organism};
          output JSONL {id, prompt, answer, n_new_tokens}.
prompts   HF greedy generations for a JSONL of {id, prompt} (the adapter's exact tutorial-10 prompts) at batch 1
          (no padding: the reference is exactly the card's single-prompt call), budget = 4 x genes + 32 capped by
          the 8,192-token context, as the adapter. Output JSONL {id, text, n_new_tokens, n_prompt_tokens, finish}.

Loads the LOCKED snapshot offline, bfloat16 (the card loads float32 by default; bf16 is the served dtype and the
comparison is HF-bf16 vs vLLM-bf16 on identical prompts).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

CARD_CELLTYPE = ("The following is a list of {num_genes} gene names ordered by descending expression level in a "
                 "{organism} cell. Your task is to give the cell type which this cell belongs to based on its gene "
                 "expression.\nCell sentence: {cell_sentence}.\nThe cell type corresponding to these genes is:")


def _load(snapshot: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    return tok, model


def _greedy(tok, model, prompt: str, max_new: int) -> dict:
    import torch

    enc = tok(prompt, return_tensors="pt").to(model.device)
    n_in = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id
                             if tok.pad_token_id is not None else tok.eos_token_id)
    new = out[0, n_in:].tolist()
    eos = tok.eos_token_id
    stop = next((i for i, t in enumerate(new) if t == eos), None)
    gen = new[:stop] if stop is not None else new
    return {"text": tok.decode(gen, skip_special_tokens=True), "n_new_tokens": len(gen), "n_prompt_tokens": n_in,
            "finish": "stop" if stop is not None else "length"}


def celltype(snapshot: str, inp: Path, out: Path) -> dict:
    tok, model = _load(snapshot)
    rows = [json.loads(x) for x in inp.read_text().splitlines() if x.strip()]
    res = []
    for r in rows:
        words = r["sentence"].split()
        prompt = CARD_CELLTYPE.format(num_genes=len(words), organism=r.get("organism", "Homo sapiens"),
                                      cell_sentence=" ".join(words))
        g = _greedy(tok, model, prompt, 20)
        res.append({"id": r["id"], "prompt": prompt, "answer": g["text"].strip(), "n_new_tokens": g["n_new_tokens"],
                    "n_prompt_tokens": g["n_prompt_tokens"]})
    out.write_text("".join(json.dumps(x) + "\n" for x in res))
    return {"mode": "celltype", "n": len(res), "answers": [x["answer"] for x in res]}


def prompts(snapshot: str, inp: Path, out: Path, max_model_len: int) -> dict:
    from perturb_eval.models import c2s

    tok, model = _load(snapshot)
    rows = [json.loads(x) for x in inp.read_text().splitlines() if x.strip()]
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()}
    t0 = time.time()
    with open(out, "a") as f:
        for k, r in enumerate(rows):
            if r["id"] in done:
                continue
            n_genes = int(re.search(r"cell sentence of (\d+) expressed genes", r["prompt"]).group(1))
            n_prompt = len(tok(r["prompt"])["input_ids"])
            budget = c2s.max_new_tokens(n_genes, n_prompt, max_model_len)
            if budget < c2s.MIN_NEW_TOKENS:
                g = {"text": "", "n_new_tokens": 0, "n_prompt_tokens": n_prompt, "finish": "prompt_too_long"}
            else:
                g = _greedy(tok, model, r["prompt"], budget)
            f.write(json.dumps({"id": r["id"], "max_tokens": budget, **g}) + "\n")
            f.flush()
            print(f"[c2s-hf] {k + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    return {"mode": "prompts", "n": len(rows), "wall_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["celltype", "prompts"])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args(argv)
    if a.mode == "celltype":
        rec = celltype(a.snapshot, Path(a.inp), Path(a.out))
    else:
        rec = prompts(a.snapshot, Path(a.inp), Path(a.out), a.max_model_len)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
