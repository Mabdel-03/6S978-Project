"""Native arm for the bio-posttrain RNA SFT checkpoints (Fesser et al. 2026) on bm-medea, plus the base-LLM
text-only reference.

    python -m dnaharness.bm.models.bioposttrain_rna --model qwen-rna --dataset <bm-medea>/wt ... --out-root <dir>

Released checkpoints: mims-harvard/bio-posttrain-qwen3-1.7b-rna-sft and mims-harvard/bio-posttrain-gemma4-e2b-rna-sft
(merged LLM + rna_projection.pt, Linear 2048 -> hidden). Their `evo_tfm/rna_models` inference code is not public;
this module reconstructs the input (see docs in results/bm/medea/summary.md):

  * one RNA slot = `<|rna_start|><|rna_pad|><|rna_end|>` holding ONE projected 2,048-d TranscriptFormer vector
    (rna_model_config: max_rna_seq_len = 1; the Qwen chat template renders each {"type": "rna"} content part
    exactly so), all slots BEFORE the question text in candidate order (Fesser App. A.4);
  * `--construction` picks what each slot holds: disease5 | normal5 | diff5 (disease - normal) | mean5 |
    both10 (per gene: disease then normal) | both10_nd (per gene: normal then disease) |
    blk10_dn (5 disease then 5 normal) | blk10_nd (5 normal then 5 disease);
  * the projected vector replaces the `<|rna_pad|>` token embedding (forward hook on the input-embedding module,
    so generate() runs unchanged; for Gemma-4 the per-layer embeddings keep the `<|rna_pad|>` id);
  * text: the MEDEA paraphrased question, optionally prefixed with "Question: " (`--prefix`).

Decoding: greedy, `--max-new-tokens` (Fesser cap 1024), Qwen3 thinking on by default (the SFT targets were
reasoning traces followed by "Answer: <gene>").
Models:  qwen-rna | gemma-rna | qwen-base (Qwen/Qwen3-1.7B, text only: RNA slots are dropped).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from dnaharness.bm.runner import AnswerWriter, iter_tasks

ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
MODELS = {
    "qwen-rna": ("mims-harvard/bio-posttrain-qwen3-1.7b-rna-sft", "9e5c3b39767a130bc6cfb08fc1ac4802c521fdd3", "qwen"),
    "gemma-rna": ("mims-harvard/bio-posttrain-gemma4-e2b-rna-sft", "33925e720eeeafce8f608c2e63339c4b4477b428", "gemma"),
    "qwen-base": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "qwen"),
}
SLOT = "<|rna_start|><|rna_pad|><|rna_end|>"


class EmbStore:
    def __init__(self):
        self._z: Dict[str, dict] = {}
        self._mean = None

    def mean(self) -> np.ndarray:
        if self._mean is None:
            z = np.load(ROOT / "bm/medea/emb/transcriptformer_cge.npz")
            X = np.concatenate([z["X_disease"], z["X_normal"]]).astype(np.float32)
            self._mean = X[X.any(1)].mean(0)
        return self._mean

    def get(self, ent: dict) -> np.ndarray:
        if ent.get("force_zero"):
            return np.zeros(2048, np.float32)
        p = ent["npz"]
        if p not in self._z:
            z = np.load(ROOT / p)
            self._z[p] = {"X_disease": z["X_disease"], "X_normal": z["X_normal"]}
        return self._z[p][ent["array"]][ent["row"]].astype(np.float32)


def slot_vectors(inputs: dict, payload: dict, store: EmbStore, construction: str) -> List[np.ndarray]:
    rna = inputs.get("rna") or []
    if not rna:
        return []
    D = [store.get(payload[r["disease_state"]]) for r in rna]
    N = [store.get(payload[r["normal_state"]]) for r in rna]
    if construction == "disease5":
        return D
    if construction == "normal5":
        return N
    if construction == "diff5":
        return [d - n for d, n in zip(D, N)]
    if construction == "mean5":
        return [(d + n) / 2 for d, n in zip(D, N)]
    if construction == "both10":
        return [v for d, n in zip(D, N) for v in (d, n)]
    if construction == "both10_nd":
        return [v for d, n in zip(D, N) for v in (n, d)]
    if construction == "blk10_dn":
        return D + N
    if construction == "blk10_nd":
        return N + D
    raise ValueError(construction)


def normalise(vecs: List[np.ndarray], mode: str, store: "EmbStore") -> List[np.ndarray]:
    """Optional input normalisation (the released code is not public; tested as reconstruction variants).
    none | l2 (unit norm) | center (minus the store-wide mean CGE) | center_l2 | scale:<c>. Zero rows stay zero."""
    if mode == "none" or not vecs:
        return vecs
    out = []
    for v in vecs:
        if not v.any():
            out.append(v)
            continue
        if mode.startswith("center"):
            v = v - store.mean()
        if mode in ("l2", "center_l2"):
            v = v / max(np.linalg.norm(v), 1e-6)
        elif mode.startswith("scale:"):
            v = v * float(mode.split(":", 1)[1])
        out.append(v.astype(np.float32))
    return out


class Runner:
    def __init__(self, model_key: str, device: str = "cuda", dtype=torch.bfloat16):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        repo, rev, self.family = MODELS[model_key]
        self.model_key = model_key
        self.path = snapshot_download(repo, revision=rev)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        if self.family == "gemma":
            from transformers import AutoModelForImageTextToText
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(self.path, dtype=dtype).to(device)
            except Exception:
                self.model = AutoModelForCausalLM.from_pretrained(self.path, dtype=dtype).to(device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.path, dtype=dtype).to(device)
        self.model.eval()
        self.device = device
        self.has_rna = model_key != "qwen-base"
        self.proj = None
        if self.has_rna:
            sd = torch.load(Path(self.path) / "rna_projection.pt", map_location="cpu")
            out_dim, in_dim = sd["weight"].shape
            self.proj = torch.nn.Linear(in_dim, out_dim).to(device=device, dtype=torch.float32)
            self.proj.load_state_dict(sd)
            self.pad_id = self.tok.convert_tokens_to_ids("<|rna_pad|>")
            self._pending: List[torch.Tensor] = []
            emb = self.model.get_input_embeddings()
            emb.register_forward_hook(self._hook)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def _hook(self, module, args, output):
        ids = args[0]
        if not self._pending or ids.shape[1] == 1:
            return output
        mask = ids == self.pad_id
        n = int(mask.sum())
        if n == 0:
            return output
        vec = torch.cat(self._pending, 0)
        assert vec.shape[0] == n, (vec.shape, n)
        out = output.clone()
        out[mask] = vec.to(out.dtype)
        self._pending = []
        return out

    def render(self, inputs: dict, n_slots: int, prefix: str, thinking: bool, rna_id: bool = False) -> str:
        text = prefix + inputs["question"]
        if self.family == "qwen":
            content = [{"type": "rna"}] * n_slots + [{"type": "text", "text": text}]
            msgs = [{"role": "user", "content": content}]
            kw = {} if thinking else {"enable_thinking": False}
            if rna_id:
                kw["add_rna_id"] = True
            if self.model_key == "qwen-base":
                msgs = [{"role": "user", "content": text}]
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        msgs = [{"role": "user", "content": SLOT * n_slots + text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, prompts: List[str], vecs: List[List[np.ndarray]], max_new_tokens: int) -> List[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        if self.has_rna:
            flat = [torch.from_numpy(np.stack(v)) for v in vecs if len(v)]
            if flat:
                x = torch.cat(flat, 0).to(self.device, torch.float32)
                self._pending = [self.proj(x)]
            n_pad = int((enc["input_ids"] == self.pad_id).sum())
            assert n_pad == sum(len(v) for v in vecs), (n_pad, [len(v) for v in vecs])
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
        self._pending = []
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=False) for g in gen]


def clean(text: str) -> str:
    for end in ("<|im_end|>", "<|endoftext|>", "<turn|>", "<eos>", "<pad>"):
        text = text.replace(end, "")
    return text.strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--out-root", required=True, help="answers go to <out-root>/<condition>/answers.jsonl")
    ap.add_argument("--construction", default="disease5")
    ap.add_argument("--norm", default="none")
    ap.add_argument("--rna-id", action="store_true", help="Qwen template add_rna_id ('RNA Sequence k:' labels)")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--only-items", default="", help="file with item_ids to keep (one per line)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--sanity-prompt", default="", help="generate for this plain chat prompt and exit")
    a = ap.parse_args(argv)
    prefix = a.prefix.encode().decode("unicode_escape")
    r = Runner(a.model, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    if a.sanity_prompt:
        p = r.tok.apply_chat_template([{"role": "user", "content": a.sanity_prompt}], tokenize=False,
                                      add_generation_prompt=True)
        print("SANITY:", repr(r.generate([p], [[]], 200)[0]), flush=True)
        return
    store = EmbStore()
    keep = None
    if a.only_items:
        keep = set(Path(a.only_items).read_text().split())
    for ds in a.dataset:
        ds = Path(ds)
        idx = {}
        if keep is not None:
            for line in open(ds.parent / "_meta" / "index.jsonl"):
                d = json.loads(line)
                if d["condition"] == ds.name:
                    idx[d["task_name"]] = d["item_id"]
        w = AnswerWriter(Path(a.out_root) / ds.name / "answers.jsonl")
        tasks = [t for t in iter_tasks(ds, skip=w.done, shard=a.shard)
                 if keep is None or idx.get(t.name) in keep]
        if a.limit:
            tasks = tasks[:a.limit]
        t0, n = time.time(), 0
        for i in range(0, len(tasks), a.batch_size):
            batch = tasks[i:i + a.batch_size]
            vecs = [normalise(slot_vectors(t.inputs, t.payload, store, a.construction), a.norm, store)
                    if r.has_rna else [] for t in batch]
            prompts = [r.render(t.inputs, len(v), prefix, not a.no_thinking, a.rna_id) for t, v in zip(batch, vecs)]
            if i == 0:
                print("PROMPT[0]:", repr(prompts[0]), flush=True)
            outs = r.generate(prompts, vecs, a.max_new_tokens)
            if i == 0:
                print("OUT[0]:", repr(outs[0][:3000]), flush=True)
            for t, o, v in zip(batch, outs, vecs):
                w.write(t.name, answer=clean(o), raw=o,
                        meta={"model": a.model, "construction": a.construction if v else "none", "n_slots": len(v),
                              "norm": a.norm, "rna_id": a.rna_id,
                              "prefix": a.prefix, "thinking": not a.no_thinking})
            n += len(batch)
            print(f"[{ds.name}] {n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
        w.close()


if __name__ == "__main__":
    main()
