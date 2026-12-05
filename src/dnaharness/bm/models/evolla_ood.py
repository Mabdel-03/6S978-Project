"""Evolla-10B (westlake-repl/Evolla-10B-hf, and its DPO checkpoint Evolla-10B-DPO-hf) on the OOD suite's sample.

Runs in R/envs/serve (transformers >= 4.53 ships EvollaForProteinText2Text / EvollaProcessor). Evolla reads ONE
protein per conversation through SaProt (structure-aware tokens: residue + Foldseek 3Di letter); with no
structures here, every 3Di letter is `#` -- the README's token for low-confidence structure, i.e. a
sequence-only SaProt reading. So Evolla answers the single-protein splits of family B (atoms, flat-id,
flat-ood, nested, and the leaf atoms) in `wt` and `shuf_prot`. `no_prot` has no protein to give and Evolla's
processor requires one, so it is not run; `shuf_prot` is the content control.

Text: the text-only arm's prompt (bm.models.ood_prompt), preceded by one line binding the task's handle to the
protein Evolla is given. System prompt: the README's ("You are an AI expert that can answer any questions about
protein."). Greedy decoding.

    python -m dnaharness.bm.models.evolla_ood --model dpo --datasets rulecomp-atoms ...
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dnaharness.bm.models import ood_prompt as O
from dnaharness.bm.runner import AnswerWriter

MODELS = {"base": ("westlake-repl/Evolla-10B-hf", "ca9a046b9106bd7a7c23de020f1b950f42554ad1"),
          "dpo": ("westlake-repl/Evolla-10B-DPO-hf", "2799ba61443b4257e9d36500ed5cf27e72f95ed5")}
SYSTEM = "You are an AI expert that can answer any questions about protein."


def task_input(segs):
    """(protein dict, user text) for a single-protein task."""
    prots = [s for k, s in segs if k == "protein"]
    if len(prots) != 1:
        raise ValueError(f"Evolla reads exactly one protein; task has {len(prots)}")
    seq = prots[0]
    lines = []
    for k, s in segs:
        lines.append("[the protein you are given]" if k == "protein" else s)
    text = "\n".join(lines).replace(", read by your protein encoder:", ", which you are given:")
    return {"aa_seq": seq, "foldseek": "#" * len(seq)}, text


def memoize_protein_encoder(model) -> dict:
    """Evolla's forward re-encodes the protein (SaProt + sequence compressor) at EVERY decoding step, from the
    same protein_input_ids; encode once per generate() call instead. The cache is cleared before each batch,
    so the computation, and the output, are unchanged."""
    enc = model.model.protein_encoder
    orig = enc.forward
    memo: dict = {}

    def forward(*args, **kw):
        if "out" not in memo:
            memo["out"] = orig(*args, **kw)
        return memo["out"]

    enc.forward = forward
    return memo


def patch_adapter_query_mask(model) -> int:
    """Evolla's protein cross-attention adapter masks queries with `query_attn_mask`, which the model sets to the
    FULL attention mask. Without a cache the two lengths agree; with one, a 1-token query is broadcast to the
    whole mask length and the next layer sees L+1 queries (the failure behind the released use_cache=False). The
    mask is per query row, so the new token's row is its last column: slice it to the query length. Prefill and
    the uncached path are unchanged (lengths already agree)."""
    n = 0
    for layer in model.model.layers:
        ad = getattr(layer, "adapter", None)
        if ad is None:
            continue
        orig = ad.forward

        def forward(*args, _orig=orig, **kw):
            q, m = kw.get("query_states"), kw.get("query_attn_mask")
            if q is not None and m is not None and m.shape[1] != q.shape[1]:
                kw["query_attn_mask"] = m[:, -q.shape[1]:]
            return _orig(*args, **kw)

        ad.forward = forward
        n += 1
    return n


def greedy(model, enc, max_new_tokens: int, pad_id: int):
    """Greedy decoding with a KV cache. HF generate() cannot cache this model (with use_cache=True it re-feeds
    the whole prompt against the cache and fails; the released config therefore sets use_cache=False, which
    recomputes the full sequence at every step). One prefill pass, then one token per step. Positions are left to
    the model, as generate() leaves them (EvollaForProteinText2Text.forward takes no position_ids, so the model
    uses arange(len) + cached length): the same computation as the uncached loop, an order of magnitude cheaper.
    """
    import torch
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, list) else [eos], device=enc["input_ids"].device)
    prot = {"protein_input_ids": enc["protein_input_ids"], "protein_attention_mask": enc["protein_attention_mask"]}
    am = enc["attention_mask"]
    out = model(input_ids=enc["input_ids"], attention_mask=am, use_cache=True, logits_to_keep=1, **prot)
    past, logits = out.past_key_values, out.logits[:, -1]
    B = am.shape[0]
    done = torch.zeros(B, dtype=torch.bool, device=am.device)
    toks = []
    for _ in range(max_new_tokens):
        nxt = torch.where(done, torch.full_like(done, pad_id, dtype=torch.long), logits.argmax(-1))
        toks.append(nxt)
        done |= torch.isin(nxt, eos)
        if bool(done.all()):
            break
        am = torch.cat([am, torch.ones((B, 1), dtype=am.dtype, device=am.device)], dim=1)
        out = model(input_ids=nxt[:, None], attention_mask=am, past_key_values=past, use_cache=True,
                    logits_to_keep=1, **prot)
        past, logits = out.past_key_values, out.logits[:, -1]
    return torch.stack(toks, dim=1)


def main(argv=None):
    import torch
    from transformers import EvollaForProteinText2Text, EvollaProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--datasets", nargs="+", default=O.SINGLE_PROTEIN)
    ap.add_argument("--conditions", nargs="*", default=["wt", "shuf_prot"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_cache", action="store_true",
                    help="the released config's use_cache=False (every step recomputes the whole sequence)")
    ap.add_argument("--tag_suffix", default="", help="e.g. -cachecheck: a separate answers dir")
    ap.add_argument("--names_from", default="", help="only the tasks this tag has answered (equivalence checks)")
    ap.add_argument("--facts_arm", default=None, choices=["facts_true", "facts_probe", "facts_probe_mismatch"],
                    help="final eval (bm.facts_arms): keep the protein slot, replace the text with the facts prompt; "
                         "`wt` only")
    a = ap.parse_args(argv)
    repo, rev = MODELS[a.model]
    # the snapshot holds safetensors only (the repo also ships duplicate .bin shards), which offline
    # snapshot_download treats as incomplete: load the snapshot directory directly
    path = (Path(os.environ.get("HF_HOME", O.ROOT / "hf_cache")) / "hub" / f"models--{repo.replace('/', '--')}"
            / "snapshots" / rev)
    proc = EvollaProcessor.from_pretrained(path)
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = EvollaForProteinText2Text.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    memo = memoize_protein_encoder(model)
    print(f"[evolla] adapter query-mask patch on {patch_adapter_query_mask(model)} layers", flush=True)
    tag = f"evolla-10b-{a.model}{a.tag_suffix}"
    facts = None
    if a.facts_arm:
        from dnaharness.bm import facts_arms as FA
        tag += "-" + a.facts_arm.replace("_", "")
        a.conditions = ["wt"]
        facts = {}
        for ds in a.datasets:
            pf = FA.PROMPTS / a.facts_arm / f"{ds}.jsonl"
            if pf.exists():
                facts.update({r["task_name"]: r["prompt"] for r in map(json.loads, open(pf))})
    for ds, cond in O.plan(a.datasets):
        if cond not in a.conditions:
            continue
        w = AnswerWriter(O.out_path(ds, tag, cond))
        tasks = list(O.iter_sample(ds, cond, skip=w.done))[: a.limit or None]
        if a.names_from:
            ref = O.out_path(ds, a.names_from, cond)
            keep = {json.loads(l)["task_name"] for l in open(ref)} if ref.exists() else set()
            tasks = [t for t in tasks if t.name in keep]
        if facts is not None:                 # same protein slot, the facts prompt in place of the text-only prompt
            tasks = [t for t in tasks if t.name in facts]
            items = [(t, task_input(O.segments(t)[:-1] + [("text", facts[t.name])])) for t in tasks]
        else:
            items = [(t, task_input(O.segments(t))) for t in tasks]
        items.sort(key=lambda x: len(x[1][0]["aa_seq"]))
        print(f"[{tag}] {ds}/{cond}: {len(items)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
        t0 = time.time()
        for i in range(0, len(items), a.batch_size):
            chunk = items[i:i + a.batch_size]
            prots = [p for _, (p, _) in chunk]
            msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": txt}] for _, (_, txt) in chunk]
            enc = proc(proteins=prots, messages_list=msgs, return_tensors="pt", text_max_length=4096,
                       protein_max_length=1024).to("cuda")
            n_text = int(enc["attention_mask"].sum(1).max())
            memo.clear()                      # new batch: encode its proteins once
            with torch.inference_mode():
                if a.no_cache:          # the released configuration: HF generate, no KV cache
                    out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, use_cache=False,
                                         pad_token_id=proc.tokenizer.pad_token_id)
                    gen = out[:, enc["input_ids"].shape[1]:]
                else:
                    gen = greedy(model, enc, a.max_new_tokens, proc.tokenizer.pad_token_id)
            for (t, (p, _)), g in zip(chunk, gen):
                txt = proc.tokenizer.decode(g, skip_special_tokens=True)
                w.write(t.name, answer=txt, raw=txt, meta={"model": repo, "revision": rev, "condition": cond,
                                                         "len": len(p["aa_seq"]), "n_text_tokens_max": n_text})
            print(f"[{tag}] {ds}/{cond}: {min(i + a.batch_size, len(items))}/{len(items)} ({time.time() - t0:.0f}s)",
                  flush=True)
        w.close()
    print(f"[{tag}] all done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
