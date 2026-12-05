"""BioReason-Pro (wanglab/bioreason-pro-{sft,rl}) on the OOD compositional suite's fixed comparison sample.

Runs inside R/envs/bm-brp. Model loading and the vLLM pipeline are bm.models.bioreason_pro's (ESM3 layer 37 ->
protein_projection spliced at every <|protein_pad|> token, cached GO-graph embedding, vLLM greedy decoding).
The prompt is the task's own text (bm.models.ood_prompt): one labelled protein slot per biological input, in
reading order, then the text-only arm's prompt. BioReason-Pro's processor expands each `{"type": "protein"}`
entry to that sequence's ESM3 tokens and its encoder concatenates a task's proteins in order, so a two-protein
(relational) or three-protein (mutational: wild type + 2 variants) task is one call. The GO-graph slot stays,
as in every BioReason-Pro training example; the CAFA5 system prompt does not (the task text replaces it).
Thinking on (the released chat template's default for this model), temperature 0, top_p 0.95.

    python -m dnaharness.bm.models.brp_ood --model_type rl --datasets rulecomp-atoms rulecomp-flat-id ...

answers: R/bm_runs/<dataset>/bioreason-pro-<type>/<condition>/answers.jsonl (scored by bm.collect).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dnaharness.bm.models import ood_prompt as O  # noqa: E402
from dnaharness.bm.models.bioreason_pro import REPO_ID, SNAP, load_model  # noqa: E402
from dnaharness.bm.runner import AnswerWriter  # noqa: E402


def render(model, segs):
    """BioReason-Pro chat messages for one task's segments -> (prompt string, its protein sequences)."""
    content, seqs = [], []
    for kind, s in segs[:-1]:
        if kind == "text":
            content.append({"type": "text", "text": s + "\n"})
        elif kind == "protein":
            content.append({"type": "protein", "text": None})
            seqs.append(s)
        else:
            raise ValueError(f"BioReason-Pro reads proteins only, got {kind}")
    content.append({"type": "go_graph", "text": None})
    content.append({"type": "text", "text": segs[-1][1]})
    msgs = [{"role": "user", "content": content}]
    p = model.text_tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True)
    return p, seqs


def generate_batch(P, model, batch, a):
    import torch
    prompts, seqs = zip(*batch)
    prompts, seqs = list(prompts), [list(s) for s in seqs]
    aspects = ["all"] * len(batch)
    orig = model.text_tokenizer.padding_side
    model.text_tokenizer.padding_side = "left"
    processed = model.processor(text=prompts, batch_protein_sequences=seqs, batch_go_aspects=aspects,
                                max_length_text=model.max_length_text, max_length_protein=model.max_length_protein,
                                return_tensors="pt")
    model.text_tokenizer.padding_side = orig
    ids = processed.get("input_ids").to(P.DEVICE)
    am = processed.get("attention_mask").to(P.DEVICE)
    ids, am = P._truncate_and_left_pad_batch(ids, am, model.text_tokenizer, P.DEVICE)
    flat = [s for ss in seqs for s in ss]
    bim = [i for i, ss in enumerate(seqs) for _ in ss]
    with torch.inference_mode():
        outs = model.generate(input_ids=ids, attention_mask=am, protein_sequences=flat or None,
                              batch_idx_map=bim or None, go_aspects=aspects,
                              structure_coords=processed.get("structure_coords"), temperature=0.0, top_p=0.95,
                              max_new_tokens=a.max_new_tokens, repetition_penalty=1.0, stop=P.STOP_TOKENS)
    return [outs[i] if i < len(outs) else "" for i in range(len(batch))]


def run_safely(P, model, batch, a, name):
    """OOM / engine-failure recovery as in bm.models.bioreason_pro.run_safely: abort leftover vLLM requests,
    halve the batch; a single item that still fails returns None (not written, so a rerun retries it)."""
    import gc
    import torch
    try:
        return generate_batch(P, model, batch, a)
    except Exception as e:
        msg = str(e).split("\n")[0][:200]
        try:
            eng = model.text_model.llm_engine
            ids = []
            for sch in eng.scheduler:
                for q in (sch.waiting, sch.running, sch.swapped):
                    ids += [sg.request_id for sg in list(q)]
            for rid in ids:
                eng.abort_request(rid)
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch) == 1:
            print(f"[{name}]   item failed: {msg}", flush=True)
            return [None]
        print(f"[{name}] batch of {len(batch)} failed ({msg}); splitting", flush=True)
        h = len(batch) // 2
        return run_safely(P, model, batch[:h], a, name) + run_safely(P, model, batch[h:], a, name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=["rl", "sft"], required=True)
    ap.add_argument("--datasets", nargs="+", default=O.PROTEIN_DATASETS)
    ap.add_argument("--conditions", nargs="*", default=None, help="default: every condition in the sample")
    ap.add_argument("--parts", action="store_true", help="family M: also give the per-substitution parts")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=2000)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--facts_arm", default=None, choices=["facts_true", "facts_probe", "facts_probe_mismatch"],
                    help="final eval (bm.facts_arms): keep the protein slots, replace the text with the facts prompt; "
                         "`wt` only")
    a = ap.parse_args(argv)
    name = f"bioreason-pro-{a.model_type}" + ("-parts" if a.parts else "")
    facts = None
    if a.facts_arm:
        from dnaharness.bm import facts_arms as FA
        name += "-" + a.facts_arm.replace("_", "")
        a.conditions = ["wt"]
        facts = {}
        for ds in a.datasets:
            pf = FA.PROMPTS / a.facts_arm / f"{ds}.jsonl"
            if pf.exists():
                facts.update({r["task_name"]: r["prompt"] for r in map(json.loads, open(pf))})
    P, model, _ = load_model(a.model_type, a.gpu_memory_utilization)
    for ds, cond in O.plan(a.datasets):
        if a.conditions and cond not in a.conditions:
            continue
        w = AnswerWriter(O.out_path(ds, name, cond))
        tasks = list(O.iter_sample(ds, cond, skip=w.done))
        if a.limit:
            tasks = tasks[:a.limit]
        if facts is not None:
            tasks = [t for t in tasks if t.name in facts]
        items = [(t, O.segments(t, parts=a.parts)) for t in tasks]
        if facts is not None:                       # same slots, the facts prompt in place of the text-only prompt
            items = [(t, segs[:-1] + [("text", facts[t.name])]) for t, segs in items]
        items.sort(key=lambda x: sum(len(s) for k, s in x[1] if k != "text"))
        print(f"[{name}] {ds}/{cond}: {len(items)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
        t0, n_fail = time.time(), 0
        for i in range(0, len(items), a.batch_size):
            chunk = items[i:i + a.batch_size]
            batch = [render(model, segs) for _, segs in chunk]
            outs = run_safely(P, model, batch, a, name)
            for (t, segs), o in zip(chunk, outs):
                if o is None:
                    n_fail += 1
                    continue
                w.write(t.name, answer=o, raw=o, meta={"model": REPO_ID[a.model_type],
                                                       "revision": SNAP[a.model_type], "condition": cond,
                                                       "n_bio": O.n_bio(segs), "parts": a.parts})
            print(f"[{name}] {ds}/{cond}: {min(i + a.batch_size, len(items))}/{len(items)} "
                  f"({time.time() - t0:.0f}s, failed {n_fail})", flush=True)
        w.close()
    print(f"[{name}] all done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    main()
