"""BioReason-Pro 2 (nvidia/BioReason-Pro-2-9B-{SFT,RL}) on the OOD compositional suite's fixed comparison sample.

Runs in R/envs/bm-brp2 (the repo's `eval` stack: vLLM 0.27.1, transformers 5.15.1, esm 3.4.0 --no-deps), with the
code of github.com/NVIDIA-BioNeMo/BioReason-Pro-2 at R/third_party_src/BioReason-Pro-2 (BRP2_SRC). The model is
built exactly as that repo's predict.py builds it (its eval.py argument parser at its defaults: blocknorm protein
projection with the released norm target, ESM3 open small from biohub/esm3-sm-open-v1, the released GO-graph
embeddings, 16,384-token window), then prompted as BioReason-Pro v1 is in bm.models.brp_ood: one labelled
`{"type": "protein"}` slot per biological input in reading order, the GO-graph slot, then the text-only arm's
prompt (bm.models.ood_prompt). The chat template is the repo's own (bioreason2/models/pl), which renders each
protein entry as "Protein: <|protein_pad|>"; the processor expands each to that sequence's ESM3 tokens and the
encoder concatenates a task's proteins in order (batch_idx_map). Sequence only (no structure); the models were
trained with the structure withheld on half of the samples, so that is in distribution. Greedy, thinking on.

    python -m dnaharness.bm.models.brp2_ood --model_type rl --datasets rulecomp-atoms ...
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dnaharness.bm.models import ood_prompt as O  # noqa: E402
from dnaharness.bm.models.brp_ood import render  # noqa: E402
from dnaharness.bm.runner import AnswerWriter  # noqa: E402

SRC = Path(os.environ.get("BRP2_SRC", O.ROOT / "third_party_src" / "BioReason-Pro-2"))
GO_EMB = Path(os.environ.get("BRP2_GO_EMB", O.ROOT / "bm" / "brp2_assets" / "go_embeddings_dl" / "go_embeddings"))
CKPT = {"rl": ("nvidia/BioReason-Pro-2-9B-RL", "8ad63e31433f36b80d0f85cf4f03e62f3ee724eb"),
        "sft": ("nvidia/BioReason-Pro-2-9B-SFT", "736a823d43efff3abc595a7848973a2a6f47b52f")}


def load_model(model_type: str, gmu: float, batch_size: int):
    sys.path.insert(0, str(SRC))
    import eval as brp_eval  # the repo's eval.py
    from bioreason2 import paths
    repo, rev = CKPT[model_type]
    ckpt = Path(os.environ.get("HF_HOME", O.ROOT / "hf_cache")) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    work = O.ROOT / "bm" / "brp2_assets" / f"work_{model_type}_{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    args = brp_eval.setup_argument_parser().parse_args([
        "--ckpt_dir", str(ckpt), "--evals_path", str(work), "--cafa5_dataset", "unused-by-predict",
        "--go_obo_path", paths.GO_OBO, "--precomputed_embeddings_path", str(GO_EMB),
        "--protein_projection_norm", "blocknorm",
        "--protein_projection_norm_target", str(paths.PROTEIN_PROJECTION_NORM_TARGET),
        "--gpu_memory_utilization", str(gmu), "--batch_size", str(batch_size), "--max_length_protein", "2000"])
    return brp_eval, args, brp_eval.initialize_model(args)


def generate_batch(E, args, model, batch, max_new_tokens):
    import torch
    prompts, seqs = zip(*batch)
    prompts, seqs = list(prompts), [list(s) for s in seqs]
    aspects = ["all"] * len(batch)
    orig = model.text_tokenizer.padding_side
    model.text_tokenizer.padding_side = "left"
    try:
        proc = model.processor(text=list(prompts), batch_protein_sequences=seqs, batch_go_aspects=aspects,
                               max_length_text=model.max_length_text, max_length_protein=model.max_length_protein,
                               return_tensors="pt")
    finally:
        model.text_tokenizer.padding_side = orig
    flat = [s for ss in seqs for s in ss]
    bim = [i for i, ss in enumerate(seqs) for _ in ss]
    with torch.inference_mode():
        outs = model.generate(input_ids=proc["input_ids"].to(E.DEVICE), attention_mask=proc["attention_mask"].to(E.DEVICE),
                              protein_sequences=flat, batch_idx_map=bim,
                              protein_ids=[hashlib.sha1(s.encode()).hexdigest() for s in flat],
                              go_aspects=aspects, structure_coords=None, temperature=args.temperature,
                              top_p=args.top_p, max_new_tokens=max_new_tokens,
                              repetition_penalty=args.repetition_penalty, stop=E.STOP_TOKENS)
    return [outs[i] if i < len(outs) else "" for i in range(len(batch))]


def run_safely(E, args, model, batch, max_new_tokens, name):
    import gc
    import torch
    try:
        return generate_batch(E, args, model, batch, max_new_tokens)
    except Exception as e:
        msg = str(e).split("\n")[0][:200]
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch) == 1:
            print(f"[{name}]   item failed: {msg}", flush=True)
            return [None]
        print(f"[{name}] batch of {len(batch)} failed ({msg}); splitting", flush=True)
        h = len(batch) // 2
        return (run_safely(E, args, model, batch[:h], max_new_tokens, name)
                + run_safely(E, args, model, batch[h:], max_new_tokens, name))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=list(CKPT), required=True)
    ap.add_argument("--datasets", nargs="+", default=O.PROTEIN_DATASETS)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=2000)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.45)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--facts_arm", default=None, choices=["facts_true", "facts_probe", "facts_probe_mismatch"],
                    help="final eval (bm.facts_arms): keep the protein slots, replace the text with the facts "
                         "prompt; `wt` only")
    a = ap.parse_args(argv)
    name = f"bioreason-pro-2-9b-{a.model_type}"
    facts = None
    if a.facts_arm:
        import json
        from dnaharness.bm import facts_arms as FA
        name += "-" + a.facts_arm.replace("_", "")
        a.conditions = ["wt"]
        facts = {}
        for ds in a.datasets:
            pf = FA.PROMPTS / a.facts_arm / f"{ds}.jsonl"
            if pf.exists():
                facts.update({r["task_name"]: r["prompt"] for r in map(json.loads, open(pf))})
    E, args, model = load_model(a.model_type, a.gpu_memory_utilization, a.batch_size)
    repo, rev = CKPT[a.model_type]
    for ds, cond in O.plan(a.datasets):
        if a.conditions and cond not in a.conditions:
            continue
        w = AnswerWriter(O.out_path(ds, name, cond))
        tasks = list(O.iter_sample(ds, cond, skip=w.done))[: a.limit or None]
        if facts is not None:              # same protein slots, the facts prompt in place of the text-only prompt
            tasks = [t for t in tasks if t.name in facts]
            items = [(t, O.segments(t)[:-1] + [("text", facts[t.name])]) for t in tasks]
        else:
            items = [(t, O.segments(t)) for t in tasks]
        items.sort(key=lambda x: sum(len(s) for k, s in x[1] if k != "text"))
        print(f"[{name}] {ds}/{cond}: {len(items)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
        t0, n_fail = time.time(), 0
        for i in range(0, len(items), a.batch_size):
            chunk = items[i:i + a.batch_size]
            outs = run_safely(E, args, model, [render(model, segs) for _, segs in chunk], a.max_new_tokens, name)
            for (t, segs), o in zip(chunk, outs):
                if o is None:
                    n_fail += 1
                    continue
                w.write(t.name, answer=o, raw=o, meta={"model": repo, "revision": rev, "condition": cond,
                                                       "n_bio": O.n_bio(segs)})
            print(f"[{name}] {ds}/{cond}: {min(i + a.batch_size, len(items))}/{len(items)} "
                  f"({time.time() - t0:.0f}s, failed {n_fail})", flush=True)
        w.close()
    print(f"[{name}] all done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    main()
