"""The bio-posttrain Qwen3-1.7B checkpoint series (Fesser et al. 2026) on family R of the OOD suite's sample.

    base  Qwen/Qwen3-1.7B                                  text only (no DNA interface)
    cpt   mims-harvard/bio-posttrain-qwen3-1.7b-cpt        text only: biological continued pre-training, no projection
    sft   mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft    native DNA: Evo2-1B blocks.20.mlp.l3 -> dna_projection
    rl    mims-harvard/bio-posttrain-qwen3-1.7b-dna-rl     native DNA: the SFT model + GRPO

Runs in R/envs/serve. Rendering is the repo's own native-DNA path (dnaharness.serving.native): BioReason's chat
template renders each DNA part as `<|dna_start|><|dna_pad|><|dna_end|>`, each pad is expanded to one slot per
cached Evo2 row, text tokens are embedded with the checkpoint's embedding matrix and the slots are overwritten
with `dna_projection(rows)` in bf16; vLLM generates from those prompt_embeds. The text-only checkpoints get the
same text without the DNA slots (TextRenderer), so the four checkpoints differ only in weights and DNA access.
The prompt text is bm.models.ood_prompt's (labelled slots, then the text-only arm's prompt).

Evo2 rows (`--evo2`):
  blocked   R/evo2_cache     Transformer Engine blocked: BioReason's setting, the one these projections were
                             trained on -- the faithful reading of the released checkpoints
  official  R/evo2_cache_te  the official FP8 path (docs/STATUS.md 2026-11-23: the blocked path's embeddings
                             are degraded) -- whether a working encoder changes the answer
Both caches hold every sampled sequence (bm/ood_suite/evo2_meta/sequences.jsonl). Greedy, thinking on.

    python -m dnaharness.bm.models.bioposttrain_dna_ood --model rl --evo2 blocked
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

from dnaharness.bm.models import ood_prompt as O
from dnaharness.bm.runner import AnswerWriter

MODELS = {
    "base": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", False),
    "cpt": ("mims-harvard/bio-posttrain-qwen3-1.7b-cpt", "b0900ae164b61422e467ed9073349f6295c9c6ff", False),
    "sft": ("mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft", "0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f", True),
    "rl": ("mims-harvard/bio-posttrain-qwen3-1.7b-dna-rl", "3409da28fb0ab53017c2cf1667c826bec8344d6f", True),
}
EVO2 = {"blocked": O.ROOT / "evo2_cache", "official": O.ROOT / "evo2_cache_te"}


def rope_patched(ckpt: Path) -> Path:
    """The released DNA SFT / RL config.json keeps rope_theta only under `rope_parameters`; vLLM would silently
    fall back to rope_theta=10000 (see serving.prepare_ckpt, bio-mirage `_assert_dna_checkpoint`). Return a local
    copy with the weights symlinked and rope_theta at the top level; an already-correct config is used as is."""
    import json
    c = json.loads((ckpt / "config.json").read_text())
    rt = (c.get("rope_parameters") or {}).get("rope_theta")
    if c.get("rope_theta") is not None or rt is None:
        return ckpt
    dst = O.ROOT / "bm" / "ood_suite" / "ckpt_patched" / ckpt.parent.parent.name / ckpt.name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ckpt.iterdir():
        t = dst / f.name
        if f.name == "config.json":
            t.write_text(json.dumps(dict(c, rope_theta=rt), indent=2))
        elif not t.exists():
            os.symlink(f.resolve(), t)
    return dst


def resolved(segs, native: bool):
    """A serving.native.Resolved for one task: DNA parts (by sha) between labelled text, or text only."""
    from dnaharness.serving.native import Resolved
    parts, shas = [], []
    for i, (kind, s) in enumerate(segs):
        if kind == "text":
            if native or i == len(segs) - 1:
                parts.append(("text", s if i == len(segs) - 1 else s + "\n"))
        elif kind == "dna":
            if native:
                sha = hashlib.sha256(s.encode()).hexdigest()
                parts.append(("dna", sha))
                shas.append(sha)
        else:
            raise ValueError(kind)
    return Resolved(messages=[{"role": "user", "parts": parts}], dna_shas=shas)


def main(argv=None):
    from vllm import LLM, SamplingParams
    from dnaharness.serving.native import BioReasonRenderer, TextRenderer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--evo2", choices=list(EVO2), default="blocked")
    ap.add_argument("--datasets", nargs="+", default=O.DNA_DATASETS)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--no_think", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=2000)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--facts_arm", default=None, choices=["facts_true", "facts_probe", "facts_probe_mismatch"],
                    help="final eval (bm.facts_arms): keep the DNA slots, replace the text with the facts prompt; "
                         "`wt` only")
    a = ap.parse_args(argv)
    repo, rev, native = MODELS[a.model]
    ckpt = str(rope_patched(Path(os.environ.get("HF_HOME", O.ROOT / "hf_cache")) / "hub"
                            / f"models--{repo.replace('/', '--')}" / "snapshots" / rev))
    print(f"[ckpt] {ckpt}", flush=True)
    rnd = BioReasonRenderer(ckpt, str(EVO2[a.evo2])) if native else TextRenderer(ckpt)
    llm = LLM(model=ckpt, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prompt_embeds=native, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, stop_token_ids=rnd.stop_token_ids, seed=0)
    tag = f"bioposttrain-1.7b-{a.model}" + (f"-evo2{a.evo2}" if native else "") + ("" if not a.no_think else "-nothink")
    facts = None
    if a.facts_arm:
        import json
        from dnaharness.bm import facts_arms as FA
        tag += "-" + a.facts_arm.replace("_", "")
        a.conditions = ["wt"]
        facts = {}
        for ds in a.datasets:
            pf = FA.PROMPTS / a.facts_arm / f"{ds}.jsonl"
            if pf.exists():
                facts.update({r["task_name"]: r["prompt"] for r in map(json.loads, open(pf))})
    for ds, cond in O.plan(a.datasets):
        if a.conditions and cond not in a.conditions:
            continue
        w = AnswerWriter(O.out_path(ds, tag, cond))
        tasks = list(O.iter_sample(ds, cond, skip=w.done))[: a.limit or None]
        print(f"[{tag}] {ds}/{cond}: {len(tasks)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
        if not tasks:
            w.close()
            continue
        t0 = time.time()
        if facts is not None:                 # same DNA slots, the facts prompt in place of the text-only prompt
            tasks = [t for t in tasks if t.name in facts]
            segs = [O.segments(t)[:-1] + [("text", facts[t.name])] for t in tasks]
        else:
            segs = [O.segments(t) for t in tasks]
        built = [rnd.build(resolved(sg, native), enable_thinking=not a.no_think) for sg in segs]
        prompts = [{"prompt_embeds": b["prompt_embeds"]} if "prompt_embeds" in b else {"prompt_token_ids": b["prompt"]}
                   for b in built]
        outs = llm.generate(prompts, sp)
        for t, b, o in zip(tasks, built, outs):
            text = o.outputs[0].text
            w.write(t.name, answer=text, raw=text, meta={"model": repo, "revision": rev, "condition": cond,
                                                         "evo2": a.evo2 if native else None, "n_dna_slots": b["n_dna"],
                                                         "n_prompt": b["n_prompt"],
                                                         "n_out_tokens": len(o.outputs[0].token_ids)})
        w.close()
        print(f"[{tag}] {ds}/{cond}: wrote {len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[{tag}] all done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    main()
