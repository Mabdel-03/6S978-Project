"""Text-only LLM arm over any bm Harbor dataset: the instruction and inputs.json, nothing else.

Its job in the OOD-reasoning families is the CONSTRUCTION CHECK. Run on a condition with the biological
input removed (`no_prot`, `no_bio`), a strong text model must score at chance: the instruction and the
criterion carry no information about the answer by construction, so anything above chance is a prompt
leak in our generator. Run on `wt`, it shows that the handles are genuinely opaque to a model that cannot
read them -- the biological input is required, not decorative.

The prompt is the task's instruction.md with inputs.json inlined (a single-call model has no filesystem).
Handles appear as the opaque strings they are. Answers go to R/bm_runs/<family>/<model>/<cond>/answers.jsonl,
the layout `python -m dnaharness.bm.collect` scores, so the gate reads the same scorer every other arm uses.

    python -m dnaharness.bm.models.text_llm --model <path> --tag qwen3-32b \\
        --dataset R/datasets/bm-rulecomp-flat-ood/no_prot [...] [--think] [--limit N] [--tp 2]

Model comparison on the fixed sample (results/bm/ood_suite/sample.json; bm.models.ood_prompt builds the text):

    python -m dnaharness.bm.models.text_llm --model <path> --tag qwen3-4b-text --sample rulecomp-atoms ... --think
    python -m dnaharness.bm.models.text_llm --model <path> --tag qwen3-32b-seqtext --sample ... --seq_as_text

`--sample` without `--seq_as_text` is the text-only control matched to a native model (the same text, no
sequences); `--seq_as_text` writes each handle's raw sequence into the prompt, for a general LLM reading
sequences as text.

Runs in R/envs/serve (vLLM). Request a full GPU type (vLLM cannot use MIG slices) and never B200 (FlashInfer
has no nvcc there).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from dnaharness.bm.runner import AnswerWriter, iter_tasks

ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))


def prompt_for(task) -> str:
    instr = (task.dir / "instruction.md").read_text()
    return (f"{instr}\n\nThe contents of `/app/inputs.json` are:\n\n```json\n"
            f"{json.dumps(task.inputs, indent=1)}\n```\n\nYou cannot read files or run code; answer directly.")


def main(argv=None):
    from vllm import LLM, SamplingParams
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", nargs="+", default=[], help="condition dirs: R/datasets/bm-<family>/<cond>")
    ap.add_argument("--sample", nargs="+", default=[], help="datasets of the fixed comparison sample")
    ap.add_argument("--conditions", nargs="*", default=None, help="with --sample: default every condition")
    ap.add_argument("--seq_as_text", action="store_true", help="with --sample: raw sequences in the prompt")
    ap.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    ap.add_argument("--max_tokens", type=int, default=0, help="0 = 64 without thinking, 2048 with")
    ap.add_argument("--limit", type=int, default=0, help="per condition dir, after a seeded shuffle")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=8192)
    a = ap.parse_args(argv)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              tensor_parallel_size=a.tp, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    max_tokens = a.max_tokens or (2048 if a.think else 64)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)
    tag = a.tag + ("-think" if a.think else "")

    def chat(text):
        msgs = [{"role": "user", "content": text}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=a.think)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    if a.sample:
        from dnaharness.bm.models import ood_prompt as O
        for ds, cond in O.plan(a.sample):
            if a.conditions and cond not in a.conditions:
                continue
            w = AnswerWriter(O.out_path(ds, tag, cond))
            tasks = list(O.iter_sample(ds, cond, skip=w.done))[: a.limit or None]
            print(f"[text_llm] {ds}/{cond}: {len(tasks)} tasks ({len(w.done)} done) -> {w.path}", flush=True)
            if not tasks:
                w.close()
                continue
            segs = [O.segments(t) for t in tasks]
            texts = [O.as_text(s) if a.seq_as_text else s[-1][1] for s in segs]
            outs = llm.generate([chat(x) for x in texts], sp)
            for t, s, o in zip(tasks, segs, outs):
                text = o.outputs[0].text
                w.write(t.name, answer=text, raw=text, meta={"model": a.tag, "think": a.think, "n_bio": O.n_bio(s),
                                                             "seq_as_text": a.seq_as_text,
                                                             "n_out_tokens": len(o.outputs[0].token_ids)})
            w.close()
        return
    for d in a.dataset:
        d = Path(d)
        family = d.parent.name.removeprefix("bm-")
        out = ROOT / "bm_runs" / family / tag / d.name / "answers.jsonl"
        w = AnswerWriter(out)
        tasks = [t for t in iter_tasks(d, skip=w.done)]
        if a.limit:
            random.Random(0).shuffle(tasks)
            tasks = tasks[:max(0, a.limit - len(w.done))]
        print(f"[text_llm] {family}/{d.name}: {len(tasks)} tasks ({len(w.done)} already done) -> {out}", flush=True)
        if not tasks:
            w.close()
            continue
        prompts = []
        for t in tasks:
            msgs = [{"role": "user", "content": prompt_for(t)}]
            kw = {"enable_thinking": a.think}
            try:
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
            except TypeError:
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        outs = llm.generate(prompts, sp)
        for t, o in zip(tasks, outs):
            text = o.outputs[0].text
            w.write(t.name, answer=text, raw=text, meta={"model": a.tag, "think": a.think,
                                                         "n_out_tokens": len(o.outputs[0].token_ids)})
        w.close()
        print(f"[text_llm] wrote {len(tasks)} answers", flush=True)


if __name__ == "__main__":
    main()
