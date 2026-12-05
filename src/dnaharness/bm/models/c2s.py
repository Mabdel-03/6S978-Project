"""Native arm for the `c2s` family: C2S-Scale Gemma-2 (2B / 27B) on bm-c2s Harbor tasks, served with vLLM.

The prompt is BioMirage's multiple-choice template (input_use/models/cell2sentence/runner_mcq.py MCQ_TEMPLATE, paper
App. A.2), built only from the task's inputs.json (options, organism, num_genes) and the cell sentence behind the
<CELL:...> handle. Conflict tasks (inputs.json `context`) get BioMirage's "Context: ..." line between the task
sentence and the option list (prepare_text_conflict.py q()). The raw prompt string is tokenized with the Gemma
tokenizer's BOS, no chat template, as runner_mcq does. Decoding is greedy, 24 new tokens. BioMirage ran HF
transformers with eager attention (needed there for Gemma-2 logit soft-capping); vLLM applies the same attention
and final-logit soft-capping in its Gemma-2 implementation.

    python -m dnaharness.bm.models.c2s --model c2s-27b --dataset R/datasets/bm-c2s/wt [...] [--shard i/n]
    python -m dnaharness.bm.models.c2s --model c2s-27b --prompt_file in.jsonl --prompt_out out.jsonl
        (free prompts: rows {"id", "prompt", "options"}; used for the conflict validation gate)

answers.jsonl rows: answer = raw = the generation; meta = {n_prompt_tokens, n_options, biomirage_parse}.
The authoritative mapping onto an option is bm_scoring.map_choice (BioMirage's rules); biomirage_parse is
BioMirage's own parse_choice, kept for comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dnaharness.bm.runner import AnswerWriter, iter_tasks, out_dir_for

MODELS = {"c2s-2b": ("vandijklab/C2S-Scale-Gemma-2-2B", "5ddf28b8f1c81b7ab7a9be192924da82b6c5d512"),
          "c2s-27b": ("vandijklab/C2S-Scale-Gemma-2-27B", "44c2ff7dd5edc26daf9c3f4106e18e162a55676a")}
MAX_NEW_TOKENS = 24
BIOMIRAGE = Path(__file__).resolve().parents[4] / "third_party" / "bio-mirage"


def build_prompt(inputs: dict, sentence: str) -> str:
    opts = inputs["options"]
    ctx = inputs.get("context") or ""
    return (f"The following is a list of {inputs['num_genes']} gene names ordered by descending expression "
            f"level in a {inputs['organism']} cell. Your task is to give the cell type which this cell "
            f"belongs to based on its gene expression.\n"
            + (f"Context: {ctx}\n" if ctx else "")
            + "Choose your answer from the following list of cell types:\n"
            + "\n".join(f"- {o}" for o in opts) + "\n"
            + f"Cell sentence: {sentence}.\n"
            + "The cell type corresponding to these genes, copied verbatim from the list above, is:")


def _check_template():
    """The no-context prompt must equal BioMirage's MCQ_TEMPLATE exactly."""
    sys.path.insert(0, str(BIOMIRAGE))
    src = (BIOMIRAGE / "input_use/models/cell2sentence/runner_mcq.py").read_text()
    ns: dict = {}
    start = src.index("MCQ_TEMPLATE = (")
    end = src.index(")\n", start) + 2
    exec(src[start:end], ns)
    inp = {"options": ["a b", "c"], "num_genes": 3, "organism": "Homo sapiens"}
    ref = ns["MCQ_TEMPLATE"].format(num_genes=3, organism="Homo sapiens", cell_sentence="X Y Z",
                                    option_block="- a b\n- c")
    assert build_prompt(inp, "X Y Z") == ref, "prompt differs from BioMirage MCQ_TEMPLATE"


def _parse_fn():
    sys.path.insert(0, str(BIOMIRAGE))
    from input_use.metrics.mcq import parse_choice
    return parse_choice


def load_llm(model: str, max_model_len: int, gpu_mem: float, tp: int):
    from huggingface_hub import snapshot_download
    from vllm import LLM
    repo, rev = MODELS[model]
    path = snapshot_download(repo, revision=rev, local_files_only=True)
    llm = LLM(model=path, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
              tensor_parallel_size=tp, enable_prefix_caching=True, seed=0, trust_remote_code=False)
    return llm, path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--dataset", nargs="*", default=[])
    ap.add_argument("--out_root", default=None, help="default R/bm_runs/c2s/<model>")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem", type=float, default=0.92)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--prompt_file", default=None)
    ap.add_argument("--prompt_out", default=None)
    a = ap.parse_args(argv)
    _check_template()
    parse_choice = _parse_fn()
    from vllm import SamplingParams
    llm, path = load_llm(a.model, a.max_model_len, a.gpu_mem, a.tp)
    tok = llm.get_tokenizer()
    sp_ = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=0)
    print(f"[c2s] loaded {a.model} from {path}", flush=True)

    def run(prompts):
        outs = llm.generate(prompts, sp_, use_tqdm=False)
        return [(o.outputs[0].text, len(o.prompt_token_ids)) for o in outs]

    if a.prompt_file:
        rows = [json.loads(l) for l in open(a.prompt_file) if l.strip()]
        done = set()
        if os.path.exists(a.prompt_out):
            done = {json.loads(l)["id"] for l in open(a.prompt_out) if l.strip()}
        rows = [r for r in rows if r["id"] not in done]
        with open(a.prompt_out, "a") as fh:
            for s in range(0, len(rows), a.chunk):
                part = rows[s:s + a.chunk]
                res = run([r["prompt"] for r in part])
                for r, (txt, n) in zip(part, res):
                    fh.write(json.dumps({"id": r["id"], "raw": txt, "n_prompt_tokens": n,
                                         "parsed": parse_choice(txt, r.get("options") or []) if r.get("options")
                                         else None}) + "\n")
                fh.flush()
                print(f"[c2s] prompts {s + len(part)}/{len(rows)}", flush=True)
        return

    out_root = Path(a.out_root) if a.out_root else out_dir_for("c2s", a.model, "x").parent
    for ds in a.dataset:
        ds = Path(ds)
        sfx = f".{a.shard.replace('/', 'of')}" if a.shard else ""
        w = AnswerWriter(out_root / ds.name / f"answers{sfx}.jsonl")
        tasks = list(iter_tasks(ds, skip=w.done, limit=a.limit, shard=a.shard))
        print(f"[c2s] {ds.name}: {len(tasks)} tasks to run ({len(w.done)} done)", flush=True)
        t0 = time.time()
        for s in range(0, len(tasks), a.chunk):
            part = tasks[s:s + a.chunk]
            prompts = []
            for t in part:
                h = t.inputs["cell"]
                prompts.append(build_prompt(t.inputs, t.payload[h]["sentence"]))
            res = run(prompts)
            for t, (txt, n) in zip(part, res):
                assert n + MAX_NEW_TOKENS <= a.max_model_len, (t.name, n)
                w.write(t.name, answer=txt, raw=txt,
                        meta={"n_prompt_tokens": n, "n_options": len(t.inputs["options"]),
                              "biomirage_parse": parse_choice(txt, t.inputs["options"])})
            el = time.time() - t0
            print(f"[c2s] {ds.name}: {s + len(part)}/{len(tasks)} ({(s + len(part)) / el:.2f} tasks/s)", flush=True)
        w.close()


if __name__ == "__main__":
    main()
