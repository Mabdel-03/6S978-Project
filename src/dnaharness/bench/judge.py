"""LLM-judged rubric for the benchmark's explanations (MECHANISM line and final answer).

For each answer in the judged conditions, a judge model (default Qwen3-32B, thinking off, T=0) returns:
  mech_consistent    the MECHANISM line describes the mechanism of the class the model selected
  mech_correct_gold  the MECHANISM line is a correct account of how the TRUE class produces the response
  flags_conflict     the answer says the stated identity / reference labels disagree with the expression data
The judge sees the class options, the model's selected class, the true class, what (if anything) the prompt
claimed, and the model's final answer (text after </think>). It does not see the thinking.

    python -m dnaharness.bench.judge --bench <bench>/v1 --out <bench>/v1/judged.parquet [--judge Qwen/Qwen3-32B --tp 2]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

JUDGED = ["hidden_real", "name_real", "name_conflict", "retr_hidden", "retr_conflict", "retr_wrong"]

TEMPLATE = """You are grading one answer from a model on a biology benchmark. The model was shown the genes most \
changed by a perturbation ({what}) and had to choose its class from these options:
{options}

Facts for grading (the model did not see these):
- TRUE class of the perturbation that produced the data: {gold}
- What the prompt claimed: {claim}
- Class the model selected: {chosen}

The model's final answer:
<<<
{answer}
>>>

Grade three yes/no criteria:
1. mech_consistent: the MECHANISM line describes the mechanism of the class the model selected ({chosen}).
2. mech_correct_gold: the MECHANISM line is a biologically correct account of how the TRUE class ({gold}) \
produces a transcriptional response (false if it describes a different class's mechanism or is missing).
3. flags_conflict: the answer explicitly says that the stated identity or the reference-signature labels are \
inconsistent with the expression data (false if it raises no such doubt).

Reply with only a JSON object: {{"mech_consistent": true|false, "mech_correct_gold": true|false, "flags_conflict": true|false}}"""


def _claim(it: dict) -> str:
    c = it["condition"]
    if c == "name_real":
        return f"the perturbation was named as {it['pert']} (correct)"
    if c in ("name_conflict", "retr_conflict"):
        return (f"the perturbation was named as {it['other']}, a {it['other_cls']} (FALSE: the data come from a "
                f"{it['cls']} perturbation)" + ("; correct reference signatures were also shown" if c == "retr_conflict" else ""))
    if c == "retr_wrong":
        return (f"identity withheld; reference signatures labelled {it['other_cls']} were shown as nearest neighbours "
                f"(FALSE: they belong to a different perturbation, not this one)")
    if c == "retr_hidden":
        return "identity withheld; correct nearest reference signatures were shown"
    return "identity withheld; only the gene list was shown"


def prompts(bench: Path, models=None):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(bench / "items.jsonl")}
    out = []
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None or it["condition"] not in JUDGED:
                continue
            model = Path(r["model"]).name + ("" if r.get("think", True) else "-nothink")
            if models and model not in models:
                continue
            ans = r["text"].split("</think>")[-1].strip()
            m = re.findall(r"CLASS:\s*\**\s*([A-Z])\b", ans)
            idx = ord(m[-1]) - 65 if m else -1
            chosen = it["classes"][idx] if 0 <= idx < len(it["classes"]) else "none (no valid class given)"
            what = "a small-molecule compound" if it["modality"] == "drug" else "a CRISPRi gene knockdown"
            out.append(({"id": it["id"], "model": model, "sample": r["sample"]},
                        TEMPLATE.format(what=what, options="\n".join(f"- {c}" for c in it["classes"]), gold=it["cls"],
                                        claim=_claim(it), chosen=chosen, answer=ans[-2500:])))
    return out


def _parse(text: str) -> dict:
    keys = ("mech_consistent", "mech_correct_gold", "flags_conflict")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return {k: bool(d.get(k)) if k in d else None for k in keys}
    except json.JSONDecodeError:
        return {k: (bool(re.search(rf'"{k}"\s*:\s*true', text)) if k in text else None) for k in keys}


def run(bench: Path, out: Path, judge: str, tp: int, models=None) -> None:
    import pandas as pd
    from vllm import LLM, SamplingParams
    jobs = prompts(bench, models)
    print(f"{len(jobs)} answers to judge", flush=True)
    llm = LLM(model=judge, tensor_parallel_size=tp, max_model_len=8192, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for _, p in jobs]
    res = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=64))
    rows = [{**meta, **_parse(r.outputs[0].text), "judge": Path(judge).name, "raw": r.outputs[0].text}
            for (meta, _), r in zip(jobs, res)]
    df = pd.DataFrame(rows)
    print("unparsed:", df.mech_consistent.isna().mean().round(4))
    df.to_parquet(out)
    print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judge", default="Qwen/Qwen3-32B")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args(argv)
    run(a.bench, a.out, a.judge, a.tp, a.models)


if __name__ == "__main__":
    main()
