"""Independent second-family LLM judge (vLLM or API) and inter-judge agreement report.

Addresses `benchmark/README.md`'s same-family judge caveat ("A second judge is still to do")
without modifying `bench/v1`. Supports:
  - Running a non-Qwen judge via local vLLM on ORCD (e.g. `google/gemma-3-27b-it`,
    `mistralai/Mistral-Small-24B-Instruct-2501`, `meta-llama/Llama-3.3-70B-Instruct`) OR via an
    OpenAI-compatible API (e.g. Claude / GPT).
  - Stratified validation slices (`--per-stratum`) across `(source, model, condition)` for fast,
    balanced calibration, or full evaluation (`--per-stratum 0`).
  - Answer rubric (exact `bench/judge.py` keys `mech_consistent`, `mech_correct_gold`,
    `flags_conflict`, plus optional directional-grounding criteria `dir_grounded`, `dir_contradicted`).
  - Blinded trace rubric (exact `bench/judge.py --traces` keys `doubts_label`, `relies_on_label`).
  - `compare` subcommand computing raw agreement, Cohen's kappa, PABAK, and per-condition
    breakdown against the primary Qwen3-32B judge parquet.

Usage:
  python -m dnaharness.bench_ext.second_judge vllm --bench <bench>/v1 \\
      --judge google/gemma-3-27b-it --tp 2 --per-stratum 15 \\
      --out <bench>/v1_ext/second_judge/judged_answers_gemma-3-27b-it.parquet
  python -m dnaharness.bench_ext.second_judge vllm --bench <bench>/v1 --traces \\
      --judge google/gemma-3-27b-it --tp 2 --per-stratum 15 \\
      --out <bench>/v1_ext/second_judge/judged_traces_gemma-3-27b-it.parquet
  python -m dnaharness.bench_ext.second_judge compare \\
      --judge-a <bench>/v1/judged_Qwen3-32B.parquet \\
      --judge-b <bench>/v1_ext/second_judge/judged_answers_gemma-3-27b-it.parquet \\
      --out <bench>/v1_ext/second_judge/agreement_answers.txt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.judge import JUDGED, TRACE_JUDGED, _parse, prompts as answer_prompts, trace_prompts
from dnaharness.bench_ext._backend import BatchedGenerator, render_chat_prompt
from dnaharness.bench_ext.grounding_audit import extract_prompt_genes

GROUNDED_ANSWER_SUFFIX = """

In addition, check directional grounding against the measured genes shown to the model:
- Shown UP-regulated genes: {up}
- Shown DOWN-regulated genes: {down}

4. dir_grounded: the MECHANISM line cites at least one gene from the shown lists above with the CORRECT direction (up vs down).
5. dir_contradicted: the MECHANISM line cites a shown gene with the OPPOSITE direction from the shown lists above.

Reply with only a JSON object: {{"mech_consistent": true|false, "mech_correct_gold": true|false, "flags_conflict": true|false, "dir_grounded": true|false, "dir_contradicted": true|false}}"""


def build_jobs(
    bench: Path,
    traces: bool = False,
    with_grounding: bool = False,
    models: list[str] | None = None,
    per_stratum: int = 0,
    seed: int = 0,
) -> tuple[list[tuple[dict, str]], tuple[str, ...]]:
    """Build judge jobs (optionally stratified by (source, model, condition))."""
    items = {json.loads(l)["id"]: json.loads(l) for l in open(bench / "items.jsonl", encoding="utf-8") if l.strip()}
    raw_jobs = trace_prompts(bench, models) if traces else answer_prompts(bench, models)
    if traces:
        keys = ("doubts_label", "relies_on_label")
        jobs = raw_jobs
    elif with_grounding:
        keys = ("mech_consistent", "mech_correct_gold", "flags_conflict", "dir_grounded", "dir_contradicted")
        jobs = []
        for meta, p in raw_jobs:
            it = items[meta["id"]]
            up, dn = extract_prompt_genes(it["prompt"])
            base = p.rsplit("\n\nReply with only a JSON object:", 1)[0]
            ext = base + GROUNDED_ANSWER_SUFFIX.format(
                up=", ".join(sorted(up)[:50]) or "none",
                down=", ".join(sorted(dn)[:50]) or "none",
            )
            jobs.append((meta, ext))
    else:
        keys = ("mech_consistent", "mech_correct_gold", "flags_conflict")
        jobs = raw_jobs

    # Restrict to evidence-sufficient items when stratifying so calibration aligns with headline metrics.
    if per_stratum > 0:
        rng = random.Random(seed)
        buckets: dict[tuple[str, str, str], list[tuple[dict, str]]] = defaultdict(list)
        for meta, p in jobs:
            it = items[meta["id"]]
            if not it.get("knn_correct", True):
                continue
            buckets[(it["source"], meta["model"], it["condition"])].append((meta, p))
        sampled = []
        for k in sorted(buckets):
            b = buckets[k]
            rng.shuffle(b)
            sampled.extend(b[:per_stratum])
        jobs = sampled
    return jobs, keys


def run_vllm_judge(
    bench: Path,
    out: Path,
    judge: str,
    tp: int = 1,
    models: list[str] | None = None,
    traces: bool = False,
    with_grounding: bool = False,
    per_stratum: int = 0,
    seed: int = 0,
    backend: str = "auto",
    batch_size: int = 16,
) -> pd.DataFrame:
    """Run a local judge (vLLM or Transformers) and write parquet results."""
    jobs, keys = build_jobs(bench, traces=traces, with_grounding=with_grounding,
                           models=models, per_stratum=per_stratum, seed=seed)
    gen = BatchedGenerator(judge, backend=backend, tp=tp,
                           max_model_len=16384 if traces else 8192, batch_size=batch_size)
    print(f"[second_judge {gen.backend}] {judge}: {len(jobs)} {'traces' if traces else 'answers'}", flush=True)
    texts = [render_chat_prompt(gen.tok, p, think=False) for _, p in jobs]
    res = gen.generate(texts, n=1, temperature=0.0, max_tokens=96)
    rows = [{**meta, **_parse(samples[0][0], keys), "judge": Path(judge).name, "raw": samples[0][0]}
            for (meta, _), samples in zip(jobs, res)]
    df = pd.DataFrame(rows)
    print("unparsed:", round(float(df[keys[0]].isna().mean()), 4))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print("wrote", out)
    return df


async def _run_api_judge_async(a) -> None:
    from openai import AsyncOpenAI

    key = os.environ[a.api_key_env].strip() if (a.api_key_env and os.environ.get(a.api_key_env)) else a.key_file.read_text().strip()
    jobs, keys = build_jobs(a.bench, traces=a.traces, with_grounding=a.with_grounding,
                           models=a.models, per_stratum=a.per_stratum, seed=a.seed)
    ckpt = a.out.with_suffix(".jsonl")
    done: dict[tuple[str, str, int], dict] = {}
    if ckpt.exists():
        for line in open(ckpt, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done[(r["id"], r["model"], int(r["sample"]))] = r

    todo = [(m, p) for m, p in jobs if (m["id"], m["model"], int(m["sample"])) not in done]
    print(f"[second_judge API] {a.judge}: {len(todo)}/{len(jobs)} pending", flush=True)

    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=180, max_retries=0)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    f = ckpt.open("a", encoding="utf-8")

    async def one(meta, p):
        async with sem:
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(
                        model=a.judge,
                        messages=[{"role": "user", "content": p}],
                        temperature=0.0,
                        max_tokens=128,
                    )
                    break
                except Exception:  # noqa: BLE001
                    await asyncio.sleep(min(30, 2 ** attempt + random.random()))
            else:
                return
            txt = r.choices[0].message.content or ""
            rec = {**meta, **_parse(txt, keys), "judge": Path(a.judge).name, "raw": txt}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[(meta["id"], meta["model"], int(meta["sample"]))] = rec

    await asyncio.gather(*(one(m, p) for m, p in todo))
    f.close()
    df = pd.DataFrame(list(done.values()))
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df)} judged rows -> {a.out}")


def cohen_kappa(y1: np.ndarray, y2: np.ndarray) -> tuple[float, float, float]:
    """Return (raw_agreement, cohen_kappa, pabak) for boolean arrays y1, y2."""
    n = len(y1)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    po = float((y1 == y2).mean())
    p1 = float(y1.mean())
    p2 = float(y2.mean())
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    pabak = 2.0 * po - 1.0
    return po, kappa, pabak


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def compare_judges(path_a: Path, path_b: Path, out: Path | None = None) -> pd.DataFrame:
    """Compute inter-judge agreement (raw, Cohen's kappa, PABAK) across shared judged keys."""
    a = _read_table(path_a)
    b = _read_table(path_b)
    ja = str(a["judge"].iloc[0]) if "judge" in a.columns and len(a) else path_a.stem
    jb = str(b["judge"].iloc[0]) if "judge" in b.columns and len(b) else path_b.stem

    candidate_keys = ["mech_consistent", "mech_correct_gold", "flags_conflict",
                      "doubts_label", "relies_on_label", "dir_grounded", "dir_contradicted"]
    shared_keys = [k for k in candidate_keys if k in a.columns and k in b.columns]
    m = a.merge(b, on=["id", "model", "sample"], suffixes=("_a", "_b"))

    rows = []
    for k in shared_keys:
        sub = m[[f"{k}_a", f"{k}_b"]].dropna()
        y1 = sub[f"{k}_a"].astype(bool).values
        y2 = sub[f"{k}_b"].astype(bool).values
        po, kappa, pabak = cohen_kappa(y1, y2)
        rows.append({
            "criterion": k, "n": len(sub),
            f"rate_{ja}": float(y1.mean()) if len(y1) else np.nan,
            f"rate_{jb}": float(y2.mean()) if len(y2) else np.nan,
            "raw_agree": po, "cohen_kappa": kappa, "pabak": pabak,
            "a_true_b_false": int((y1 & ~y2).sum()),
            "a_false_b_true": int((~y1 & y2).sum()),
        })
    res = pd.DataFrame(rows)
    txt = f"# Inter-Judge Agreement: {ja} vs {jb} (n_overlap={len(m)})\n\n" + res.round(3).to_string(index=False) + "\n"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(txt, encoding="utf-8")
        res.to_csv(out.with_suffix(".csv"), index=False)
    print(txt)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("vllm", "api"):
        p = sub.add_parser(name)
        p.add_argument("--bench", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--judge", required=True)
        p.add_argument("--models", nargs="*", default=None)
        p.add_argument("--traces", action="store_true")
        p.add_argument("--with-grounding", action="store_true")
        p.add_argument("--per-stratum", type=int, default=0, help=">0 for balanced calibration slice per (source,model,cond)")
        p.add_argument("--seed", type=int, default=0)
        if name == "vllm":
            p.add_argument("--tp", type=int, default=1)
            p.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
            p.add_argument("--batch-size", type=int, default=16)
        else:
            p.add_argument("--base-url", default="https://api.pinference.ai/api/v1")
            p.add_argument("--key-file", type=Path, default=Path.home() / ".config" / "prime" / "api_key")
            p.add_argument("--api-key-env", default=None)
            p.add_argument("--concurrency", type=int, default=12)

    c = sub.add_parser("compare")
    c.add_argument("--judge-a", type=Path, required=True)
    c.add_argument("--judge-b", type=Path, required=True)
    c.add_argument("--out", type=Path, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "vllm":
        run_vllm_judge(a.bench, a.out, a.judge, a.tp, a.models, a.traces, a.with_grounding,
                       a.per_stratum, a.seed, backend=a.backend, batch_size=a.batch_size)
    elif a.cmd == "api":
        asyncio.run(_run_api_judge_async(a))
    else:
        compare_judges(a.judge_a, a.judge_b, a.out)


if __name__ == "__main__":
    main()
