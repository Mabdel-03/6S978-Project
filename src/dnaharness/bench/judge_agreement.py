"""Inter-judge agreement: re-judge a sample of the primary judge's (Qwen3-32B) prompts with a second judge
(default anthropic/claude-sonnet-5.5 through the Prime Inference gateway) and report agreement per key.

Both judges see exactly the same prompt text (judge.prompts / judge.trace_prompts) and are parsed with the same
parser (judge._parse). Two samples per prompt kind (answers, traces), drawn from the Qwen3-8B/14B/32B rows only:
  strat   stratified by condition x the primary judge's label vector, equal allocation per stratum (capped at the
          stratum size, remainder redistributed), so rare positives (flags_conflict, doubts_label) are all or
          mostly included. Reported raw, and inverse-probability weighted back to the population.
  random  a simple random sample (unbiased agreement estimate without weights). Overlaps with strat reuse calls.

The second judge sometimes reasons before its JSON and hits max_tokens (200); --retry-truncated re-asks only
those rows with a larger cap. Resume: every call is appended to <out>/calls.jsonl; re-running skips (kind, id, model, sample) already there.
A hard --budget-usd stops new requests once the running cost (including earlier runs) reaches it.
The API key is read from a file and never printed.

    python -m dnaharness.bench.judge_agreement --bench <bench>/v1 --out <bench>/v1/judge_agreement \\
        --n-strat 400 --n-random 250 --budget-usd 8 [--limit 10]   # v1 report used 250 (CLI default 150)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

from dnaharness.bench import judge as J
from dnaharness.bench.api_run import BASE_URL, KEY_FILE, _key

QWEN = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B"]
KINDS = {
    "answer": (J.prompts, "judged_Qwen3-32B.parquet", ("mech_consistent", "mech_correct_gold", "flags_conflict")),
    "trace": (J.trace_prompts, "judged_traces_Qwen3-32B.parquet", ("doubts_label", "relies_on_label")),
}


def _waterfill(sizes: dict, n: int) -> dict:
    """Equal allocation per stratum, capped at stratum size, remainder redistributed."""
    alloc, left, open_ = {s: 0 for s in sizes}, n, sorted(sizes, key=lambda s: sizes[s])
    while open_ and left > 0:
        share = max(1, left // len(open_))
        s = open_[0]
        if sizes[s] <= share:
            alloc[s] = sizes[s]
            left -= sizes[s]
            open_.pop(0)
        else:
            for s in open_:
                take = min(share, sizes[s], left)
                alloc[s] = take
                left -= take
            for s in open_[::-1]:                          # leftover from integer division
                if left and alloc[s] < sizes[s]:
                    alloc[s] += 1
                    left -= 1
            break
    return alloc


def build(bench: Path, kind: str, n_strat: int, n_random: int, seed: int):
    import pandas as pd
    fn, judged, keys = KINDS[kind]
    cond = {json.loads(l)["id"]: json.loads(l)["condition"] for l in open(bench / "items.jsonl")}
    prompts = {(m["id"], m["model"], m["sample"]): p for m, p in fn(bench, QWEN)}
    q = pd.read_parquet(bench / judged)
    q = q[q.model.isin(QWEN)].rename(columns={k: f"qwen_{k}" for k in keys})
    q["condition"] = q.id.map(cond)
    q = q[[(i, m, s) in prompts for i, m, s in zip(q.id, q.model, q["sample"])]].reset_index(drop=True)
    q["stratum"] = q.condition + "|" + q[[f"qwen_{k}" for k in keys]].apply(lambda c: c.map(str)).agg(",".join, axis=1)
    sizes = q.stratum.value_counts().to_dict()
    alloc = _waterfill(sizes, n_strat)
    rng = random.Random(seed)
    strat_idx, weight = [], {}
    for s, g in sorted(q.groupby("stratum").groups.items()):
        idx = sorted(g)
        pick = rng.sample(idx, alloc[s])
        strat_idx += pick
        for i in pick:
            weight[i] = sizes[s] / alloc[s]
    rand_idx = random.Random(seed + 1).sample(range(len(q)), min(n_random, len(q)))
    q["in_strat"] = q.index.isin(strat_idx)
    q["in_random"] = q.index.isin(rand_idx)
    q["weight"] = q.index.map(lambda i: weight.get(i, 0.0))
    q["kind"] = kind
    q = q[q.in_strat | q.in_random].reset_index(drop=True)
    q["prompt"] = [prompts[(i, m, s)] for i, m, s in zip(q.id, q.model, q["sample"])]
    return q.drop(columns=["raw", "judge"], errors="ignore"), keys


async def call_all(a, jobs, calls_path: Path, p_in: float, p_out: float, spent0: float) -> float:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.base_url, api_key=_key(a.key_file), timeout=120, max_retries=0)
    sem, lock = asyncio.Semaphore(a.concurrency), asyncio.Lock()
    st = {"spent": spent0, "n": 0, "err": 0, "stopped": False, "t0": time.time()}
    f = open(calls_path, "a")

    async def one(kind, key, prompt):
        async with sem:
            if st["stopped"] or st["spent"] >= a.budget_usd:
                st["stopped"] = True
                return
            kw = {"max_tokens": a.max_tokens}
            if a.temperature is not None:
                kw["temperature"] = a.temperature
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(
                        model=a.judge, messages=[{"role": "user", "content": prompt}], **kw)
                    if not r.choices:                      # gateway occasionally returns an empty response
                        raise RuntimeError("empty choices")
                    break
                except Exception as e:                                     # noqa: BLE001
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 403, 404):
                        st["err"] += 1
                        print(f"  {key[0]}: HTTP {code} {str(e)[:200]}", flush=True)
                        if code in (401, 403):
                            st["stopped"] = True
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            else:
                st["err"] += 1
                return
            u = r.usage
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            cost = pt / 1e6 * p_in + ct / 1e6 * p_out
            rec = {"kind": kind, "id": key[0], "model": key[1], "sample": int(key[2]), "judge": a.judge,
                   "raw": r.choices[0].message.content or "", "finish": r.choices[0].finish_reason,
                   "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += cost
                st["n"] += 1
                if st["n"] % 100 == 0:
                    print(f"  {st['n']}/{len(jobs)} done, ${st['spent']:.3f} spent, {st['err']} errors, "
                          f"{(time.time() - st['t0']) / 60:.1f} min", flush=True)

    async def safe(*x):
        try:
            await one(*x)
        except Exception as e:                                             # noqa: BLE001
            st["err"] += 1
            print(f"  {type(e).__name__} {str(e)[:200]}", flush=True)
    await asyncio.gather(*(safe(*j) for j in jobs))
    f.close()
    print(f"{st['n']} new calls, {st['err']} errors, total spent ${st['spent']:.3f}"
          + ("  [STOPPED: budget reached or auth error]" if st["stopped"] else ""), flush=True)
    return st["spent"]


def _stats(qa, ca, w=None):
    """Agreement, Cohen's kappa and confusion counts (rows: primary judge, cols: second judge)."""
    import numpy as np
    qa, ca = np.asarray(qa, bool), np.asarray(ca, bool)
    w = np.ones(len(qa)) if w is None else np.asarray(w, float)
    W = w.sum()
    cm = {(x, y): w[(qa == x) & (ca == y)].sum() for x in (True, False) for y in (True, False)}
    po = (cm[True, True] + cm[False, False]) / W
    pq, pc = cm[True, True] / W + cm[True, False] / W, cm[True, True] / W + cm[False, True] / W
    pe = pq * pc + (1 - pq) * (1 - pc)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return po, kappa, cm, pq, pc


def report(df, keys_by_kind, judge: str, spent: float) -> str:
    lines = [f"Judge agreement: primary Qwen3-32B vs second {judge}; total spend ${spent:.2f}",
             "confusion = TT/TF/FT/FF with first letter = Qwen, second = second judge; pos% = share labelled true",
             "strat = stratified sample (raw); strat-w = same, inverse-probability weighted to the population;",
             "random = simple random sample. Rows with an unparsed label in either judge are dropped.", ""]
    hdr = f"{'kind':6} {'key':18} {'sample':8} {'n':>4} {'agree':>6} {'kappa':>6}  {'TT':>5} {'TF':>5} {'FT':>5} {'FF':>5}  {'Qpos%':>5} {'Cpos%':>5}"
    lines.append(hdr)
    for kind, keys in keys_by_kind.items():
        d = df[df.kind == kind]
        for k in keys:
            ok = d[f"qwen_{k}"].notna() & d[f"claude_{k}"].notna()
            for name, sel, wcol in [("strat", d.in_strat, None), ("strat-w", d.in_strat, "weight"),
                                    ("random", d.in_random, None)]:
                s = d[sel & ok]
                if not len(s):
                    continue
                po, kap, cm, pq, pc = _stats(s[f"qwen_{k}"], s[f"claude_{k}"], s[wcol] if wcol else None)
                if wcol:
                    tot = s[wcol].sum()
                    cm = {c: v / tot * len(s) for c, v in cm.items()}
                lines.append(f"{kind:6} {k:18} {name:8} {len(s):4d} {po:6.3f} {kap:6.3f}  "
                             + " ".join(f"{cm[c]:5.0f}" for c in [(True, True), (True, False), (False, True), (False, False)])
                             + f"  {100 * pq:5.1f} {100 * pc:5.1f}")
        lines.append("")
    for kind, keys in keys_by_kind.items():
        d = df[(df.kind == kind) & df.in_strat]
        lines.append(f"{kind}: per condition in the stratified sample: n / agreement / weighted positive rate "
                     f"Qwen->second judge")
        for c, g in d.groupby("condition"):
            parts = []
            for k in keys:
                ok = g[f"qwen_{k}"].notna() & g[f"claude_{k}"].notna()
                h = g[ok]
                rq, rc = ((h[f"{j}_{k}"].astype(float) * h.weight).sum() / h.weight.sum() for j in ("qwen", "claude"))
                parts.append(f"{k}={ok.sum()}/{(h[f'qwen_{k}'] == h[f'claude_{k}']).mean():.2f}/{rq:.2f}->{rc:.2f}")
            lines.append(f"  {c:15} " + "  ".join(parts))
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    import pandas as pd
    from openai import OpenAI
    from dnaharness.bench.api_run import prices
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--judge", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--n-strat", type=int, default=400, help="stratified sample size per kind")
    ap.add_argument("--n-random", type=int, default=150, help="simple random sample size per kind")
    ap.add_argument("--kinds", nargs="*", default=list(KINDS))
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None, help="only make this many new calls (cost pilot)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--retry-truncated", action="store_true",
                    help="re-call only rows whose reply hit max_tokens before giving parseable JSON (the later call "
                         "replaces the earlier one; at T=0 the first tokens are the same, so this equals a larger cap)")
    ap.add_argument("--retry-max-tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.0, help="pass a negative value to omit it")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--key-file", type=Path, default=KEY_FILE)
    ap.add_argument("--price-in", type=float, default=2.0, help="USD/Mtok fallback if the catalog has no price")
    ap.add_argument("--price-out", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.temperature is not None and a.temperature < 0:
        a.temperature = None
    a.out.mkdir(parents=True, exist_ok=True)
    calls_path = a.out / "calls.jsonl"

    samples, keys_by_kind = [], {}
    for kind in a.kinds:
        s, keys = build(a.bench, kind, a.n_strat, a.n_random, a.seed)
        samples.append(s)
        keys_by_kind[kind] = keys
        print(f"{kind}: {int(s.in_strat.sum())} stratified + {int(s.in_random.sum())} random "
              f"({len(s)} unique prompts)", flush=True)
    sample = pd.concat(samples, ignore_index=True)

    done, spent = {}, 0.0
    if calls_path.exists():
        for l in open(calls_path):
            r = json.loads(l)
            if r["judge"] == a.judge:
                done[(r["kind"], r["id"], r["model"], r["sample"])] = r
                spent += r["cost_usd"]
    if not a.report_only:
        jobs = [(k, (i, m, s), p) for k, i, m, s, p in
                zip(sample.kind, sample.id, sample.model, sample["sample"], sample.prompt) if (k, i, m, int(s)) not in done]
        if a.retry_truncated:                              # re-ask calls cut off at max_tokens before the JSON
            first = {kind: ks[0] for kind, ks in keys_by_kind.items()}
            jobs = [(k, (i, m, s), p) for k, i, m, s, p in
                    zip(sample.kind, sample.id, sample.model, sample["sample"], sample.prompt)
                    if (r := done.get((k, i, m, int(s)))) and r["finish"] == "length"
                    and J._parse(r["raw"], keys_by_kind[k])[first[k]] is None]
            a.max_tokens = a.retry_max_tokens
        if a.limit:
            jobs = random.Random(a.seed + 2).sample(jobs, min(a.limit, len(jobs)))
        try:
            p_in, p_out = prices(OpenAI(base_url=a.base_url, api_key=_key(a.key_file)), a.judge)
        except SystemExit:
            p_in, p_out = 0.0, 0.0
        if not (p_in and p_out):
            p_in, p_out = a.price_in, a.price_out
        print(f"{a.judge}: ${p_in}/${p_out} per Mtok, {len(jobs)} calls to make, ${spent:.3f} already spent, "
              f"budget ${a.budget_usd:.2f}", flush=True)
        spent = asyncio.run(call_all(a, jobs, calls_path, p_in, p_out, spent))
        done, spent = {}, 0.0
        for l in open(calls_path):
            r = json.loads(l)
            if r["judge"] == a.judge:
                done[(r["kind"], r["id"], r["model"], r["sample"])] = r
                spent += r["cost_usd"]

    rows = []
    for rec in sample.drop(columns=["prompt"]).to_dict("records"):
        r = done.get((rec["kind"], rec["id"], rec["model"], int(rec["sample"])))
        if r is None:
            continue
        keys = keys_by_kind[rec["kind"]]
        rec.update({f"claude_{k}": v for k, v in J._parse(r["raw"], keys).items()})
        rec.update(claude_raw=r["raw"], claude_finish=r["finish"], cost_usd=r["cost_usd"], judge2=a.judge)
        rows.append(rec)
    df = pd.DataFrame(rows)
    if not len(df):
        print("no judged rows yet")
        return
    unp = {k: float(df[df.kind == kind][f"claude_{k}"].isna().mean()) for kind, ks in keys_by_kind.items() for k in ks}
    print("second-judge unparsed:", {k: round(v, 4) for k, v in unp.items()})
    df.to_parquet(a.out / "judge_agreement.parquet")
    txt = report(df, keys_by_kind, a.judge, spent)
    (a.out / "report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
