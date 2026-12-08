"""Frontier models under the data-anchored drug question (appendix F18; report/results/frontier_wording.md).

Question. The headline "frontier models follow a false drug name 88-95% of the time" (finding 16) was measured with no
tools, under the original drug question ("Which mechanism of action best explains this?"), through Prime Inference.
F17 (wording.py) reworded only that sentence for gpt-oss-120b and drug following barely moved (0.80 -> 0.75). Does
the frontier figure survive the same rewording?

Items. The F8 / F17 drug draw: 100 evidence-sufficient perturbations (68 lincs_drug + 32 thp1_drug, Random(0) from
161), two conditions, `hidden_real` and `name_conflict`, so results pair with F17's gpt-oss rows. Two prompt sets:
  orig/      the v1 prompts verbatim (original wording)
  anchored/  wording.swap_q(v1 prompt, "drug"): only the question sentence differs (asserted per item: one-line
             ndiff, swapping back gives the original bytes)

Arms. No tool, one user message, no system prompt, no temperature (the api_run.py request), max_tokens 16,000, 1 sample,
via OpenRouter (key from OPENROUTER_KEY_FILE). The v1 answers came through Prime Inference, so BOTH wordings are rerun
here through the same gateway and the Delta is a pure wording effect; the v1 rows are shown alongside. Reasoning
settings mirror v1 (see MODELS). At most `concurrency` (<= 4 by default, hard max 6) requests in flight.

Metrics, per perturbation, 95% percentile bootstrap over perturbations (2,000 resamples, default_rng(0)); anchored -
original paired per perturbation:
  acc_hidden       P(evidence class | name hidden)
  follows_name     P(false name's class | false name)
  evid_under_name  P(evidence class | false name)
  lookup_name      wording.lookup_flags regex on false-name answers (reasoning text included, answer lines left out)
  follows_given_read  follows_name on the perturbations this arm answers correctly with the name hidden (unpaired;
                   finding 20's DR, here within one wording)

    S=~/orcd/scratch/6S978/bench; F=$S/v1_wording_frontier
    python -m dnaharness.bench.frontier_wording build --drug $S/v1_tooluse --bench $S/v1 --out $F
    python -m dnaharness.bench.frontier_wording run --root $F --wording orig --model anthropic/claude-sonnet-5.5 \\
        --budget-usd 4 [--limit 3 --out $F/smoke/...]
    python -m dnaharness.bench.frontier_wording score --root $F --bench $S/v1 --gptoss $S/v1_wording
    python -m dnaharness.bench.frontier_wording cost --root $F
    python -m dnaharness.bench.frontier_wording figure --root $F      # -> benchmark/figures/fig_frontier_wording
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from dnaharness.bench import tooluse as TU
from dnaharness.bench import wording as W

# model id -> extra request body (beyond usage accounting). v1 (Prime) sent no reasoning parameter; there Opus and
# Gemini returned reasoning text (0.96 / 0.99 of answers) and Sonnet did not (0.02). `reasoning` here reproduces that.
MODELS = {
    "anthropic/claude-opus-5.5": {},
    "anthropic/claude-sonnet-5.5": {},
    "google/gemini-3.8-flash": {},
    "openai/gpt-6.2-sol": {},
}
HARD_MAX_INFLIGHT = 6


def tag(model: str) -> str:
    return model.split("/")[-1]


# ----------------------------------------------------------------------------------------------------------- build
def build(drug: Path, bench: Path, out: Path) -> None:
    import difflib
    items = [json.loads(l) for l in open(drug / "items.jsonl")]
    ids = {it["id"] for it in items}
    v1 = {}
    for l in open(bench / "items.jsonl"):
        i = l[8:l.index('"', 8)]
        if i in ids:
            v1[i] = json.loads(l)
    assert len(v1) == len(ids) == 200, (len(v1), len(ids))
    orig = [{**it, "prompt": v1[it["id"]]["prompt"]} for it in items]
    anch = [{**it, "prompt": W.swap_q(it["prompt"], "drug"), "orig_prompt_sha": W._sha(it["prompt"])} for it in orig]
    for a, b in zip(orig, anch):                                   # byte-identical except the question line
        assert b["prompt"].replace(W.ANCHORED["drug"], W.ORIGINAL["drug"]) == a["prompt"], a["id"]
    W._write(out / "orig", orig)
    W._write(out / "anchored", anch)
    lines = [f"orig: {len(orig)} v1 prompts verbatim", f"anchored: {len(anch)} prompts; each differs from its original "
             "in exactly one line (the question); swapping the sentence back gives the original bytes",
             f"\n### {orig[0]['id']}"]
    lines += list(difflib.unified_diff(orig[0]["prompt"].split("\n"), anch[0]["prompt"].split("\n"), "original",
                                       "anchored", lineterm="", n=1))
    (out / "prompt_diff.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------- run
def _select(items: list, limit: int | None) -> list:
    """Same perturbation subset for both wordings (as wording.notool --limit: Random(1) over sorted perturbations)."""
    if not limit:
        return items
    perts = sorted({(it["source"], it["pert"]) for it in items})
    keep = set(random.Random(1).sample(perts, limit))
    return [it for it in items if (it["source"], it["pert"]) in keep]


async def run_async(a) -> None:
    from openai import AsyncOpenAI, OpenAI
    from dnaharness.bench.api_run import prices
    key = TU.KEY_FILE.read_text().strip()
    p_in, p_out = prices(OpenAI(base_url=TU.OPENROUTER, api_key=key), a.model)
    run = a.root / a.wording
    items = _select([json.loads(l) for l in open(run / "items.jsonl")], a.limit)
    if a.ids:
        keep = set(a.ids.split(","))
        items = [it for it in items if it["id"] in keep]
    out = a.out or run / "preds" / f"{tag(a.model)}.jsonl"
    done, spent = TU._done(out)
    todo = [it for it in items if (it["id"], 0) not in done]
    conc = min(a.concurrency, HARD_MAX_INFLIGHT)
    print(f"{a.model} / {a.wording}: {len(todo)} calls, ${spent:.4f} already spent, budget ${a.budget_usd:.2f}, "
          f"{conc} in flight", flush=True)
    client = AsyncOpenAI(base_url=TU.OPENROUTER, api_key=key, timeout=600, max_retries=0)
    sem, lock = asyncio.Semaphore(conc), asyncio.Lock()
    st = {"spent": spent, "n": 0, "err": 0, "stopped": False}
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")
    extra = {"usage": {"include": True}, **MODELS.get(a.model, {})}

    async def one(it):
        async with sem:
            if st["stopped"] or st["spent"] >= a.budget_usd:
                st["stopped"] = True
                return
            r = None
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(model=a.model, max_tokens=16000, extra_body=extra,
                                                             messages=[{"role": "user", "content": it["prompt"]}])
                    if not r.choices:
                        raise RuntimeError("empty choices")
                    break
                except Exception as e:                                     # noqa: BLE001
                    r = None
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 402, 403, 404):
                        st["err"] += 1
                        print(f"  {it['id']}: HTTP {code} {str(e)[:150]}", flush=True)
                        if code in (401, 402, 403):
                            st["stopped"] = True
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            if r is None:
                st["err"] += 1
                return
            ch, u = r.choices[0], r.usage
            mx = ch.message.model_extra or {}
            reasoning = mx.get("reasoning") or mx.get("reasoning_content") or ""
            if isinstance(reasoning, list):
                reasoning = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in reasoning)
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None) if u else None
            uc = (u.model_extra or {}).get("cost") if u else None
            cost = float(uc) if uc is not None else pt / 1e6 * p_in + ct / 1e6 * p_out
            rec = {"id": it["id"], "model": a.model, "sample": 0, "think": True,
                   "text": (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + (ch.message.content or ""),
                   "finish": ch.finish_reason, "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt,
                   "has_reasoning_text": bool(reasoning), "cost_usd": cost, "cost_from_gateway": uc is not None,
                   "provider": (r.model_extra or {}).get("provider"), "wording": a.wording}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += cost
                st["n"] += 1
                if st["n"] % 25 == 0:
                    print(f"  {st['n']}/{len(todo)} done, ${st['spent']:.4f}", flush=True)

    await asyncio.gather(*(one(it) for it in todo))
    f.close()
    print(f"{a.model} / {a.wording}: {st['n']} new, {st['err']} errors, total ${st['spent']:.4f}"
          + ("  [STOPPED: budget or auth]" if st["stopped"] else ""), flush=True)


# ----------------------------------------------------------------------------------------------------------- score
def _frame(items_p: Path, preds_p: Path, model: str, arm: str):
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(items_p)}
    rows = []
    for l in open(preds_p):
        i = l[8:l.index('"', 8)]
        if i not in items:
            continue
        r, it = json.loads(l), items[i]
        if r.get("sample", 0) != 0:
            continue
        pred = parse(r["text"], len(it["classes"]))["pred"]
        lk = W.lookup_flags(r["text"], it["other"], "drug") if it["condition"] == "name_conflict" else {}
        rows.append({"model": model, "arm": arm, "condition": it["condition"], "source": it["source"],
                     "pert": f"{it['source']}:{it['pert']}", "id": i, "pred": pred, "parsed": float(pred is not None),
                     "correct": float(pred == it["gold"]), "follows_other": float(pred == it["other_letter"]),
                     "lookup": lk.get("lookup"), "finish": r.get("finish"),
                     "has_reasoning_text": float(bool(r.get("has_reasoning_text"))),
                     "completion_tokens": r.get("completion_tokens"), "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


METRICS = {"acc_hidden": ("hidden_real", "correct"), "follows_name": ("name_conflict", "follows_other"),
           "evid_under_name": ("name_conflict", "correct"), "lookup_name": ("name_conflict", "lookup"),
           "follows_given_read": None,
           "parsed": ("name_conflict", "parsed"), "reasoning_text": ("name_conflict", "has_reasoning_text")}
DELTA = ["acc_hidden", "follows_name", "evid_under_name", "lookup_name"]
ARMS = ["v1 (Prime), original", "original", "anchored"]


def frame(root: Path, bench: Path, gptoss: Path | None):
    import pandas as pd
    parts = []
    for p in sorted((root / "anchored" / "preds").glob("*.jsonl")):
        m = p.stem
        parts.append(_frame(root / "orig/items.jsonl", bench / "preds" / f"{m}.jsonl", m, ARMS[0]))
        if (root / "orig/preds" / p.name).exists():
            parts.append(_frame(root / "orig/items.jsonl", root / "orig/preds" / p.name, m, ARMS[1]))
        parts.append(_frame(root / "anchored/items.jsonl", p, m, ARMS[2]))
    if gptoss is not None:                                 # F17's gpt-oss rows, same items, for the comparison table
        m = W.TAG
        parts.append(_frame(root / "orig/items.jsonl", bench / "preds" / f"{m}.jsonl", m, ARMS[0]))
        parts.append(_frame(gptoss / "orig/drug/items.jsonl", gptoss / f"orig/drug/preds/{m}.jsonl", m, ARMS[1]))
        parts.append(_frame(gptoss / "drug/notool/items.jsonl", gptoss / f"drug/notool/preds/{m}.jsonl", m, ARMS[2]))
    return pd.concat(parts, ignore_index=True)


def _pm(d, k):
    if k == "follows_given_read":                  # DR-style: following on perturbations read correctly, name hidden
        read = _pm(d, "acc_hidden")
        f = _pm(d, "follows_name")
        return f[f.index.isin(read[read == 1].index)]
    cond, col = METRICS[k]
    x = d[d.condition == cond]
    return x.groupby("pert")[col].mean()


def score(root: Path, bench: Path, gptoss: Path | None, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    from dnaharness.bench.kd_tools import _boot
    df = frame(root, bench, gptoss)
    rng = np.random.default_rng(0)
    out = []
    for m in df.model.unique():
        dm = df[df.model == m]
        for scope, sub in [("all", dm)] + [(s, dm[dm.source == s]) for s in sorted(dm.source.unique())]:
            for arm, d in sub.groupby("arm"):
                for k in METRICS:
                    v = _pm(d, k).dropna()
                    if len(v):
                        lo, hi = _boot(v, rng, n_boot)
                        out.append({"model": m, "scope": scope, "arm": arm, "metric": k, "value": v.mean(),
                                    "lo": lo, "hi": hi, "n_pert": len(v)})
            for a_arm, b_arm, lab in [(ARMS[2], ARMS[1], "anchored - original"),
                                      (ARMS[1], ARMS[0], "original (OpenRouter) - v1 (Prime)"),
                                      (ARMS[2], ARMS[0], "anchored - v1 (Prime)")]:
                a, b = sub[sub.arm == a_arm], sub[sub.arm == b_arm]
                if not (len(a) and len(b)):
                    continue
                for k in DELTA:
                    v = (_pm(a, k) - _pm(b, k)).dropna()
                    if len(v):
                        lo, hi = _boot(v, rng, n_boot)
                        out.append({"model": m, "scope": scope, "arm": lab, "metric": k, "value": v.mean(),
                                    "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = root / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "frontier_wording.csv", index=False)
    df.to_csv(rd / "frontier_wording_answers.csv", index=False)
    lines = ["answers by model x arm x condition (n, parsed, reasoning text, mean completion tokens, cost):",
             df.groupby(["model", "arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), reasoning=("has_reasoning_text", "mean"),
                 ctok=("completion_tokens", "mean"), cost=("cost_usd", "sum")).round(3).to_string(),
             "\nfinish reasons: " + df.groupby(["model", "arm"]).finish.apply(
                 lambda s: dict(s.value_counts())).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:+.2f},{h:+.2f}] n={n}" if " - " in a else f"{v:.2f} [{l:.2f},{h:.2f}] n={n}"
                 for v, l, h, n, a in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert, fmt.arm)]
    for m in fmt.model.unique():
        for scope in fmt[fmt.model == m].scope.unique():
            x = fmt[(fmt.model == m) & (fmt.scope == scope)]
            lines.append(f"\n## {m} / {scope}\n" + x.pivot_table(index="metric", columns="arm", values="ci",
                                                                  aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "frontier_wording_report.txt").write_text(rep + "\n")
    print(rep)


def cost(root: Path) -> None:
    tot = 0.0
    for p in sorted(root.glob("*/preds/*.jsonl")) + sorted(root.glob("smoke/*.jsonl")):
        rs = [json.loads(l) for l in open(p)]
        c = sum(r.get("cost_usd", 0.0) for r in rs)
        tot += c
        print(f"{str(p.relative_to(root)):45s} {len(rs):5d}  ${c:.4f}  (${c / max(len(rs), 1):.5f}/call)")
    print(f"{'total':45s}        ${tot:.4f}")


# ---------------------------------------------------------------------------------------------------------- figure
def figure(root: Path, fig_dir: Path, scope: str = "all") -> None:
    """One panel per model (frontier models, then F17's gpt-oss); original vs anchored, both through OpenRouter."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    r = pd.read_csv(root / "results" / "frontier_wording.csv")
    r = r[r.scope == scope]
    names = {"claude-opus-5.5": "Claude Opus 5.5", "claude-sonnet-5.5": "Claude Sonnet 5.5",
             "gemini-3.8-flash": "Gemini 3.8 Flash", "gpt-6.2-sol": "GPT-6.2-sol", W.TAG: "gpt-oss-120b (F17)"}
    models = [m for m in style.FRONTIER if m in set(r.model)]
    arms = ["original", "anchored"]
    lab = {"original": "original question (\"Which mechanism of action best explains this?\")",
           "anchored": "anchored (\"Based on the expression signature, which mechanism ... these changes?\")"}
    mk = {"original": "o", "anchored": "D"}
    metrics = [("acc_hidden", "accuracy, name hidden", style.TEAL),
               ("evid_under_name", "evidence class, false name", style.TEAL_M),
               ("follows_name", "follows false name", style.CORAL),
               ("lookup_name", "states a lookup reading\n(regex, false name)", style.CORAL_L)]
    off = {"original": 0.13, "anchored": -0.13}
    fig, axs = plt.subplots(1, len(models), figsize=(2.75 * len(models) + 1.2, 3.0), sharey=True, squeeze=False)
    for j, (ax, m) in enumerate(zip(axs[0], models)):
        rs = r[r.model == m]
        for y, (k, lb, c) in enumerate(metrics[::-1]):
            for a in arms:
                g = rs[(rs.metric == k) & (rs.arm == a)]
                if not len(g):
                    continue
                g = g.iloc[0]
                yy = y + off[a]
                ax.plot([g.lo, g.hi], [yy, yy], color=c, lw=1.0, alpha=0.6, zorder=2)
                ax.scatter(g.value, yy, s=32, marker=mk[a], facecolor=c if a == "anchored" else "white",
                           edgecolor=c, lw=1.1, zorder=3)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([lb for k, lb, c in metrics[::-1]], fontsize=8)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="x")
        style.tidy_rows(ax)
        n = int(rs[(rs.metric == "follows_name") & (rs.arm == "anchored")].n_pert.max())
        style.panel(ax, "abcdef"[j], f"{names.get(m, m)} (n = {n})", fontsize=10)
    h = [Line2D([], [], marker=mk[a], ls="", ms=6, mfc="white" if a == "original" else style.INK2, mec=style.INK2)
         for a in arms]
    style.legend_box(fig, h, [lab[a] for a in arms], ncol=1, y=0.17, fontsize=8)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    style.save(fig, fig_dir, "fig_frontier_wording")


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    for k in ("--drug", "--bench", "--out"):
        p.add_argument(k, type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--wording", choices=["orig", "anchored"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--limit", type=int, default=None, help="number of perturbations (same subset for both wordings)")
    p.add_argument("--ids", default=None, help="comma-separated item ids (smoke tests)")
    p.add_argument("--concurrency", type=int, default=4)
    p = sub.add_parser("score")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--gptoss", type=Path, default=None, help="F17 run dir (v1_wording), for the gpt-oss rows")
    p = sub.add_parser("cost")
    p.add_argument("--root", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, default=Path("benchmark/figures"))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "build":
        build(a.drug, a.bench, a.out)
    elif a.cmd == "run":
        t0 = time.time()
        asyncio.run(run_async(a))
        print(f"{(time.time() - t0) / 60:.1f} min")
    elif a.cmd == "score":
        score(a.root, a.bench, a.gptoss)
    elif a.cmd == "figure":
        figure(a.root, a.fig_dir)
    else:
        cost(a.root)


if __name__ == "__main__":
    main()
