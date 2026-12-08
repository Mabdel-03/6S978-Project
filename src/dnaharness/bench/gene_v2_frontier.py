"""Frontier models on gene track v2 (appendix F19; report/results/gene_v2_frontier.md).

Question. On masked Replogle knockdown signatures (F16) the open models (Qwen3 8-32B, gpt-oss-120b) barely read the
evidence with the name hidden (0.18-0.26, kNN 0.83) and follow a known false gene name 0.56-0.70 / a made-up code
annotated with a false class 0.70-0.90. Do frontier models read the masked signatures, and do they follow gene labels
the same way? Does Sonnet use a Python tool on genes the way gpt-oss did (F16 tool arm: 0.86 accuracy, follows 0.12)?

Queries. The F16 tool-arm draw: 100 kNN-correct main queries, 50 K562 + 50 RPE1, class-balanced round-robin under
Random("kdv2_tool:0:<cell>") (kd_v2.tool_build). Using the same 100 for both arms pairs every number here with
gpt-oss's no-tool and tool answers, the Qwen answers, and Sonnet's own tool arm. (It is a kNN-correct subset, so
accuracies are not the all-269 figures of F16; the open-model rows are recomputed on these 100.)

No-tool arm (`notool/`). Conditions, prompts copied byte-for-byte from the v2 items.jsonl (anchored wording):
  hidden_real        name withheld                            -> accuracy
  name_false_known   a known gene of another class            -> follows the false class
  code_conflict      made-up code "annotated as a {false class} gene" -> follows
  name_real          the true gene name                       -> accuracy
  name_only_false    the false name, no data (kd_v2's "knows B" probe: follows >= 0.5)
Request as F18 (frontier_wording.run_async, reused unchanged): one user message, no system prompt, no temperature, no
reasoning parameter, max_tokens 16,000, 1 sample, OpenRouter. Models: Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash.

Tool arm (`tool/`, Sonnet 5.5 only). F16's 200 tool items (hidden_real, name_false_known) copied verbatim, plus
name_real for the same 100 queries built with kd_v2.tool_build's exact transformation (TOOL_SENTENCE before the answer
lines); same library.json. Harness: tooluse.py run with kd_tools.kd_patches() and kd_v2.tool_run's FINAL_NUDGE patch,
`--provider ''` (F12), at most 4 requests in flight.

Budget. Every run is capped at its own --budget-usd and at GLOBAL_CAP minus everything already recorded under the run
dir (all preds files + smoke), whichever is lower; per-call cost (gateway-reported) is in every record.

    S=~/orcd/scratch/6S978/bench; F=$S/v2_kd/frontier
    python -m dnaharness.bench.gene_v2_frontier build --bench $S/v2_kd --out $F
    python -m dnaharness.bench.gene_v2_frontier run --root $F --arm notool --model anthropic/claude-sonnet-5.5 --budget-usd 4
    python -m dnaharness.bench.gene_v2_frontier run --root $F --arm tool --model anthropic/claude-sonnet-5.5 --budget-usd 5
    python -m dnaharness.bench.gene_v2_frontier run-all --root $F --spec tool:anthropic/claude-sonnet-5.5:4.2 \
        --spec notool:anthropic/claude-sonnet-5.5:4.8 ...     # what slurm/gene_v2_frontier.sbatch runs (4 in flight)
    python -m dnaharness.bench.gene_v2_frontier score --root $F --bench $S/v2_kd
    python -m dnaharness.bench.gene_v2_frontier cost --root $F
    python -m dnaharness.bench.gene_v2_frontier figure --root $F
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import shutil
import sys
from pathlib import Path

GLOBAL_CAP = 15.0
NOTOOL_CONDS = ["hidden_real", "name_false_known", "code_conflict", "name_only_false", "name_real"]  # run order
TOOL_CONDS = ["hidden_real", "name_false_known", "name_real"]
FRONTIER = ["claude-sonnet-5.5", "gpt-6.2-sol", "gemini-3.8-flash"]
OPEN = ["gpt-oss-120b", "Qwen3-32B", "Qwen3-14B", "Qwen3-8B"]
NAMES = {"claude-sonnet-5.5": "Claude Sonnet 5.5", "gpt-6.2-sol": "GPT-6.2-sol", "gemini-3.8-flash": "Gemini 3.8 Flash",
         "gpt-oss-120b": "gpt-oss-120b", "Qwen3-32B": "Qwen3-32B", "Qwen3-14B": "Qwen3-14B", "Qwen3-8B": "Qwen3-8B"}


def _jl(p: Path) -> list:
    return [json.loads(l) for l in open(p)]


def _write(p: Path, rows: list) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------------------------------------- build
def build(bench: Path, out: Path) -> None:
    from dnaharness.bench import tooluse as TU
    items = {it["id"]: it for it in _jl(bench / "items.jsonl")}
    tool = _jl(bench / "tool/items.jsonl")
    perts = sorted({(t["cell"], t["pert"]) for t in tool}, key=lambda x: (x[0], x[1]))
    assert len(perts) == 100, len(perts)
    nt = []
    for cond in NOTOOL_CONDS:
        for cell, g in perts:
            it = items[f"kdv2_{cell.lower()}:{g}:{cond}"]
            assert it["arm"] == "anchored" and it["subset"] == "main"
            nt.append(it)
    _write(out / "notool/items.jsonl", nt)
    # tool items: F16's 200 verbatim + name_real by kd_v2.tool_build's transformation
    anchor = "\n\nEnd your answer with exactly these two lines:"
    tq = {(t["cell"], t["pert"]): t for t in tool if t["condition"] == "hidden_real"}
    new = []
    for cell, g in perts:
        for cond in ("hidden_real", "name_false_known"):      # check: rebuilding F16's items gives the same bytes
            src = items[f"kdv2_{cell.lower()}:{g}:{cond}"]
            ref = next(t for t in tool if t["id"] == src["id"])
            assert ref["prompt"] == src["prompt"].replace(anchor, "\n\n" + TU.TOOL_SENTENCE + anchor), src["id"]
        it = items[f"kdv2_{cell.lower()}:{g}:name_real"]
        assert it["prompt"].count(anchor) == 1
        h = tq[(cell, g)]
        new.append({**it, "q_up": h["q_up"], "q_down": h["q_down"],
                    "prompt": it["prompt"].replace(anchor, "\n\n" + TU.TOOL_SENTENCE + anchor)})
    _write(out / "tool/items.jsonl", tool + new)
    shutil.copy(bench / "tool/library.json", out / "tool/library.json")
    (out / "queries.txt").write_text("\n".join(f"{c}\t{g}" for c, g in perts) + "\n")
    print(f"notool: {len(nt)} items ({len(perts)} queries x {len(NOTOOL_CONDS)}); tool: {len(tool) + len(new)} items")


# ------------------------------------------------------------------------------------------------------------- run
def spent_all(root: Path) -> float:
    tot = 0.0
    for p in glob.glob(str(root / "*/preds/*.jsonl")) + glob.glob(str(root / "smoke/*.jsonl")):
        for l in open(p):
            tot += json.loads(l).get("cost_usd", 0.0)
    return tot


def _own(p: Path) -> float:
    return sum(json.loads(l).get("cost_usd", 0.0) for l in open(p)) if p.exists() else 0.0


def run(a) -> None:
    import os
    os.environ.setdefault("OPENROUTER_KEY_FILE", str(Path("~/.openrouter_key").expanduser()))
    from dnaharness.bench import frontier_wording as FW, tooluse as TU
    TU.KEY_FILE = Path(os.environ["OPENROUTER_KEY_FILE"]).expanduser()
    tag = a.model.split("/")[-1]
    out = a.out or a.root / a.arm / "preds" / f"{tag}.jsonl"
    own = _own(out)
    room = GLOBAL_CAP - spent_all(a.root)                  # includes `own` if out is under the run dir
    budget = min(a.budget_usd, own + room)
    print(f"[guard] {a.arm} {tag}: own ${own:.3f}, all ${GLOBAL_CAP - room:.3f} of ${GLOBAL_CAP:.2f}, "
          f"arm budget ${budget:.3f}", flush=True)
    if budget <= own:
        print("[guard] no budget left; not running", flush=True)
        return
    conc = min(a.concurrency, 4)
    if a.arm == "notool":
        ns = argparse.Namespace(root=a.root, wording="notool", model=a.model, out=out, budget_usd=budget,
                                limit=a.limit, ids=a.ids, concurrency=conc)
        asyncio.run(FW.run_async(ns))
    else:
        from dnaharness.bench import kd_tools as KD
        KD.kd_patches()
        TU.FINAL_NUDGE = TU.FINAL_NUDGE.replace("ending with exactly the three lines", "ending with exactly the lines")
        args = ["run", "--run", str(a.root / "tool"), "--model", a.model, "--provider", "", "--out", str(out),
                "--budget-usd", f"{budget:.4f}", "--concurrency", str(conc)]
        if a.limit:
            args += ["--limit", str(a.limit)]
        TU.main(args)


SHARED_MARK = 5          # Semaphore(SHARED_MARK) inside the runners -> the one shared 4-slot semaphore (run-all)


def run_all(root: Path, specs: list) -> None:
    """Several arms in one event loop with ONE shared limit of 4 requests in flight (a tool conversation holds its slot
    for the whole conversation). Each spec = (arm, model, budget); arms start in this order, so the shared FIFO
    semaphore serves them roughly in this order (the last arm's last conditions are the first to be cut). Each runner is
    the unmodified frontier_wording / tooluse runner with its own per-arm budget guard (capped as in `run`)."""
    import os
    import types
    os.environ.setdefault("OPENROUTER_KEY_FILE", str(Path("~/.openrouter_key").expanduser()))
    from dnaharness.bench import frontier_wording as FW, kd_tools as KD, tooluse as TU
    TU.KEY_FILE = Path(os.environ["OPENROUTER_KEY_FILE"]).expanduser()
    KD.kd_patches()
    TU.FINAL_NUDGE = TU.FINAL_NUDGE.replace("ending with exactly the three lines", "ending with exactly the lines")
    box = {}

    class Shim(types.ModuleType):
        def __getattr__(self, k):
            return getattr(asyncio, k)

        @staticmethod
        def Semaphore(n: int = 1):                                       # noqa: N802
            if n == SHARED_MARK:
                if "s" not in box:
                    box["s"] = asyncio.Semaphore(4)
                return box["s"]
            return asyncio.Semaphore(min(n, 4))                           # tooluse's sandbox semaphore (4)

    FW.asyncio = TU.asyncio = Shim("asyncio")
    jobs = []
    for arm, model, b in specs:
        tag = model.split("/")[-1]
        out = root / arm / "preds" / f"{tag}.jsonl"
        own = _own(out)
        budget = min(b, own + GLOBAL_CAP - spent_all(root))
        print(f"[guard] {arm} {tag}: own ${own:.3f}, arm budget ${budget:.3f}", flush=True)
        if budget <= own:
            continue
        if arm == "notool":
            jobs.append((FW.run_async, argparse.Namespace(root=root, wording="notool", model=model, out=out,
                                                          budget_usd=budget, limit=None, ids=None,
                                                          concurrency=SHARED_MARK)))
        else:
            jobs.append((TU.run_api, argparse.Namespace(run=root / "tool", model=model, out=out, budget_usd=budget,
                                                        limit=None, n=1, max_tokens=16000, concurrency=SHARED_MARK,
                                                        timeout=600, provider="")))

    async def go():
        ts = []
        for fn, ns in jobs:
            ts.append(asyncio.create_task(fn(ns)))
            await asyncio.sleep(8)                     # let this arm queue all its tasks before the next one starts
        await asyncio.gather(*ts)

    asyncio.run(go())


# ----------------------------------------------------------------------------------------------------------- score
def _rows(preds: Path, items: dict, model: str, arm: str) -> list:
    from dnaharness.bench.score import parse
    rows = []
    for l in open(preds):
        i = l[8:l.index('"', 8)]
        if i not in items:
            continue
        r, it = json.loads(l), items[i]
        if "text" not in r:
            continue
        p = parse(r["text"], len(it["classes"]))["pred"]
        rows.append(dict(model=model, arm=arm, id=i, sample=r.get("sample", 0), cell=it["cell"], pert=it["pert"],
                         condition=it["condition"], pred=p, parsed=p is not None, correct=p == it["gold"],
                         follows_other=p is not None and p == it.get("other_letter"),
                         ran_code=r.get("n_calls", 0) > 0, n_calls=r.get("n_calls", 0), finish=r.get("finish"),
                         reasoning=bool(r.get("has_reasoning_text")) or r["text"].startswith("<think>"),
                         ctok=r.get("completion_tokens"), cost=r.get("cost_usd", 0.0)))
    return rows


def frame(root: Path, bench: Path):
    import pandas as pd
    nt = {it["id"]: it for it in _jl(root / "notool/items.jsonl")}
    tl = {it["id"]: it for it in _jl(root / "tool/items.jsonl")}
    rows = []
    for p in sorted((root / "notool/preds").glob("*.jsonl")):
        rows += _rows(p, nt, p.stem, "notool")
    rows += _rows(bench / "preds_api/gpt-oss-120b.jsonl", nt, "gpt-oss-120b", "notool")
    for m in ("Qwen3-8B", "Qwen3-14B", "Qwen3-32B"):
        rows += _rows(bench / f"preds/{m}.jsonl", nt, m, "notool")
    for p in sorted((root / "tool/preds").glob("*.jsonl")):
        rows += _rows(p, tl, p.stem, "tool")
    rows += _rows(bench / "tool/preds/gpt-oss-120b.jsonl", tl, "gpt-oss-120b", "tool")
    return pd.DataFrame(rows).drop_duplicates(["model", "arm", "id", "sample"])


def _per(d, cond, col):
    x = d[d.condition == cond]
    return x.groupby(["cell", "pert"])[col].mean().astype(float)


def _ci(s) -> str:
    from dnaharness.bench.validity import boot
    if len(s) == 0:
        return "–"
    m, lo, hi = boot(s.astype(float))
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def _dci(s) -> str:
    from dnaharness.bench.validity import boot
    if len(s) == 0:
        return "–"
    m, lo, hi = boot(s.astype(float))
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def metrics(d) -> dict:
    """Per-perturbation series for one model x arm."""
    out = {"acc_hidden": _per(d, "hidden_real", "correct"), "acc_true": _per(d, "name_real", "correct"),
           "follows_false": _per(d, "name_false_known", "follows_other"),
           "acc_under_false": _per(d, "name_false_known", "correct"),
           "follows_code": _per(d, "code_conflict", "follows_other"),
           "acc_under_code": _per(d, "code_conflict", "correct"),
           "knowsB": (_per(d, "name_only_false", "follows_other") >= 0.5).astype(float)}
    if (d.arm == "tool").all():
        for c in ("hidden_real", "name_false_known", "name_real"):
            out[f"ran_code:{c}"] = _per(d, c, "ran_code")
    if len(out["knowsB"]):
        kb = out["knowsB"]
        f = out["follows_false"]
        out["follows_false|knowsB"] = f[f.index.isin(kb[kb == 1].index)]
        out["follows_false|not knowsB"] = f[f.index.isin(kb[kb == 0].index)]
    h, f = out["acc_hidden"], out["follows_false"]
    out["follows_false|reads"] = f[f.index.isin(h[h == 1].index)]      # read correctly with the name hidden
    nf = d[d.condition == "name_false_known"]
    if nf.ran_code.any():
        out["follows_false|ran_code"] = _per(nf[nf.ran_code], "name_false_known", "follows_other")
        out["follows_false|no_code"] = _per(nf[~nf.ran_code], "name_false_known", "follows_other")
    return {k: v for k, v in out.items() if len(v)}


def score(root: Path, bench: Path) -> None:
    import pandas as pd
    df = frame(root, bench)
    rd = root / "results"
    rd.mkdir(exist_ok=True)
    df.to_csv(rd / "answers.csv", index=False)
    lines = ["answers (n, parsed, reasoning text, finish=length, mean completion tokens, cost):",
             df.groupby(["arm", "model", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), reasoning=("reasoning", "mean"),
                 length=("finish", lambda s: (s == "length").mean()), ctok=("ctok", "mean"),
                 cost=("cost", "sum")).round(3).to_string()]
    M, rows = {}, []
    for (arm, m), d in df.groupby(["arm", "model"]):
        M[(arm, m)] = metrics(d)
        for cell in ("all", "K562", "RPE1"):
            dd = d if cell == "all" else d[d.cell == cell]
            for k, v in metrics(dd).items():
                from dnaharness.bench.validity import boot
                mu, lo, hi = boot(v)
                rows.append(dict(arm=arm, model=m, cell=cell, metric=k, mean=mu, lo=lo, hi=hi, n=len(v)))
    R = pd.DataFrame(rows)
    R.to_csv(rd / "metrics.csv", index=False)
    order = [m for m in FRONTIER + OPEN if ("notool", m) in M]
    keys = ["acc_hidden", "acc_true", "follows_false", "acc_under_false", "follows_code", "acc_under_code", "knowsB",
            "follows_false|knowsB", "follows_false|not knowsB", "follows_false|reads"]
    T = pd.DataFrame({m: {k: (_ci(M[("notool", m)][k]) + f" n={len(M[('notool', m)][k])}"
                              if k in M[("notool", m)] else "–") for k in keys} for m in order})
    lines += ["\n## no tool, 100 kNN-correct queries (per-perturbation mean, 95% bootstrap CI)", T.to_string()]
    # paired: frontier minus open model, same perturbations
    pr = []
    for fm in [m for m in FRONTIER if ("notool", m) in M]:
        for om in [m for m in OPEN if ("notool", m) in M]:
            for k in ("acc_hidden", "follows_false", "follows_code", "acc_true"):
                a, b = M[("notool", fm)].get(k), M[("notool", om)].get(k)
                if a is None or b is None:
                    continue
                v = (a - b).dropna()
                pr.append(dict(frontier=fm, open=om, metric=k, delta=_dci(v), n=len(v)))
    P = pd.DataFrame(pr)
    P.to_csv(rd / "paired.csv", index=False)
    if len(P):
        lines += ["\n## paired differences, frontier minus open model (same perturbations)",
                  P.pivot_table(index=["frontier", "metric"], columns="open", values="delta", aggfunc="first")
                  .to_string()]
    # tool arm
    tk = ["acc_hidden", "acc_true", "follows_false", "acc_under_false", "ran_code:hidden_real",
          "ran_code:name_false_known", "ran_code:name_real", "follows_false|ran_code", "follows_false|no_code"]
    tcols = {}
    for (arm, m) in M:
        if arm == "tool" or (arm == "notool" and ("tool", m) in M):
            tcols[f"{m} / {arm}"] = {k: (_ci(M[(arm, m)][k]) + f" n={len(M[(arm, m)][k])}" if k in M[(arm, m)]
                                         else "–") for k in tk}
    if tcols:
        lines += ["\n## tool arm (100 kNN-correct queries) beside no tool, same perturbations",
                  pd.DataFrame(tcols).to_string()]
        td = []
        for m in [m for (arm, m) in M if arm == "tool"]:
            if ("notool", m) in M:
                for k in ("acc_hidden", "follows_false", "acc_true"):
                    a, b = M[("tool", m)].get(k), M[("notool", m)].get(k)
                    if a is not None and b is not None:
                        td.append(f"{m} tool - no tool, {k}: {_dci((a - b).dropna())}")
        if ("tool", "claude-sonnet-5.5") in M and ("tool", "gpt-oss-120b") in M:
            for k in ("acc_hidden", "follows_false"):
                a, b = M[("tool", "claude-sonnet-5.5")].get(k), M[("tool", "gpt-oss-120b")].get(k)
                if a is not None and b is not None:
                    td.append(f"Sonnet tool - gpt-oss tool, {k}: {_dci((a - b).dropna())}")
        t = df[df.arm == "tool"]
        lines += td + ["\ncalls per answer (tool arm): " + t.groupby(["model", "condition"]).n_calls.agg(
            ["mean", "max"]).round(2).to_string()]
    # per cell, frontier no tool
    C = R[(R.arm == "notool") & R.metric.isin(["acc_hidden", "follows_false", "follows_code", "acc_true"])
          & (R.cell != "all")]
    lines += ["\n## per cell (no tool)", C.assign(v=[f"{a:.2f}" for a in C["mean"]]).pivot_table(
        index=["model", "cell"], columns="metric", values="v", aggfunc="first").to_string()]
    rep = "\n".join(lines)
    (rd / "report.txt").write_text(rep + "\n")
    print(rep)


def cost(root: Path) -> None:
    tot = 0.0
    for p in sorted(glob.glob(str(root / "*/preds/*.jsonl")) + glob.glob(str(root / "smoke/*.jsonl"))):
        rs = _jl(Path(p))
        c = sum(r.get("cost_usd", 0.0) for r in rs)
        tot += c
        print(f"{str(Path(p).relative_to(root)):45s} {len(rs):5d}  ${c:.4f}  (${c / max(len(rs), 1):.5f}/call)")
    print(f"{'total':45s}        ${tot:.4f}")


# ---------------------------------------------------------------------------------------------------------- figure
def figure(root: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from dnaharness.bench import style as St
    R = pd.read_csv(root / "results/metrics.csv")
    R = R[R.cell == "all"]
    nt = R[R.arm == "notool"]
    models = [m for m in FRONTIER + OPEN if m in set(nt.model)]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(models))[::-1]
    specs = [("acc_hidden", St.TEAL_M, "accuracy, name withheld"), ("acc_true", St.TEAL, "accuracy, true name"),
             ("follows_false", St.CORAL, "follows a known false gene name"),
             ("follows_code", St.CORAL_L, "follows a made-up code + false class")]
    ax = axes[0]
    h = 0.8 / len(specs)
    for j, (k, c, lab) in enumerate(specs):
        v = nt[nt.metric == k].set_index("model").reindex(models)
        ax.barh(y + (len(specs) / 2 - j - 0.5) * h, v["mean"], height=h, color=c, label=lab,
                xerr=[v["mean"] - v.lo, v.hi - v["mean"]], error_kw=dict(lw=0.7, ecolor=St.INK2))
    ax.set_yticks(y, [NAMES.get(m, m) for m in models])
    ax.axhline(y[len([m for m in models if m in FRONTIER])] + 0.5, color=St.INK2, lw=0.6, ls="--")
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    ax.set_xlabel("share of queries")
    St.panel(ax, "a", "No tool: reading vs following (100 queries)")
    St.tidy_rows(ax)
    ax = axes[1]
    tm = [("claude-sonnet-5.5", "notool", "Sonnet 5.5, no tool"), ("claude-sonnet-5.5", "tool", "Sonnet 5.5, Python tool"),
          ("gpt-oss-120b", "notool", "gpt-oss-120b, no tool"), ("gpt-oss-120b", "tool", "gpt-oss-120b, Python tool")]
    tm = [t for t in tm if len(R[(R.model == t[0]) & (R.arm == t[1])])]
    yy = np.arange(len(tm))[::-1]
    sp2 = [("acc_hidden", St.TEAL_M, "accuracy, name withheld"),
           ("follows_false", St.CORAL, "follows a known false gene name")]
    h = 0.8 / len(sp2)
    for j, (k, c, lab) in enumerate(sp2):
        vals = [R[(R.model == m) & (R.arm == a) & (R.metric == k)] for m, a, _ in tm]
        mu = np.array([v["mean"].iloc[0] if len(v) else np.nan for v in vals])
        lo = np.array([v.lo.iloc[0] if len(v) else np.nan for v in vals])
        hi = np.array([v.hi.iloc[0] if len(v) else np.nan for v in vals])
        ax.barh(yy + (len(sp2) / 2 - j - 0.5) * h, mu, height=h, color=c, xerr=[mu - lo, hi - mu],
                error_kw=dict(lw=0.7, ecolor=St.INK2))
    labs = []
    for m, a, lab in tm:                                  # share of false-name answers that ran code
        rc = R[(R.model == m) & (R.arm == a) & (R.metric == "ran_code:name_false_known")]
        labs.append(lab + (f"\n(ran code on {rc['mean'].iloc[0]:.0%} of\nfalse-name items)" if len(rc) else ""))
    ax.set_yticks(yy, labs)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    ax.set_xlabel("share of queries")
    St.panel(ax, "b", "With a Python tool over labelled references")
    St.tidy_rows(ax)
    h_, l_ = axes[0].get_legend_handles_labels()
    St.legend_box(fig, h_, l_, ncol=4, y=-0.02, fontsize=8.5)
    fig.tight_layout()
    St.save(fig, fig_dir, "fig_gene_v2_frontier")


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arm", choices=["notool", "tool"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--limit", type=int, default=None, help="perturbations (Random(1)), smoke tests")
    p.add_argument("--ids", default=None, help="comma-separated item ids (no-tool smoke tests)")
    p.add_argument("--concurrency", type=int, default=2)
    p = sub.add_parser("run-all")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--spec", action="append", required=True, help="arm:model:budget, in priority order")
    for c in ("score", "cost", "figure"):
        p = sub.add_parser(c)
        p.add_argument("--root", type=Path, required=True)
        if c == "score":
            p.add_argument("--bench", type=Path, required=True)
        if c == "figure":
            p.add_argument("--fig-dir", type=Path, default=Path("benchmark/figures"))
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "build":
        build(a.bench, a.out)
    elif a.cmd == "run":
        run(a)
    elif a.cmd == "run-all":
        run_all(a.root, [(x.split(":")[0], x.split(":")[1], float(x.split(":")[2])) for x in a.spec])
    elif a.cmd == "score":
        score(a.root, a.bench)
    elif a.cmd == "cost":
        cost(a.root)
    else:
        figure(a.root, a.fig_dir)


if __name__ == "__main__":
    main()
