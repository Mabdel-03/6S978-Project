"""Stage 3 (harness SFT) analysis: every adaptation condition x harness x interface, against the
instructions-only baseline cells of Exp A (raw) and Exp B (native) -- same prompts (v3), decoding,
budgets and seeds, so they are reused rather than re-run (trimmed plan, user decision 2026-11-22).

Adaptation labels:
  instructions       base BioReason, harness prompt only        (exp_a_shared / exp_b_native)
  demos              base BioReason + k=3 in-context trajectories (sft_eval_kegg, demos_file)
  sft_coding         coding-trajectory LoRA                     (bioreason-1.7b-sft-coding)
  sft_rlm            RLM-trajectory LoRA                        (bioreason-1.7b-sft-rlm)
  sft_rlm_rootonly   RLM-trajectory LoRA as root, ORIGINAL BioReason as the llm_query child
  sft_answer         task-answer LoRA (same tasks, answers only: the "is it the trajectories?" control)

    python -m dnaharness.analysis.stage3 --sft results/sft_eval_kegg_trials.parquet \
        --exp-a results/exp_a_trials.parquet --exp-b results/exp_b_trials.parquet --out results/report_stage3
    python -m dnaharness.analysis.stage3 --pilot results/sft_eval_pilot_trials.parquet --out results/report_stage3

--pilot: harness competence on the non-biological pilot tasks (sft_eval_pilot), every adaptation x harness;
CIs are task-clustered bootstraps (48 tasks x 3 seeds). AgentTimeoutError = wall-clock cap (1,200 s on
pilot tasks), counted as a failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dnaharness.analysis import metrics as M

BASE = "bioreason-1.7b"


def adaptation(row) -> str:
    kw = json.loads(row["agent_kwargs"]) if isinstance(row.get("agent_kwargs"), str) else {}
    m = row["model"]
    if m == BASE:
        return "demos" if kw.get("demos_file") else "instructions"
    if m.endswith("-sft-rlm") and kw.get("child_model") == BASE:
        return "sft_rlm_rootonly"
    return "sft_" + m.rsplit("-sft-", 1)[1]


def load(sft_p: str, exp_a_p: str, exp_b_p: str) -> pd.DataFrame:
    sft = pd.read_parquet(sft_p)
    a = pd.read_parquet(exp_a_p)
    b = pd.read_parquet(exp_b_p)
    keep = lambda d, itf: d[(d.model == BASE) & d.arm.isin(["coding_repl", "rlm"]) & (d.interface == itf)  # noqa: E731
                            & d.condition.isin(["wt", "no_dna"])]
    df = pd.concat([sft, keep(a, "raw"), keep(b, "native")], ignore_index=True)
    df = df[df.arm.isin(["coding_repl", "rlm"]) & df.condition.isin(["wt", "no_dna"])].copy()
    df["adaptation"] = df.apply(adaptation, axis=1)
    return df


ORDER = ["instructions", "demos", "sft_coding", "sft_rlm", "sft_rlm_rootonly", "sft_answer"]


def table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for (itf, arm, ad, cond), d in df.groupby(["interface", "arm", "adaptation", "condition"]):
        p, lo, hi = M.bootstrap(d, M.accuracy, n=n_boot)
        out.append({"interface": itf, "arm": arm, "adaptation": ad, "condition": cond, "accuracy": p, "lo": lo, "hi": hi,
                    "pair_accuracy": M.pair_accuracy(d), "valid": float(d.valid_output.mean()),
                    "fallback": float(d.fallback_answer.astype(float).mean()) if "fallback_answer" in d else float("nan"),
                    "child_calls": float(pd.to_numeric(d.child_calls, errors="coerce").mean()),
                    "gen_tokens": float(pd.to_numeric(d.completion_tokens, errors="coerce").mean()), "n": len(d)})
    t = pd.DataFrame(out)
    t["adaptation"] = pd.Categorical(t.adaptation, ORDER, ordered=True)
    return t.sort_values(["interface", "condition", "arm", "adaptation"])


def _pair(df, n_boot, label, fa, fb, cond="wt"):
    sel = lambda f: df[(df.condition == cond) & (df.interface == f[0]) & (df.arm == f[1]) & (df.adaptation == f[2])]  # noqa: E731
    a, b = sel(fa), sel(fb)
    common = set(a.row_id) & set(b.row_id)
    if not common:
        return None
    a, b = a[a.row_id.isin(common)], b[b.row_id.isin(common)]
    p, lo, hi = M.paired_bootstrap(a, b, M.accuracy, n=n_boot)
    return {"contrast": label, "interface": fa[0], "condition": cond, "diff": p, "lo": lo, "hi": hi, "n_rows": len(common)}


def contrasts(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for itf in ("raw", "native"):
        for arm in ("coding_repl", "rlm"):
            for ad in ORDER[1:]:
                if ad == "sft_rlm_rootonly" and arm != "rlm":
                    continue
                out.append(_pair(df, n_boot, f"{ad} - instructions [{arm}]", (itf, arm, ad), (itf, arm, "instructions")))
        # RLM-specificity: does RLM-trajectory SFT beat coding-trajectory SFT more under the RLM harness?
        out.append(_pair(df, n_boot, "sft_rlm - sft_coding [rlm harness]", (itf, "rlm", "sft_rlm"), (itf, "rlm", "sft_coding")))
        out.append(_pair(df, n_boot, "sft_rlm - sft_coding [coding harness]", (itf, "coding_repl", "sft_rlm"), (itf, "coding_repl", "sft_coding")))
        out.append(_pair(df, n_boot, "rlm - coding harness [sft_rlm]", (itf, "rlm", "sft_rlm"), (itf, "coding_repl", "sft_rlm")))
        out.append(_pair(df, n_boot, "sft_rlm - sft_answer [rlm harness]", (itf, "rlm", "sft_rlm"), (itf, "rlm", "sft_answer")))
        out.append(_pair(df, n_boot, "rootonly - sft_rlm [rlm]", (itf, "rlm", "sft_rlm_rootonly"), (itf, "rlm", "sft_rlm")))
    return pd.DataFrame([o for o in out if o])


def dna_effects(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for (itf, arm, ad), d in df.groupby(["interface", "arm", "adaptation"]):
        wt, nd = d[d.condition == "wt"], d[d.condition == "no_dna"]
        common = set(wt.row_id) & set(nd.row_id)
        if not common:
            continue
        p, lo, hi = M.paired_bootstrap(wt[wt.row_id.isin(common)], nd[nd.row_id.isin(common)], M.accuracy, n=n_boot)
        out.append({"interface": itf, "arm": arm, "adaptation": ad, "wt_minus_no_dna": p, "lo": lo, "hi": hi})
    t = pd.DataFrame(out)
    t["adaptation"] = pd.Categorical(t.adaptation, ORDER, ordered=True)
    return t.sort_values(["interface", "arm", "adaptation"])


def _task_boot(d: pd.DataFrame, n: int = 2000, seed: int = 0):
    import numpy as np
    m = d.groupby("task_name").correct.mean().to_numpy(float)
    r = np.random.default_rng(seed)
    b = m[r.integers(0, len(m), (n, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pilot(path: str, out: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["adaptation"] = d.apply(adaptation, axis=1)
    d["timeout"] = d.exception.fillna("").str.contains("Timeout")
    rows = []
    for (arm, ad), x in d.groupby(["arm", "adaptation"]):
        p, lo, hi = _task_boot(x)
        fin = x[~x.timeout]
        rows.append({"arm": arm, "adaptation": ad, "correct": p, "lo": lo, "hi": hi, "valid": float(x.valid_output.mean()),
                     "timeout": float(x.timeout.mean()), "correct_if_finished": float(fin.correct.mean()) if len(fin) else float("nan"),
                     "fallback": float(fin.fallback_answer.astype(float).mean()) if len(fin) else float("nan"),
                     "iterations": float(pd.to_numeric(fin.n_iterations, errors="coerce").mean()),
                     "child_calls": float(pd.to_numeric(fin.child_calls, errors="coerce").mean()), "n": len(x),
                     **{f"type:{t}": float(y.correct.mean()) for t, y in x.groupby("type")}})
    t = pd.DataFrame(rows)
    t["adaptation"] = pd.Categorical(t.adaptation, ORDER, ordered=True)
    t = t.sort_values(["arm", "adaptation"])
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "pilot.csv", index=False)
    (out / "pilot.md").write_text("# Stage 3: harness competence (pilot tasks)\n\n" + t.round(3).to_markdown(index=False) + "\n")
    print(f"-> {out / 'pilot.md'}")
    return t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft")
    ap.add_argument("--exp-a")
    ap.add_argument("--exp-b")
    ap.add_argument("--pilot", help="sft_eval_pilot trials parquet")
    ap.add_argument("--out", default="results/report_stage3")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.pilot:
        pilot(a.pilot, out)
    if not (a.sft and a.exp_a and a.exp_b):
        if not a.pilot:
            ap.error("give --sft/--exp-a/--exp-b and/or --pilot")
        return
    df = load(a.sft, a.exp_a, a.exp_b)
    out.mkdir(parents=True, exist_ok=True)
    t, c, e = table(df, a.n_boot), contrasts(df, a.n_boot), dna_effects(df, a.n_boot)
    t.to_csv(out / "table.csv", index=False)
    c.to_csv(out / "contrasts.csv", index=False)
    e.to_csv(out / "dna_effects.csv", index=False)
    md = ["# Stage 3: harness SFT\n", "## Accuracy by adaptation x harness x interface x condition\n",
          t.round(3).to_markdown(index=False), "\n## Paired contrasts (wt)\n", c.round(3).to_markdown(index=False),
          "\n## DNA effect: wt - no_dna (paired)\n", e.round(3).to_markdown(index=False), "\n"]
    (out / "report.md").write_text("\n".join(md))
    print(f"-> {out / 'report.md'}")


if __name__ == "__main__":
    main()
