"""Summaries for the post-training runs.

  native   exp 3: pool the held-out-fold evals of each objective (eval_pair*of*_bioreason-<obj>-pair*.parquet)
           so every cohort row is scored once per objective, next to base BioReason (eval_all_base).
           Reports accuracy, minority-row accuracy and mean log p(gold) per condition, plus the DNA-use
           deltas: wt - scramble, wt - no_dna, and how often text_conflict answers follow the donor's label.

           With --ci: 95% CIs from the repo's hierarchical cluster bootstrap (question group, then DNA
           pair; analysis/metrics.py), and paired contrasts on identical resamples: wt vs scramble /
           no_dna / revert_ref within an arm, each arm vs base BioReason at wt, and each arm at wt vs
           the non-LLM baselines (text majority, probe, fitted rule; analysis/baselines.py rows).

    python -m dnaharness.posttrain.summarize native --eval-dir <posttrain>/native/eval [--out <csv>] [--ci]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def _cell(df: pd.DataFrame) -> pd.Series:
    mino = df[df.is_minority]
    return pd.Series({"acc": df.correct.mean(), "minority_acc": mino.correct.mean() if len(mino) else float("nan"),
                      "logp_gold": df.logp_gold.mean(), "follows_donor": df.follows_donor.mean(),
                      "mapped": df.mapped.mean(), "n": len(df)})


def native(eval_dir: Path) -> pd.DataFrame:
    frames = []
    base = eval_dir / "eval_all_base.parquet"
    if base.exists():
        frames.append(pd.read_parquet(base).assign(objective="base", fold="all"))
    for p in sorted(eval_dir.glob("eval_pair*of*_bioreason-*.parquet")):
        m = re.fullmatch(r"eval_(pair\d+of\d+)_bioreason-(.+)-pair\d+of\d+", p.stem)
        if m:
            frames.append(pd.read_parquet(p).assign(objective=m.group(2), fold=m.group(1)))
    df = pd.concat(frames, ignore_index=True)
    s = df.groupby(["objective", "condition"]).apply(_cell, include_groups=False).reset_index()
    wide = s.pivot(index="objective", columns="condition", values="acc")
    mino = s.pivot(index="objective", columns="condition", values="minority_acc")
    lp = s.pivot(index="objective", columns="condition", values="logp_gold")
    folds = df.groupby("objective").fold.nunique()
    out = pd.DataFrame({
        "folds": folds, "n_wt": s[s.condition == "wt"].set_index("objective").n,
        "wt": wide.get("wt"), "scramble": wide.get("scramble"), "no_dna": wide.get("no_dna"),
        "swap_pair": wide.get("swap_pair"), "revert_ref": wide.get("revert_ref"),
        "wt_minus_scramble": wide.get("wt") - wide.get("scramble"),
        "minority_wt": mino.get("wt"), "minority_scramble": mino.get("scramble"),
        "logp_gold_wt_minus_scramble": lp.get("wt") - lp.get("scramble"),
        "text_conflict_follows_donor": s[s.condition == "text_conflict"].set_index("objective").follows_donor,
    }).round(3)
    return out, s


def _attach(df: pd.DataFrame) -> pd.DataFrame:
    from dnaharness.posttrain.data import cohort_manifest
    man = cohort_manifest()[["text_group_id", "pair_id", "label", "is_minority_label"]]
    return df.join(man, on="row_id").assign(attempt=0)      # one sample per row (greedy / single seed)


def native_ci(eval_dir: Path, n_boot: int = 2000) -> tuple:
    from dnaharness import config
    from dnaharness.analysis import baselines as B
    from dnaharness.analysis import metrics as M
    frames = []
    base = eval_dir / "eval_all_base.parquet"
    if base.exists():
        frames.append(pd.read_parquet(base).assign(objective="base"))
    for p in sorted(eval_dir.glob("eval_pair*of*_bioreason-*.parquet")):
        m = re.fullmatch(r"eval_(pair\d+of\d+)_bioreason-(.+)-pair\d+of\d+", p.stem)
        if m:
            frames.append(pd.read_parquet(p).assign(objective=m.group(2)))
    df = _attach(pd.concat(frames, ignore_index=True)[["row_id", "condition", "correct", "objective"]])
    # non-LLM baselines as pseudo-arms at wt; the rule's tau is fitted leave-one-question-group-out
    _, rows = B.score(B.table(config.path("datasets") / "kegg-dx"), "group")
    bl = []
    for meth in ("text_majority", "probe", "rule"):
        r = rows[rows.condition == "wt"]
        bl.append(pd.DataFrame({"row_id": r.row_id, "condition": "wt", "objective": f"baseline:{meth}",
                                "correct": (r[meth] == r.gold).astype(float)}))
    df = pd.concat([df, _attach(pd.concat(bl, ignore_index=True))], ignore_index=True)
    df["correct"] = df.correct.astype(float)

    def sel(obj, cond):
        return df[(df.objective == obj) & (df.condition == cond)]

    cells = []
    for (obj, cond), d in df.groupby(["objective", "condition"]):
        a = M.bootstrap(d, M.accuracy, n=n_boot)
        mi = M.bootstrap(d, M.minority_accuracy, n=n_boot)
        cells.append({"objective": obj, "condition": cond, "acc": a[0], "acc_lo": a[1], "acc_hi": a[2],
                      "minority": mi[0], "minority_lo": mi[1], "minority_hi": mi[2], "n": d.row_id.nunique()})
    contrasts = []
    arms = [o for o in df.objective.unique() if not o.startswith("baseline:")]
    for obj in arms:
        for other in ("scramble", "no_dna", "revert_ref"):
            A, Bd = sel(obj, "wt"), sel(obj, other)
            if len(A) and len(Bd):
                for fn, nm in ((M.accuracy, "acc"), (M.minority_accuracy, "minority")):
                    pt, lo, hi = M.paired_bootstrap(A, Bd, fn, n=n_boot)
                    contrasts.append({"A": f"{obj}|wt", "B": f"{obj}|{other}", "metric": nm, "diff": pt, "lo": lo, "hi": hi})
        if obj != "base":
            for ref in ["base"] + [o for o in df.objective.unique() if o.startswith("baseline:")]:
                A, Bd = sel(obj, "wt"), sel(ref, "wt")
                if len(A) and len(Bd):
                    for fn, nm in ((M.accuracy, "acc"), (M.minority_accuracy, "minority")):
                        pt, lo, hi = M.paired_bootstrap(A, Bd, fn, n=n_boot)
                        contrasts.append({"A": f"{obj}|wt", "B": f"{ref}|wt", "metric": nm, "diff": pt, "lo": lo, "hi": hi})
    return pd.DataFrame(cells).round(3), pd.DataFrame(contrasts).round(3)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["native"])
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ci", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    out, long = native(a.eval_dir)
    pd.set_option("display.width", 250)
    print(out.to_string())
    if a.out:
        out.to_csv(a.out)
        long.to_csv(a.out.with_name(a.out.stem + "_long.csv"), index=False)
    if a.ci:
        cells, con = native_ci(a.eval_dir, a.n_boot)
        print("\n## accuracy with 95% cluster-bootstrap CIs\n" + cells.to_string(index=False))
        print("\n## paired contrasts (A - B)\n" + con.to_string(index=False))
        if a.out:
            cells.to_csv(a.out.with_name(a.out.stem + "_ci.csv"), index=False)
            con.to_csv(a.out.with_name(a.out.stem + "_contrasts.csv"), index=False)


if __name__ == "__main__":
    main()
