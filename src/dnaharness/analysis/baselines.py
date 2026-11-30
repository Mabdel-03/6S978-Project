"""Non-LLM baselines on the kegg-dx cohort, per condition, from the skills_cv readouts.

  text_majority  most common label among the OTHER rows of the same question group (leave-one-out).
  probe          the Evo2 probe's top-1 label (skills_cv readout of the DNA that condition shows).
  rule           probe top-1 if its p >= tau, else text_majority. tau is fitted on wt rows OUTSIDE the
                 scored rows: leave-one-question-group-out (--split group, the earlier ad hoc version),
                 or on the other leave-gene-out fold (--split gene, matching posttrain/data.py FOLDS).
  rule@T         the same rule with a fixed tau T (no fit).

no_dna has no readouts, so probe/rule fall back to text_majority there.

    python -m dnaharness.analysis.baselines --out results/baselines.csv [--split gene]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config

TAUS = np.round(np.arange(0.30, 1.0001, 0.02), 2)


def table(dataset_root: Path) -> pd.DataFrame:
    from dnaharness.data.labels import canonical_gold
    m = pd.read_parquet(config.path("manifest"))
    co = m[m.role == "cohort"].set_index("row_id")
    sk = json.loads((dataset_root / "_meta" / "skills_table.json").read_text())
    rows = []
    for rid, r in co.iterrows():
        others = co[(co.text_group_id == r.text_group_id) & (co.index != rid)].label
        tm = others.value_counts().index[0] if len(others) else None
        for cond in ("wt", "scramble", "no_dna", "swap_pair", "text_conflict", "revert_ref"):
            e = sk.get(f"{rid}|{cond}")
            if cond != "no_dna" and e is None:
                continue                       # condition not built for this row (e.g. no same-gene donor)
            top = e["cv"]["probe"][0] if e else None
            rows.append({"row_id": rid, "gene": r.gene, "group": r.text_group_id, "condition": cond,
                         "gold": canonical_gold(r.label), "text_majority": tm and canonical_gold(tm),
                         "probe": top and canonical_gold(top["label"]), "p": top["p"] if top else np.nan,
                         "is_minority": bool(r.is_minority_label)})
    return pd.DataFrame(rows)


def rule(df: pd.DataFrame, tau: float) -> pd.Series:
    use = df.p.notna() & (df.p >= tau)
    return df.probe.where(use, df.text_majority)


def fit_tau(train_wt: pd.DataFrame) -> float:
    accs = [(rule(train_wt, t) == train_wt.gold).mean() for t in TAUS]
    return float(TAUS[int(np.argmax(accs))])


def score(df: pd.DataFrame, split: str, fixed=(0.6,)) -> pd.DataFrame:
    from dnaharness.posttrain.data import FOLDS
    df = df.copy()
    keys = df.group if split == "group" else df.gene.map(lambda g: next(f for f, held in FOLDS.items() if held(g)))
    df["fold"] = keys
    df["rule"] = None
    df["tau"] = np.nan
    for k in df.fold.unique():
        tau = fit_tau(df[(df.fold != k) & (df.condition == "wt")])
        sel = df.fold == k
        df.loc[sel, "rule"] = rule(df[sel], tau)
        df.loc[sel, "tau"] = tau
    for t in fixed:
        df[f"rule@{t}"] = rule(df, t)
    methods = ["text_majority", "probe", "rule"] + [f"rule@{t}" for t in fixed]
    for c in methods:
        df[c] = df[c].where(df[c].notna(), df.text_majority)
    out = []
    for cond, g in df.groupby("condition"):
        rec = {"condition": cond, "n": len(g), "tau_median": float(g.tau.median())}
        for c in methods:
            rec[c] = round(float((g[c] == g.gold).mean()), 3)
            rec[f"{c}_minority"] = round(float((g[c] == g.gold)[g.is_minority].mean()), 3)
        out.append(rec)
    return pd.DataFrame(out), df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--split", choices=["group", "gene"], default="gene")
    ap.add_argument("--dataset-root", type=Path, default=None)
    a = ap.parse_args(argv)
    summary, per_row = score(table(a.dataset_root or config.path("datasets") / "kegg-dx"), a.split)
    print(summary.to_string(index=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(a.out, index=False)
        per_row.to_parquet(a.out.with_suffix(".rows.parquet"))


if __name__ == "__main__":
    main()
