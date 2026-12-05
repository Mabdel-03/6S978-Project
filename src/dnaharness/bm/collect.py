"""Collect native-arm answers (bm_runs) or Harbor trial answers into one scored table, and the BioMirage
input-use summaries computed from it.

    python -m dnaharness.bm.collect --family c2s --model c2s-27b [--out results/bm/c2s/c2s-27b.parquet]

Per task: the index row (item_id, condition, gold, family-specific columns) + answer + bm_scoring result.
Summaries (`summarize`): per condition, score mean with an item-cluster bootstrap CI; paired wt-vs-condition
deltas on the same items; answer flip rate vs wt; and for conflict conditions (`conf_*`), the share of
answers matching the biological source (A) vs the text source (B), using index columns `gold` (A's answer)
and `gold_b` (B's answer).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from dnaharness.bm import bm_scoring
from dnaharness.bm.harbor import dataset_root, runs_root


def load_index(family: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(dataset_root(family) / "_meta" / "index.jsonl") if l.strip()]
    return pd.DataFrame(rows)


def load_answers(family: str, model: str, root: Optional[Path] = None) -> pd.DataFrame:
    base = Path(root) if root else runs_root(family) / model
    recs = []
    for p in sorted(base.glob("*/answers.jsonl")):
        for line in open(p):
            if line.strip():
                d = json.loads(line)
                d["run_condition"] = p.parent.name
                recs.append(d)
    return pd.DataFrame(recs)


def score_frame(idx: pd.DataFrame, ans: pd.DataFrame) -> pd.DataFrame:
    df = ans.merge(idx, on="task_name", how="left", validate="many_to_one")
    res = [bm_scoring.score(a, g) for a, g in zip(df.answer, df.gold)]
    df["predicted"] = [r.get("predicted") for r in res]
    df["mapped"] = [bool(r.get("mapped")) for r in res]
    df["score"] = [r.get("correct") for r in res]
    df["score"] = df["score"].astype(float)
    if "gold_b" in df.columns:
        df["matches_b"] = [bool(isinstance(gb, dict) and bm_scoring.score(a, gb).get("correct"))
                           for a, gb in zip(df.answer, df.gold_b)]
    return df


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)))


def summarize(df: pd.DataFrame, by=("condition",), ref: str = "wt", seed_col: Optional[str] = None) -> pd.DataFrame:
    """Per condition: n, mean score, CI, mapped rate; paired delta vs `ref` on shared items, flip rate."""
    keys = list(by)
    item_mean = df.groupby(keys + ["item_id"], dropna=False).agg(score=("score", "mean"),
                                                                 pred=("predicted", "first")).reset_index()
    out = []
    for k, g in item_mean.groupby(keys, dropna=False):
        k = k if isinstance(k, tuple) else (k,)
        rec = dict(zip(keys, k))
        rec.update(n=len(g), score=g.score.mean())
        rec["ci_lo"], rec["ci_hi"] = boot_ci(g.score.values)
        sub = df
        for kk, vv in zip(keys, k):
            sub = sub[sub[kk] == vv]
        rec["mapped"] = sub.mapped.mean()
        if "matches_b" in sub.columns and str(rec.get("condition", "")).startswith("conf"):
            rec["follow_bio_A"] = sub.score.mean()
            rec["follow_text_B"] = sub.matches_b.mean()
        if rec.get("condition") != ref:
            r = item_mean
            for kk, vv in zip(keys, k):
                if kk != "condition":
                    r = r[r[kk] == vv]
            base = r[r.condition == ref].set_index("item_id")
            cur = g.set_index("item_id")
            common = base.index.intersection(cur.index)
            if len(common):
                d = cur.loc[common, "score"].values - base.loc[common, "score"].values
                rec["n_paired"] = len(common)
                rec["delta_vs_ref"] = float(np.nanmean(d))
                rec["delta_lo"], rec["delta_hi"] = boot_ci(d, seed=1)
                rec["flip_rate"] = float((cur.loc[common, "pred"].astype(str).values
                                          != base.loc[common, "pred"].astype(str).values).mean())
        out.append(rec)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = score_frame(load_index(a.family), load_answers(a.family, a.model))
    out = Path(a.out or f"results/bm/{a.family}/{a.model}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ("gold", "gold_b") if c in df.columns]).assign(
        gold=df.gold.map(json.dumps)).to_parquet(out)
    s = summarize(df)
    s.to_csv(out.with_suffix(".summary.csv"), index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
