"""bm-medea analysis: native-arm scores per split/condition with item-bootstrap CIs, paired deltas vs wt, flip
rates, shuf_align 'follow-the-embedding' rate, and the probe comparison on the same items.

    PYTHONPATH=src python -m dnaharness.bm.families.medea_analysis --models qwen-rna gemma-rna qwen-base \
        --out results/bm/medea
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from dnaharness.bm import collect
from dnaharness.bm.harbor import runs_root

SPLITS = ("id_test", "ood", "id_train")


def boot(x, n=4000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def scored(model: str, root: Optional[Path] = None) -> pd.DataFrame:
    idx = collect.load_index("medea")
    ans = collect.load_answers("medea", model, root=root)
    if ans.empty:
        return ans
    df = collect.score_frame(idx, ans)
    df["model"] = model
    # slot that holds the gold gene's embedding under the condition's permutation
    df["bio_slot"] = [p.index(g) if isinstance(p, list) and g in p else np.nan
                      for p, g in zip(df.perm, df.gold_idx)]
    df["pred_idx"] = [o.index(p) if p in o else np.nan for p, o in
                      zip(df.predicted, df.gold.map(lambda g: g["options"]))]
    df["follow_bio"] = (df.pred_idx == df.bio_slot).astype(float)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, split), g in df.groupby(["model", "split"]):
        wts = {"wt": g[g.condition == "wt"].set_index("item_id"),
               "wt_recomp": g[g.condition == "wt_recomp"].set_index("item_id")}
        for cond, c in g.groupby("condition"):
            # reference: wt; conditions on the recomputed store are paired with wt_recomp
            ref = "wt_recomp" if cond.endswith("_recomp") and cond != "wt_recomp" and len(wts["wt_recomp"]) else "wt"
            wt = wts[ref]
            c = c.set_index("item_id")
            m, lo, hi = boot(c.score.values)
            rec = dict(model=model, split=split, condition=cond, n=len(c), acc=m, lo=lo, hi=hi,
                       mapped=float(c.mapped.mean()), ref=ref)
            if cond.startswith("shuf_align"):
                rec["follow_bio"], rec["follow_bio_lo"], rec["follow_bio_hi"] = boot(c.follow_bio.values, seed=2)
                rec["follow_bio_if_ignored"] = float((1 - c.score.mean()) / 4)   # random non-gold pick
            if cond != ref and len(wt):
                common = wt.index.intersection(c.index)
                d = c.loc[common, "score"].values - wt.loc[common, "score"].values
                rec["n_paired"] = len(common)
                rec["delta"], rec["delta_lo"], rec["delta_hi"] = boot(d, seed=1)
                rec["flip"] = float((c.loc[common, "predicted"].astype(str).values
                                     != wt.loc[common, "predicted"].astype(str).values).mean())
            out.append(rec)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--probes", default=None, help="probe_per_item.csv (adds the same-item comparison table)")
    ap.add_argument("--text-col", default="probe_text")
    ap.add_argument("--bio-col", default="probe_bio_knn")
    ap.add_argument("--joint-col", default="probe_joint")
    ap.add_argument("--root", default=None, help="runs root (default R/bm_runs/medea)")
    ap.add_argument("--out", default="results/bm/medea")
    ap.add_argument("--tag", default="native")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in a.models:
        root = Path(a.root) / m if a.root else runs_root("medea") / m
        df = scored(m, root)
        if len(df):
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    keep = ["model", "item_id", "split", "condition", "context", "predicted", "mapped", "score", "follow_bio",
            "bio_slot", "pred_idx", "gold_idx", "task_name"]
    df[keep].to_csv(out / f"{a.tag}_per_item.csv", index=False)
    S = summarize(df)
    S.to_csv(out / f"{a.tag}_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))
    if a.probes:
        P = pd.read_csv(a.probes)
        tabs = [comparison_table(df, P, m, a.text_col, a.bio_col, a.joint_col) for m in df.model.unique()]
        T = pd.concat(tabs, ignore_index=True)
        T.to_csv(out / f"{a.tag}_vs_probes.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 60):
            print(T.round(3).to_string(index=False))


def paired(a, b, n=4000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    r = np.random.default_rng(seed)
    bs = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def comparison_table(native: pd.DataFrame, probes: pd.DataFrame, model: str, text_col: str, bio_col: str,
                     joint_col: str, splits=("id_test", "ood")) -> pd.DataFrame:
    """Same-item comparison: model wt / shuf_align / other conditions vs text, bio, joint probes."""
    nat = native[native.model == model].pivot_table(index="item_id", columns="condition", values="score")
    rows = []
    for split in splits:
        P = probes[probes.split == split].set_index("item_id")
        common = P.index.intersection(nat.index)
        P, Nt = P.loc[common], nat.loc[common]
        rec = {"model": model, "split": split, "n": len(common)}
        for k, col in (("text", text_col), ("bio", bio_col), ("joint", joint_col)):
            rec[k], rec[f"{k}_lo"], rec[f"{k}_hi"] = boot(P[col].values)
        for cond in Nt.columns:
            rec[f"model_{cond}"], rec[f"model_{cond}_lo"], rec[f"model_{cond}_hi"] = boot(Nt[cond].values)
        rec["resid"], rec["resid_lo"], rec["resid_hi"] = paired(P[joint_col].values, P[text_col].values)
        if "wt" in Nt.columns:
            rec["gap"], rec["gap_lo"], rec["gap_hi"] = paired(P[joint_col].values, Nt["wt"].values, seed=3)
            rec["text_minus_model"], rec["tmm_lo"], rec["tmm_hi"] = paired(P[text_col].values, Nt["wt"].values,
                                                                           seed=4)
            if "shuf_align" in Nt.columns:
                rec["wt_minus_shuf"], rec["ws_lo"], rec["ws_hi"] = paired(Nt["wt"].values, Nt["shuf_align"].values,
                                                                          seed=5)
        rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
