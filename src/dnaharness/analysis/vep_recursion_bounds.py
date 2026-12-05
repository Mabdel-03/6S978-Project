"""Recursion study (track B), host-side bounds: what could an orchestrating root gain from the native VEP helper
beyond one call per variant? Exploratory (eval rows, cross-validated by cluster); never a reported model result.

  votes   accuracy of a majority over k sampled helper replies, k = 1..10. Each eval row's 10-vote fraction
          (vep_vote_dna_te_v2, wt-chr) is taken as that row's reply probability p and the k-vote majority is
          computed exactly from Binomial(k, p) (ties split 1/2). k = 10 reproduces vote@10 by construction; k = 1
          is the expected one-call accuracy.
  combine per source, logistic regression on [helper vote fraction, Evo2 llr_local, llr_window] with
          leave-cluster-out CV (indel: gene; BRCA1: SGE exon), against the same CV for each input alone; the
          decision threshold is tuned inside each training fold (balanced accuracy).

    python -m dnaharness.analysis.vep_recursion_bounds --out results/report_vep_recursion_bounds   # serve env (sklearn)
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.analysis import metrics as M

VOTES = "results/vep_vote_dna_te_v2_trials.parquet"


def _bal(pred: np.ndarray, y: np.ndarray) -> float:
    return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))


def majority_prob(p: np.ndarray, k: int) -> np.ndarray:
    """P(majority of k Bernoulli(p) votes says pathogenic), ties counted 1/2."""
    out = np.zeros_like(p, dtype=float)
    for j in range(k + 1):
        w = comb(k, j) * p ** j * (1 - p) ** (k - j)
        out += w * (1.0 if 2 * j > k else 0.5 if 2 * j == k else 0.0)
    return out


def votes_curve(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src, g in d.groupby("source"):
        y = (g.gold_label == "pathogenic").to_numpy()
        p = g.score_pathogenic.to_numpy(float)
        for k in range(1, 11):
            q = majority_prob(p, k)                      # expected per-row P(call pathogenic)
            bal = 0.5 * (q[y].mean() + (1 - q[~y]).mean())
            rows.append({"source": src, "k": k, "expected_balanced_accuracy": round(float(bal), 3)})
    return pd.DataFrame(rows)


def _cv_predict(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pred = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        s_tr = m.decision_function(sc.transform(X[tr]))
        cands = np.quantile(s_tr, np.linspace(0.02, 0.98, 97))
        thr = cands[int(np.argmax([_bal(s_tr > c, y[tr]) for c in cands]))]
        pred[te] = m.decision_function(sc.transform(X[te])) > thr
    return pred


def combine(d: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    t = d.merge(scores[["row_id", "llr_local", "llr_window"]], on="row_id")
    rows = []
    for src, g in t.groupby("source"):
        y = (g.gold_label == "pathogenic").to_numpy()
        groups = (g.gene if src == "indel" else g.experiment).astype(str).to_numpy()
        feats = {"helper vote fraction": ["score_pathogenic"], "evo2 llr_local": ["llr_local"],
                 "evo2 llr_window": ["llr_window"], "evo2 both": ["llr_local", "llr_window"],
                 "helper + evo2": ["score_pathogenic", "llr_local", "llr_window"]}
        for name, cols in feats.items():
            pred = _cv_predict(g[cols].to_numpy(float), y, groups)
            rows.append({"source": src, "inputs": name, "cv_folds": len(np.unique(groups)),
                         "balanced_accuracy": round(_bal(pred, y), 3)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from dnaharness.serving.evo2_score import default_table
    d = pd.read_parquet(VOTES)
    d = d[d.dataset == "native-wt-chr"].dropna(subset=["score_pathogenic"])
    man = pd.read_parquet(config.path("datasets") / "vep" / "_meta" / "manifest.parquet")
    d = d.drop(columns=[c for c in ("experiment", "gene") if c in d]).merge(
        man[["row_id", "experiment", "gene"]], on="row_id")
    vc, cb = votes_curve(d), combine(d, pd.read_parquet(default_table()))
    a.out.mkdir(parents=True, exist_ok=True)
    vc.to_csv(a.out / "votes_curve.csv", index=False)
    cb.to_csv(a.out / "combine.csv", index=False)
    md = ["## expected k-vote majority (from each row's vote@10 fraction)", "",
          vc.pivot(index="k", columns="source", values="expected_balanced_accuracy").to_markdown(), "",
          "## leave-cluster-out combination (exploratory)", "", cb.to_markdown(index=False), ""]
    (a.out / "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
