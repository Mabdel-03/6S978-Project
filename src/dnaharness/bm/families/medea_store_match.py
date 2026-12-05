"""bm-medea: match the MedeaDB TranscriptFormer store rows against recomputed TF-Sapiens CGEs (medea_tfcge).

For each recomputed group (same cell type and state, same atlas): centred cosine between our CGE of gene g and
(a) the MedeaDB row labelled g (what MEDEA / a store user reads), (b) every MedeaDB row (nearest neighbour), so
we can tell whether the store's labels are right, and if not, which row actually holds g.

    python -m dnaharness.bm.families.medea_store_match        (CPU, envs/bm-medea or serve)
"""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pandas as pd

from dnaharness.bm.families import medea as M


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


def match_group(dk: str, key: str, state: str, max_genes: int = 4000, seed: int = 0) -> dict:
    z = np.load(M.BM / "tfcge" / dk / f"{key}__{state}.npz")
    meta = json.load(gzip.open(M.STORE / dk / "metadata.json.gz", "rt"))
    order = meta["ensembl_ids_ordered"]
    e2r = {e: i for i, e in enumerate(order)}
    files = [f[:-4] for f in os.listdir(M.STORE / dk) if f.endswith(".npy")]
    want = f"{key}_{'normal' if state == 'normal' else ''}"
    cand = [f for f in files if M._norm(f).startswith(key + "_") and
            ((M._norm(f)[len(key) + 1:] == "normal") == (state == "normal"))]
    cand = sorted(cand, key=len)
    S = np.load(M.STORE / dk / f"{cand[0]}.npy").astype(np.float32)
    nzS = S.any(1)
    ours = z["X"].astype(np.float32)
    ens = list(z["ensembl"])
    keep = [i for i, e in enumerate(ens) if e in e2r]
    rng = np.random.default_rng(seed)
    if len(keep) > max_genes:
        keep = sorted(rng.choice(keep, max_genes, replace=False).tolist())
    O = ours[keep]
    rows = np.array([e2r[ens[i]] for i in keep])
    mu_o, mu_s = O.mean(0), S[nzS].mean(0)
    Ou = _unit(O - mu_o)
    Su = _unit(S - mu_s)
    Su[~nzS] = 0
    same = (Ou * Su[rows]).sum(1)
    sims = Ou @ Su.T                                     # (genes, store rows)
    nn = sims.argmax(1)
    rand = sims[np.arange(len(rows)), rng.integers(0, S.shape[0], len(rows))]
    out = dict(disease=dk, group=f"{key}__{state}", store_file=cand[0], n_genes=len(keep),
               ours_raw_norm=float(np.linalg.norm(O, axis=1).mean()), store_raw_norm=float(np.linalg.norm(S[nzS], axis=1).mean()),
               cos_same_label_median=float(np.median(same[nzS[rows]])) if nzS[rows].any() else np.nan,
               frac_label_row_zero=float((~nzS[rows]).mean()),
               cos_random_row_median=float(np.median(rand)), cos_nn_median=float(np.median(sims.max(1))),
               frac_nn_is_label_row=float((nn == rows).mean()))
    # where does gene g really sit? offset structure of nn rows vs label rows
    d = nn - rows
    vals, cnts = np.unique(d, return_counts=True)
    top = np.argsort(-cnts)[:5]
    out["nn_minus_label_top_offsets"] = [(int(vals[t]), int(cnts[t])) for t in top]
    return out


def main():
    recs = []
    for dk in sorted(os.listdir(M.BM / "tfcge")):
        for f in sorted(os.listdir(M.BM / "tfcge" / dk)):
            key, state = f[:-4].split("__")
            r = match_group(dk, key, state)
            print(r, flush=True)
            recs.append(r)
    df = pd.DataFrame(recs)
    df.to_csv(M.BM / "store_match_recomputed.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.drop(columns=["nn_minus_label_top_offsets"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
