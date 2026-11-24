"""Does the representation BioReason's language model receives encode the edit, in genes never seen?

Companion to the BioMirage auxiliary-supervision result (arXiv 2610.00898, Table S10): a model trained
to write "Edit at k: ref X -> var Y" reads the edit on seen genomes (0.61-0.69) but not on unseen ones
(0.11-0.15, majority 0.111).  Here: linear probes on the Evo2 embedding (blocks.20.mlp.l3) at the first
differing base (window position 1024), raw and after BioReason's projection, leave-GENE-out over all
KEGG rows whose windows are in the Evo2 cache (evo2_probe.py prepare).

    python -m dnaharness.analysis.evo2_edit_probe      # serve env, CPU
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.analysis.evo2_probe import META

SITE = 1024


def run(cache=None) -> dict:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    meta = config.path("datasets") / META
    rows = pd.DataFrame([json.loads(l) for l in (meta / "rows.jsonl").read_text().splitlines()])
    seq = {d["sha"]: d["seq"] for d in map(json.loads, (meta / "sequences.jsonl").read_text().splitlines())}
    rows = rows.merge(pd.read_parquet(config.path("manifest"))[["row_id", "gene"]], on="row_id")
    cache = Path(cache) if cache else config.path("evo2_cache")
    st = torch.load(config.path("ckpts") / "bioreason-1.7b" / "dna_projection.pt", map_location="cpu")
    W, b = st["weight"].float().numpy(), st["bias"].float().numpy()
    R, V, yr, yv, genes = [], [], [], [], []
    for r in rows.itertuples():
        rs, vs = seq[r.ref_sha], seq[r.var_sha]
        if min(len(rs), len(vs)) <= SITE or rs[SITE] == vs[SITE] or rs[:SITE] != vs[:SITE]:
            continue
        R.append(torch.load(cache / f"{r.ref_sha}.pt")[SITE].float().numpy())
        V.append(torch.load(cache / f"{r.var_sha}.pt")[SITE].float().numpy())
        yr.append(rs[SITE])
        yv.append(vs[SITE])
        genes.append(r.gene)
    R, V, g = np.array(R), np.array(V), np.array(genes)
    yr, yv = np.array(yr), np.array(yv)
    ypair = np.array([a + ">" + c for a, c in zip(yr, yv)])

    def cv(F, y):
        hit = maj = 0
        for tr, te in GroupKFold(5).split(F, y, g):
            sc = StandardScaler().fit(F[tr])
            clf = LogisticRegression(max_iter=3000).fit(sc.transform(F[tr]), y[tr])
            hit += int((clf.predict(sc.transform(F[te])) == y[te]).sum())
            maj += int((y[te] == collections.Counter(y[tr]).most_common(1)[0][0]).sum())
        return {"acc": hit / len(y), "majority": maj / len(y)}

    RV = np.hstack([R, V])
    res = {"n_rows": int(len(g)), "n_genes": int(len(set(g))),
           "var_base_raw": cv(V, yv), "var_base_projected": cv(V @ W.T + b, yv), "ref_base_raw": cv(R, yr),
           "pair_raw": cv(RV, ypair), "pair_projected": cv(np.hstack([R @ W.T + b, V @ W.T + b]), ypair)}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=None, help="Evo2 row cache (default: paths.yaml evo2_cache; "
                    "<root>/evo2_cache_te = official TE-FP8 path)")
    run(ap.parse_args().cache)
