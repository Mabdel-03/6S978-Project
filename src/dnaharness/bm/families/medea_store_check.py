"""bm-medea: is the MedeaDB TranscriptFormer store's row <-> gene mapping right?

A contextual gene embedding (CGE) exists only for genes expressed in at least one cell of a group, so a store row
should be all-zero exactly when the gene has no counts in that (cell type, state) group of the source atlas. For
every store group we compare the store's non-zero-row mask with the atlas' per-gene expressing-cell fraction under
several candidate row orders:
  meta_ensembl   row i = metadata['ensembl_ids_ordered'][i]   (what MEDEA's TranscriptformerEmbeddingTool assumes)
  sorted_symbol  row i = i-th store gene after sorting by symbol
  atlas_order    row i = i-th store gene in the atlas var order
and report AUROC(expressing fraction -> non-zero row) and P(non-zero | not expressed in the group).

    python -m dnaharness.bm.families.medea_store_check [--diseases hepatoblastoma ...]   (CPU job, envs/bm-medea)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from dnaharness.bm.families import medea as M


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    label = np.asarray(label, bool)
    if label.all() or (~label).all():
        return float("nan")
    return float(roc_auc_score(label, score))


def check(dk: str) -> pd.DataFrame:
    import anndata as ad
    a = ad.read_h5ad(M.BM / "atlas" / f"{dk}.h5ad")
    raw = sp.csr_matrix(a.raw.X if a.raw is not None else a.X)
    ens = np.array([str(x).split(".")[0] for x in a.var.index])
    sym = a.var["feature_name"].astype(str).values if "feature_name" in a.var else ens
    ct = a.obs["cell_type"].astype(str).values
    ds = a.obs["disease"].astype(str).values
    meta = json.load(gzip.open(M.STORE / dk / "metadata.json.gz", "rt"))
    order = meta["ensembl_ids_ordered"]
    e2s = meta["gene_map_ensembl_to_symbol"]
    col = {e: i for i, e in enumerate(ens)}
    files = {f[:-4] for f in os.listdir(M.STORE / dk) if f.endswith(".npy")}
    orders = {
        "meta_ensembl": order,
        "sorted_symbol": sorted(order, key=lambda e: e2s.get(e, e)),
        "atlas_order": sorted(order, key=lambda e: col.get(e, 10 ** 9)),
        "sorted_symbol_upper": sorted(order, key=lambda e: e2s.get(e, e).upper()),
    }
    rows = []
    for gname, g in meta["groups"].items():
        fname = [f for f in files if M._norm(f) == M._norm(gname)]
        if not fname:
            fname = [f for f in files if M._norm(f).startswith(M._norm(gname))]
        if len(fname) != 1:
            continue
        X = np.load(M.STORE / dk / f"{fname[0]}.npy", mmap_mode="r")
        nz = np.asarray(X).any(1)
        mask = (np.array([M._norm(x) for x in ct]) == M._norm(g["cell_type"])) & \
               (np.array([M._norm(x) for x in ds]) == M._norm(g["disease_state"]))
        n_cells = int(mask.sum())
        if n_cells == 0:
            continue
        frac = np.asarray((raw[mask] > 0).mean(0)).ravel()
        rec = dict(disease=dk, group=gname, store_cells=g["total_cells"], atlas_cells=n_cells,
                   nonzero_rows=int(nz.sum()), n_rows=len(nz))
        for name, od in orders.items():
            f = np.array([frac[col[e]] if e in col else np.nan for e in od])
            ok = ~np.isnan(f)
            rec[f"auroc_{name}"] = auroc(f[ok], nz[ok])
            rec[f"p_nz_given_unexpr_{name}"] = float(nz[ok][f[ok] == 0].mean()) if (f[ok] == 0).any() else np.nan
            rec[f"n_expr_{name}"] = int((f[ok] > 0).sum())
        rows.append(rec)
        print(rec, flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--diseases", nargs="*", default=list(M.TAGS.values()))
    a = ap.parse_args(argv)
    out = pd.concat([check(d) for d in a.diseases], ignore_index=True)
    out.to_csv(M.BM / "store_alignment_check.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.filter(regex="group|cells|nonzero|auroc|p_nz").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
