"""bm-medea: simple differential-expression statistics from the CELLxGENE disease atlases MEDEA's labels were built
from (an upper-bound "what the transcriptome itself says" reference; NOT an input of the released model).

For each item context (disease, cell type c) and each candidate gene g, from the atlas' log-normalised X:
  in the disease state:  mean expr in c vs the other cell types (logFC_ova), % expressing in c vs others,
                         Welch t (c vs others)           -- MEDEA's "one-vs-all" marker statistic
  in c:                  disease vs normal mean / % expressing (logFC_dn, t_dn)
Cell-type and state names come from the TranscriptFormer store metadata (built from the same obs columns).
Atlas versions: the current CELLxGENE versions of the datasets named in MedeaDB's embedding_generation README
(RA, SS, T1DM) plus the FL and hepatoblastoma datasets matched by title / cell count (atlas/atlases.json); they may
differ from the versions MEDEA used.

    python -m dnaharness.bm.families.medea_atlas      (CPU job; needs anndata: envs/bm-medea)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from dnaharness.bm.families import medea as M

ATLAS = M.BM / "atlas"
OUT = M.BM / "atlas_de.parquet"




def stats(Xa, Xb):
    """per-column mean, frac>0, var for two row-blocks (sparse), Welch t of a vs b."""
    def mv(X):
        n = X.shape[0]
        if n == 0:
            z = np.zeros(X.shape[1])
            return z, z, z, 0
        m = np.asarray(X.mean(0)).ravel()
        m2 = np.asarray(X.multiply(X).mean(0)).ravel()
        f = np.asarray((X > 0).mean(0)).ravel()
        return m, f, np.maximum(m2 - m ** 2, 0), n
    ma, fa, va, na = mv(Xa)
    mb, fb, vb, nb = mv(Xb)
    t = (ma - mb) / np.sqrt(va / max(na, 1) + vb / max(nb, 1) + 1e-8)
    return ma, mb, fa, fb, t, na, nb


def run():
    import anndata as ad
    items = M.load_manifest()
    info = json.load(open(ATLAS / "atlases.json"))
    rows = []
    for dk, g in items.groupby("disease_key"):
        a = ad.read_h5ad(ATLAS / f"{dk}.h5ad")
        var = a.var
        sym = var["feature_name"].astype(str).values if "feature_name" in var else var.index.astype(str).values
        genes = sorted({x for c in g.candidates for x in c})
        pos = {}
        for i, s in enumerate(sym):
            pos.setdefault(s, i)
            pos.setdefault(s.upper(), i)
        cols = [pos.get(x, pos.get(x.upper(), -1)) for x in genes]
        have = [c for c in cols if c >= 0]
        if a.raw is not None and a.raw.X is not None and a.raw.shape[1] == a.shape[1]:
            raw = sp.csr_matrix(a.raw.X)
            lib = np.asarray(raw.sum(1)).ravel()                  # library size over ALL genes
            Xc = raw[:, have].astype(np.float32)
            del raw
            lib[lib == 0] = 1
            X = sp.diags(1e4 / lib) @ Xc
            X = X.tocsr()
            X.data = np.log1p(X.data)
            norm_src = "raw counts -> log1p(CP10k)"
        else:
            X = sp.csr_matrix(a.X)[:, have].astype(np.float32)
            norm_src = "X as published (CELLxGENE normalised)"
        gi = {x: k for k, x in enumerate([gg for gg, c in zip(genes, cols) if c >= 0])}
        ct = a.obs["cell_type"].astype(str).values
        ctn = np.array([M._norm(x) for x in ct])
        ds = a.obs["disease"].astype(str).values
        dstates = sorted(set(ds) - {"normal"})
        assert len(dstates) == 1, dstates
        dstate = dstates[0]
        print(dk, a.shape, "disease state:", dstate, "norm:", norm_src, flush=True)
        for (ctx, celltype), h in g.groupby(["context", "celltype"]):
            key = ctx.split("|")[1]
            if key == "endothelial":
                key = "endothelial_cell"
            in_c = ctn == key
            cname = sorted(set(ct[in_c]))
            assert len(cname) == 1, (ctx, cname)
            cname = cname[0]
            dis, nor = ds == dstate, ds == "normal"
            if not (in_c & dis).any():
                print("  WARNING no disease cells for", ctx, cname, flush=True)
            ova = stats(X[in_c & dis], X[~in_c & dis])
            ovan = stats(X[in_c & nor], X[~in_c & nor])
            dn = stats(X[in_c & dis], X[in_c & nor])
            for x in sorted({x for c in h.candidates for x in c}):
                k = gi.get(x)
                r = dict(context=ctx, gene=x, atlas_found=k is not None, atlas_cell_type=cname,
                         n_c_dis=int(ova[5]), n_o_dis=int(ova[6]), n_c_nor=int(dn[6]))
                if k is not None:
                    r.update(m_c_dis=ova[0][k], m_o_dis=ova[1][k], f_c_dis=ova[2][k], f_o_dis=ova[3][k],
                             t_ova_dis=ova[4][k], m_c_nor=dn[1][k], f_c_nor=dn[3][k], t_dn=dn[4][k],
                             m_o_nor=ovan[1][k], t_ova_nor=ovan[4][k])
                rows.append(r)
        del a, X
    df = pd.DataFrame(rows)
    for c in ("m_c_dis", "m_o_dis", "f_c_dis", "f_o_dis", "t_ova_dis", "m_c_nor", "f_c_nor", "t_dn", "m_o_nor",
              "t_ova_nor"):
        df[c] = df[c].astype(float).fillna(0.0)
    df["lfc_ova_dis"] = df.m_c_dis - df.m_o_dis
    df["lfc_dn"] = df.m_c_dis - df.m_c_nor
    df["df_ova_dis"] = df.f_c_dis - df.f_o_dis
    df.to_parquet(OUT)
    print(df.groupby(df.context.str.split("|").str[0]).atlas_found.mean())
    return df


if __name__ == "__main__":
    run()
