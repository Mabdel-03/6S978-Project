"""Atlas preparation and item building for the c2s / cellwhisperer families.

    python -m dnaharness.bm.families.c2s.data prep  --atlas immune1     # raw download -> atlases/immune1.h5ad
    python -m dnaharness.bm.families.c2s.data items --atlas immune1     # eval / train cells, sentences, DEGs, conditions

Atlas preparation (BioMirage App. A.1.3): the matrix holds log(1 + x) of the raw counts (X; raw integer counts in
layers['counts']), gene names are upper-cased HGNC symbols (duplicates after upper-casing: the column with the
largest total count is kept), the annotation is the atlas's own cell type column. The three CELLxGENE atlases are
uniform random subsamples (seed 0) of the dataset of the size in Table S1 (`in_atlas`); for these the probe train
pool is drawn from the dataset's cells OUTSIDE the subsample, so it is cell-disjoint from every eval cell. The
GEO atlases (pancreas: all 4 human donors of GSE84133; lung: GSE280502) are used whole and their train pool is the
non-eval cells.

Items: eval cells are BioMirage's balanced sample (`select_balanced_cells`, n_cells per atlas from common.ATLASES)
over the atlas cells with >= 1,000 expressed genes and a type other than "unknown", then (prepare.py) cells with
< 3 DEGs in their 1,000-gene sentence are dropped. Gene sentences follow cell2sentence.utils.generate_sentences
(descending expression, ties broken by a random permutation; here seeded per cell, not by one stream over the whole
atlas). DEGs are BioMirage's compute_markers (scanpy Wilcoxon one-vs-rest on the atlas's log1p matrix, log2FC >= 1,
BH q < 0.05, ranked by log2FC x -log10 q). Conditions come from BioMirage's make_conditions (fraction mode) and
random_expressed_arm. Options: the atlas's full label vocabulary without "unknown", shuffled per cell with
BioMirage's build_options. The probe train pool: up to TRAIN_CAP_PER_TYPE cells per type with >= 1,000 expressed
genes, disjoint from the eval cells.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from dnaharness.bm.families.c2s import common as C


# ----------------------------------------------------------------------------------------------------------------
# raw sources
# ----------------------------------------------------------------------------------------------------------------

def _balanced_cap(types: np.ndarray, cand: np.ndarray, cap: int, rng: np.random.RandomState) -> np.ndarray:
    out = []
    for t in sorted(set(types[cand])):
        idx = cand[types[cand] == t]
        idx = idx[rng.permutation(len(idx))][:cap]
        out.append(idx)
    return np.sort(np.concatenate(out)) if out else np.array([], int)


def _load_cxg(atlas: str):
    import anndata as ad
    import h5py
    cfg = C.ATLASES[atlas]
    path = C.raw_dir() / cfg["file"]
    with h5py.File(path, "r") as f:
        key = "raw/X" if "raw" in f else "X"
        n_expr = np.diff(f[key]["indptr"][:])
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs
    n = a.n_obs
    types = obs["cell_type"].astype(str).to_numpy()
    rng = np.random.RandomState(C.SEED)
    in_atlas = np.zeros(n, bool)
    in_atlas[rng.choice(n, size=cfg["n_atlas"], replace=False)] = True
    # top-up: a uniform subsample leaves the rarest types with a handful of cells (immune2 has a type with one),
    # which cannot support BioMirage's balanced ~30-per-type eval sample; add random cells (>= 1,000 genes) of
    # such types from the rest of the dataset until each type has TOPUP_MIN of them (or the dataset runs out).
    ok = n_expr >= C.MIN_EXPRESSED
    n_top = 0
    rs = np.random.RandomState(C.SEED + 2)
    for t in sorted(set(types)):
        if t.strip().lower() == "unknown":
            continue
        have = int(np.sum(in_atlas & ok & (types == t)))
        if have < C.TOPUP_MIN:
            extra = np.where((~in_atlas) & ok & (types == t))[0]
            extra = extra[rs.permutation(len(extra))][:C.TOPUP_MIN - have]
            in_atlas[extra] = True
            n_top += len(extra)
    print(f"[prep] {atlas}: topped up {n_top} cells of rare types", flush=True)
    pool_cand = np.where((~in_atlas) & (n_expr >= C.MIN_EXPRESSED) & (np.char.lower(types.astype(str)) != "unknown"))[0]
    train = _balanced_cap(types, pool_cand, C.TRAIN_CAP_PER_TYPE, np.random.RandomState(C.SEED + 1))
    rows = np.sort(np.concatenate([np.where(in_atlas)[0], train]))
    print(f"[prep] {atlas}: dataset {n} cells; atlas subsample {in_atlas.sum()}, train-pool (outside) {len(train)}; "
          f"reading {len(rows)} rows", flush=True)
    t0 = time.time()
    Xsrc = a.raw.X if a.raw is not None else a.X
    X = Xsrc[rows]
    X = sp.csr_matrix(X)
    print(f"[prep] read in {time.time() - t0:.0f}s", flush=True)
    var = a.var
    sym = var["feature_name"].astype(str).to_numpy()
    ens = var.index.astype(str).to_numpy()
    if a.raw is not None:
        assert list(a.raw.var_names) == list(var.index), "raw.var differs from var"
    o = obs.iloc[rows]
    out_obs = pd.DataFrame({
        "obs_name": o.index.astype(str), "cell_type": o["cell_type"].astype(str).to_numpy(),
        "donor_id": o["donor_id"].astype(str).to_numpy(), "tissue": o["tissue"].astype(str).to_numpy(),
        "assay": o["assay"].astype(str).to_numpy(), "src_row": rows, "in_atlas": in_atlas[rows],
        "pool_train_outside": ~in_atlas[rows]})
    a.file.close()
    return X, out_obs, sym, ens


def _load_baron():
    d = C.raw_dir() / "pancreas"
    mats, obss, genes = [], [], None
    for f in sorted(d.glob("GSM*_human*_umifm_counts.csv.gz")):
        df = pd.read_csv(f, index_col=0)
        donor = f.name.split("_")[1]
        g = [c for c in df.columns if c not in ("barcode", "assigned_cluster")]
        if genes is None:
            genes = g
        assert g == genes, f"gene columns differ in {f}"
        mats.append(sp.csr_matrix(df[g].to_numpy(dtype=np.int32)))
        obss.append(pd.DataFrame({"obs_name": df.index.astype(str), "cell_type": df["assigned_cluster"].astype(str),
                                  "donor_id": donor, "tissue": "pancreas", "assay": "inDrop"}))
    X = sp.vstack(mats).tocsr()
    obs = pd.concat(obss, ignore_index=True)
    obs["src_row"] = np.arange(len(obs))
    obs["in_atlas"] = True
    obs["pool_train_outside"] = False
    return X, obs, np.array(genes), np.array([""] * len(genes), dtype=object)


def _load_lung():
    import scipy.io
    d = C.raw_dir() / "lung_export"
    X = sp.csr_matrix(scipy.io.mmread(d / "counts.mtx").T.astype(np.int32))      # genes x cells -> cells x genes
    genes = pd.read_csv(d / "genes.csv")["gene"].astype(str).to_numpy()
    md = pd.read_csv(d / "obs.csv")
    ct_col = json.loads((d / "columns.json").read_text())["cell_type"] if (d / "columns.json").exists() else None
    donor_col = json.loads((d / "columns.json").read_text()).get("donor") if (d / "columns.json").exists() else None
    assert ct_col, "write lung_export/columns.json naming the cell type / donor columns"
    obs = pd.DataFrame({"obs_name": md["barcode"].astype(str), "cell_type": md[ct_col].astype(str),
                        "donor_id": md[donor_col].astype(str) if donor_col else "NA", "tissue": "lung organoid",
                        "assay": "10x"})
    obs["src_row"] = np.arange(len(obs))
    obs["in_atlas"] = True
    obs["pool_train_outside"] = False
    return X, obs, genes, np.array([""] * len(genes), dtype=object)


def prep(atlas: str):
    import anndata as ad
    kind = C.ATLASES[atlas]["kind"]
    X, obs, sym, ens = {"cxg": lambda: _load_cxg(atlas), "baron": _load_baron, "lung_rds": _load_lung}[kind]()
    X = sp.csr_matrix(X)
    assert np.abs(X.data - np.round(X.data)).max() < 1e-6, "counts are not integers"
    X.data = np.round(X.data)
    X.eliminate_zeros()
    up = np.array([s.upper() for s in sym])
    tot = np.asarray(X.sum(0)).ravel()
    keep = {}
    for j, s in enumerate(up):                       # duplicate symbols: keep the column with the largest total
        if s not in keep or tot[j] > tot[keep[s]]:
            keep[s] = j
    cols = np.array(sorted(keep.values()))
    n_dup = len(up) - len(cols)
    X = X[:, cols].tocsr()
    var = pd.DataFrame({"ensembl_id": ens[cols], "symbol_original": sym[cols]}, index=up[cols])
    obs["n_expr"] = np.diff(X.indptr)
    obs.index = [f"r{i}" for i in range(len(obs))]
    a = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    a.layers["counts"] = X.astype(np.float32)
    a.X = a.X.copy()
    a.X.data = np.log1p(a.X.data)
    a.uns["source"] = {k: v for k, v in C.ATLASES[atlas].items() if v is not None}
    a.uns["n_duplicate_symbols_dropped"] = int(n_dup)
    out = C.atlas_path(atlas)
    out.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out)
    vc = obs.loc[obs.in_atlas, "cell_type"].value_counts()
    print(f"[prep] {atlas}: wrote {out} {a.shape}; atlas cells {int(obs.in_atlas.sum())}, types {len(vc)}, "
          f"dup symbols dropped {n_dup}; >=1000 genes in atlas: {int(((obs.n_expr >= 1000) & obs.in_atlas).sum())}",
          flush=True)


# ----------------------------------------------------------------------------------------------------------------
# items
# ----------------------------------------------------------------------------------------------------------------

def ranked_genes(X: sp.csr_matrix, i: int, names: np.ndarray, seed: int) -> list:
    """cell2sentence.utils.generate_sentences for one row: expressed genes in descending expression, ties broken
    by a random permutation (seeded per cell)."""
    s, e = X.indptr[i], X.indptr[i + 1]
    cols, vals = X.indices[s:e], X.data[s:e]
    perm = np.random.RandomState(seed * 1_000_003 + i).permutation(len(cols))
    cols, vals = cols[perm], vals[perm]
    return names[cols[np.argsort(-vals, kind="stable")]].tolist()


def compute_markers_valid(adata, groupby="cell_type", method="wilcoxon", min_log2fc=1.0, max_padj=0.05):
    """BioMirage importance.compute_markers, restricted to groups with >= 2 cells (scanpy cannot test a group of
    one; such a type gets no DEGs, so its cells fail the >= 3 DEG filter)."""
    import math
    import scanpy as sc
    a = adata.copy()
    vc = a.obs[groupby].value_counts()
    groups = [g for g, c in vc.items() if c >= 2]
    sc.tl.rank_genes_groups(a, groupby, groups=groups, reference="rest", method=method, n_genes=None)
    res = a.uns["rank_genes_groups"]
    names, logfc, padj = res["names"], res["logfoldchanges"], res["pvals_adj"]
    markers = {}
    for grp in names.dtype.names:
        scores = {}
        for i in range(len(names[grp])):
            lfc = float(logfc[grp][i])
            q = float(padj[grp][i])
            if not (lfc >= min_log2fc and q < max_padj):
                continue
            scores[str(names[grp][i]).upper()] = lfc * -math.log10(max(q, 1e-300))
        markers[grp] = scores
    return markers


def items(atlas: str, hvg_n: int = 2000):
    import anndata as ad
    import scanpy as sc
    C.import_biomirage()
    from input_use.metrics.mcq import build_options
    from input_use.modalities.singlecell.importance import salient_and_control_genes
    from input_use.modalities.singlecell.interventions import make_conditions
    from input_use.modalities.singlecell.prepare import build_no_modality_sentence, select_balanced_cells

    t0 = time.time()
    a = ad.read_h5ad(C.atlas_path(atlas))
    obs = a.obs
    names = np.array(a.var_names)
    X = sp.csr_matrix(a.X)
    types = obs["cell_type"].astype(str).to_numpy()
    in_atlas = obs["in_atlas"].to_numpy(bool)
    atl_idx = np.where(in_atlas)[0]
    atl = a[atl_idx].copy()
    print(f"[items] {atlas}: atlas {atl.shape}; computing DEGs", flush=True)
    markers = compute_markers_valid(atl, "cell_type", min_log2fc=1.0, max_padj=0.05)
    print(f"[items] DEGs done in {time.time() - t0:.0f}s: median per type "
          f"{int(np.median([len(v) for v in markers.values()]))}", flush=True)
    mc_vocab = sorted({t for t in types[in_atlas] if t.strip().lower() != "unknown"})

    # eval: BioMirage balanced sampler over the atlas cells with >= 1,000 expressed genes, not unknown
    cand = atl_idx[(obs["n_expr"].to_numpy()[atl_idx] >= C.MIN_EXPRESSED)]
    cand = cand[np.char.lower(types[cand].astype(str)) != "unknown"]
    # BioMirage's per-type quota is n_cells // n_types; we pick the quota whose balanced total is closest to the
    # paper's eval size for this atlas (before the >= 3 DEG filter), then call BioMirage's sampler with it.
    cnt = Counter(types[cand])
    target = C.PAPER_N_EVAL[atlas]
    per = min(range(1, 2000), key=lambda p: abs(sum(min(c, p) for c in cnt.values()) - target))
    n_cells = per * len(cnt)
    pick = select_balanced_cells(list(types[cand]), n_cells, C.SEED)
    chosen = cand[np.array(pick)]

    sents = {}
    def sent(i):
        if i not in sents:
            sents[i] = ranked_genes(X, i, names, C.SEED)
        return sents[i]

    topN = {int(i): sent(int(i))[:C.N_GENES] for i in chosen}
    generic = build_no_modality_sentence(atl, list(range(atl.n_obs)), {}, C.N_GENES, "mean_expression")

    man_rows, cond_rows, dropped = [], [], 0
    for i in chosen:
        i = int(i)
        genes = topN[i]
        full = sent(i)
        expr = X.getrow(i)
        ev = dict(zip(names[expr.indices], expr.data))
        sc_ = salient_and_control_genes(genes, types[i], markers, {g: float(ev[g]) for g in genes}, k=None)
        salient, control = sc_["salient"], sc_["control"]
        if len(salient) < C.MIN_SALIENT:
            dropped += 1
            continue
        cell_rng = random.Random(C.SEED * 1_000_003 + i)
        conds = make_conditions(" ".join(genes), salient, control, generic, rng=cell_rng,
                                remainder_genes=full[C.N_GENES:], battery="both", deg_dropout_mode="fraction")
        k = min(C.N_GENES, len(full))
        rr = random.Random(f"random_expressed:{C.SEED}:{atlas}:{i}")
        conds["random_expressed"] = " ".join(full[j] for j in sorted(rr.sample(range(len(full)), k)))
        options = build_options(types[i], mc_vocab, 0, C.SEED, i)
        item_id = f"{atlas}:{obs['obs_name'].iat[i]}"
        man_rows.append({"item_id": item_id, "split": "eval", "atlas": atlas, "row": i,
                         "obs_name": obs["obs_name"].iat[i], "gold": types[i], "donor_id": obs["donor_id"].iat[i],
                         "tissue": obs["tissue"].iat[i], "assay": obs["assay"].iat[i],
                         "n_expr": int(obs["n_expr"].iat[i]), "n_salient": len(salient),
                         "salient": json.dumps(salient), "control": json.dumps(control),
                         "options": json.dumps(options), "cluster": f"{atlas}:{obs['donor_id'].iat[i]}",
                         "in_atlas": True})
        for bm_name, bmc in C.C2S_CONDITIONS.items():
            s = conds[bmc]
            cond_rows.append({"item_id": item_id, "condition": bm_name, "biomirage_condition": bmc,
                              "sentence": s, "num_genes": len(s.split(" ")) if s else 0})
        cond_rows.append({"item_id": item_id, "condition": "_full_ranked", "biomirage_condition": "",
                          "sentence": " ".join(full), "num_genes": len(full)})
    eval_rows = {r["row"] for r in man_rows}

    # train pool: disjoint from eval, >= 1,000 genes, not unknown, balanced cap
    if C.ATLASES[atlas]["kind"] == "cxg":
        pool = np.where(obs["pool_train_outside"].to_numpy(bool))[0]
    else:
        pool = np.array([i for i in range(a.n_obs) if i not in eval_rows and obs["n_expr"].iat[i] >= C.MIN_EXPRESSED
                         and types[i].strip().lower() != "unknown"])
        pool = _balanced_cap(types, pool, C.TRAIN_CAP_PER_TYPE, np.random.RandomState(C.SEED + 1))
    for i in pool:
        i = int(i)
        man_rows.append({"item_id": f"{atlas}:{obs['obs_name'].iat[i]}", "split": "train", "atlas": atlas, "row": i,
                         "obs_name": obs["obs_name"].iat[i], "gold": types[i], "donor_id": obs["donor_id"].iat[i],
                         "tissue": obs["tissue"].iat[i], "assay": obs["assay"].iat[i],
                         "n_expr": int(obs["n_expr"].iat[i]), "n_salient": None, "salient": None, "control": None,
                         "options": None, "cluster": f"{atlas}:{obs['donor_id'].iat[i]}",
                         "in_atlas": bool(in_atlas[i])})
        cond_rows.append({"item_id": f"{atlas}:{obs['obs_name'].iat[i]}", "condition": "wt",
                          "biomirage_condition": "wt", "sentence": " ".join(sent(i)[:C.N_GENES]),
                          "num_genes": min(C.N_GENES, len(sent(i))), "split": "train"})
    man = pd.DataFrame(man_rows)
    cond = pd.DataFrame(cond_rows)
    cond["split"] = cond["split"].fillna("eval") if "split" in cond else "eval"
    assert man.item_id.is_unique, "duplicate item ids"

    # HVG log1p features for the probe (HVGs from the atlas cells)
    hv = atl.copy()
    sc.pp.highly_variable_genes(hv, n_top_genes=hvg_n, flavor="seurat")
    hvg = np.array(hv.var_names[hv.var["highly_variable"].to_numpy()])
    col = {g: j for j, g in enumerate(names)}
    rows = man["row"].to_numpy()
    H = X[rows][:, [col[g] for g in hvg]].astype(np.float32)

    d = C.bm_dir() / "items"
    d.mkdir(parents=True, exist_ok=True)
    man.to_parquet(d / f"manifest_{atlas}.parquet", index=False)
    cond.to_parquet(d / f"conditions_{atlas}.parquet", index=False)
    sp.save_npz(d / f"hvg_{atlas}.npz", sp.csr_matrix(H))
    (d / f"hvg_{atlas}.json").write_text(json.dumps({"genes": hvg.tolist(), "item_ids": man.item_id.tolist()}))
    (d / f"markers_{atlas}.json").write_text(json.dumps(markers))
    (d / f"rows_{atlas}.txt").write_text("\n".join(str(int(r)) for r in rows) + "\n")
    ev = man[man.split == "eval"]
    deg_n = ev.n_salient.to_numpy(float)
    qc = {"atlas": atlas, "n_eval": int(len(ev)), "n_train": int((man.split == "train").sum()),
          "n_dropped_lt3_deg": dropped, "n_options": len(mc_vocab), "options_vocab": mc_vocab,
          "per_type_quota": per, "n_cells_arg": n_cells, "paper_n_eval": target,
          "eval_types": int(ev.gold.nunique()), "eval_type_counts": ev.gold.value_counts().to_dict(),
          "train_type_counts": man[man.split == "train"].gold.value_counts().to_dict(),
          "deg_set_median": float(np.median(deg_n)), "n_donors_eval": int(ev.donor_id.nunique()),
          "seconds": time.time() - t0}
    (d / f"qc_{atlas}.json").write_text(json.dumps(qc, indent=1))
    print(json.dumps({k: v for k, v in qc.items() if "counts" not in k and k != "options_vocab"}), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "items", "both"])
    ap.add_argument("--atlas", nargs="+", default=C.ATLAS_ORDER)
    a = ap.parse_args(argv)
    for at in a.atlas:
        if a.step in ("prep", "both"):
            prep(at)
        if a.step in ("items", "both"):
            items(at)


if __name__ == "__main__":
    main()
