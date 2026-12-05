"""CellWhisperer transcriptome representations for the `cellwhisperer` family (runs in R/envs/bm-cw, 1 GPU).

Follows BioMirage's driver (third_party/bio-mirage/input_use/models/cellwhisperer_driver/embed_cells.py):
raw counts of the requested cells -> the released GeneformerTranscriptomeProcessor (counts / n_counts * 1e4 /
Geneformer gene median, rank descending, truncate at 2,048 tokens) -> the transcriptome tower of the released
CLIP checkpoint cellwhisperer_clip_v1.ckpt (`model.get_transcriptome_features`).

Saved arrays (float32, one row per requested cell, in the order of --rows):

  zcw_<cond>   [N, 2048]  Z_CW: the CLIP transcriptome projection (`get_transcriptome_features()[1]`,
                          discriminator.img_block = MILinearBlock 512 -> 2048), L2-normalised. This is the
                          vector the chat model's mm_projector turns into 8 prompt tokens.
  gf_<cond>    [N, 512]   the Geneformer output the projection reads (`get_transcriptome_features()[0]`):
                          GeneformerModel.forward -> geneformer.emb_extractor.get_embs with emb_mode="cell",
                          emb_layer=-1, i.e. `hidden_states[11]` of the 12-layer BertForMaskedLM (the output of
                          the 11th of 12 encoder layers = the penultimate layer; hidden_states[0] is the
                          embedding output), mean-pooled over the cell's non-padding tokens. Not normalised.
  toklen_<cond> [N]       Geneformer token count (<= 2048).
  ids          [N] str    the row indices (as given in --rows).

Conditions: `intact` (the cell's own counts) and `shuffle_s<k>` for each --shuffle_seeds k: the cell's non-zero
counts moved to a uniformly random set of genes (BioMirage's shuffle_counts, seed k, over all genes of the h5ad),
i.e. a permutation of the full count vector across genes; total count, nnz and count multiset unchanged.

Input h5ad (built by the c2s family): layers['counts'] raw integer counts (else X), var_names upper-cased
symbols, optional var['ensembl_id']. Genes are mapped to Ensembl ids the way the processor does: an existing
var['ensembl_id'] (version suffix trimmed) is used as is; missing ids are filled from the processor's
resources/ensembl_gene_symbol_map.csv (biomart external_gene_name -> ensembl_gene_id) by exact symbol, which is
what the released processor does with a symbol index (so upper-cased symbols such as C1ORF112 stay unmapped, as
they would in BioMirage's run on upper-cased atlases); --case_insensitive_symbols also maps those. Genes without an
id are dropped by the processor, as in the released code.

    python -m dnaharness.bm.models.cellwhisperer_embed --h5ad <atlas.h5ad> --rows <rows.txt> --out <out.npz> \
        [--shuffle_seeds 0 1 2] [--batch_size 32]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch  # noqa: F401  (imported before anndata/scanpy, as in the released driver)
import numpy as np
import scipy.sparse as sp

R = os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")
CW_REPO = Path(os.environ.get("CELLWHISPERER_REPO", f"{R}/bm/cellwhisperer/repo"))
CLIP_CKPT = CW_REPO / "results" / "models" / "jointemb" / "cellwhisperer_clip_v1.ckpt"
BIOMIRAGE_DRIVER = Path(__file__).resolve().parents[4] / "third_party" / "bio-mirage" / "input_use" / "models" / \
    "cellwhisperer_driver"


def shuffle_counts(X: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    """BioMirage embed_cells.shuffle_counts (copied verbatim so this module does not import its common.py)."""
    rng = np.random.RandomState(seed)
    X = sp.csr_matrix(X)
    n, m = X.shape
    indptr, indices, data = [0], [], []
    for i in range(n):
        s, e = X.indptr[i], X.indptr[i + 1]
        vals = X.data[s:e]
        new_cols = rng.choice(m, size=len(vals), replace=False)
        order = np.argsort(new_cols)
        indices.extend(new_cols[order]); data.extend(vals[order]); indptr.append(len(indices))
    return sp.csr_matrix((np.asarray(data, dtype=X.dtype), np.asarray(indices), np.asarray(indptr)),
                         shape=X.shape)


def load_model():
    from cellwhisperer.utils.model_io import load_cellwhisperer_model
    assert CLIP_CKPT.exists(), f"CellWhisperer checkpoint missing: {CLIP_CKPT}"
    pl_model, _tok, processor = load_cellwhisperer_model(str(CLIP_CKPT))
    return pl_model.model, processor


def ensembl_ids(var, annot, case_insensitive: bool = False):
    """Per-gene Ensembl id ('' when unknown), as GeneformerTranscriptomeProcessor._prepare_features would get it."""
    names = [str(v) for v in var.index]
    if "ensembl_id" in var.columns:
        ens = [("" if (e is None or (isinstance(e, float) and np.isnan(e)) or str(e) in ("", "nan", "None"))
                else str(e).split(".")[0]) for e in var["ensembl_id"].tolist()]
    elif names and names[0].startswith("ENSG0"):
        ens = [n.split(".")[0] for n in names]
    else:
        ens = [""] * len(names)
    sym = var["gene_symbols"].astype(str).tolist() if "gene_symbols" in var.columns else names
    exact = annot["ensembl_gene_id"].to_dict()
    upper = {}
    for k, v in exact.items():
        upper.setdefault(str(k).upper(), v)
    filled = 0
    for j, e in enumerate(ens):
        if e:
            continue
        s = sym[j]
        v = exact.get(s) or (upper.get(s.upper()) if case_insensitive else None)
        if isinstance(v, str) and v.startswith("ENSG0"):
            ens[j] = v
            filled += 1
    return np.asarray(ens, dtype=object), filled


def tokenize(processor, X: sp.csr_matrix, var) -> list:
    import anndata
    import pandas as pd
    ad = anndata.AnnData(X=sp.csr_matrix(X).astype(np.float32), var=pd.DataFrame(index=var.index.copy()))
    ad.var["ensembl_id"] = var["ensembl_id_resolved"].to_numpy()
    ad.obs_names = [f"c{i}" for i in range(ad.n_obs)]
    out = processor(ad, return_tensors="pt", padding=True)
    toks, lens = out["expression_tokens"], out["expression_token_lengths"]
    return [toks[i, : int(lens[i])].cpu().numpy().astype(np.int64) for i in range(toks.shape[0])]


@torch.no_grad()
def embed_token_arrays(model, token_arrays, device, batch_size: int = 32):
    """BioMirage embed_token_arrays, also returning the pre-projection Geneformer features."""
    from cellwhisperer.jointemb.geneformer_model import PAD_TOKEN_ID
    zs, gs = [], []
    for i in range(0, len(token_arrays), batch_size):
        batch = token_arrays[i: i + batch_size]
        lens = [max(1, len(t)) for t in batch]
        mat = np.full((len(batch), max(lens)), PAD_TOKEN_ID, dtype=np.int64)
        for r, t in enumerate(batch):
            mat[r, : len(t)] = t
        et = torch.as_tensor(mat, dtype=torch.long, device=device)
        el = torch.as_tensor(lens, dtype=torch.long, device=device)
        g, z = model.get_transcriptome_features(expression_tokens=et, expression_token_lengths=el)
        z = z / z.norm(dim=-1, keepdim=True)
        zs.append(z.float().cpu().numpy())
        gs.append(g.float().cpu().numpy())
    return np.concatenate(zs, 0), np.concatenate(gs, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--rows", required=True, help="text file, one integer row index per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shuffle_seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--gf_shuffle_seeds", nargs="*", type=int, default=None,
                    help="seeds whose gf_ features are saved (default: all shuffle seeds)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--case_insensitive_symbols", action="store_true")
    ap.add_argument("--no_repeat_check", action="store_true",
                    help="skip BioMirage's re-embedding QC (probe train pool: halves the cost of the intact pass)")
    a = ap.parse_args(argv)
    import anndata
    import pandas as pd

    t0 = time.time()
    rows = [int(l) for l in Path(a.rows).read_text().split() if l.strip()]
    assert len(rows) == len(set(rows)), "duplicate rows"
    ad = anndata.read_h5ad(a.h5ad, backed="r")
    order = np.argsort(rows)
    srt = np.asarray(rows)[order]
    sub = ad[srt].to_memory()
    var = ad.var.copy()
    del ad
    M = sub.layers["counts"] if "counts" in sub.layers else sub.X
    X = sp.csr_matrix(M)
    inv = np.empty(len(rows), dtype=int)
    inv[order] = np.arange(len(rows))
    X = X[inv]                                    # back to --rows order
    X.sort_indices()
    assert np.abs(X.data - np.round(X.data)).max() < 1e-6, "counts are not integers"

    model, processor = load_model()
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cuda")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    ens, filled = ensembl_ids(var, processor.annot, a.case_insensitive_symbols)
    var["ensembl_id_resolved"] = ens
    qc = {"h5ad": str(a.h5ad), "n_cells": len(rows), "n_vars": int(X.shape[1]),
          "n_vars_with_ensembl": int(sum(bool(e) for e in ens)), "n_ensembl_filled_from_symbol_map": int(filled),
          "n_duplicate_ensembl": int(pd.Series([e for e in ens if e]).duplicated().sum()),
          "clip_ckpt": str(CLIP_CKPT), "shuffle_seeds": a.shuffle_seeds}
    print(f"[cw-embed] {len(rows)} cells x {X.shape[1]} genes; ensembl ids {qc['n_vars_with_ensembl']} "
          f"({filled} from the symbol map); device {device}", flush=True)

    conds = {"intact": X}
    for s in a.shuffle_seeds:
        Y = shuffle_counts(X, s)
        assert np.allclose(X.sum(1).A1, Y.sum(1).A1) and np.array_equal(np.diff(X.indptr), np.diff(Y.indptr))
        conds[f"shuffle_s{s}"] = Y
    gf_keep = set(a.shuffle_seeds if a.gf_shuffle_seeds is None else a.gf_shuffle_seeds)
    out = {"ids": np.asarray([str(r) for r in rows])}
    for name, Mx in conds.items():
        toks = tokenize(processor, Mx, var)
        z, g = embed_token_arrays(model, toks, device, a.batch_size)
        assert z.shape == (len(rows), 2048) and np.isfinite(z).all(), z.shape
        out[f"zcw_{name}"] = z.astype(np.float32)
        if name == "intact" or int(name.split("_s")[-1]) in gf_keep:
            out[f"gf_{name}"] = g.astype(np.float32)
        out[f"toklen_{name}"] = np.asarray([len(t) for t in toks])
        if name == "intact" and a.no_repeat_check:
            qc["embedding_repeat_max_abs_diff"] = 0.0
            qc["repeat_check"] = "skipped (--no_repeat_check)"
            lens = out["toklen_intact"]
            qc["intact_token_len"] = {"min": int(lens.min()), "median": float(np.median(lens)),
                                      "max": int(lens.max()), "frac_at_2048_cap": float(np.mean(lens >= 2048))}
        elif name == "intact":
            # BioMirage QC: tokenising/embedding the unchanged input again gives the same result
            toks2 = tokenize(processor, X, var)
            qc["tokenization_deterministic"] = all(np.array_equal(x, y) for x, y in zip(toks, toks2))
            z2, _ = embed_token_arrays(model, toks2, device, a.batch_size)
            qc["embedding_repeat_max_abs_diff"] = float(np.abs(z2 - z).max())
            lens = out["toklen_intact"]
            qc["intact_token_len"] = {"min": int(lens.min()), "median": float(np.median(lens)),
                                      "max": int(lens.max()), "frac_at_2048_cap": float(np.mean(lens >= 2048))}
        print(f"[cw-embed] {name}: {time.time() - t0:.0f}s", flush=True)
    qc["cosine_to_intact"] = {k[4:]: {"mean": float((out["zcw_intact"] * v).sum(1).mean()),
                                      "max": float((out["zcw_intact"] * v).sum(1).max())}
                              for k, v in out.items() if k.startswith("zcw_shuffle")}
    qc["seconds"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    Path(str(a.out).replace(".npz", "") + "_qc.json").write_text(json.dumps(qc, indent=1))
    print(json.dumps(qc, indent=1), flush=True)
    assert qc["embedding_repeat_max_abs_diff"] < 1e-4, qc["embedding_repeat_max_abs_diff"]


if __name__ == "__main__":
    main()
