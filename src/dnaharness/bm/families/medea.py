"""bm-medea: MEDEA cell-type-specific target nomination, as adapted by Fesser et al. 2026 (bio-posttrain RNA task).

Source items: the MEDEA benchmark released in github.com/mims-harvard/Medea, evaluation/targetID
(5 diseases x 3 seeds = 2,400 analyses; `source/targetid-<tag>-<seed>.csv` holds disease, cell type, the 5
candidate genes and the positive `y`; `evaluation_samples/targetid-<tag>-query-<seed>.csv` holds the paraphrased
`user_question` in the same row order). Biological input: MedeaDB
transcriptformer_embedding/embedding_store/<disease>/<celltype>_<state>.npy (float16, one TranscriptFormer
contextual-gene-embedding (CGE) row of 2,048 per gene, averaged over the cells of that cell type and state; an
all-zero row means the gene was not embedded in any cell of the group). Genes absent from the store's symbol map
get a zero row too (the store's own convention for "not observed").

Split (Fesser's exact split is not released): hepatoblastoma = OOD test (180 items). The four ID diseases are
split by CONTEXT (disease, cell type): ~30% of each disease's contexts (seeded) are ID-test, the rest ID-train,
so no context (and no candidate set) is shared between train and ID-test. The released checkpoints were trained on
an unknown split of the same ID pool, so any ID item may have been in their training data; OOD is clean.

Conditions (one Harbor dataset each, R/datasets/bm-medea/<condition>/):
  wt          5 candidates x {disease, normal} CGE rows, aligned with the candidate order
  shuf_align  same 5 genes' rows, permuted across candidate slots by a seeded derangement (set unchanged,
              gene <-> embedding alignment broken; the same permutation for both states)
  swap_state  disease-state rows in the normal slot and vice versa
  no_rna      the RNA inputs removed (no RNA slots in the prompt)
  zero_rna    RNA slots kept, every row set to zero (projection bias only)
The text (question, candidates) is always the intact item's.

    PYTHONPATH=src python -m dnaharness.bm.families.medea build      # manifest + emb npz
    PYTHONPATH=src python -m dnaharness.bm.families.medea tasks      # Harbor tasks for all conditions
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FAMILY = "medea"
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
BM = ROOT / "bm" / FAMILY
RAW = BM / "raw" / "Medea" / "evaluation" / "targetID"
STORE = BM / "medeadb" / "transcriptformer_embedding" / "embedding_store"
MANIFEST = BM / "manifest.parquet"
EMB = BM / "emb" / "transcriptformer_cge.npz"
EMB_RECOMP = BM / "emb" / "transcriptformer_cge_recomputed.npz"     # medea_tfcge + build_recomputed()

TAGS = {"fl": "follicular_lymphoma", "ra": "rheumatoid_arthritis", "ss": "sjogren_syndrome",
        "t1dm": "type_1_diabetes_mellitus", "blastoma": "hepatoblastoma"}
SEEDS = (42, 43, 44)
OOD_TAG = "blastoma"
SPLIT_SEED = 20261126
TEST_FRAC = 0.3
CONDITIONS = ("wt", "shuf_align", "swap_state", "no_rna", "zero_rna")
DIM = 2048


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ----------------------------------------------------------------------------------------------- items
def load_items() -> pd.DataFrame:
    rows = []
    for tag in TAGS:
        for seed in SEEDS:
            a = pd.read_csv(RAW / "source" / f"targetid-{tag}-{seed}.csv")
            b = pd.read_csv(RAW / "evaluation_samples" / f"targetid-{tag}-query-{seed}.csv")
            assert len(a) == len(b) and (a.candidate_genes.values == b.candidate_genes.values).all()
            assert (a.y.values == b.y.values).all()
            for i, (r, q) in enumerate(zip(a.itertuples(), b.itertuples())):
                cands = list(ast.literal_eval(r.candidate_genes))
                assert len(cands) == 5 and r.y in cands
                rows.append(dict(item_id=f"{tag}-s{seed}-{i:03d}", tag=tag, seed=seed, row=i,
                                 disease=r.disease, disease_key=TAGS[tag], celltype=r.celltype,
                                 context=f"{TAGS[tag]}|{_norm(r.celltype)}", candidates=cands, gold=r.y,
                                 gold_idx=cands.index(r.y), user_question=q.user_question.strip()))
    return pd.DataFrame(rows)


def assign_split(df: pd.DataFrame, seed: int = SPLIT_SEED, test_frac: float = TEST_FRAC) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series("id_train", index=df.index)
    split[df.tag == OOD_TAG] = "ood"
    for tag in TAGS:
        if tag == OOD_TAG:
            continue
        ctxs = sorted(df.loc[df.tag == tag, "context"].unique())
        k = max(1, int(round(test_frac * len(ctxs))))
        test = set(rng.choice(ctxs, size=k, replace=False).tolist())
        split[(df.tag == tag) & df.context.isin(test)] = "id_test"
    return split


# ----------------------------------------------------------------------------------------- embeddings
def store_files(disease_key: str, celltype: str) -> Tuple[str, str]:
    """(disease-state file, normal-state file) basenames for a context. Files are <celltype>_<state>.npy with the
    cell type as in the atlas (case kept) and the state 'normal' or the disease name ('blastoma' for HB)."""
    files = [f[:-4] for f in os.listdir(STORE / disease_key) if f.endswith(".npy")]
    key = _norm(celltype)
    if disease_key == "hepatoblastoma" and key == "endothelial":
        key = "endothelial_cell"
    dis, nor = [], []
    for f in files:
        nf = _norm(f)
        if not nf.startswith(key + "_"):
            continue
        rest = nf[len(key) + 1:]
        if rest == "normal":
            nor.append(f)
        elif rest in (_norm(disease_key), "blastoma"):
            dis.append(f)
    assert len(dis) == 1 and len(nor) == 1, (disease_key, celltype, dis, nor)
    return dis[0], nor[0]


def _symbol_index(meta: dict) -> Tuple[Dict[str, int], Dict[str, int]]:
    idx = {e: i for i, e in enumerate(meta["ensembl_ids_ordered"])}
    exact, upper = {}, {}
    for s, e in meta["gene_map_symbol_to_ensembl"].items():
        if e in idx:
            exact[s] = idx[e]
            upper.setdefault(s.upper(), idx[e])
    return exact, upper


def build_embeddings(items: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One row per (context, gene) used by any item: disease-state and normal-state CGE (float16)."""
    recs, XD, XN = [], [], []
    for ctx, g in items.groupby("context", sort=True):
        dk, ct = g.disease_key.iloc[0], g.celltype.iloc[0]
        meta = json.load(gzip.open(STORE / dk / "metadata.json.gz", "rt"))
        exact, upper = _symbol_index(meta)
        fd, fn = store_files(dk, ct)
        A = np.load(STORE / dk / f"{fd}.npy", mmap_mode="r")
        B = np.load(STORE / dk / f"{fn}.npy", mmap_mode="r")
        assert A.shape == B.shape and A.shape[1] == DIM
        genes = sorted({x for c in g.candidates for x in c})
        for gene in genes:
            i = exact.get(gene, upper.get(gene.upper()))
            if i is None:
                a = b = np.zeros(DIM, np.float16)
            else:
                a, b = np.asarray(A[i], np.float16), np.asarray(B[i], np.float16)
            recs.append(dict(key=f"{ctx}||{gene}", context=ctx, gene=gene, in_store=i is not None,
                             store_row=-1 if i is None else int(i), file_disease=fd, file_normal=fn,
                             zero_disease=not a.any(), zero_normal=not b.any()))
            XD.append(a)
            XN.append(b)
    return pd.DataFrame(recs), np.stack(XD), np.stack(XN)


def build(out: Path = BM) -> dict:
    items = load_items()
    items["split"] = assign_split(items)
    items["cluster"] = items.context
    rows, XD, XN = build_embeddings(items)
    EMB.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMB, ids=np.array(rows.key.tolist(), dtype="U"), X_disease=XD, X_normal=XN,
             in_store=rows.in_store.values, zero_disease=rows.zero_disease.values,
             zero_normal=rows.zero_normal.values)
    rows.to_parquet(BM / "emb" / "transcriptformer_cge_rows.parquet")
    k2r = {k: i for i, k in enumerate(rows.key)}
    items["emb_rows"] = [[k2r[f"{c}||{x}"] for x in cs] for c, cs in zip(items.context, items.candidates)]
    items.to_parquet(MANIFEST)
    return {"items": len(items), "splits": items.split.value_counts().to_dict(),
            "contexts": items.groupby("split").context.nunique().to_dict(), "emb_rows": len(rows),
            "in_store_frac": float(rows.in_store.mean()),
            "zero_disease_frac": float(rows.zero_disease.mean()), "zero_normal_frac": float(rows.zero_normal.mean())}


def build_recomputed(tfcge_dir: Path = BM / "tfcge") -> dict:
    """Same row layout as EMB, rows filled from the recomputed TF-Sapiens CGEs (medea_tfcge), genes matched by the
    atlas' own symbol -> Ensembl map (var.feature_name). Rows of genes not embedded in the group stay zero."""
    import h5py
    rows = pd.read_parquet(BM / "emb" / "transcriptformer_cge_rows.parquet")
    XD = np.zeros((len(rows), DIM), np.float16)
    XN = np.zeros((len(rows), DIM), np.float16)
    found = np.zeros(len(rows), bool)
    sym2ens = {}
    for dk in TAGS.values():
        with h5py.File(BM / "atlas" / f"{dk}.h5ad", "r") as f:
            var = f["var"]
            idx = [x.decode() if isinstance(x, bytes) else str(x) for x in var[var.attrs["_index"]][:]]
            fn = var["feature_name"]
            if isinstance(fn, h5py.Group):
                cats = [x.decode() if isinstance(x, bytes) else str(x) for x in fn["categories"][:]]
                names = [cats[c] for c in fn["codes"][:]]
            else:
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in fn[:]]
        m = {}
        for e, n in zip(idx, names):
            m.setdefault(n, e.split(".")[0])
            m.setdefault(n.upper(), e.split(".")[0])
        sym2ens[dk] = m
    n_groups = 0
    for ctx, g in rows.groupby("context"):
        dk, key = ctx.split("|")
        key = "endothelial_cell" if key == "endothelial" else key
        for state, X in (("disease", XD), ("normal", XN)):
            p = tfcge_dir / dk / f"{key}__{state}.npz"
            if not p.exists():
                continue
            n_groups += 1
            z = np.load(p)
            Z = z["X"]                                  # load once (NpzFile re-reads on every access)
            e2i = {e: i for i, e in enumerate(z["ensembl"])}
            for r in g.itertuples():
                e = sym2ens[dk].get(r.gene, sym2ens[dk].get(r.gene.upper()))
                i = e2i.get(e) if e else None
                if i is not None:
                    X[r.Index] = Z[i]
                    found[r.Index] = True
    np.savez(EMB_RECOMP, ids=np.array(rows.key.tolist(), dtype="U"), X_disease=XD, X_normal=XN,
             in_store=found, zero_disease=~XD.any(1), zero_normal=~XN.any(1))
    return {"groups": n_groups, "rows": len(rows), "rows_with_cge": int(found.sum()),
            "zero_disease_frac": float((~XD.any(1)).mean()), "zero_normal_frac": float((~XN.any(1)).mean())}


def load_manifest() -> pd.DataFrame:
    return pd.read_parquet(MANIFEST)


def load_emb():
    z = np.load(EMB)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------------------------- tasks
def item_seed(item_id: str, salt: str = "shuf_align") -> int:
    import hashlib
    return int(hashlib.sha256(f"{salt}|{item_id}|{SPLIT_SEED}".encode()).hexdigest()[:12], 16)


def derangement(n: int, rng: np.random.Generator) -> List[int]:
    while True:
        p = rng.permutation(n).tolist()
        if all(p[i] != i for i in range(n)):
            return p


INSTRUCTION = """# Therapeutic target nomination

`/task/inputs.json` describes one analysis: a disease, a cell type, five candidate genes and the paraphrased
question. Exactly one candidate is a cell-type-specific therapeutic target for the disease in that cell type.
{rna_note}
Write your final answer to `/logs/agent/answer.txt` as a single line `Answer: <GENE SYMBOL>`, naming one of the
five candidates exactly as written in `candidates`.
"""
RNA_NOTE = ("`rna` lists, in candidate order, opaque handles to TranscriptFormer contextual gene embeddings "
            "(2,048-d, averaged over the cells of this cell type) of each candidate in the disease state and in the "
            "normal state.")


def write_tasks(conditions=CONDITIONS, overwrite: bool = False, splits=None) -> dict:
    from dnaharness.bm.harbor import TaskWriter
    items = load_manifest()
    if splits:
        items = items[items.split.isin(splits)]
    rows = pd.read_parquet(BM / "emb" / "transcriptformer_cge_rows.parquet")
    w = TaskWriter(FAMILY, access="eval", overwrite=overwrite)
    for cond_name in conditions:
        # "<cond>_recomp": same condition, biological input from the recomputed (correctly labelled) CGE store
        cond, npz = (cond_name[:-len("_recomp")], EMB_RECOMP) if cond_name.endswith("_recomp") else (cond_name, EMB)
        emb_rel = str(npz.relative_to(ROOT))
        for it in items.itertuples():
            cands = list(it.candidates)
            er = list(it.emb_rows)
            rng = np.random.default_rng(item_seed(it.item_id))
            perm = list(range(5))
            if cond == "shuf_align":
                perm = derangement(5, rng)
            inputs = {"task": "target_nomination", "disease": it.disease, "cell_type": it.celltype,
                      "candidates": cands, "question": it.user_question}
            payload = {}
            if cond != "no_rna":
                rna = []
                for j, g in enumerate(cands):
                    src = perm[j]
                    ent = {"gene": g}
                    for state in ("disease", "normal"):
                        read_state = state
                        if cond == "swap_state":
                            read_state = "normal" if state == "disease" else "disease"
                        row = er[src]
                        h = w.handle("RNA", it.item_id, f"{cond_name}|{j}|{state}", f"{row}|{read_state}" + ("" if npz == EMB else f"|{emb_rel}"))
                        payload[h] = {"kind": "tf_cge", "npz": emb_rel, "row": int(row),
                                      "array": f"X_{read_state}", "force_zero": cond == "zero_rna",
                                      "context": it.context, "source_gene": cands[src], "slot": j,
                                      "slot_state": state}
                        ent[f"{state}_state"] = h
                    rna.append(ent)
                inputs["rna"] = rna
            note = RNA_NOTE if cond != "no_rna" else ""
            gold = {"scorer": "choice", "answer": it.gold, "options": cands}
            w.add(condition=cond_name, item_id=it.item_id, inputs=inputs, gold=gold,
                  instruction=INSTRUCTION.format(rna_note=note), solution=f"Answer: {it.gold}", payload=payload,
                  index={"split": it.split, "cluster": it.context, "context": it.context, "tag": it.tag,
                         "seed": int(it.seed), "gold_idx": int(it.gold_idx), "perm": perm},
                  split=it.split)
    return w.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "tasks", "recomputed"])
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(), indent=1))
    elif a.cmd == "recomputed":
        print(json.dumps(build_recomputed(), indent=1))
    else:
        print(json.dumps(write_tasks(a.conditions, overwrite=a.overwrite), indent=1))


if __name__ == "__main__":
    main()
