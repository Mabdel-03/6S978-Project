"""CellWhisperer family: cell table, embedding commands, pairs and Harbor tasks.

    python -m dnaharness.bm.families.cellwhisperer.build cells       # R/bm/cellwhisperer/cells.parquet, pairs.parquet,
                                                                     # emb/rows_*.txt + emb_cmds.txt for the embed job
    (GPU: sbatch slurm/bm/cellwhisperer_embed.sbatch R/bm/cellwhisperer/emb_cmds.txt)
    python -m dnaharness.bm.families.cellwhisperer.build harbor [--conditions ...]

Eval cells = the c2s eval cells (same 5 atlases, all with >= 1,000 expressed genes, so every cell has a 1,000-gene
list), as BioMirage evaluates CellWhisperer on the C2S cells. Candidate answers per atlas = the sorted canonical
labels of the atlas's eval cells (BioMirage score_llm.py); canonical labels from BioMirage common.LABEL_MAP
(pancreas / lung study shorthand -> Tabula Sapiens / CL names; immune labels verbatim).

Conditions (inputs.json: transcriptome handle or null, gene_text list or null, question, candidates):
  wt                      Z_CW intact, representation-only prompt                         [expA intact]
  shuf_counts(_s1,_s2)    Z_CW from the cell's counts permuted across genes, seeds 0/1/2  [expA shuffle_s*]
  wt_genes                Z_CW intact + the top-1,000 gene text exchange                   [expB aligned]
  shuf_counts_genes       shuffled Z_CW (s0) + intact top-1,000 gene text                  (added here)
  no_cw_genes             top-1,000 gene text only, no Z_CW (chat model without <image>)   (added here)
  conf_genes              Z_CW of cell A + top-1,000 gene text of cell B (both directions of each pair; gold = the
                          Z_CW cell's label, gold_b = the gene-text cell's label)          [expB Aembed_Bgenes]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bm.families.c2s import common as C

FAMILY = "cellwhisperer"
CWD = C.R / "bm" / FAMILY
DRIVER = C.BIOMIRAGE / "input_use" / "models" / "cellwhisperer_driver"
QUESTION = "Which cell type is this cell?"


def driver_common():
    spec = importlib.util.spec_from_file_location("bm_cw_driver_common", DRIVER / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def driver_build_cells():
    import sys
    sys.path.insert(0, str(DRIVER))
    spec = importlib.util.spec_from_file_location("bm_cw_driver_build", DRIVER / "build_cells.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells():
    import anndata as ad
    dc = driver_common()
    bc = driver_build_cells()
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    wt = cond[(cond.condition == "wt")].drop_duplicates("item_id").set_index("item_id")
    (CWD / "emb").mkdir(parents=True, exist_ok=True)
    tabs, pairs, cmds = [], [], []
    for at in C.ATLAS_ORDER:
        m = man[man.atlas == at]
        if m.empty:
            continue
        a = ad.read_h5ad(C.atlas_path(at), backed="r")
        ev = m[m.split == "eval"].copy()
        rows = ev.row.to_numpy()
        cnt = a.layers["counts"][np.sort(rows)]
        pos = {r: i for i, r in enumerate(np.sort(rows))}
        tot = np.asarray(cnt.sum(1)).ravel()
        nnz = np.diff(cnt.tocsr().indptr)
        a.file.close()
        ev["cell_id"] = ev.item_id
        ev["ground_truth_label"] = ev.gold
        ev["canonical_label"] = [dc.canonical_label(at, g) for g in ev.gold]
        ev["raw_count_sum"] = [float(tot[pos[r]]) for r in ev.row]
        ev["n_detected_genes"] = [int(nnz[pos[r]]) for r in ev.row]
        ev["genes_1000"] = [json.dumps(wt.loc[i, "sentence"].split(" ")) for i in ev.item_id]
        assert all(len(json.loads(g)) == 1000 for g in ev.genes_1000), "eval cell without 1,000 genes"
        ev = ev.sort_values("row").reset_index(drop=True)
        ev["emb_row"] = np.arange(len(ev))
        tabs.append(ev)
        p = pd.DataFrame(bc.make_pairs(ev.reset_index(drop=True), dc.PAIR_SEED, dc.N_PAIRS_TARGET))
        p.insert(0, "pair_id", [f"{at}_p{i:04d}" for i in range(len(p))])
        p.insert(1, "atlas", at)
        pairs.append(p)
        tr = m[m.split == "train"].sort_values("row")
        (CWD / "emb" / f"rows_eval_{at}.txt").write_text("\n".join(map(str, ev.row)) + "\n")
        (CWD / "emb" / f"rows_train_{at}.txt").write_text("\n".join(map(str, tr.row)) + "\n")
        ci = " --case_insensitive_symbols" if C.ATLASES[at]["kind"] != "cxg" else ""
        cmds.append(f"--h5ad {C.atlas_path(at)} --rows {CWD}/emb/rows_eval_{at}.txt --out {CWD}/emb/{at}_eval.npz "
                    f"--shuffle_seeds 0 1 2{ci}")
        cmds.append(f"--h5ad {C.atlas_path(at)} --rows {CWD}/emb/rows_train_{at}.txt --out {CWD}/emb/{at}_train.npz "
                    f"--shuffle_seeds{ci}")
    cells_df = pd.concat(tabs, ignore_index=True)
    pairs_df = pd.concat(pairs, ignore_index=True)
    cells_df.to_parquet(CWD / "cells.parquet", index=False)
    pairs_df.to_parquet(CWD / "pairs.parquet", index=False)
    (CWD / "emb_cmds.txt").write_text("\n".join(cmds) + "\n")
    print(f"[cw] {len(cells_df)} cells, {len(pairs_df)} pairs "
          f"({pairs_df.groupby('atlas').size().to_dict()}); embed commands -> {CWD / 'emb_cmds.txt'}")


INSTRUCTION = """# Which cell type is this cell?

The inputs are in the JSON file `/task/inputs.json`:
- `transcriptome`: {tx}
- `gene_text`: {gt}
- `question`: the question.
- `candidates`: the allowed cell type names.

Answer the question. When you are done, write ONLY one of the `candidates`, exactly as written, to
`/logs/agent/answer.txt`, for example:

    echo "{example}" > /logs/agent/answer.txt

Then finish.
"""


def harbor(conditions=None, overwrite=False):
    from dnaharness.bm.harbor import TaskWriter
    cells_df = pd.read_parquet(CWD / "cells.parquet")
    pairs_df = pd.read_parquet(CWD / "pairs.parquet")
    by_id = cells_df.set_index("cell_id")
    cand = {at: sorted(g.canonical_label.unique()) for at, g in cells_df.groupby("atlas")}
    w = TaskWriter(FAMILY, access="eval", overwrite=overwrite, memory_mb=2048)
    want = set(conditions) if conditions else None
    specs = {"wt": ("zcw_intact", False), "shuf_counts": ("zcw_shuffle_s0", False),
             "shuf_counts_s1": ("zcw_shuffle_s1", False), "shuf_counts_s2": ("zcw_shuffle_s2", False),
             "wt_genes": ("zcw_intact", True), "shuf_counts_genes": ("zcw_shuffle_s0", True),
             "no_cw_genes": (None, True)}
    t0 = time.time()
    n = 0

    def add(cond, item_id, zcell, gcell, gold_lab, gold_b=None, extra=None):
        nonlocal n
        at = zcell.atlas if zcell is not None else gcell.atlas
        key = specs[cond][0] if cond in specs else "zcw_intact"
        inputs = {"transcriptome": None, "gene_text": None, "question": QUESTION, "candidates": cand[at]}
        payload = {}
        if zcell is not None and key:
            h = w.handle("CW", item_id, "zcw", f"{key}:{zcell.name}")
            inputs["transcriptome"] = h
            payload[h] = {"kind": "zcw", "npz": str(CWD / "emb" / f"{at}_eval.npz"), "key": key,
                          "row": int(zcell.emb_row)}
        if gcell is not None:
            inputs["gene_text"] = json.loads(gcell.genes_1000)
        gold = {"scorer": "choice", "answer": gold_lab, "options": cand[at]}
        index = {"atlas": at, "cluster": f"{at}:{(zcell if zcell is not None else gcell).donor_id}",
                 "zcw_key": key if zcell is not None else None, **(extra or {})}
        if gold_b:
            index["gold_b"] = {"scorer": "choice", "answer": gold_b, "options": cand[at]}
        instr = INSTRUCTION.format(
            tx="an opaque handle standing for the cell's transcriptome representation." if inputs["transcriptome"]
            else "null (not given).",
            gt="the cell's top-expressed genes, in descending order." if inputs["gene_text"] else "null (not given).",
            example=cand[at][0])
        w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold, instruction=instr, solution=gold_lab,
              payload=payload, index=index)
        n += 1
        if n % 5000 == 0:
            print(f"[cw-harbor] {n} tasks ({time.time() - t0:.0f}s)", flush=True)

    for cond, (key, genes) in specs.items():
        if want and cond not in want:
            continue
        for cid, c in by_id.iterrows():
            add(cond, cid, None if key is None else c, c if genes else None, c.canonical_label)
    if not want or "conf_genes" in want:
        for p in pairs_df.itertuples(index=False):
            A, B = by_id.loc[p.cell_A], by_id.loc[p.cell_B]
            for direction, (z, g) in {"Aembed_Bgenes": (A, B), "Bembed_Agenes": (B, A)}.items():
                add("conf_genes", f"{p.pair_id}:{direction}", z, g, z.canonical_label, gold_b=g.canonical_label,
                    extra={"pair_id": p.pair_id, "direction": direction, "zcw_cell": z.name, "gene_cell": g.name})
    print(json.dumps(w.close()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cells", "harbor"])
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    cells() if a.step == "cells" else harbor(a.conditions, a.overwrite)


if __name__ == "__main__":
    main()
