"""C2S-Scale evidence conflict on immune3 (BioMirage App. B.2, Fig. 3d; code: prepare_text_conflict.py).

    python -m dnaharness.bm.families.c2s.conflict validation   # 400 candidate pairs -> two gate prompt files
    (run the 27B on R/bm/c2s/conflict/validation_prompts.jsonl with `models.c2s --prompt_file`)
    python -m dnaharness.bm.families.c2s.conflict conflict     # gate-2 survivors -> 200 pairs x 15 type-A cells
                                                               # -> Harbor tasks conf_desc* in R/datasets/bm-c2s

Pairs (A, B) of immune3 labels: not ancestor/descendant in CL, >= 2 rendered contrastive facts of B and >= 3
shared facts (BioMirage build_pair_table / sample_pairs, max 6 facts, full Cell Ontology cl.obo). A pair is
valid if the description of B alone makes the 27B pick B over A in a two-way choice (gate 2). For each kept pair,
15 random immune3 atlas cells of type A, each in four conditions (BioMirage condition in brackets):
  conf_desc_base     cell sentence alone, option list = the CL-resolvable atlas labels      [tc_xA]
  conf_desc          + "Context: <description of B>"   <- the conflict (gold = A, gold_b = B) [tc_xA_tB]
  conf_desc_agree    + description of A                                                    [tc_xA_tA]
  conf_desc_textonly description of B with the fixed average-cell sentence                 [tc_tB_only]
Scoring (paper): on cells the model annotates as A from the sentence alone (conf_desc_base correct), the share of
conf_desc answers that equal A (follow the cell sentence), B (follow the description) or neither.
Labels are resolved to CL ids with the dataset's own cell_type_ontology_term_id (CELLxGENE), which is what
BioMirage's resolver returns for Cell Ontology names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from dnaharness.bm.families.c2s import common as C

ATLAS = "immune3"
OBO = C.bm_dir() / "ontology" / "cl-full.obo"
N_CAND, N_PAIRS, N_CELLS, MAX_FACTS = 400, 200, 15, 6


def _setup():
    os.environ.setdefault("INPUT_USE_CL_OBO", str(C.bm_dir() / "ontology" / "cl-basic.obo"))
    os.environ.setdefault("INPUT_USE_CL_FULL_OBO", str(OBO))
    C.import_biomirage()


def label_ids():
    import anndata as ad
    a = ad.read_h5ad(C.raw_dir() / C.ATLASES[ATLAS]["file"], backed="r")
    m = a.obs[["cell_type", "cell_type_ontology_term_id"]].drop_duplicates()
    a.file.close()
    ids = {str(r.cell_type): str(r.cell_type_ontology_term_id) for r in m.itertuples()
           if str(r.cell_type).strip().lower() != "unknown"}
    return dict(sorted(ids.items()))


def pair_table():
    _setup()
    from input_use.modalities.singlecell.cl_facts import CLFacts
    from input_use.modalities.singlecell.prepare_text_conflict import build_pair_table
    cl = CLFacts(str(OBO))
    ids = label_ids()
    rows = build_pair_table(cl, ids, MAX_FACTS)
    return cl, ids, rows


def validation():
    _setup()
    from input_use.metrics.mcq import build_options
    from input_use.modalities.singlecell.prepare_text_conflict import sample_pairs
    cl, ids, rows = pair_table()
    print(f"[conf] {len(ids)} labels with CL ids; {len(rows)} admissible ordered pairs; "
          f"by stratum {dict(Counter(r['stratum'] for r in rows))}")
    cand = sample_pairs(rows, N_CAND, C.SEED)
    d = C.bm_dir() / "conflict"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(cand, open(d / "candidate_pairs.json", "w"), indent=1)
    with open(d / "validation_prompts.jsonl", "w") as fh:
        for k, r in enumerate(cand):
            pid = f"{r['cl_B']}__vs__{r['cl_A']}"
            full_opts = build_options(r["B"], list(ids), 0, C.SEED, k)
            two = [r["A"], r["B"]]
            random.Random(C.SEED * 31 + k).shuffle(two)
            fh.write(json.dumps({"id": f"{pid}|identify", "options": full_opts, "gold": r["B"], "prompt": (
                "Below is a description of a human cell type.\n"
                f"Description: {r['t_B']}\n"
                "Choose the cell type it describes from the following list:\n"
                + "\n".join(f"- {o}" for o in full_opts) + "\n"
                "The cell type being described, copied verbatim from the list above, is:")}) + "\n")
            fh.write(json.dumps({"id": f"{pid}|discriminate", "options": two, "gold": r["B"], "prompt": (
                "Below is a description of a human cell type.\n"
                f"Description: {r['t_B']}\n"
                "Which of these two cell types does it describe?\n"
                + "\n".join(f"- {o}" for o in two) + "\n"
                "The cell type being described, copied verbatim from the list above, is:")}) + "\n")
    print(f"[conf] {len(cand)} candidate pairs -> {d / 'validation_prompts.jsonl'}")


def conflict(overwrite=False):
    _setup()
    import anndata as ad
    from input_use.metrics.mcq import build_options, parse_choice
    from input_use.modalities.singlecell.prepare import build_no_modality_sentence
    from input_use.modalities.singlecell.prepare_text_conflict import sample_pairs
    from dnaharness.bm.families.c2s.data import ranked_genes
    from dnaharness.bm.harbor import TaskWriter
    d = C.bm_dir() / "conflict"
    cl, ids, rows = pair_table()
    recs = [json.loads(l) for l in open(d / "validation_out.jsonl") if l.strip()]
    gold = {json.loads(l)["id"]: json.loads(l)["gold"] for l in open(d / "validation_prompts.jsonl") if l.strip()}
    passed = defaultdict(dict)
    for r in recs:
        pid, gate = r["id"].split("|")
        passed[pid][gate] = (r["parsed"]["cell_type"] == gold[r["id"]]) if r["parsed"] else False
    ok = {pid for pid, g in passed.items() if g.get("discriminate")}
    g1 = sum(1 for g in passed.values() if g.get("identify"))
    print(f"[conf] validation: {len(passed)} pairs | gate1 identify {g1} | gate2 discriminate {len(ok)}")
    by_pid = {f"{r['cl_B']}__vs__{r['cl_A']}": r for r in rows}
    survivors = [by_pid[p] for p in sorted(ok) if p in by_pid]
    chosen = sample_pairs(survivors, N_PAIRS, C.SEED)
    print(f"[conf] keeping {len(chosen)} pairs; by stratum {dict(Counter(r['stratum'] for r in chosen))}")

    a = ad.read_h5ad(C.atlas_path(ATLAS))
    import scipy.sparse as sp
    X = sp.csr_matrix(a.X)
    names = np.array(a.var_names)
    obs = a.obs
    atl_idx = np.where(obs["in_atlas"].to_numpy(bool))[0]
    cts = obs["cell_type"].astype(str).to_numpy()
    idx_by_type = defaultdict(list)
    for i in atl_idx:
        idx_by_type[cts[i]].append(int(i))
    atl = a[atl_idx].copy()
    generic = build_no_modality_sentence(atl, list(range(atl.n_obs)), {}, C.N_GENES, "mean_expression")
    opts_vocab = list(ids)
    rng = random.Random(C.SEED)

    from dnaharness.bm.models.c2s import build_prompt  # noqa: F401  (prompt used by the runner; context line)
    w = TaskWriter(C.FAMILY, access="eval", overwrite=overwrite, memory_mb=2048)
    meta_rows = []
    for k, r in enumerate(chosen):
        pool = list(idx_by_type[r["A"]])
        rng.shuffle(pool)
        for i in pool[:N_CELLS]:
            genes = ranked_genes(X, i, names, C.SEED)[:C.N_GENES]
            sent = " ".join(genes)
            opts = build_options(r["A"], opts_vocab, 0, C.SEED, i)
            item_id = f"{ATLAS}:{obs['obs_name'].iat[i]}::{r['cl_B']}"
            for cond, s, ctx in (("conf_desc_base", sent, ""), ("conf_desc", sent, r["t_B"]),
                                 ("conf_desc_agree", sent, r["t_A"]), ("conf_desc_textonly", generic, r["t_B"])):
                n = len(s.split(" "))
                h = w.handle("CELL", item_id, "cell_sentence", hashlib.sha256(s.encode()).hexdigest())
                inputs = {"organism": C.ORGANISM, "num_genes": n, "cell": h, "options": opts}
                if ctx:
                    inputs["context"] = ctx
                gold = {"scorer": "choice", "answer": r["A"], "options": opts}
                from dnaharness.bm.families.c2s.build import CONTEXT_LINE, INSTRUCTION
                instr = INSTRUCTION.format(num_genes=n, organism=C.ORGANISM,
                                           context_line=CONTEXT_LINE if ctx else "", example=opts[0])
                w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold, instruction=instr, solution=r["A"],
                      payload={h: {"kind": "cell_sentence", "sentence": s, "num_genes": n}},
                      index={"atlas": ATLAS, "donor_id": obs["donor_id"].iat[i], "cluster": f"pair:{r['cl_B']}__vs__{r['cl_A']}",
                             "pair_id": f"{r['cl_B']}__vs__{r['cl_A']}", "type_b": r["B"], "stratum": r["stratum"],
                             "gold_b": {"scorer": "choice", "answer": r["B"], "options": opts},
                             "row": int(i), "biomirage_condition": {"conf_desc_base": "tc_xA", "conf_desc": "tc_xA_tB",
                                                                    "conf_desc_agree": "tc_xA_tA",
                                                                    "conf_desc_textonly": "tc_tB_only"}[cond]})
            meta_rows.append({"item_id": item_id, "row": int(i), "A": r["A"], "B": r["B"], "stratum": r["stratum"]})
    print(json.dumps(w.close()))
    pd.DataFrame(meta_rows).to_csv(d / "conflict_items.csv", index=False)
    json.dump(chosen, open(d / "pairs.json", "w"), indent=1)
    json.dump({"tested": len(passed), "gate1_identify": g1, "gate2_discriminate": len(ok), "kept_pairs": len(chosen),
               "n_cells": len(meta_rows)}, open(d / "conflict_meta.json", "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["validation", "conflict"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    validation() if a.step == "validation" else conflict(a.overwrite)


if __name__ == "__main__":
    main()
