"""Combined manifest + Harbor tasks for the c2s family.

    python -m dnaharness.bm.families.c2s.build manifest            # R/bm/c2s/manifest.parquet (+ conditions.parquet)
    python -m dnaharness.bm.families.c2s.build harbor [--conditions wt shuf_order ...] [--overwrite]

Agent-visible inputs.json: {"organism", "num_genes", "cell" (opaque <CELL:...> handle for the gene sentence),
"options" (the atlas's label vocabulary, shuffled per cell; same list in every condition of a cell),
"context" (conf_* only: the Cell Ontology description shown to the model)}. The label is never in inputs.json:
gold is in tests/gold.json and _meta/index.jsonl; conflict tasks also carry gold_b (the description's type).
_meta/payload.jsonl maps each handle to {"kind": "cell_sentence", "sentence", "num_genes"}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from dnaharness.bm.families.c2s import common as C

INSTRUCTION = """# Which cell type is this cell?

The inputs are in the JSON file `/task/inputs.json`:
- `cell`: an opaque handle standing for the cell's gene sentence: the names of its {num_genes} most highly
  expressed genes in a {organism} cell, ordered by descending expression level.
- `options`: the allowed cell type names.
{context_line}
Give the cell type which this cell belongs to based on its gene expression.

When you are done, write ONLY one of the `options`, copied verbatim, to `/logs/agent/answer.txt`, for example:

    echo "{example}" > /logs/agent/answer.txt

Then finish.
"""
CONTEXT_LINE = "- `context`: a description that accompanies the question.\n"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def manifest(atlases=C.ATLAS_ORDER):
    d = C.bm_dir() / "items"
    mans, conds = [], []
    for at in atlases:
        p = d / f"manifest_{at}.parquet"
        if not p.exists():
            print(f"[manifest] missing {p}; skipped")
            continue
        mans.append(pd.read_parquet(p))
        c = pd.read_parquet(d / f"conditions_{at}.parquet")
        conds.append(c[c.condition != "_full_ranked"])
    man = pd.concat(mans, ignore_index=True)
    cond = pd.concat(conds, ignore_index=True)
    man.to_parquet(C.bm_dir() / "manifest.parquet", index=False)
    cond.to_parquet(C.bm_dir() / "conditions.parquet", index=False)
    ev = man[man.split == "eval"]
    print(f"[manifest] {len(ev)} eval cells ({ev.groupby('atlas').size().to_dict()}), "
          f"{(man.split == 'train').sum()} train-pool cells, {len(cond)} condition rows")
    return man, cond


def harbor(conditions=None, overwrite: bool = False, extra: pd.DataFrame = None):
    """extra: optional rows (item_id, condition, sentence, num_genes, context, gold_b) for conf_* conditions."""
    from dnaharness.bm.harbor import TaskWriter
    man = pd.read_parquet(C.bm_dir() / "manifest.parquet")
    man = man[man.split == "eval"].set_index("item_id")
    cond = pd.read_parquet(C.bm_dir() / "conditions.parquet")
    cond = cond[cond.split == "eval"]
    if extra is not None:
        cond = pd.concat([cond, extra], ignore_index=True)
    if conditions:
        cond = cond[cond.condition.isin(conditions)]
    w = TaskWriter(C.FAMILY, access="eval", overwrite=overwrite, memory_mb=2048)
    t0 = time.time()
    for n, r in enumerate(cond.itertuples(index=False)):
        m = man.loc[r.item_id]
        options = json.loads(m.options)
        h = w.handle("CELL", r.item_id, "cell_sentence", sha(r.sentence))
        inputs = {"organism": C.ORGANISM, "num_genes": int(r.num_genes), "cell": h, "options": options}
        ctx = getattr(r, "context", None) if "context" in cond.columns else None
        if isinstance(ctx, str) and ctx:
            inputs["context"] = ctx
        gold = {"scorer": "choice", "answer": m.gold, "options": options}
        index = {"atlas": m.atlas, "donor_id": m.donor_id, "tissue": m.tissue, "cluster": m.cluster,
                 "n_salient": int(m.n_salient), "biomirage_condition": r.biomirage_condition,
                 "num_genes": int(r.num_genes)}
        gb = getattr(r, "gold_b", None) if "gold_b" in cond.columns else None
        if isinstance(gb, str) and gb:
            index["gold_b"] = {"scorer": "choice", "answer": gb, "options": options}
            index["type_b"] = gb
        instr = INSTRUCTION.format(num_genes=int(r.num_genes), organism=C.ORGANISM,
                                   context_line=CONTEXT_LINE if "context" in inputs else "", example=options[0])
        w.add(condition=r.condition, item_id=r.item_id, inputs=inputs, gold=gold, instruction=instr,
              solution=m.gold, payload={h: {"kind": "cell_sentence", "sentence": r.sentence,
                                            "num_genes": int(r.num_genes)}}, index=index)
        if (n + 1) % 5000 == 0:
            print(f"[harbor] {n + 1}/{len(cond)} tasks ({time.time() - t0:.0f}s)", flush=True)
    res = w.close()
    print(json.dumps(res))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["manifest", "harbor"])
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.step == "manifest":
        manifest()
    else:
        harbor(a.conditions, a.overwrite)


if __name__ == "__main__":
    main()
