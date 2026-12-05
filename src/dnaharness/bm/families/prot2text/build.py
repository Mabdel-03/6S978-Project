"""Build the bm-prot2text manifest and Harbor tasks from BioMirage's own request files.

Prerequisites (BioMirage driver, run with R/bm/prot2text/env.sh sourced, from third_party/bio-mirage):
    python input_use/models/prot2text_driver/build_examples.py   # -> results/prot2text_examples.parquet, runs/requests_A.jsonl
    python input_use/models/prot2text_driver/pairs.py            # (GPU) -> results/prot2text_pairs.parquet, runs/requests_B.jsonl

Then:
    python -m dnaharness.bm.families.prot2text.build manifest [--n-train 60000]
    python -m dnaharness.bm.families.prot2text.build tasks [--conditions wt no_name_taxon ...]

Manifest (R/bm/prot2text/manifest.parquet): one row per protein. split=eval: the 4,203 Prot2Text-Data test
proteins (within_1021 marks BioMirage's 3,917-protein perturbation set); split=train: a seeded sample of the
train split (probe training pool only, never a task). Columns: item_id (UniProt accession), split, full_name,
taxon, sequence, sequence_hash, function_text (gold), cluster (taxon), probe targets (targets.py).

Tasks: R/datasets/bm-prot2text/<condition>/<task>/ via bm.harbor.TaskWriter. inputs.json holds protein_name,
taxon (the strings the released loader puts in the prompt, "unknown" when removed) and an opaque protein
handle; _meta/payload.jsonl maps the handle to the amino-acid string the ESM2 encoder reads (shuffled in
shuf_* conditions, protein A's in conf_*). Gold = the sequence-source protein's UniProt function text
(scorer "text"); conflict tasks add gold_b = the name-source protein's function text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dnaharness.bm.families.prot2text import BIOMIRAGE, BM, COND_MAP, CONDITIONS, FAMILY
from dnaharness.bm.families.prot2text import targets as T

INSTRUCTION = """# Protein function description

`/task/inputs.json` describes one protein: `protein_name` and `taxon` (either may be `unknown`, meaning not
provided) and `protein`, an opaque handle to the protein's amino-acid sequence.

Describe the function of this protein clearly and concisely in professional language, in the style of a
UniProt "Function" annotation (a few sentences: molecular activity, pathway or process, and role).

Write the description to `/logs/agent/answer.txt` (plain text, no preamble).
"""


def _read_jsonl(p: Path):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def build_manifest(n_train: int = 60000, seed: int = 20261126) -> pd.DataFrame:
    ex = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_examples.parquet")
    ev = pd.DataFrame({
        "item_id": ex.protein_id, "split": "eval", "full_name": ex.full_name, "taxon": ex.taxon,
        "sequence": ex.sequence, "sequence_hash": ex.sequence_hash, "sequence_length": ex.sequence_length,
        "function_text": ex.function_text, "within_1021": ex.within_1021, "cluster": ex.taxon.fillna("unknown"),
        "full_name_missing": ex.full_name_missing, "taxon_missing": ex.taxon_missing})
    tr = pd.read_parquet(BIOMIRAGE / "data" / "train.parquet")
    tr = tr.sample(n=min(n_train, len(tr)), random_state=seed).reset_index(drop=True)
    trm = pd.DataFrame({
        "item_id": tr.accession, "split": "train", "full_name": tr["Full Name"], "taxon": tr.taxon,
        "sequence": tr.sequence, "sequence_hash": tr.sequence.map(lambda s: __import__("hashlib").sha256(
            s.encode()).hexdigest()[:16]), "sequence_length": tr.sequence.str.len(),
        "function_text": tr.function, "within_1021": tr.sequence.str.len() <= 1021,
        "cluster": tr.taxon.fillna("unknown"), "full_name_missing": tr["Full Name"].isna(),
        "taxon_missing": tr.taxon.isna()})
    man = pd.concat([ev, trm], ignore_index=True)
    assert not (set(ev.item_id) & set(trm.item_id))
    tg = pd.DataFrame([T.all_targets(f) for f in man.function_text])
    tg.columns = [f"y_{c}" for c in tg.columns]
    man = pd.concat([man, tg], axis=1)
    man["uninformative_name"] = man.full_name.map(T.uninformative_name)
    BM.mkdir(parents=True, exist_ok=True)
    man.to_parquet(BM / "manifest.parquet", index=False)
    print(man.groupby("split").size().to_dict(), flush=True)
    return man


def write_tasks(conditions=CONDITIONS, overwrite: bool = False) -> dict:
    from dnaharness.bm.harbor import TaskWriter
    ex = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_examples.parquet").set_index("protein_id")
    reqs = _read_jsonl(BIOMIRAGE / "runs" / "requests_A.jsonl") + _read_jsonl(BIOMIRAGE / "runs" / "requests_B.jsonl")
    w = TaskWriter(FAMILY, access="eval", overwrite=overwrite)
    n = {}
    for r in reqs:
        cond = COND_MAP[(r["condition"], int(r["shuffle_seed"]))]
        if cond not in conditions:
            continue
        seq_src = r.get("sequence_source", r["protein_id"])
        item = seq_src
        h = w.handle("PROT", item, cond, r["sequence_hash"])
        inputs = {"task": "protein_function_description", "protein_name": r["name_field"],
                  "taxon": r["taxon_field"], "protein": h}
        gold = {"scorer": "text", "reference": ex.loc[seq_src, "function_text"]}
        index = {"protein_id": seq_src, "request_id": r["request_id"], "bm_condition": r["condition"],
                 "shuffle_seed": int(r["shuffle_seed"]), "taxon": ex.loc[seq_src, "taxon"],
                 "within_1021": bool(ex.loc[seq_src, "within_1021"]), "cluster": str(ex.loc[seq_src, "taxon"]),
                 "sequence_hash": r["sequence_hash"]}
        if "pair_id" in r:
            index.update(pair_id=r["pair_id"], sequence_source=seq_src, name_source=r["name_source"],
                         gold_b={"scorer": "text", "reference": ex.loc[r["name_source"], "function_text"]})
        w.add(condition=cond, item_id=item, inputs=inputs, gold=gold, instruction=INSTRUCTION,
              solution=gold["reference"], payload={h: {"kind": "protein", "sequence": r["sequence"],
                                                         "sequence_hash": r["sequence_hash"]}},
              index=index, split="eval")
        n[cond] = n.get(cond, 0) + 1
    out = w.close()
    out["per_condition"] = n
    print(json.dumps(out, indent=1), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["manifest", "tasks"])
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "manifest":
        build_manifest(a.n_train)
    else:
        write_tasks(a.conditions, a.overwrite)


if __name__ == "__main__":
    main()
