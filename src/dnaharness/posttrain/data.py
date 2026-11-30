"""Leave-gene-out folds over the kegg-dx cohort, and GRPO prompt sets built from the skills_cv tasks.

The cohort is the only part of KEGG where DNA can matter: the train_pool / dev / other rows have no
question group with more than one label, so the question text alone decides them. Within the cohort,
32 of 63 DNA pairs recur under several questions, so folds hold out GENES (a question-group split would
leak pairs). Default split: fold `prnp` holds out the 98 PRNP rows; fold `rest` holds out the other 67.

Prompts are rendered with the eval's own `prompts.direct_skills_prompt` from the same skills_cv
inputs.json the direct_skills eval reads, so train and eval prompts are byte-identical.

text_conflict is not trained on (see CONDITIONS). A training episode is dropped when its donor (swap_pair / text_conflict) belongs to the held-out
fold, so no held-out DNA enters training.

    python -m dnaharness.posttrain.data --out <dir>     # writes <dir>/<fold>.train.jsonl + folds.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dnaharness import config

INTERFACE = "skills_cv"
# text_conflict (a same-gene donor's DNA) is left out of training: the question names the gene but not the
# variant, so the swap is undetectable and its gold label would reward ignoring valid-looking evidence.
# It stays an eval-only diagnostic. swap_pair (another gene's DNA) is detectable from the question.
CONDITIONS = ("wt", "scramble", "no_dna", "swap_pair", "revert_ref")
FOLDS = {"prnp": lambda gene: gene == "PRNP", "rest": lambda gene: gene != "PRNP"}   # True = held out


def cohort_manifest() -> pd.DataFrame:
    m = pd.read_parquet(config.path("manifest"))
    return m[m.role == "cohort"].set_index("row_id")


def held_out_rows(fold: str, manifest: pd.DataFrame) -> set:
    return set(manifest.index[manifest.gene.map(FOLDS[fold])])


def load_episodes(dataset_root: Path) -> List[dict]:
    from dnaharness.runtime import prompts
    out = []
    for line in (dataset_root / "_meta" / "index.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["interface"] != INTERFACE or d["condition"] not in CONDITIONS:
            continue
        inputs = json.loads((dataset_root / d["dataset"] / d["task_name"] / "environment" / "inputs.json").read_text())
        text = prompts.direct_skills_prompt(inputs["question"], inputs.get("reference_sequence"),
                                            inputs.get("variant_sequence"), inputs.get("dna_skills"))
        out.append({"prompt": [{"role": "user", "content": text}], "label": d["label"], "row_id": d["row_id"],
                    "condition": d["condition"], "donor_row_id": d.get("donor_row_id"),
                    "task_name": d["task_name"]})
    return out


def build(out: Path, dataset_root: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = cohort_manifest()
    eps = load_episodes(dataset_root)
    report: Dict[str, dict] = {}
    for fold in FOLDS:
        held = held_out_rows(fold, manifest)
        train = [e for e in eps if e["row_id"] not in held and e["donor_row_id"] not in held]
        dropped = sum(1 for e in eps if e["row_id"] not in held and e["donor_row_id"] in held)
        with open(out / f"{fold}.train.jsonl", "w") as fh:
            for e in train:
                fh.write(json.dumps({**e, "gene": manifest.loc[e["row_id"], "gene"]}) + "\n")
        report[fold] = {"held_out_rows": len(held), "train_rows": len({e["row_id"] for e in train}),
                        "train_episodes": len(train), "dropped_cross_fold_donor": dropped,
                        "by_condition": dict(collections.Counter(e["condition"] for e in train)),
                        "train_genes": sorted({manifest.loc[e["row_id"], "gene"] for e in train}),
                        "held_out_row_ids": sorted(held)}
    (out / "folds.json").write_text(json.dumps(report, indent=2))
    return {f: {k: v for k, v in r.items() if k != "held_out_row_ids"} for f, r in report.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dataset-root", type=Path, default=None, help="default: <datasets>/kegg-dx")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.out, a.dataset_root or config.path("datasets") / "kegg-dx"), indent=2))


if __name__ == "__main__":
    main()
