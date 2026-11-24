"""VEP SFT data from the train pool (manifest-only; no task dirs, no eval gene / locus / exon by construction).

Selection (identical rows for every model cell, so cells differ ONLY in what the input shows):
  indel  class-balanced, <= 50 rows per gene, up to 5,000 per class
  brca1  class-balanced over all train_pool exons (all LOF rows + an equal number of FUNC/INT rows)
Cells (prompt = BioReason's canonical native format: [ref DNA][var DNA] question; target = empty think
block + "Answer: <label>", the strict binary answer the scorer accepts):
  vep-dna         chromosome-only question + both windows
  vep-nodna       chromosome-only question, no DNA          (what SFT learns from the text alone)
  vep-geom-nodna  geometry-text question, no DNA            (P1 control: DNA beyond geometry)
Writes <root>/sft_data/vep/<cell>.jsonl and <root>/sft_data/vep/_meta/sequences.jsonl (windows of the
DNA cell, for slurm/evo2_cache.sbatch with DNAH_EVO2_OUT=<train cache>).

    python -m dnaharness.sft.export_vep
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.adapters.vep.adapter import question
from dnaharness.data.vep import build as B

SEED = 20261122
PER_GENE, INDEL_PER_CLASS = 50, 5000
TARGET = "<think>\n\n</think>\n\nAnswer: {label}"
CELLS = {"vep-dna": ("chr", True), "vep-nodna": ("chr", False), "vep-geom-nodna": ("geom", False)}


def select(man: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    tp = man[man.role == "train_pool"]
    out = []
    ind = tp[tp.source == "indel"]
    ind = ind.groupby("gene", group_keys=False).apply(lambda g: g.sample(min(len(g), PER_GENE), random_state=SEED))
    n = min(INDEL_PER_CLASS, ind.label.value_counts().min())
    out += [g.sample(n, random_state=SEED) for _, g in ind.groupby("label")]
    br = tp[tp.source == "brca1"]
    n = br.label.value_counts().min()
    out += [g.sample(n, random_state=SEED) for _, g in br.groupby("label")]
    sel = pd.concat(out)
    return sel.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def export(out_dir: Path) -> dict:
    rng = np.random.default_rng(SEED)
    man, w = B.load_manifest(), B.load_windows().set_index("row_id")
    sel = select(man, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    stats = {"n": int(len(sel)), "by_source_label": {f"{s}/{l}": int(n) for (s, l), n in sel.groupby(["source", "label"]).size().items()}}
    for cell, (level, with_dna) in CELLS.items():
        with open(out_dir / f"{cell}.jsonl", "w") as fh:
            for _, r in sel.iterrows():
                rec = {"row_id": r.row_id, "source": r.source, "question": question(r, level),
                       "target": TARGET.format(label=r.label)}
                if with_dna:
                    rec["ref_sha"], rec["var_sha"] = r.ref_sha, r.var_sha
                    seqs[r.ref_sha], seqs[r.var_sha] = w.at[r.row_id, "ref_w"], w.at[r.row_id, "var_w"]
                fh.write(json.dumps(rec) + "\n")
    (out_dir / "_meta").mkdir(exist_ok=True)
    with open(out_dir / "_meta" / "sequences.jsonl", "w") as fh:
        for sha in sorted(seqs):
            fh.write(json.dumps({"sha": sha, "seq": seqs[sha]}) + "\n")
    stats["n_windows"] = len(seqs)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default: <root>/sft_data/vep")
    a = ap.parse_args(argv)
    print(json.dumps(export(Path(a.out) if a.out else config.path("root") / "sft_data" / "vep"), indent=1))


if __name__ == "__main__":
    main()
