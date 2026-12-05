"""Sequence-identity screen of the OOD suite's protein evaluation units (MMseqs2), for the model comparison.

    python -m dnaharness.bm.identity_screen [--threads 16]

The suite's own splits are held out by InterPro signature (family B) and by significant local alignment of the
wild types (family M), and family B excludes BioReason-Pro's post-training accessions exactly. This screen adds
what those do not: homology at a fixed identity, against (a) the suite's own training units and (b) every
sequence in BioReason-Pro's released SFT and RL training sets (wanglab/bioreason-pro-{sft,rl}-reasoning-data).

Queries: every protein unit of the fixed comparison sample (family B: each protein_a / protein_b; family M:
each assay's wild type). Hit: MMseqs2 easy-search, sensitivity 7.5, E < 1e-3, >= 30% identity over >= 80%
coverage of BOTH sequences (cov-mode 0). A unit is identity-clean against a target set when it has no hit.

Output: results/bm/ood_suite/identity_screen.csv (one row per unit: best identity to each target set).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from dnaharness.bm.models import ood_prompt as O
from dnaharness.config import REPO_ROOT

MMSEQS = Path(os.environ.get("MMSEQS", O.ROOT / "tools" / "mmseqs_dl" / "mmseqs" / "bin" / "mmseqs"))
OUT = REPO_ROOT / "results" / "bm" / "ood_suite" / "identity_screen.csv"
RC_SPLITS = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested", "rulecomp-relational",
             "rulecomp-leafatoms"]
MC_SPLITS = ["mutcomp-singles", "mutcomp-k2", "mutcomp-deep"]
BRP_TRAIN = O.ROOT / "bm" / "goprot-oodfam" / "raw"
MIN_ID, MIN_COV, EVALUE, SENS = 0.30, 0.80, 1e-3, 7.5


def _sample_rows(ds: str, keys):
    names = {n for c in O.sample_conditions(ds) for n in O.sample_names(ds, c)}
    with open(O.ROOT / "datasets" / f"bm-{ds}" / "_meta" / "index.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["task_name"] in names:
                yield {k: r.get(k) for k in keys}


def _index_values(ds: str, keys):
    out = set()
    with open(O.ROOT / "datasets" / f"bm-{ds}" / "_meta" / "index.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            out.update(r.get(k) for k in keys if r.get(k))
    return out


def queries():
    pool = {}
    with open(O.ROOT / "bm" / "rulecomp" / "pool.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            pool[r["accession"]] = r["sequence"]
    q = {}
    for ds in RC_SPLITS:
        for r in _sample_rows(ds, ["protein_a", "protein_b"]):
            for acc in (r["protein_a"], r["protein_b"]):
                if acc:
                    q[f"rulecomp|{acc}"] = pool[acc]
    ref = pd.read_csv(O.ROOT / "bm" / "mutcomp" / "raw" / "ref" / "DMS_substitutions.csv").set_index("DMS_id")
    for ds in MC_SPLITS:
        for r in _sample_rows(ds, ["DMS_id"]):
            q[f"mutcomp|{r['DMS_id']}"] = ref.loc[r["DMS_id"], "target_seq"]
    train = {}
    for ds in ("rulecomp-train-atoms", "rulecomp-train-flat"):
        for acc in _index_values(ds, ["protein_a", "protein_b"]):
            train[f"rc_train|{acc}"] = pool[acc]
    split = json.load(open(O.ROOT / "bm" / "mutcomp" / "v1" / "split.json"))
    for d in split["train_assays"]:
        train[f"mc_train|{d}"] = ref.loc[d, "target_seq"]
    brp = {}
    for f in sorted(glob.glob(str(BRP_TRAIN / "hf_sft_reasoning" / "*.parquet"))
                    + glob.glob(str(BRP_TRAIN / "hf_rl_reasoning" / "*.parquet"))):
        df = pd.read_parquet(f, columns=["protein_id", "sequence"])
        for pid, s in zip(df.protein_id, df.sequence):
            if isinstance(s, str) and s:
                brp[f"brp|{pid}"] = s
    return q, train, brp


def _fasta(path: Path, seqs: dict):
    with open(path, "w") as fh:
        for k, s in seqs.items():
            fh.write(f">{k}\n{s}\n")


def search(q: dict, t: dict, work: Path, threads: int) -> pd.DataFrame:
    _fasta(work / "q.fa", q)
    _fasta(work / "t.fa", t)
    m8 = work / "hits.m8"
    subprocess.run([str(MMSEQS), "easy-search", str(work / "q.fa"), str(work / "t.fa"), str(m8), str(work / "tmp"),
                    "-s", str(SENS), "-e", str(EVALUE), "--min-seq-id", str(MIN_ID), "-c", str(MIN_COV),
                    "--cov-mode", "0", "--threads", str(threads), "--max-seqs", "1000",
                    "--format-output", "query,target,fident,alnlen,qcov,tcov,evalue"], check=True,
                   stdout=subprocess.DEVNULL)
    cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue"]
    return pd.read_csv(m8, sep="\t", names=cols) if m8.stat().st_size else pd.DataFrame(columns=cols)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args(argv)
    q, train, brp = queries()
    print(f"[identity] {len(q)} query units; {len(train)} suite-train units; {len(brp)} BioReason-Pro train sequences")
    rows = {k: {"unit": k.split("|", 1)[1], "set": k.split("|", 1)[0], "length": len(s)} for k, s in q.items()}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        for name, target in (("suite_train", train), ("brp_train", brp)):
            work = Path(tmp) / name
            work.mkdir()
            h = search(q, target, work, a.threads)
            # family-M wild types are compared with family-M training wild types only, family B with family B
            if name == "suite_train":
                pref = {"rulecomp": "rc_train|", "mutcomp": "mc_train|"}
                h = h[[t.startswith(pref[qq.split("|")[0]]) for qq, t in zip(h["query"], h["target"])]]
            best = h.sort_values("fident", ascending=False).drop_duplicates("query").set_index("query")
            for k in rows:
                hit = k in best.index
                rows[k][f"{name}_hit"] = hit
                rows[k][f"{name}_best_id"] = float(best.loc[k, "fident"]) if hit else None
                rows[k][f"{name}_best_target"] = best.loc[k, "target"].split("|", 1)[1] if hit else None
                rows[k][f"{name}_n_hits"] = int((h["query"] == k).sum())
            print(f"[identity] vs {name}: {sum(r[f'{name}_hit'] for r in rows.values())} of {len(rows)} units have a "
                  f">= {MIN_ID:.0%} id / {MIN_COV:.0%} cov hit")
    df = pd.DataFrame(rows.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.groupby("set")[["suite_train_hit", "brp_train_hit"]].mean().to_string())
    for s, g in df.groupby("set"):
        b = g.brp_train_best_id.dropna()
        print(f"[identity] {s}: BRP-train hits at >=50% id {int((b >= 0.5).sum())}, >=90% id {int((b >= 0.9).sum())}, "
              f"identical {int((b >= 0.999).sum())} (of {len(g)})")
    print(f"[identity] -> {OUT}")


if __name__ == "__main__":
    main()
