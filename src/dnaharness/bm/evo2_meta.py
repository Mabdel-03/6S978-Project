"""Build the `sequences.jsonl` that `serving.evo2_cache` consumes, from generated bm task payloads.

    PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.evo2_meta bm-regcomp-atoms-pick
    PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.evo2_meta --all-dna --out <dir>

WHY THIS EXISTS
---------------
`serving.evo2_cache` reads `<meta-dir>/sequences.jsonl` (sha256 -> sequence) and encodes whatever is
not already cached. The DNA adapters (`adapters/kegg_dx`, `adapters/vep`) write that file themselves,
but the bm OOD-suite datasets never did: `R/bm/ood_suite/evo2_meta/sequences.jsonl` holds 3,418
sequences and was produced ad hoc on 2026-11-28, with nothing in the repo able to regenerate or
extend it.

The cost of that gap was a silent no-op. `fe-bptdna-pick` failed with "Evo2 embedding missing from
cache", a cache job was pointed at `datasets/bm-regcomp-atoms-pick/_meta` -- which holds
`index.jsonl` and `payload.jsonl` but no `sequences.jsonl` -- and it reported
"0 sequences to encode" and exited COMPLETED in 36 seconds. A missing input read as "nothing to do",
so the job looked like a success and the split stayed blocked. Hence this module, and hence it
refuses rather than writes an empty file.

A bm task payload row carries `kind: "dna"` and the raw `sequence`, so extraction needs no model and
no adapter. Sequences are deduplicated by sha256, which is also the cache's filename, so the same
element appearing in many items is encoded once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from dnaharness.bm.models.ood_prompt import ROOT

# The two Evo2 caches `bm/models/bioposttrain_dna_ood.py` can read; a sequence must be present in
# whichever one the arm being run uses, so coverage is reported for both.
CACHES = {"blocked": ROOT / "evo2_cache", "official": ROOT / "evo2_cache_te"}
DEFAULT_OUT = ROOT / "bm" / "ood_suite" / "evo2_meta"


def dataset_payload(name: str) -> Path:
    return ROOT / "datasets" / name / "_meta" / "payload.jsonl"


def dna_sequences(names: Sequence[str]) -> Dict[str, str]:
    """{sha256: sequence} over every `kind == "dna"` payload row of the named datasets."""
    out: Dict[str, str] = {}
    for name in names:
        p = dataset_payload(name)
        if not p.exists():
            raise FileNotFoundError(f"{p} does not exist; generate the tasks first")
        n = 0
        with open(p) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("kind") != "dna":
                    continue
                seq = r.get("sequence") or r.get("element")
                if not seq:
                    continue
                out[hashlib.sha256(seq.encode()).hexdigest()] = seq
                n += 1
        print(f"[evo2-meta] {name:<34} {n:>7,} dna rows")
    return out


def coverage(shas: Iterable[str]) -> Dict[str, Dict[str, int]]:
    shas = list(shas)
    rep = {}
    for mode, d in CACHES.items():
        have = sum(1 for s in shas if (d / f"{s}.pt").exists())
        rep[mode] = {"have": have, "missing": len(shas) - have, "dir": str(d)}
    return rep


def write(seqs: Dict[str, str], out: Path = DEFAULT_OUT, merge: bool = True) -> Path:
    """Write `sequences.jsonl`, merging with any existing one by default.

    Merging matters: the existing store is the input every earlier Evo2 cache run was built from, and
    replacing it with only a new split's sequences would make a later re-run of the cache job look
    like it had nothing to do for every other split.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sequences.jsonl"
    merged: Dict[str, str] = {}
    if merge and path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                merged[r["sha"]] = r["seq"]
        print(f"[evo2-meta] merging with {len(merged):,} already in {path}")
    before = len(merged)
    merged.update(seqs)
    if not merged:
        raise ValueError(f"refusing to write an empty {path}: the cache job would report "
                         f"'0 sequences to encode' and exit successfully without caching anything")
    with open(path, "w") as fh:
        for sha, seq in sorted(merged.items()):
            fh.write(json.dumps({"sha": sha, "seq": seq}) + "\n")
    print(f"[evo2-meta] -> {path}  ({len(merged):,} sequences, {len(merged) - before:,} new)")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="bm dataset names under <root>/datasets")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-merge", action="store_true",
                    help="replace the existing sequences.jsonl instead of merging into it")
    ap.add_argument("--dry-run", action="store_true", help="report coverage, write nothing")
    a = ap.parse_args(argv)
    if not a.datasets:
        ap.error("name at least one dataset")
    seqs = dna_sequences(a.datasets)
    print(f"[evo2-meta] {len(seqs):,} distinct sequences")
    for mode, rep in coverage(seqs).items():
        print(f"[evo2-meta] cache {mode:<9} have {rep['have']:>6,}  missing {rep['missing']:>6,}"
              f"  ({rep['dir']})")
    if a.dry_run:
        return 0
    write(seqs, a.out, merge=not a.no_merge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
