"""D01 PerturbQA legacy importer (spec §5.3, P01/P02/I01; plan B1-B7). Small, independent CSV/JSON reader.

Original ``pert``, ``gene``, ``label`` and ``split`` values are preserved byte-for-byte in the imported table.
Direction encoding (B7): ``1 = increase``, ``0 = decrease``. Evidence: the upstream SUMMER prompt outputs
(Zenodo 14915313 ``summer_outputs/k562-dir.json``) render train pairs MRM1→RPL34 as a decrease (label 0) and
IARS2→RPS4X, MTIF2→RPL7A as increases (label 1); the >90% sign agreement with our computed Δ on train rows is
checked at G3 (failure = hard stop: the scorer could not reproduce gold).
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUBSETS = ("k562", "rpe1", "hepg2", "jurkat", "k562_set")
KINDS = ("de", "dir")
SHARD_MAX = 32
DIRECTION_ENCODING = {"1": "increase", "0": "decrease"}

# spec §5.3 inventory checks (T-D01): test pairs per subset
EXPECTED_TEST = {"de": {"k562": 23212, "rpe1": 37942, "hepg2": 25749, "jurkat": 29138, "k562_set": 5235},
                 "dir": {"k562": 3119, "rpe1": 5365, "hepg2": 3603, "jurkat": 4121, "k562_set": 2832}}
EXPECTED_SHARDS = {"de": 4467, "dir": 1496}
EXPECTED_GSE_LABELED = {"pert": 52, "gene": 25}
CONTEXT = {"k562": "K562", "rpe1": "RPE1", "hepg2": "HepG2", "jurkat": "Jurkat", "k562_set": "K562"}


class InventoryMismatch(RuntimeError):
    """T-D01 failure: a hard stop."""


@dataclass(frozen=True)
class Row:
    subset: str
    kind: str
    pert: str
    gene: str
    label: str
    split: str
    line: int  # 1-based data line in the source CSV (stable legacy row id)

    @property
    def legacy_id(self) -> str:
        return f"{self.subset}-{self.kind}:{self.line}"


def read_rows(datasets_dir: Path, subset: str, kind: str) -> list[Row]:
    raw = (datasets_dir / f"{subset}-{kind}.csv").read_bytes().decode("utf-8")
    reader = csv.reader(io.StringIO(raw, newline=""))
    header = next(reader)
    if header != ["pert", "gene", "label", "split"]:
        raise InventoryMismatch(f"{subset}-{kind}: unexpected header {header}")
    rows = []
    for i, rec in enumerate(reader, 1):
        if len(rec) != 4:
            raise InventoryMismatch(f"{subset}-{kind}:{i}: {len(rec)} fields")
        pert, gene, label, split = rec
        if label not in ("0", "1") or split not in ("train", "test"):
            raise InventoryMismatch(f"{subset}-{kind}:{i}: label={label!r} split={split!r}")
        rows.append(Row(subset, kind, pert, gene, label, split, i))
    return rows


def load_all(datasets_dir: Path) -> dict[tuple[str, str], list[Row]]:
    return {(s, k): read_rows(datasets_dir, s, k) for s in SUBSETS for k in KINDS}


def shard_plan(rows: list[Row]) -> list[dict[str, Any]]:
    """Test rows grouped by perturbation (one parent per subset/kind/pert), ≤32 queries per shard, source order."""
    by_pert: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        if r.split == "test":
            by_pert[r.pert].append(r)
    shards = []
    for pert in sorted(by_pert):
        rs = by_pert[pert]
        n = math.ceil(len(rs) / SHARD_MAX)
        for k in range(n):
            part = rs[k * SHARD_MAX:(k + 1) * SHARD_MAX]
            shards.append({"subset": rs[0].subset, "kind": rs[0].kind, "pert": pert, "shard_index": k,
                           "n_shards": n, "legacy_ids": [r.legacy_id for r in part]})
    return shards


def inventory(datasets_dir: Path) -> dict[str, Any]:
    data = load_all(datasets_dir)
    inv: dict[str, Any] = {"subsets": {}, "shards": {}, "mismatches": []}
    for (s, k), rows in data.items():
        split = Counter(r.split for r in rows)
        test_labels = Counter(r.label for r in rows if r.split == "test")
        sh = shard_plan(rows)
        inv["subsets"][f"{s}-{k}"] = {"rows": len(rows), "train": split["train"], "test": split["test"],
                                      "test_label_counts": dict(sorted(test_labels.items())),
                                      "test_perts": len({r.pert for r in rows if r.split == "test"}),
                                      "train_perts": len({r.pert for r in rows if r.split == "train"}),
                                      "shards": len(sh)}
        inv["shards"][k] = inv["shards"].get(k, 0) + len(sh)
        if split["test"] != EXPECTED_TEST[k][s]:
            inv["mismatches"].append(f"{s}-{k} test {split['test']} != {EXPECTED_TEST[k][s]}")
        dup = Counter((r.pert, r.gene, r.split) for r in rows)
        dups = sum(1 for v in dup.values() if v > 1)
        inv["subsets"][f"{s}-{k}"]["duplicate_pairs"] = dups
    for k, v in EXPECTED_SHARDS.items():
        if inv["shards"][k] != v:
            inv["mismatches"].append(f"{k} shards {inv['shards'][k]} != {v}")
    for name, want in EXPECTED_GSE_LABELED.items():
        gse = json.loads((datasets_dir / f"k562_{name}-gse.json").read_text())
        got = sum(1 for x in gse if x.get("label"))
        inv[f"gse_{name}_labeled"] = got
        inv[f"gse_{name}_total"] = len(gse)
        if got != want:
            inv["mismatches"].append(f"gse {name} labeled {got} != {want}")
    # train/test perturbation overlap per subset (B1/B2 inputs; reported, not altered)
    for s in SUBSETS:
        tr = {r.pert for r in data[(s, "de")] if r.split == "train"}
        te = {r.pert for r in data[(s, "de")] if r.split == "test"}
        inv["subsets"][f"{s}-de"]["test_perts_also_in_train"] = len(tr & te)
    k_tr = {r.pert for r in data[("k562", "de")] if r.split == "train"}
    ks_te = {r.pert for r in data[("k562_set", "de")] if r.split == "test"}
    inv["k562_set_test_perts_in_k562_train"] = len(ks_te & k_tr)  # B1: inconsistent splits across subsets
    return inv


def assert_inventory(datasets_dir: Path) -> dict[str, Any]:
    inv = inventory(datasets_dir)
    if inv["mismatches"]:
        raise InventoryMismatch("; ".join(inv["mismatches"]))
    return inv
