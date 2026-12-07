"""Build bookkeeping: curated build directories, decision log, schema versions (spec 5.4) and the provenance DAG
used by the visibility closure (spec 9.3).

A provenance node:  node_id, source_assay, source_split, source_record_ids, operation, parent_node_ids,
value_type, visibility_class, producer_revision, fit_data_hash, inference_inputs_hash.
`closure_violations(visible, hidden)` walks parents back to raw counts: a visible node may not descend from a
hidden primitive except through the declared narrow exceptions (shared plasmid counts, assay-wide library
offsets; spec 7.6 / 9.3).
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from dnaharness import config

from .contracts import Decision, canonical_json, sha256_json

SCHEMA_VERSIONS = {
    "input": "regmech.input.v1", "answer": "regmech.answer.v1", "answer_min": "regmech.answer_min.v1",
    "gold": "regmech.gold.v1", "score": "regmech.score.v1", "trial": "regmech.trial.v1",
    "expected_trial": "regmech.expected_trial.v1", "release": "regmech.release.v1",
    "source_audit": "regmech.source_audit.v1", "measurement": "regmech.measurement.v1",
}

# Declared visibility exceptions (spec 7.6): shared plasmid counts and assay-wide library totals.
NUISANCE_EXCEPTIONS = {"plasmid_counts", "library_totals"}


def regmech_root() -> Path:
    return Path(config.path("root")) / "bm" / "regmech"


def curated_dir(build_id: str) -> Path:
    return regmech_root() / "curated" / build_id


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj) -> str:
    """Write canonical-ish pretty JSON; return the canonical sha256 of obj."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    return sha256_json(json.loads(json.dumps(obj, default=str)))


# ----------------------------------------------------------------------------------------- decision log

def decision_log_path() -> Path:
    return regmech_root() / "decision_log.jsonl"


def record_decision(decision_id: str, requirement_id: str, previous_value, new_value, rationale: str,
                    evidence: str, touches_labels_or_splits: bool = False, requires_new_release: bool = False,
                    path: Optional[Path] = None) -> dict:
    """Append (idempotently by decision_id + new_value) to decision_log.jsonl."""
    p = path or decision_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = Decision(decision_id=decision_id, requirement_id=requirement_id, previous_value=previous_value,
                   new_value=new_value, rationale=rationale, evidence=evidence,
                   touches_labels_or_splits=touches_labels_or_splits, requires_new_release=requires_new_release,
                   recorded_at_utc=now_utc()).to_dict()
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                old = json.loads(line)
                if old["decision_id"] == decision_id and canonical_json(old["new_value"]) == canonical_json(new_value):
                    return old
    with open(p, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def read_decisions(path: Optional[Path] = None) -> List[dict]:
    p = path or decision_log_path()
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ----------------------------------------------------------------------------------------- provenance DAG

@dataclass
class Node:
    node_id: str
    operation: str
    parents: List[str] = field(default_factory=list)
    visibility_class: str = "private"          # private | visible | hidden_primitive | nuisance
    source_assay: str = "kim2021_mpra"
    source_record_ids: List[str] = field(default_factory=list)
    value_type: str = "float"
    producer_revision: str = "regmech_v1"
    fit_data_hash: Optional[str] = None
    inference_inputs_hash: Optional[str] = None


class Provenance:
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}

    def add(self, node: Node) -> Node:
        if node.node_id in self.nodes:
            raise ValueError(f"duplicate provenance node {node.node_id}")
        for p in node.parents:
            if p not in self.nodes:
                raise ValueError(f"node {node.node_id}: unknown parent {p}")
        self.nodes[node.node_id] = node
        return node

    def ancestors(self, node_id: str) -> Set[str]:
        out: Set[str] = set()
        stack = list(self.nodes[node_id].parents)
        while stack:
            n = stack.pop()
            if n in out:
                continue
            out.add(n)
            stack.extend(self.nodes[n].parents)
        return out

    def closure_violations(self, visible: Iterable[str], hidden: Iterable[str]) -> List[str]:
        hidden = set(hidden)
        bad = []
        for v in visible:
            anc = self.ancestors(v) | {v}
            hit = {a for a in anc & hidden}
            if hit:
                bad.append(f"{v} <- {sorted(hit)}")
        return bad


def measurement_provenance(construct_ids: Dict[str, str], days: Iterable[int], reps: Iterable[int]) -> Provenance:
    """Raw counts -> per-replicate log ratios -> day means, for one family. The plasmid counts and the library
    totals are declared nuisance nodes shared by every construct/day."""
    pv = Provenance()
    pv.add(Node("library_totals", "sum_all_rows", visibility_class="nuisance"))
    reps = list(reps)
    for state, cid in construct_ids.items():
        pv.add(Node(f"D:{state}", "sum_K_s_plasmid", visibility_class="nuisance", source_record_ids=[cid]))
        for t in days:
            rep_nodes = []
            for r in reps:
                pv.add(Node(f"R:{state}:d{t}:b{r}", "sum_K_s_rna", source_record_ids=[cid]))
                n = f"y:{state}:d{t}:b{r}"
                pv.add(Node(n, "log2_ratio", parents=[f"R:{state}:d{t}:b{r}", f"D:{state}", "library_totals"]))
                rep_nodes.append(n)
            pv.add(Node(f"y:{state}:d{t}", "mean_r", parents=rep_nodes))
    return pv
