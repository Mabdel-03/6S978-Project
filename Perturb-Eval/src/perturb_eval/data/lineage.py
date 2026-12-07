"""Lineage graph (spec §6.1 step 4, §8; plan C1-C3; T-L01).

Nodes are *material-level* identities, e.g. ``D02:K562:crispri:HGNC:1234`` (a measured condition in one
source file), ``D01:k562:pert:AAMP`` (a derived QA perturbation), ``D07:row:<id>`` (a derived reference row).
Hard edges (same material, reprocessed copy, derived QA row, readthrough constituent, alias collapse) merge
nodes into one split group: they can never sit on different sides of a split. Soft edges (near-replicate
screens, e.g. K562 essential ↔ K562 GWPS) are recorded and reported, and a split profile may elect to treat
them as hard (``harden_soft``).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class Edge:
    a: str
    b: str
    kind: str  # hard | soft
    reason: str


@dataclass
class LineageGraph:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    def add(self, node: str, **attrs: Any) -> str:
        self.nodes.setdefault(node, {}).update(attrs)
        return node

    def link(self, a: str, b: str, kind: str, reason: str) -> None:
        if kind not in ("hard", "soft"):
            raise ValueError(kind)
        for n in (a, b):
            self.nodes.setdefault(n, {})
        self.edges.append(Edge(a, b, kind, reason))

    def components(self, harden_soft: bool | frozenset[str] | set[str] = False) -> dict[str, str]:
        """node -> component id (lexicographically smallest member: deterministic).

        ``harden_soft`` is False (hard edges only), True (every soft edge too) or a set of soft-edge reasons to
        harden (e.g. ``{"near_replicate_screen"}``)."""
        parent = {n: n for n in self.nodes}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e in self.edges:
            if e.kind == "hard" or harden_soft is True or (
                    not isinstance(harden_soft, bool) and e.reason in harden_soft):
                ra, rb = find(e.a), find(e.b)
                if ra != rb:
                    lo, hi = sorted((ra, rb))
                    parent[hi] = lo
        return {n: find(n) for n in self.nodes}

    def groups(self, harden_soft: bool | frozenset[str] | set[str] = False) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for n, c in self.components(harden_soft).items():
            out[c].append(n)
        return {k: sorted(v) for k, v in sorted(out.items())}

    def soft_links(self) -> list[Edge]:
        return [e for e in self.edges if e.kind == "soft"]

    def digest(self) -> str:
        body = {"nodes": sorted(self.nodes), "edges": sorted((e.a, e.b, e.kind, e.reason) for e in self.edges)}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def check_split_respects_lineage(assign: dict[str, str], graph: LineageGraph,
                                 harden_soft: bool | frozenset[str] | set[str] = False,
                                 nodes: Iterable[str] | None = None) -> list[str]:
    """T-L01: every hard component must map to exactly one partition. Returns violations."""
    comp = graph.components(harden_soft)
    seen: dict[str, set[str]] = defaultdict(set)
    for n in (nodes or assign):
        if n in assign and n in comp:
            seen[comp[n]].add(assign[n])
    return sorted(f"{c}: {sorted(p)}" for c, p in seen.items() if len(p) > 1)
