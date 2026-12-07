"""Split assignment for G01-G09 and G11-G13 (spec §8.1-8.2; plan C1-C7; T-L01, T-L03).

Units are measured conditions (lineage ``cond:`` nodes). Each profile adds its own grouping constraint on top of
the hard material-lineage components, which always stay together:

* ``grouped_hash`` (G01 pair, G02 target, G03 family, G06 combination): union-find over
  material components (+ target-identity components for ``target``; + frozen family components for ``family``),
  then a salted SHA-256 of a stable group key gives u ∈ [0, 1) → train (<0.70) / dev (<0.85) / test.
* ``leave_group_out`` (G04 context, G07 study, G09 modality, G11-G13): explicit manifests. Every treated unit whose
  axis value is in the held-out set is test; the rest are split train/dev by the target-grouped hash.
* ``crossed`` (G05): test = G02-test targets inside the G04 held-out context; train/dev = non-held-out targets
  outside it; the off-diagonal is ``excluded_crossed`` (never silently reused).
* ``dose_fold`` (G08): per compound, held-out dose levels are test (interpolation vs extrapolation folds).

The group key for a target-grouped profile is the smallest target ID in the group (stable when unrelated nodes
are added); otherwise the smallest unit node. Nothing here reads an outcome.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..data.lineage import LineageGraph, check_split_respects_lineage

PARTITIONS = ("train", "dev", "test")


def salted_u(salt: str, key: str) -> float:
    h = hashlib.sha256(f"{salt}\x1f{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def partition_for(u: float, fractions: dict[str, float]) -> str:
    tr, dv = fractions["train"], fractions["dev"]
    return "train" if u < tr else ("dev" if u < tr + dv else "test")


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.p[hi] = lo


@dataclass
class Unit:
    node: str
    source_id: str
    targets: tuple[str, ...]  # HGNC:#### / compound:<id> / cytokine:<name>
    modality: str
    cell_line: str | None = None
    cell_type: str | None = None
    donor: str | None = None
    study: str | None = None
    dose: str | None = None  # canonical dose label, e.g. "100nM"
    compound: str | None = None
    exposure: str = "audited_no_known_overlap"

    @property
    def order(self) -> int:
        return len(self.targets)


@dataclass
class SplitResult:
    profile: str
    assignment: dict[str, str]
    groups: dict[str, list[str]]
    group_of: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(self.assignment.values()).items()))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(sorted(self.assignment.items())).encode()).hexdigest()


def _groups(units: list[Unit], material: LineageGraph, *, harden_soft: set[str] | bool = False,
            target_identity: LineageGraph | None = None, family_of: dict[str, list[str]] | None = None,
            by_target: bool = False, by_combination: bool = False) -> tuple[dict[str, str], dict[str, list[str]],
                                                                            dict[str, str]]:
    comp = material.components(harden_soft)
    tcomp = target_identity.components() if target_identity is not None else {}
    uf = _UF()
    for u in units:
        uf.find(u.node)
        uf.union(u.node, "m|" + comp.get(u.node, u.node))
        if by_target:
            for t in u.targets:
                tc = tcomp.get(f"tgt:{t}", f"tgt:{t}")
                uf.union(u.node, "t|" + tc)
                for fam in (family_of or {}).get(t, []):
                    uf.union(u.node, "f|" + fam)
        if by_combination:
            uf.union(u.node, "c|" + "+".join(sorted(u.targets)) + "|" + u.modality)
    members: dict[str, list[str]] = defaultdict(list)
    for u in units:
        members[uf.find(u.node)].append(u.node)
    key_of: dict[str, str] = {}
    tg = {u.node: u.targets for u in units}
    for root, ns in members.items():
        ts = sorted({t for n in ns for t in tg[n]})
        key_of[root] = ts[0] if (by_target and ts) else sorted(ns)[0]
    group_of = {u.node: key_of[uf.find(u.node)] for u in units}
    groups: dict[str, list[str]] = defaultdict(list)
    for n, g in group_of.items():
        groups[g].append(n)
    return group_of, {k: sorted(v) for k, v in sorted(groups.items())}, key_of


def grouped_hash(profile: str, units: list[Unit], material: LineageGraph, *, salt: str,
                 fractions: dict[str, float], by_target: bool = False, by_combination: bool = False,
                 target_identity: LineageGraph | None = None, family_of: dict[str, list[str]] | None = None,
                 harden_soft: set[str] | bool = False, max_group_frac: float | None = None) -> SplitResult:
    group_of, groups, _ = _groups(units, material, harden_soft=harden_soft, target_identity=target_identity,
                                  family_of=family_of, by_target=by_target, by_combination=by_combination)
    n = len(units)
    excluded: list[str] = []
    if max_group_frac is not None:  # giant-component rule (C6): report and exclude, never re-balance
        excluded = [g for g, ns in groups.items() if len(ns) > max_group_frac * n]
    part = {g: ("excluded_giant_component" if g in excluded else partition_for(salted_u(salt, g), fractions))
            for g in groups}
    assignment = {node: part[g] for node, g in group_of.items()}
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    return SplitResult(profile, assignment, groups, group_of,
                       {"kind": "grouped_hash", "salt": salt, "fractions": fractions, "n_groups": len(groups),
                        "largest_groups": sizes[:5], "excluded_giant_groups": excluded,
                        "harden_soft": sorted(harden_soft) if isinstance(harden_soft, set) else harden_soft})


def leave_group_out(profile: str, units: list[Unit], material: LineageGraph, *, axis: str, held_out: Iterable[str],
                    salt: str, fractions: dict[str, float], target_identity: LineageGraph | None = None,
                    restrict_sources: Iterable[str] | None = None) -> SplitResult:
    held = set(held_out)
    src = set(restrict_sources) if restrict_sources else None
    pool = [u for u in units if src is None or u.source_id in src]
    test = [u for u in pool if getattr(u, axis) in held]
    rest = [u for u in pool if getattr(u, axis) not in held]
    tr_frac = fractions["train"] / (fractions["train"] + fractions["dev"])
    sub = grouped_hash(profile, rest, material, salt=salt, fractions={"train": tr_frac, "dev": 1 - tr_frac},
                       by_target=True, target_identity=target_identity) if rest else None
    assignment = {u.node: "test" for u in test}
    if sub:
        assignment.update({n: ("train" if p == "train" else "dev") for n, p in sub.assignment.items()})
    group_of = {u.node: f"heldout:{getattr(u, axis)}" for u in test}
    if sub:
        group_of.update(sub.group_of)
    groups: dict[str, list[str]] = defaultdict(list)
    for n_, g in group_of.items():
        groups[g].append(n_)
    return SplitResult(profile, assignment, {k: sorted(v) for k, v in sorted(groups.items())}, group_of,
                       {"kind": "leave_group_out", "holdout_axis": axis, "held_out": sorted(held), "salt": salt,
                        "restrict_sources": sorted(src) if src else None,
                        "control_access": "control_conditioned"})


def crossed(profile: str, target_split: SplitResult, context_split: SplitResult) -> SplitResult:
    assignment = {}
    for node, cp in context_split.assignment.items():
        tp = target_split.assignment.get(node)
        if tp is None:
            continue
        if cp == "test" and tp == "test":
            assignment[node] = "test"
        elif cp != "test" and tp in ("train", "dev"):
            assignment[node] = tp
        else:
            assignment[node] = "excluded_crossed"
    group_of = {n: target_split.group_of[n] for n in assignment}
    groups: dict[str, list[str]] = defaultdict(list)
    for n, g in group_of.items():
        groups[g].append(n)
    return SplitResult(profile, assignment, {k: sorted(v) for k, v in sorted(groups.items())}, group_of,
                       {"kind": "crossed", "target_profile": target_split.profile,
                        "context_profile": context_split.profile})


def dose_fold(profile: str, units: list[Unit], *, test_doses: Iterable[str], fold: str) -> SplitResult:
    td = set(test_doses)
    chem = [u for u in units if u.dose is not None]
    assignment = {u.node: ("test" if u.dose in td else "train") for u in chem}
    group_of = {u.node: f"{u.compound}|{u.dose}" for u in chem}
    groups: dict[str, list[str]] = defaultdict(list)
    for n, g in group_of.items():
        groups[g].append(n)
    return SplitResult(profile, assignment, {k: sorted(v) for k, v in sorted(groups.items())}, group_of,
                       {"kind": "dose_fold", "fold": fold, "test_doses": sorted(td)})


def combination_strata(result: SplitResult, units: list[Unit], heldout_singles: set[str]) -> dict[str, str]:
    """G06: for each scored combination, how many components are exposed as singles in training."""
    out = {}
    for u in units:
        if u.order < 2 or result.assignment.get(u.node) != "test":
            continue
        seen = sum(t not in heldout_singles for t in u.targets)
        out[u.node] = {0: "neither_seen", u.order: "all_seen"}.get(seen, "partially_seen")
    return out


def audit(result: SplitResult, material: LineageGraph, harden_soft: set[str] | bool = False) -> list[str]:
    """T-L01: every hard material component sits in exactly one partition (excluded units ignored)."""
    assign = {n: p for n, p in result.assignment.items() if p in PARTITIONS}
    return check_split_respects_lineage(assign, material, harden_soft=harden_soft)


def audit_targets(result: SplitResult, units: list[Unit], target_identity: LineageGraph | None = None) -> list[str]:
    """G02-type check: no target component appears in both a test unit and a train/dev unit."""
    tcomp = target_identity.components() if target_identity is not None else {}
    side: dict[str, set[str]] = defaultdict(set)
    for u in units:
        p = result.assignment.get(u.node)
        if p not in PARTITIONS:
            continue
        for t in u.targets:
            side[tcomp.get(f"tgt:{t}", f"tgt:{t}")].add("test" if p == "test" else "fit")
    return sorted(t for t, s in side.items() if len(s) > 1)


def coverage(result: SplitResult, units: list[Unit]) -> dict[str, Any]:
    by = {u.node: u for u in units}
    out: dict[str, Any] = {"counts": result.counts(), "by_source": {}, "by_context": {}, "exposure": {}}
    for n, p in result.assignment.items():
        u = by[n]
        out["by_source"].setdefault(u.source_id, Counter())[p] += 1
        out["by_context"].setdefault(str(u.cell_line or u.cell_type), Counter())[p] += 1
        out["exposure"].setdefault(u.exposure, Counter())[p] += 1
    for k in ("by_source", "by_context", "exposure"):
        out[k] = {a: dict(sorted(b.items())) for a, b in sorted(out[k].items())}
    return out
