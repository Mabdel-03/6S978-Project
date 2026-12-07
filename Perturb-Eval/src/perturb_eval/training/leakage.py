"""Train-only / leakage machine check for the adapted C2S data (DR-024). Any violation is a HARD STOP.

Checks (each returns a list of violations; ``check_selection`` concatenates them):

L1  every training arm is ``train`` and every early-stopping arm is ``dev`` in the profile's assignment
    (``baselines.support.SupportPolicy``: purpose ``fit`` for train, ``select`` for dev);
L2  no training or early-stopping arm is a test node of the profile;
L3  no training or early-stopping arm has a target whose target-identity component (readthrough constituents) is a
    held-out test target component; for G00 also no upper-case symbol equal to an unresolved PerturbQA test symbol;
L4  no training or early-stopping arm shares a hardened material-lineage component (derived PerturbQA rows,
    essential<->GWPS near replicates) with a held-out node;
L5  training and early-stopping arms are target-disjoint (early stopping is not fitted on);
L6  (after reading) every treated row that was read lies inside a selected arm's row range, no read row lies inside
    any held-out condition's construct rows, and control reads are control-construct rows of the arm's context.
"""

from __future__ import annotations

import datetime as _dt
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from ..baselines.support import ProhibitedSupport, SupportPolicy
from .select import ArmRef, Selection


class LeakageHardStop(RuntimeError):
    """A training or early-stopping input touches a held-out arm or target."""


def _policy_violations(sel: Selection, arms: Iterable[ArmRef], purpose: str, want: str) -> list[str]:
    pol = SupportPolicy(sel.profile, sel.assignment)
    out = []
    nodes = sorted({a.node for a in arms})
    try:
        pol.check(nodes, purpose, f"adapted-C2S {want}")
    except ProhibitedSupport as e:
        out.append(f"L1 {e}")
    for n in nodes:
        if sel.assignment.get(n) != want:
            out.append(f"L1 {n} is {sel.assignment.get(n, 'unassigned')!r}, expected {want!r}")
    return out


def check_selection(sel: Selection, dev_used: list[ArmRef], tcomp: Callable[[str], str],
                    mcomp: dict[str, str]) -> list[str]:
    v: list[str] = []
    v += _policy_violations(sel, sel.train, "fit", "train")
    v += _policy_violations(sel, dev_used, "select", "dev")
    held_m = {mcomp.get(n, n) for n in sel.test_lineage_nodes | sel.test_nodes}
    for role, arms in (("train", sel.train), ("dev", dev_used)):
        for a in arms:
            if a.node in sel.test_nodes:
                v.append(f"L2 {role} arm {a.node} is a {sel.profile} test node")
            for t in a.targets:
                if tcomp(t) in sel.test_target_components:
                    v.append(f"L3 {role} arm {a.node} target {t} is in held-out target component {tcomp(t)}")
            if sel.test_symbols and a.target_symbol_src.upper() in sel.test_symbols:
                v.append(f"L3 {role} arm {a.node} symbol {a.target_symbol_src} is an unresolved held-out symbol")
            if mcomp.get(a.node, a.node) in held_m:
                v.append(f"L4 {role} arm {a.node} shares material-lineage component {mcomp.get(a.node, a.node)} "
                         f"with a held-out node")
    tr = {tcomp(t) for a in sel.train for t in a.targets}
    for a in dev_used:
        bad = [t for t in a.targets if tcomp(t) in tr]
        if bad:
            v.append(f"L5 dev arm {a.node} target(s) {bad} also train")
    return v


class ReadLedger:
    """Row ranges read from the canonical stores, recorded at read time (store key, kind, start, stop)."""

    def __init__(self) -> None:
        self.reads: list[tuple[str, str, str, int, int]] = []  # (sid, stem, kind, start, stop)

    def add(self, sid: str, stem: str, kind: str, rows) -> None:
        import numpy as np

        r = np.asarray(rows, dtype=np.int64)
        if not r.size:
            return
        r = np.unique(r)
        # compress to contiguous runs
        cut = np.flatnonzero(np.diff(r) != 1) + 1
        for seg in np.split(r, cut):
            self.reads.append((sid, stem, kind, int(seg[0]), int(seg[-1]) + 1))

    def add_range(self, sid: str, stem: str, kind: str, start: int, stop: int) -> None:
        if stop > start:
            self.reads.append((sid, stem, kind, int(start), int(stop)))

    def merge(self, other: "ReadLedger") -> None:
        self.reads.extend(other.reads)

    def to_list(self) -> list[list[Any]]:
        return [list(x) for x in sorted(set(self.reads))]


def _overlaps(a0: int, a1: int, ranges: list[tuple[int, int]]) -> bool:
    return any(a0 < b1 and b0 < a1 for b0, b1 in ranges)


def _union(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merged half-open intervals: a read run may span adjacent constructs (e.g. two neighbouring control guides)."""
    out: list[list[int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _inside(a0: int, a1: int, merged: list[tuple[int, int]]) -> bool:
    return any(b0 <= a0 and a1 <= b1 for b0, b1 in merged)


def check_reads(ledger: ReadLedger, sel: Selection, used: list[ArmRef],
                control_rows: dict[tuple[str, str, str], list[tuple[int, int]]]) -> list[str]:
    """L6. ``control_rows``: (sid, stem, context_key) -> control-construct row ranges of that context."""
    v = []
    allowed: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for a in used:
        allowed[(a.source_id, a.stem)].append((a.start, a.stop))
    held: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for n in sel.test_nodes | (sel.test_lineage_nodes & set(sel.arms_by_node)):
        for a in sel.arms_by_node.get(n, []):
            held[(a.source_id, a.stem)].append((a.start, a.stop))
    ctrl_by_store: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for (sid, stem, _ctx), rs in control_rows.items():
        ctrl_by_store[(sid, stem)] += rs
    allowed_u = {k: _union(r) for k, r in allowed.items()}
    ctrl_u = {k: _union(r) for k, r in ctrl_by_store.items()}
    for sid, stem, kind, s, e in ledger.reads:
        if _overlaps(s, e, held[(sid, stem)]):
            v.append(f"L6 read {kind} rows {sid}/{stem}[{s}:{e}] overlap a held-out condition")
        if kind == "treated":
            if not _inside(s, e, allowed_u.get((sid, stem), [])):
                v.append(f"L6 treated rows {sid}/{stem}[{s}:{e}] outside every selected arm")
        elif kind == "control":
            if not _inside(s, e, ctrl_u.get((sid, stem), [])):
                v.append(f"L6 control rows {sid}/{stem}[{s}:{e}] outside the context's control constructs")
        else:
            v.append(f"L6 unknown read kind {kind}")
    return v


def write_incident(repo_root: Path, profile: str, violations: list[str], context: dict[str, Any]) -> Path:
    """HARD STOP record under Perturb-Eval/docs/decisions/ (plan 'Hard stops')."""
    day = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    p = Path(repo_root) / "docs" / "decisions" / f"INCIDENT-{day}-adapted-c2s.md"
    head = "" if p.exists() else (f"# INCIDENT {day} — adapted C2S leakage check (HARD STOP)\n\n"
                                  "Status: open · Decision: DR-024 · Dependent work (adapted-C2S training) halted.\n")
    body = [f"\n## Profile {profile} — {len(violations)} violation(s) "
            f"({_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')})\n",
            "```json", json.dumps(context, indent=1, sort_keys=True, default=str), "```", ""]
    body += [f"- {x}" for x in violations[:200]]
    if len(violations) > 200:
        body.append(f"- ... and {len(violations) - 200} more")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(head + "\n".join(body) + "\n")
    return p
