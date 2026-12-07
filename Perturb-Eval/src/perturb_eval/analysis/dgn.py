"""Diagnostic analyses that need no new tasks (DR-040).

DGN03 ``measured_context_swap``: P03 rows of one system and draw are paired when the SAME target (gold cluster =
target HGNC id) and the SAME readout gene were measured in BOTH contexts of a declared context pair (HepG2<->Jurkat,
K562-essential<->RPE1). Each side is a complete episode in its own context (own matched control, panel, gold; profile
systems regenerate every context-dependent input), so no input is mixed across contexts. Questions answered:

* joint accuracy: both contexts correct;
* context sensitivity where it is warranted: P(predictions differ | measured labels differ);
* arbitrary sensitivity: P(predictions differ | measured labels agree) — high values mean the system changes its
  answer with context whether or not biology does;
* failures (no label) count as "different from gold" and are reported separately, never dropped.

Uncertainty is a cluster bootstrap over targets (a target contributes all its readout pairs together).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from .aggregate import BOOT_B, BOOT_SEED, QRow

# declared context pairs (DR-040): the cell_line component of the P03 context_key
CONTEXT_PAIRS: tuple[tuple[str, str], ...] = (("HepG2", "Jurkat"), ("K562", "RPE1"))
K562_SCREEN = "essential"  # the K562 side of K562<->RPE1 is the essential screen (GWPS is a near-replicate, C2)


def _ctx(r: QRow) -> tuple[str, str] | None:
    ck = str(r.strata.get("context_key") or "")
    kv = dict(x.split("=", 1) for x in ck.split("|") if "=" in x)
    cl = kv.get("cell_line")
    if cl == "K562" and kv.get("screen") != K562_SCREEN:
        return None
    for a, b in CONTEXT_PAIRS:
        if cl in (a, b):
            return f"{a}<->{b}", cl
    return None


def context_swap_pairs(rows: Iterable[QRow]) -> list[tuple[QRow, QRow, str]]:
    """(row in context A, row in context B, pair name) for one system/draw/view; A is the first-named context."""
    by: dict[tuple, dict[str, QRow]] = defaultdict(dict)
    for r in rows:
        if r.family != "P03" or not r.eligible or r.gold is None:
            continue
        c = _ctx(r)
        if c is None:
            continue
        pair, cl = c
        key = (r.system, r.draw, r.view, pair, r.cluster, r.readout)
        if cl in by[key]:
            raise ValueError(f"duplicate context row for {key} in {cl}")
        by[key][cl] = r
    out = []
    for key, d in sorted(by.items()):
        a, b = key[3].split("<->")
        if a in d and b in d:
            out.append((d[a], d[b], key[3]))
    return out


def _stats(pairs: list[tuple[QRow, QRow, str]]) -> dict[str, float | int | None]:
    n = len(pairs)
    if not n:
        return {"n_pairs": 0}
    gd = [p for p in pairs if p[0].gold != p[1].gold]
    gs = [p for p in pairs if p[0].gold == p[1].gold]

    def diff(p):
        return p[0].label is None or p[1].label is None or p[0].label != p[1].label

    joint = sum(1 for a, b, _ in pairs if a.label == a.gold and b.label == b.gold)
    return {"n_pairs": n, "n_gold_differs": len(gd), "n_gold_agrees": len(gs),
            "joint_accuracy": joint / n,
            "sensitivity_when_gold_differs": (sum(map(diff, gd)) / len(gd)) if gd else None,
            "change_rate_when_gold_agrees": (sum(map(diff, gs)) / len(gs)) if gs else None,
            "correct_change_rate": (sum(1 for a, b, _ in gd if a.label == a.gold and b.label == b.gold) / len(gd))
            if gd else None,
            "n_failed_side": sum(1 for a, b, _ in pairs if a.label is None or b.label is None)}


def dgn03(rows: Iterable[QRow], b: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, Any]:
    """DGN03 per (system, draw, context pair), with target-cluster bootstrap 95% intervals."""
    pairs = context_swap_pairs(rows)
    groups: dict[tuple, list] = defaultdict(list)
    for p in pairs:
        groups[(p[0].system, p[0].draw, p[2])].append(p)
    out: dict[str, Any] = {}
    for (sysid, draw, pair), ps in sorted(groups.items()):
        est = _stats(ps)
        by_t: dict[str, list] = defaultdict(list)
        for p in ps:
            by_t[p[0].cluster].append(p)
        targets = sorted(by_t)
        rng = np.random.default_rng(seed)
        boots: dict[str, list[float]] = defaultdict(list)
        for _ in range(b):
            samp = [p for i in rng.integers(0, len(targets), len(targets)) for p in by_t[targets[i]]]
            s = _stats(samp)
            for k in ("joint_accuracy", "sensitivity_when_gold_differs", "change_rate_when_gold_agrees"):
                if s.get(k) is not None:
                    boots[k].append(float(s[k]))
        ci = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in boots.items() if v}
        out[f"{sysid}|{draw}|{pair}"] = {**est, "n_targets": len(targets), "ci95": ci}
    return out
