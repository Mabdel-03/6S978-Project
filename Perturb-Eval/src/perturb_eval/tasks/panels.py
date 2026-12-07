"""Outcome-blind K=48 readout panels per parent episode (plan "Task families" common rules; spec §8.4).

A panel is chosen from three pools, 16 genes each, by salted-hash rank keyed on (salt, parent_id, gene):

1. **training-responsive**: genes frequently responsive among the profile's TRAINING conditions in the same
   context (fraction of train arms with |Δ̂|/s.e. > 3, top ``responsive_top`` genes). If the context has no
   training arms (e.g. G04 held-out context), responsiveness is pooled over training arms of other contexts.
2. **knowledge-proximal**: pinned Reactome leaf-pathway / HGNC leaf-group neighbours of the target.
3. **expression-stratified random**: eligible genes stratified into control-mean deciles, round-robin.

Every pool is restricted to genes eligible by CONTROL expression only (m0 ≥ 0.10, detection ≥ 10%); the target
and its readthrough constituents are excluded (self-effect is reported separately). Shortfalls in pool 1 or 2
are filled from pool 3 and recorded. The function never receives the parent's own outcome: its signature has
no outcome argument, and the responsiveness table is built from training arms only (asserted by the caller).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

K_PER_POOL = 16


def hrank(salt: str, parent_id: str, gene: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}\x1f{parent_id}\x1f{gene}".encode()).digest()[:8], "big")


@dataclass
class PanelContext:
    """Per (profile, context) outcome-blind inputs."""

    genes: list[str]  # universe HGNC IDs (column order)
    eligible: np.ndarray  # bool, by control expression
    m0: np.ndarray  # control means (for strata)
    responsive_rank: list[str]  # eligible genes ordered by training responsiveness (most first)
    responsive_source: str  # "same_context_train" | "pooled_other_context_train"
    n_train_arms: int


@dataclass
class Panel:
    parent_id: str
    genes: list[str]
    pools: dict[str, list[str]]
    shortfall: dict[str, int] = field(default_factory=dict)

    def indices(self, pos: dict[str, int]) -> list[int]:
        return [pos[g] for g in self.genes]


def responsiveness(t_abs_train: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """Fraction of training arms with |Δ̂|/s.e. above threshold, per gene (rows = train arms)."""
    if t_abs_train.shape[0] == 0:
        return np.zeros(t_abs_train.shape[1])
    return (t_abs_train > threshold).mean(axis=0)


def select_panel(parent_id: str, target_ids: Iterable[str], ctx: PanelContext, neighbours: set[str], salt: str,
                 *, responsive_top: int = 500, k: int = K_PER_POOL, exclude: Iterable[str] = ()) -> Panel:
    excl = set(target_ids) | set(exclude)
    elig = [g for g, e in zip(ctx.genes, ctx.eligible) if e and g not in excl]
    elig_set = set(elig)
    rank = lambda pool: sorted(pool, key=lambda g: hrank(salt, parent_id, g))  # noqa: E731
    chosen: list[str] = []
    pools: dict[str, list[str]] = {}
    short: dict[str, int] = {}
    resp_pool = [g for g in ctx.responsive_rank[:responsive_top] if g in elig_set]
    pools["training_responsive"] = rank(resp_pool)[:k]
    chosen += pools["training_responsive"]
    kn = [g for g in neighbours if g in elig_set and g not in chosen]
    pools["knowledge_proximal"] = rank(kn)[:k]
    chosen += pools["knowledge_proximal"]
    # expression strata over all eligible genes (deciles of control mean)
    m0 = {g: v for g, v in zip(ctx.genes, ctx.m0)}
    rest = [g for g in elig if g not in chosen]
    if rest:
        qs = np.quantile([m0[g] for g in rest], np.linspace(0, 1, 11))
        strata: dict[int, list[str]] = {}
        for g in rest:
            s = int(min(9, np.searchsorted(qs, m0[g], side="right") - 1))
            strata.setdefault(s, []).append(g)
        strata = {s: rank(v) for s, v in sorted(strata.items())}
    need = 3 * k - len(chosen)
    for name, want in (("training_responsive", k), ("knowledge_proximal", k)):
        if len(pools[name]) < want:
            short[name] = want - len(pools[name])
    picked: list[str] = []
    while rest and len(picked) < need:
        progressed = False
        for s in sorted(strata):
            if strata[s] and len(picked) < need:
                picked.append(strata[s].pop(0))
                progressed = True
        if not progressed:
            break
    pools["expression_stratified"] = picked
    genes = chosen + picked
    if len(genes) < 3 * k:
        short["total"] = 3 * k - len(genes)
    return Panel(parent_id, genes, pools, short)
