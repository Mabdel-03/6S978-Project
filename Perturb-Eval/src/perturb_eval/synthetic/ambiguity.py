"""S03 ambiguity and experimental discrimination (spec §7 S03): finite families of linear SCMs + exact oracles.

A *family* is a known linear DAG (``LinearSCM``) in which a few constants are replaced by public unknown symbols
(``Slot``): an edge coefficient (an option of 0 means the edge is absent: structural ambiguity) or a node intercept.
Each symbol takes exactly one of its listed options, so the hypothesis family is the finite product of the options.
Observations (baseline and/or earlier interventions, measured exactly on a subset of variables) select the
*compatible* models.

Oracle (``identify``): enumerate every assignment, keep those reproducing every observation exactly, and compute the
target effect ``Y(do(X=v)) - Y(baseline)`` in each compatible model (two independent S01 oracles must agree). The
target is *identifiable* iff it takes one value across ALL compatible models; its permissible range is
``[min, max]`` over them. A model can be unidentified while the target is identified (e.g. an unknown intercept never
changes a linear effect), and the generator deliberately produces such cases.

Discrimination (``is_decisive``): a candidate experiment = one do() plus one exactly measured variable. It is
*decisive* for a set of models iff every pair of models with different target effects yields different measurements,
i.e. whatever the result, the target becomes identified. Non-decisive candidates are wrong answers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .scm import LinearSCM, effect_symbolic, solve_numeric

Assignment = tuple[Fraction, ...]
Do = tuple[tuple[str, Fraction], ...]


@dataclass(frozen=True)
class Slot:
    symbol: str
    kind: str  # "edge" | "intercept"
    target: tuple[str, ...]  # (parent, child) for an edge, (node,) for an intercept
    options: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if self.kind not in ("edge", "intercept"):
            raise ValueError(self.kind)
        if len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise ValueError("a slot needs >= 2 distinct options")

    def to_json(self) -> dict:
        return {"symbol": self.symbol, "kind": self.kind, "target": list(self.target),
                "options": [str(o) for o in self.options]}


@dataclass(frozen=True)
class Observation:
    do: Do  # empty = baseline (no intervention)
    measured: tuple[tuple[str, Fraction], ...]

    def to_json(self) -> dict:
        return {"do": [[n, str(v)] for n, v in self.do], "measured": [[n, str(v)] for n, v in self.measured]}


@dataclass(frozen=True)
class Experiment:
    do: Do
    measure: str

    def to_json(self) -> dict:
        return {"do": [[n, str(v)] for n, v in self.do], "measure": self.measure}


@dataclass(frozen=True)
class AmbiguousLinearFamily:
    base: LinearSCM  # every slot edge is present in base.edges; its coefficient there is ignored
    slots: tuple[Slot, ...]

    def __post_init__(self) -> None:
        for s in self.slots:
            if s.kind == "edge" and s.target not in self.base.edges:
                raise ValueError(f"edge slot {s.symbol} must name an edge of the base graph")
            if s.kind == "intercept" and s.target[0] not in self.base.nodes:
                raise ValueError(f"intercept slot {s.symbol} names an unknown node")

    def assignments(self) -> list[Assignment]:
        return list(itertools.product(*(s.options for s in self.slots)))

    def model(self, a: Assignment) -> LinearSCM:
        edges = dict(self.base.edges)
        inter = dict(self.base.intercepts)
        for s, v in zip(self.slots, a):
            if s.kind == "edge":
                if v == 0:
                    edges.pop((s.target[0], s.target[1]))  # coefficient 0 = edge absent
                else:
                    edges[(s.target[0], s.target[1])] = Fraction(v)
            else:
                inter[s.target[0]] = Fraction(v)
        return LinearSCM(nodes=self.base.nodes, intercepts=inter, edges=edges)

    def to_json(self) -> dict:
        return {"slots": [s.to_json() for s in self.slots]}


def target_effect(scm: LinearSCM, do: Do, readout: str) -> Fraction:
    """Exact effect with the two independent S01 oracles (they must agree)."""
    d = dict(do)
    num = solve_numeric(scm, d)[readout] - solve_numeric(scm)[readout]
    sym = effect_symbolic(scm, d, readout)
    if num != sym:
        raise AssertionError(f"S01 oracles disagree: {num} vs {sym}")
    return num


def reproduces(scm: LinearSCM, obs: Observation) -> bool:
    val = solve_numeric(scm, dict(obs.do))
    return all(val[n] == v for n, v in obs.measured)


def compatible(family: AmbiguousLinearFamily, observations: Iterable[Observation]) -> list[Assignment]:
    obs = list(observations)
    return [a for a in family.assignments() if all(reproduces(family.model(a), o) for o in obs)]


@dataclass(frozen=True)
class Identification:
    compatible: tuple[Assignment, ...]
    effects: dict[Assignment, Fraction]  # target effect per compatible model
    identifiable: bool
    low: Fraction
    high: Fraction


def identify(family: AmbiguousLinearFamily, observations: Iterable[Observation], target_do: Do,
             readout: str) -> Identification:
    comp = compatible(family, observations)
    if not comp:
        raise ValueError("observations are inconsistent with every model in the family")
    eff = {a: target_effect(family.model(a), target_do, readout) for a in comp}
    vals = set(eff.values())
    return Identification(tuple(comp), eff, len(vals) == 1, min(vals), max(vals))


def measurement(family: AmbiguousLinearFamily, a: Assignment, exp: Experiment) -> Fraction:
    return solve_numeric(family.model(a), dict(exp.do))[exp.measure]


def is_decisive(family: AmbiguousLinearFamily, assignments: Iterable[Assignment], exp: Experiment, target_do: Do,
                readout: str, effects: dict[Assignment, Fraction] | None = None) -> bool:
    """True iff the experiment's exact measurement separates every pair of models with different target effects.

    ``effects`` optionally caches the target effect per assignment (it must come from ``target_effect``).
    """
    seen: dict[Fraction, Fraction] = {}  # measurement -> target effect
    for a in assignments:
        m = measurement(family, a, exp)
        t = effects[a] if effects is not None else target_effect(family.model(a), target_do, readout)
        if seen.setdefault(m, t) != t:
            return False
    return True
