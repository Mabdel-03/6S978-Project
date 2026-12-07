"""S02 Boolean / bounded deterministic circuits (spec §7 S02) with two independent exact oracles.

Semantics (stated verbatim to the model by ``S02_SEMANTICS`` in ``generate.py``):

* Boolean variables take 0 (OFF) or 1 (ON); *level* variables take an integer in ``LEVELS`` = 0..3 and are always
  inputs (roots). A level is the bounded "intervention strength" axis: ``GE`` gates read it through a threshold.
* Gates: ``CONST`` (Boolean input, ``param`` = baseline state), ``LEVEL`` (level input, ``param`` = baseline level),
  ``ID`` (copy), ``NOT`` (repression), ``AND``, ``OR`` (redundant parents), ``KOFN`` (activation threshold: 1 iff at
  least ``param`` parents are 1), ``ANDNOT`` (activator AND NOT repressor; parent order = (activator, repressor)),
  ``GE`` (1 iff the level parent is >= ``param``).
* ``do(X = v)`` deletes X's rule and holds X at v; a multi-target do holds every target at the same v.
* Graphs are DAGs only (feedback needs a separately specified dynamical system; spec §7 S02), so every intervention
  has exactly one settled state.

Oracle A (``BooleanSCM.evaluate``) evaluates rules in topological order with do() replacement. Oracle B
(``brute_force_state``) never uses the order: it enumerates every joint assignment over the variable domains and keeps
the assignments satisfying every post-intervention rule as a fixed-point constraint. Acyclicity implies exactly one
survivor; the test suite checks A == B on every generated query.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Mapping

LEVELS = (0, 1, 2, 3)
BOOL = (0, 1)
GATE_KINDS = ("CONST", "LEVEL", "ID", "NOT", "AND", "OR", "KOFN", "ANDNOT", "GE")
ROOT_KINDS = ("CONST", "LEVEL")
# composition colour classes: an ID/NOT relay is one composition primitive whose sign is an instance parameter
COMPOSITION_CLASS = {"CONST": "in", "LEVEL": "level", "ID": "relay", "NOT": "relay", "AND": "and", "OR": "or",
                     "KOFN": "kofn", "ANDNOT": "andnot", "GE": "ge"}


@dataclass(frozen=True)
class Gate:
    kind: str
    parents: tuple[str, ...] = ()
    param: int = 0  # CONST/LEVEL: baseline value; KOFN: k; GE: threshold; otherwise unused (0)

    def __post_init__(self) -> None:
        if self.kind not in GATE_KINDS:
            raise ValueError(f"unknown gate {self.kind}")
        arity = {"CONST": (0, 0), "LEVEL": (0, 0), "ID": (1, 1), "NOT": (1, 1), "ANDNOT": (2, 2), "GE": (1, 1),
                 "AND": (2, 8), "OR": (2, 8), "KOFN": (2, 8)}[self.kind]
        if not arity[0] <= len(self.parents) <= arity[1] or len(set(self.parents)) != len(self.parents):
            raise ValueError(f"{self.kind} has invalid parents {self.parents}")
        if self.kind == "CONST" and self.param not in BOOL:
            raise ValueError("CONST state must be 0/1")
        if self.kind == "LEVEL" and self.param not in LEVELS:
            raise ValueError("LEVEL must be in 0..3")
        if self.kind == "KOFN" and not 1 <= self.param <= len(self.parents):
            raise ValueError("KOFN k out of range")
        if self.kind == "GE" and not 1 <= self.param <= max(LEVELS):
            raise ValueError("GE threshold out of range")

    @property
    def domain(self) -> tuple[int, ...]:
        return LEVELS if self.kind == "LEVEL" else BOOL

    def apply(self, val: Mapping[str, int]) -> int:
        k, p = self.kind, self.parents
        if k in ROOT_KINDS:
            return self.param
        if k == "ID":
            return val[p[0]]
        if k == "NOT":
            return 1 - val[p[0]]
        if k == "AND":
            return int(all(val[x] == 1 for x in p))
        if k == "OR":
            return int(any(val[x] == 1 for x in p))
        if k == "KOFN":
            return int(sum(val[x] for x in p) >= self.param)
        if k == "ANDNOT":
            return int(val[p[0]] == 1 and val[p[1]] == 0)
        if k == "GE":
            return int(val[p[0]] >= self.param)
        raise AssertionError(k)  # pragma: no cover

    def text(self, node: str) -> str:
        """Public rule text (one stipulated_rule per node). Commutative parent lists are sorted by name."""
        k, p = self.kind, self.parents
        if k == "CONST":
            return f"{node} = {self.param} (Boolean input; constant at baseline)."
        if k == "LEVEL":
            return f"{node} = level {self.param} (level input with levels 0 to 3; constant at baseline)."
        if k == "ID":
            return f"{node} = {p[0]}."
        if k == "NOT":
            return f"{node} = NOT {p[0]}."
        if k in ("AND", "OR"):
            return f"{node} = " + f" {k} ".join(sorted(p)) + "."
        if k == "KOFN":
            return f"{node} = AT_LEAST_{self.param}_OF({', '.join(sorted(p))})."
        if k == "ANDNOT":
            return f"{node} = {p[0]} AND NOT {p[1]}."
        if k == "GE":
            return f"{node} = 1 if {p[0]} >= {self.param}, else 0."
        raise AssertionError(k)  # pragma: no cover

    def to_json(self) -> dict:
        return {"kind": self.kind, "parents": list(self.parents), "param": self.param}


@dataclass(frozen=True)
class BooleanSCM:
    nodes: tuple[str, ...]  # topological order (private; presentation order is shuffled separately)
    gates: dict[str, Gate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for n in self.nodes:
            g = self.gates[n]
            for p in g.parents:
                if p not in seen:
                    raise ValueError(f"{n} reads {p} before it is defined: nodes must be topologically ordered")
                if (g.kind == "GE") != (self.gates[p].kind == "LEVEL"):
                    raise ValueError(f"{n}: only GE gates read level variables, and GE reads only levels")
            seen.add(n)
        if set(self.gates) != set(self.nodes):
            raise ValueError("gates/nodes mismatch")

    def edges(self) -> list[tuple[str, str]]:
        return [(p, n) for n in self.nodes for p in self.gates[n].parents]

    def domain(self, node: str) -> tuple[int, ...]:
        return self.gates[node].domain

    def check_do(self, do: Mapping[str, int]) -> None:
        for n, v in do.items():
            if v not in self.domain(n):
                raise ValueError(f"do({n}={v}) outside the domain {self.domain(n)}")

    def evaluate(self, do: Mapping[str, int] | None = None) -> dict[str, int]:
        """Oracle A: evaluate rules in topological order; do() replaces a node's rule by its constant."""
        do = dict(do or {})
        self.check_do(do)
        val: dict[str, int] = {}
        for n in self.nodes:
            val[n] = do[n] if n in do else self.gates[n].apply(val)
        return val

    def with_gate(self, node: str, gate: Gate) -> "BooleanSCM":
        return replace(self, gates={**self.gates, node: gate})

    def ancestors(self, node: str) -> set[str]:
        out: set[str] = set()
        stack = [node]
        while stack:
            for p in self.gates[stack.pop()].parents:
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out

    def to_json(self) -> dict:
        return {"nodes": list(self.nodes), "gates": {n: self.gates[n].to_json() for n in self.nodes}}

    @classmethod
    def from_json(cls, obj: dict) -> "BooleanSCM":
        return cls(nodes=tuple(obj["nodes"]),
                   gates={n: Gate(g["kind"], tuple(g["parents"]), int(g["param"])) for n, g in obj["gates"].items()})


def brute_force_state(scm: BooleanSCM, do: Mapping[str, int] | None = None) -> dict[str, int]:
    """Oracle B: exhaustive constraint satisfaction over all joint assignments (order-free). Exactly one survivor."""
    do = dict(do or {})
    scm.check_do(do)
    names = sorted(scm.nodes)
    domains = [(do[n],) if n in do else scm.domain(n) for n in names]
    sols = []
    for combo in itertools.product(*domains):
        val = dict(zip(names, combo))
        if all(n in do or scm.gates[n].apply(val) == val[n] for n in names):
            sols.append(val)
            if len(sols) > 1:
                break
    if len(sols) != 1:
        raise AssertionError(f"expected a unique settled state, found {len(sols)}")
    return sols[0]


@dataclass(frozen=True)
class Mutation:
    """A single rule/state change used to build S02 minimal pairs (gate types never change: composition is fixed)."""

    node: str
    change: str  # "state" (input state/level) | "parameter" (KOFN k, GE threshold)
    before: int
    after: int

    def apply(self, scm: BooleanSCM) -> BooleanSCM:
        return scm.with_gate(self.node, replace(scm.gates[self.node], param=self.after))

    def to_json(self) -> dict:
        return {"node": self.node, "change": self.change, "before": self.before, "after": self.after}


def single_mutations(scm: BooleanSCM) -> list[Mutation]:
    """Every admissible single change: flip a Boolean input, move a level input, shift a KOFN k or GE threshold."""
    out: list[Mutation] = []
    for n in scm.nodes:
        g = scm.gates[n]
        if g.kind == "CONST":
            out.append(Mutation(n, "state", g.param, 1 - g.param))
        elif g.kind == "LEVEL":
            out += [Mutation(n, "state", g.param, v) for v in LEVELS if v != g.param]
        elif g.kind == "KOFN":
            out += [Mutation(n, "parameter", g.param, k) for k in (g.param - 1, g.param + 1)
                    if 1 <= k <= len(g.parents)]
        elif g.kind == "GE":
            out += [Mutation(n, "parameter", g.param, t) for t in (g.param - 1, g.param + 1) if 1 <= t <= max(LEVELS)]
    return out
