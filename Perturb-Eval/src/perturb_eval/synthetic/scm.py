"""Synthetic structural causal models for S01–S03 with two independent exact oracles.

S01: linear DAG SCMs. Oracle A (symbolic) sums signed path products; oracle B (numeric) solves the
intervened structural equations in topological order. They must agree exactly (up to float eps).
"""

from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable


@dataclass(frozen=True)
class LinearSCM:
    nodes: tuple[str, ...]  # topological order
    intercepts: dict[str, Fraction]  # exogenous baseline value for each node
    edges: dict[tuple[str, str], Fraction] = field(default_factory=dict)  # (parent, child) -> coefficient

    def parents(self, node: str) -> list[tuple[str, Fraction]]:
        return [(p, c) for (p, ch), c in self.edges.items() if ch == node]

    def describe_rules(self) -> list[str]:
        out = []
        for n in self.nodes:
            ps = self.parents(n)
            terms = [f"{_fmt(c)} times {p}" for p, c in sorted(ps)]
            base = _fmt(self.intercepts[n])
            if ps:
                rhs = " plus ".join(terms)
                if self.intercepts[n] != 0:
                    rhs = f"{base} plus {rhs}"
                out.append(f"{n} equals {rhs}.")
            else:
                out.append(f"At baseline {n} equals {base}.")
        return out


def _fmt(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{float(x):g}"


def solve_numeric(scm: LinearSCM, do: dict[str, Fraction] | None = None) -> dict[str, Fraction]:
    """Oracle B: evaluate structural equations in topological order with do() replacement."""
    do = do or {}
    val: dict[str, Fraction] = {}
    for n in scm.nodes:
        if n in do:
            val[n] = Fraction(do[n])
            continue
        v = scm.intercepts[n]
        for p, c in scm.parents(n):
            v += c * val[p]
        val[n] = v
    return val


def effect_symbolic(scm: LinearSCM, do: dict[str, Fraction], readout: str) -> Fraction:
    """Oracle A: total effect = sum over intervened nodes of (new - old) * sum of directed path products,
    with paths blocked when they pass through another intervened node (do() cuts incoming edges)."""
    base = solve_numeric(scm)
    if readout in do:
        return Fraction(do[readout]) - base[readout]
    children: dict[str, list[tuple[str, Fraction]]] = {}
    for (p, ch), c in scm.edges.items():
        children.setdefault(p, []).append((ch, c))
    total = Fraction(0)
    for x, newv in do.items():
        delta_x = Fraction(newv) - base[x]
        # enumerate directed paths x -> readout avoiding other intervened nodes
        stack: list[tuple[str, Fraction]] = [(x, Fraction(1))]
        path_sum = Fraction(0)
        while stack:
            node, prod = stack.pop()
            for ch, c in children.get(node, []):
                if ch in do:
                    continue
                if ch == readout:
                    path_sum += prod * c
                else:
                    stack.append((ch, prod * c))
        total += delta_x * path_sum
    return total


def random_linear_scm(rng: random.Random, n_nodes: int, edge_p: float, names: list[str]) -> LinearSCM:
    nodes = tuple(names[:n_nodes])
    coef_choices = [Fraction(v) for v in (-3, -2, -1, 1, 2, 3)] + [Fraction(1, 2), Fraction(-1, 2)]
    edges: dict[tuple[str, str], Fraction] = {}
    for i, j in itertools.combinations(range(n_nodes), 2):
        if rng.random() < edge_p:
            edges[(nodes[i], nodes[j])] = rng.choice(coef_choices)
    intercepts = {n: Fraction(rng.choice([0, 1, 2, 3])) for n in nodes}
    return LinearSCM(nodes=nodes, intercepts=intercepts, edges=edges)


def direction3(delta: Fraction | float, margin: float) -> str:
    d = float(delta)
    if abs(d) <= margin:
        return "equivalent_mean"
    return "up" if d > 0 else "down"


# ---------------------------------------------------------------- helpers shared by the S01-S03 generators
def directed_paths(edges: Iterable[tuple[Any, Any]], src: Any, dst: Any,
                   blocked: Iterable[Any] = ()) -> list[tuple[Any, ...]]:
    """Every directed path ``src -> dst`` (node tuples) in a DAG that avoids ``blocked`` nodes.

    Same blocking semantics as ``effect_symbolic``: a do()-ed node other than ``src`` cuts every path through it.
    """
    children: dict[Any, list[Any]] = {}
    for p, c in edges:
        children.setdefault(p, []).append(c)
    for v in children.values():
        v.sort()
    block = set(blocked) - {src}
    out: list[tuple[Any, ...]] = []
    stack: list[tuple[Any, ...]] = [(src,)]
    while stack:
        path = stack.pop()
        for ch in children.get(path[-1], []):
            if ch in block:
                continue
            if ch == dst:
                out.append(path + (ch,))
            else:
                stack.append(path + (ch,))
    return sorted(out)


def topology_id(nodes: Iterable[Any], edges: Iterable[tuple[Any, Any]], colors: dict[Any, str] | None = None,
                prefix: str = "topo") -> str:
    """Isomorphism-invariant id of a directed graph: a 1-Weisfeiler-Lehman hash over in/out neighbour multisets.

    Isomorphic graphs always receive the same id, so *distinct ids prove non-isomorphism*; a collision between
    non-isomorphic graphs can only merge classes, which makes a holdout check conservative, never optimistic.
    ``colors`` optionally labels nodes (e.g. gate kinds for S02 compositions).
    """
    nodes = list(nodes)
    edges = list(edges)
    idx = {n: i for i, n in enumerate(nodes)}
    ins: list[list[int]] = [[] for _ in nodes]
    outs: list[list[int]] = [[] for _ in nodes]
    for p, c in edges:
        outs[idx[p]].append(idx[c])
        ins[idx[c]].append(idx[p])
    cmap = colors or {}
    col = [f"{cmap.get(n, '')}/{len(ins[i])}/{len(outs[i])}" for i, n in enumerate(nodes)]
    for _ in range(len(nodes)):
        col = [_h(col[i] + "<" + ",".join(sorted(col[j] for j in ins[i])) + ">"
                  + ",".join(sorted(col[j] for j in outs[i]))) for i in range(len(nodes))]
    return f"{prefix}-{_h(f'{len(nodes)}/{len(edges)}/' + ','.join(sorted(col)))[:12]}"


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def fmt_exact(x: Fraction | int) -> str:
    """Exact decimal text of a dyadic rational (all synthetic constants are dyadic, so floats are exact too)."""
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    f = float(x)
    if Fraction(f) != x:
        raise ValueError(f"{x} is not exactly representable; synthetic constants must be dyadic")
    return repr(f)
