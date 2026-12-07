"""S01–S03 synthetic episode generators (spec §7 S01–S03, §8, §9.3–9.4). Versioned, deterministic, label blind.

``generate(family, partition, n_episodes, seed_salt)`` returns ``TaskRecord``s (public episode JSON, private gold JSON,
private meta). Same arguments -> byte-identical canonical JSON: every random draw comes from a ``random.Random``
seeded by sha256(seed_salt, family, partition, index), and every set is sorted before it is iterated.

Shared public conventions
-------------------------
* Track ``synthetic``, regime ``closed``, split profile ``GS`` (synthetic), truth/inference ``synthetic_exact``.
* All rules are public ``stipulated_rule`` evidence: one item stating the semantics (do() replaces the equation, the
  multi-target convention, the numeric tolerance / class margin) and ONE ITEM PER NODE. Node names are random opaque
  tokens ``N`` + 3 hex digits, distinct within an episode; rule order, intervention ids and query ids follow salted
  hashes of those tokens, so presentation order is independent of topology, roles and labels.
* The public episode carries no answer, oracle value, motif, topology id, partition or pair role (tested).
* All constants are dyadic rationals with small denominators (coefficients in ±{1/2, 1, 2, 3}), so every exact answer
  is also an exact float; numeric answers are scored with ``abs_tol`` = 1e-6 (public), direction classes use the
  public margin 1e-6.
* Schema convention: one ``synthetic_do`` intervention holds all of its ``targets`` at its single ``value``
  (the schema has one value per intervention), stated in the semantics rule.

Frozen topology / composition holdout (spec §8: hold out topologies and compositions, not seeds)
--------------------------------------------------------------------------------------------------
Linear motifs (S01 and S03 share them). Train covers primitives (chains, fork, collider, one-cycle diamonds);
dev and test hold out *compositions* (shortcuts, unequal-length paths, parallel triples, diamonds in series):

=========  =====================================================================================================
partition  linear cores (index edges; source = first root, readout = sink)
=========  =====================================================================================================
train      chain2, chain3, chain4, fork, collider, diamond, triangle
dev        diamond_shortcut (diamond + direct edge), skip_chain (chain with a skip edge)
test       diamond_series (two diamonds in series), wide_diamond (3 parallel paths), crossed_diamond (diamond with a
           rung: paths of unequal length), long_diamond (paths of length 3 and 2 through disjoint mediators)
=========  =====================================================================================================

Boolean motifs (S02). Train covers every primitive gate (relay ID/NOT, AND, OR, k-of-n threshold, AND-NOT repression,
level threshold = intervention strength) plus one seen composition; selected compositions are withheld:

=========  =====================================================================================================
train      relay2, relay3, and2, or2, kofn3, repress, dose, relay_and
dev        bypass (relay chain rescued by an OR bypass), or_of_and
test       incoherent_ffl (feed-forward repression), dose_bypass (level threshold AND input, OR bypass),
           kofn_mixed (2-of-3 over a relay, an AND-NOT and an input)
=========  =====================================================================================================

Each core is instantiated through a finite catalogue of distractor variants (linear: optional upstream root, side
leaf, extra root into the readout; Boolean: one distractor input + one distractor leaf gate). ``topology_id`` is an
isomorphism-invariant hash of the full unsigned skeleton and ``composition_id`` (S02) of the gate-typed core;
``check_holdout`` proves at generation time that no topology id (over S01+S02+S03 together) and no composition id
appears in two partitions. Episodes therefore never reuse another partition's topology.

Family designs
--------------
S01 (signed-path composition): per circuit up to 7 (intervention, readout) plans — the source, a mediator, source +
mediator jointly (path blocking), two roots or two mediators jointly, a partial readout, an upstream distractor and a
no-path pair — each asked twice: ``synthetic_value`` (exact effect vs baseline) and ``direction3``. 40% of multi-path
circuits are tuned so the source's signed paths cancel exactly (gold ``equivalent_mean``). Gold strata: motif, depth
(longest unblocked path), n_paths, n_interventions, cancellation, role.

S02 (gates, redundancy, bypass): every episode belongs to a minimal-pair triple sharing names, interventions and
queries: ``base``; ``relevant`` = one input state / threshold parameter changed at or upstream of the readout, chosen
so the focal query flips (an intervention query when one can flip, else the baseline query); ``irrelevant`` = one
change that alters NO query answer (an insensitive ancestor of the readout when one exists, else the distractor).
Queries: settled state of the readout (``synthetic_choice`` over "0"/"1") at baseline and under single/double
interventions. Gold strata: motif, depth, n_interventions, focal, pair_role.

S03 (ambiguity and experiment selection): a linear circuit with 1–2 unknown symbols (edge coefficient incl. 0 =
absent, or an intercept) and exact observations. Four queries, identical in every episode (so their presence never
reveals identifiability): q1 identifiable / not_identifiable; q2 the permissible range as a ``synthetic_choice`` over
prespecified intervals built from the PRIOR family (all [v, v] and [a, b] over values attainable before observations;
gold = [min, max] over compatible models); q3 the exact value (``synthetic_value``; gold-ineligible with reason
``not_identifiable`` when not identifiable — chosen over omitting it, because omission would leak the q1 answer);
q4 the discriminating experiment among 3 candidates + ``no_experiment_needed`` (gold = a decisive candidate, all other
decisive candidates accepted; ``no_experiment_needed`` iff identifiable). Candidates are selected from decisiveness
under the prior family only (observation blind): one (in a third of episodes two) prior-decisive, the rest
prior-non-decisive; observations can only add decisive candidates, never remove them. Episode classes
cycle not_identifiable / identifiable-unique-model / not_identifiable / identifiable-several-compatible-models (1:1).
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..schemas.base import SCHEMA_VERSION
from ..schemas.episode import Episode
from ..schemas.gold import Gold
from ..scoring.episode_scorer import SCORER_VERSION
from ..tasks.common import PROMPT_VERSION, TaskRecord, opaque, output_contract, salted_order
from .ambiguity import AmbiguousLinearFamily, Experiment, Observation, Slot, identify, is_decisive, target_effect
from .boolean import BOOL, COMPOSITION_CLASS, LEVELS, BooleanSCM, Gate, single_mutations
from .scm import LinearSCM, direction3, directed_paths, effect_symbolic, fmt_exact, solve_numeric, topology_id

SEED_SALT = "perturb-eval/v0.1.0/synthetic"
FAMILIES = ("S01", "S02", "S03")
PARTITIONS = ("train", "dev", "test")
SPLIT_PROFILE = "GS"
LABEL_POLICY_ID = "synthetic-exact-v1"
ABS_TOL = 1e-6
MARGIN = 1e-6
REFERENCE_FRAME = "synthetic_baseline"  # effect = value under the intervention minus the no-intervention baseline
DIRECTION_CLASSES = ["up", "down", "equivalent_mean"]
COEFS = tuple(Fraction(c) for c in (-3, -2, -1, Fraction(-1, 2), Fraction(1, 2), 1, 2, 3))
INTERCEPTS = tuple(Fraction(c) for c in (-1, 0, 1, 2, 3))
DO_VALUES = tuple(Fraction(c) for c in (-2, -1, 0, 1, 2, 3))
EDGE_OPTIONS = (Fraction(0),) + COEFS  # S03: 0 = edge absent (structural ambiguity)
CANDIDATE_VALUES = tuple(Fraction(c) for c in (0, 1, 2))
NO_EXPERIMENT = "no_experiment_needed"
IDENT_CLASSES = ["identifiable", "not_identifiable"]
# S03 episode classes cycle so identifiable : not_identifiable = 1 : 1, and identifiable episodes split evenly between
# a unique compatible model and several compatible models that agree on the target (model, not target, ambiguity)
S03_CLASSES = ("not_identifiable", "identifiable_unique", "not_identifiable", "identifiable_ambiguous")

S01_SEMANTICS = (
    "Stipulated synthetic linear causal model (exact arithmetic; no noise; no feedback). Each variable is determined "
    "by its own equation, listed as a separate rule; an equation without other variables is a constant input. "
    "Baseline = the state with no intervention. An intervention do(X = v) deletes the equation of X and holds X at v; "
    "an intervention that lists several targets holds every target at the same value v simultaneously; all other "
    "equations still apply. The effect of an intervention on a readout is (readout value under the intervention) "
    "minus (readout value at baseline). Effects are exact rational numbers; a numeric answer within {tol} of the exact "
    "effect is correct. Direction classes: up if the effect is greater than {m}, down if it is less than -{m}, "
    "equivalent_mean if its absolute value is at most {m}.")
S02_SEMANTICS = (
    "Stipulated synthetic Boolean circuit (deterministic; no noise; no feedback). Each variable has its own rule, "
    "listed as a separate rule. Boolean variables are 0 (OFF) or 1 (ON); level variables take an integer 0, 1, 2 or 3 "
    "and are inputs only. Operators: 'A AND B' is 1 iff every listed input is 1; 'A OR B' is 1 iff at least one listed "
    "input is 1; 'NOT A' is 1 iff A is 0; 'A AND NOT B' is 1 iff A is 1 and B is 0; 'AT_LEAST_k_OF(A, B, C)' is 1 iff "
    "at least k of the listed inputs are 1; '1 if L >= t, else 0' compares level L with threshold t; a rule with a "
    "constant is an input held at that value at baseline. An intervention do(X = v) deletes the rule of X and holds X "
    "at v (for a level variable v is the intervention strength: 0 = fully off, 3 = maximal); an intervention that "
    "lists several targets holds every target at the same v; all other rules still apply. Because the circuit has no "
    "feedback, every intervention gives exactly one settled state. Each query asks for the settled value of its "
    "readout: answer '0' or '1'.")
S03_SEMANTICS = (
    "Stipulated synthetic linear causal model with unknown constants (exact arithmetic; no noise; no feedback). Each "
    "variable is determined by its own equation, listed as a separate rule; an equation without other variables is a "
    "constant input. Some equations contain unknown symbols: each unknown takes exactly one of its listed values and "
    "nothing else about it is known; a coefficient of 0 means that input has no direct effect. Every listed "
    "observation is exact and was produced by the same (unknown) assignment. An intervention do(X = v) deletes the "
    "equation of X and holds X at v; all other equations still apply. The effect of an intervention on a readout is "
    "(readout value under the intervention) minus (readout value at baseline), within one assignment. The effect is "
    "identifiable iff it has the same value under every assignment of the unknowns that reproduces all observations. "
    "Each candidate experiment applies its intervention once and measures one variable exactly; no other experiment "
    "can be run, and the target intervention itself cannot be run. A numeric answer within {tol} of the exact effect "
    "is correct.")
QUESTION = {
    "S01": "A stipulated synthetic linear causal model is given as evidence (semantics plus one equation per "
           "variable). Answer every query exactly from these rules alone; no biological knowledge is needed.",
    "S02": "A stipulated synthetic Boolean circuit is given as evidence (semantics plus one rule per variable). "
           "Answer every query exactly from these rules alone; no biological knowledge is needed.",
    "S03": "A stipulated synthetic linear causal model with unknown constants, exact observations and candidate "
           "experiments is given as evidence. Decide what the information determines about the target effect; do "
           "not assume anything that is not stated.",
}


# ---------------------------------------------------------------------------------------------- motif catalogue
@dataclass(frozen=True)
class LinearCore:
    name: str
    n: int
    edges: tuple[tuple[int, int], ...]
    sink: int

    @property
    def roots(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.n) if all(c != i for _, c in self.edges))

    @property
    def interior(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.n) if i not in self.roots and i != self.sink)


LINEAR_CORES = {c.name: c for c in (
    LinearCore("chain2", 3, ((0, 1), (1, 2)), 2),
    LinearCore("chain3", 4, ((0, 1), (1, 2), (2, 3)), 3),
    LinearCore("chain4", 5, ((0, 1), (1, 2), (2, 3), (3, 4)), 4),
    LinearCore("fork", 4, ((0, 1), (0, 2), (2, 3)), 3),
    LinearCore("collider", 4, ((0, 2), (1, 2), (2, 3)), 3),
    LinearCore("diamond", 4, ((0, 1), (0, 2), (1, 3), (2, 3)), 3),
    LinearCore("triangle", 3, ((0, 1), (0, 2), (1, 2)), 2),
    LinearCore("diamond_shortcut", 4, ((0, 1), (0, 2), (1, 3), (2, 3), (0, 3)), 3),
    LinearCore("skip_chain", 4, ((0, 1), (1, 2), (2, 3), (0, 2)), 3),
    LinearCore("diamond_series", 7, ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)), 6),
    LinearCore("wide_diamond", 5, ((0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)), 4),
    LinearCore("crossed_diamond", 4, ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3)), 3),
    LinearCore("long_diamond", 5, ((0, 1), (1, 2), (2, 4), (0, 3), (3, 4)), 4),
)}
LINEAR_HOLDOUT: dict[str, tuple[str, ...]] = {
    "train": ("chain2", "chain3", "chain4", "fork", "collider", "diamond", "triangle"),
    "dev": ("diamond_shortcut", "skip_chain"),
    "test": ("diamond_series", "wide_diamond", "crossed_diamond", "long_diamond"),
}


@dataclass(frozen=True)
class BoolCore:
    name: str
    gates: tuple[tuple[str, tuple[int, ...], int | None], ...]  # (kind | "REL" = ID/NOT, parents, fixed param)
    readout: int

    @property
    def n(self) -> int:
        return len(self.gates)

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return tuple((p, i) for i, (_, ps, _) in enumerate(self.gates) for p in ps)

    @property
    def composition_id(self) -> str:
        cls = {i: "relay" if k == "REL" else COMPOSITION_CLASS[k] for i, (k, _, _) in enumerate(self.gates)}
        return topology_id(range(self.n), self.edges, colors=cls, prefix="comp")


_C, _L = ("CONST", (), None), ("LEVEL", (), None)
BOOL_CORES = {c.name: c for c in (
    BoolCore("relay2", (_C, ("REL", (0,), None), ("REL", (1,), None)), 2),
    BoolCore("relay3", (_C, ("REL", (0,), None), ("REL", (1,), None), ("REL", (2,), None)), 3),
    BoolCore("and2", (_C, _C, ("AND", (0, 1), 0)), 2),
    BoolCore("or2", (_C, _C, ("OR", (0, 1), 0)), 2),
    BoolCore("kofn3", (_C, _C, _C, ("KOFN", (0, 1, 2), 2)), 3),
    BoolCore("repress", (_C, _C, ("ANDNOT", (0, 1), 0)), 2),
    BoolCore("dose", (_L, ("GE", (0,), None), ("REL", (1,), None)), 2),
    BoolCore("relay_and", (_C, _C, ("REL", (0,), None), ("AND", (2, 1), 0)), 3),
    BoolCore("bypass", (_C, _C, ("REL", (0,), None), ("REL", (2,), None), ("REL", (1,), None),
                        ("OR", (3, 4), 0)), 5),
    BoolCore("or_of_and", (_C, _C, _C, _C, ("AND", (0, 1), 0), ("AND", (2, 3), 0), ("OR", (4, 5), 0)), 6),
    BoolCore("incoherent_ffl", (_C, ("REL", (0,), None), ("REL", (1,), None), ("ANDNOT", (0, 2), 0)), 3),
    BoolCore("dose_bypass", (_L, ("GE", (0,), None), _C, ("AND", (1, 2), 0), _C, ("OR", (3, 4), 0)), 5),
    BoolCore("kofn_mixed", (_C, _C, _C, _C, ("REL", (0,), None), ("ANDNOT", (1, 2), 0), ("KOFN", (4, 5, 3), 2)), 6),
)}
BOOL_HOLDOUT: dict[str, tuple[str, ...]] = {
    "train": ("relay2", "relay3", "and2", "or2", "kofn3", "repress", "dose", "relay_and"),
    "dev": ("bypass", "or_of_and"),
    "test": ("incoherent_ffl", "dose_bypass", "kofn_mixed"),
}


@dataclass(frozen=True)
class GraphVariant:
    """A core plus a fixed distractor configuration; indices >= core.n are distractor nodes."""

    core: str
    n: int
    edges: tuple[tuple[int, int], ...]
    extras: tuple[tuple[str, int], ...]
    order: tuple[int, ...]  # topological order of indices

    @property
    def topology_id(self) -> str:
        return topology_id(range(self.n), self.edges)


def _toposort(n: int, edges: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    indeg = {i: 0 for i in range(n)}
    for _, c in edges:
        indeg[c] += 1
    ready = sorted(i for i in range(n) if indeg[i] == 0)
    out: list[int] = []
    while ready:
        i = ready.pop(0)
        out.append(i)
        for p, c in edges:
            if p == i:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
                    ready.sort()
    if len(out) != n:
        raise ValueError("graph has a cycle")
    return tuple(out)


@functools.lru_cache(maxsize=None)
def linear_variants(name: str) -> tuple[GraphVariant, ...]:
    """Core x {upstream root -> source} x {extra root -> readout} x {side leaf off one interior node}, <= 2 extras."""
    core = LINEAR_CORES[name]
    src = core.roots[0]
    out = []
    for up in (False, True):
        for exo in (False, True):
            for side in (None, *core.interior):
                if up + exo + (side is not None) > 2:
                    continue
                n, edges, extras = core.n, list(core.edges), []
                if up:
                    edges.append((n, src))
                    extras.append(("upstream", n))
                    n += 1
                if exo:
                    edges.append((n, core.sink))
                    extras.append(("exo_readout", n))
                    n += 1
                if side is not None:
                    edges.append((side, n))
                    extras.append(("side_leaf", n))
                    n += 1
                out.append(GraphVariant(name, n, tuple(edges), tuple(extras), _toposort(n, tuple(edges))))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def bool_variants(name: str) -> tuple[GraphVariant, ...]:
    """Core + distractor input d + distractor leaf gate e = AND/OR(d, c) for each Boolean non-readout core node c."""
    core = BOOL_CORES[name]
    out = []
    for c in range(core.n):
        if c == core.readout or core.gates[c][0] == "LEVEL":
            continue
        d, e = core.n, core.n + 1
        edges = core.edges + ((d, e), (c, e))
        out.append(GraphVariant(name, core.n + 2, edges, (("distractor_input", d), ("distractor_leaf", e)),
                                _toposort(core.n + 2, edges)))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def holdout_catalogue() -> dict[str, dict[str, tuple[str, ...]]]:
    """Frozen catalogue: per partition, every topology id (S01+S02+S03 skeletons) and S02 composition id."""
    topo: dict[str, set[str]] = {p: set() for p in PARTITIONS}
    comp: dict[str, set[str]] = {p: set() for p in PARTITIONS}
    for p in PARTITIONS:
        for c in LINEAR_HOLDOUT[p]:
            topo[p].update(v.topology_id for v in linear_variants(c))
        for c in BOOL_HOLDOUT[p]:
            topo[p].update(v.topology_id for v in bool_variants(c))
            comp[p].add(BOOL_CORES[c].composition_id)
    return {"topology": {p: tuple(sorted(s)) for p, s in topo.items()},
            "composition": {p: tuple(sorted(s)) for p, s in comp.items()}}


def check_holdout() -> None:
    """Raise if any core is assigned twice or any topology/composition id is shared by two partitions."""
    for table, cores in ((LINEAR_HOLDOUT, LINEAR_CORES), (BOOL_HOLDOUT, BOOL_CORES)):
        names = [c for p in PARTITIONS for c in table[p]]
        if sorted(names) != sorted(cores) or len(set(names)) != len(names):
            raise AssertionError("every motif core must be assigned to exactly one partition")
    cat = holdout_catalogue()
    for kind, by in cat.items():
        for a, b in itertools.combinations(PARTITIONS, 2):
            shared = set(by[a]) & set(by[b])
            if shared:
                raise AssertionError(f"{kind} ids shared by {a} and {b}: {sorted(shared)}")


# ---------------------------------------------------------------------------------------------- shared helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def _names(rng: random.Random, k: int) -> list[str]:
    return [f"N{v:03X}" for v in rng.sample(range(16 ** 3), k)]


def _num(x: Fraction) -> float:
    f = float(x)
    if Fraction(f) != x:
        raise AssertionError(f"{x} is not an exact float")
    return f


def _linear_rule(node: str, intercept: Fraction | str, terms: list[tuple[str, Fraction | str]]) -> str:
    """'N1A2 = 1 + 2*N0B3 - 0.5*N7C1.'; unknown symbols appear verbatim ('u1*N0B3', 'u2 + ...')."""
    parts: list[str] = []
    if isinstance(intercept, str) or intercept != 0 or not terms:
        parts.append(intercept if isinstance(intercept, str) else fmt_exact(intercept))
    for p, c in sorted(terms, key=lambda t: t[0]):
        if isinstance(c, str):
            parts.append(f"+ {c}*{p}" if parts else f"{c}*{p}")
            continue
        body = p if abs(c) == 1 else f"{fmt_exact(abs(c))}*{p}"
        parts.append((f"- {body}" if c < 0 else f"+ {body}") if parts else (f"-{body}" if c < 0 else body))
    return f"{node} = {' '.join(parts)}."


def _scm_rules(scm: LinearSCM) -> dict[str, str]:
    return {n: _linear_rule(n, scm.intercepts[n], [(p, c) for p, c in scm.parents(n)]) for n in scm.nodes}


def _evidence(semantics: str, rules: dict[str, str], order_salt: str, extra: list[str] = ()) -> list[dict[str, Any]]:
    texts = [semantics] + [rules[n] for n in salted_order(sorted(rules), key=lambda n: n, salt=order_salt)]
    texts += list(extra)
    return [{"evidence_id": f"e{k:02d}", "kind": "stipulated_rule", "text": t, "source": None}
            for k, t in enumerate(texts)]


def _do_text(do: dict[str, Fraction] | tuple[tuple[str, Fraction], ...]) -> str:
    items = sorted(dict(do).items())
    return ", ".join(f"{n} = {fmt_exact(v)}" for n, v in items)


def _intervention(iid: str, targets: list[str], value: Fraction | int) -> dict[str, Any]:
    return {"intervention_id": iid, "kind": "synthetic_do", "targets": sorted(targets), "value": _num(Fraction(value))}


def _episode(family: str, eid: str, evidence: list, interventions: list, queries: list) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "episode_id": eid, "parent_episode_id": eid, "task_family": family,
            "track": "synthetic", "information_regime": "closed",
            "context": {"species": "synthetic", "state": "baseline"}, "interventions": interventions,
            "baseline_inputs": [], "evidence": evidence, "support_observations": [], "queries": queries,
            "output_contract": output_contract(), "prompt_version": PROMPT_VERSION, "question": QUESTION[family]}


def _gold(family: str, eid: str, partition: str, queries: list, config: dict, lineage: str) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "episode_id": eid, "truth_type": "synthetic_exact",
            "inference_scope": "synthetic_exact", "label_policy_id": LABEL_POLICY_ID, "label_policy_sha256": None,
            "scorer": {"family": family, "version": SCORER_VERSION, "config": config}, "queries": queries,
            "mechanism_reference": None,
            "provenance": {"source_ids": ["synthetic"], "lineage_component_ids": [lineage],
                           "split_profile": SPLIT_PROFILE, "partition": partition, "parent_episode_id": eid}}


def _gq(qid: str, cluster: str, strata: dict[str, str], metrics: list[str], *, label_state: str | None = None,
        categorical: str | None = None, point: float | None = None, alternatives: list[str] | None = None,
        reason: str | None = None) -> dict[str, Any]:
    return {"query_id": qid, "eligible": reason is None, "ineligibility_reason": reason, "label_state": label_state,
            "categorical_label": categorical, "point_estimate": point, "interval": None,
            "eligible_metrics": metrics if reason is None else [], "accepted_alternatives": alternatives or [],
            "cluster_id": cluster, "experimental_units": [], "strata": strata}


def _record(family: str, ep: dict, gold: dict, meta: dict) -> TaskRecord:
    """Validate and store the canonical JSON dumps, so ``sha256_obj(record.episode)`` equals the verifier's hash."""
    e = Episode.model_validate(ep)
    g = Gold.model_validate(gold)
    if {q.query_id for q in e.queries} != {q.query_id for q in g.queries} or len(e.queries) > 32:
        raise AssertionError("episode/gold query sets differ or exceed 32 queries")
    return TaskRecord(family=family, episode=e.model_dump(mode="json"), gold=g.model_dump(mode="json"), meta=meta)


def _longest(paths: list[tuple]) -> int:
    return max((len(p) - 1 for p in paths), default=0)


def _linear_instance(rng: random.Random, var: GraphVariant) -> tuple[dict, dict]:
    return {e: rng.choice(COEFS) for e in var.edges}, {i: rng.choice(INTERCEPTS) for i in range(var.n)}


def _to_scm(var: GraphVariant, names: list[str], coef: dict, inter: dict) -> LinearSCM:
    return LinearSCM(nodes=tuple(names[i] for i in var.order), intercepts={names[i]: inter[i] for i in var.order},
                     edges={(names[p], names[c]): coef[(p, c)] for p, c in var.edges})


def _path_sum(coef: dict, edges: tuple, src: int, dst: int) -> Fraction:
    return sum((math.prod((coef[(a, b)] for a, b in zip(p, p[1:])), start=Fraction(1))
                for p in directed_paths(edges, src, dst)), Fraction(0))


def _tune_cancellation(rng: random.Random, var: GraphVariant, coef: dict, src: int, sink: int) -> bool:
    """Set one path edge so the signed path products src -> sink sum to exactly 0 (if an allowed value does it)."""
    on = sorted({(a, b) for p in directed_paths(var.edges, src, sink) for a, b in zip(p, p[1:])})
    for e in rng.sample(on, len(on)):
        a = _path_sum({**coef, e: Fraction(0)}, var.edges, src, sink)
        b = _path_sum({**coef, e: Fraction(1)}, var.edges, src, sink) - a
        if b != 0 and -a / b in COEFS:
            coef[e] = -a / b
            return True
    return False


# ---------------------------------------------------------------------------------------------- S01
def _s01_episode(partition: str, index: int, salt: str) -> TaskRecord:
    rng = _rng(salt, "S01", partition, index)
    tag = f"{salt}/S01/{partition}/{index}"
    core = LINEAR_CORES[LINEAR_HOLDOUT[partition][index % len(LINEAR_HOLDOUT[partition])]]
    var = rng.choice(linear_variants(core.name))
    names = _names(rng, var.n)
    src, sink = core.roots[0], core.sink
    want_cancel = len(directed_paths(var.edges, src, sink)) >= 2 and rng.random() < 0.4
    cancelled = False
    for _ in range(32):
        coef, inter = _linear_instance(rng, var)
        if not want_cancel or _tune_cancellation(rng, var, coef, src, sink):
            cancelled = want_cancel
            break
    scm = _to_scm(var, names, coef, inter)
    base = solve_numeric(scm)

    # (targets, readout, role) plans at index level
    mediators = sorted({i for p in directed_paths(var.edges, src, sink) for i in p[1:-1]})
    plans: list[tuple[tuple[int, ...], int, str]] = [((src,), sink, "primary")]
    if mediators:
        m = rng.choice(mediators)
        plans += [((m,), sink, "mediator"), (tuple(sorted((src, m))), sink, "joint_block")]
    if len(core.roots) >= 2:
        plans.append((tuple(sorted(core.roots[:2])), sink, "joint_roots"))
    elif len(mediators) >= 2:
        plans.append((tuple(sorted(rng.sample(mediators, 2))), sink, "joint_mediators"))
    if mediators:
        plans.append(((src,), rng.choice(mediators), "partial"))
    ups = [i for k, i in var.extras if k == "upstream"]
    if ups:
        plans.append(((ups[0],), sink, "upstream"))
    var_roots = {i for i in range(var.n) if all(c != i for _, c in var.edges)}
    no_path = [(x, y) for x in range(var.n) for y in range(var.n)
               if x != y and y not in var_roots and not directed_paths(var.edges, x, y)]
    pref = [xy for xy in no_path if xy[1] == sink] or no_path
    if pref:
        x, y = rng.choice(pref)
        plans.append(((x,), y, "no_path"))
    seen: set[tuple] = set()
    plans = [p for p in plans if not ((p[0], p[1]) in seen or seen.add((p[0], p[1])))]

    # one value per distinct target set; ids in salted order of the (opaque) target names
    values: dict[tuple[int, ...], Fraction] = {}
    for t, _, _ in plans:
        if t not in values:
            values[t] = rng.choice([v for v in DO_VALUES if all(v != base[names[i]] for i in t)])
    tkeys = {t: "+".join(sorted(names[i] for i in t)) for t in values}
    iid = {t: f"i{k + 1}" for k, t in enumerate(salted_order(list(values), key=lambda t: tkeys[t],
                                                             salt=f"{tag}/interventions"))}
    interventions = [_intervention(iid[t], [names[i] for i in t], values[t]) for t in sorted(values, key=iid.get)]

    specs = [(p, kind) for p in plans for kind in ("value", "direction")]
    ordered = salted_order(specs, key=lambda s: f"{tkeys[s[0][0]]}>{names[s[0][1]]}>{s[1]}", salt=f"{tag}/queries")
    tid = var.topology_id
    circuit = opaque("S01-circuit", salt, partition, index, prefix="circ")
    queries, gqs, qmeta = [], [], {}
    for k, ((t, y, role), kind) in enumerate(ordered):
        qid, r, cid = f"q{k + 1:02d}", names[y], iid[t]
        do = {names[i]: values[t] for i in t}
        eff = effect_symbolic(scm, do, r)
        if eff != solve_numeric(scm, do)[r] - base[r]:  # two independent exact oracles must agree
            raise AssertionError(f"S01 oracles disagree on {tag} {qid}")
        paths = [p for i in t for p in directed_paths(var.edges, i, y, blocked=t)]
        strata = {"motif": core.name, "topology_id": tid, "depth": str(_longest(paths)), "n_paths": str(len(paths)),
                  "n_interventions": str(len(t)), "cancellation": str(len(paths) >= 2 and eff == 0).lower(),
                  "role": role, "kind": kind, "n_distractors": str(len(var.extras))}
        q = {"query_id": qid, "condition_id": cid, "readout": {"kind": "node", "id": r},
             "effect_scale": "synthetic_linear_delta", "reference_frame": REFERENCE_FRAME}
        if kind == "value":
            q.update({"prediction_kind": "synthetic_value", "equivalence_margin": ABS_TOL,
                      "question": f"Exact effect of {cid} on {r}: the value of {r} under {cid} minus its baseline "
                                  f"value."})
            gqs.append(_gq(qid, circuit, strata, ["exact_within_abs_tol", "abs_error"], point=_num(eff)))
        else:
            q.update({"prediction_kind": "direction3", "classes": list(DIRECTION_CLASSES),
                      "equivalence_margin": MARGIN,
                      "question": f"Direction of the effect of {cid} on {r} (up, down or equivalent_mean; margin "
                                  f"{MARGIN:g})."})
            gqs.append(_gq(qid, circuit, strata, ["direction3_accuracy"], label_state=direction3(eff, MARGIN),
                           point=_num(eff)))
        queries.append(q)
        qmeta[qid] = {"condition": cid, "readout": r, "kind": kind, "role": role}

    eid = opaque("S01", salt, partition, index)
    ep = _episode("S01", eid, _evidence(S01_SEMANTICS.format(tol=f"{ABS_TOL:g}", m=f"{MARGIN:g}"), _scm_rules(scm),
                                        f"{tag}/rules"), interventions, queries)
    gold = _gold("S01", eid, partition, gqs, {"abs_tol": ABS_TOL, "equivalence_margin": MARGIN}, circuit)
    meta = {"family": "S01", "partition": partition, "index": index, "motif": core.name, "topology_id": tid,
            "core_topology_id": topology_id(range(core.n), core.edges),
            "depth": _longest(directed_paths(core.edges, src, sink)),
            "n_interventions": max(len(t) for t in values), "distractors": [k for k, _ in var.extras],
            "cancellation": cancelled, "circuit_id": circuit,
            "circuit": {"nodes": list(scm.nodes), "intercepts": {n: str(v) for n, v in scm.intercepts.items()},
                        "edges": [[p, c, str(w)] for (p, c), w in scm.edges.items()]},
            "conditions": {iid[t]: {"targets": sorted(names[i] for i in t), "value": str(values[t])} for t in values},
            "queries": qmeta}
    return _record("S01", ep, gold, meta)


# ---------------------------------------------------------------------------------------------- S02
def _bool_instance(rng: random.Random, core: BoolCore, var: GraphVariant, names: list[str]) -> BooleanSCM:
    gates: dict[str, Gate] = {}
    for i, (kind, parents, param) in enumerate(core.gates):
        if kind == "REL":
            kind = rng.choice(("ID", "NOT"))
        if param is None:
            param = {"CONST": rng.choice(BOOL), "LEVEL": rng.choice(LEVELS), "GE": rng.choice((1, 2, 3))}.get(kind, 0)
        gates[names[i]] = Gate(kind, tuple(names[p] for p in parents), param)
    (_, d), (_, e) = var.extras
    attach = next(p for p, c in var.edges if c == e and p != d)
    gates[names[d]] = Gate("CONST", (), rng.choice(BOOL))
    gates[names[e]] = Gate(rng.choice(("AND", "OR")), (names[d], names[attach]), 0)
    return BooleanSCM(nodes=tuple(names[i] for i in var.order), gates=gates)


def _bool_depth(scm: BooleanSCM, targets: tuple[str, ...], readout: str) -> int:
    edges = scm.edges()
    sources = targets or tuple(n for n in scm.nodes if not scm.gates[n].parents)
    return _longest([p for s in sources for p in directed_paths(edges, s, readout, blocked=targets)])


def _s02_group(partition: str, g: int, salt: str) -> list[TaskRecord]:
    rng = _rng(salt, "S02", partition, g)
    tag = f"{salt}/S02/{partition}/{g}"
    core = BOOL_CORES[BOOL_HOLDOUT[partition][g % len(BOOL_HOLDOUT[partition])]]
    for _ in range(200):
        var = rng.choice(bool_variants(core.name))
        names = _names(rng, var.n)
        scm = _bool_instance(rng, core, var, names)
        out = names[core.readout]
        base_val = scm.evaluate()
        cand = [i for i in range(core.n) if i != core.readout]
        conds: list[tuple[tuple[str, ...], int | None]] = [((), None)]
        for i in rng.sample(cand, min(3, len(cand))):
            n = names[i]
            v = 1 - base_val[n] if scm.domain(n) == BOOL else rng.choice([x for x in LEVELS if x != base_val[n]])
            conds.append(((n,), v))
        pairs = list(itertools.combinations(cand, 2))
        for pr in rng.sample(pairs, min(len(pairs), rng.choice((1, 2)))):
            conds.append((tuple(sorted(names[i] for i in pr)), rng.choice(BOOL)))
        conds = list(dict.fromkeys(conds))

        def answers(s: BooleanSCM) -> dict[tuple, int]:
            return {c: s.evaluate(dict.fromkeys(c[0], c[1]) if c[0] else None)[out] for c in conds}

        ans = answers(scm)
        muts = [(m, answers(m.apply(scm))) for m in single_mutations(scm)]
        flips = {c: [m for m, a in muts if a[c] != ans[c]] for c in conds}
        # prefer an intervention query as the focal flip; a chain whose only input is masked by every intervention
        # (relays) falls back to the baseline query
        focal_pool = [c for c in conds if c[0] and flips[c]] or [c for c in conds if flips[c]]
        quiet = [m for m, a in muts if a == ans]
        if not focal_pool or not quiet:
            continue
        focal = rng.choice(focal_pool)
        rel = rng.choice(flips[focal])
        anc = scm.ancestors(out) | {out}  # at or upstream of the readout
        quiet_anc = [m for m in quiet if m.node in anc]
        quiet_non = [m for m in quiet if m.node not in anc]
        irr = rng.choice(quiet_anc or quiet_non)  # an insensitive ancestor is the harder control; else the distractor
        break
    else:
        raise RuntimeError(f"S02 generator found no minimal pair for {tag}")

    ckey = {c: "+".join(c[0]) + f"={c[1]}" for c in conds if c[0]}
    iid = {c: f"i{k + 1}" for k, c in enumerate(salted_order(list(ckey), key=ckey.get, salt=f"{tag}/interventions"))}
    interventions = [_intervention(iid[c], list(c[0]), c[1]) for c in sorted(iid, key=iid.get)]
    qorder = salted_order(conds, key=lambda c: ckey.get(c, "baseline"), salt=f"{tag}/queries")
    qid = {c: f"q{k + 1:02d}" for k, c in enumerate(qorder)}
    pair_id = opaque("S02-pair", salt, partition, g, prefix="pair")
    tid, comp = var.topology_id, core.composition_id
    records = []
    for role, s, mut, locus in (("base", scm, None, None), ("relevant", rel.apply(scm), rel, "readout_or_ancestor"),
                                ("irrelevant", irr.apply(scm), irr,
                                 "ancestor_insensitive" if irr.node in anc else "non_ancestor")):
        a = answers(s)
        if role == "relevant" and a[focal] == ans[focal] or role == "irrelevant" and a != ans:
            raise AssertionError(f"S02 minimal pair broken for {tag}")
        rules = {n: s.gates[n].text(n) for n in s.nodes}
        eid = opaque("S02", salt, partition, g, role)
        queries, gqs = [], []
        for c in qorder:
            cid = iid[c] if c[0] else "baseline"
            queries.append({"query_id": qid[c], "condition_id": cid, "readout": {"kind": "node", "id": out},
                            "prediction_kind": "synthetic_choice", "candidates": ["0", "1"],
                            "effect_scale": "synthetic_boolean", "reference_frame": "not_applicable",
                            "question": f"Settled state of {out} (0 or 1) "
                                        + (f"under intervention {cid}." if c[0] else "at baseline (no intervention).")})
            strata = {"motif": core.name, "composition_id": comp, "topology_id": tid,
                      "depth": str(_bool_depth(s, c[0], out)), "n_interventions": str(len(c[0])),
                      "focal": str(c == focal).lower(), "pair_role": role,
                      "change": mut.change if mut else "none"}
            gqs.append(_gq(qid[c], pair_id, strata, ["accuracy"], categorical=str(a[c])))
        ep = _episode("S02", eid, _evidence(S02_SEMANTICS, rules, f"{tag}/rules"), interventions, queries)
        gold = _gold("S02", eid, partition, gqs, {"answer": "settled_boolean_state"}, pair_id)
        meta = {"family": "S02", "partition": partition, "index": g, "motif": core.name, "composition_id": comp,
                "topology_id": tid, "core_topology_id": topology_id(range(core.n), core.edges),
                "depth": _bool_depth(scm, (), out), "n_interventions": max(len(c[0]) for c in conds),
                "pair_id": pair_id, "pair_role": role, "focal_query_id": qid[focal],
                "mutation": mut.to_json() if mut else None, "mutation_locus": locus, "circuit": s.to_json(),
                "readout": out,
                "conditions": {iid[c]: {"targets": list(c[0]), "value": c[1]} for c in iid},
                "query_conditions": {qid[c]: (iid[c] if c[0] else "baseline") for c in conds}}
        records.append(_record("S02", ep, gold, meta))
    return records


# ---------------------------------------------------------------------------------------------- S03
@dataclass
class _S03Draw:
    var: GraphVariant
    family: AmbiguousLinearFamily
    slot_kinds: list[str]
    truth: tuple
    x: str
    y: str
    v: Fraction
    observations: list[Observation]
    prior_effects: dict
    ident: Any
    cls: str
    candidates: list[Experiment]


def _s03_draw(rng: random.Random, core: LinearCore, want: str) -> _S03Draw | None:
    var = rng.choice(linear_variants(core.name))
    names = _names(rng, var.n)
    coef, inter = _linear_instance(rng, var)
    base = _to_scm(var, names, coef, inter)
    x, y = names[core.roots[0]], names[core.sink]
    nedges = [(names[p], names[c]) for p, c in var.edges]
    on_path = sorted({(a, b) for p in directed_paths(nedges, x, y) for a, b in zip(p, p[1:])})
    off_path = sorted(set(nedges) - set(on_path))
    upstream = {x} | {p[0] for n in base.nodes for p in directed_paths(nedges, n, x)}  # x and its ancestors
    specs: list[tuple[str, tuple[str, ...]]] = [("edge_on_path", rng.choice(on_path))]
    second = rng.choice(("none", "intercept", "edge_off_path", "edge_on_path"))
    if second == "intercept":
        node = rng.choice(base.nodes)
        specs.append(("intercept_upstream" if node in upstream else "intercept", (node,)))
    elif second == "edge_off_path" and off_path:
        e = rng.choice(off_path)
        specs.append(("edge_upstream" if e[1] in upstream else "edge_off_path", e))
    elif second == "edge_on_path" and len(on_path) >= 2:
        specs.append(("edge_on_path", rng.choice([e for e in on_path if e != specs[0][1]])))
    symbols = rng.sample([f"u{k + 1}" for k in range(len(specs))], len(specs))
    slots = []
    for (kind, target), sym in zip(specs, symbols):
        if kind.startswith("intercept"):
            opts = tuple(sorted(rng.sample(INTERCEPTS, 2)))
        else:
            opts = tuple(sorted(rng.sample(EDGE_OPTIONS, 3 if rng.random() < 0.25 else 2)))
        slots.append(Slot(sym, "intercept" if kind.startswith("intercept") else "edge", target, opts))
    family = AmbiguousLinearFamily(base, tuple(slots))
    prior = family.assignments()
    # the target value avoids x's baseline under EVERY prior model, so choosing it reveals nothing about the truth
    x_base = {solve_numeric(family.model(a))[x] for a in prior}
    v = rng.choice([d for d in DO_VALUES if d not in x_base])
    target = ((x, v),)
    truth = rng.choice(prior)
    tmodel = family.model(truth)
    tbase = solve_numeric(tmodel)
    prior_eff = {a: target_effect(family.model(a), target, y) for a in prior}
    if len(set(prior_eff.values())) < 2:
        return None  # the unknowns must matter a priori, otherwise the range options would give the answer away
    seen_at_baseline = sorted(rng.sample(list(base.nodes), rng.randint(1, len(base.nodes))))
    observations = [Observation((), tuple((n, tbase[n]) for n in seen_at_baseline))]
    if rng.random() < 0.5:
        z = rng.choice([n for n in base.nodes if n != x])
        w = rng.choice(DO_VALUES)
        vals = solve_numeric(tmodel, {z: w})
        others = [n for n in base.nodes if n != z]
        measured = sorted(rng.sample(others, rng.randint(1, min(2, len(others)))))
        observations.append(Observation(((z, w),), tuple((n, vals[n]) for n in measured)))
    ident = identify(family, observations, target, y)
    cls = ("not_identifiable" if not ident.identifiable
           else "identifiable_unique" if len(ident.compatible) == 1 else "identifiable_ambiguous")
    if cls != want:
        return None
    done = {o.do for o in observations if o.do}
    pool = [Experiment(((z, w),), m) for z in base.nodes if z != x for w in CANDIDATE_VALUES
            if ((z, w),) not in done for m in base.nodes if m != z]
    dec = [e for e in pool if is_decisive(family, prior, e, target, y, prior_eff)]
    non = [e for e in pool if not is_decisive(family, prior, e, target, y, prior_eff)]
    # 3 candidates with distinct interventions: 1 (or, one time in three, 2) prior-decisive, the rest prior-non-decisive
    n_dec = 2 if rng.random() < 1 / 3 and len({e.do for e in dec}) >= 2 else 1
    picks: list[Experiment] = []
    for group, k in ((dec, n_dec), (non, 3 - n_dec)):
        for _ in range(k):
            avail = [e for e in group if all(e.do != p.do for p in picks)]
            if not avail:
                return None
            picks.append(rng.choice(avail))
    rng.shuffle(picks)
    return _S03Draw(var, family, [k for k, _ in specs], truth, x, y, v, observations, prior_eff, ident, cls, picks)


def _s03_episode(partition: str, index: int, salt: str) -> TaskRecord:
    rng = _rng(salt, "S03", partition, index)
    tag = f"{salt}/S03/{partition}/{index}"
    want = S03_CLASSES[index % len(S03_CLASSES)]
    cores = LINEAR_HOLDOUT[partition]
    core = LINEAR_CORES[cores[(index // len(S03_CLASSES)) % len(cores)]]
    for _ in range(2000):
        d = _s03_draw(rng, core, want)
        if d is not None:
            break
    else:
        raise RuntimeError(f"S03 generator could not realise {want} for {tag}")
    fam, ident, x, y = d.family, d.ident, d.x, d.y
    target = ((x, d.v),)
    slot_of = {(s.kind, s.target): s for s in fam.slots}

    # public rules with unknown symbols
    rules = {}
    for n in fam.base.nodes:
        s_int = slot_of.get(("intercept", (n,)))
        terms = [(p, slot_of[("edge", (p, n))].symbol if ("edge", (p, n)) in slot_of else c)
                 for p, c in fam.base.parents(n)]
        rules[n] = _linear_rule(n, s_int.symbol if s_int else fam.base.intercepts[n], terms)
    extra = [f"Unknown {s.symbol} takes exactly one of the values: {', '.join(fmt_exact(o) for o in s.options)}."
             for s in sorted(fam.slots, key=lambda s: s.symbol)]
    for o in d.observations:
        vals = ", ".join(f"{n} = {fmt_exact(val)}" for n, val in o.measured)
        extra.append(f"Observed exactly at baseline (no intervention): {vals}." if not o.do
                     else f"Observed exactly under do({_do_text(o.do)}): {vals}.")
    xids = [f"x{k + 1}" for k in range(len(d.candidates))]
    for xid, e in zip(xids, d.candidates):
        extra.append(f"Candidate experiment {xid}: apply intervention {xid}, do({_do_text(e.do)}), and measure "
                     f"{e.measure} exactly.")
    evidence = _evidence(S03_SEMANTICS.format(tol=f"{ABS_TOL:g}"), rules, f"{tag}/rules", extra)
    interventions = [_intervention("i1", [x], d.v)] + [_intervention(xid, [e.do[0][0]], e.do[0][1])
                                                       for xid, e in zip(xids, d.candidates)]

    values = sorted(set(d.prior_effects.values()))
    rng_opts = [f"[{fmt_exact(a)}, {fmt_exact(b)}]" for a, b in
                sorted([(a, a) for a in values] + list(itertools.combinations(values, 2)))]
    truth_range = f"[{fmt_exact(ident.low)}, {fmt_exact(ident.high)}]"
    post = [xid for xid, e in zip(xids, d.candidates)
            if is_decisive(fam, ident.compatible, e, target, y, ident.effects)]
    if ident.identifiable:
        exp_label, exp_alts = NO_EXPERIMENT, []
    else:
        exp_label, exp_alts = post[0], post[1:]  # >= 1 by construction (prior-decisive stays decisive)

    tid = d.var.topology_id
    circuit = opaque("S03-circuit", salt, partition, index, prefix="circ")
    common = {"motif": core.name, "topology_id": tid,
              "depth": str(_longest(directed_paths(fam.base.edges, x, y))), "n_interventions": "1",
              "identifiability": d.cls, "n_prior_models": str(len(d.prior_effects)),
              "n_compatible": str(len(ident.compatible)), "slot_kinds": "+".join(sorted(d.slot_kinds)),
              "prior_experiment": str(len(d.observations) > 1).lower()}
    q_base = {"condition_id": "i1", "readout": {"kind": "node", "id": y}}
    queries = [
        {"query_id": "q1", **q_base, "prediction_kind": "synthetic_choice", "candidates": list(IDENT_CLASSES),
         "effect_scale": "categorical", "reference_frame": "not_applicable",
         "question": f"Is the effect of i1 on {y} identifiable, i.e. equal under every assignment of the unknowns "
                     f"that reproduces all observations?"},
        {"query_id": "q2", **q_base, "prediction_kind": "synthetic_choice", "candidates": rng_opts,
         "effect_scale": "synthetic_linear_delta", "reference_frame": REFERENCE_FRAME,
         "question": f"Smallest closed interval [low, high] containing every value of the effect of i1 on {y} that is "
                     f"consistent with all supplied information ([v, v] when only one value is possible)."},
        {"query_id": "q3", **q_base, "prediction_kind": "synthetic_value", "effect_scale": "synthetic_linear_delta",
         "reference_frame": REFERENCE_FRAME, "equivalence_margin": ABS_TOL,
         "question": f"Exact value of the effect of i1 on {y} (value under i1 minus baseline value). Scored only "
                     f"when the effect is identifiable."},
        {"query_id": "q4", **q_base, "prediction_kind": "synthetic_choice", "candidates": xids + [NO_EXPERIMENT],
         "effect_scale": "categorical", "reference_frame": "not_applicable",
         "question": f"Which single candidate experiment ({', '.join(xids)}) would determine the effect of i1 on {y} "
                     f"whatever its exact result? Answer {NO_EXPERIMENT} if the supplied information already "
                     f"determines it. Every guaranteed-decisive candidate is accepted; a candidate that could leave "
                     f"the effect undetermined is wrong."},
    ]
    value = next(iter(ident.effects.values()))
    gqs = [
        _gq("q1", circuit, {**common, "role": "identifiability"}, ["accuracy"],
            categorical="identifiable" if ident.identifiable else "not_identifiable"),
        _gq("q2", circuit, {**common, "role": "range"}, ["accuracy"], categorical=truth_range),
        _gq("q3", circuit, {**common, "role": "value"}, ["exact_within_abs_tol", "abs_error"],
            point=_num(value) if ident.identifiable else None,
            reason=None if ident.identifiable else "not_identifiable"),
        _gq("q4", circuit, {**common, "role": "experiment"}, ["accuracy"], categorical=exp_label,
            alternatives=exp_alts),
    ]
    eid = opaque("S03", salt, partition, index)
    ep = _episode("S03", eid, evidence, interventions, queries)
    gold = _gold("S03", eid, partition, gqs, {"abs_tol": ABS_TOL}, circuit)
    meta = {"family": "S03", "partition": partition, "index": index, "motif": core.name, "topology_id": tid,
            "core_topology_id": topology_id(range(core.n), core.edges),
            "depth": _longest(directed_paths(fam.base.edges, x, y)), "n_interventions": 1,
            "identifiability": d.cls, "circuit_id": circuit,
            "circuit": {"nodes": list(fam.base.nodes),
                        "intercepts": {n: str(v) for n, v in fam.base.intercepts.items()},
                        "edges": [[p, c, str(w)] for (p, c), w in fam.base.edges.items()]},
            "slots": [s.to_json() for s in fam.slots], "slot_kinds": d.slot_kinds,
            "truth": [str(t) for t in d.truth], "target": {"do": [[x, str(d.v)]], "readout": y},
            "observations": [o.to_json() for o in d.observations],
            "compatible": [[str(t) for t in a] for a in ident.compatible],
            "effects": {"|".join(map(str, a)): str(e) for a, e in ident.effects.items()},
            "candidates": {xid: {**e.to_json(), "decisive": xid in post} for xid, e in zip(xids, d.candidates)}}
    return _record("S03", ep, gold, meta)


# ---------------------------------------------------------------------------------------------- entry point
def generate(family: str, partition: str, n_episodes: int, seed_salt: str = SEED_SALT) -> list[TaskRecord]:
    """Deterministically generate ``n_episodes`` episodes of ``family`` for ``partition`` (see module docstring).

    S02 episodes come in minimal-pair triples (base, relevant, irrelevant); the last triple is truncated when
    ``n_episodes`` is not a multiple of 3.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown synthetic family {family!r}")
    if partition not in PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    if n_episodes < 0:
        raise ValueError("n_episodes must be >= 0")
    check_holdout()
    if family == "S01":
        return [_s01_episode(partition, i, seed_salt) for i in range(n_episodes)]
    if family == "S02":
        out: list[TaskRecord] = []
        for g in range(math.ceil(n_episodes / 3)):
            out += _s02_group(partition, g, seed_salt)
        return out[:n_episodes]
    return [_s03_episode(partition, i, seed_salt) for i in range(n_episodes)]
