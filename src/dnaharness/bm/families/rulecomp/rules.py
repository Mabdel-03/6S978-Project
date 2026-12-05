"""Family B's rule grammar, its leak diagnostics, and the construction that makes every shortcut
reader score chance.

### What has to be impossible

Family B asks whether a model can combine facts it must read from an embedding with a predicate it
is told in words, and then do so for *combinations it has never seen*. For a correct answer to be
evidence of composition, every reader that skips part of the problem must be at chance:

  1. *per rule*      a reader of the rule text alone       -> accept/reject exactly balanced per rule
  2. *per protein*   a reader of the embedding alone       -> each protein exactly b accept / b reject
  3. *per config*    a reader of only SOME of the rule's    -> within each rule, accept items spread evenly
                     properties                               over the accepting configurations, and
                                                              reject items over the rejecting ones

(1) and (2) are logically independent -- neither implies the other -- so they are satisfied jointly
by tiling the corpus out of *blocks* (see the construction section). (3) is the one measured last
and found missing: with real property base rates (2.7% - 30%), a reader of ONE property that knows
the rule scored 0.87 on a corpus built without it, for `and`, `or` and `xor` alike, because the
reject side of every rule was drawn from a pool dominated by one configuration. With configurations
balanced, the ceiling of a reader that skips any property is exactly computable per rule
(`subset_ceiling`): 0.5 for `xor`, 5/6 for `and`/`or` -- the latter irreducible, since a conjunct
always has perfect recall on the accept class.

### Nested rules are the depth axis

A rule is a binary tree whose internal nodes are `and` / `or` / `xor` and whose leaves are
(possibly negated) properties, each property at most once. Depth-1 rules are the in-distribution
composition; depth-2 rules (three leaves) are held out, so a model that learned the primitives and
one level of combination must recurse to answer. That is also the axis along which a recursive
harness (an RLM issuing one sub-call per leaf) or more inference-time compute should help.

### Unknown is a third value, deliberately

Absence of an annotation is not absence of a property. A protein whose property is *predicted* but
not experimentally confirmed is UNKNOWN, and `evaluate` refuses to guess for it: such proteins are
excluded from Tier-1 rules rather than silently counted as negatives. That exclusion keeps the
headline independent of sequence-based predictors -- the flaw that made GO-GPT fatal to the goprot
family, where the "text" input was itself a sequence model.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

UNKNOWN = None                      # a property value that is neither True nor False
OPS = ("and", "or", "xor")
PropValues = Mapping[str, Optional[bool]]
OP_WORDS = {"and": "ALL of the following hold",
            "or": "AT LEAST ONE of the following holds",
            "xor": "EXACTLY ONE of the following holds"}


@dataclass(frozen=True, order=True)
class Term:
    prop: str
    negated: bool = False

    def __str__(self) -> str:
        return f"{'!' if self.negated else ''}{self.prop}"

    def value(self, props: PropValues) -> Optional[bool]:
        v = props.get(self.prop, UNKNOWN)
        return UNKNOWN if v is UNKNOWN else (not v if self.negated else bool(v))


def _node_key(n) -> tuple:
    """Canonical child order. Terms first, by (prop, negated) -- the order every flat rule already
    used, so no existing rule_id changes -- then nested rules by their own id."""
    return (0, n.prop, n.negated) if isinstance(n, Term) else (1, n.rule_id)


@dataclass(frozen=True)
class Rule:
    """A boolean predicate: an operator over >= 2 children, each a `Term` or a nested `Rule`.

    Children are stored in canonical order, so one logical rule has one `rule_id` however it was
    built -- held-out-rule splits key on that string. A property may appear at most once in the
    whole tree."""
    op: str
    terms: Tuple[Union[Term, "Rule"], ...]

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"op must be one of {OPS}, got {self.op!r}")
        if len(self.terms) < 2:
            raise ValueError(f"a rule needs >= 2 terms, got {len(self.terms)}")
        props = [t.prop for t in _leaves(self)]
        if len(set(props)) != len(props):
            raise ValueError(f"a rule may not use a property twice: {props}")
        ordered = tuple(sorted(self.terms, key=_node_key))
        if ordered != tuple(self.terms):
            object.__setattr__(self, "terms", ordered)

    @property
    def leaves(self) -> Tuple[Term, ...]:
        return tuple(_leaves(self))

    @property
    def arity(self) -> int:
        """Number of leaves (properties), not of direct children."""
        return len(self.leaves)

    @property
    def depth(self) -> int:
        return 1 + max((c.depth if isinstance(c, Rule) else 0) for c in self.terms)

    @property
    def props(self) -> Tuple[str, ...]:
        return tuple(t.prop for t in self.leaves)

    @property
    def rule_id(self) -> str:
        return f"{self.op}({','.join(str(c) if isinstance(c, Term) else c.rule_id for c in self.terms)})"

    @property
    def combo(self) -> str:
        """The held-out-combination key: the tree's operators and property SET, negations removed.
        Two rules differing only in a negation test the same combination of facts, so holding out
        one while training on the other would not be a held-out combination at all."""
        parts = sorted(c.prop if isinstance(c, Term) else f"({c.combo})" for c in self.terms)
        return f"{self.op}:{'+'.join(parts)}"

    def evaluate(self, props: PropValues) -> Optional[bool]:
        """`True`/`False`, or UNKNOWN if any leaf it needs is unknown.

        Short-circuiting is deliberately NOT used: `and` with one False and one unknown is False in
        three-valued logic, but accepting that here would let an item's answer depend on a property
        we never verified. The item is dropped instead."""
        vals = [c.value(props) if isinstance(c, Term) else c.evaluate(props) for c in self.terms]
        if any(v is UNKNOWN for v in vals):
            return UNKNOWN
        return _apply(self.op, vals)

    def evaluate_config(self, config: Mapping[str, bool]) -> bool:
        """`evaluate` over a complete assignment of leaf values (no unknowns)."""
        v = self.evaluate(config)
        if v is UNKNOWN:
            raise ValueError(f"incomplete config for {self.rule_id}: {dict(config)}")
        return v

    def text(self, phrasing: Mapping[str, Tuple[str, str]]) -> str:
        """One-line natural-language form for a FLAT rule. `phrasing[prop] = (positive, negative)`.
        Nested rules have no unambiguous one-line English form; use `outline`."""
        if self.depth > 1:
            raise ValueError(f"{self.rule_id} is nested; use outline() for an unambiguous rendering")
        parts = [phrasing[t.prop][1 if t.negated else 0] for t in self.terms]
        if self.op == "and":
            return " and ".join(parts) if len(parts) == 2 else ", ".join(parts[:-1]) + ", and " + parts[-1]
        if self.op == "or":
            return " or ".join(parts) if len(parts) == 2 else ", ".join(parts[:-1]) + ", or " + parts[-1]
        return "exactly one of the following holds: " + "; ".join(parts)

    def outline(self, phrase: Callable[[Term], str], indent: int = 0) -> List[str]:
        """An indented outline -- the unambiguous rendering used in every instruction, flat or
        nested, so the FORMAT of the criterion never differs between in-distribution and held-out
        items; only its content does.

            ALL of the following hold:
              - it is secreted
              - EXACTLY ONE of the following holds:
                  - it has a signal peptide
                  - it is glycosylated
        """
        pad = "  " * indent
        out = [f"{pad}{OP_WORDS[self.op]}:"]
        for c in self.terms:
            if isinstance(c, Term):
                out.append(f"{pad}  - {phrase(c)}")
            else:
                sub = c.outline(phrase, indent + 2)
                out.append(f"{pad}  - {sub[0].strip()}")
                out += sub[1:]
        return out


@dataclass(frozen=True)
class Atom:
    """A single-property question ("does this protein have a signal peptide?"), shaped like a `Rule`
    so the same balanced construction builds the extraction split. The answer is the property's value.

    Atoms are the in-distribution pieces every composition is built from: a model post-trained on them
    has seen every fact type, and every OOD split asks only for new combinations of those facts."""
    prop: str
    op: str = "and"

    @property
    def terms(self) -> Tuple[Term, ...]:
        return (Term(self.prop),)

    @property
    def leaves(self) -> Tuple[Term, ...]:
        return self.terms

    @property
    def props(self) -> Tuple[str, ...]:
        return (self.prop,)

    arity = 1
    depth = 0

    @property
    def rule_id(self) -> str:
        return f"is({self.prop})"

    @property
    def combo(self) -> str:
        return f"atom:{self.prop}"

    def evaluate(self, props: PropValues) -> Optional[bool]:
        return Term(self.prop).value(props)

    def evaluate_config(self, config: Mapping[str, bool]) -> bool:
        return bool(config[self.prop])

    def outline(self, phrase: Callable[[Term], str], indent: int = 0) -> List[str]:
        return [f"{'  ' * indent}{phrase(Term(self.prop))}"]


def _leaves(node) -> List[Term]:
    if isinstance(node, Term):
        return [node]
    out: List[Term] = []
    for c in node.terms:
        out += _leaves(c)
    return out


def _apply(op: str, vals: Sequence[bool]) -> bool:
    if op == "and":
        return all(vals)
    if op == "or":
        return any(vals)
    return sum(bool(v) for v in vals) == 1          # xor == "exactly one"; binary nodes make it parity


def enumerate_rules(props: Sequence[str], *, ops: Sequence[str] = OPS, arity: int = 2,
                    negations: bool = True) -> List[Rule]:
    """Every canonical FLAT rule of the given arity over `props`. Deduplicated by `rule_id`."""
    out: Dict[str, Rule] = {}
    for combo in itertools.combinations(sorted(props), arity):
        neg_space = itertools.product([False, True], repeat=arity) if negations else [(False,) * arity]
        for negs in neg_space:
            terms = tuple(Term(p, n) for p, n in zip(combo, negs))
            for op in ops:
                r = Rule(op, terms)
                out[r.rule_id] = r
    return [out[k] for k in sorted(out)]


def enumerate_nested(props: Sequence[str], *, ops: Sequence[str] = OPS, negations: bool = True,
                     where: Optional[Callable[[Tuple[str, str, str]], bool]] = None) -> List[Rule]:
    """Every canonical depth-2 binary rule over three distinct properties: `op1(x, op2(y, z))`.

    `where(props)` filters the property triple (e.g. "at least one location"). The count grows as
    C(n,3) x 3 placements x 2^3 negations x |ops|^2, so callers sample from it rather than use all."""
    out: Dict[str, Rule] = {}
    for trip in itertools.combinations(sorted(props), 3):
        if where is not None and not where(trip):
            continue
        for outer in trip:                                   # which property sits at the top level
            inner = tuple(p for p in trip if p != outer)
            negs = itertools.product([False, True], repeat=3) if negations else [(False,) * 3]
            for nx, ny, nz in negs:
                for o1 in ops:
                    for o2 in ops:
                        r = Rule(o1, (Term(outer, nx), Rule(o2, (Term(inner[0], ny), Term(inner[1], nz)))))
                        out[r.rule_id] = r
    return [out[k] for k in sorted(out)]


def parse_rule(rule_id: str):
    """Inverse of `rule_id`, nested, flat or atom, so a rule can round-trip through a parquet column."""
    s = rule_id.replace(" ", "")
    if s.startswith("is(") and s.endswith(")") and "," not in s and s.count("(") == 1:
        return Atom(s[3:-1])
    node, pos = _parse(s, 0)
    if pos != len(s) or not isinstance(node, Rule):
        raise ValueError(f"malformed rule_id {rule_id!r}")
    return node


def _parse(s: str, i: int):
    j = i
    while j < len(s) and s[j] not in "(),":
        j += 1
    name = s[i:j]
    if not name:
        raise ValueError(f"empty token at {i} in {s!r}")
    if j < len(s) and s[j] == "(":
        j += 1
        children = []
        while True:
            child, j = _parse(s, j)
            children.append(child)
            if j >= len(s):
                raise ValueError(f"unterminated rule in {s!r}")
            if s[j] == ",":
                j += 1
                continue
            if s[j] == ")":
                j += 1
                break
            raise ValueError(f"unexpected {s[j]!r} at {j} in {s!r}")
        return Rule(name, tuple(children)), j
    return (Term(name[1:], True) if name.startswith("!") else Term(name, False)), j


def configs(rule: Rule) -> Tuple[List[Tuple[bool, ...]], List[Tuple[bool, ...]]]:
    """(accepting, rejecting) assignments of the rule's leaf PROPERTY values, in `rule.props` order.

    These are property values, not term values: `and(!a, b)` accepts (a=False, b=True)."""
    acc, rej = [], []
    for vals in itertools.product([True, False], repeat=rule.arity):
        (acc if rule.evaluate_config(dict(zip(rule.props, vals))) else rej).append(vals)
    return acc, rej


def subset_ceiling(rule: Rule) -> Dict[str, object]:
    """The best balanced accuracy any reader can reach while ignoring at least one of the rule's
    properties, assuming configurations are balanced within accept and within reject.

    Computed exactly by enumeration: for each proper subset S of the leaves, a reader seeing only S
    predicts the better label in each S-cell, scoring 0.5 * sum_s max(P(s|accept), P(s|reject)).
    `and(a,b)` -> 5/6 (irreducible: a conjunct has perfect recall on accept). `xor(a,b)` -> 0.5 (no
    proper subset carries any information). The returned `subset` is the best one to skip TO."""
    acc, rej = configs(rule)
    k = rule.arity
    best, best_s = 0.5, ()
    for size in range(1, k):
        for S in itertools.combinations(range(k), size):
            ca: Dict[tuple, float] = {}
            cr: Dict[tuple, float] = {}
            for c in acc:
                key = tuple(c[i] for i in S)
                ca[key] = ca.get(key, 0.0) + 1.0 / len(acc)
            for c in rej:
                key = tuple(c[i] for i in S)
                cr[key] = cr.get(key, 0.0) + 1.0 / len(rej)
            val = 0.5 * sum(max(ca.get(x, 0.0), cr.get(x, 0.0)) for x in set(ca) | set(cr))
            if val > best + 1e-12:
                best, best_s = val, tuple(rule.props[i] for i in S)
    return {"ceiling": best, "subset": best_s, "n_accept_configs": len(acc), "n_reject_configs": len(rej)}


# ----------------------------------------------------------------------------- leak diagnostics

def single_property_determination(rule: Rule, props_by_item: Sequence[PropValues]) -> Dict[str, float]:
    """For each property in the rule, how well that property ALONE predicts the rule's answer on
    this pool. A value near 1.0 means the rule has collapsed back to property extraction and tests
    no composition at all -- an `or` over two rare properties is the usual culprit.

    The score is **balanced** accuracy (the mean of the two class recalls), not raw agreement, and
    that choice matters. On a pool that is 90% accept, a property that is constant -- carrying no
    information whatever -- agrees with the answer 90% of the time, so raw agreement would report it
    as nearly determinative and this diagnostic would fire on base rate instead of on determination.
    Base-rate guessability is a different quantity with its own function (`answer_base_rates`), and
    conflating the two would make both unreadable. Balanced accuracy is 0.5 for any constant
    property at any base rate.

    **The threshold must sit well above an arity-dependent floor.** For a 2-term `and` or `or` over
    independent, balanced properties, each term's balanced accuracy is exactly 5/6 = 0.833 by
    arithmetic -- for `and`, one conjunct has perfect recall on the accept class and 2/3 on the
    reject class -- and the rule has not collapsed at all. (`xor` sits at 0.5, since neither term
    alone says anything.) So a plausible-looking cutoff of 0.80 would reject every well-formed
    conjunctive rule in the family. Use ~0.95, and read this number against the floor for the
    operator, not against 0.5.

    Reported per property, plus `max` (the number to threshold) and `raw_max` for comparison."""
    rows = [(p, rule.evaluate(p)) for p in props_by_item]
    rows = [(p, y) for p, y in rows if y is not UNKNOWN]
    out: Dict[str, float] = {}
    raw: Dict[str, float] = {}
    for term in rule.leaves:
        usable = [(term.value(p), bool(y)) for p, y in rows if term.value(p) is not UNKNOWN]
        pos = [v for v, y in usable if y]
        neg = [v for v, y in usable if not y]
        if not pos or not neg:
            out[term.prop] = raw[term.prop] = float("nan")
            continue
        # recall of each class under "predict accept iff the property holds", and under its negation
        tpr = sum(1 for v in pos if v) / len(pos)
        tnr = sum(1 for v in neg if not v) / len(neg)
        out[term.prop] = max((tpr + tnr) / 2, ((1 - tpr) + (1 - tnr)) / 2)
        agree = sum(1 for v, y in usable if bool(v) == y) / len(usable)
        raw[term.prop] = max(agree, 1.0 - agree)
    finite = [v for k, v in out.items() if v == v]
    out["max"] = max(finite) if finite else float("nan")
    finite_raw = [v for v in raw.values() if v == v]
    out["raw_max"] = max(finite_raw) if finite_raw else float("nan")
    out["n"] = float(len(rows))
    return out


def property_correlations(props: Sequence[str], props_by_item: Sequence[PropValues]) -> Dict[str, float]:
    """|phi| (Matthews) between every pair of properties on the pool.

    Near-equivalent properties make a k=2 rule effectively k=1: a signal peptide and a secreted
    location are the documented example. Keyed `"a|b"` with a < b."""
    out: Dict[str, float] = {}
    for a, b in itertools.combinations(sorted(props), 2):
        n11 = n10 = n01 = n00 = 0
        for p in props_by_item:
            va, vb = p.get(a, UNKNOWN), p.get(b, UNKNOWN)
            if va is UNKNOWN or vb is UNKNOWN:
                continue
            if va and vb:
                n11 += 1
            elif va and not vb:
                n10 += 1
            elif vb:
                n01 += 1
            else:
                n00 += 1
        den = ((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)) ** 0.5
        out[f"{a}|{b}"] = abs((n11 * n00 - n10 * n01) / den) if den else float("nan")
    return out


def answer_base_rates(rules: Sequence[Rule], props_by_item: Sequence[PropValues]) -> Dict[str, float]:
    """P(accept) for each rule over the pool, BEFORE balancing.

    After `assign` every rule is exactly 50/50, so this is not a leak measurement -- it is the
    feasibility measurement that decides whether a rule can be balanced at all. A rule accepting 2%
    of the pool has too few accept candidates to fill its half, and `assign` will say so."""
    out = {}
    for r in rules:
        ys = [r.evaluate(p) for p in props_by_item]
        ys = [y for y in ys if y is not UNKNOWN]
        out[r.rule_id] = (sum(bool(y) for y in ys) / len(ys)) if ys else float("nan")
    return out


# ----------------------------------------------------------------------- the double-balanced assign
#
# The corpus is tiled out of BLOCKS, which is what makes both invariants hold by construction rather
# than by a solver's say-so. One block is two rules and two proteins:
#
#     (r, p, accept)   (r, q, reject)        rule  r : 1 accept, 1 reject
#     (r', p, reject)  (r', q, accept)       rule  r': 1 accept, 1 reject
#                                            protein p: 1 accept, 1 reject
#                                            protein q: 1 accept, 1 reject
#
# so a block is balanced in BOTH dimensions at once, and therefore so is any union of blocks. That
# is the point of the construction: the invariants are closed under union, so the corpus cannot be
# assembled into an unbalanced state, and growing or trimming it by whole blocks cannot break them.
#
# Two earlier designs were wrong, and both are recorded because each looked right:
#
# 1. Two max-flows, one per label, with per-rule capacities fixed in advance. Capacities were handed
#    to rules in index order, including to rules with no candidate protein on one side, so
#    feasibility was not monotone in the size parameter -- measured on an 8-protein, 60-rule pool,
#    b=1 FAILED while b=4, b=8 and b=12 all succeeded. Any bisection over the size is then
#    meaningless. Worse, a shortfall left a partially filled corpus that passed a per-rule spot
#    check while being globally unbalanced (60 accept, 4 reject).
# 2. Blocks, but paired by a blind circulant on the protein list. A block needs two proteins that
#    some rule separates, and a pool with repeated property combinations contains pairs that no rule
#    separates at all -- 64 proteins over 16 distinct combinations fail on 1 pair in 16. Pairing has
#    to run on the compatibility graph, not on the index.


@dataclass(frozen=True)
class Item:
    rule_id: str
    protein: str
    answer: bool                # True = accept


@dataclass(frozen=True)
class Block:
    """The unit of construction: two rules, two proteins, four items, balanced both ways."""
    r_acc: str                  # the rule that ACCEPTS p and rejects q
    r_rej: str                  # the rule that REJECTS p and accepts q
    p: str
    q: str

    def items(self) -> List[Item]:
        return [Item(self.r_acc, self.p, True), Item(self.r_acc, self.q, False),
                Item(self.r_rej, self.p, False), Item(self.r_rej, self.q, True)]


@dataclass
class Assignment:
    """The result of `assign`.

    `items` is always VALID -- every rule and every protein in it is exactly balanced, because it is
    a union of blocks. `shortfall` says only that the requested *size* was not reached, naming the
    proteins that fell short of `b` blocks and by how much. A caller may use a short corpus; what it
    may not do is assume every protein carries the same number of items, which is why the deficit is
    reported per protein rather than as a single flag.

    (The flow-based predecessor returned items that were genuinely unbalanced on a shortfall, so it
    had to return nothing. Blocks need no such rule: a partial tiling is still balanced.)"""
    items: List[Item]
    per_rule: Dict[str, Tuple[int, int]]        # rule_id -> (n_accept, n_reject)
    per_protein: Dict[str, Tuple[int, int]]
    requested: int
    shortfall: Dict[str, int]                   # protein -> missing blocks; empty when b was met
    blocks: List[Block] = field(default_factory=list)
    n_proteins: int = 0                         # eligible proteins the tiling used
    n_proteins_dropped: int = 0                 # fewer than b accepting or b rejecting rules

    @property
    def ok(self) -> bool:
        return not self.shortfall

    @property
    def blocks_per_protein(self) -> Dict[str, int]:
        return {p: a for p, (a, _r) in self.per_protein.items()}

    def check(self, b: Optional[int] = None) -> None:
        """Re-derive the invariants from `items` alone, so the construction is trusted for size only
        and never for correctness.

        Always checked: every rule balanced, every protein balanced, no (rule, protein) pair twice.
        With `b`, also that every protein reached `b` of each -- the exact-size claim."""
        acc: Dict[str, List[int]] = {}
        prot: Dict[str, List[int]] = {}
        for it in self.items:
            acc.setdefault(it.rule_id, [0, 0])[0 if it.answer else 1] += 1
            prot.setdefault(it.protein, [0, 0])[0 if it.answer else 1] += 1
        for rid, (a, r) in acc.items():
            if a != r:
                raise AssertionError(f"rule {rid} is {a} accept / {r} reject, not balanced")
        for p, (a, r) in prot.items():
            if a != r:
                raise AssertionError(f"protein {p} is {a} accept / {r} reject, not balanced")
            if b is not None and a != b:
                raise AssertionError(f"protein {p} has {a} accept / {r} reject, expected {b}/{b}")
        if len({(it.rule_id, it.protein) for it in self.items}) != len(self.items):
            raise AssertionError("a (rule, protein) pair was emitted twice")


def eligible_proteins(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues],
                      b: int) -> List[str]:
    """Proteins that at least `b` rules accept AND at least `b` rules reject.

    Necessary, because a protein needs `b` distinct accepting rules and `b` distinct rejecting rules
    to fill its side of `b` blocks without repeating a (rule, protein) pair. It also makes a fact
    about the design explicit: with a SINGLE rule no protein is ever eligible, since a protein has
    one answer under one rule. Per-protein balance is achievable only across a *set* of rules, which
    is why the design has every protein appear under several of them -- the invariant is not a
    sampling nicety, it is what forces the rule to matter to the answer."""
    out = []
    for p, vals in props_by_protein.items():
        a = n = 0
        for r in rules:
            y = r.evaluate(vals)
            if y is True:
                a += 1
            elif y is False:
                n += 1
        if a >= b and n >= b:
            out.append(p)
    return sorted(out)


def _block_rules(p, q, acc, rej, used, key_acc, key_rej, rng):
    """Two rules forming a block on (p, q): one accepting p and rejecting q, one the other way,
    neither already paired with either protein. Ordered by `key_acc` / `key_rej` -- configuration
    deficit first when configurations are balanced, then rule load, so no rule carries the corpus."""
    a_pq = [r for r in acc[p] if r in rej[q] and (r, p) not in used and (r, q) not in used]
    r_pq = [r for r in rej[p] if r in acc[q] and (r, p) not in used and (r, q) not in used]
    if not a_pq or not r_pq:
        return None
    rng.shuffle(a_pq)
    rng.shuffle(r_pq)
    a_pq.sort(key=key_acc)
    r_pq.sort(key=key_rej)
    for r_acc in a_pq:
        for r_rej in r_pq:
            if r_rej != r_acc:
                return r_acc, r_rej
    return None


def assign(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues], *, b: int = 2,
           seed: int = 0, proteins: Optional[Sequence[str]] = None,
           balance_configs: bool = False, config_weight: float = float("inf")) -> Assignment:
    """Tile a corpus in which every rule and every protein is exactly balanced.

    Each eligible protein is aimed at `b` accept and `b` reject items, giving
    `2 * b * n_eligible` items when the pool allows it. Proteins that cannot supply both sides are
    dropped up front (`eligible_proteins`): a real pool always contains some protein that every rule
    accepts, and demanding its inclusion would make every request infeasible.

    Pairing is a greedy b-matching on the COMPATIBILITY graph -- an edge exists only where some rule
    separates the two proteins -- because two proteins with identical property values admit no block
    at all. Each step either emits a block or retires a protein that has run out of partners, so it
    terminates; `shortfall` names any protein left below `b`.

    `seed` fixes the protein order and the rule choice inside each block. Without it the first rules
    in index order would carry the whole corpus.

    `balance_configs` (default OFF; superseded by `assign_config_balanced`, which builds slot-first
    and is what every v3 corpus uses) attempts invariant 3 greedily. Within each rule it steers accept items evenly
    over the accepting leaf configurations and reject items over the rejecting ones, by preferring,
    for each protein pair, the rules whose configurations that pair would fill are most under-filled.
    Without it the reject side of a rule mirrors the pool, which real base rates make lopsided, and a
    reader of one property scored 0.87. It is a greedy preference, not a hard constraint -- the
    blocks still carry invariants 1 and 2 exactly -- so its effect is MEASURED, by
    `realized_shortcut_ceiling`, rather than assumed."""
    pool = {p: props_by_protein[p] for p in (proteins if proteins is not None else props_by_protein)}
    prots = eligible_proteins(rules, pool, b)
    n_dropped = len(pool) - len(prots)
    rng = random.Random(seed)
    rng.shuffle(prots)
    requested = 2 * b * len(prots)
    if not rules or len(prots) < 2:
        why = "no rules given" if not rules else f"{len(prots)} eligible proteins, need >= 2"
        return Assignment([], {}, {}, requested, {f"__pool__ ({why})": b},
                          n_proteins=len(prots), n_proteins_dropped=n_dropped)

    acc = {p: {r.rule_id for r in rules if r.evaluate(pool[p]) is True} for p in prots}
    rej = {p: {r.rule_id for r in rules if r.evaluate(pool[p]) is False} for p in prots}
    rank = {p: i for i, p in enumerate(prots)}          # the seeded order, used for tie-breaks
    need = {p: b for p in prots}
    used: set = set()
    load: Dict[str, int] = {r.rule_id: 0 for r in rules}
    blocks: List[Block] = []

    by_id = {r.rule_id: r for r in rules}
    n_cfg = {rid: tuple(len(x) for x in configs(r)) for rid, r in by_id.items()}
    cfg_cache: Dict[Tuple[str, str], Tuple[bool, ...]] = {}
    cfg_load: Dict[Tuple[str, bool, Tuple[bool, ...]], int] = {}
    side_tot: Dict[Tuple[str, bool], int] = {}

    def cfg(prot: str, rid: str) -> Tuple[bool, ...]:
        key = (prot, rid)
        c = cfg_cache.get(key)
        if c is None:
            c = cfg_cache[key] = tuple(bool(pool[prot][x]) for x in by_id[rid].props)
        return c

    def excess(rid: str, ans: bool, c: Tuple[bool, ...]) -> float:
        nc = n_cfg[rid][0 if ans else 1]
        return cfg_load.get((rid, ans, c), 0) - side_tot.get((rid, ans), 0) / max(nc, 1)

    def keys_for(p: str, q: str):
        """`config_weight` trades configuration balance against spread over rules: infinite means
        configuration deficit first and load only as a tie-break; finite means load + w * deficit,
        both in units of items."""
        if not balance_configs:
            return (lambda r: load[r]), (lambda r: load[r])
        ea = lambda r: excess(r, True, cfg(p, r)) + excess(r, False, cfg(q, r))      # noqa: E731
        er = lambda r: excess(r, False, cfg(p, r)) + excess(r, True, cfg(q, r))      # noqa: E731
        if config_weight == float("inf"):
            return (lambda r: (ea(r), load[r])), (lambda r: (er(r), load[r]))
        w = config_weight
        return (lambda r: load[r] + w * ea(r)), (lambda r: load[r] + w * er(r))

    while True:
        active = [p for p in prots if need[p] > 0]
        if len(active) < 2:
            break
        p = min(active, key=lambda x: (-need[x], rank[x]))
        placed = False
        for q in sorted((x for x in active if x != p), key=lambda x: (-need[x], rank[x])):
            ka, kr = keys_for(p, q)
            got = _block_rules(p, q, acc, rej, used, ka, kr, rng)
            if got is None:
                continue
            r_acc, r_rej = got
            blocks.append(Block(r_acc=r_acc, r_rej=r_rej, p=p, q=q))
            for rid, prot, ans in ((r_acc, p, True), (r_acc, q, False), (r_rej, p, False), (r_rej, q, True)):
                used.add((rid, prot))
                load[rid] += 1
                c = cfg(prot, rid)
                cfg_load[(rid, ans, c)] = cfg_load.get((rid, ans, c), 0) + 1
                side_tot[(rid, ans)] = side_tot.get((rid, ans), 0) + 1
            need[p] -= 1
            need[q] -= 1
            placed = True
            break
        if not placed:
            need[p] = 0                                  # no partner left: retire it

    items = [it for bl in blocks for it in bl.items()]
    per_rule: Dict[str, List[int]] = {}
    per_prot: Dict[str, List[int]] = {}
    for it in items:
        per_rule.setdefault(it.rule_id, [0, 0])[0 if it.answer else 1] += 1
        per_prot.setdefault(it.protein, [0, 0])[0 if it.answer else 1] += 1
    shortfall = {p: b - per_prot.get(p, [0, 0])[0] for p in prots
                 if per_prot.get(p, [0, 0])[0] < b}
    return Assignment(items=items, per_rule={k: (v[0], v[1]) for k, v in per_rule.items()},
                      per_protein={k: (v[0], v[1]) for k, v in per_prot.items()},
                      requested=requested, shortfall=shortfall, blocks=blocks,
                      n_proteins=len(prots), n_proteins_dropped=n_dropped)


def max_feasible_b(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues], *,
                   b_max: int = 8, seed: int = 0) -> int:
    """The largest `b` every eligible protein can reach, by a downward scan rather than a bisection.

    A scan, deliberately: the flow-based predecessor was not monotone in its size parameter, and
    while the block construction has no reason to behave that way, a scan does not rest on the
    assumption. At most `b_max` tilings, each cheap. 0 means no fully balanced corpus exists."""
    for b in range(int(b_max), 0, -1):
        if assign(rules, props_by_protein, b=b, seed=seed).ok:
            return b
    return 0


def drop_unbalanceable(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues],
                       *, min_per_label: int = 1) -> Tuple[List[Rule], Dict[str, Tuple[int, int]]]:
    """Rules with at least `min_per_label` candidate proteins on BOTH sides, and the counts for all.

    A rule that no protein accepts can never appear in a block, so filtering first keeps `assign`'s
    shortfall report about real near-misses rather than about rules that were never usable."""
    keep, counts = [], {}
    for r in rules:
        a = n = 0
        for p in props_by_protein.values():
            y = r.evaluate(p)
            if y is UNKNOWN:
                continue
            a, n = (a + 1, n) if y else (a, n + 1)
        counts[r.rule_id] = (a, n)
        if a >= min_per_label and n >= min_per_label:
            keep.append(r)
    return keep, counts


def evaluable_fraction(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues]) -> float:
    """Share of (rule, protein) cells with a known answer. Low values mean the `unknown` exclusion is
    eating the pool, which is the cost of refusing to treat 'not annotated' as 'absent'."""
    cells: Iterable[Tuple[Rule, PropValues]] = itertools.product(rules, props_by_protein.values())
    n = known = 0
    for r, p in cells:
        n += 1
        known += r.evaluate(p) is not UNKNOWN
    return known / n if n else float("nan")


# ------------------------------------------------------------------- columnar pool-scale statistics

class Table:
    """A columnar three-valued property table, for statistics over the whole pool.

    `Rule.evaluate` above is the reference implementation and remains the only *definition* of the
    semantics. This class recomputes the same values with numpy, because the scalar path does not
    scale to the build: 504 Tier-1 rules over 64,112 pool proteins is >32 million dict lookups per
    pass, the build makes three such passes, and the first attempt at it was killed by the login
    node's watchdog before printing a line. `tests/test_bm_rulecomp_data.py` asserts elementwise
    agreement between the two on random three-valued tables, so they cannot drift apart.

    `value[i, j]` is the property's truth for protein i, meaningful only where `known[i, j]`.
    """

    def __init__(self, keys: Sequence[str], value, known, index: Optional[Sequence[str]] = None):
        import numpy as np
        self.keys = list(keys)
        self.col = {k: j for j, k in enumerate(self.keys)}
        self.value = np.asarray(value, bool)
        self.known = np.asarray(known, bool)
        if self.value.shape != self.known.shape:
            raise ValueError(f"value {self.value.shape} and known {self.known.shape} must match")
        if self.value.shape[1] != len(self.keys):
            raise ValueError(f"{self.value.shape[1]} columns for {len(self.keys)} keys")
        self.index = list(index) if index is not None else list(range(self.value.shape[0]))

    @classmethod
    def from_mapping(cls, props_by_protein: Mapping[str, PropValues], keys: Sequence[str]) -> "Table":
        import numpy as np
        keys = list(keys)
        accs = list(props_by_protein)
        val = np.zeros((len(accs), len(keys)), bool)
        kn = np.zeros((len(accs), len(keys)), bool)
        for i, acc in enumerate(accs):
            row = props_by_protein[acc]
            for j, k in enumerate(keys):
                v = row.get(k, UNKNOWN)
                if v is not UNKNOWN:
                    kn[i, j] = True
                    val[i, j] = bool(v)
        return cls(keys, val, kn, index=accs)

    @property
    def n(self) -> int:
        return self.value.shape[0]

    def term(self, t: Term):
        j = self.col[t.prop]
        v = self.value[:, j]
        return (~v if t.negated else v), self.known[:, j]

    def evaluate(self, rule: Rule):
        """(value, known) arrays for one rule, recursing into nested children. `known` is the AND
        over every leaf, matching `Rule.evaluate`'s refusal to short-circuit past an unknown."""
        import numpy as np
        vals, knowns = zip(*(self.term(c) if isinstance(c, Term) else self.evaluate(c)
                             for c in rule.terms))
        known = np.logical_and.reduce(knowns)
        stacked = np.vstack(vals)
        if rule.op == "and":
            v = np.logical_and.reduce(stacked)
        elif rule.op == "or":
            v = np.logical_or.reduce(stacked)
        else:
            v = stacked.sum(0) == 1
        return v, known

    def candidate_counts(self, rules: Sequence[Rule]) -> Dict[str, Tuple[int, int]]:
        """(n_accept, n_reject) candidate proteins per rule -- `drop_unbalanceable`'s counts."""
        out = {}
        for r in rules:
            v, k = self.evaluate(r)
            out[r.rule_id] = (int((v & k).sum()), int((~v & k).sum()))
        return out

    def drop_unbalanceable(self, rules: Sequence[Rule], min_per_label: int = 1):
        counts = self.candidate_counts(rules)
        keep = [r for r in rules if min(counts[r.rule_id]) >= min_per_label]
        return keep, counts

    def determination(self, rule: Rule) -> Dict[str, float]:
        """`single_property_determination`, vectorized. Balanced accuracy, not raw agreement; see
        that function for why, and for the 5/6 floor a threshold has to clear."""
        v, k = self.evaluate(rule)
        pos, neg = k & v, k & ~v
        npos, nneg = int(pos.sum()), int(neg.sum())
        out: Dict[str, float] = {}
        raw: Dict[str, float] = {}
        for t in rule.leaves:
            tv, _tk = self.term(t)
            if not npos or not nneg:
                out[t.prop] = raw[t.prop] = float("nan")
                continue
            tpr = float(tv[pos].mean())
            tnr = float((~tv[neg]).mean())
            out[t.prop] = max((tpr + tnr) / 2, ((1 - tpr) + (1 - tnr)) / 2)
            agree = (int(tv[pos].sum()) + int((~tv[neg]).sum())) / (npos + nneg)
            raw[t.prop] = max(agree, 1.0 - agree)
        finite = [x for x in out.values() if x == x]
        out["max"] = max(finite) if finite else float("nan")
        finite_raw = [x for x in raw.values() if x == x]
        out["raw_max"] = max(finite_raw) if finite_raw else float("nan")
        out["n"] = float(npos + nneg)
        return out

    def base_rates(self, rules: Sequence[Rule]) -> Dict[str, float]:
        out = {}
        for r in rules:
            v, k = self.evaluate(r)
            nk = int(k.sum())
            out[r.rule_id] = (int((v & k).sum()) / nk) if nk else float("nan")
        return out

    def correlations(self, keys: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """|phi| between every pair of properties, over rows where both are known."""
        keys = list(keys or self.keys)
        out = {}
        for a, b in itertools.combinations(sorted(keys), 2):
            ja, jb = self.col[a], self.col[b]
            m = self.known[:, ja] & self.known[:, jb]
            va, vb = self.value[m, ja], self.value[m, jb]
            n11 = int((va & vb).sum())
            n10 = int((va & ~vb).sum())
            n01 = int((~va & vb).sum())
            n00 = int((~va & ~vb).sum())
            den = ((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)) ** 0.5
            out[f"{a}|{b}"] = abs((n11 * n00 - n10 * n01) / den) if den else float("nan")
        return out

    def evaluable_fraction(self, rules: Sequence[Rule]) -> float:
        if not rules or not self.n:
            return float("nan")
        return sum(int(self.evaluate(r)[1].sum()) for r in rules) / (len(rules) * self.n)

    def eligible_mask(self, rules: Sequence[Rule], b: int):
        """Boolean mask of proteins at least `b` rules accept AND at least `b` rules reject --
        `eligible_proteins`, without materialising the pool as dicts."""
        import numpy as np
        acc = np.zeros(self.n, np.int32)
        rej = np.zeros(self.n, np.int32)
        for r in rules:
            v, k = self.evaluate(r)
            acc += (v & k)
            rej += (~v & k)
        return (acc >= b) & (rej >= b)

    def to_mapping(self, keys: Optional[Sequence[str]] = None,
                   mask=None) -> Dict[str, Dict[str, Optional[bool]]]:
        """The dict form `assign` consumes, optionally for a subset of rows. The assignment runs on
        the selected proteins only (thousands, not 64k), so the scalar path is the right one there."""
        keys = list(keys or self.keys)
        idx = range(self.n) if mask is None else [i for i, m in enumerate(mask) if m]
        out = {}
        for i in idx:
            out[self.index[i]] = {k: (bool(self.value[i, self.col[k]])
                                      if self.known[i, self.col[k]] else None) for k in keys}
        return out


def realized_shortcut_ceiling(items: Sequence[Item], rules: Mapping[str, Rule],
                              props_by_protein: Mapping[str, PropValues], *,
                              seed: int = 0) -> Dict[str, object]:
    """How well the best reader that SKIPS at least one of a rule's properties does on THIS corpus.

    This is the leak a trained model could actually learn, so the shortcut is FIT to the corpus's own
    configuration distribution -- for each rule and each proper subset S of its properties, each
    S-cell is labelled with whichever answer is commoner there -- and scored by balanced accuracy.

    Two ways to get this wrong, both made while building it:
      * fixing the policy analytically (assuming balanced configurations) makes it blind to the very
        skew it exists to detect -- `xor` then reads exactly 0.5 on any corpus, skewed or not;
      * fitting and scoring on the same few items per rule overstates it -- at ~14 items the best
        empirical split is near-perfect by chance, which once read 0.94 for `xor`, true value 0.5.
    So the policy is CROSS-FIT: items of each rule are split in two by a seeded shuffle, labels are
    fit on one half and scored on the other, both ways, and the best subset is chosen on the fitting
    half only. That estimate is honest at any n (slightly pessimistic when n is tiny).

    Returns the item-weighted ceiling, per-operator and per-depth means, and the analytic ceiling
    (`subset_ceiling`, i.e. under perfect configuration balance) for comparison."""
    rng = random.Random(seed)
    by_rule: Dict[str, List[Item]] = {}
    for it in items:
        by_rule.setdefault(it.rule_id, []).append(it)
    tot = num = num_analytic = 0.0
    by_op: Dict[str, List[float]] = {}
    by_depth: Dict[int, List[float]] = {}

    def fit(rows, S):
        cnt: Dict[tuple, List[int]] = {}
        for vals, ans in rows:
            k = tuple(vals[i] for i in S)
            cnt.setdefault(k, [0, 0])[0 if ans else 1] += 1
        na = sum(1 for _v, a in rows if a) or 1
        nr = sum(1 for _v, a in rows if not a) or 1
        # label each cell by class-conditional frequency, which is what balanced accuracy rewards
        return {k: (c[0] / na) > (c[1] / nr) for k, c in cnt.items()}, (na, nr)

    def score(rows, S, labels):
        ha = hr = na = nr = 0
        for vals, ans in rows:
            say = labels.get(tuple(vals[i] for i in S))
            if ans:
                na += 1
                ha += 1 if say is True else (0.5 if say is None else 0)
            else:
                nr += 1
                hr += 1 if say is False else (0.5 if say is None else 0)
        return 0.5 * ((ha / na if na else 0.5) + (hr / nr if nr else 0.5))

    for rid, its in by_rule.items():
        r = rules[rid]
        k = r.arity
        rows = [(tuple(bool(props_by_protein[it.protein][x]) for x in r.props), it.answer) for it in its]
        rng.shuffle(rows)
        halves = (rows[0::2], rows[1::2])
        subsets = [S for size in range(1, k) for S in itertools.combinations(range(k), size)]
        vals = []
        if not subsets:                      # an atom: skipping its one property leaves nothing
            subsets = []
        for a, b in ((0, 1), (1, 0)):
            fit_rows, test_rows = halves[a], halves[b]
            if not fit_rows or not test_rows or not subsets:
                continue
            best_S, best_fit = None, -1.0
            for S in subsets:
                labels, _ = fit(fit_rows, S)
                v = score(fit_rows, S, labels)
                if v > best_fit:
                    best_S, best_fit = S, v
            labels, _ = fit(fit_rows, best_S)
            vals.append(score(test_rows, best_S, labels))
        bal = sum(vals) / len(vals) if vals else 0.5
        w = float(len(its))
        tot += w
        num += w * bal
        num_analytic += w * subset_ceiling(r)["ceiling"]
        by_op.setdefault(r.op, []).append(bal)
        by_depth.setdefault(r.depth, []).append(bal)
    return {"ceiling": num / tot if tot else float("nan"),
            "analytic": num_analytic / tot if tot else float("nan"),
            "by_op": {k: sum(v) / len(v) for k, v in by_op.items()},
            "by_depth": {k: sum(v) / len(v) for k, v in by_depth.items()},
            "n_rules": len(by_rule), "n_items": int(tot)}


# ------------------------------------------------------- configuration-balanced construction (invariant 3)

def assign_config_balanced(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues], *,
                           b: int = 2, seed: int = 0, max_items: Optional[int] = None,
                           max_attempts: int = 24, stratum: Optional[Mapping[str, str]] = None) -> Assignment:
    """Blocks again -- so invariants 1 and 2 hold exactly, as for `assign` -- but built SLOT-FIRST, so
    that within every rule each configuration of its properties is filled evenly (invariant 3).

    Why `assign` cannot do this, measured rather than argued: it pairs proteins by remaining need and
    then picks rules for the pair, so it never chooses which configuration a rule receives. Most
    proteins are (False, False) on most property pairs, and even on pairs where every configuration
    has >= 1,000 pool proteins it left a median 22-34x imbalance between configurations inside a
    rule. A reader of one property then scored 0.92 on `xor`, whose ceiling under balance is 0.5.

    Here each step starts from a SLOT:
      1. take the least-loaded live rule r1 and a least-filled accepting configuration c_a and
         rejecting configuration c_r of it;
      2. draw a protein p with configuration c_a on r1 and q with c_r, both with blocks to spare;
      3. find a second rule r2 that rejects p and accepts q, ADMISSIBLE only if both configurations
         it would receive are currently least-filled on their side ("level" admissibility);
      4. emit the block (r1, r2, p, q).
    Level admissibility is what makes balance a construction property: every addition goes to a
    configuration at the current minimum of its (rule, side), so max - min <= 1 always holds and the
    configurations within every rule side differ by at most one item. A rule whose least-filled
    configuration has no protein left to supply it is FROZEN rather than extended out of balance, so
    a rare configuration caps its rule's size instead of skewing it.

    Per-protein counts may differ (a protein reaches at most `b` blocks), but every protein is always
    exactly balanced, which is the property that defeats an embedding-only reader."""
    import numpy as np
    rules = list(rules)
    R = len(rules)
    # A unit can sit in a block only if some rule accepts it and some other rule rejects it. Units no
    # rule accepts (e.g. chloroplast proteins, which carry none of the tracked locations) are dropped
    # up front: left in, they sat at the head of a pool list, failed every attempt, and froze the rule.
    accs = eligible_proteins(rules, props_by_protein, 1)
    P = len(accs)
    rng = random.Random(seed)
    if R < 2 or P < 2:
        return Assignment([], {}, {}, 0, {"__pool__": 1}, n_proteins=P)

    tb = Table.from_mapping({a: props_by_protein[a] for a in accs},
                            sorted({x for r in rules for x in r.props}))
    acc_m = np.zeros((P, R), bool)
    rej_m = np.zeros((P, R), bool)
    code = np.zeros((P, R), np.int16)                  # leaf configuration as a bit pattern
    for j, r in enumerate(rules):
        v, k = tb.evaluate(r)
        acc_m[:, j], rej_m[:, j] = v & k, ~v & k
        c = np.zeros(P, np.int16)
        for bit, prop in enumerate(r.props):
            c |= tb.value[:, tb.col[prop]].astype(np.int16) << bit
        code[:, j] = c
    # which codes belong to which side of each rule
    side_codes = np.zeros((R, 2, 8), bool)              # [rule, 0=accept / 1=reject, code]
    for j, r in enumerate(rules):
        a_cfg, r_cfg = configs(r)
        for side, cs in ((0, a_cfg), (1, r_cfg)):
            for cf in cs:
                side_codes[j, side, sum(int(x) << i for i, x in enumerate(cf))] = True
    fill = np.zeros((R, 2, 8), np.int32)
    used = np.zeros((P, R), bool)
    need = np.full(P, b, np.int32)
    frozen = np.zeros(R, bool)
    load = np.zeros(R, np.int32)
    # per (rule, code) a shuffled list of protein indices in that configuration, with a cursor
    pools: Dict[Tuple[int, int], List[int]] = {}
    for j in range(R):
        for cd in np.flatnonzero(side_codes[j, 0] | side_codes[j, 1]):
            side = 0 if side_codes[j, 0, cd] else 1
            m = (acc_m[:, j] if side == 0 else rej_m[:, j]) & (code[:, j] == cd)
            lst = np.flatnonzero(m).tolist()
            rng.shuffle(lst)
            pools[(j, int(cd))] = lst

    def level(j: int, side: int) -> int:
        return int(fill[j, side][side_codes[j, side]].min())

    def least_codes(j: int, side: int) -> List[int]:
        lv = level(j, side)
        cs = [int(c) for c in np.flatnonzero(side_codes[j, side]) if fill[j, side, c] == lv]
        rng.shuffle(cs)
        return cs

    strat = None
    if stratum is not None:
        strat = [stratum[a] for a in accs]
        spools: Dict[Tuple[int, int, str], List[int]] = {}
        for (j, cd), lst in pools.items():
            for idx in lst:
                spools.setdefault((j, cd, strat[idx]), []).append(idx)

    def draw(j: int, cd: int, exclude: int = -1, skip: int = 0, same_as: int = -1) -> Optional[int]:
        """An available unit in configuration `cd` of rule j, from a RANDOM offset. Drawing from the
        head of the list (the first version) retried the same failing pair on every attempt. With
        strata, `same_as` restricts the draw to that unit's stratum (invariant 4)."""
        if strat is not None and same_as >= 0:
            lst = spools.get((j, cd, strat[same_as]), [])
        else:
            lst = pools.get((j, cd), [])
        n = len(lst)
        if not n:
            return None
        start = rng.randrange(n)
        for t in range(n):
            idx = lst[(start + t) % n]
            if need[idx] > 0 and not used[idx, j] and idx != exclude:
                return idx
        return None

    blocks: List[Block] = []
    soft = 0
    rid = [r.rule_id for r in rules]
    while True:
        if max_items is not None and 4 * len(blocks) >= max_items:
            break
        live = np.flatnonzero(~frozen)
        if not len(live):
            break
        j1 = int(live[np.argmin(load[live] + rng.random() * 1e-3)])
        placed = False
        for ca in least_codes(j1, 0):
            for cr in least_codes(j1, 1):
                for attempt in range(max_attempts):
                    p = draw(j1, ca, skip=attempt)
                    if p is None:
                        break
                    q = draw(j1, cr, exclude=p, skip=attempt, same_as=p if strat is not None else -1)
                    if q is None:
                        break
                    cand = rej_m[p] & acc_m[q] & ~used[p] & ~used[q] & ~frozen
                    cand[j1] = False
                    js = np.flatnonzero(cand)
                    if not len(js):
                        continue
                    lv_rej = np.array([level(j, 1) for j in js])
                    lv_acc = np.array([level(j, 0) for j in js])
                    ok = (fill[js, 1, code[p, js]] == lv_rej) & (fill[js, 0, code[q, js]] == lv_acc)
                    if ok.any():
                        pick = js[ok]
                    else:
                        continue
                    j2 = int(pick[np.argmin(load[pick] + np.array([rng.random() * 1e-3 for _ in pick]))])
                    blocks.append(Block(r_acc=rid[j1], r_rej=rid[j2], p=accs[p], q=accs[q]))
                    for j, prot, side in ((j1, p, 0), (j1, q, 1), (j2, p, 1), (j2, q, 0)):
                        used[prot, j] = True
                        fill[j, side, code[prot, j]] += 1
                        load[j] += 1
                    need[p] -= 1
                    need[q] -= 1
                    placed = True
                    break
                if placed:
                    break
            if placed:
                break
        if not placed:
            frozen[j1] = True                            # cannot grow without leaving balance
    items = [it for bl in blocks for it in bl.items()]
    per_rule: Dict[str, List[int]] = {}
    per_prot: Dict[str, List[int]] = {}
    for it in items:
        per_rule.setdefault(it.rule_id, [0, 0])[0 if it.answer else 1] += 1
        per_prot.setdefault(it.protein, [0, 0])[0 if it.answer else 1] += 1
    spread = [int(fill[j, s][side_codes[j, s]].max() - fill[j, s][side_codes[j, s]].min())
              for j in range(R) for s in (0, 1) if load[j]]
    out = Assignment(items=items, per_rule={k: (v[0], v[1]) for k, v in per_rule.items()},
                     per_protein={k: (v[0], v[1]) for k, v in per_prot.items()},
                     requested=4 * len(blocks), shortfall={}, blocks=blocks,
                     n_proteins=len(per_prot), n_proteins_dropped=P - len(per_prot))
    out.config_spread_max = max(spread) if spread else 0           # type: ignore[attr-defined]
    out.n_soft = soft                                               # type: ignore[attr-defined]
    return out


# ------------------------------------------------------------- stratified construction (invariant 4)

def assign_stratified(rules: Sequence[Rule], props_by_protein: Mapping[str, PropValues],
                      stratum: Mapping[str, str], *, b: int = 2, seed: int = 0,
                      max_items: Optional[int] = None) -> Assignment:
    """Invariants 1-3 AND invariant 4: within each stratum of the covariates, every rule is exactly balanced.

    Why invariant 4 is needed, measured: on the unstratified corpus a probe on the protein's COVARIATES plus
    the rule scored 0.60-0.71 on the atoms and flat splits (chance 0.5), and every covariate group
    contributed -- organism group alone 0.56-0.62 (organism is shown to the agent), length 0.54-0.59,
    annotation metadata 0.58-0.62. Per-protein balance cannot stop this: it makes any function of the protein
    alone uninformative, but not a covariate x rule interaction ("for nuclear rules, mammals are usually
    accepted").

    How: the slot-first construction with q drawn from p's stratum. A block's two proteins then share a
    stratum, and since every block gives each of its rules one accept and one reject, every block is balanced
    within its (rule, stratum) cell -- so the corpus is, exactly, and configuration targeting stays GLOBAL.

    The obvious alternative was built first and failed: running the construction separately inside each
    stratum and merging. Per-(rule, stratum) balance came out exact, but with ~0.1 items per rule per stratum,
    configuration balance inside a stratum is vacuous, and the merged corpus inherited the pool's skew: the
    single-property shortcut on `xor` rose back to 0.74-0.85 (excess over its floor 0.16-0.18)."""
    out = assign_config_balanced(rules, props_by_protein, b=b, seed=seed, max_items=max_items, stratum=stratum)
    out.n_strata = len({stratum[u] for u in out.per_protein})          # type: ignore[attr-defined]
    return out


def stratum_balance(items: Sequence[Item], stratum: Mapping[str, str]) -> Dict[str, float]:
    """The worst per-(rule, stratum) accept-minus-reject imbalance, from the items alone. 0 is exact."""
    cnt: Dict[Tuple[str, str], List[int]] = {}
    for it in items:
        cnt.setdefault((it.rule_id, stratum[it.protein]), [0, 0])[0 if it.answer else 1] += 1
    worst = max((abs(a - r) for a, r in cnt.values()), default=0)
    return {"max_abs_imbalance": float(worst), "n_cells": float(len(cnt))}
