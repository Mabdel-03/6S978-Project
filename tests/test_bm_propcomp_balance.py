"""Family B's balancing invariants (`dnaharness.bm.families.rulecomp.rules`).

Family B is the only family in the study whose validity is a property of OUR sampling rather than of
the source data, so it is the only one we can break without the data changing. These are the four
things the design doc says must hold, asserted on the solver's output rather than argued for:

  per-rule balance      -> a rule-only reader is 0.5 on EVERY rule (so `rule_text_leak` is 0.5 too)
  per-protein balance    -> an embedding-only reader is 0.5 on EVERY protein
  no single-property rule -> the task has not collapsed back to property extraction
  correlated properties  -> a k=2 rule has not quietly become k=1

A heuristic that balanced per rule and then per protein would pass the first test and fail the
second; that is the failure mode these tests exist to catch.
"""
from __future__ import annotations

import itertools

import pytest

from dnaharness.bm.families.rulecomp import rules as R

PROPS = ["secreted", "disulfide", "glycosylation", "nucleus"]
PHRASING = {
    "secreted": ("is secreted", "is not secreted"),
    "disulfide": ("contains a disulfide bond", "contains no disulfide bond"),
    "glycosylation": ("is glycosylated", "is not glycosylated"),
    "nucleus": ("localises to the nucleus", "does not localise to the nucleus"),
}


def _pool(n=64, seed=0):
    """Every combination of the four properties, repeated, so each rule has candidates on both sides."""
    import random
    rng = random.Random(seed)
    combos = list(itertools.product([True, False], repeat=len(PROPS)))
    out = {}
    for i in range(n):
        vals = combos[i % len(combos)]
        out[f"P{i:03d}"] = dict(zip(PROPS, vals))
    assert rng is not None or True
    return out


# -------------------------------------------------------------------------------- the grammar


def test_rule_id_is_canonical_regardless_of_term_order():
    a = R.Rule("and", (R.Term("secreted"), R.Term("disulfide", True)))
    b = R.Rule("and", (R.Term("disulfide", True), R.Term("secreted")))
    assert a.rule_id == b.rule_id == "and(!disulfide,secreted)"
    assert a == b


def test_rule_id_round_trips_through_parse():
    for rule in R.enumerate_rules(PROPS, arity=2)[:20]:
        assert R.parse_rule(rule.rule_id) == rule


def test_combo_ignores_negation_so_a_held_out_combination_is_really_held_out():
    """Holding out `and(a,b)` while training on `and(a,!b)` would not hold out the combination of
    facts at all -- the model would have seen that pair of properties under that operator."""
    a = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    b = R.Rule("and", (R.Term("secreted"), R.Term("disulfide", True)))
    c = R.Rule("or", (R.Term("secreted"), R.Term("disulfide")))
    assert a.combo == b.combo != c.combo


@pytest.mark.parametrize("op, vals, want", [
    ("and", (True, True), True), ("and", (True, False), False),
    ("or", (False, False), False), ("or", (True, False), True),
    ("xor", (True, False), True), ("xor", (True, True), False), ("xor", (False, False), False),
])
def test_truth_tables(op, vals, want):
    rule = R.Rule(op, (R.Term("secreted"), R.Term("disulfide")))
    assert rule.evaluate({"disulfide": vals[0], "secreted": vals[1]}) is want


def test_xor_of_three_terms_means_exactly_one():
    rule = R.Rule("xor", tuple(R.Term(p) for p in PROPS[:3]))
    assert rule.evaluate(dict(zip(PROPS[:3], (True, False, False)))) is True
    assert rule.evaluate(dict(zip(PROPS[:3], (True, True, True)))) is False


def test_unknown_propagates_and_is_never_guessed():
    """`and` with a False and an unknown is False in three-valued logic, but accepting that would
    let an item's answer depend on a property we never verified. The item is dropped instead."""
    rule = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    assert rule.evaluate({"secreted": False, "disulfide": R.UNKNOWN}) is R.UNKNOWN
    assert rule.evaluate({"secreted": True}) is R.UNKNOWN


def test_negated_term_of_an_unknown_stays_unknown():
    assert R.Term("secreted", True).value({"secreted": R.UNKNOWN}) is R.UNKNOWN


def test_rule_rejects_a_repeated_property():
    with pytest.raises(ValueError, match="twice"):
        R.Rule("and", (R.Term("secreted"), R.Term("secreted", True)))


def test_rule_rejects_arity_one_and_unknown_operators():
    with pytest.raises(ValueError, match=">= 2 terms"):
        R.Rule("and", (R.Term("secreted"),))
    with pytest.raises(ValueError, match="op must be"):
        R.Rule("nand", (R.Term("secreted"), R.Term("disulfide")))


def test_rule_text_reads_as_english_and_carries_only_the_operator():
    rule = R.Rule("and", (R.Term("disulfide", True), R.Term("secreted")))
    assert rule.text(PHRASING) == "contains no disulfide bond and is secreted"
    assert R.Rule("or", rule.terms).text(PHRASING) == "contains no disulfide bond or is secreted"
    three = R.Rule("xor", tuple(R.Term(p) for p in PROPS[:3]))
    assert three.text(PHRASING).startswith("exactly one of the following holds:")


def test_enumerate_rules_is_deduplicated_and_canonical():
    rs = R.enumerate_rules(PROPS, arity=2)
    assert len(rs) == len({r.rule_id for r in rs})
    # C(4,2) property pairs x 4 negation patterns x 3 operators
    assert len(rs) == 6 * 4 * 3
    assert rs == sorted(rs, key=lambda r: r.rule_id)


def test_enumerate_rules_without_negations_is_smaller():
    assert len(R.enumerate_rules(PROPS, arity=2, negations=False)) == 6 * 3



# ------------------------------------------------------------------- the two balancing invariants


@pytest.fixture(scope="module")
def solved():
    pool = _pool(64)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    return R.assign(rules, pool, b=2, seed=5), pool, rules


def test_assignment_reaches_the_requested_size(solved):
    a, pool, _rules = solved
    assert a.ok, a.shortfall
    assert len(a.items) == 2 * 2 * len(pool) == a.requested
    assert len(a.blocks) * 4 == len(a.items)


def test_invariant_one_every_rule_is_exactly_balanced(solved):
    """Not balanced on average -- balanced within each rule, which is what makes a rule-only reader
    exactly 0.5 and `rule_text_leak` 0.5 by construction rather than by measurement."""
    a, _pool, _rules = solved
    for rid, (acc, rej) in a.per_rule.items():
        assert acc == rej, (rid, acc, rej)


def test_invariant_two_every_protein_is_exactly_balanced(solved):
    a, _pool, _rules = solved
    assert set(a.per_protein.values()) == {(2, 2)}


def test_a_single_block_already_satisfies_both_invariants():
    """The property the whole construction rests on: one block is balanced in both dimensions, so
    any union of blocks is too, and the corpus cannot be assembled into an unbalanced state."""
    block = R.Block(r_acc="and(a,b)", r_rej="or(!a,!b)", p="P1", q="P2")
    one = R.Assignment(items=block.items(), per_rule={}, per_protein={}, requested=4, shortfall={})
    one.check(b=1)
    rule_counts, prot_counts = {}, {}
    for it in block.items():
        rule_counts.setdefault(it.rule_id, [0, 0])[0 if it.answer else 1] += 1
        prot_counts.setdefault(it.protein, [0, 0])[0 if it.answer else 1] += 1
    assert set(map(tuple, rule_counts.values())) == {(1, 1)}
    assert set(map(tuple, prot_counts.values())) == {(1, 1)}


def test_a_union_of_blocks_stays_balanced(solved):
    """Closure under union, checked on an arbitrary subset: trimming the corpus by whole blocks
    cannot break either invariant, which is what makes the screening prefix safe."""
    a, _pool, _rules = solved
    for cut in (1, 5, len(a.blocks) // 2, len(a.blocks)):
        part = R.Assignment(items=[i for bl in a.blocks[:cut] for i in bl.items()],
                            per_rule={}, per_protein={}, requested=0, shortfall={})
        part.check()                        # validity, without the exact-size claim
        assert len(part.items) == 4 * cut


def test_both_invariants_re_derived_from_the_emitted_items(solved):
    """`check` recomputes from `items`, so the construction is trusted for size only."""
    a, _pool, _rules = solved
    a.check(b=2)


def test_no_rule_protein_pair_is_emitted_twice(solved):
    a, _pool, _rules = solved
    assert len({(i.rule_id, i.protein) for i in a.items}) == len(a.items)


def test_every_emitted_answer_matches_the_rule_applied_to_the_protein(solved):
    a, pool, rules = solved
    by_id = {r.rule_id: r for r in rules}
    for it in a.items:
        assert by_id[it.rule_id].evaluate(pool[it.protein]) is it.answer


def test_no_single_rule_carries_the_corpus(solved):
    """Rule choice is least-loaded-first; without it the first rules in index order would take
    everything and the held-out-rule splits would have nothing to hold out."""
    a, _pool, rules = solved
    loads = [n for n, _ in a.per_rule.values()]
    assert len(a.per_rule) >= 0.8 * len(rules)
    assert max(loads) <= 3 * (sum(loads) / len(loads))


def test_check_rejects_a_per_protein_imbalance():
    """Per-RULE balanced (one accept, one reject each) but per-PROTEIN skewed: P1 is only ever
    accepted and P2 only ever rejected, so an embedding-only reader scores 1.0. This is what a
    sequential balancing heuristic produces, and what `check`'s second loop is for."""
    bad = R.Assignment(items=[R.Item("and(a,b)", "P1", True), R.Item("and(a,b)", "P2", False),
                              R.Item("or(a,b)", "P1", True), R.Item("or(a,b)", "P2", False)],
                       per_rule={}, per_protein={}, requested=4, shortfall={})
    with pytest.raises(AssertionError, match="not balanced"):
        bad.check()


def test_check_rejects_a_per_rule_imbalance():
    bad = R.Assignment(items=[R.Item("and(a,b)", "P1", True), R.Item("and(a,b)", "P2", True),
                              R.Item("or(a,b)", "P1", False), R.Item("or(a,b)", "P2", False)],
                       per_rule={}, per_protein={}, requested=4, shortfall={})
    with pytest.raises(AssertionError, match="not balanced"):
        bad.check()


def test_check_rejects_a_duplicate_rule_protein_pair():
    bad = R.Assignment(items=[R.Item("and(a,b)", "P1", True), R.Item("and(a,b)", "P1", False)],
                       per_rule={}, per_protein={}, requested=2, shortfall={})
    with pytest.raises(AssertionError, match="twice"):
        bad.check()


def test_the_two_invariants_are_logically_independent():
    """Why both are enforced rather than one. Neither implies the other, so a procedure that
    establishes one says nothing about the other -- which is what makes the coupled construction
    necessary and a two-pass heuristic unsound in principle, whatever it happens to produce on a
    given pool.

    Left: per-rule balanced, per-protein skewed (P1 always accepted, P2 always rejected) -- an
    embedding-only reader scores 1.0. Right: per-protein balanced, per-rule skewed (every item of
    `and(a,b)` is an accept) -- a rule-only reader scores 1.0 on that rule."""
    rule_ok_protein_skewed = [R.Item("and(a,b)", "P1", True), R.Item("and(a,b)", "P2", False),
                              R.Item("or(a,b)", "P1", True), R.Item("or(a,b)", "P2", False)]
    protein_ok_rule_skewed = [R.Item("and(a,b)", "P1", True), R.Item("or(a,b)", "P1", False),
                              R.Item("and(a,b)", "P2", True), R.Item("or(a,b)", "P2", False)]
    for items in (rule_ok_protein_skewed, protein_ok_rule_skewed):
        with pytest.raises(AssertionError, match="not balanced"):
            R.Assignment(items, {}, {}, 0, {}).check()

    def counts(items, key):
        out = {}
        for it in items:
            out.setdefault(key(it), [0, 0])[0 if it.answer else 1] += 1
        return out
    # each really does satisfy the OTHER invariant, so neither test is vacuous
    assert set(map(tuple, counts(rule_ok_protein_skewed, lambda i: i.rule_id).values())) == {(1, 1)}
    assert set(map(tuple, counts(protein_ok_rule_skewed, lambda i: i.protein).values())) == {(1, 1)}


def test_a_realistically_skewed_pool_yields_a_smaller_but_still_valid_corpus():
    """The common case in real data: most proteins share the common phenotype, so some cannot reach
    `b` blocks. Every protein that IS in the corpus stays balanced -- the cost is size, not
    validity, and the per-protein deficit is reported rather than papered over."""
    pool = {f"P{i:03d}": {"secreted": i < 32, "disulfide": i < 28,
                          "glycosylation": i % 3 == 0, "nucleus": i % 5 == 0} for i in range(40)}
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    a = R.assign(rules, pool, b=2, seed=1)
    assert not a.ok and a.shortfall
    a.check()
    assert all(acc == rej for acc, rej in a.per_protein.values())
    assert 0 < len(a.items) < a.requested
    # and the largest fully achievable size is found without any manual tuning
    bb = R.max_feasible_b(rules, pool, b_max=4)
    if bb:
        R.assign(rules, pool, b=bb, seed=1).check(b=bb)


def test_seed_changes_the_tiling_but_not_the_invariants():
    pool = _pool(64)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    a, b = R.assign(rules, pool, b=2, seed=1), R.assign(rules, pool, b=2, seed=2)
    a.check(b=2)
    b.check(b=2)
    assert {(i.rule_id, i.protein) for i in a.items} != {(i.rule_id, i.protein) for i in b.items}


def test_assign_is_deterministic_for_one_seed():
    pool = _pool(32)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    key = lambda a: [(i.rule_id, i.protein, i.answer) for i in a.items]      # noqa: E731
    assert key(R.assign(rules, pool, b=1, seed=9)) == key(R.assign(rules, pool, b=1, seed=9))


def test_assign_scales_to_a_pool_with_repeated_property_combinations():
    """The bug that killed the circulant pairing: with 160 proteins over 16 distinct property
    combinations, 1 pair in 16 is identical and no rule separates it. Pairing must run on the
    compatibility graph, so this must still reach the requested size."""
    pool = _pool(160)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    a = R.assign(rules, pool, b=2, seed=0)
    assert a.ok, a.shortfall
    a.check(b=2)
    assert len(a.items) == 2 * 2 * 160


def test_a_short_corpus_is_still_valid_just_smaller():
    """Blocks are closed under union, so a shortfall costs SIZE, not validity -- which is why
    `assign` returns the items and reports the per-protein deficit instead of returning nothing."""
    pool = {"P0": {"secreted": True, "disulfide": True, "glycosylation": True, "nucleus": True},
            "P1": {"secreted": False, "disulfide": False, "glycosylation": False, "nucleus": False},
            "P2": {"secreted": True, "disulfide": True, "glycosylation": True, "nucleus": True}}
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    a = R.assign(rules, pool, b=6, seed=0)
    assert not a.ok and a.shortfall
    a.check()                                   # every rule and protein in it is still balanced
    assert all(acc == rej for acc, rej in a.per_protein.values())


def test_assign_on_an_empty_pool_reports_rather_than_raises():
    a = R.assign([R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))], {}, b=2)
    assert not a.ok and a.items == []


def test_assign_with_no_rules_reports_rather_than_raises():
    assert not R.assign([], _pool(16), b=2).ok


# ------------------------------------------------------------------- size and eligibility


def test_max_feasible_b_returns_b_max_when_the_pool_is_richer_than_asked():
    pool = _pool(64)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    assert R.max_feasible_b(rules, pool, b_max=4) == 4
    assert R.assign(rules, pool, b=4).ok


def test_max_feasible_b_is_zero_when_no_balanced_corpus_exists():
    pool = {f"P{i}": {p: True for p in PROPS} for i in range(8)}
    rule = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    assert R.max_feasible_b([rule], pool, b_max=4) == 0


def test_max_feasible_b_scans_rather_than_bisects():
    """Recorded as a design constraint, not a preference: the flow-based predecessor was NOT
    monotone in its size parameter -- b=1 failed on an 8-protein, 60-rule pool while b=4, 8 and 12
    all succeeded -- so a bisection over size was unsound there. A scan does not rest on the
    assumption, whichever solver is underneath."""
    import inspect
    src = inspect.getsource(R.max_feasible_b)
    assert "range(int(b_max), 0, -1)" in src


def test_per_protein_balance_is_impossible_with_a_single_rule():
    """Not a solver limitation but a fact about the design: under ONE rule a protein has one answer,
    so it can never supply both an accept and a reject item. Per-protein balance is achievable only
    across a SET of rules -- which is why each protein appears under several, and why the invariant
    is what forces the rule to matter."""
    pool = _pool(64)
    one = [R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))]
    assert R.eligible_proteins(one, pool, 1) == []
    assert R.max_feasible_b(one, pool, b_max=4) == 0
    many, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    assert R.max_feasible_b(many, pool, b_max=4) > 0


def test_eligibility_requires_b_rules_on_each_side():
    pool = _pool(16)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(PROPS, arity=2), pool)
    sizes = [len(R.eligible_proteins(rules, pool, b)) for b in (1, 2, 4, 8)]
    assert sizes == sorted(sizes, reverse=True), sizes


def test_ineligible_proteins_are_dropped_rather_than_failing_the_assignment():
    """A real pool always holds a protein that every rule accepts. Demanding its inclusion would
    make every request infeasible, so it is dropped and counted."""
    pool = dict(_pool(64))
    rules = R.enumerate_rules(PROPS, arity=2, ops=("and", "or"), negations=False)
    pool["ALWAYS_YES"] = {p: True for p in PROPS}          # no and/or rule without negation rejects it
    assert R.eligible_proteins(rules, pool, 1) and "ALWAYS_YES" not in R.eligible_proteins(rules, pool, 1)
    a = R.assign(rules, pool, b=2, seed=0)
    a.check()
    assert "ALWAYS_YES" not in a.per_protein
    assert a.n_proteins_dropped >= 1 and a.n_proteins == len(pool) - a.n_proteins_dropped


# ------------------------------------------------------------------------------ the leak routes


def test_single_property_determination_catches_a_rule_that_collapsed():
    """With `disulfide` true for everyone, `secreted AND disulfide` IS `secreted`: the rule has
    collapsed to property extraction and tests no composition at all."""
    pool = {f"P{i}": {"secreted": i % 2 == 0, "disulfide": True} for i in range(100)}
    collapsed = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    det = R.single_property_determination(collapsed, list(pool.values()))
    assert det["secreted"] == 1.0
    assert det["max"] == 1.0
    assert det["disulfide"] == pytest.approx(0.5), "a constant property carries no information"


def test_determination_uses_balanced_accuracy_so_it_does_not_fire_on_base_rate():
    """On a 90%-accept pool a CONSTANT property agrees with the answer 90% of the time. Raw
    agreement would report it as nearly determinative, firing this diagnostic on base rate instead
    of on determination -- and base-rate guessability is `answer_base_rates`' job."""
    pool = [{"secreted": True, "disulfide": i % 10 != 0} for i in range(200)]
    rule = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    det = R.single_property_determination(rule, pool)
    assert det["secreted"] == pytest.approx(0.5), "constant property: no information"
    assert det["raw_max"] > 0.85, "raw agreement is inflated by the base rate"
    assert det["max"] == pytest.approx(1.0), "disulfide really does determine the answer here"


def test_a_two_term_and_sits_at_the_arithmetic_floor_of_five_sixths():
    """A design fact that would otherwise be mistaken for a leak. For `and`/`or` over two
    independent balanced properties each term's balanced accuracy is EXACTLY 5/6 -- for `and`, one
    conjunct has perfect recall on the accept class and 2/3 on the reject class -- and nothing has
    collapsed. A plausible-looking 0.80 cutoff would reject every conjunctive rule in the family, so
    the collapse threshold must sit above this floor (~0.95)."""
    pool = _pool(64)
    for op in ("and", "or"):
        det = R.single_property_determination(
            R.Rule(op, (R.Term("secreted"), R.Term("disulfide"))), list(pool.values()))
        assert det["max"] == pytest.approx(5 / 6), (op, det)
        assert det["raw_max"] == pytest.approx(0.75), (op, det)
        assert det["n"] == 64
    xor = R.single_property_determination(
        R.Rule("xor", (R.Term("secreted"), R.Term("disulfide"))), list(pool.values()))
    assert xor["max"] == pytest.approx(0.5), "neither term alone says anything about an xor"


def test_property_correlations_flag_a_near_duplicate_property():
    pool = []
    for i in range(200):
        s = i % 2 == 0
        pool.append({"secreted": s, "signal_peptide": s if i % 20 else not s,   # 95% agreement
                     "nucleus": i % 3 == 0})
    cor = R.property_correlations(["secreted", "signal_peptide", "nucleus"], pool)
    assert cor["secreted|signal_peptide"] > 0.85
    assert cor["nucleus|secreted"] < 0.2


def test_property_correlations_ignore_unknowns():
    pool = [{"a": True, "b": R.UNKNOWN}, {"a": False, "b": False}, {"a": True, "b": True}]
    assert 0.0 <= R.property_correlations(["a", "b"], pool)["a|b"] <= 1.0


def test_answer_base_rates_are_a_feasibility_measure_not_a_leak_measure():
    """Before balancing a rule can be 94% accept; after `assign` every rule is 50% by construction.
    This number only decides whether a rule HAS candidates on its thin side."""
    pool = {f"P{i}": {"secreted": True, "disulfide": i % 16 != 0} for i in range(64)}
    rule = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    assert R.answer_base_rates([rule], list(pool.values()))[rule.rule_id] == pytest.approx(0.9375)
    rules, _ = R.drop_unbalanceable(R.enumerate_rules(["secreted", "disulfide"], arity=2), pool)
    a = R.assign(rules, pool, b=1, seed=0)
    a.check()
    for acc, rej in a.per_rule.values():
        assert acc == rej


def test_drop_unbalanceable_removes_a_rule_with_an_empty_side():
    pool = {f"P{i}": {"secreted": True, "disulfide": True} for i in range(10)}
    rules = R.enumerate_rules(["secreted", "disulfide"], arity=2)
    keep, counts = R.drop_unbalanceable(rules, pool)
    assert len(keep) < len(rules)
    assert all(min(counts[r.rule_id]) >= 1 for r in keep)


def test_evaluable_fraction_reports_the_cost_of_the_unknown_exclusion():
    rules = R.enumerate_rules(PROPS, arity=2)
    full = _pool(16)
    assert R.evaluable_fraction(rules, full) == 1.0
    holed = {k: {**v, "disulfide": R.UNKNOWN} for k, v in full.items()}
    frac = R.evaluable_fraction(rules, holed)
    assert 0.0 < frac < 1.0
    # exactly the rules that never mention `disulfide` stay evaluable
    assert frac == pytest.approx(sum("disulfide" not in r.props for r in rules) / len(rules))


# ------------------------------------------- the columnar path must agree with the reference exactly

def _random_three_valued(n=400, keys=PROPS, seed=0, p_unknown=0.25):
    """A table with all three values present in every column, which is the case that can diverge."""
    import random as _r
    rng = _r.Random(seed)
    out = {}
    for i in range(n):
        row = {}
        for k in keys:
            u = rng.random()
            row[k] = None if u < p_unknown else (u > (1 + p_unknown) / 2)
        out[f"P{i:04d}"] = row
    return out


@pytest.fixture(scope="module")
def paired():
    """The same data as dicts and as a Table. `Rule.evaluate` is the definition; `Table` is the
    pool-scale reimplementation, needed because 504 rules x 64,112 proteins is >32M dict lookups per
    pass and the build makes three. These tests are what stop the two from drifting."""
    pool = _random_three_valued()
    table = R.Table.from_mapping(pool, PROPS)
    rules = R.enumerate_rules(PROPS, arity=2)
    return pool, table, rules


def test_table_evaluate_agrees_elementwise_with_the_scalar_rule(paired):
    pool, table, rules = paired
    accs = list(pool)
    for rule in rules:
        v, k = table.evaluate(rule)
        for i, acc in enumerate(accs):
            want = rule.evaluate(pool[acc])
            if want is R.UNKNOWN:
                assert not k[i], (rule.rule_id, acc)
            else:
                assert k[i] and bool(v[i]) is want, (rule.rule_id, acc)


def test_table_preserves_the_refusal_to_short_circuit_past_an_unknown(paired):
    """`and` with a False and an unknown is False in three-valued logic, but both paths must call it
    UNKNOWN -- otherwise an item's answer could rest on a property we never verified."""
    pool = {"X": {"secreted": False, "disulfide": None, "glycosylation": True, "nucleus": True}}
    table = R.Table.from_mapping(pool, PROPS)
    rule = R.Rule("and", (R.Term("secreted"), R.Term("disulfide")))
    assert rule.evaluate(pool["X"]) is R.UNKNOWN
    assert not table.evaluate(rule)[1][0]


def test_table_candidate_counts_match_drop_unbalanceable(paired):
    pool, table, rules = paired
    _keep, scalar = R.drop_unbalanceable(rules, pool)
    assert table.candidate_counts(rules) == scalar


def test_table_drop_unbalanceable_keeps_the_same_rules(paired):
    pool, table, rules = paired
    for mpl in (1, 20, 80):
        a = {r.rule_id for r in R.drop_unbalanceable(rules, pool, min_per_label=mpl)[0]}
        b = {r.rule_id for r in table.drop_unbalanceable(rules, min_per_label=mpl)[0]}
        assert a == b, mpl


def test_table_determination_matches_the_scalar_version(paired):
    pool, table, rules = paired
    vals = list(pool.values())
    for rule in rules:
        s = R.single_property_determination(rule, vals)
        t = table.determination(rule)
        assert set(s) == set(t)
        for k, v in s.items():
            if v != v:
                assert t[k] != t[k], (rule.rule_id, k)
            else:
                assert t[k] == pytest.approx(v), (rule.rule_id, k)


def test_table_base_rates_match_the_scalar_version(paired):
    pool, table, rules = paired
    s = R.answer_base_rates(rules, list(pool.values()))
    t = table.base_rates(rules)
    assert set(s) == set(t)
    for k in s:
        assert t[k] == pytest.approx(s[k]), k


def test_table_correlations_match_the_scalar_version(paired):
    pool, table, _rules = paired
    s = R.property_correlations(PROPS, list(pool.values()))
    t = table.correlations(PROPS)
    assert set(s) == set(t)
    for k in s:
        assert t[k] == pytest.approx(s[k]), k


def test_table_evaluable_fraction_matches_the_scalar_version(paired):
    pool, table, rules = paired
    assert table.evaluable_fraction(rules) == pytest.approx(R.evaluable_fraction(rules, pool))


def test_table_eligible_mask_matches_eligible_proteins(paired):
    pool, table, rules = paired
    for b in (1, 2, 5):
        want = set(R.eligible_proteins(rules, pool, b))
        got = {table.index[i] for i, m in enumerate(table.eligible_mask(rules, b)) if m}
        assert got == want, b


def test_table_to_mapping_round_trips_the_three_values(paired):
    pool, table, _rules = paired
    back = table.to_mapping(PROPS)
    assert back == {k: {p: v[p] for p in PROPS} for k, v in pool.items()}


def test_table_to_mapping_honours_a_mask(paired):
    pool, table, rules = paired
    mask = table.eligible_mask(rules, 2)
    sub = table.to_mapping(PROPS, mask=mask)
    assert set(sub) == set(R.eligible_proteins(rules, pool, 2))


def test_table_rejects_mismatched_shapes():
    import numpy as np
    with pytest.raises(ValueError, match="must match"):
        R.Table(["a", "b"], np.zeros((3, 2), bool), np.zeros((3, 3), bool))
    with pytest.raises(ValueError, match="columns for"):
        R.Table(["a", "b", "c"], np.zeros((3, 2), bool), np.zeros((3, 2), bool))


def test_table_is_fast_enough_for_the_real_pool_shape():
    """The reason the class exists. 504 rules x 8,000 proteins through the scalar path is already
    seconds; the real pool is 8x larger and the build makes three passes."""
    import time
    pool = _random_three_valued(n=2000, seed=3)
    table = R.Table.from_mapping(pool, PROPS)
    rules = R.enumerate_rules(PROPS, arity=2)
    t0 = time.time()
    table.candidate_counts(rules)
    table.correlations(PROPS)
    for r in rules:
        table.determination(r)
    assert time.time() - t0 < 5.0
