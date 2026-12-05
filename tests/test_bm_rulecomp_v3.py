"""Family B v3: nested rules, atoms, configuration balancing, the honest shortcut detector, the splits.

Each test pins a property the evaluation's validity rests on. Several record a failure that happened
while building, because each of those failures was silent: it produced a plausible corpus or a
plausible number, and only a measurement designed to catch it did.
"""
from __future__ import annotations

import itertools
import random

import pytest

from dnaharness.bm.families.rulecomp import rules as R
from dnaharness.bm.families.rulecomp import splits as S

T, Rule = R.Term, R.Rule


# ------------------------------------------------------------------------------- nested grammar

def test_nested_rule_id_is_canonical_and_round_trips():
    a = Rule("and", (T("secreted"), Rule("xor", (T("signal"), T("glyco", True)))))
    b = Rule("and", (Rule("xor", (T("glyco", True), T("signal"))), T("secreted")))
    assert a == b and a.rule_id == "and(secreted,xor(!glyco,signal))"
    assert R.parse_rule(a.rule_id) == a


def test_flat_rule_ids_are_unchanged_by_the_nested_grammar():
    """Terms still sort by (prop, negated), so every rule_id written before nesting existed still
    parses to the same rule -- items.jsonl files from v2 stay readable."""
    assert Rule("and", (T("secreted"), T("disulfide", True))).rule_id == "and(!disulfide,secreted)"
    assert Rule("and", (T("secreted", True), T("disulfide"))).rule_id == "and(disulfide,!secreted)"


def test_depth_arity_and_leaves():
    r = Rule("or", (T("a"), Rule("and", (T("b", True), T("c")))))
    assert (r.depth, r.arity) == (2, 3)
    assert [str(t) for t in r.leaves] == ["a", "!b", "c"]
    assert Rule("xor", (T("a"), T("b"))).depth == 1


def test_a_property_may_appear_only_once_in_the_whole_tree():
    with pytest.raises(ValueError, match="twice"):
        Rule("and", (T("a"), Rule("or", (T("a", True), T("b")))))


def test_nested_combo_ignores_negation_but_keeps_structure():
    a = Rule("and", (T("a"), Rule("xor", (T("b"), T("c")))))
    b = Rule("and", (T("a", True), Rule("xor", (T("b"), T("c", True)))))
    c = Rule("xor", (T("a"), Rule("and", (T("b"), T("c")))))
    assert a.combo == b.combo != c.combo


@pytest.mark.parametrize("vals, want", [
    ((True, True, False), True), ((True, False, True), True),
    ((True, True, True), False), ((False, True, False), False),
])
def test_nested_truth_table(vals, want):
    r = Rule("and", (T("a"), Rule("xor", (T("b"), T("c")))))
    assert r.evaluate(dict(zip("abc", vals))) is want


def test_nested_unknown_propagates():
    r = Rule("or", (T("a"), Rule("and", (T("b"), T("c")))))
    assert r.evaluate({"a": True, "b": None, "c": True}) is R.UNKNOWN


def test_parse_rejects_malformed_ids():
    for bad in ("and(a", "and(a,b", "and()", "nand(a,b)", "and(a,b))"):
        with pytest.raises(ValueError):
            R.parse_rule(bad)


def test_outline_has_one_format_for_flat_and_nested():
    """The format of the criterion never differs between in-distribution and held-out items."""
    ph = lambda t: f"{'not ' if t.negated else ''}{t.prop}"                    # noqa: E731
    flat = Rule("and", (T("a"), T("b"))).outline(ph)
    nest = Rule("and", (T("a"), Rule("xor", (T("b"), T("c"))))).outline(ph)
    assert flat[0] == nest[0] == "ALL of the following hold:"
    assert flat[1] == nest[1] == "  - a"
    assert nest[2] == "  - EXACTLY ONE of the following holds:" and nest[3] == "      - b"


def test_one_line_text_refuses_a_nested_rule():
    with pytest.raises(ValueError, match="outline"):
        Rule("and", (T("a"), Rule("or", (T("b"), T("c"))))).text({"a": ("A", "no A"), "b": ("B", "no B"),
                                                                   "c": ("C", "no C")})


def test_enumerate_nested_produces_depth_two_rules_only():
    rs = R.enumerate_nested(["a", "b", "c", "d"], ops=("and", "xor"), negations=False)
    assert rs and all(r.depth == 2 and r.arity == 3 for r in rs)
    assert len({r.rule_id for r in rs}) == len(rs)


# --------------------------------------------------------------------------------------- atoms

def test_atom_round_trips_and_evaluates():
    a = R.Atom("secreted")
    assert a.rule_id == "is(secreted)" and R.parse_rule(a.rule_id) == a
    assert a.evaluate({"secreted": True}) is True and a.evaluate({"secreted": None}) is R.UNKNOWN
    assert R.configs(a) == ([(True,)], [(False,)])


# ---------------------------------------------------------------- the analytic shortcut ceiling

@pytest.mark.parametrize("rule, want", [
    (Rule("and", (T("a"), T("b"))), 5 / 6),
    (Rule("or", (T("a"), T("b"))), 5 / 6),
    (Rule("xor", (T("a"), T("b"))), 0.5),
    (Rule("xor", (T("a"), Rule("xor", (T("b"), T("c"))))), 0.5),            # parity: no subset helps
    (Rule("and", (T("a"), Rule("xor", (T("b"), T("c"))))), 5 / 6),
    (Rule("or", (T("a"), Rule("and", (T("b"), T("c"))))), 0.9),             # nearly answerable from `a`
    (R.Atom("a"), 0.5),
])
def test_subset_ceiling_exact_values(rule, want):
    assert R.subset_ceiling(rule)["ceiling"] == pytest.approx(want)


def test_negation_does_not_change_a_ceiling():
    for op in R.OPS:
        assert R.subset_ceiling(Rule(op, (T("a", True), T("b"))))["ceiling"] == pytest.approx(
            R.subset_ceiling(Rule(op, (T("a"), T("b"))))["ceiling"])


# ------------------------------------------------- configuration-balanced construction (invariant 3)

def _skewed_pool(n=1500, seed=0):
    """Real property base rates are lopsided: here a=30%, b=12%, c=8%, d=20%, independent."""
    rng = random.Random(seed)
    rates = {"a": .30, "b": .12, "c": .08, "d": .20}
    return {f"P{i:04d}": {k: rng.random() < p for k, p in rates.items()} for i in range(n)}


@pytest.fixture(scope="module")
def skewed():
    pool = _skewed_pool()
    rules = R.enumerate_rules(list("abcd"), arity=2)
    byid = {r.rule_id: r for r in rules}
    old = R.assign(rules, pool, b=2, seed=1)
    new = R.assign_config_balanced(rules, pool, b=2, seed=1)
    return pool, rules, byid, old, new


def test_slot_first_construction_keeps_invariants_one_and_two(skewed):
    _pool, _rules, _byid, _old, new = skewed
    new.check()
    assert new.items and all(a == r for a, r in new.per_rule.values())
    assert all(a == r for a, r in new.per_protein.values())


def test_slot_first_construction_fills_every_configuration_to_within_one(skewed):
    """Level admissibility: every addition goes to a least-filled configuration of its rule side."""
    pool, _rules, byid, _old, new = skewed
    assert new.config_spread_max <= 1
    from collections import Counter
    cnt = Counter((it.rule_id, it.answer, tuple(pool[it.protein][x] for x in byid[it.rule_id].props))
                  for it in new.items)
    for rid in new.per_rule:
        r = byid[rid]
        acc, rej = R.configs(r)
        for ans, cs in ((True, acc), (False, rej)):
            v = [cnt[(rid, ans, c)] for c in cs]
            assert max(v) - min(v) <= 1, (rid, ans, v)


def test_need_first_construction_leaks_on_skewed_pools_and_slot_first_does_not(skewed):
    """The measured reason v3 exists. On lopsided base rates a reader of ONE property, fit to the
    corpus, scores far above the operator's floor on the need-first corpus -- xor included -- and at
    or below it on the slot-first corpus."""
    pool, _rules, byid, old, new = skewed
    leak_old = R.realized_shortcut_ceiling(old.items, byid, pool, seed=0)
    leak_new = R.realized_shortcut_ceiling(new.items, byid, pool, seed=0)
    assert leak_old["ceiling"] > leak_old["analytic"] + 0.10
    assert leak_old["by_op"]["xor"] > 0.75
    assert leak_new["ceiling"] <= leak_new["analytic"] + 0.05
    assert leak_new["by_op"]["xor"] <= 0.6


def test_shortcut_detector_is_not_fooled_by_an_analytic_policy(skewed):
    """An earlier detector fixed the policy analytically and so read exactly 0.5 for xor on ANY
    corpus. The cross-fit detector must see the skew it exists to detect."""
    pool, _rules, byid, old, _new = skewed
    assert R.realized_shortcut_ceiling(old.items, byid, pool)["by_op"]["xor"] > 0.7


def test_atoms_have_no_shortcut():
    pool = _skewed_pool(400)
    atoms = [R.Atom(k) for k in "abcd"]
    a = R.assign_config_balanced(atoms, pool, b=2, seed=0)
    a.check()
    rc = R.realized_shortcut_ceiling(a.items, {x.rule_id: x for x in atoms}, pool)
    assert rc["ceiling"] == pytest.approx(0.5)


def test_slot_first_construction_handles_nested_rules():
    pool = {f"P{i}": dict(zip("abc", c)) for i, c in
            enumerate(list(itertools.product([True, False], repeat=3)) * 40)}
    rules = [Rule("and", (T("a"), Rule("xor", (T("b"), T("c"))))),
             Rule("xor", (T("a"), Rule("xor", (T("b"), T("c"))))),
             Rule("or", (T("a", True), Rule("and", (T("b"), T("c", True)))))]
    a = R.assign_config_balanced(rules, pool, b=2, seed=0)
    a.check()
    assert a.items and a.config_spread_max <= 1


def test_units_no_rule_accepts_are_dropped_not_retried():
    """They froze rules in the first version: drawn from the head of a pool list, they failed every
    attempt. Now they never enter the construction."""
    pool = dict(_skewed_pool(300))
    pool["NEVER"] = {k: False for k in "abcd"}
    rules = R.enumerate_rules(list("abcd"), arity=2, ops=("and",), negations=False)
    a = R.assign_config_balanced(rules, pool, b=2, seed=0)
    assert "NEVER" not in a.per_protein


def test_slot_first_construction_is_deterministic_per_seed():
    pool = _skewed_pool(400)
    rules = R.enumerate_rules(list("abcd"), arity=2)
    k = lambda a: [(i.rule_id, i.protein, i.answer) for i in a.items]          # noqa: E731
    assert k(R.assign_config_balanced(rules, pool, seed=3)) == k(R.assign_config_balanced(rules, pool, seed=3))


def test_max_items_caps_the_corpus_in_whole_blocks():
    pool = _skewed_pool(800)
    rules = R.enumerate_rules(list("abcd"), arity=2)
    a = R.assign_config_balanced(rules, pool, b=2, seed=0, max_items=200)
    a.check()
    assert len(a.items) <= 200 and len(a.items) % 4 == 0


def test_table_evaluates_nested_rules_like_the_scalar_reference():
    pool = _skewed_pool(300)
    pool.update({f"U{i}": {"a": None, "b": True, "c": False, "d": True} for i in range(5)})
    tb = R.Table.from_mapping(pool, list("abcd"))
    for r in R.enumerate_nested(list("abcd"), ops=("and", "xor"))[:60]:
        v, k = tb.evaluate(r)
        for i, acc in enumerate(tb.index):
            want = r.evaluate(pool[acc])
            assert (not k[i]) if want is R.UNKNOWN else (k[i] and bool(v[i]) is want)


# --------------------------------------------------------------------------------------- splits

def _pool_rows(n=600, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        fam = f"IPR{rng.randrange(60):06d}"
        generic = "IPR999999"                         # carried by everyone: a generic domain
        rows.append({"accession": f"P{i:05d}", "interpro": [fam, generic],
                     "sequence": "M" + "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(30))})
    return rows


def test_protein_split_shares_no_specific_signature_across_sides():
    rows = _pool_rows()
    sp = S.protein_split(rows, seed=1, specific_max=200)
    by = {r["accession"]: r for r in rows}
    from collections import Counter
    freq = Counter(x for r in rows for x in r["interpro"])
    tr = {x for a in sp["train"] for x in by[a]["interpro"] if freq[x] <= 200}
    ev = {x for a in sp["eval"] for x in by[a]["interpro"] if freq[x] <= 200}
    assert sp["eval"] and sp["train"] and not tr & ev


def test_protein_split_allows_shared_generic_domains():
    rows = _pool_rows()
    sp = S.protein_split(rows, seed=1, specific_max=200)
    assert sp["eval"], "a domain carried by every protein must not purge the whole eval side"


def test_protein_split_purges_exact_sequence_duplicates():
    rows = _pool_rows()
    rows.append({"accession": "DUP", "interpro": ["IPR777777"], "sequence": rows[0]["sequence"]})
    sp = S.protein_split(rows, seed=1)
    if "P00000" in sp["train"]:
        assert "DUP" not in sp["eval"]


def test_protein_split_states_it_is_not_identity_clustered():
    assert "NOT identity-clustered" in S.protein_split(_pool_rows(), seed=1)["stats"]["criterion"]


def test_held_out_pairs_keep_every_primitive_in_training():
    """A held-out COMBINATION must not also be a held-out PRIMITIVE, or a failure there would not be
    a composition failure."""
    locs, feats = list("ABCDEFG"), list("uvwxyz")
    train, held = S.held_out_pairs(locs, feats, seed=7, fraction=0.4)
    assert held and not train & held
    assert {a for a, _ in train} == set(locs) and {b for _, b in train} == set(feats)


def test_held_out_pairs_respects_eligibility():
    locs, feats = list("ABC"), list("xyz")
    elig = [("A", "x"), ("A", "y"), ("B", "x"), ("B", "y"), ("C", "z"), ("A", "z"), ("C", "x")]
    _train, held = S.held_out_pairs(locs, feats, seed=0, fraction=0.5, eligible=elig)
    assert held <= set(elig)
