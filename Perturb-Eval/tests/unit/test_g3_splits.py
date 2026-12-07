"""G3 split engine: determinism, hard lineage (T-L01), target holdout (G02), family groups (T-L03), crossed G05."""

from __future__ import annotations

from perturb_eval.data.lineage import LineageGraph
from perturb_eval.splits.assign import (Unit, audit, audit_targets, coverage, crossed, dose_fold, grouped_hash,
                                        leave_group_out, salted_u)

FR = {"train": 0.70, "dev": 0.15, "test": 0.15}


def _world(n_targets=60):
    units, g, t = [], LineageGraph(), LineageGraph()
    for i in range(n_targets):
        tid = f"HGNC:{i}"
        t.add(f"tgt:{tid}")
        for cl in ("K562", "RPE1", "HepG2"):
            node = f"cond:{cl}:{tid}"
            g.add(node)
            units.append(Unit(node, "D02" if cl != "HepG2" else "D03", (tid,), "crispri", cell_line=cl,
                              study="D02" if cl != "HepG2" else "D03"))
        # two guide constructs of the K562 condition, and a derived QA row: same material
        g.link(f"construct:K562:{tid}:a", f"cond:K562:{tid}", "hard", "same_condition")
        g.link(f"D01:k562:pert:{tid}", f"cond:K562:{tid}", "hard", "derived_qa_row")
    # a readthrough target joins targets 0 and 1
    t.link("tgt:HGNC:0", "tgt:HGNC:1", "hard", "readthrough_constituent")
    # a combination of targets 2 and 3 (CRISPRa)
    units.append(Unit("cond:K562:combo23", "D04", ("HGNC:2", "HGNC:3"), "crispra", cell_line="K562", study="D04"))
    g.add("cond:K562:combo23")
    return units, g, t


def test_salted_hash_is_deterministic_and_salt_dependent():
    assert salted_u("s", "k") == salted_u("s", "k") and salted_u("s", "k") != salted_u("t", "k")


def test_G01_pair_respects_hard_lineage_and_is_stable():
    units, g, t = _world()
    a = grouped_hash("G01", units, g, salt="pe-G01", fractions=FR)
    b = grouped_hash("G01", list(reversed(units)), g, salt="pe-G01", fractions=FR)
    assert a.digest() == b.digest()  # input order cannot change membership
    assert audit(a, g) == []
    assert set(a.counts()) == {"train", "dev", "test"}


def test_G02_target_holdout_spans_contexts_combinations_and_readthrough():
    units, g, t = _world()
    s = grouped_hash("G02", units, g, salt="pe-G02", fractions=FR, by_target=True, target_identity=t)
    assert audit(s, g) == [] and audit_targets(s, units, t) == []
    # all contexts of one target share a partition
    for i in range(60):
        parts = {s.assignment[f"cond:{cl}:HGNC:{i}"] for cl in ("K562", "RPE1", "HepG2")}
        assert len(parts) == 1
    # the combination goes with both of its components, and readthrough constituents 0/1 travel together
    assert s.assignment["cond:K562:combo23"] == s.assignment["cond:K562:HGNC:2"] == s.assignment["cond:K562:HGNC:3"]
    assert s.assignment["cond:K562:HGNC:0"] == s.assignment["cond:K562:HGNC:1"]
    # G01 (no target constraint) does put some target on both sides: the profiles really differ
    p = grouped_hash("G01", units, g, salt="pe-G02", fractions=FR)
    assert audit_targets(p, units, t)


def test_G03_family_multi_membership_merges_and_giant_component_is_excluded():
    units, g, t = _world()
    fam = {f"HGNC:{i}": ["famA"] for i in range(10, 20)}
    fam["HGNC:20"] = ["famA", "famB"]
    fam["HGNC:21"] = ["famB"]
    s = grouped_hash("G03", units, g, salt="pe-G03", fractions=FR, by_target=True, target_identity=t,
                     family_of=fam)
    parts = {s.assignment[f"cond:K562:HGNC:{i}"] for i in list(range(10, 22))}
    assert len(parts) == 1  # famA ∪ famB through the multi-member gene (conservative component)
    giant = grouped_hash("G03", units, g, salt="pe-G03", fractions=FR, by_target=True, target_identity=t,
                         family_of=fam, max_group_frac=0.10)
    assert giant.meta["excluded_giant_groups"] and \
        giant.assignment["cond:K562:HGNC:10"] == "excluded_giant_component"


def test_G04_context_holdout_and_G05_crossed():
    units, g, t = _world()
    ctx = leave_group_out("G04", units, g, axis="cell_line", held_out=["K562"], salt="pe-G04", fractions=FR,
                          target_identity=t)
    assert all(ctx.assignment[u.node] == "test" for u in units if u.cell_line == "K562")
    assert all(ctx.assignment[u.node] != "test" for u in units if u.cell_line != "K562")
    assert audit(ctx, g) == []
    tgt = grouped_hash("G02", units, g, salt="pe-G02", fractions=FR, by_target=True, target_identity=t)
    g05 = crossed("G05", tgt, ctx)
    for u in units:
        p = g05.assignment[u.node]
        if p == "test":
            assert u.cell_line == "K562" and tgt.assignment[u.node] == "test"
        elif p in ("train", "dev"):
            assert u.cell_line != "K562" and tgt.assignment[u.node] != "test"
    assert "excluded_crossed" in g05.counts()
    cov = coverage(g05, units)
    assert cov["by_context"]["K562"].get("train", 0) == 0


def test_G08_dose_folds():
    units = [Unit(f"cond:A549:drug{d}:{dose}", "D06", (f"compound:drug{d}",), "chemical", cell_line="A549",
                  dose=dose, compound=f"drug{d}") for d in range(3) for dose in ("10nM", "100nM", "1uM", "10uM")]
    interp = dose_fold("G08", units, test_doses=["100nM", "1uM"], fold="interpolation")
    extrap = dose_fold("G08", units, test_doses=["10uM"], fold="extrapolation")
    assert interp.counts() == {"test": 6, "train": 6} and extrap.counts() == {"test": 3, "train": 9}
