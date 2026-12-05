"""bm-abun (family A): the matched-pair sampler's invariants.

The family passed its gate (results/bm/abun/v1/summary.md), so these properties now carry a result.
Pinned here because each is easy to break silently: abundance matching is the entire construction
(it is what holds the biconditional at chance), gold must come from the measurement, the function
margin must exceed assay noise, and items must spread across proteins -- a greedy cap once filled a
3,000-item split from one protein, which would have made the clustered CI meaningless.
"""
from __future__ import annotations

import numpy as np
import pytest

from dnaharness.bm.families.abun import build_data as B, common as G


def _var(prot="P1", mut="A10G", pos=10, ab_q=0.60, fn=0.0, fn_bin=1, burial=12, sitedist=20.0):
    return {"prot": prot, "mut": mut, "wt": mut[0], "pos": pos, "mt": mut[-1],
            "ab": ab_q, "fn": fn, "ab_bin": 1 if ab_q >= 0.5 else 0, "fn_bin": fn_bin,
            "burial": burial, "sitedist": sitedist, "ab_q": ab_q, "fn_q": 0.5,
            "seq": "A" * 60}


def _pair_of(alive_kw=None, dead_kw=None, prot="P1"):
    """One retained-function variant and one lost-function variant, far apart in function score."""
    a = _var(prot=prot, mut="A10G", pos=10, fn=0.0, fn_bin=1, **(alive_kw or {}))
    d = _var(prot=prot, mut="L20P", pos=20, fn=5.0, fn_bin=0, **(dead_kw or {}))
    return [a, d]


def test_abundance_matching_is_enforced():
    """Two variants whose abundance percentiles differ by more than the tolerance never pair up.
    That matching is what puts the stated abundance at chance."""
    far = _pair_of(alive_kw={"ab_q": 0.20}, dead_kw={"ab_q": 0.20 + 10 * G.AB_MATCH})
    assert B.sample_pairs(far, np.random.default_rng(0), 10) == []
    near = _pair_of(alive_kw={"ab_q": 0.60}, dead_kw={"ab_q": 0.60})
    assert len(B.sample_pairs(near, np.random.default_rng(0), 10)) == 1


def test_gold_is_the_variant_that_lost_function():
    (p,) = B.sample_pairs(_pair_of(), np.random.default_rng(0), 10)
    assert p[p["gold"]]["mut"] == "L20P"


def _pool_with_spread(prot="P1", n=20):
    """Filler variants that set the assay's SD, all placed far from ab_q 0.60 so they cannot pair
    with the test variants. The margin is measured in assay SDs, so the SD has to be real: a
    two-variant pool makes it degenerate and the check cannot bite."""
    return [_var(prot=prot, mut=f"A{100+i}G", pos=100 + i, ab_q=0.05 + 0.01 * i,
                 fn=float(i) / 2.0, fn_bin=1) for i in range(n)]


def test_function_margin_below_assay_noise_is_rejected():
    """Two variants whose function scores are within MARGIN_SD of each other must not become an
    item: a wrong answer has to be a reasoning failure, not a measurement artefact."""
    close = _pool_with_spread() + [
        _var(prot="P1", mut="A10G", pos=10, ab_q=0.60, fn=5.0, fn_bin=1),
        _var(prot="P1", mut="L20P", pos=20, ab_q=0.60, fn=5.1, fn_bin=0)]
    assert B.sample_pairs(close, np.random.default_rng(0), 10) == []
    # the same construction with a margin above the assay's SD does produce an item
    apart = _pool_with_spread() + [
        _var(prot="P1", mut="A10G", pos=10, ab_q=0.60, fn=0.0, fn_bin=1),
        _var(prot="P1", mut="L20P", pos=20, ab_q=0.60, fn=20.0, fn_bin=0)]
    assert len(B.sample_pairs(apart, np.random.default_rng(0), 10)) == 1


def test_pairs_stay_within_one_protein_and_never_self_pair():
    cross = [_var(prot="P1", mut="A10G", fn=0.0, fn_bin=1),
             _var(prot="P2", mut="L20P", pos=20, fn=5.0, fn_bin=0)]
    assert B.sample_pairs(cross, np.random.default_rng(0), 10) == []
    same = _var(prot="P1", mut="A10G", fn=0.0, fn_bin=1)
    assert B.sample_pairs([same, dict(same)], np.random.default_rng(0), 10) == []


def test_answer_position_is_balanced():
    vs = []
    for i in range(400):
        vs += _pair_of(prot=f"P{i}")
    ps = B.sample_pairs(vs, np.random.default_rng(G.SEED), 10_000)
    assert len(ps) == 400
    first = sum(p["gold"] == "first" for p in ps) / len(ps)
    assert 0.40 < first < 0.60, first


def test_use_cap_is_respected():
    vs = [_var(prot="P1", mut="A10G", fn=0.0, fn_bin=1)]
    for i in range(10):
        vs.append(_var(prot="P1", mut=f"L{20+i}P", pos=20 + i, fn=5.0 + i, fn_bin=0))
    ps = B.sample_pairs(vs, np.random.default_rng(0), 100)
    used = sum(1 for p in ps if "A10G" in (p["first"]["mut"], p["second"]["mut"]))
    assert used <= G.MAX_USES


def test_items_spread_across_proteins_rather_than_filling_from_the_first():
    """The regression: a global early return filled the whole cap from one protein."""
    vs = []
    for prot in ("P1", "P2", "P3", "P4"):
        for i in range(50):
            vs += _pair_of(prot=prot)
            vs[-1]["mut"] = f"L{20+i}P"
            vs[-1]["pos"] = 20 + i
            vs[-2]["mut"] = f"A{10+i}G"
            vs[-2]["pos"] = 10 + i
    ps = B.sample_pairs(vs, np.random.default_rng(G.SEED), 40)
    assert len({p["prot"] for p in ps}) == 4, {p["prot"] for p in ps}
    assert len(ps) <= 40


def test_route_filter_selects_the_held_out_route():
    """pairs-route holds out the active-site route: the variant that lost function must sit AT the
    functional surface, not away from it."""
    at_surface = _pair_of(dead_kw={"sitedist": 3.0})
    away = _pair_of(dead_kw={"sitedist": 30.0})
    assert len(B.sample_pairs(at_surface, np.random.default_rng(0), 10, route="surface")) == 1
    assert B.sample_pairs(away, np.random.default_rng(0), 10, route="surface") == []
    assert len(B.sample_pairs(away, np.random.default_rng(0), 10, route="stability")) == 1


def test_kcne1_is_excluded_and_site_is_not_a_functional_surface():
    """KCNE1's only UniProt site record is a centipede-toxin contact, unrelated to the measured
    KCNQ1-modulation function, and the complex models it as an unassigned trace. Excluding it is a
    statement about the SOURCE, so the exclusion must be declared, not inferred from how it scores."""
    assert "KCNE1_HUMAN" in G.EXCLUDE
    assert "KCNE1_HUMAN" not in G.SURFACE
    # the catch-all SITE category must never become a functional surface
    import inspect
    src = inspect.getsource(B._uniprot_sites)
    assert '"Active site", "Binding site"' in src
    assert '"Site"' not in src.split("for f in")[1]


def test_every_surface_source_is_declared_for_each_included_protein():
    for prot in G.PAIRS:
        if prot in G.EXCLUDE:
            continue
        assert prot in G.SURFACE, prot
        assert G.SURFACE[prot][0] in ("uniprot", "cplx")


def test_gate_thresholds_are_pre_registered_and_the_t_deviation_is_recorded():
    for k in ("construction_w_max", "mechanism_identifiability", "mechanism_window",
              "shortcut_max", "min_proteins"):
        assert k in G.GATE
    # the deviation from family T's statistics_floor must be argued in the module, not silent
    assert "statistics_floor" in G.__doc__ or "statistics_floor" in open(G.__file__).read()
