"""bm-coup (family T): the matched-pair sampler's invariants.

The family did not pass its gate (results/bm/coup/v1/summary.md), but the sampler is the template for
the rest of the mechanism suite, so the properties that are easy to break silently are pinned here:
matching is enforced, gold comes from the measurement, the margin exceeds the propagated error, and
the answer's position is balanced.
"""
from __future__ import annotations

import math
import random

from dnaharness.bm.families.coup import build_data as B, common as G


def _triple(dom="D1", mut="A1G:L9P", pa=1, pb=9, d3=5.0, coup=-1.0, err=0.1, add=2.0,
            g_wt=4.0, designed=False):
    return {
        "domain": dom, "designed": designed, "dom_len": 60, "seq": "A" * 60, "mut": mut,
        "sub_a": mut.split(":")[0], "sub_b": mut.split(":")[1], "pos_a": pa, "pos_b": pb,
        "wt_a": "A", "mt_a": "G", "wt_b": "L", "mt_b": "P", "seq_sep": abs(pa - pb), "d3": d3,
        "burial_a": 10, "burial_b": 12, "ddg_a": add / 2, "ddg_b": add / 2, "ddg_d": add + coup,
        "add": add, "coup": coup, "err": err, "g_wt": g_wt, "g_d": g_wt - (add + coup),
        "headroom": g_wt - add, "unsaturated": True, "resolvable": abs(coup) > err,
    }


def test_matching_is_enforced():
    """Two doubles whose additive predictions differ by more than the tolerance never pair up --
    that matching is what puts the numbers in the prompt at chance."""
    a = _triple(mut="A1G:L9P", add=2.0, coup=-0.2)
    b = _triple(mut="A2G:L8P", pa=2, pb=8, add=2.0 + 10 * G.ADD_MATCH, coup=-2.0)
    assert B.sample_pairs([a, b], random.Random(0), 10) == []
    c = _triple(mut="A2G:L8P", pa=2, pb=8, add=2.0, coup=-2.0)
    assert len(B.sample_pairs([a, c], random.Random(0), 10)) == 1


def test_gold_is_the_larger_deviation_and_margin_exceeds_error():
    a = _triple(mut="A1G:L9P", coup=-0.2, err=0.05)
    b = _triple(mut="A2G:L8P", pa=2, pb=8, coup=-2.0, err=0.05)
    (p,) = B.sample_pairs([a, b], random.Random(0), 10)
    gold = p[p["gold"]]
    assert abs(gold["coup"]) == 2.0
    assert p["d_coup"] > G.MARGIN_MULT * p["pair_err"]
    # pair_err is stored rounded to 4 decimals
    assert math.isclose(p["pair_err"], math.sqrt(0.05 ** 2 + 0.05 ** 2), abs_tol=1e-4)


def test_margin_below_noise_is_rejected():
    """Indistinguishable couplings must not become an item: a wrong answer has to be a reasoning
    failure, not a measurement artefact."""
    a = _triple(mut="A1G:L9P", coup=-1.00, err=0.5)
    b = _triple(mut="A2G:L8P", pa=2, pb=8, coup=-1.05, err=0.5)
    assert B.sample_pairs([a, b], random.Random(0), 10) == []


def test_saturated_triples_are_excluded():
    """g_d below the unfolded floor means the double is off the assay's scale, where apparent
    coupling is dynamic range rather than biology."""
    a = _triple(mut="A1G:L9P", coup=-0.2)
    b = _triple(mut="A2G:L8P", pa=2, pb=8, coup=-2.0)
    for t in (a, b):
        t["unsaturated"] = False
    assert B.sample_pairs([a, b], random.Random(0), 10) == []


def test_pairs_stay_within_one_domain_and_never_self_pair():
    a = _triple(dom="D1", mut="A1G:L9P", coup=-0.2)
    b = _triple(dom="D2", mut="A2G:L8P", pa=2, pb=8, coup=-2.0)
    assert B.sample_pairs([a, b], random.Random(0), 10) == []
    assert B.sample_pairs([a, a], random.Random(0), 10) == []


def test_answer_position_is_balanced():
    tri = []
    for i in range(400):
        tri.append(_triple(dom=f"D{i}", mut="A1G:L9P", coup=-0.2, err=0.02))
        tri.append(_triple(dom=f"D{i}", mut="A2G:L8P", pa=2, pb=8, coup=-2.0, err=0.02))
    ps = B.sample_pairs(tri, random.Random(G.SEED), 10_000)
    assert len(ps) == 400
    first = sum(p["gold"] == "first" for p in ps) / len(ps)
    assert 0.40 < first < 0.60, first


def test_use_cap_is_respected():
    tri = [_triple(mut="A1G:L9P", coup=-0.2, err=0.02)]
    for i in range(10):
        tri.append(_triple(mut=f"A{i+2}G:L8P", pa=i + 2, pb=8, coup=-2.0 - i * 0.3, err=0.02))
    ps = B.sample_pairs(tri, random.Random(0), 100)
    used = sum(1 for p in ps if "A1G:L9P" in (p["first"]["mut"], p["second"]["mut"]))
    assert used <= G.MAX_USES


def test_contrast_mode_requires_both_arms():
    """The original design: one contacting double, one distant. MegaScale cannot fill it, so the
    flag stays available but is not the default."""
    near = _triple(mut="A1G:L9P", d3=5.0, coup=-0.2, err=0.02)
    far = _triple(mut="A2G:L8P", pa=2, pb=8, d3=G.DISTANT_A + 1, coup=-2.0, err=0.02)
    assert len(B.sample_pairs([near, far], random.Random(0), 10, contrast=True)) == 1
    assert B.sample_pairs([near, _triple(mut="A3G:L7P", pa=3, pb=7, d3=6.0, coup=-2.0, err=0.02)],
                          random.Random(0), 10, contrast=True) == []


def test_is_designed_matches_the_de_novo_naming():
    assert G.is_designed("EEHEE_rd3_0019.pdb")
    assert G.is_designed("HHH_rd1_0244.pdb")
    assert not G.is_designed("1A0N.pdb")
