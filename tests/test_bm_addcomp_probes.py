"""Family D's probe stage: the feature firewall, the W-vs-R contrast, and the gate's precondition.

sklearn lives in `bm-brp`, not in `main` where pytest runs, so nothing here fits a model. What it
does cover is everything that decides whether a fitted number would MEAN anything:

  * the feature firewall. `ddg_a`, `ddg_b`, `add`, `g_wt` and `headroom` are the atoms the model is
    supposed to read; as features they would hand every route the answer. Family T's W legitimately
    used them, so this is a live way to get family D wrong by copying the template.
  * W and R must see the SAME features. The contrast is "same information, different composition",
    and it is worthless if the two feature sets drift apart.
  * `naive_route` must pick the better route, not the per-item maximum.
  * the registered precondition: `atom_probe` below its bar is INCONCLUSIVE, never NO-GO.
"""
import numpy as np
import pytest

from dnaharness.bm.families.addcomp import common as G
from dnaharness.bm.families.addcomp import esm_atoms as E
from dnaharness.bm.families.addcomp import probes as P
from dnaharness.bm.families.addcomp import step0 as S0
from tests.test_bm_addcomp_gate import SPLIT, triple

SEQ = "MLEGKVKWFNSEKGFGFIEVEGQDDVFVHFSAIQGEGFKTLEEGQAVSFEIVEGNRGPQAANVTKEA"


def t(**over):
    d = triple(**over)
    d["seq"] = SEQ
    d["dom_len"] = len(SEQ)
    return d


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    """Default to no ESM store, so the hand-feature path is what the tests exercise unless they say
    otherwise. The module caches the store, so the cache must be cleared too."""
    monkeypatch.setattr(P, "_STORE", None)
    monkeypatch.setattr(P, "_STORE_LOADED", False)
    monkeypatch.setattr(E, "load", lambda path=None: None)


# ---- the feature firewall ------------------------------------------------------------------------

FORBIDDEN = ("ddg_a", "ddg_b", "ddg_d", "add", "coup", "g_wt", "g_d", "headroom", "err")


def test_no_measured_quantity_is_an_atom_feature():
    """THE guard. Any of these as a feature hands the answer to W, S and R alike, and the resulting
    accuracies would look excellent while measuring nothing."""
    for bad in FORBIDDEN:
        assert bad not in P.ATOM_FEATS, f"{bad} is a measurement, not a sequence feature"
        assert bad not in P.SHORTCUT_FEATS
        assert bad not in P.STRUCT_FEATS


def test_atom_features_never_emits_a_measured_quantity():
    f = P.atom_features(t(), "a")
    assert not (set(f) & set(FORBIDDEN)), f"leaked: {sorted(set(f) & set(FORBIDDEN))}"


def test_structure_is_excluded_from_the_registered_atom_probe():
    """Section 13: for a law whose premise is geometry, feature ablation cannot isolate the mechanism.
    Burial and Cbeta distance are available but belong to the diagnostic bound only."""
    assert "burial" not in P.ATOM_FEATS and "d3" not in P.ATOM_FEATS
    assert set(P.STRUCT_FEATS) == {"burial", "d3"}


def test_w_and_r_see_the_same_features():
    """The contrast is same information / different composition, so the pair list must be exactly the
    atom list over both substitutions, plus their separation."""
    af = P.atom_feature_names()
    pair = [f"{k}_{s}" for k in af for s in ("a", "b")] + ["seq_sep"]
    cand = P.candidate_features(t())
    assert all(k in cand for k in pair), "W cannot read a feature R uses"
    assert len(pair) == 2 * len(af) + 1


# ---- feature mechanics ---------------------------------------------------------------------------

def test_atom_features_reads_the_right_residue():
    """Positions are 1-based in the corpus. An off-by-one here would silently feature the neighbour."""
    pos = 5
    f = P.atom_features(t(pos_a=pos), "a")
    assert f["hyd_wt"] == G.KD["V"] and f["hyd_mt"] == G.KD["A"]   # the triple's wt_a/mt_a
    assert f["pos_rel"] == pytest.approx(pos / len(SEQ))


def test_context_window_excludes_the_mutated_position_itself():
    """The local window is a burial proxy from the neighbours; including position i would smuggle the
    wild-type residue in twice and partly duplicate `hyd_wt`."""
    f = P.atom_features(t(pos_a=30), "a")
    i = 29
    win = [G.KD[c] for j, c in enumerate(SEQ) if abs(j - i) <= P.CTX and j != i]
    assert f["ctx_hyd"] == pytest.approx(float(np.mean(win)))


def test_context_window_is_clipped_at_both_termini():
    for pos in (1, 2, len(SEQ) - 1, len(SEQ)):
        f = P.atom_features(t(pos_a=pos), "a")
        assert np.isfinite(f["ctx_hyd"]) and 0.0 <= f["ctx_hyd_frac"] <= 1.0


def test_candidate_features_suffixes_both_substitutions_and_sums_the_aggregates():
    it = t(pos_a=10, pos_b=30)
    c = P.candidate_features(it)
    fa, fb = P.atom_features(it, "a"), P.atom_features(it, "b")
    assert c["hyd_wt_a"] == fa["hyd_wt"] and c["hyd_wt_b"] == fb["hyd_wt"]
    assert c["d_hyd_sum"] == pytest.approx(fa["d_hyd"] + fb["d_hyd"])
    assert c["seq_sep"] == pytest.approx(abs(30 - 10))


# ---- the decision rule ---------------------------------------------------------------------------

def test_decide_scores_a_tie_as_half():
    """Matches the suite's unmapped=0.5 convention, so an undecided route reads as chance. Scoring a
    tie as wrong would make a constant-output probe look worse than chance."""
    items = S0.match([t(pos_a=1, ddg_d=1.0), t(pos_a=2, ddg_d=5.0)])
    assert P._decide(items, np.array([1.0]), np.array([1.0]))[0] == 0.5


def test_decide_follows_the_larger_predicted_effect():
    items = S0.match([t(pos_a=1, ddg_d=1.0), t(pos_a=2, ddg_d=5.0)])
    it = items[0]
    gold = S0.gold_more_destabilising(it)
    hi, lo = (np.array([9.0]), np.array([1.0])) if gold == "a" else (np.array([1.0]), np.array([9.0]))
    assert P._decide(items, hi, lo)[0] == 1.0
    assert P._decide(items, lo, hi)[0] == 0.0


def test_naive_route_picks_the_better_route_not_the_per_item_maximum():
    """THE second guard. `np.maximum(w, s)` would be an oracle over routes that no model has, and it
    would make `harness_premium` nearly unclearable by construction."""
    w = np.array([1.0, 1.0, 0.0, 0.0])      # 0.50
    s = np.array([0.0, 0.0, 1.0, 0.0])      # 0.25
    assert P.naive_route(w, s).tolist() == w.tolist()
    assert P.naive_route(s, w).tolist() == w.tolist(), "selection must not depend on argument order"
    assert float(np.mean(P.naive_route(w, s))) < float(np.mean(np.maximum(w, s)))


def test_balanced_accuracy_is_half_for_a_constant_answer():
    y = np.array([True] * 70 + [False] * 30)
    assert P._bal_acc(y, np.ones(100, bool)) == pytest.approx(0.5)
    assert P._bal_acc(y, np.zeros(100, bool)) == pytest.approx(0.5)
    assert P._bal_acc(y, y) == pytest.approx(1.0)


# ---- rows and clustering -------------------------------------------------------------------------

def test_atom_rows_deduplicates_a_single_shared_by_many_doubles():
    """A single appears in every double that uses it. Counting it once per double would weight the
    probe's training set by how often the library reused a position."""
    shared = [t(pos_a=10, pos_b=p, ddg_d=float(p)) for p in (20, 30, 40)]
    rows = P.atom_rows(shared)
    keys = [(r["domain"], r["sub"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert sum(1 for r in rows if r["sub"] == "A10G") == 1


def test_groups_cluster_by_domain_cluster_not_by_domain():
    """Domains within an MMseqs cluster share homology, so clustering by domain would understate
    every CI."""
    its = [{"domain": d, "a": t(domain=d), "b": t(domain=d), "gold_first": True}
           for d in ("EvalDom", "SatDom", "EvalDom2")]
    vec = {"R": np.array([1.0, 0.0, 1.0])}
    gs = P._groups(its, SPLIT, vec)
    # EvalDom and SatDom are both cluster E1; EvalDom2 is E2.
    assert sorted(len(g) for g in gs) == [1, 2]


def test_groups_carry_every_route_for_each_item():
    its = [{"domain": "EvalDom", "a": t(), "b": t(), "gold_first": True}]
    gs = P._groups(its, SPLIT, {"R": np.array([1.0]), "W": np.array([0.0])})
    assert gs[0][0] == {"R": 1.0, "W": 0.0}


# ---- the ESM store -------------------------------------------------------------------------------

def test_atom_feature_names_grows_only_when_the_store_is_present(monkeypatch):
    assert P.atom_feature_names() == tuple(P.ATOM_FEATS)
    monkeypatch.setattr(P, "_STORE", {"index": {}, "mask_lp": np.zeros((0, 20)),
                                      "wt_lp": np.zeros((0, 20))})
    monkeypatch.setattr(P, "_STORE_LOADED", True)
    assert P.atom_feature_names() == tuple(P.ATOM_FEATS) + tuple(E.FEATS)


def test_esm_features_are_nan_without_a_store_so_the_probe_sees_missing_not_neutral():
    """0.0 would be a specific and wrong claim -- a neutral substitution at a maximally tolerant
    site. HistGradientBoosting handles NaN natively."""
    f = E.features(None, "D1", 10, "V", "A")
    assert set(f) == set(E.FEATS) and all(np.isnan(v) for v in f.values())


def test_esm_features_compute_the_marginal_in_the_right_direction():
    """A substitution the model dislikes must score NEGATIVE: log p(mt) - log p(wt)."""
    lp = np.full((1, 20), -5.0, dtype=np.float32)
    lp[0, E.AA.index("V")] = -0.1          # wild type strongly favoured
    lp[0, E.AA.index("A")] = -3.0
    store = {"index": {"D1|10": 0}, "mask_lp": lp, "wt_lp": lp}
    f = E.features(store, "D1", 10, "V", "A")
    assert f["esm_mask_marg"] == pytest.approx(-3.0 - -0.1)
    assert f["esm_wt_lp"] == pytest.approx(-0.1)
    assert f["esm_entropy"] > 0


def test_esm_features_are_nan_for_a_site_the_store_does_not_hold():
    store = {"index": {"D1|10": 0}, "mask_lp": np.zeros((1, 20)), "wt_lp": np.zeros((1, 20))}
    assert all(np.isnan(v) for v in E.features(store, "D1", 99, "V", "A").values())


def test_sites_needed_deduplicates_and_covers_both_substitutions():
    ts = [t(pos_a=10, pos_b=30), t(pos_a=10, pos_b=40)]
    seqs, sites = E.sites_needed(ts)
    assert seqs == {"D1": SEQ}
    assert sites == [("D1", 10), ("D1", 30), ("D1", 40)]


# ---- the gate ------------------------------------------------------------------------------------

def _m(**over):
    m = {"split": "pairs-ood", "n_items": 3000, "n_clusters": 22, "n_train_items": 3000,
         "n_flat_rows": 5000, "esm_store": True, "atom_features": list(P.ATOM_FEATS),
         "atom_probe": {"bal_acc": 0.78, "spearman": 0.5, "n_train": 1, "n_held": 1},
         "atom_probe_struct": {"bal_acc": 0.80, "spearman": 0.55, "n_train": 1, "n_held": 1},
         "acc": {k: {"point": v, "lo": v - 0.03, "hi": v + 0.03}
                 for k, v in (("O", 0.82), ("R", 0.70), ("W", 0.60), ("S", 0.56), ("N", 0.60))},
         "naive_route": "W", "shortcuts": {"d_hyd_sum": 0.56}, "best_shortcut": "d_hyd_sum",
         "harness_premium": {"point": 0.10, "lo": 0.05, "hi": 0.15},
         "r_minus_w": {"point": 0.10, "lo": 0.05, "hi": 0.15},
         "equal_k": 0.5, "gold_at_pos0": 0.5}
    for k, v in over.items():
        m[k] = v
    return m


def _c(m):
    return {label: ok for label, ok, _ in P.checks(m)}


def test_a_healthy_measurement_is_GO_with_the_model_check_deferred():
    c = _c(_m())
    assert c["sequence removed -> chance"] is None, "no_bio needs a model arm, not a probe"
    assert all(v for v in c.values() if v is not None)
    assert P.verdict(_m()) == "GO"


def test_atom_probe_below_its_bar_is_INCONCLUSIVE_not_NOGO():
    """The registered precondition. With the atoms unreadable, R's only ingredient is at chance, so
    a non-positive premium is a method failure and must never be reported as a finding about
    composition. This is what the first run hit (atom_probe 0.538, premium -0.031)."""
    m = _m(atom_probe={"bal_acc": 0.538, "spearman": 0.14, "n_train": 1, "n_held": 1},
           harness_premium={"point": -0.031, "lo": -0.066, "hi": 0.004})
    assert P.verdict(m) == "INCONCLUSIVE"


def test_a_zero_premium_with_readable_atoms_is_NOGO():
    """Once the atoms ARE readable, a premium whose CI includes 0 is a real finding: composing adds
    nothing measurable, and the registration declared that a NO-GO for this family."""
    m = _m(harness_premium={"point": 0.01, "lo": -0.02, "hi": 0.04})
    assert _c(m)["harness premium"] is False
    assert P.verdict(m) == "NO-GO"


def test_a_positive_point_with_a_ci_touching_zero_still_fails():
    m = _m(harness_premium={"point": 0.06, "lo": -0.001, "hi": 0.12})
    assert _c(m)["harness premium"] is False


def test_a_naive_route_that_already_solves_the_split_fails():
    """Family T's death shape: no window in which a harness can show anything."""
    acc = dict(_m()["acc"])
    acc["W"] = {"point": 0.78, "lo": 0.74, "hi": 0.82}
    assert _c(_m(acc=acc))["naive headroom"] is False


def test_checks_cover_every_probe_stage_threshold():
    """A threshold registered but never evaluated is not a gate. `common` partitions the GATE dict by
    stage, so the probe stage must reach all of its share and none of the others."""
    assert len(P.checks(_m())) == len(G.PROBE_CHECKS) + len(G.MODEL_CHECKS)
    assert set(G.MODEL_CHECKS) == {"no_bio_max"}


# ---- the premium ceiling -------------------------------------------------------------------------
# Derived, not a threshold: the oracle is what a PERFECT atom probe scores, so `oracle - naive`
# bounds `harness_premium` from above. It is what showed that `pairs-comp` cannot clear 0.05 at any
# extraction quality, which no single reported number made visible.

def test_premium_ceiling_bounds_the_premium_from_above():
    m = _m()
    ceiling = m["acc"]["O"]["point"] - max(m["acc"]["W"]["point"], m["acc"]["S"]["point"])
    assert ceiling == pytest.approx(0.82 - 0.60)
    assert m["harness_premium"]["point"] <= ceiling + 1e-9


def test_render_flags_a_ceiling_below_the_bar():
    """The pairs-comp case: oracle 0.667 against a flat route at 0.623 leaves +0.044, under the 0.05
    bar, so the split asks for something arithmetically impossible."""
    acc = {k: {"point": v, "lo": v - 0.03, "hi": v + 0.03}
           for k, v in (("O", 0.667), ("R", 0.563), ("W", 0.623), ("S", 0.581), ("N", 0.623))}
    out = P.render(_m(acc=acc, premium_ceiling=0.667 - 0.623,
                      harness_premium={"point": -0.061, "lo": -0.108, "hi": -0.022}))
    assert "unreachable even with a PERFECT" in out


def test_render_does_not_flag_a_healthy_ceiling():
    assert "unreachable" not in P.render(_m(premium_ceiling=0.198))


def test_measure_reads_a_derived_split_from_its_base_arm():
    """`pools()` holds four base arms only, so `measure` must route a derived split through
    `items_for` -- it raised KeyError('pairs-comp') before this was wired."""
    assert "pairs-comp" in G.DERIVED and G.DERIVED["pairs-comp"] == "pairs-ood"
    assert "pairs-comp" not in S0.pools([], SPLIT)
    import inspect
    src = inspect.getsource(P.measure)
    assert "items_for" in src and "S0.match(pool[split_name]" not in src


# ---- the power curve's error model ---------------------------------------------------------------
# The first version modelled extraction error as independent per substitution and concluded the atom
# probe needed Spearman ~0.87, which was a false NO-GO: the ESM probe then measured 0.306 and scored
# R = 0.650, where that curve predicted ~0.555. Both candidates share a domain, so the domain-level
# part of the error cancels in the comparison.

def test_power_curve_defaults_to_a_domain_shared_error_model():
    """The default must not be the independent model that produced the wrong answer."""
    import inspect
    sig = inspect.signature(P.power_curve)
    assert sig.parameters["shared"].default == 0.90


def test_shared_error_raises_achievable_accuracy_at_equal_quality(monkeypatch):
    """The mechanism, on synthetic items: at the same extraction quality, moving error from the
    per-substitution term to the per-domain term must RAISE accuracy, because the matched pair
    cancels anything common to the domain."""
    items = [{"domain": "D", "a": _pair_t(3.0, 0.0, 1.0), "b": _pair_t(2.0, 2.0, 9.0),
              "gold_first": True}] * 40
    monkeypatch.setattr(S0, "load_triples", lambda path=None: [t()])
    monkeypatch.setattr(S0, "load_split", lambda path=None: SPLIT)
    monkeypatch.setattr(S0, "pools", lambda tr, sp: {"pairs-ood": []})
    monkeypatch.setattr(S0, "items_for", lambda name, pool, seed=0, cap=None: items)
    indep = P.power_curve("pairs-ood", rhos=(0.3,), reps=8, shared=0.0)["curve"][0]
    sharedm = P.power_curve("pairs-ood", rhos=(0.3,), reps=8, shared=0.95)["curve"][0]
    assert sharedm["R_acc"] > indep["R_acc"], (
        "a domain-shared error must cancel in a within-domain comparison")


def test_power_curve_records_which_error_model_produced_it():
    """Any power claim has to say which model it used, or the number is not interpretable -- that
    omission is what let the independent-error figure be quoted as a verdict."""
    import inspect
    assert "shared_error_fraction" in inspect.getsource(P.power_curve)
    assert "domain-shared error fraction" in inspect.getsource(P.render_power)


def _pair_t(ddg_a, ddg_b, ddg_d, **over):
    d = t(**over)
    d["ddg_a"], d["ddg_b"], d["ddg_d"] = ddg_a, ddg_b, ddg_d
    d["add"] = ddg_a + ddg_b
    return d
