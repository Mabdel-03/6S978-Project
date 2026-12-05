"""Family B's property registry and data derivation (`families/rulecomp/common.py`, `build_data.py`).

The registry is a set of UniProt query strings, and a wrong one fails *quietly* -- it returns rows,
just the wrong rows, and every downstream count inherits the error. So the invariants that can be
checked without the network are checked here, and the live counts are pinned in
`docs/OOD_REASONING_TASKS.md` against the date they were measured.

The single most dangerous query property is the evidence asymmetry: a Tier-1 negative must be
`NOT ft_x:*` (absent at EVERY evidence level), never `NOT ft_x_exp:*` (merely not experimentally
confirmed). The second form would silently fill the negative class with proteins a sequence-based
predictor *did* call, which is exactly the GO-GPT flaw this family exists to avoid.
"""
from __future__ import annotations

import pytest

from dnaharness.bm.families.rulecomp import common as G
from dnaharness.bm.families.rulecomp import rules as RL


# ------------------------------------------------------------------------------- the registry


def test_property_keys_are_unique_within_a_tier():
    for tier in (1, 2):
        keys = [p.key for p in G.properties(tier)]
        assert len(keys) == len(set(keys)), tier


def test_tier_one_has_seven_locations_and_six_features():
    props = G.properties(1)
    assert sum(p.kind == "location" for p in props) == 7
    assert sum(p.kind == "feature" for p in props) == 6
    assert all(p.tier == 1 for p in props)


def test_transmembrane_is_tier_two_only():
    """599 experimentally evidenced pool proteins cannot carry a held-out-family split on top of the
    double balancing, so it is dropped from the headline tier rather than quietly weakening it."""
    assert "transmembrane" not in {p.key for p in G.properties(1)}
    assert "transmembrane" in {p.key for p in G.properties(2)}
    assert G.DROPPED_T1["transmembrane"] == 599


def test_every_tier_one_feature_negative_requires_absence_at_all_evidence_levels():
    """The query that would wreck the family if written the other way round. `NOT ft_x_exp:*` would
    put predictor-called proteins in the negative class; `NOT ft_x:*` excludes them."""
    for p in G.properties(1):
        if p.kind != "feature":
            continue
        assert p.negative.startswith("NOT ")
        assert not p.negative.endswith("_exp:*"), p.key
        field = p.negative[len("NOT "):].removesuffix(":*")
        assert p.positive == f"{field}_exp:*", (p.key, p.positive)
        assert p.unknown == f"{field}:* AND NOT {field}_exp:*", p.key


def test_tier_one_features_have_an_unknown_band_and_locations_do_not():
    for p in G.properties(1):
        assert bool(p.unknown) == (p.kind == "feature"), p.key


def test_tier_two_features_have_no_unknown_band():
    """Tier 2 buys volume by dropping the evidence distinction, so there is nothing to exclude."""
    for p in G.properties(2):
        if p.kind == "feature":
            assert p.unknown == "", p.key
            assert not p.positive.endswith("_exp:*"), p.key


def test_locations_are_queried_by_sl_identifier_not_by_name():
    """A free-text location match would pick up the wrong terms; the SL ids are the vocabulary."""
    import re
    for p in G.properties(1):
        if p.kind == "location":
            assert re.fullmatch(r"cc_scl_term_exp:SL-\d{4}", p.positive), p.positive


def test_location_sl_ids_are_distinct():
    sls = [p.positive for p in G.LOCATIONS]
    assert len(sls) == len(set(sls))


def test_every_property_has_both_phrasings_and_they_differ():
    for tier in (1, 2):
        for p in G.properties(tier):
            pos, neg = p.phrase
            assert pos and neg and pos != neg, p.key
            assert not pos.endswith(".") and not neg.endswith("."), p.key


def test_phrasing_covers_every_property_so_rule_text_cannot_keyerror():
    for tier in (1, 2):
        ph = G.phrasing(tier)
        for p in G.properties(tier):
            assert p.key in ph
        for r in RL.enumerate_rules([p.key for p in G.properties(tier)][:4], arity=2)[:12]:
            assert r.text(ph)


def test_pool_query_length_bounds_match_the_constants():
    assert f"length:[{G.LEN_MIN} TO {G.LEN_MAX}]" in G.POOL_QUERY
    assert "reviewed:true" in G.POOL_QUERY
    assert "cc_scl_term_exp:*" in G.POOL_QUERY, "the pool must condition on an experimental location"
    assert "database:interpro" in G.POOL_QUERY, "every protein needs an InterPro grouping key"


def test_pool_query_wraps_the_extra_clause_in_parentheses():
    """Without the parentheses an `OR` or a `NOT` in the fragment would rebind across the whole
    query and silently widen the pool."""
    q = G.pool_query("NOT ft_signal:*")
    assert q.startswith("(") and ") AND NOT ft_signal:*" in q
    assert G.pool_query() == G.POOL_QUERY


def test_user_agent_identifies_the_client_and_names_no_person():
    """UniProt asks automated clients to identify themselves; it does not ask who is running them."""
    assert "dnaharness" in G.USER_AGENT
    assert "@" not in G.USER_AGENT and "mabdel" not in G.USER_AGENT.lower()


# --------------------------------------------------------------------------------- the rule set


def test_tier_one_rules_are_always_one_location_and_one_feature():
    """The location bit is known for all 64,112 pool proteins, a feature bit for 976-5,641. A
    feature x feature rule needs both known at once, and those intersections are small and badly
    correlated -- measured, `secreted AND disulfide` = 2,454 but `nucleus AND disulfide` = 130."""
    locs = {p.key for p in G.LOCATIONS}
    feats = {p.key for p in G.FEATURES_T1}
    rules = G.tier1_rules()
    assert rules
    for r in rules:
        ps = set(r.props)
        assert len(ps & locs) == 1 and len(ps & feats) == 1, r.rule_id


def test_tier_one_rule_count_is_the_product_it_claims():
    # 7 locations x 6 features x 4 negation patterns x 3 operators
    rules = G.tier1_rules()
    assert len(rules) == 7 * 6 * 4 * 3 == 504
    assert len({r.rule_id for r in rules}) == len(rules)


def test_tier_one_has_enough_combinations_to_hold_some_out():
    """The held-out-combination split needs combinations to spare; one per rule would leave none."""
    combos = {r.combo for r in G.tier1_rules()}
    assert len(combos) == 7 * 6 * 3 == 126


def test_tier_one_rules_cover_every_operator():
    assert {r.op for r in G.tier1_rules()} == {"and", "or", "xor"}
    assert {r.op for r in G.tier1_rules(ops=("and",))} == {"and"}


def test_determination_threshold_sits_above_the_arithmetic_floor():
    """5/6 = 0.833 is what a well-formed 2-term and/or scores, so a threshold at or below it would
    reject every conjunctive rule in the family."""
    assert G.DETERMINATION_MAX > 5 / 6
    assert G.DETERMINATION_MAX < 1.0


def test_build_parameters_are_not_in_the_gate_config():
    """configs/bm_gate.yaml holds only GO/NO-GO thresholds, so a build-parameter change cannot
    invalidate a measured screen (docs/BM_GATE.md)."""
    import pathlib
    cfg = pathlib.Path("configs/bm_gate.yaml").read_text()
    for name in ("determination", "blocks_per_protein", "max_per_interpro"):
        assert name not in cfg, name


# ------------------------------------------------------------------------- organism coarsening


# UniProt's real format: every term carries its rank in parentheses. The first version of
# `coarse_organism` matched bare terms, so on real data all 64,112 proteins fell through to the
# default and nothing errored -- these cases are the real shape, taken from the downloaded TSV.
@pytest.mark.parametrize("lineage, want", [
    ("cellular organisms (no rank), Eukaryota (domain), Viridiplantae (kingdom), "
     "Streptophyta (phylum), Magnoliopsida (class), Solanales (order)", "a plant"),
    ("cellular organisms (no rank), Eukaryota (domain), Metazoa (kingdom), Chordata (phylum), "
     "Vertebrata (clade), Mammalia (class), Primates (order)", "a mammal"),
    ("cellular organisms (no rank), Bacteria (domain), Pseudomonadota (phylum)", "a bacterium"),
    ("Viruses (superkingdom), Duplodnaviria (clade), Heunggongvirae (kingdom)", "a virus"),
    ("Eukaryota, Metazoa, Chordata, Vertebrata, Mammalia, Primates", "a mammal"),
    ("Eukaryota, Metazoa, Chordata, Vertebrata, Actinopterygii", "a non-mammalian vertebrate"),
    ("Eukaryota, Metazoa, Ecdysozoa, Arthropoda, Insecta", "an invertebrate animal"),
    ("Eukaryota, Viridiplantae, Streptophyta, Magnoliopsida", "a plant"),
    ("Eukaryota, Fungi, Dikarya, Ascomycota", "a fungus"),
    ("Eukaryota, Discoba, Euglenozoa", "a single-celled eukaryote"),
    ("Bacteria, Pseudomonadati, Pseudomonadota", "a bacterium"),
    ("Archaea, Methanobacteriati", "an archaeon"),
    ("Viruses, Duplodnaviria, Heunggongvirae", "a virus"),
    ("", "an organism"),
])
def test_coarse_organism(lineage, want):
    assert G.coarse_organism(lineage) == want


def test_coarse_organism_never_returns_a_species_name():
    """Protein identity is recoverable from organism plus sequence length, so the organism the agent
    sees must be a group, never the species."""
    groups = {label for _needle, label in G.ORGANISM_GROUPS} | {"an organism"}
    for lineage in ("Eukaryota, Metazoa, Chordata, Vertebrata, Mammalia, Homo sapiens (species)",
                    "cellular organisms (no rank), Bacteria (domain), Escherichia coli (species)",
                    "nonsense, nothing"):
        assert G.coarse_organism(lineage) in groups


def test_coarse_organism_strips_the_rank_annotation():
    """The regression guard for the shipped bug: matching bare terms against UniProt's real
    `Term (rank)` format silently labelled every protein "an organism"."""
    assert G.coarse_organism("Eukaryota (domain), Fungi (kingdom)") == "a fungus"
    assert G.coarse_organism("Fungi") == "a fungus", "the bare form must keep working too"
    assert G.coarse_organism("Eukaryota (domain)") == "a single-celled eukaryote"


def test_mammal_is_checked_before_the_broader_clades():
    """Order matters: every mammal lineage also contains Metazoa and Eukaryota, so a first-hit scan
    over an unordered mapping would label mammals as invertebrates."""
    names = [n for n, _ in G.ORGANISM_GROUPS]
    assert names.index("Mammalia") < names.index("Vertebrata") < names.index("Metazoa")
    assert names.index("Metazoa") < names.index("Eukaryota")
    assert names.index("Fungi") < names.index("Eukaryota")


# --------------------------------------------------------------------------- the property table


def test_props_by_protein_normalises_nan_back_to_unknown():
    """pandas rounds-trips a three-valued column as object dtype, but a NaN can creep in through a
    reindex. A NaN that reached `rules.evaluate` would be truthy and silently become `True`."""
    pd = pytest.importorskip("pandas")
    from dnaharness.bm.families.rulecomp import build_data as B
    df = pd.DataFrame({"secreted": [True, False, None, float("nan")],
                       "disulfide": [True, True, True, True]},
                      index=["A", "B", "C", "D"], dtype=object)
    out = B.props_by_protein(df, ["secreted", "disulfide"])
    assert out["A"]["secreted"] is True
    assert out["B"]["secreted"] is False
    assert out["C"]["secreted"] is None
    assert out["D"]["secreted"] is None, "NaN must become UNKNOWN, not True"
    assert bool(float("nan")) is True, "which is why the normalisation is needed"


def test_an_unknown_value_makes_the_rule_unevaluable_not_false():
    rule = RL.Rule("and", (RL.Term("secreted"), RL.Term("disulfide")))
    assert rule.evaluate({"secreted": None, "disulfide": True}) is RL.UNKNOWN
    assert rule.evaluate({"secreted": False, "disulfide": True}) is False


# ------------------------------------------------------------------------------ live endpoint


@pytest.mark.network
def test_live_pool_count_matches_the_recorded_measurement():
    """Pinned so a UniProt release that moves the pool is noticed rather than absorbed."""
    from dnaharness.bm.families.rulecomp import build_data as B
    n = B.count(B._session(), G.POOL_QUERY)
    assert abs(n - 64112) < 2000, f"pool is now {n}, recorded 64112 on 2026-11-27"


@pytest.mark.network
def test_live_location_vocabulary_is_still_ancestor_propagated():
    """Every location negative depends on this. Cytosol (SL-0091) is part-of Cytoplasm (SL-0086)."""
    from dnaharness.bm.families.rulecomp import build_data as B
    s = B._session()
    child_only = B.count(s, G.pool_query("cc_scl_term_exp:SL-0091 AND NOT cc_scl_term_exp:SL-0086"))
    assert child_only == 0, "location queries assume propagation; it has stopped holding"


# ------------------------------------------------- the parquet round-trip, in BOTH dtypes it yields


def test_table_reads_a_bool_narrowed_column_as_well_as_an_object_column():
    """The regression guard for a bug that produced no error. A property column with no unknowns is
    narrowed by pandas to dtype `bool`, so its values are `numpy.bool_` -- and
    `numpy.True_ is True` is False. An `x is True` test therefore read all seven location columns as
    all-False, every rule lost its accept side, and the build reported that no rule survived.

    Both dtypes come out of the same parquet file, so both are tested here."""
    pd = pytest.importorskip("pandas")
    from dnaharness.bm.families.rulecomp import build_data as B
    df = pd.DataFrame({
        "loc": [True, False, True, False],                 # no None -> pandas narrows to bool
        "feat": pd.Series([True, None, False, None], dtype=object),   # has None -> stays object
    })
    df.index = ["A", "B", "C", "D"]
    assert df["loc"].dtype == bool and df["feat"].dtype == object, "fixture must cover both dtypes"
    tb = B.table(df, ["loc", "feat"])
    assert tb.value[:, tb.col["loc"]].tolist() == [True, False, True, False]
    assert tb.known[:, tb.col["loc"]].tolist() == [True, True, True, True]
    assert tb.value[:, tb.col["feat"]].tolist() == [True, False, False, False]
    assert tb.known[:, tb.col["feat"]].tolist() == [True, False, True, False]


def test_table_and_props_by_protein_agree_on_a_mixed_dtype_frame():
    """Two readers of the same frame: the columnar one for pool statistics, the dict one for the
    assignment. They must not disagree about which values are unknown."""
    pd = pytest.importorskip("pandas")
    from dnaharness.bm.families.rulecomp import build_data as B
    df = pd.DataFrame({
        "loc": [True, False, True, False],
        "feat": pd.Series([True, None, False, None], dtype=object),
    })
    df.index = ["A", "B", "C", "D"]
    keys = ["loc", "feat"]
    assert B.table(df, keys).to_mapping(keys) == B.props_by_protein(df, keys)


def test_a_bool_narrowed_column_would_break_identity_comparison():
    """States the hazard directly, so the reason for `isna`/`fillna` survives a refactor."""
    pd = pytest.importorskip("pandas")
    v = pd.Series([True, False]).to_numpy()[0]
    assert bool(v) is True
    assert (v is True) is False, "numpy.bool_ is not the Python singleton"
