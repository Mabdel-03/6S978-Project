"""RegMech controlled track (C_grounded) generator: T-CTRL-01..06, the spec 20.4 executor fixture, IUPAC matching on
both strands, backgrounds, neutral patterns, balance within cells, holdout integrity and the audits.

One small corpus is built per module (random training sequences, small structure catalog) so the file stays well under
a minute. The flat-GBT audit test is skipped when scikit-learn is not installed (it is absent from the main env)."""
import copy
import itertools
import json

import numpy as np
import pytest
import yaml

from dnaharness.bm.regmech import controlled as C

SMALL_CFG = {
    "schema_version": C.SCHEMA_CONFIG,
    "splits": {"train": {"matched_sets": 16, "atoms_only": 14, "holdout_fraction": 0.0},
               "dev": {"matched_sets": 8, "atoms_only": 14, "holdout_fraction": 0.5},
               "eval": {"matched_sets": 16, "atoms_only": 14, "holdout_fraction": 0.5}},
    "catalog": {"samples_per_cell": 150, "max_examples": 4},
}
MICRO_SPLITS = {"train": {"matched_sets": 8, "atoms_only": 2, "holdout_fraction": 0.0},
                "dev": {"matched_sets": 4, "atoms_only": 2, "holdout_fraction": 0.5},
                "eval": {"matched_sets": 8, "atoms_only": 2, "holdout_fraction": 0.5}}


def _random_seqs(n=200, length=160, seed=3):
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list("ACGT"), length)) for _ in range(n)]


@pytest.fixture(scope="module")
def corpus():
    return C.build_corpus(SMALL_CFG, _random_seqs(), seed=1729)


def _cons(ep):
    return {c["construct_id"]: c["dna"] for c in ep["constructs"]}


def _sets(corpus):
    by = {}
    for e in corpus["episodes"]:
        if e["member"] != "ATOM":
            by.setdefault(e["set_id"], {})[e["member"]] = e
    return by


def _changed_atoms(a, b):
    return sorted(k for k in a["atom_values"] if a["atom_values"][k] != b["atom_values"][k])


# ------------------------------------------------------------------------------------------------ T-CTRL-01..06

def test_t_ctrl_01_labels_equal_reference_execution(corpus):
    eps = corpus["episodes"]
    assert {e["split"] for e in eps} == set(C.SPLITS)
    for e in eps:
        assert C.verify_episode(e) == [], e["episode_key"]
        atoms = C.extract_all(e["predicate_definitions"], _cons(e), e["rule_graph"])
        assert atoms == e["atom_values"]
        for d in e["predicate_definitions"]:
            assert d["definition"] == C.atom_definition_text(d)
        if e["member"] == "ATOM":
            assert e["answer"] == e["output"] == atoms[e["question_predicate_id"]]
        else:
            out, nv = C.execute(e["rule_graph"], atoms, e["synthetic_context"])
            assert out == e["output"] and nv == e["node_values"]
    # the verifier catches a wrong label and DNA that no longer carries a planted true element
    e = copy.deepcopy(next(x for x in eps if x["member"] == "E0"))
    e["output"] = 1 - e["output"]
    assert any("output" in m for m in C.verify_episode(e))
    e = copy.deepcopy(next(x for x in eps if x["member"] == "E0"))
    el = next(p for p in e["planted"] if not p["decoy"])
    oriented = C._oriented(el["iupac"], el["strand"])
    j = next(i for i, ch in enumerate(oriented) if len(C.IUPAC[ch]) == 1)
    c = next(c for c in e["constructs"] if c["construct_id"] == el["construct_id"])
    pos = el["start"] + j
    new = next(b for b in "ACGT" if b not in C.IUPAC[oriented[j]])
    c["dna"] = c["dna"][:pos] + new + c["dna"][pos + 1:]
    assert C.verify_episode(e)


def test_t_ctrl_02_edits_are_globally_rescanned(corpus):
    lib = [p["iupac"] for p in corpus["manifest"]["pattern_library"]]
    n = 0
    for sid, m in _sets(corpus).items():
        e0 = m["E0"]
        for mem in ("E1", "E3", "E4"):
            ex = m[mem]
            ed = ex["edit"]
            assert ed and 1 <= len(ed["positions"]) <= 2
            before, after = _cons(e0), _cons(ex)
            diff = sorted((cid, i) for cid in before for i, (a, b) in enumerate(zip(before[cid], after[cid]))
                          if a != b)
            assert diff == sorted((ed["construct_id"], p) for p in ed["positions"])
            intended = {"E1": [ex["structure"]["decisive_atom"]], "E3": [ex["structure"]["screened_off_atom"]],
                        "E4": []}[mem]
            r = C.rescan_edit(e0["predicate_definitions"], before, after, intended=intended, library_patterns=lib)
            assert r["ok"] and r["changed"] == intended, (sid, mem, r)
            # nothing unplanned anywhere: every exact library match (both strands) is a planted true element
            assert C._match_set(after, lib) == C._expected_matches(after, ex["planted"])
            n += 1
    assert n == 3 * len(_sets(corpus))


def test_rescan_edit_reports_unintended_predicate_changes():
    defs = [{"predicate_id": "a1", "kind": "presence", "construct_id": "s1", "pattern_id": "X", "pattern": "ACGTAC",
             "strand_policy": "forward"},
            {"predicate_id": "a2", "kind": "presence", "construct_id": "s1", "pattern_id": "Y", "pattern": "GGGCCA",
             "strand_policy": "either"}]
    before = {"s1": "TTTTTACGTACTTTTTGGGCCATTTTT"}
    after = {"s1": "TTTTTACGTACTTTTTGGTCCATTTTT"}           # the edit destroys a2's only match
    r = C.rescan_edit(defs, before, after, intended=["a1"], library_patterns=["ACGTAC", "GGGCCA"])
    assert r["changed"] == ["a2"] and r["unintended"] == ["a2"] and r["intended_not_changed"] == ["a1"]
    assert not r["ok"] and r["matches_lost"] == [("s1", "GGGCCA", 16, "+")] and r["matches_gained"] == []
    assert C.rescan_edit(defs, before, after, intended=["a2"])["ok"]


def test_t_ctrl_03_paired_dna_and_graph_changes_update_gold(corpus):
    for sid, m in _sets(corpus).items():
        e0, e1, e2 = m["E0"], m["E1"], m["E2"]
        for mem in ("E1", "E2", "E3", "E4"):
            assert m[mem]["predicate_definitions"] == e0["predicate_definitions"]
        # same graph and context, changed DNA -> the decisive atom flips and so does the gold
        assert e1["rule_graph"] == e0["rule_graph"] and e1["synthetic_context"] == e0["synthetic_context"]
        assert _cons(e1) != _cons(e0) and e1["output"] == 1 - e0["output"]
        assert _changed_atoms(e0, e1) == [e1["structure"]["decisive_atom"]]
        # same DNA and context, changed graph (literal-polarity sibling) -> the gold flips
        assert _cons(e2) == _cons(e0) and e2["synthetic_context"] == e0["synthetic_context"]
        assert e2["atom_values"] == e0["atom_values"] and e2["rule_graph"] != e0["rule_graph"]
        assert e2["output"] == 1 - e0["output"]
        assert e2["graph_change"] == {"kind": "literal_polarity_toggle", "leaf": e0["structure"]["e2_toggled_leaf"]}


def test_t_ctrl_04_screened_off_and_irrelevant_changes_preserve_output(corpus):
    for sid, m in _sets(corpus).items():
        e0, e3, e4 = m["E0"], m["E3"], m["E4"]
        so = e3["structure"]["screened_off_atom"]
        assert _changed_atoms(e0, e3) == [so] and so in e3["structure"]["essential_leaves"]
        assert e3["output"] == e0["output"] and e3["rule_graph"] == e0["rule_graph"]
        assert e4["atom_values"] == e0["atom_values"] and _cons(e4) != _cons(e0) and e4["output"] == e0["output"]
        assert [e["output"] for e in (e0, m["E1"], m["E2"], e3, e4)] == [e0["output"], 1 - e0["output"],
                                                                         1 - e0["output"], e0["output"], e0["output"]]


def _g(nodes, out):
    return {"nodes": nodes, "output_node": out}


def _p(nid, pid):
    return {"node_id": nid, "op": "predicate", "predicate_id": pid}


def test_t_ctrl_05_simplification_removes_cosmetic_structure(corpus):
    leaves = [_p("a", "x"), _p("b", "y"), _p("c", "z")]
    flat = _g(leaves + [{"node_id": "o", "op": "and", "args": ["a", "b", "c"]}], "o")
    nested = _g(leaves + [{"node_id": "d", "op": "and", "args": ["a", "b"]},
                          {"node_id": "o", "op": "and", "args": ["d", "c"]}], "o")
    dneg = _g(leaves + [{"node_id": "n1", "op": "not", "args": ["a"]}, {"node_id": "n2", "op": "not", "args": ["n1"]},
                        {"node_id": "o", "op": "and", "args": ["n2", "b", "c"]}], "o")
    dup = _g(leaves + [{"node_id": "o", "op": "and", "args": ["a", "b", "c", "a"]}], "o")
    renamed = _g([_p("a", "q"), _p("b", "r"), _p("c", "s"), {"node_id": "o", "op": "and", "args": ["c", "a", "b"]}],
                 "o")
    variants = (flat, nested, dneg, dup, renamed)
    assert len({C.truth_table_signature(g) for g in variants}) == 1
    assert len({C.np_signature(g) for g in variants}) == 1
    assert {C.graph_depth(C.simplify(g)) for g in variants} == {1}
    assert C.graph_depth(nested) == 2 and C.expression_string(nested) != C.expression_string(C.simplify(nested))
    # absorption: an inessential leaf is detected even though no rewrite rule removes it
    absorb = _g(leaves[:2] + [{"node_id": "d", "op": "and", "args": ["a", "b"]},
                              {"node_id": "o", "op": "or", "args": ["a", "d"]}], "o")
    assert C.essential_leaves(absorb) == ["x"]
    assert C.truth_table_signature(absorb) == C.truth_table_signature(_g([_p("a", "w")], "a"))
    # literal polarity: same NP class, different P class
    neg = _g(leaves + [{"node_id": "n", "op": "not", "args": ["a"]},
                       {"node_id": "o", "op": "and", "args": ["n", "b", "c"]}], "o")
    assert C.np_signature(neg) == C.np_signature(flat) and C.truth_table_signature(neg) != C.truth_table_signature(flat)
    # corpus: no cosmetic depth, every leaf essential, signatures recomputable
    e0 = [e for e in corpus["episodes"] if e["member"] == "E0"]
    for e in e0:
        st = e["structure"]
        assert st["depth_simplified"] == st["depth_syntactic"] == C.graph_depth(C.simplify(e["rule_graph"]))
        assert len(st["essential_leaves"]) == st["n_leaves"] == len(C.graph_leaves(e["rule_graph"]))
        assert st["np_signature"] == C.np_signature(e["rule_graph"])
        assert st["signature"] == C.truth_table_signature(e["rule_graph"])
    assert {e["structure"]["depth_syntactic"] for e in e0} == {1, 2, 3, 4}


def test_t_ctrl_06_synthetic_provenance_and_public_view(corpus):
    from dnaharness.bm.regmech import contracts, targets
    man = corpus["manifest"]
    assert man["synthetic_data"] is True and "not measured" in man["data_provenance"]
    assert C.TRACK in contracts.TRACKS and C.TARGET_DEFINITION_ID in targets.TARGET_DEFINITIONS
    gold = {"output", "answer", "atom_values", "node_values", "planted", "edit", "structure", "split", "set_id",
            "twin_id", "prior_stratum"}
    for e in corpus["episodes"]:
        assert e["synthetic_data"] is True and e["track"] == "C_grounded"
        assert e["data_provenance"] == "synthetic_controlled_generator"
        assert e["target_definition_id"] == "controlled_rule_output_v1"
        assert not C._find_keys(e, set(C.EMPIRICAL_FIELD_NAMES))
        pv = C.public_view(e)
        assert pv["synthetic_data"] is True and not gold & set(pv)
        contracts._scan_forbidden(pv, "public")         # no forbidden key fragments or source identifiers
    e = copy.deepcopy(corpus["episodes"][0])
    e["log2_ratio"] = 0.1
    assert any("empirical" in m for m in C.verify_episode(e))
    e = copy.deepcopy(corpus["episodes"][0])
    e["synthetic_data"] = False
    assert any("synthetic_data" in m for m in C.verify_episode(e))


# ------------------------------------------------------------------------------------------------ executor / matching

SPEC_20_4 = {
    "synthetic_data": True,
    "predicate_definitions": [
        {"predicate_id": "pA", "kind": "exact_pattern_present", "pattern": "ACGTA", "strand_policy": "forward",
         "overlap_policy": "allow"},
        {"predicate_id": "pB", "kind": "exact_pattern_present", "pattern": "TTCGA", "strand_policy": "forward",
         "overlap_policy": "allow"}],
    "synthetic_context": {"gate_1": True},
    "rule_graph": {"nodes": [
        {"node_id": "nA", "op": "predicate", "predicate_id": "pA", "construct_id": "c0"},
        {"node_id": "nB", "op": "predicate", "predicate_id": "pB", "construct_id": "c0"},
        {"node_id": "nC", "op": "context", "field": "gate_1"},
        {"node_id": "nD", "op": "and", "args": ["nA", "nB"]},
        {"node_id": "nE", "op": "and", "args": ["nD", "nC"]}], "output_node": "nE"},
}


def test_spec_20_4_executor_fixture():
    ex = json.loads(json.dumps(SPEC_20_4))
    g, defs = ex["rule_graph"], ex["predicate_definitions"]
    assert C.validate_rule_graph(g, ["pA", "pB"], ["gate_1"]) == []
    both = {"c0": "GG" + "ACGTA" + "CC" + "TTCGA" + "GG"}
    atoms = C.extract_all(defs, both, g)
    assert atoms == {"pA": 1, "pB": 1}
    out, nv = C.execute(g, atoms, ex["synthetic_context"])
    assert out == 1 and nv == {"nA": 1, "nB": 1, "nC": 1, "nD": 1, "nE": 1}
    assert C.execute(g, atoms, {"gate_1": False})[0] == 0
    rev = {"c0": "GG" + "ACGTA" + "CC" + C.revcomp("TTCGA") + "GG"}   # pB only on the reverse strand
    a2 = C.extract_all(defs, rev, g)
    assert a2 == {"pA": 1, "pB": 0} and C.execute(g, a2, {"gate_1": True})[0] == 0
    # its associative redundancy is cosmetic depth, not a depth-2 structure
    st = C.structure_summary(g)
    assert st["depth_syntactic"] == 2 and st["depth_simplified"] == 1 and st["n_leaves"] == 3
    flat = _g([_p("a", "u"), _p("b", "v"), {"node_id": "c", "op": "context", "field": "w"},
               {"node_id": "o", "op": "and", "args": ["a", "b", "c"]}], "o")
    assert st["signature"] == C.truth_table_signature(flat)
    with pytest.raises(ValueError):
        C.execute(_g([{"node_id": "x", "op": "and", "args": ["y"]}, _p("y", "pA")], "x"), atoms, {})


def test_iupac_matching_on_both_strands():
    tead = "CATTCCW"                                       # revcomp WGGAATG
    seq = "GG" + "CATTCCA" + "GG" + "TGGAATG" + "GG"
    assert C.revcomp(tead) == "WGGAATG"
    assert C.forward_starts(seq, tead) == [2] and C.reverse_starts(seq, tead) == [11]
    assert C.match_starts(seq, tead, "forward") == [2] and C.match_starts(seq, tead, "either") == [2, 11]
    with pytest.raises(ValueError):
        C.match_starts(seq, tead, "reverse")
    # every IUPAC symbol, exhaustively
    pat = "RYSWKMN"
    for e in itertools.product(*(C.IUPAC[ch] for ch in pat)):
        assert C.forward_starts("".join(e), pat) == [0]
    assert C.forward_starts("CCCAGAT", pat) == []                         # C is not R
    assert C.iupac_mismatches("ACGTACG", pat) == 1 and C.iupac_mismatches("CAAGTGA", pat) == 5
    # overlaps allowed; a palindromic site matching on both strands counts once
    assert C.forward_starts("AAAA", "AA") == [0, 1, 2]
    assert C.match_starts("TTTGACTCATTT", "TGASTCA", "either") == [2]
    assert C.is_palindromic("TGASTCA") and not C.is_palindromic(tead)
    # reference detectors
    d = {"predicate_id": "a1", "construct_id": "s1", "pattern_id": "TEAD", "pattern": tead}
    s1 = {"s1": "AAAA" + C.revcomp("CATTCCT") + "AAAA"}        # reverse-strand site only
    assert C.extract_atom(dict(d, kind="presence", strand_policy="forward"), s1) == 0
    assert C.extract_atom(dict(d, kind="presence", strand_policy="either"), s1) == 1
    assert C.extract_atom(dict(d, kind="orientation"), {"s1": "AAAACATTCCTAAAA"}) == 1
    assert C.extract_atom(dict(d, kind="orientation"), s1) == 0
    assert C.extract_atom(dict(d, kind="orientation"), {"s1": "CATTCCT" + "AA" + C.revcomp("CATTCCA")}) == 0
    assert C.extract_atom(dict(d, kind="window", strand_policy="either", window=[4, 11]), s1) == 1
    assert C.extract_atom(dict(d, kind="window", strand_policy="either", window=[5, 11]), s1) == 0
    two = {"s1": "TT" + "CATTCCA" + "TTT" + "TGACTCA" + "TT"}  # TEAD at 2, AP-1 at 12
    od = {"predicate_id": "a2", "construct_id": "s1", "strand_policy": "forward", "pattern_id_1": "TEAD",
          "pattern_1": tead, "pattern_id_2": "AP-1", "pattern_2": "TGASTCA"}
    assert C.extract_atom(dict(od, kind="order"), two) == 1
    assert C.extract_atom(dict(od, kind="order", pattern_1="TGASTCA", pattern_2=tead), two) == 0
    assert C.extract_atom(dict(od, kind="spacing", spacing=[10, 10]), two) == 1
    assert C.extract_atom(dict(od, kind="spacing", spacing=[11, 20]), two) == 0
    cnt = dict(d, kind="count_ge", strand_policy="either", min_count=2)
    assert C.extract_atom(cnt, {"s1": "CATTCCA" + "GG" + C.revcomp("CATTCCT")}) == 1
    assert C.extract_atom(cnt, s1) == 0
    cc = {"predicate_id": "a3", "kind": "cross_construct", "construct_ids": ["s1", "s2"], "pattern_id": "TEAD",
          "pattern": tead, "strand_policy": "forward"}
    has, no = "GGCATTCCAGG", "GGGGGGGGGGG"
    assert C.extract_atom(dict(cc, relation="first_only"), {"s1": has, "s2": no}) == 1
    assert C.extract_atom(dict(cc, relation="first_only"), {"s1": has, "s2": has}) == 0
    assert C.extract_atom(dict(cc, relation="both"), {"s1": has, "s2": has}) == 1
    assert C.extract_atom(dict(cc, relation="both"), {"s1": no, "s2": has}) == 0


# ------------------------------------------------------------------------------------------------ library / backgrounds

def test_neutral_patterns_are_matched_and_distant():
    lib = C.build_pattern_library()
    pats = lib["patterns"]
    real = [p for p in pats if p["kind"] == "real"]
    neu = [p for p in pats if p["kind"] == "neutral"]
    assert [(p["pattern_id"], p["iupac"]) for p in real] == list(C.REAL_PATTERNS)
    assert len(neu) == 8 and lib["neutral_similarity_checked"] is False and lib["min_neutral_distance"] >= 3
    for n, r in zip(neu, real):
        assert n["matched_real"] == r["pattern_id"] and len(n["iupac"]) == len(r["iupac"])
        assert [c for c in n["iupac"] if c not in "ACGT"] == [c for c in r["iupac"] if c not in "ACGT"]
        assert n["palindromic"] == r["palindromic"] and abs(n["gc_concrete"] - r["gc_concrete"]) <= 1
        assert not C._low_complexity(n["iupac"])
        assert all(C.iupac_distance(n["iupac"], q["iupac"]) >= 3 for q in pats if q is not n)
    assert C.build_pattern_library()["patterns"] == pats                   # deterministic
    # a similarity function vetoing a candidate changes that draw and is recorded (KLF's neutral has many
    # alternatives; AP-1's palindromic 3-pair neutral has exactly one admissible candidate)
    third = neu[2]["iupac"]
    vetoed = set(C._expansions(third)) | set(C._expansions(C.revcomp(third)))
    lib2 = C.build_pattern_library(motif_similarity_fn=lambda s: 0.9 if s in vetoed else 0.1)
    assert lib2["neutral_similarity_checked"] is True
    n2 = [p for p in lib2["patterns"] if p["kind"] == "neutral"]
    assert [p["iupac"] for p in n2[:2]] == [p["iupac"] for p in neu[:2]] and n2[2]["iupac"] != third
    assert all(p["max_motif_similarity"] == 0.1 for p in n2)


def test_markov_backgrounds_exclude_library_patterns_and_neighbours(corpus):
    m = C.fit_markov(_random_seqs(40), order=3)
    assert m.trans.shape == (64, 4) and np.allclose(m.trans.sum(1), 1.0) and m.trans.min() > 0
    lib = [p["iupac"] for p in C.build_pattern_library()["patterns"]]
    screen = C.KmerScreen(lib, max_mismatch=1)
    a = C.sample_background(m, 160, np.random.default_rng(0), screen)
    b = C.sample_background(m, 160, np.random.default_rng(0), screen)
    c = C.sample_background(m, 160, np.random.default_rng(1), screen)
    assert a == b != c and len(a) == 160 and set(a) <= set("ACGT")
    for s in (a, c):
        for p in lib:
            for q in (p, C.revcomp(p)):
                assert all(C.iupac_mismatches(s[i:i + len(q)], q) >= 2 for i in range(len(s) - len(q) + 1))
    assert screen.contains("AAAA" + "TGACTCA" + "AAAA") and screen.contains("AAAA" + "TGACTCT" + "AAAA")
    chk = corpus["manifest"]["audits"]["checks"]
    assert chk["backgrounds_disjoint_across_splits"]["pass"] is True
    assert chk["library_matches_equal_planted_true_elements"]["pass"] is True


# ------------------------------------------------------------------------------------------------ corpus structure

def test_balance_within_cells_and_twins(corpus):
    cells = {}
    for e in corpus["episodes"]:
        key = ((e["split"], "ATOM", e["structure"]["atom_kind"]) if e["member"] == "ATOM"
               else (e["split"], e["structure"]["depth_syntactic"], e["member"]))
        cells.setdefault(key, []).append(e["output"])
    assert all(np.mean(v) == 0.5 for v in cells.values()), {k: np.mean(v) for k, v in cells.items()}
    assert {k[2] for k in cells if k[1] == "ATOM"} == set(C.ATOM_KINDS)
    twins = {}
    for e in corpus["episodes"]:
        if e["member"] == "E0":
            twins.setdefault(e["twin_id"], []).append(e)
    for pair in twins.values():
        a, b = pair
        assert {a["output"], b["output"]} == {0, 1}
        assert a["rule_graph"] == b["rule_graph"] and a["synthetic_context"] == b["synthetic_context"]
        assert sum(a["atom_values"].values()) == sum(b["atom_values"].values())
        assert a["structure"]["e2_toggled_leaf"] == b["structure"]["e2_toggled_leaf"]
    chk = corpus["manifest"]["audits"]["checks"]
    for name in ("balance_split_depth", "balance_split_depth_member", "balance_split_atom_kind"):
        assert chk[name]["value"] == 0.0 and chk[name]["pass"] is True


def test_planted_elements_constructs_and_counts(corpus):
    cfg = corpus["manifest"]["config"]
    extra, n_atom = cfg["planting"]["extra_elements"], cfg["planting"]["atoms_only_elements"]
    for e in corpus["episodes"]:
        assert 1 <= len(e["constructs"]) <= 2 and all(len(c["dna"]) == 160 for c in e["constructs"])
        n = len(e["planted"])
        assert n == (n_atom if e["member"] == "ATOM" else e["structure"]["n_leaves"] + extra)
        for el in e["planted"]:
            assert (1 <= len(el["mismatch_offsets"]) <= 2) if el["decoy"] else not el["mismatch_offsets"]
        if any(d["kind"] == "cross_construct" for d in e["predicate_definitions"]):
            assert len(e["constructs"]) == 2
    counts = corpus["manifest"]["counts"]
    for s in C.SPLITS:
        sc = SMALL_CFG["splits"][s]
        assert counts[s]["matched_sets"] == sc["matched_sets"]
        assert counts[s]["by_member"]["ATOM"] == sc["atoms_only"]
        assert all(counts[s]["by_member"][m] == sc["matched_sets"] for m in C.MEMBERS)
    assert len({e["episode_key"] for e in corpus["episodes"]}) == len(corpus["episodes"])


def test_structure_and_kind_op_holdouts(corpus):
    e0 = [e for e in corpus["episodes"] if e["member"] == "E0"]
    nps = {s: {e["structure"]["np_signature"] for e in e0 if e["split"] == s} for s in C.SPLITS}
    held = {s: {e["structure"]["np_signature"] for e in e0 if e["split"] == s and e["structure"]["holdout_class"]}
            for s in C.SPLITS}
    seen = {e["structure"]["np_signature"] for e in e0 if e["split"] != "train" and not e["structure"]["holdout_class"]}
    assert held["eval"] and held["dev"] and not held["train"]
    assert not held["eval"] & (nps["train"] | nps["dev"]) and not held["dev"] & (nps["train"] | nps["eval"])
    assert seen <= nps["train"]
    pools = {e["structure"]["np_signature"]: e["structure"]["class_pool"] for e in e0}
    assert all(pools[s] == f"{sp}_holdout" for sp in ("dev", "eval") for s in held[sp])
    forbid = {tuple(x) for x in corpus["manifest"]["holdout_kind_op"]}
    for e in corpus["episodes"]:
        if e["member"] != "ATOM" and e["split"] != "eval":
            assert not e["structure"]["holdout_kind_op"]
            assert not {tuple(x) for x in e["structure"]["kind_op_combos"]} & forbid
    assert any(e["structure"]["holdout_kind_op"] for e in e0 if e["split"] == "eval")
    if corpus["manifest"]["generation_stats"]["eval"]["kind_op_shortfall"] == 0:
        for m in _sets(corpus).values():                    # eval sets outside the kind-op subset stay clean
            if m["E0"]["split"] == "eval" and not m["E0"]["structure"]["holdout_kind_op"]:
                assert not m["E2"]["structure"]["holdout_kind_op"]
    chk = corpus["manifest"]["audits"]["checks"]
    for name in ("holdout_classes_unseen_in_train_dev", "holdout_kind_op_absent_from_train_dev",
                 "no_cosmetic_depth_or_inessential_leaves", "matched_set_invariant_violations",
                 "verify_episode_failures"):
        assert chk[name]["pass"] is True, name


def test_catalog_pools_are_global_and_disjoint():
    cat = C.build_structure_catalog([1, 2, 3, 4], [5, 6], 1729, 150, {"train": .6, "dev_holdout": .15,
                                                                       "eval_holdout": .25}, 4)
    for (d, nl), cell in cat["cells"].items():
        pools = [set(cell[p]) for p in C.POOLS]
        assert set().union(*pools) == set(cell["all"]) and sum(map(len, pools)) == len(cell["all"])
        if len(cell["all"]) >= 3:
            assert all(pools), (d, nl)
        for p in C.POOLS:
            assert all(cat["pool_of"][s] == p for s in cell[p])
    summ = C.catalog_summary(cat)
    assert summ["n_classes"] == len(cat["pool_of"]) and summ["classes_seen_at_several_depths"] > 0


# ------------------------------------------------------------------------------------------------ audits / CLI

def test_audit_without_sklearn_marks_gbt_skipped(corpus):
    a = C.audit_corpus(corpus, use_sklearn=False)
    assert a["schema_version"] == "regmech.controlled_audit.v1"
    g = a["checks"]["gbt_flat_graph_plus_dna_holdout_acc"]
    assert g["pass"] is None and "skipped" in g["status"]
    for k in ("shortcut_readers_max_acc", "order_position_readers_max_acc", "composition_decisive_eval_fraction"):
        assert k in a["checks"] and a["checks"][k]["value"] is not None
    # graph/context-only and count readers see identical twins: exactly chance
    r = a["info"]["readers"]
    for k in ("graph_context_lookup", "count_true_atoms", "count_true_leaves", "planted_element_count",
              "single_context_gate_1"):
        assert r[k]["eval_acc"] == 0.5, k


def test_gbt_audit_with_sklearn(corpus):
    pytest.importorskip("sklearn")
    a = C.audit_corpus(corpus, use_sklearn=True)
    g = a["checks"]["gbt_flat_graph_plus_dna_holdout_acc"]
    assert g["value"] is not None and 0.0 <= g["value"] <= 1.0 and g["pass"] == (g["value"] <= g["threshold"])
    assert set(a["info"]["gbt"]) == {"graph_plus_dna", "graph_context_only", "dna_only"}
    assert a["info"]["gbt"]["graph_context_only"]["eval_acc"] == 0.5          # twins share graph and context


def test_cli_build_is_deterministic(tmp_path):
    seqs = tmp_path / "seqs.txt"
    seqs.write_text("\n".join(_random_seqs(60, seed=9)) + "\n")
    cfg = dict(SMALL_CFG, splits=MICRO_SPLITS)
    cfgp = tmp_path / "controlled.yaml"
    cfgp.write_text(yaml.safe_dump(cfg))
    for out in ("a", "b"):
        assert C.main(["build", "--train-seqs", str(seqs), "--out", str(tmp_path / out), "--config", str(cfgp),
                       "--no-audit"]) == 0
    a, b = (C.load_corpus(str(tmp_path / x)) for x in ("a", "b"))
    assert a["episodes"] == b["episodes"] and len(a["episodes"]) == 5 * (8 + 4 + 8) + 6
    assert a["manifest"]["config_hash"] == b["manifest"]["config_hash"]
    assert a["manifest"]["train_sequences_source"]["n"] == 60
    assert all(C.verify_episode(e) == [] for e in a["episodes"])
    assert (tmp_path / "a" / "manifest.json").read_text().find("NaN") < 0


def test_shipped_config_matches_brief():
    cfg = C.load_config()
    assert cfg["schema_version"] == "regmech.controlled.v1" and cfg["seed"] == 1729
    assert cfg["split_id"] == C.SPLIT_ID and cfg["depths"] == [1, 2, 3, 4]
    assert {s: (v["matched_sets"], v["atoms_only"]) for s, v in cfg["splits"].items()} == {
        "train": (300, 200), "dev": (300, 200), "eval": (600, 400)}
    t = cfg["audit_thresholds"]
    assert (t["balance_tolerance"], t["shortcut_max_accuracy"], t["position_reader_max_accuracy"],
            t["gbt_max_accuracy"], t["composition_decisive_min_eval_fraction"]) == (0.02, 0.55, 0.53, 0.70, 0.30)
    assert set(cfg) == set(C.DEFAULT_CONFIG)                          # the YAML mirrors the code defaults
    assert C._normalize_config(cfg) == C._normalize_config(None)
