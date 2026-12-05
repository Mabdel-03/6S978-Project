"""Construction logic of families M (mutcomp) and R (regcomp), and the shared task renderers, on synthetic
inputs. Each test pins a property a split's validity rests on; several record a failure from the build."""
from __future__ import annotations

import random

import pytest


# ------------------------------------------------------------------------------------- family M

def _assay(n_by_k=None, seed=0):
    pd = pytest.importorskip("pandas")
    rng = random.Random(seed)
    rows = []
    for k, n in (n_by_k or {1: 60, 2: 60, 3: 40}).items():
        for i in range(n):
            rows.append({"mutant": ":".join(f"A{i * 7 + j}C" for j in range(k)), "k": k,
                         "DMS_score": rng.gauss(0, 1)})
    return pd.DataFrame(rows)


def test_mutcomp_pairs_have_equal_depth_so_mutation_count_carries_nothing():
    """Otherwise 'fewer substitutions is fitter' answers most pairs without reading anything."""
    from dnaharness.bm.families.mutcomp import build as M
    g = _assay()
    for a, b in M.sample_pairs(g, (1, 2, 3), 200, random.Random(0)):
        assert g.loc[a, "k"] == g.loc[b, "k"]


def test_mutcomp_pairs_clear_the_score_margin():
    from dnaharness.bm.families.mutcomp import build as M
    from dnaharness.bm.families.mutcomp import common as G
    g = _assay()
    sd = float(g.DMS_score.std())
    for a, b in M.sample_pairs(g, (1, 2, 3), 200, random.Random(1)):
        assert abs(g.loc[a, "DMS_score"] - g.loc[b, "DMS_score"]) >= G.MARGIN_SD * sd


def test_mutcomp_never_draws_the_same_pair_twice():
    """The first build drew a pair twice across rounds: two tasks with one id, one silently overwritten."""
    from dnaharness.bm.families.mutcomp import build as M
    g = _assay({1: 12})
    pairs = M.sample_pairs(g, (1,), 1000, random.Random(2))
    assert len({frozenset(p) for p in pairs}) == len(pairs)


def test_mutcomp_caps_how_often_one_variant_is_reused():
    from collections import Counter
    from dnaharness.bm.families.mutcomp import build as M
    from dnaharness.bm.families.mutcomp import common as G
    g = _assay({1: 30})
    uses = Counter(x for p in M.sample_pairs(g, (1,), 1000, random.Random(3)) for x in p)
    assert max(uses.values()) <= G.MAX_USES


def test_mutcomp_assay_split_puts_deep_groups_in_eval_and_keeps_groups_whole():
    from dnaharness.bm.families.mutcomp import build as M
    from dnaharness.bm.families.mutcomp import common as G
    groups = {f"A{i}": f"g{i // 2}" for i in range(40)}           # 20 groups of two homologous assays
    deep = {f"A{i}" for i in range(0, 12)}
    train, ev, _off = M.assay_split(groups, deep)
    assert not train & ev
    for g in set(groups.values()):
        members = {a for a, x in groups.items() if x == g}
        assert members <= train or members <= ev, "a homology group was split across train and eval"
    assert len({groups[a] for a in ev & deep}) >= G.MIN_DEEP_EVAL_GROUPS


# ------------------------------------------------------------------------------------- family R

def test_regcomp_canonical_sequence_collapses_strands():
    from dnaharness.bm.families.regcomp import build as R
    s = "AACCGGTTAC"
    rc = s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    assert R.canon(s) == R.canon(rc)


def test_regcomp_tuples_are_disjoint_and_share_a_stratum():
    from dnaharness.bm.families.regcomp import build as R
    keys = [f"e{i}" for i in range(60)]
    st = {k: f"G{i % 3}" for i, k in enumerate(keys)}
    tup = R.tuples(keys, 3, seed=0, stratum=st)
    flat = [x for t in tup for x in t]
    assert len(flat) == len(set(flat))
    assert all(len({st[x] for x in t}) == 1 for t in tup)


def test_regcomp_atoms_are_balanced_per_cell_type_and_gc_stratum():
    """Per-RULE balance only: per-element balance would need cell-type-discordant elements, which are rare
    (the first build produced 40 atom items)."""
    from collections import Counter
    from dnaharness.bm.families.regcomp import build as R
    from dnaharness.bm.families.regcomp import common as G
    rng = random.Random(0)
    keys = [f"e{i}" for i in range(600)]
    fx = {k: {c: rng.choice([True, False, None]) for c in G.CELLS} for k in keys}
    st = {k: f"G{i % 3}" for i, k in enumerate(keys)}
    rows = R.atoms_corpus(keys, fx, st, 300, seed=0)
    cnt = Counter((r["rule"], st[r["unit"]], r["answer"]) for r in rows)
    for c in G.CELLS:
        for s in ("G0", "G1", "G2"):
            assert cnt[(c, s, True)] == cnt[(c, s, False)]
    assert all(fx[r["unit"]][r["rule"]] is r["answer"] for r in rows)


def test_regcomp_kmer_purge_catches_overlapping_tiles():
    """lentiMPRA tiles overlap; an eval element sharing a long exact stretch with a train element is a leak."""
    np = pytest.importorskip("numpy")
    from dnaharness.bm.families.regcomp import build as R
    rng = random.Random(0)
    base = "".join(rng.choice("ACGT") for _ in range(300))
    a, b = base[:230], base[50:280]                                # overlap of 180 bp
    ha, hb = R.kmer_hashes(a, 40), R.kmer_hashes(b, 40)
    assert np.isin(hb, ha).any()
    c = "".join(rng.choice("ACGT") for _ in range(230))
    assert not np.isin(R.kmer_hashes(c, 40), ha).any()


def test_regcomp_never_composes_facts_of_one_element_across_cell_types():
    """Within-element cross-cell-type rules were measured infeasible; every leaf names a distinct entity."""
    from dnaharness.bm.families.regcomp import build as R
    from dnaharness.bm.families.regcomp import common as G
    for r in R.pair_rules([("HepG2", "K562"), ("K562", "K562")]) + R.triad_rules()[:200]:
        ents = [p.split(".", 1)[0] for p in r.props]
        assert len(ents) == len(set(ents)), r.rule_id
    assert G.HELD_OUT_CELL_PAIR == ("K562", "WTC11")


def test_regcomp_triad_rules_respect_the_subset_ceiling_filter():
    from dnaharness.bm.families.regcomp import build as R
    from dnaharness.bm.families.rulecomp import rules as RL
    for r in R.triad_rules()[:300]:
        assert RL.subset_ceiling(r)["ceiling"] <= 5 / 6 + 1e-9


# ------------------------------------------------------------------------------ task renderers

def test_rulecomp_criterion_renders_relational_leaves_against_codes():
    from dnaharness.bm.families.rulecomp import rules as RL
    from dnaharness.bm.families.rulecomp import tasks as T
    r = RL.Rule("and", (RL.Term("A.secreted"), RL.Term("B.disulfide", True)))
    txt = T.criterion_text(r, {"A": "KIM4", "B": "ZOR7"})
    assert "protein KIM4 is secreted" in txt and "protein ZOR7 contains no disulfide bond" in txt
    assert txt.startswith("ALL of the following hold:")


def test_rulecomp_shuffle_keeps_composition_and_length():
    from collections import Counter
    from dnaharness.bm.families.rulecomp import tasks as T
    s = "MKTAYIAKQRQISFVKSHFSRQ"
    t = T.shuffled(s, "P12345")
    assert Counter(s) == Counter(t) and t != s and T.shuffled(s, "P12345") == t


def test_regcomp_criterion_names_cell_types_and_levels():
    from dnaharness.bm.families.regcomp import tasks as T
    from dnaharness.bm.families.rulecomp import rules as RL
    r = RL.Rule("xor", (RL.Term("A.HepG2"), RL.Term("B.WTC11", True)))
    txt = T.criterion_text(r, {"A": "KIM4", "B": "ZOR7"})
    assert "element KIM4 drives high expression in liver-derived HepG2 cells" in txt
    assert "element ZOR7 drives low expression in induced pluripotent WTC11 stem cells" in txt


def test_text_llm_prompt_inlines_inputs_and_keeps_handles_opaque(tmp_path):
    """The construction check gives a text model exactly the instruction and inputs.json, nothing else."""
    import json
    from dnaharness.bm.models.text_llm import prompt_for
    from dnaharness.bm.runner import Task
    d = tmp_path / "t"
    d.mkdir()
    (d / "instruction.md").write_text("# Q\nAnswer accept or reject.")
    t = Task(name="x", dataset="no_prot", inputs={"organism": "a plant", "criterion": "it is secreted"},
             payload={}, dir=d)
    p = prompt_for(t)
    assert "# Q" in p and json.dumps({"organism": "a plant", "criterion": "it is secreted"}, indent=1) in p
