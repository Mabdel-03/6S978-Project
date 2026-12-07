"""GX-b: lineage extension (DR-031 §7) and the pinned PubChem identity rule.

Checked: the core graph is copied verbatim (every core node/edge kept, the core object untouched); shared D02 K562
guides become hard links (D08 by sgID, D09 by parent ``_00`` guide only); CRISPRa and non-K562 arms never get a guide
link; D08 CRISPRa ↔ D04 and D11 ↔ D06 (same identity, same cell line) are soft; material components never span cell
lines; ``same_pubchem_parent`` target edges only touch new compounds; PubChem name queries never strip stereo
prefixes and identity keys collapse salts through the parent CID.
"""

from __future__ import annotations

import copy
import json

import pandas as pd

from perturb_eval.data import pubchem
from perturb_eval.data.gx_extend import cell_line_spans, extend_material, extend_targets
from perturb_eval.data.lineage import LineageGraph
from perturb_eval.data.lineage_build import build_material_lineage, cond_node


class _H:
    approved = {"A": "HGNC:1", "B": "HGNC:2"}

    def symbol(self, h):
        return {"HGNC:1": "A", "HGNC:2": "B", "HGNC:9": "Z"}.get(h, h)

    def readthrough_constituents(self, h):
        return ["A", "B"] if h == "HGNC:9" else []

    def resolve(self, s):
        class R:
            hgnc_id = None
            how = "unmapped"
        return R()


def _t(rows, ctx):
    df = pd.DataFrame(rows)
    df["context_key"] = ctx
    for c, d in (("is_control", False), ("hgnc_id", None), ("compound_id", None), ("guide_ids", None),
                 ("target_symbol_src", "x")):
        if c not in df:
            df[c] = d
    return df


K = "cell_line=K562|day=6|screen=essential|species=human"


def _core_tables():
    d02 = _t([{"intervention_key": "crispri:HGNC:1", "construct": "1_A", "hgnc_id": "HGNC:1",
               "guide_ids": "A_+_100.23-P1P2|A_-_200.23-P1P2"},
              {"intervention_key": "crispri:HGNC:2", "construct": "2_B", "hgnc_id": "HGNC:2",
               "guide_ids": "B_+_300.23-P1"}], K)
    d04 = _t([{"intervention_key": "crispra:HGNC:2", "construct": "B", "hgnc_id": "HGNC:2"}],
             "cell_line=K562|screen=norman|species=human")
    d06 = _t([{"intervention_key": "chemical:compound:Drug@10nM", "construct": "Drug|10", "compound_id": "compound:Drug"}],
             "cell_line=A549|screen=sciplex3|species=human|time=24.0")
    return {("D02", "K562_essential_raw_singlecell_01"): d02, ("D04", "norman"): d04, ("D06", "sciplex"): d06}


def _new_tables():
    k8 = "cell_line=K562|screen=replogle2020_exp7|species=human"
    exp7 = _t([{"intervention_key": "crispri:HGNC:1", "construct": "A|1_2", "hgnc_id": "HGNC:1",
                "guide_ids": "A_+_100.23-P1P2_posA|NegCtrl4_posB"}], k8)
    exp8 = _t([{"intervention_key": "crispra:HGNC:2", "construct": "B|1_2", "hgnc_id": "HGNC:2",
                "guide_ids": "B_+_300.23-P1_posA|B_+_301.23-P1_posB"}],
              "cell_line=K562|screen=replogle2020_exp8_crispra|species=human")
    d09 = _t([{"intervention_key": "crispri:HGNC:2#B_p_300.23-P1_00", "construct": "c0", "hgnc_id": "HGNC:2",
               "guide_ids": "B_B_+_300.23-P1_00"},
              {"intervention_key": "crispri:HGNC:2#B_p_300.23-P1_13", "construct": "c13", "hgnc_id": "HGNC:2",
               "guide_ids": "B_B_+_300.23-P1_13"}], "cell_line=K562|screen=jost|species=human")
    d11 = _t([{"intervention_key": "chemical:compound:Drug (hydrochloride)@50nM", "construct": "x",
               "compound_id": "compound:Drug (hydrochloride)"}],
             "cell_line=A549|cellosaurus=CVCL_0023|screen=tahoe|species=human")
    d11b = _t([{"intervention_key": "chemical:compound:Drug (hydrochloride)@50nM", "construct": "x",
                "compound_id": "compound:Drug (hydrochloride)"}],
              "cell_line=AN3 CA|cellosaurus=CVCL_0028|screen=tahoe|species=human")
    return {("D08", "exp7"): exp7, ("D08", "exp8"): exp8, ("D09", "jost"): d09, ("D11", "a549"): d11,
            ("D11", "an3ca"): d11b}


def test_extend_material_links_and_core_untouched():
    core_t = _core_tables()
    core, _ = build_material_lineage(core_t, None, _H())
    before = copy.deepcopy(core)
    ck = {"compound:Drug": "cid:1", "compound:Drug (hydrochloride)": "cid:1"}
    g, rep = extend_material(core, core_t, _new_tables(), _H(), ck)
    assert core.digest() == before.digest()  # the core object is never mutated
    core_edges = {(e.a, e.b, e.kind, e.reason) for e in core.edges}
    assert core_edges <= {(e.a, e.b, e.kind, e.reason) for e in g.edges} and set(core.nodes) <= set(g.nodes)
    e = {(x.a, x.b): (x.kind, x.reason) for x in g.edges if x.reason != "same_condition"}
    d02a = cond_node("D02", "K562_essential_raw_singlecell_01", "crispri:HGNC:1", K)
    d02b = cond_node("D02", "K562_essential_raw_singlecell_01", "crispri:HGNC:2", K)
    exp7 = cond_node("D08", "exp7", "crispri:HGNC:1", "cell_line=K562|screen=replogle2020_exp7|species=human")
    j00 = cond_node("D09", "jost", "crispri:HGNC:2#B_p_300.23-P1_00", "cell_line=K562|screen=jost|species=human")
    j13 = cond_node("D09", "jost", "crispri:HGNC:2#B_p_300.23-P1_13", "cell_line=K562|screen=jost|species=human")
    assert e[(exp7, d02a)] == ("hard", "shared_guide_reagent")
    assert e[(j00, d02b)] == ("hard", "shared_guide_reagent")
    assert not any(a == j13 for a, _ in e)  # a mismatched variant is a different sequence
    exp8 = cond_node("D08", "exp8", "crispra:HGNC:2", "cell_line=K562|screen=replogle2020_exp8_crispra|species=human")
    assert all(v == ("soft", "shared_target_same_modality") for (a, b), v in e.items() if a == exp8)
    assert not any(v[1] == "shared_guide_reagent" for (a, b), v in e.items() if a == exp8)
    soft = [(a, b) for (a, b), v in e.items() if v[1] == "same_compound_other_screen"]
    assert len(soft) == 1 and "D11:a549" in soft[0][0]  # AN3 CA has no D06 arm: no cross-cell-line link
    assert not cell_line_spans(g)
    assert rep["links"]["D08/exp7"]["guides_shared_with_D02_K562"] == 1


def test_extend_targets_only_new_compound_edges():
    core = LineageGraph()
    core.add("tgt:HGNC:1")
    t, rep = extend_targets(core, {"HGNC:1", "HGNC:9"}, _H(),
                            {"compound:Drug": "cid:1", "compound:Drug2": "cid:1", "compound:Drug (hydrochloride)": "cid:1",
                             "compound:Other": "cid:2"}, {"compound:Drug (hydrochloride)"})
    edges = {(e.a, e.b, e.reason) for e in t.edges}
    assert ("tgt:HGNC:9", "tgt:HGNC:1", "readthrough_constituent") in edges
    pc = {(a, b) for a, b, r in edges if r == "same_pubchem_parent"}
    assert pc == {("tgt:compound:Drug", "tgt:compound:Drug (hydrochloride)"),
                  ("tgt:compound:Drug (hydrochloride)", "tgt:compound:Drug2")}  # never core-core (Drug~Drug2)
    assert rep["n_new_hgnc_targets"] == 1


def test_pubchem_queries_and_identity(tmp_path):
    assert pubchem.name_queries("(+)-JQ1") == ["(+)-JQ1"]
    assert pubchem.name_queries("Glesatinib?(MGCD265)")[-1] == "Glesatinib"
    assert "Rucaparib phosphate" in pubchem.name_queries("Rucaparib (AG-014699,PF-01367338) phosphate")
    answers = {"name/Drug%20A/cids": {"IdentifierList": {"CID": [11]}}, "name/Mystery/cids": None,
               "cid/11/cids": {"IdentifierList": {"CID": [10]}}, "cid/12/cids": {"IdentifierList": {"CID": [10]}},
               "cid/13/cids": {"IdentifierList": {"CID": []}}}

    def opener(url):
        return next((v for k, v in answers.items() if k in url), None)

    rec = pubchem.fetch(["Drug A", "Mystery"], {"Drug A hydrochloride": "12", "Other": "13", "NoCid": ""}, tmp_path,
                        opener=opener)
    assert rec["n_d06_resolved"] == 1
    reg = pubchem.load(tmp_path)
    d06, d11 = pubchem.identity_keys(reg)
    assert d06["Drug A"] == d11["Drug A hydrochloride"] == "cid:10"  # salt -> parent
    assert d11["Other"] == "cid:13" and d11["NoCid"] == "name:nocid" and d06["Mystery"] == "name:mystery"
    p = tmp_path / pubchem.REGISTRY
    p.write_text(json.dumps({"tampered": True}))
    try:
        pubchem.load(tmp_path)
        raise AssertionError("tampered registry accepted")
    except RuntimeError:
        pass


def test_gx_key_shapes_under_dr038_helpers():
    """GX keys classify through the DR-038 helpers: D09 strength keys and D11 dose keys are single interventions,
    D08 exp6 gene pairs are combinations, and a '+' inside a compound name never makes a combination."""
    from perturb_eval.data.interventions import is_combination, key_modality

    assert key_modality("crispri:HGNC:2#B_p_300.23-P1_00") == "crispri"
    assert not is_combination("crispri:HGNC:2#B_p_300.23-P1_00")
    assert is_combination("crispri:HGNC:1+crispri:HGNC:2") and key_modality("crispri:HGNC:1+crispri:HGNC:2") == "crispri"
    assert key_modality("crispra:HGNC:2") == "crispra"
    for k in ("chemical:compound:(+)-JQ1@50nM", "chemical:compound:Trametinib (DMSO_TF solvate)@500nM"):
        assert key_modality(k) == "chemical" and not is_combination(k)
