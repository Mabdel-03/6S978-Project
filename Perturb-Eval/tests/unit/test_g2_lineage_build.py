"""T-L01 on the real lineage builder: constructs, derived QA rows, near-replicate screens, readthrough targets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from perturb_eval.data.hgnc import HGNC
from perturb_eval.data.lineage import check_split_respects_lineage
from perturb_eval.data.lineage_build import (build_material_lineage, build_target_identity, cond_node, load_graph,
                                             save_graph)

FIX = Path(__file__).resolve().parents[1] / "fixtures"
ESS, GW, RPE = "K562_essential_raw_singlecell_01", "K562_gwps_raw_singlecell_01", "rpe1_raw_singlecell_01"


@pytest.fixture(scope="module")
def hgnc():
    return HGNC(FIX / "hgnc_mini.tsv")


def _ct(rows):
    cols = ["construct", "intervention_key", "hgnc_id", "target_symbol_src", "is_control", "context_key"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


@pytest.fixture()
def tables():
    return {
        ("D02", ESS): _ct([("1_ATF6_P1", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "k"),
                           ("1_ATF6_P2", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "k"),
                           ("2_ERN1_P1P2", "crispri:HGNC:2", "HGNC:2", "ERN1", False, "k"),
                           ("nt_1", "control", None, "non-targeting", True, "k")]),
        ("D02", GW): _ct([("1_ATF6_P1", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "g"),
                          ("5_KLF1_P1", "crispri:HGNC:6", "HGNC:6", "KLF1", False, "g")]),
        ("D02", RPE): _ct([("1_ATF6_P1", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "r")]),
    }


def test_constructs_and_qa_rows_are_hard_linked(tables, hgnc):
    g, rep = build_material_lineage(tables, {"k562": {"ATF6", "IRE1", "NOPE"}, "rpe1": {"ATF6"}}, hgnc)
    comp = g.components()
    # two guide constructs of ATF6 in the essential screen are one condition
    ck = __import__("hashlib").sha256(b"k").hexdigest()[:8]
    assert comp[f"construct:D02:{ESS}:{ck}:1_ATF6_P1"] == comp[f"construct:D02:{ESS}:{ck}:1_ATF6_P2"]
    # the PerturbQA K562 row is over-linked to BOTH K562 screens -> they become one hard component through it
    assert comp["D01:k562:pert:ATF6"] == comp[cond_node("D02", ESS, "crispri:HGNC:1", "k")] \
        == comp[cond_node("D02", GW, "crispri:HGNC:1", "g")]
    # alias in a QA row resolves through HGNC (IRE1 -> ERN1)
    assert comp["D01:k562:pert:IRE1"] == comp[cond_node("D02", ESS, "crispri:HGNC:2", "k")]
    # RPE1 material is separate from K562 material
    assert comp[cond_node("D02", RPE, "crispri:HGNC:1", "r")] != comp[cond_node("D02", ESS, "crispri:HGNC:1", "k")]
    assert rep["d01"]["k562"] == {"linked": 2, "unmapped_unmapped": 1}
    assert rep["soft_pairs"][f"{ESS}~{GW}"] == 1
    # a split that puts the QA row and its source condition on different sides is a T-L01 violation
    assign = {"D01:k562:pert:ATF6": "test", cond_node("D02", ESS, "crispri:HGNC:1", "k"): "train"}
    assert check_split_respects_lineage(assign, g)


def test_soft_screen_links_harden_only_by_reason(tables, hgnc):
    g, _ = build_material_lineage(tables, None, hgnc)  # no QA rows: screens joined only softly
    a, b = cond_node("D02", ESS, "crispri:HGNC:1", "k"), cond_node("D02", GW, "crispri:HGNC:1", "g")
    assert g.components()[a] != g.components()[b]
    assert g.components({"near_replicate_screen"})[a] == g.components({"near_replicate_screen"})[b]
    # hardening never merges different targets or whole files
    assert g.components(True)[a] != g.components(True)[cond_node("D02", ESS, "crispri:HGNC:2", "k")]


def test_readthrough_target_identity_and_roundtrip(tables, hgnc, tmp_path):
    t, rep = build_target_identity({"HGNC:1", "HGNC:2", "HGNC:7"}, hgnc)
    c = t.components()
    assert c["tgt:HGNC:7"] == c["tgt:HGNC:1"] == c["tgt:HGNC:2"]  # ATF6-ERN1 readthrough joins both
    assert rep["n_readthrough_linked"] == 1
    g, _ = build_material_lineage(tables, None, hgnc)
    save_graph(g, tmp_path / "l.json")
    assert load_graph(tmp_path / "l.json").digest() == g.digest()


def test_same_intervention_in_two_contexts_of_one_file_are_distinct_conditions(hgnc):
    t = {("D05", "adamson"): _ct([("ATF6_only", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "treatment=Tm"),
                                   ("ATF6_only", "crispri:HGNC:1", "HGNC:1", "ATF6", False, "treatment=DMSO"),
                                   ("nt", "control", None, "nt", True, "treatment=Tm")])}
    g, rep = build_material_lineage(t, None, hgnc)
    a, b = cond_node("D05", "adamson", "crispri:HGNC:1", "treatment=Tm"), cond_node("D05", "adamson",
                                                                                     "crispri:HGNC:1", "treatment=DMSO")
    assert a != b and a in g.nodes and b in g.nodes and g.components(True)[a] != g.components(True)[b]
    assert rep["files"]["D05/adamson"] == {"conditions": 2, "interventions": 1}


def test_target_identity_accepts_combination_constituents(hgnc_mini):
    from perturb_eval.data.lineage_build import build_target_identity

    hids = {h for x in ("HGNC:1+HGNC:2", "HGNC:6") for h in x.split("+")}
    t, rep = build_target_identity(hids, hgnc_mini)
    assert rep["n_targets"] == 3 and {"tgt:HGNC:1", "tgt:HGNC:2", "tgt:HGNC:6"} <= set(t.nodes)
