"""T-L09: known checkpoint-source overlap propagates into every relevant result, and a new split cannot reset it.
Expected values come from the declared audit (configs/exposure/checkpoints.yaml) read by hand, not from the code."""

from __future__ import annotations

import csv
import io

import pytest
import yaml

from perturb_eval.analysis.aggregate import QRow, summarize_cell
from perturb_eval.analysis.exposure import Exposure, ExposureError
from perturb_eval.paths import CONFIG_DIR


@pytest.fixture(scope="module")
def ex() -> Exposure:
    return Exposure()


def test_every_registered_system_resolves_on_every_source(ex):
    reg = yaml.safe_load((CONFIG_DIR / "models" / "systems.yaml").read_text())["systems"]
    srcs = sorted(ex.doc["source_first_public"])
    for s in reg:
        for src in srcs:
            assert ex.status(s, [src]) in ex.order  # never unregistered / not_applicable / silently missing


def test_cellgemma_training_sources_are_confirmed_and_propagate(ex):
    # card "Training Dataset" lists Replogle/Nadig, Norman, sci-Plex3, Parse, Tahoe
    for src in ("D02", "D03", "D04", "D06", "D10", "D11"):
        assert ex.status("cellgemma_e4b", [src]) == "exposure_confirmed"
    # PerturbQA is computed from D02/D03 screens: a legacy row inherits their confirmed status
    assert ex.doc["checkpoints"]["cellgemma_e4b"]["sources"]["D01"] == "exposure_possible"
    assert ex.status("cellgemma_e4b", ["D01"]) == "exposure_confirmed"
    # the composite and both of its ablations carry the component's exposure; the tool-withheld arm too
    for s in ("cellgemma_plus_qwen3_8b", "cellgemma_plus_qwen3_8b_shuffledtool", "cellgemma_plus_qwen3_8b_withheldtool"):
        assert ex.status(s, ["D02"]) == "exposure_confirmed"
    # a guide/target lineage LINK is not a derivation: D08 stays possible (its audited cell)
    assert ex.status("cellgemma_e4b", ["D08"]) == "exposure_possible"


def test_adapted_systems_are_confirmed_on_their_own_training_sources(ex):
    assert ex.status("c2s_410m_adapted_legacy", ["D01"]) == "exposure_confirmed"
    assert ex.status("c2s_2b_adapted_g02", ["D06"]) == "exposure_confirmed"
    assert ex.status("c2s_410m_adapted_g02", ["D07"]) == ex.status("c2s_original_410m", ["D07"])  # parent elsewhere
    # the QA set postdates C2S-410M, but its labels are computed from D02/D03 screens the C2S corpus may hold
    assert ex.doc["checkpoints"]["c2s_original_410m"]["sources"]["D01"] == "audited_no_known_overlap"
    assert ex.status("c2s_original_410m", ["D01"]) == "exposure_possible"
    assert ex.status("pythia_410m", ["D01"]) == "audited_no_known_overlap"  # D01, D02, D03 all postdate the Pile


def test_date_audit_and_variants(ex):
    assert ex.status("mistral_7b_instruct_v0p2", ["D10"]) == "audited_no_known_overlap"  # Parse 2024-10 > weights
    # CellWhisperer variants inherit v1, and v1 is at least as exposed as its Mistral LLM
    for v in ("cellwhisperer_v1_noz", "cellwhisperer_v1_loglik", "cellwhisperer_v1_loglik_noz"):
        for src in ex.doc["source_first_public"]:
            assert ex.status(v, [src]) == ex.status("cellwhisperer_v1", [src])
    assert ex.status("cellwhisperer_v1", ["D03"]) == "exposure_possible"
    # a row with several sources takes the worst
    assert ex.status("mistral_7b_instruct_v0p2", ["D10", "D02"]) == "exposure_possible"
    assert ex.status("qwen3_8b_think", ["synthetic"]) == "prospective_after_freeze"
    assert ex.status("no_change", ["D02"]) == "not_applicable"


def test_a_new_split_cannot_reset_exposure(ex):
    """The same query re-assigned to another profile/partition (a re-split) keeps its exposure."""
    base = dict(system="cellgemma_e4b", draw=0, family="P03", view="baseline_profile", episode_id="e1",
                query_id="q01", kind="direction3", readout="G1", cluster="T1", eligible=True, qstatus="scored",
                estatus="ok", correct=1.0, label="up", gold="up", probs=None, classes=["down", "equivalent_mean", "up"],
                sources=("D02",))
    cells = []
    for part, prof in (("test", "G02"), ("dev", "G04"), ("train", "G09c")):
        r = QRow(partition=part, strata={"profile": prof, "exposure": "none"}, **base)
        cells.append(summarize_cell([r])["checkpoint_exposure"])
    assert cells == [{"exposure_confirmed": 1}] * 3


def test_cell_reports_both_checkpoint_and_development_exposure():
    rows = [QRow("qwen3_8b_think", 0, "P01", "metadata_only", "dev", f"e{i}", "q01", "binary_de", "G", f"c{i}",
                 {"exposure": e}, True, "scored", "ok", 1.0, "de", "de", None, ["de", "not_de"], sources=src)
            for i, (e, src) in enumerate([("development_exposed:source_aggregate", ("D01",)),
                                          ("none", ("D01",)), ("none", ())])]
    c = summarize_cell(rows)
    assert c["checkpoint_exposure"] == {"exposure_possible": 2, "no_source_id": 1}
    assert c["development_exposure"] == {"development_exposed": 1, "none": 2}


def test_unresolvable_systems_raise_never_clean(tmp_path):
    reg = {"systems": {"x": {"class": "qwen", "regime": "frozen_native"},
                       "y": {"class": "c2s_original", "regime": "adapted", "parent": "x", "split_profile": "G99"}},
           "baselines": []}
    ex = Exposure(systems=reg)
    with pytest.raises(ExposureError):
        ex.status("x", ["D02"])  # registered, but no audit entry
    with pytest.raises(ExposureError):
        ex.status("y", ["D02"])  # no training manifest for its profile


def test_exposure_matrix_csv_has_the_spec_columns(ex):
    rows = list(csv.DictReader(io.StringIO(ex.matrix_csv())))
    assert {"system_id", "component", "source_id", "status", "evidence", "unresolved"} <= set(rows[0])
    n_sys = len(yaml.safe_load((CONFIG_DIR / "models" / "systems.yaml").read_text())["systems"])
    n_src = len(ex.doc["source_first_public"])
    assert len(rows) == (n_sys + len(ex.doc["judges"])) * n_src
