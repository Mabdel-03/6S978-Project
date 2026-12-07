"""T-L10: development exposure is keyed on source, cell line and canonical target/condition identity."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from perturb_eval.data.exposure import ExposureIndex, condition_table

REDACTED_NAME_SHA256 = {"ed6a8a91348db9d14d5c97d317cab3bee0abb61ef9e5baf6cabbb1903a163935",
                        "a2bd0b5da12d5e19568bc7a05b7bdcee856424bf8307f49fa872bb5399ef06cd"}

SYM = {"ATF6": "HGNC:791", "XBP1": "HGNC:12801", "AARS": "HGNC:20", "AARS1": "HGNC:20"}
INV = {"entries": [
    {"exposure_source": "pilot_rpe1", "level": "target", "confidence": "exact", "perturb_eval_sources": ["D01", "D02"],
     "cell_line": "RPE1", "targets": ["AARS"]},  # previous symbol resolves to the approved ID
    {"exposure_source": "family_blanket", "level": "target", "confidence": "blanket", "perturb_eval_sources": ["D02"],
     "cell_line": "K562", "targets": ["ATF6", "NOT_A_GENE"]},
    {"exposure_source": "sciplex_test", "level": "compound_dose", "perturb_eval_sources": ["D06"],
     "conditions": [{"d06_condition_id": "D06:aa:chemical:compound:X@10nM:X|10.0"}]},
    {"exposure_source": "sciplex_all_training_24h", "level": "whole_source", "perturb_eval_sources": ["D06"],
     "cell_line": "A549, K562, MCF7", "scope": "24 h arms"},
    {"exposure_source": "adamson_whole", "level": "whole_source", "perturb_eval_sources": ["D05"], "cell_line": "K562"},
]}


def _idx():
    return ExposureIndex(INV, SYM.get)


def test_target_level_is_line_specific_and_symbol_resolved():
    ix = _idx()
    st = ix.condition_status("D02", "cell_line=RPE1|day=7|screen=essential", ["HGNC:20"], "c1")
    assert st["status"] == "development_exposed" and st["level"] == "target_exact"
    other_line = ix.condition_status("D02", "cell_line=K562|day=8|screen=genome_wide", ["HGNC:20"], "c2")
    assert other_line["status"] == "audited_no_known_overlap"
    blanket = ix.condition_status("D02", "cell_line=K562|day=8|screen=genome_wide", ["HGNC:791"], "c3")
    assert blanket["level"] == "target_blanket"
    assert ix.unresolved_symbols["family_blanket"] == 1


def test_condition_exact_beats_aggregate_and_time_filter_applies():
    ix = _idx()
    exact = ix.condition_status("D06", "cell_line=A549|screen=sciplex3|species=human|time=24.0", [],
                                "D06:aa:chemical:compound:X@10nM:X|10.0")
    assert exact["level"] == "condition_exact" and "sciplex_all_training_24h" in exact["entries"]
    agg = ix.condition_status("D06", "cell_line=K562|screen=sciplex3|species=human|time=24.0", [], "other")
    assert agg["level"] == "source_aggregate"
    late = ix.condition_status("D06", "cell_line=A549|screen=sciplex3|species=human|time=72.0", [], "other72")
    assert late["status"] == "audited_no_known_overlap"  # the 24 h aggregate entry does not reach 72 h arms


def test_regeneration_cannot_reset_exposure():
    ix = _idx()
    t = pd.DataFrame({"is_control": [False, False], "qc_pass": [True, True],
                      "intervention_key": ["crispri:HGNC:791", "crispri:HGNC:791+crispri:HGNC:12801"],
                      "hgnc_id": ["HGNC:791", "HGNC:791+HGNC:12801"],
                      "context_key": ["cell_line=K562|treatment=DMSO"] * 2, "condition_id": ["a", "b"]})
    df = condition_table(ix, {("D05", "s"): t})
    assert set(df.status) == {"development_exposed"}  # whole-experiment entry, whatever the new IDs are
    renamed = t.assign(condition_id=["new-a", "new-b"])
    assert list(condition_table(ix, {("D05", "s2"): renamed}).status) == list(df.status)


def test_locked_inventory_is_redacted_and_loadable():
    p = Path(__file__).resolve().parents[2] / "locks" / "exposure" / "inventory.v1.json"
    d = json.loads(p.read_text())
    txt = p.read_text()
    # collaborator account names are checked by hash so the public repo never spells them out
    tokens = {hashlib.sha256(t.encode()).hexdigest() for t in re.findall(r"[A-Za-z0-9_]+", txt)}
    assert not tokens & REDACTED_NAME_SHA256 and len(d["redaction"]["full_sha256"]) == 64
    assert len(d["entries"]) == 24
