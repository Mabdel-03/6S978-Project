"""Declared parity outcomes resolve per system; unknown systems are not_assessed; duplicates are refused."""

from __future__ import annotations

import pytest

from perturb_eval.models.parity_status import parity_outcome


def test_declared_outcomes():
    assert parity_outcome("c2s_original_410m")["parity_status"] == "failed_list_length_ratio"
    assert parity_outcome("cellwhisperer_v1")["parity_status"] == "failed_primary_near_tie"
    assert parity_outcome("qwen3_8b_think")["parity_status"] == "not_assessed"


def test_duplicate_listing_is_refused(tmp_path):
    p = tmp_path / "parity.yaml"
    p.write_text("a_outcome: {parity_status: passed, systems: [s]}\nb_outcome: {parity_status: failed, systems: [s]}\n")
    with pytest.raises(ValueError):
        parity_outcome("s", p)
