"""Contracts + target algebra: typed records reject unknown/missing/non-finite fields; the public-input allowlist
(T-LEAK-04/05); formulas, edit algebra, factorial audit and the affine reconstructability audit (G4/G7)."""
import math

import pytest

from dnaharness.bm.regmech import contracts as C
from dnaharness.bm.regmech import targets as T


def minimal_input(**kw):
    d = {"schema_version": "regmech.input.v1", "task_kind": "regmech", "episode_id": "ep_x", "track": "B_missing"}
    d.update(kw)
    return d


def test_record_roundtrip_and_rejections():
    rec = C.Decision(decision_id="D-X", requirement_id="REQ-1", previous_value=None, new_value=1, rationale="r",
                     evidence="e", touches_labels_or_splits=False, requires_new_release=False,
                     recorded_at_utc="2026-12-05T00:00:00+00:00")
    d = rec.to_dict()
    assert C.Decision.from_dict(d) == rec
    with pytest.raises(C.ContractError):
        C.Decision.from_dict({**d, "surprise": 1})
    bad = dict(d)
    bad.pop("rationale")
    with pytest.raises(C.ContractError):
        C.Decision.from_dict(bad)
    with pytest.raises(C.ContractError):
        C.Decision.from_dict({**d, "schema_version": "regmech.decision.v0"})
    with pytest.raises(C.ContractError):
        C.check_finite({"a": [1.0, float("nan")]})


def test_public_allowlist():
    C.validate_public_input(minimal_input(constructs=[{"construct_id": "c1", "dna": "ACGT"}]))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(gold={"x": 1}))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(constructs=[{"construct_id": "c1", "family_id": "f_1"}]))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(observations=[{"evidence_id": "e1", "value": 1, "barcode_n": 3}]))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(question="region chr12:22464904-22465704"))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(question="a TRAJ-12 grammar"))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(facts={"nested": {"unique_id": "x"}}))
    with pytest.raises(C.ContractError):
        C.validate_public_input(minimal_input(observations=[{"evidence_id": "e1", "value": float("inf")}]))
    with pytest.raises(C.ContractError):
        C.validate_public_input({**minimal_input(), "schema_version": "regmech.input.v0"})


def test_formulas():
    y = {"00": 1.0, "10": 0.4, "01": 0.3, "11": -0.5}
    assert T.epsilon(1.0, 0.4, 0.3, -0.5) == pytest.approx(-0.5 - 0.4 - 0.3 + 1.0)
    assert T.additive_y11(1.0, 0.4, 0.3) == pytest.approx(-0.3)
    assert T.implied_epsilon(-0.3, 1.0, 0.4, 0.3) == pytest.approx(0.0)
    assert T.contrast("epsilon", y) == pytest.approx(T.epsilon(1.0, 0.4, 0.3, -0.5))
    assert T.delta_epsilon(0.2, 0.5) == pytest.approx(0.3)


def test_classify_interval_requires_margin():
    with pytest.raises(Exception):
        T.classify_interval(-0.1, 0.4, None)


def test_edit_algebra_and_factorial_audit():
    s00 = "AAAACCCCGGGGTTTT"
    s10 = "AAAACCCCGGGGTTTT".replace("AAAA", "AAAT", 1)
    assert T.diff_positions(s00, s10) == [3]
    assert T.runs([1, 2, 3, 7, 9, 10]) == [(1, 4), (7, 8), (9, 11)]            # half-open
    assert T.span([4, 9, 6]) == (4, 10)
    assert T.is_permutation("AACG", "GACA") and not T.is_permutation("AACG", "AACC")
    # strict factorial: s11 = union of the two edits
    a = "ACGTACGTACGTACGTACGT"
    b10 = "TCGTACGTACGTACGTACGT"
    b01 = "ACGTACGTACGTACGTACGA"
    b11 = "TCGTACGTACGTACGTACGA"
    st, reasons, diffs = T.factorial_audit(a, b10, b01, b11)
    assert st == "strict_nucleotide_factorial", reasons
    st, reasons, _ = T.factorial_audit(a, b10, b01, "TCGTACGTACGTACGTACGC")
    assert st != "strict_nucleotide_factorial"


def test_affine_audit():
    # basis (y00, y10, y01, y11) at one day: B_missing shows the singles, hides y11
    vis = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    assert not T.affine_reconstructable(vis, [0, 0, 0, 1])
    assert not T.affine_reconstructable(vis, [1, -1, -1, 1])          # epsilon needs y11
    assert T.affine_reconstructable(vis + [[0, 0, 0, 1]], [1, -1, -1, 1])
    assert T.affine_reconstructable(vis, [-1, 1, 0, 0])              # contrast_10_vs_00 is A-reconstructable


def test_published_schemas_are_current():
    """schemas/*.json are generated from scoring.py constants and must not drift."""
    from dnaharness.bm.regmech import schemas_gen
    for name, text in schemas_gen.render().items():
        assert (schemas_gen.OUT / name).read_text() == text, f"{name} stale: run python -m dnaharness.bm.regmech.schemas_gen"
