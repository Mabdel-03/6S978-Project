"""G5 text protocol, explanation path: free_explanation summaries, typed claims (validated one by one, over-cap
lists dropped whole) and the rationale, for I01/M01/M04-style output contracts."""

from __future__ import annotations

import json

from perturb_eval.models.prompting import parse, render
from perturb_eval.schemas.base import SCHEMA_VERSION
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.submission import Submission


def _episode(max_claims=5, claims_required=True, rationale=600, free_first=False):
    d3 = lambda qid, prog: {"query_id": qid, "condition_id": "i1", "readout": {"kind": "program", "id": prog},  # noqa: E731
                            "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                            "effect_scale": "program_activation", "reference_frame": "matched_control",
                            "equivalence_margin": 0.05}
    free = {"query_id": "q03" if not free_first else "q01", "condition_id": "i1",
            "readout": {"kind": "text", "id": "claims"}, "prediction_kind": "free_explanation",
            "effect_scale": "categorical", "reference_frame": "not_applicable"}
    qs = [free] if free_first else [d3("q01", "P1"), d3("q02", "P2"), free]
    ep = {"schema_version": SCHEMA_VERSION, "episode_id": "pe-test", "parent_episode_id": "pe-parent",
          "task_family": "M01", "track": "mechanism", "information_regime": "closed",
          "context": {"species": "human", "cell_line": "K562"},
          "interventions": [{"intervention_id": "i1", "kind": "crispri", "targets": ["HGNC:791"]}],
          "baseline_inputs": [], "evidence": [
              {"evidence_id": "genes", "kind": "gene_annotation", "text": "HGNC:791=ATF6.", "source": "HGNC"},
              {"evidence_id": "prog01", "kind": "pathway_membership", "text": "Program P1: HSPA5.", "source": "x"}],
          "support_observations": [], "queries": qs,
          "output_contract": {"schema_version": SCHEMA_VERSION, "max_claims": max_claims,
                              "max_json_bytes": 1 << 20, "claims_required": claims_required,
                              "rationale_max_words": rationale},
          "prompt_version": "v1", "question": "Predict."}
    return Episode.model_validate(ep)


def _claim(i, rel="positively_regulates", **kw):
    c = {"claim_id": f"c{i}", "query_ids": ["q01"], "subject": "ATF6", "relation": rel, "object": "P1",
         "molecular_layer": "transcript", "context_scope": "thapsigargin-treated K562", "evidence_ids": ["prog01"],
         "confidence": 0.7, "assumption": False}
    c.update(kw)
    return c


def _answer(claims, rationale="ATF6 drives P1.", summary="ATF6 branch"):
    return "<think>reasoning</think>" + json.dumps({"answers": [
        {"query_id": "q01", "probabilities": {"up": 0.1, "down": 0.8, "equivalent_mean": 0.1}},
        {"query_id": "q02", "probabilities": {"up": 0.2, "down": 0.3, "equivalent_mean": 0.5}},
        {"query_id": "q03", "summary": summary}], "claims": claims, "rationale": rationale})


def test_render_states_claim_contract():
    u = render(_episode())[1]["content"]
    assert '"claims": [ ... ]' in u and '"rationale": "..."' in u
    assert "Include a top-level \"claims\"" in u and "at most 5" in u and "more than 5 invalidates all claims" in u
    assert "positively_regulates" in u and "protein_activity" in u and "genes, prog01" in u
    assert '"summary": "<your answer text>"' in u
    u2 = render(_episode(max_claims=0, rationale=None))[1]["content"]
    assert "claims" not in u2.split("Output format")[1] and "rationale" not in u2.split("Output format")[1]


def test_free_query_first_gets_summary_example_not_empty_probabilities():
    u = render(_episode(free_first=True))[1]["content"]
    assert '"summary": "<your answer text>"' in u and '"probabilities": {}' not in u


def test_parse_claims_summary_rationale_and_validate():
    ep = _episode()
    sub, _, rep = parse(_answer([_claim(1), _claim(2, diagnostic_prediction={"arm_id": "q02",
                                                                              "predicted_label": "down"})]), ep)
    assert rep.status == "ok" and rep.n_answered == 3 and rep.n_claims == 2 and rep.rationale == "ok"
    assert [a["label"] for a in sub["answers"] if a["prediction_kind"] == "free_explanation"] == ["ATF6 branch"]
    s = Submission.model_validate(sub)
    assert len(s.claims) == 2 and s.claims[1].diagnostic_prediction.arm_id == "q02" and s.rationale


def test_invalid_claims_dropped_individually_and_over_cap_dropped_whole():
    ep = _episode()
    sub, _, rep = parse(_answer([_claim(1), _claim(2, rel="causes"), _claim(3, query_ids=["q99"]), _claim(1)]), ep)
    assert [c["claim_id"] for c in sub["claims"]] == ["c1"]
    assert rep.claims_dropped == {"1": "invalid:relation", "2": "unknown_query_id", "3": "duplicate_claim_id"}
    sub, _, rep = parse(_answer([_claim(i) for i in range(6)]), ep)
    assert sub["claims"] == [] and rep.claims_dropped == {"*": "over_cap_6>5"}
    Submission.model_validate(sub)


def test_claims_not_allowed_and_missing_summary():
    ep = _episode(max_claims=0)
    sub, _, rep = parse(_answer([_claim(1)], summary="  "), ep)
    assert sub["claims"] == [] and rep.claims_dropped == {"*": "claims_not_allowed"}
    assert rep.dropped == {"q03": "summary_missing"} and rep.n_answered == 2
    sub, _, rep = parse(_answer([], rationale=123), _episode())
    assert "rationale" not in sub and rep.rationale == "not_a_string"


def test_label_alias_for_free_explanation_is_accepted_and_recorded():
    ep = _episode()
    txt = "<think>x</think>" + json.dumps({"answers": [
        {"query_id": "q01", "probabilities": {"up": 0.1, "down": 0.8, "equivalent_mean": 0.1}},
        {"query_id": "q02", "probabilities": {"up": 0.2, "down": 0.3, "equivalent_mean": 0.5}},
        {"query_id": "q03", "label": "tRNA wobble uridine modification"}], "claims": []})
    sub, _, rep = parse(txt, ep)
    assert rep.n_answered == 3 and rep.aliased == ["q03"]
    assert [a["label"] for a in sub["answers"] if a["query_id"] == "q03"] == ["tRNA wobble uridine modification"]
    sub, _, rep = parse(_answer([]), ep)  # "summary" present: no alias
    assert rep.aliased == []
