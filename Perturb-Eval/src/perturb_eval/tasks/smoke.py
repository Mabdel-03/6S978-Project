"""Smoke fixtures (spec §9.4/§9.5, WP0): the S01 episode, its gold, oracle artifacts, and
deliberately bad submissions (malformed, abstention, contradictory label/probability, duplicate query).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..hashing import canonical_bytes, sha256_bytes, sha256_obj
from ..schemas.base import SCHEMA_VERSION
from ..schemas.episode import Episode
from ..schemas.gold import Gold
from ..schemas.submission import Submission
from ..scoring.episode_scorer import SCORER_VERSION
from ..synthetic.scm import LinearSCM, direction3, effect_symbolic, solve_numeric

SMOKE_EPISODE_ID = "pe-smoke-a01"


def smoke_scm() -> LinearSCM:
    return LinearSCM(nodes=("A", "B"), intercepts={"A": Fraction(1), "B": Fraction(0)},
                     edges={("A", "B"): Fraction(2)})


def smoke_episode() -> Episode:
    return Episode.model_validate({
        "schema_version": SCHEMA_VERSION,
        "episode_id": SMOKE_EPISODE_ID,
        "parent_episode_id": SMOKE_EPISODE_ID,
        "task_family": "S01",
        "track": "synthetic",
        "information_regime": "closed",
        "context": {"species": "synthetic", "state": "baseline"},
        "interventions": [{"intervention_id": "a_off", "kind": "synthetic_do", "targets": ["A"], "value": 0.0}],
        "baseline_inputs": [],
        "evidence": [{"evidence_id": "e1", "kind": "stipulated_rule",
                      "text": "At baseline A equals 1. B equals 2 times A. No other variable affects B. "
                              "Setting A to zero replaces A's baseline assignment."}],
        "support_observations": [],
        "queries": [{"query_id": "q1", "condition_id": "a_off", "readout": {"kind": "node", "id": "B"},
                     "prediction_kind": "direction3", "classes": ["up", "down", "equivalent_mean"],
                     "effect_scale": "synthetic_linear_delta", "equivalence_margin": 0.000001}],
        "output_contract": {"schema_version": SCHEMA_VERSION, "max_claims": 5, "max_json_bytes": 1048576},
        "prompt_version": "perturb-eval-prompt-v1",
    })


def smoke_gold() -> Gold:
    scm = smoke_scm()
    do = {"A": Fraction(0)}
    eff_sym = effect_symbolic(scm, do, "B")
    eff_num = solve_numeric(scm, do)["B"] - solve_numeric(scm)["B"]
    if eff_sym != eff_num:  # two independent oracles must agree exactly
        raise AssertionError(f"S01 oracles disagree: {eff_sym} vs {eff_num}")
    return Gold.model_validate({
        "schema_version": SCHEMA_VERSION,
        "episode_id": SMOKE_EPISODE_ID,
        "truth_type": "synthetic_exact",
        "inference_scope": "synthetic_exact",
        "label_policy_id": "synthetic-exact-v1",
        "label_policy_sha256": None,
        "scorer": {"family": "S01", "version": SCORER_VERSION, "config": {"abs_tol": 1e-6}},
        "queries": [{
            "query_id": "q1", "eligible": True, "ineligibility_reason": None,
            "label_state": direction3(eff_sym, 1e-6), "categorical_label": None,
            "point_estimate": float(eff_sym), "interval": None,
            "eligible_metrics": ["direction3_accuracy", "abs_error"], "accepted_alternatives": [],
            "cluster_id": "smoke-circuit-1", "experimental_units": [], "strata": {"motif": "chain"},
        }],
        "mechanism_reference": None,
        "provenance": {"source_ids": ["synthetic"], "lineage_component_ids": ["smoke-circuit-1"],
                       "split_profile": "smoke", "partition": "smoke", "parent_episode_id": SMOKE_EPISODE_ID},
    })


def oracle_submission_obj() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_id": SMOKE_EPISODE_ID,
        "answers": [{"query_id": "q1", "prediction_kind": "direction3", "label": "down",
                     "probabilities": {"up": 0.01, "down": 0.98, "equivalent_mean": 0.01},
                     "predicted_effect": -2.0, "effect_scale": "synthetic_linear_delta",
                     "reference_frame": "matched_control", "abstain": False, "evidence_ids": ["e1"]}],
        "claims": [{"claim_id": "c1", "query_ids": ["q1"], "subject": "A", "relation": "positively_regulates",
                    "object": "B", "molecular_layer": "synthetic_variable", "context_scope": SMOKE_EPISODE_ID,
                    "evidence_ids": ["e1"], "confidence": 0.98}],
        "profile_artifacts": [],
    }


BAD_SUBMISSIONS: dict[str, str] = {
    # raw bytes (as text) a model-side adapter might produce
    "malformed": '{"schema_version": "1.0.0", "episode_id": "pe-smoke-a01", "answers": [',
    "duplicate_key": '{"schema_version": "1.0.0", "schema_version": "1.0.0", "episode_id": "pe-smoke-a01", "answers": []}',
    "nan_literal": ('{"schema_version": "1.0.0", "episode_id": "pe-smoke-a01", "answers": [{"query_id": "q1", '
                    '"prediction_kind": "direction3", "label": "down", "predicted_effect": NaN, '
                    '"effect_scale": "synthetic_linear_delta"}]}'),
}


def variant_submission(kind: str) -> dict[str, Any]:
    s = oracle_submission_obj()
    a = s["answers"][0]
    if kind == "abstain":
        a.update({"label": None, "probabilities": None, "predicted_effect": None, "abstain": True})
    elif kind == "contradictory":
        a.update({"label": "up"})  # argmax says down
    elif kind == "duplicate_query":
        s["answers"] = [dict(a), dict(a)]
    elif kind == "wrong":
        a.update({"label": "up", "probabilities": {"up": 0.9, "down": 0.05, "equivalent_mean": 0.05},
                  "predicted_effect": 2.0})
    elif kind == "unknown_query":
        s["answers"].append({**a, "query_id": "q_extra"})
    elif kind == "prob_drift":
        a["probabilities"] = {"up": 0.01005, "down": 0.98, "equivalent_mean": 0.01}
    else:
        raise KeyError(kind)
    return s


def submission_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def oracle_execution_obj(sub_bytes: bytes, episode: Episode | None = None) -> dict[str, Any]:
    ep = episode or smoke_episode()
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_id": ep.episode_id,
        "episode_public_sha256": sha256_obj(ep),
        "request_id": sha256_obj({"oracle": ep.episode_id}),
        "run_id": "oracle",
        "system_id": "oracle",
        "model_manifest_sha256": sha256_obj({"system_id": "oracle"}),
        "status": "ok",
        "finish_reason": None,
        "error_code": None,
        "usage": {"prompt_tokens": None, "generated_tokens": None, "reasoning_tokens": None, "n_calls": None,
                  "native_profile_draws": None, "wall_time_s": None, "peak_memory_mb": None,
                  "hardware": None, "backend": None, "truncated": None},
        "raw_output_ref": None,
        "raw_output_sha256": None,
        "input_transform_sha256": None,
        "served_from": "oracle",
        "draw_index": 0,
        "seed": 0,
        "submission": {"path": "submission.json", "sha256": sha256_bytes(sub_bytes), "size_bytes": len(sub_bytes)},
        "profiles": [],
        "oracle": True,
    }


@dataclass(frozen=True)
class SmokeBundle:
    episode: Episode
    gold: Gold
    oracle_submission: bytes
    oracle_execution: bytes

    @property
    def receipt(self) -> dict[str, Any]:
        return {"episode_id": self.episode.episode_id, "episode_public_sha256": sha256_obj(self.episode),
                "scorer_version": SCORER_VERSION}


def smoke_bundle() -> SmokeBundle:
    ep = smoke_episode()
    sub = submission_bytes(oracle_submission_obj())
    Submission.model_validate_json(sub)  # oracle must itself be valid
    env = canonical_bytes(oracle_execution_obj(sub, ep))
    return SmokeBundle(ep, smoke_gold(), sub, env)
