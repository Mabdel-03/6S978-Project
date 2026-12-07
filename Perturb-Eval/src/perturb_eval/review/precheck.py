"""Deterministic, non-LLM checks that run before any judge call (DR-001; spec §14.2 "syntax/evidence-ID checks can
be automated without an LLM").

* Required explanation missing or unparseable -> ``invalid_output``, score 0, never sent to a judge.
* More claims than the output contract allows -> only the first ``max_claims`` are scored (flagged).
* Evidence attribution: each claim's evidence ids must name public evidence items or support observations of the
  episode. An unknown id is a fabricated attribution (attribution 0 for that claim, flagged); the claim is still
  judged on the other dimensions.
* Typed relation / molecular-layer sanity flags (association is not a signed edge; membership is a pathway/complex
  relation; synthetic variables belong to the synthetic track).
* Diagnostic commitment: a claim's structured ``diagnostic_prediction`` is compared with the measured arm label
  (2 = correct, 0 = wrong, None = no prediction). The judge never scores this; it only maps free text to an arm id.
* Joint success (T-A07): outcome correct AND at least one supported commitment AND no wrong held-out prediction.
"""

from __future__ import annotations

from typing import Any

LAYER_RULES = {
    "member_of": {"complex", "pathway"},
    "binds": {"protein_abundance", "protein_activity", "complex"},
}
SIGNED = {"positively_regulates", "negatively_regulates", "activates", "inhibits"}


def precheck(submission: dict | None, episode: dict) -> dict[str, Any]:
    oc = episode.get("output_contract") or {}
    track = episode.get("track")
    if submission is None:
        return {"status": "invalid_output", "reason": "no parseable submission", "send_to_judge": False}
    claims = list(submission.get("claims") or [])
    rationale = (submission.get("rationale") or "").strip()
    required = bool(oc.get("claims_required"))
    if required and not claims:
        return {"status": "invalid_output", "reason": "required claims missing", "send_to_judge": False}
    if track in ("interpretation", "mechanism") and not claims and not rationale:
        return {"status": "invalid_output", "reason": "no explanation", "send_to_judge": False}
    max_claims = int(oc.get("max_claims", 5))
    flags: list[str] = []
    if len(claims) > max_claims:
        flags.append(f"{len(claims)} claims > max {max_claims}: only the first {max_claims} are scored")
        claims = claims[:max_claims]
    known = {e["evidence_id"] for e in episode.get("evidence") or []} | {
        o["observation_id"] for o in episode.get("support_observations") or []}
    per_claim = []
    for i, c in enumerate(claims):
        cf = []
        unknown = sorted(set(c.get("evidence_ids") or []) - known)
        if unknown:
            cf.append(f"unknown_evidence_ids:{','.join(unknown)}")
        rel, layer = c.get("relation"), c.get("molecular_layer")
        if rel in LAYER_RULES and layer not in LAYER_RULES[rel]:
            cf.append(f"layer_relation_mismatch:{rel}/{layer}")
        if layer == "synthetic_variable" and track != "synthetic":
            cf.append("synthetic_layer_outside_synthetic_track")
        if rel in SIGNED and layer == "complex":
            cf.append("signed_relation_on_complex_membership")
        per_claim.append({"claim_index": i, "flags": cf,
                          "evidence_attribution": 0 if unknown or not c.get("evidence_ids") else 1})
    return {"status": "ok", "send_to_judge": True, "n_claims_scored": len(claims), "flags": flags,
            "claims": per_claim, "scored_claims": claims}


def diagnostic_scores(claims: list[dict], arm_gold: dict[str, str | None]) -> list[int | str | None]:
    """Per claim: 2 correct, 0 wrong, None no prediction, 'unknown_arm', 'arm_unresolved' (gold not determinate)."""
    out: list[int | str | None] = []
    for c in claims:
        dp = c.get("diagnostic_prediction")
        if not dp:
            out.append(None)
        elif dp["arm_id"] not in arm_gold:
            out.append("unknown_arm")
        elif arm_gold[dp["arm_id"]] is None:
            out.append("arm_unresolved")
        else:
            out.append(2 if dp["predicted_label"] == arm_gold[dp["arm_id"]] else 0)
    return out


def joint_success(outcome_correct: bool | None, support_statuses: list[str],
                  diag: list[int | str | None]) -> bool | None:
    """T-A07: a correct pathway with a wrong held-out prediction never earns joint credit."""
    if outcome_correct is None:
        return None
    if any(d == 0 for d in diag):
        return False
    return bool(outcome_correct) and any(s == "supported" for s in support_statuses)


def mechanism_summary(rows: list[dict]) -> dict[str, Any]:
    """rows: one per scored claim with keys support_status (combined) and diag. Spec §14.2 primary reporting."""
    n = len(rows)
    by = {s: sum(1 for r in rows if r["support_status"] == s) for s in
          ("supported", "partly", "contradicted", "unassessable", "unresolved")}
    assessable = n - by["unassessable"] - by["unresolved"]
    made = [r["diag"] for r in rows if isinstance(r.get("diag"), int)]
    return {"n_claims": n, "status_counts": by,
            "supported_claim_precision": by["supported"] / assessable if assessable else None,
            "contradicted_rate": by["contradicted"] / assessable if assessable else None,
            "unassessable_rate": (by["unassessable"] + by["unresolved"]) / n if n else None,
            "diagnostic_predictions_made": len(made),
            "diagnostic_accuracy": (sum(1 for d in made if d == 2) / len(made)) if made else None}
