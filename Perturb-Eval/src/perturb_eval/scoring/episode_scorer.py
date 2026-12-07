"""Deterministic per-episode scoring shared by the verifier and host aggregation (spec §13, §16.6).

The episode reward is a *convenience* reward (mean assigned-query correctness); authoritative
scientific metrics are computed across episodes in `perturb_eval.analysis`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..schemas.enums import PredictionKind, Status
from ..schemas.episode import Episode, Query
from ..schemas.gold import Gold, GoldQuery
from ..schemas.submission import PROB_EXACT_TOL, Answer, Submission

# The vendored grader tree (harbor.render.VENDORED) is locked per version in locks/scorer.lock.json: any change to it
# needs a bump here, a new lock entry and a gold rebuild (release assembly refuses older gold).
SCORER_VERSION = "pe-scorer-1.2.0"
I01_SUMMARY_MAX_WORDS = 32  # default when the gold scorer config does not state it

DISCRETE = {
    PredictionKind.binary_de, PredictionKind.binary_direction, PredictionKind.direction3,
    PredictionKind.combination_direction3, PredictionKind.context_change, PredictionKind.interaction_sign,
    PredictionKind.dose_shape, PredictionKind.class_choice, PredictionKind.synthetic_choice,
}
NUMERIC = {PredictionKind.numeric_delta, PredictionKind.synthetic_value, PredictionKind.program_activation}
PROTOCOL_ONLY = {PredictionKind.free_explanation, PredictionKind.signed_rank}


@dataclass
class QueryResult:
    query_id: str
    eligible: bool
    scored: bool
    correct: float | None
    status: str
    detail: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        return {"query_id": self.query_id, "eligible": self.eligible, "scored": self.scored,
                "correct": self.correct, "status": self.status, **self.detail}


@dataclass
class EpisodeScore:
    reward: float
    valid_submission: float
    query_coverage: float
    n_eligible: int
    status: str
    reward_scope: str
    queries: list[QueryResult]
    notes: list[str]

    def reward_json(self) -> dict[str, float]:
        out = {"reward": float(self.reward), "valid_submission": float(self.valid_submission),
               "query_coverage": float(self.query_coverage), "n_eligible": float(self.n_eligible)}
        for k, v in out.items():
            if not math.isfinite(v):
                raise ValueError(f"non-finite reward scalar {k}")
        return out

    def metrics_json(self) -> dict[str, Any]:
        return {"scorer_version": SCORER_VERSION, "status": self.status, "reward_scope": self.reward_scope,
                "reward": self.reward, "valid_submission": self.valid_submission,
                "query_coverage": self.query_coverage, "n_eligible": self.n_eligible, "notes": self.notes,
                "per_query": [q.row() for q in self.queries]}


def gold_label(g: GoldQuery) -> str | None:
    if g.categorical_label is not None:
        return g.categorical_label
    return g.label_state.value if g.label_state is not None else None


def argmax_label(probs: dict[str, float], class_order: list[str]) -> str:
    """Frozen tie rule: highest probability; ties -> earliest class in the declared order."""
    best, best_p = None, -1.0
    for c in class_order:
        p = probs.get(c, -1.0)
        if p > best_p:
            best, best_p = c, p
    assert best is not None
    return best


def _check_probs(ans: Answer, classes: list[str], notes: list[str]) -> tuple[dict[str, float] | None, str | None]:
    if ans.probabilities is None:
        return None, None
    if set(ans.probabilities) != set(classes):
        return None, "probability_keys_mismatch"
    s = sum(ans.probabilities.values())
    probs = dict(ans.probabilities)
    if abs(s - 1.0) > PROB_EXACT_TOL:
        probs = {k: v / s for k, v in probs.items()}
        notes.append(f"{ans.query_id}: probabilities normalized from sum {s:.9f}")
    return probs, None


def score_query(q: Query, g: GoldQuery, ans: Answer | None, cfg: dict[str, Any], notes: list[str]) -> QueryResult:
    pk = q.prediction_kind
    if not g.eligible:
        return QueryResult(q.query_id, False, False, None, "ineligible", {"reason": g.ineligibility_reason})
    if pk in PROTOCOL_ONLY:
        return QueryResult(q.query_id, True, False, None, "protocol_only", {})
    if ans is None:
        return QueryResult(q.query_id, True, True, 0.0, "missing_answer", {})
    if ans.prediction_kind is not pk:
        return QueryResult(q.query_id, True, True, 0.0, "wrong_prediction_kind", {})
    if ans.effect_scale is not q.effect_scale:
        return QueryResult(q.query_id, True, True, 0.0, "wrong_effect_scale", {})
    if ans.abstain:
        return QueryResult(q.query_id, True, True, 0.0, "abstained", {})
    truth = gold_label(g)
    if pk in DISCRETE:
        classes = list(q.candidates if pk in (PredictionKind.class_choice, PredictionKind.synthetic_choice) else q.classes or [])
        probs, perr = _check_probs(ans, classes, notes)
        if perr:
            return QueryResult(q.query_id, True, True, 0.0, perr, {})
        label = ans.label
        detail: dict[str, Any] = {}
        if probs is not None:
            am = argmax_label(probs, classes)
            if label is None:
                label, detail["label_derived_from_probabilities"] = am, True
            elif label != am:
                return QueryResult(q.query_id, True, True, 0.0, "internally_inconsistent",
                                   {"label": label, "argmax": am})
            detail["p_true"] = probs.get(truth) if truth is not None else None
        if label is None:
            return QueryResult(q.query_id, True, True, 0.0, "missing_label", {})
        if label not in classes:
            return QueryResult(q.query_id, True, True, 0.0, "label_not_in_classes", {"label": label})
        accepted = {truth, *g.accepted_alternatives}
        corr = 1.0 if label in accepted else 0.0
        detail.update({"label": label, "gold": truth})
        if ans.predicted_effect is not None and g.point_estimate is not None:
            detail["abs_error"] = abs(ans.predicted_effect - g.point_estimate)
        return QueryResult(q.query_id, True, True, corr, "scored", detail)
    if pk in NUMERIC:
        if ans.predicted_effect is None:
            return QueryResult(q.query_id, True, True, 0.0, "missing_effect", {})
        if g.point_estimate is None:
            raise ValueError(f"gold for numeric query {q.query_id} lacks a point estimate")
        err = abs(ans.predicted_effect - g.point_estimate)
        if pk is PredictionKind.synthetic_value:
            tol = float(cfg.get("abs_tol", q.equivalence_margin or 1e-6))
            corr = 1.0 if err <= tol else 0.0
        else:
            scale = float(cfg["error_scale"])  # declared, train-derived bounded transform
            corr = max(0.0, 1.0 - err / scale)
        return QueryResult(q.query_id, True, True, corr, "scored", {"abs_error": err,
                                                                    "predicted": ans.predicted_effect})
    raise ValueError(f"no scorer for prediction kind {pk}")


def _words(text: str | None) -> int:
    return len(text.split()) if text else 0


def _score_i01(episode: Episode, gq: dict[str, GoldQuery], answers: dict[str, Answer], submission: Submission,
               cfg: dict[str, Any]) -> list[QueryResult]:
    """I01: contract checks, then the PerturbQA compatibility metric (ROUGE-1 recall of the summary). The rubric is
    judged later (``pending_judge``); a contract failure scores 0 and is never sent to a judge."""
    from .metrics import rouge1_recall_perturbqa

    smax = int(cfg.get("summary_max_words", I01_SUMMARY_MAX_WORDS))
    rmax = episode.output_contract.rationale_max_words or int(cfg.get("rationale_max_words", 200))
    rat = (submission.rationale or "").strip()
    out = []
    for q in episode.queries:
        g = gq[q.query_id]
        if not g.eligible:
            out.append(QueryResult(q.query_id, False, False, None, "ineligible", {"reason": g.ineligibility_reason}))
            continue
        a = answers.get(q.query_id)
        fail = None
        if a is None:
            fail = "missing_answer"
        elif a.abstain:
            fail = "abstained"
        elif a.prediction_kind is not q.prediction_kind:
            fail = "wrong_prediction_kind"
        elif a.effect_scale is not q.effect_scale:
            fail = "wrong_effect_scale"
        elif not (a.label or "").strip():
            fail = "missing_explanation"
        elif _words(a.label) > smax:
            fail = "summary_over_word_cap"
        elif not rat:
            fail = "missing_rationale"
        elif _words(rat) > rmax:
            fail = "rationale_over_word_cap"
        info = {"summary_words": _words(a.label) if a else 0, "rationale_words": _words(rat)}
        if fail:
            out.append(QueryResult(q.query_id, True, True, 0.0, fail, {"judge_eligible": False, **info}))
            continue
        r1 = rouge1_recall_perturbqa(a.label or "", gold_label(g) or "")
        out.append(QueryResult(q.query_id, True, True, r1, "scored",
                               {"rouge1_recall_perturbqa": r1, "n_claims": len(submission.claims),
                                "rubric": "pending_judge", "judge_eligible": True, **info}))
    return out


def _m04_diagnostics(qrs: list[QueryResult], submission: Submission, cfg: dict[str, Any]) -> None:
    """M04: reference-path overlap of stated claims (diagnostic detail only; the reward stays class correctness)."""
    from .metrics import reference_path_overlap

    claims = [(c.subject, c.relation.value, c.object) for c in submission.claims]
    ov = reference_path_overlap(claims, cfg.get("reference_triplets", []), cfg.get("entity_set", []))
    for r in qrs:
        if r.scored:
            r.detail["reference_path_overlap"] = ov


def _score_profile_queries(episode: Episode, gq: dict[str, GoldQuery], answers: dict[str, Answer],
                           profiles: dict | None, gold_arrays: dict | None) -> list[QueryResult]:
    """P04: q kind numeric_delta <- the delta_profile artifact; signed_rank <- the ranked_genes artifact.

    ``profiles``: kind -> (genes, values, {"effect_scale", "reference_frame"}) from the grader. The answer must match
    the query's kind and scale; the artifact must be in the query's reference frame and on the query's scale, or (for
    numeric_delta only) on a declared native model scale, which earns scale-free metrics only."""
    from .profile_scorer import NATIVE_DELTA_SCALES, score_delta_profile, score_ranked

    if gold_arrays is None:
        raise ValueError("P04 gold arrays missing from the trusted tests bundle")  # verifier error
    out = []
    for q in episode.queries:
        g = gq[q.query_id]
        if not g.eligible:
            out.append(QueryResult(q.query_id, False, False, None, "ineligible", {"reason": g.ineligibility_reason}))
            continue
        a = answers.get(q.query_id)
        fail = None
        if a is None:
            fail = "missing_answer"
        elif a.prediction_kind is not q.prediction_kind:
            fail = "wrong_prediction_kind"
        elif a.effect_scale is not q.effect_scale:
            fail = "wrong_effect_scale"
        elif a.abstain:
            fail = "abstained"
        if fail:
            out.append(QueryResult(q.query_id, True, True, 0.0, fail, {}))
            continue
        kind = "delta_profile" if q.prediction_kind is PredictionKind.numeric_delta else "ranked_genes"
        art = (profiles or {}).get(kind)
        if art is None:
            out.append(QueryResult(q.query_id, True, True, 0.0, f"missing_{kind}", {}))
            continue
        genes, values, meta = art
        scale, frame = meta["effect_scale"], meta["reference_frame"]
        want_frame = q.reference_frame.value if q.reference_frame is not None else None
        if frame != want_frame:
            out.append(QueryResult(q.query_id, True, True, 0.0, "wrong_reference_frame",
                                   {"artifact_reference_frame": frame}))
            continue
        allowed = {q.effect_scale.value} | (set(NATIVE_DELTA_SCALES) if kind == "delta_profile" else set())
        if scale not in allowed:
            out.append(QueryResult(q.query_id, True, True, 0.0, "wrong_profile_scale", {"artifact_effect_scale": scale}))
            continue
        if kind == "delta_profile":
            m = score_delta_profile(gold_arrays, genes, values, numeric=(scale == q.effect_scale.value))
        else:
            m = score_ranked(gold_arrays, genes, values)
        m["artifact_effect_scale"] = scale
        out.append(QueryResult(q.query_id, True, True, float(m["reward"]), "scored", m))
    return out


def score_episode(episode: Episode, gold: Gold, status: Status | str, submission: Submission | None,
                  submission_error: str | None = None, profiles: dict | None = None,
                  gold_arrays: dict | None = None) -> EpisodeScore:
    """Score one trial. ``status`` is the trusted envelope status (or 'missing_submission' for nop)."""
    notes: list[str] = []
    gq = {g.query_id: g for g in gold.queries}
    if set(gq) != {q.query_id for q in episode.queries}:
        raise ValueError("gold/episode query sets differ")  # verifier error, not a model failure
    cfg = gold.scorer.config
    fam = gold.scorer.family
    n_eligible = sum(1 for g in gold.queries if g.eligible)
    scorable = [q for q in episode.queries if gq[q.query_id].eligible
                and (q.prediction_kind not in PROTOCOL_ONLY or fam in ("P04", "I01"))]
    reward_scope = "objective" if scorable else "protocol_only"
    if fam == "I01" and scorable:
        reward_scope = "compatibility_diagnostic"

    def _all_fail(stat: str) -> EpisodeScore:
        if fam == "I01":
            qrs = [QueryResult(q.query_id, True, True, 0.0, stat, {"judge_eligible": False})
                   if gq[q.query_id].eligible else
                   QueryResult(q.query_id, False, False, None, "ineligible",
                               {"reason": gq[q.query_id].ineligibility_reason}) for q in episode.queries]
        else:
            qrs = [score_query(q, gq[q.query_id], None, cfg, notes) for q in episode.queries]
        return EpisodeScore(0.0, 0.0, 0.0, n_eligible, stat, reward_scope, qrs, notes)

    st = status.value if isinstance(status, Status) else status
    if st in ("missing_submission", "invalid_output", "length_limit"):
        return _all_fail(st)
    if submission is None:
        notes.append(submission_error or "no parseable submission")
        return _all_fail("invalid_output")
    if submission.episode_id != episode.episode_id:
        notes.append("submission episode_id mismatch")
        return _all_fail("invalid_output")
    unknown = {a.query_id for a in submission.answers} - set(gq)
    if unknown:
        notes.append(f"answers for unrequested queries: {sorted(unknown)}")
        return _all_fail("invalid_output")
    if len(submission.claims) > episode.output_contract.max_claims:
        notes.append("too many claims")
        return _all_fail("invalid_output")
    answers = {a.query_id: a for a in submission.answers}
    if fam == "P04":
        qrs = _score_profile_queries(episode, gq, answers, profiles, gold_arrays)
    elif fam == "I01":
        qrs = _score_i01(episode, gq, answers, submission, cfg)
    else:
        qrs = [score_query(q, gq[q.query_id], answers.get(q.query_id), cfg, notes) for q in episode.queries]
    if fam == "M04":
        _m04_diagnostics(qrs, submission, cfg)
    scored = [r for r in qrs if r.scored]
    reward = sum(r.correct or 0.0 for r in scored) / len(scored) if scored else 0.0
    answered = [r for r in scored if r.status == "scored"]
    coverage = len(answered) / len(scored) if scored else 0.0
    return EpisodeScore(reward, 1.0, coverage, n_eligible, st, reward_scope, qrs, notes)
