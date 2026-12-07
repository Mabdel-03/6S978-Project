"""Oracle submissions derived from gold (T-H02: every rendered task must score 1.0 under its own oracle).

The oracle answers every ELIGIBLE query with the gold label (probability mass 1 on it) and the gold point estimate;
ineligible and protocol-only queries are answered with an abstention so the submission stays complete. Vector-gold
families (P04) need oracle profile artifacts, produced by ``oracle_profiles`` from the gold arrays.
"""

from __future__ import annotations

import io
from typing import Any

from ..schemas.base import SCHEMA_VERSION
from ..schemas.enums import PredictionKind
from ..schemas.episode import Episode
from ..schemas.gold import Gold

_DISCRETE_CANDIDATES = {PredictionKind.class_choice, PredictionKind.synthetic_choice}


def oracle_submission(ep: Episode, gold: Gold) -> dict[str, Any]:
    gq = {q.query_id: q for q in gold.queries}
    answers = []
    free_text = False
    for q in ep.queries:
        g = gq[q.query_id]
        a: dict[str, Any] = {"query_id": q.query_id, "prediction_kind": q.prediction_kind.value,
                             "effect_scale": q.effect_scale.value,
                             "reference_frame": q.reference_frame.value if q.reference_frame else None}
        truth = g.categorical_label if g.categorical_label is not None else (
            g.label_state.value if g.label_state is not None else None)
        classes = q.candidates if q.prediction_kind in _DISCRETE_CANDIDATES else q.classes
        if q.prediction_kind is PredictionKind.free_explanation and g.eligible and truth is not None:
            a["label"] = truth  # I01: the reference summary itself (ROUGE-1 recall 1.0); rationale set below
            free_text = True
        elif not g.eligible or (classes and truth not in classes and q.prediction_kind.value != "numeric_delta"):
            a.update({"abstain": True})
        elif classes:
            a.update({"label": truth, "probabilities": {c: (1.0 if c == truth else 0.0) for c in classes}})
            if g.point_estimate is not None:
                a["predicted_effect"] = g.point_estimate
        elif g.point_estimate is not None:
            a["predicted_effect"] = g.point_estimate
        else:
            a.update({"abstain": True})
        answers.append(a)
    out = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": [],
           "profile_artifacts": []}
    if free_text:
        out["rationale"] = "Oracle answer: the reference annotation."
    return out


def oracle_profiles(arrays: dict[str, Any]) -> dict[str, bytes]:
    """P04: a delta_profile equal to the gold delta and a ranked list ordered by |delta| with gold signs."""
    import numpy as np

    keep = arrays["eligible"] & ~arrays["target"]
    genes = arrays["genes"][keep]
    delta = arrays["delta"][keep].astype(np.float32)
    out = {}
    buf = io.BytesIO()
    np.savez(buf, genes=genes, values=delta)
    out["profiles/delta_profile.npz"] = buf.getvalue()
    aff = arrays["affected_sign"][keep]
    order = np.argsort(-(np.abs(delta) * (aff != 0) + (aff != 0)), kind="mergesort")
    buf = io.BytesIO()
    np.savez(buf, genes=genes[order], values=aff[order].astype(np.float32))
    out["profiles/ranked_genes.npz"] = buf.getvalue()
    return out
