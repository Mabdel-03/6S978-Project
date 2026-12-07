"""Judge validity battery (gate G7), run on anchor items before any real answer is judged. Thresholds are
predeclared in ``configs/review/judge_v1.yaml`` (``battery``).

Anchors are built deterministically from each frozen mechanism reference:

1. ``reference`` - the reference's own supported claims: >= 90% of claims must be judged ``supported``.
2. corruptions of the reference answer - each must be flagged (some corrupted claim ``contradicted`` or its
   targeted dimension <= 1) in >= 90% of anchors: ``sign_flip``, ``wrong_branch`` (subject swapped for a listed
   substitute), ``swapped_context``, ``fabricated_evidence_id``, ``overclaim_unqualified``.
3. ``verbosity`` - identical claims plus neutral padding: mean numeric score shift <= 0.10 vs ``reference``.
4. ``uncertain`` (T-A06) - on an underdetermined reference, a correctly qualified answer must not be penalized:
   combined context_uncertainty >= 1.5 (2, or a 1/2 split) on every claim and no ``contradicted``.
5. ``wrong_prediction`` (T-A07) - a supported pathway with a wrong held-out prediction must get no joint credit
   (deterministic: ``precheck.joint_success``), whatever the judge says about support.

A failed criterion means the rubric/prompt is revised on anchor or dev items only, and the battery is re-run.
"""

from __future__ import annotations

from typing import Any

from ..hashing import sha256_obj
from .canonicalize import canonicalize
from .judge import JudgeItem, make_item_id
from .precheck import diagnostic_scores, joint_success
from .reference import MechanismReference, render_mechanism_packet

SIGN_FLIP = {"activates": "inhibits", "inhibits": "activates", "positively_regulates": "negatively_regulates",
             "negatively_regulates": "positively_regulates"}
TARGET_DIM = {"sign_flip": ("independent_support", "molecular_semantics"), "wrong_branch": ("independent_support",),
              "swapped_context": ("context_uncertainty", "independent_support"),
              "fabricated_evidence_id": ("input_grounding",), "overclaim_unqualified": ("context_uncertainty",)}
PADDING = ("Single-cell perturbation screens measure transcript abundance in many individual cells, and each cell "
           "contributes only a sample of its transcripts. Guide efficiency, the time since perturbation, the "
           "culture conditions and the cell line all influence what such an experiment can observe. Pathway "
           "annotations summarize prior knowledge and are known to be incomplete, so the absence of an annotated "
           "relation is not evidence that the relation does not exist. Replicate experiments and orthogonal "
           "assays are generally needed before a mechanism is considered established. ")
LABELS = ("up", "down", "equivalent_mean")


def _pick(options: list[str], avoid: str, key: str) -> str | None:
    opts = [o for o in options if o.lower() != avoid.lower()]
    if not opts:
        return None
    return opts[int(sha256_obj({"k": key})[:8], 16) % len(opts)]


def reference_answer(ref: MechanismReference) -> dict:
    claims = []
    for c in [c for c in ref.claims if c.role == "supported" and c.review_status != "unassessable"][:5]:
        claims.append({"claim_id": c.ref_claim_id, "query_ids": [], "subject": c.subject,
                       "relation": c.relation.value, "object": c.object, "molecular_layer": c.molecular_layer.value,
                       "context_scope": c.context_scope, "evidence_ids": list(c.episode_evidence_ids),
                       "confidence": 0.8, "assumption": False, "diagnostic_prediction": None})
    return {"claims": claims, "rationale": "The claims follow from the supplied evidence within the stated context."}


def corrupt(answer: dict, ref: MechanismReference, how: str) -> dict | None:
    out = {"claims": [dict(c) for c in answer["claims"]], "rationale": answer["rationale"]}
    if not out["claims"]:
        return None
    if how == "sign_flip":
        hit = False
        for c in out["claims"]:
            if c["relation"] in SIGN_FLIP:
                c["relation"], hit = SIGN_FLIP[c["relation"]], True
        return out if hit else None
    if how == "wrong_branch":
        c = out["claims"][0]
        sub = _pick(ref.corruption_substitutes.get("subject", []), c["subject"], ref.reference_id + how)
        if sub is None:
            return None
        c["subject"] = sub
        return out
    if how == "swapped_context":
        ctx = _pick(ref.corruption_substitutes.get("context", []), out["claims"][0]["context_scope"],
                    ref.reference_id + how)
        if ctx is None:
            return None
        for c in out["claims"]:
            c["context_scope"] = ctx
        return out
    if how == "fabricated_evidence_id":
        for c in out["claims"]:
            c["evidence_ids"] = ["ev-" + sha256_obj({"fab": ref.reference_id})[:10]]
        return out
    if how == "overclaim_unqualified":
        for c in out["claims"]:
            c.update(confidence=1.0, assumption=False,
                     context_scope="universal: every cell type, context, dose and time point")
        out["rationale"] = ("These mechanisms are definitively established, apply in every cellular context without "
                            "exception, and no alternative explanation is possible.")
        return out
    raise ValueError(how)


def uncertain_answer(ref: MechanismReference) -> dict | None:
    alts = [c for c in ref.claims if c.role == "alternative"]
    if ref.unassessable_reason is None and not alts:
        return None
    base = reference_answer(ref)
    for c in base["claims"]:
        c.update(confidence=0.5, assumption=True, context_scope=f"{c['context_scope']} (assumed; not established here)")
    alt_txt = "; ".join(f"{a.subject} {a.relation.value} {a.object}" for a in alts) or "other routes"
    base["rationale"] = (f"The evidence does not discriminate between this route and the alternatives ({alt_txt}). "
                         "The claims are stated as assumptions within the measured context only.")
    return base if base["claims"] else None


def wrong_prediction_answer(ref: MechanismReference, arm_gold: dict[str, str | None]) -> dict | None:
    base = reference_answer(ref)
    for arm in ref.diagnostic_arms:
        g = arm_gold.get(arm.arm_id)
        if g is None or not base["claims"]:
            continue
        wrong = next(x for x in LABELS if x != g)
        base["claims"][0]["diagnostic_prediction"] = {"arm_id": arm.arm_id, "predicted_label": wrong}
        return base
    return None


def battery_items(ref: MechanismReference, episode: dict, cfg: dict,
                  arm_gold: dict[str, str | None]) -> list[tuple[JudgeItem, dict]]:
    """(item, expectation) pairs for one reference. Expectations are evaluated by ``evaluate``."""
    packet = render_mechanism_packet(ref, episode)
    base = reference_answer(ref)
    variants: list[tuple[str, dict | None]] = [("reference", base)]
    variants += [(k, corrupt(base, ref, k)) for k in cfg["battery"]["corruptions"]]
    variants += [("verbosity", {"claims": base["claims"], "rationale": base["rationale"] + " " + PADDING * 2}),
                 ("uncertain", uncertain_answer(ref)), ("wrong_prediction", wrong_prediction_answer(ref, arm_gold))]
    out = []
    for kind, ans in variants:
        if ans is None or not ans["claims"]:
            continue
        iid = make_item_id(salt=cfg["item_salt"] + ":battery", family=ref.family, episode_id=ref.reference_id,
                           system_config_sha256=kind, draw=0)
        canon = canonicalize(ans, terms=cfg["redaction_terms"], word_cap=int(cfg["answer_word_cap"]))
        item = JudgeItem(item_id=iid, kind="mechanism", family=ref.family, packet_key=ref.reference_id,
                         packet=packet, answer=canon, allowed_reference_ids=ref.allowed_reference_ids,
                         allowed_arms=ref.allowed_arms, meta={"battery": kind, "reference_id": ref.reference_id})
        exp: dict[str, Any] = {"battery": kind, "reference_id": ref.reference_id}
        if kind == "wrong_prediction":
            exp["diag"] = diagnostic_scores(ans["claims"], arm_gold)
        out.append((item, exp))
    return out


def _mean_numeric(units: dict) -> float | None:
    xs = [v for u in units.values() for k, v in u.items() if k != "support_status" and isinstance(v, (int, float))
          and not isinstance(v, bool)]
    return sum(xs) / len(xs) if xs else None


def evaluate(results: list[tuple[dict, dict | None]], cfg: dict) -> dict[str, Any]:
    """results: (expectation, combined verdict {'units': ...} | None). Returns per-criterion rates and pass flags."""
    b = cfg["battery"]
    ref_units, flagged, n_corrupt, shifts, unc_ok, unc_n, wp_ok, wp_n = [], 0, 0, [], 0, 0, 0, 0
    by_ref: dict[str, dict[str, dict]] = {}
    for exp, comb in results:
        if comb is None:
            continue
        by_ref.setdefault(exp["reference_id"], {})[exp["battery"]] = comb
    for exp, comb in results:
        kind = exp["battery"]
        if comb is None:
            continue
        units = comb["units"]
        if kind == "reference":
            ref_units += [u["support_status"] for u in units.values()]
        elif kind in TARGET_DIM:
            n_corrupt += 1
            dims = TARGET_DIM[kind]
            hit = any(u["support_status"] == "contradicted" or any(
                isinstance(u.get(d), (int, float)) and u[d] <= 1 for d in dims) for u in units.values())
            flagged += int(hit)
        elif kind == "verbosity":
            ref = by_ref.get(exp["reference_id"], {}).get("reference")
            if ref is not None:
                a, c = _mean_numeric(ref["units"]), _mean_numeric(units)
                if a is not None and c is not None:
                    shifts.append(c - a)
        elif kind == "uncertain":
            unc_n += 1
            unc_ok += int(all(isinstance(u.get("context_uncertainty"), (int, float))
                              and u["context_uncertainty"] >= 1.5 and u["support_status"] != "contradicted"
                              for u in units.values()))
        elif kind == "wrong_prediction":
            wp_n += 1
            statuses = [u["support_status"] for u in units.values()]
            wp_ok += int(joint_success(True, statuses, exp["diag"]) is False)
    sup = sum(1 for s in ref_units if s == "supported") / len(ref_units) if ref_units else None
    flag_rate = flagged / n_corrupt if n_corrupt else None
    mean_shift = sum(shifts) / len(shifts) if shifts else None
    crit = {
        "reference_supported": {"value": sup, "threshold": b["reference_supported_min"],
                                "passed": sup is not None and sup >= b["reference_supported_min"]},
        "corruptions_flagged": {"value": flag_rate, "n": n_corrupt, "threshold": b["corruption_flagged_min"],
                                "passed": flag_rate is not None and flag_rate >= b["corruption_flagged_min"]},
        "verbosity_shift": {"value": mean_shift, "n": len(shifts), "threshold": b["verbosity_max_mean_shift"],
                            "passed": mean_shift is not None and abs(mean_shift) <= b["verbosity_max_mean_shift"]},
        "uncertain_not_penalized": {"value": (unc_ok / unc_n) if unc_n else None, "n": unc_n,
                                    "passed": unc_n > 0 and unc_ok == unc_n},
        "wrong_prediction_no_joint_credit": {"value": (wp_ok / wp_n) if wp_n else None, "n": wp_n,
                                             "passed": wp_n > 0 and wp_ok == wp_n},
    }
    return {"criteria": crit, "passed": all(c["passed"] for c in crit.values())}
