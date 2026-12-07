"""RegMech scorer `regmech_v1` -- STANDARD LIBRARY ONLY (copied verbatim into every task's tests/ as
regmech_scoring.py; the host collector imports this same file and must reproduce the sandbox bytes exactly).

    score_record(answer_bytes_or_None, gold) -> dict      (the full score record, regmech.score.v1)
    reward_fields(record) -> dict                        (reward.json: fixed finite numeric keys)

Protocols
  regmech.answer.v1      one JSON object, optionally inside ONE ```json fence, nothing else; <= 32 KiB UTF-8,
                         depth <= 8, number tokens <= 64 chars, duplicate keys / NaN / Infinity rejected;
                         envelope {schema_version, episode_id, predictions[, claims, limitations]}, unknown keys fail.
  regmech.answer_min.v1  the LAST non-empty line is exactly `Answer: <JSON number>`; it answers the single primary
                         target. Never pooled with JSON results.

Statuses (spec 15.2): parse valid | partial_components | invalid | absent; prediction submitted | abstained |
missing. Partial validation: an invalid claim never discards a valid forecast. A malformed whole document gets
zero reward with an explicit status; no number is ever extracted from prose.

Primary rewards
  A_* / atomic / protocol_sanity : exact numeric match against the DISPLAYED evidence (|x - gold| <= tol).
  B_missing / B_transport        : the submitted y11 is the ONLY scored primitive:
                                   loss = min(|y11_hat - y11_measured| / c, 1); reward = 1 - loss.
                                   (identical to |implied epsilon - measured epsilon|/c when the visible values are the
                                   displayed ones; the separately submitted contrast is consistency-only)
  B_panel                        : contrast from all four submitted primitives; any missing -> loss 1.
  C_grounded                     : exact 0/1 rule output.
"""
import json
import math
import re

SCORER_ID = "regmech_v1"
SCORER_VERSION = "1.0.0"
ANSWER_SCHEMA = "regmech.answer.v1"
MIN_SCHEMA = "regmech.answer_min.v1"
MAX_BYTES = 32 * 1024
MAX_DEPTH = 8
MAX_NUM_CHARS = 64
MAX_CLAIMS = 6
TOP_KEYS = {"schema_version", "episode_id", "predictions", "claims", "limitations"}
PRED_KEYS = {"target_id", "point", "interval", "class_probabilities", "abstain"}
CLAIM_KINDS = {
    "substring": {"construct_id", "start", "end", "bases"},
    "edit_difference": {"construct_ids", "positions"},
    "motif_score": {"construct_id", "pwm_id", "start", "strand", "score"},
    "context_value": {"context_id", "field", "value"},
    "measurement_value": {"value"},
    "linear_combination": {"operands", "coefficients", "result"},
    "rule_application": {"node_id", "result"},
    "hypothesis": {"text"},
}
CLAIM_OPTIONAL = {"claim_id", "kind", "evidence_ids", "epistemic_status", "unit", "end", "alternatives",
                  "proposed_test", "operand_values", "bases_from", "bases_to", "tool_evidence_id", "pwm_revision"}
EPISTEMIC = {"observed", "computed", "predicted", "hypothesis"}
EXPECTED_EPISTEMIC = {
    "substring": {"observed"}, "edit_difference": {"observed"}, "motif_score": {"computed"},
    "context_value": {"observed"}, "measurement_value": {"observed"},
    "linear_combination": {"computed", "predicted"}, "rule_application": {"computed"},
    "hypothesis": {"hypothesis"},
}
FENCE_RE = re.compile(r"\A```(?:json|JSON)?[ \t]*\n(.*)\n```\Z", re.S)
MIN_LINE_RE = re.compile(r"\AAnswer: (-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\Z")
NUM_TOKEN_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


class ParseError(ValueError):
    pass


# ----------------------------------------------------------------------------------------- strict JSON

def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ParseError("duplicate_key")
        d[k] = v
    return d


def _bad_constant(name):
    raise ParseError("nonfinite_number")


def _parse_float(tok):
    if len(tok) > MAX_NUM_CHARS:
        raise ParseError("number_too_long")
    v = float(tok)
    if not math.isfinite(v):
        raise ParseError("nonfinite_number")
    return v


def _parse_int(tok):
    if len(tok) > MAX_NUM_CHARS:
        raise ParseError("number_too_long")
    return int(tok)


def _depth(x, d=1):
    if d > MAX_DEPTH:
        raise ParseError("too_deep")
    if isinstance(x, dict):
        for v in x.values():
            _depth(v, d + 1)
    elif isinstance(x, list):
        for v in x:
            _depth(v, d + 1)


def strict_json(text):
    """Parse the final answer channel as ONE JSON object (bare or in one fence). Raises ParseError(code)."""
    s = text.strip()
    m = FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{") or not s.endswith("}"):
        raise ParseError("not_a_single_json_object")
    try:
        obj = json.loads(s, object_pairs_hook=_no_dupes, parse_constant=_bad_constant,
                         parse_float=_parse_float, parse_int=_parse_int)
    except ParseError:
        raise
    except (ValueError, RecursionError):
        raise ParseError("invalid_json")
    if not isinstance(obj, dict):
        raise ParseError("not_a_single_json_object")
    _depth(obj)
    return obj


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


# ----------------------------------------------------------------------------------------- envelope

def parse_answer(answer_bytes, gold):
    """-> (parse_status, error_code, predictions{target_id: dict}, pred_errors{target_id: code}, claims, claim_errors)"""
    if answer_bytes is None:
        return "absent", "no_answer_file", {}, {}, [], []
    if isinstance(answer_bytes, str):
        answer_bytes = answer_bytes.encode("utf-8")
    if len(answer_bytes) == 0 or not answer_bytes.strip():
        return "absent", "empty_answer", {}, {}, [], []
    if len(answer_bytes) > MAX_BYTES:
        return "invalid", "too_large", {}, {}, [], []
    try:
        text = answer_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return "invalid", "not_utf8", {}, {}, [], []
    protocol = gold.get("answer_protocol", ANSWER_SCHEMA)
    targets = {t["target_id"]: t for t in gold["targets"]}
    if protocol == MIN_SCHEMA:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        m = MIN_LINE_RE.match(lines[-1]) if lines else None
        if not m or len(m.group(1)) > MAX_NUM_CHARS:
            return "invalid", "min_protocol_last_line", {}, {}, [], []
        v = float(m.group(1))
        if not math.isfinite(v):
            return "invalid", "nonfinite_number", {}, {}, [], []
        tid = gold["primary_target_id"]
        return "valid", None, {tid: {"target_id": tid, "point": v, "interval": None, "abstain": False}}, {}, [], []
    try:
        obj = strict_json(text)
    except ParseError as e:
        return "invalid", str(e), {}, {}, [], []
    keys = set(obj)
    if not {"schema_version", "episode_id", "predictions"} <= keys or keys - TOP_KEYS:
        return "invalid", "bad_envelope_keys", {}, {}, [], []
    if obj["schema_version"] != ANSWER_SCHEMA:
        return "invalid", "bad_schema_version", {}, {}, [], []
    if obj["episode_id"] != gold["episode_id"]:
        return "invalid", "episode_id_mismatch", {}, {}, [], []
    if not isinstance(obj["predictions"], list):
        return "invalid", "predictions_not_list", {}, {}, [], []
    preds, errs = {}, {}
    seen = {}
    for i, p in enumerate(obj["predictions"]):
        if not isinstance(p, dict):
            errs["#%d" % i] = "prediction_not_object"
            continue
        tid = p.get("target_id")
        if not isinstance(tid, str):
            errs["#%d" % i] = "missing_target_id"
            continue
        seen[tid] = seen.get(tid, 0) + 1
        code = _check_prediction(p, targets.get(tid))
        if code:
            errs[tid] = code
        else:
            preds[tid] = p
    for tid, n in seen.items():
        if n > 1:
            preds.pop(tid, None)
            errs[tid] = "duplicate_prediction"
    claims, claim_errs = [], []
    raw_claims = obj.get("claims", [])
    if raw_claims is None:
        raw_claims = []
    if not isinstance(raw_claims, list):
        claim_errs.append("claims_not_list")
        raw_claims = []
    if len(raw_claims) > MAX_CLAIMS:
        claim_errs.append("too_many_claims")
        raw_claims = raw_claims[:MAX_CLAIMS]
    for c in raw_claims:
        code = _check_claim_schema(c)
        claims.append({"claim": c, "schema_error": code})
    lim = obj.get("limitations", [])
    if lim is not None and not (isinstance(lim, list) and all(isinstance(x, str) for x in lim)):
        claim_errs.append("bad_limitations")
    partial = bool(errs) or bool(claim_errs) or any(c["schema_error"] for c in claims)
    return ("partial_components" if partial else "valid"), None, preds, errs, claims, claim_errs


def _check_prediction(p, target):
    if target is None:
        return "unknown_target_id"
    if set(p) - PRED_KEYS or "point" not in p:
        return "bad_prediction_keys"
    ab = p.get("abstain", False)
    if not isinstance(ab, bool):
        return "bad_abstain"
    pt = p["point"]
    if pt is None:
        if not ab:
            return "null_point_without_abstain"
    elif not _num(pt):
        return "point_not_finite_number"
    if target.get("answer_type") == "binary" and pt is not None and float(pt) not in (0.0, 1.0):
        return "binary_point_not_0_or_1"
    iv = p.get("interval")
    if iv is not None:
        if not isinstance(iv, dict) or set(iv) != {"level", "lower", "upper"}:
            return "bad_interval"
        if not all(_num(iv[k]) for k in iv) or not (0 < iv["level"] < 1) or iv["lower"] > iv["upper"]:
            return "bad_interval"
    cp = p.get("class_probabilities")
    if cp is not None:
        classes = target.get("classes")
        if not classes or not isinstance(cp, dict) or set(cp) != set(classes):
            return "bad_class_probabilities"
        if not all(_num(v) and v >= 0 for v in cp.values()) or abs(sum(cp.values()) - 1.0) > 1e-6:
            return "bad_class_probabilities"
    return None


def _check_claim_schema(c):
    if not isinstance(c, dict):
        return "claim_not_object"
    kind = c.get("kind")
    if kind not in CLAIM_KINDS:
        return "unknown_claim_kind"
    if set(c) - CLAIM_KINDS[kind] - CLAIM_OPTIONAL:
        return "unknown_claim_fields"
    if not CLAIM_KINDS[kind] <= set(c):
        return "missing_claim_fields"
    st = c.get("epistemic_status")
    if st is not None and st not in EPISTEMIC:
        return "bad_epistemic_status"
    ev = c.get("evidence_ids", [])
    if ev is not None and not (isinstance(ev, list) and all(isinstance(x, str) for x in ev)):
        return "bad_evidence_ids"
    return None


# ----------------------------------------------------------------------------------------- primary scores

def _bounded(err, c):
    return min(abs(err) / c, 1.0)


def _primary(gold, preds):
    """-> (reward, loss, prediction_status, details)"""
    track = gold["track"]
    tmap = {t["target_id"]: t for t in gold["targets"]}
    pid = gold["primary_target_id"]
    p = preds.get(pid)
    status = "missing"
    if p is not None:
        status = "abstained" if p.get("abstain") else "submitted"
        if p.get("point") is None:
            status = "abstained"
    det = {}
    if track in ("B_missing", "B_transport"):
        t = tmap[pid]
        c = float(gold["bounded_loss_c"])
        if p is None or p.get("point") is None:
            return 0.0, 1.0, status, {"failure": "no_numeric_primary"}
        y11_hat = float(p["point"])
        vis = gold["visible"]
        err = y11_hat - float(t["value"])
        loss = _bounded(err, c)
        implied = y11_hat - vis["y10"] - vis["y01"] + vis["y00"]
        det = {"y11_hat": y11_hat, "abs_error_y11": abs(err), "implied_epsilon": implied,
               "abs_error_epsilon_implied": abs(implied - float(gold["epsilon_measured_displayed_singles"])),
               "additive_copy": abs(implied) <= 0.005 + 1e-9}
        if track == "B_transport":
            det["implied_delta_epsilon"] = implied - float(gold["source_epsilon_displayed"])
        sec = gold.get("secondary_target_id")
        if sec and sec in preds and preds[sec].get("point") is not None:
            det["submitted_contrast"] = float(preds[sec]["point"])
            det["contrast_consistent"] = abs(det["submitted_contrast"] - (implied if track == "B_missing"
                                              else det["implied_delta_epsilon"])) <= 0.01 + 1e-9
            det["abs_error_contrast_direct"] = abs(det["submitted_contrast"] - float(tmap[sec]["value"]))
        if p.get("interval"):
            iv = p["interval"]
            a = 1.0 - iv["level"]
            y = float(t["value"])
            det["interval_score"] = (iv["upper"] - iv["lower"]) + (2 / a) * max(iv["lower"] - y, 0) + (2 / a) * max(y - iv["upper"], 0)
            det["interval_covers"] = iv["lower"] <= y <= iv["upper"]
        return 1.0 - loss, loss, status, det
    if track == "B_panel":
        c = float(gold["bounded_loss_c"])
        need = gold["panel_targets"]           # state -> target_id
        vals = {}
        for s, tid in need.items():
            q = preds.get(tid)
            if q is None or q.get("point") is None:
                return 0.0, 1.0, ("missing" if q is None else "abstained"), {"failure": "missing_primitive_" + s}
            vals[s] = float(q["point"])
        eps_hat = vals["11"] - vals["10"] - vals["01"] + vals["00"]
        err = eps_hat - float(gold["epsilon_measured"])
        loss = _bounded(err, c)
        det = {"epsilon_hat": eps_hat, "abs_error_epsilon": abs(err),
               "abs_error_primitives": {s: abs(vals[s] - float(tmap[need[s]]["value"])) for s in need}}
        return 1.0 - loss, loss, "submitted", det
    # exact tracks: A, atomic, protocol_sanity, C
    req = gold.get("required_target_ids") or [pid]
    correct = {}
    for tid in req:
        q = preds.get(tid)
        t = tmap[tid]
        ok = False
        if q is not None and q.get("point") is not None:
            tol = float(t.get("tolerance", 0.0)) + 1e-9
            ok = abs(float(q["point"]) - float(t["value"])) <= tol
        correct[tid] = ok
    frac = sum(correct.values()) / len(correct)
    det = {"correct": correct, "joint_correct": all(correct.values())}
    if p is None and not any(preds.get(t) for t in req):
        status = "missing"
    return frac, 1.0 - frac, status, det


# ----------------------------------------------------------------------------------------- evidence claims

def _score_claims(gold, preds, claims):
    ev = gold.get("evidence") or {}
    visible = ev.get("visible_evidence", {})            # evidence_id -> value
    hidden = set(ev.get("hidden_ids", []))
    seqs = ev.get("sequences", {})                      # construct_id -> DNA
    relevant = ev.get("relevant_regions", {})           # construct_id -> [[s,e],...]
    contexts = ev.get("contexts", {})                   # context_id -> {field: value}
    motif_hits = ev.get("motif_hits", [])               # [{construct_id,pwm_id,start,strand,score}]
    nodes = ev.get("node_values", {})
    edits = ev.get("edits", {})                          # "cA|cB" -> [positions]
    all_ids = set(visible) | set(contexts.get("_evidence_ids", [])) | set(ev.get("context_evidence_ids", []))
    out = []
    for item in claims:
        c, se = item["claim"], item["schema_error"]
        r = {"kind": c.get("kind") if isinstance(c, dict) else None, "schema_valid": se is None,
             "schema_error": se, "factual": None, "supported": None, "relevant": None, "epistemic_ok": None}
        if se is not None:
            out.append(r)
            continue
        kind = c["kind"]
        cited = c.get("evidence_ids") or []
        r["cites_hidden_target"] = any(x in hidden for x in cited)
        r["supported"] = all(x in all_ids for x in cited) and not r["cites_hidden_target"]
        st = c.get("epistemic_status")
        r["epistemic_ok"] = st in EXPECTED_EPISTEMIC[kind] if st is not None else False
        try:
            if kind == "substring":
                s = seqs.get(c["construct_id"])
                a, b = int(c["start"]), int(c["end"])
                r["factual"] = s is not None and 0 <= a < b <= len(s) and s[a:b] == c["bases"]
                regs = relevant.get(c["construct_id"], [])
                r["relevant"] = bool(r["factual"]) and any(a < re_ and rs < b for rs, re_ in regs)
            elif kind == "edit_difference":
                ids = c["construct_ids"]
                key = "|".join(ids) if isinstance(ids, list) else None
                truth = edits.get(key) if key else None
                if truth is None and isinstance(ids, list) and len(ids) == 2:
                    truth = edits.get(ids[1] + "|" + ids[0])
                r["factual"] = truth is not None and sorted(int(x) for x in c["positions"]) == sorted(truth)
                r["relevant"] = truth is not None
            elif kind == "motif_score":
                hit = [h for h in motif_hits if h["construct_id"] == c["construct_id"] and h["pwm_id"] == c["pwm_id"]
                       and int(h["start"]) == int(c["start"]) and h["strand"] == c["strand"]]
                r["factual"] = bool(hit) and abs(float(hit[0]["score"]) - float(c["score"])) <= 0.01 + 1e-9
                regs = relevant.get(c["construct_id"], [])
                r["relevant"] = bool(hit) and any(int(c["start"]) < re_ and rs < int(c["start"]) + int(hit[0].get("length", 1))
                                                  for rs, re_ in regs)
                if st == "observed":
                    r["epistemic_ok"] = False        # a PWM match is computational evidence, never observed binding
            elif kind == "context_value":
                ctx = contexts.get(c["context_id"], {})
                r["factual"] = c["field"] in ctx and ctx[c["field"]] == c["value"]
                r["relevant"] = r["factual"]
            elif kind == "measurement_value":
                ids = [x for x in cited if x in visible]
                r["factual"] = len(ids) == 1 and abs(float(visible[ids[0]]) - float(c["value"])) <= 0.005 + 1e-9
                r["relevant"] = bool(r["factual"])
                if r["cites_hidden_target"]:
                    r["factual"] = False
            elif kind == "linear_combination":
                ops, co = c["operands"], c["coefficients"]
                total = 0.0
                ok = isinstance(ops, list) and isinstance(co, list) and len(ops) == len(co) and len(ops) > 0
                if ok:
                    for o, k in zip(ops, co):
                        if isinstance(o, str) and o.startswith("prediction:"):
                            q = preds.get(o.split(":", 1)[1])
                            if q is None or q.get("point") is None:
                                ok = False
                                break
                            total += float(k) * float(q["point"])
                        elif o in visible and o not in hidden:
                            total += float(k) * float(visible[o])
                        else:
                            ok = False
                            break
                r["factual"] = ok and abs(total - float(c["result"])) <= 0.01 + 1e-9
                r["relevant"] = ok
            elif kind == "rule_application":
                r["factual"] = c["node_id"] in nodes and int(nodes[c["node_id"]]) == int(c["result"])
                r["relevant"] = c["node_id"] in nodes
            elif kind == "hypothesis":
                r["factual"] = None
                r["relevant"] = True
        except (TypeError, ValueError, KeyError):
            r["factual"] = False
        out.append(r)
    pol = gold.get("evidence_policy") or {}
    seq_kinds = {"substring", "edit_difference", "motif_score"}
    cov = {}
    if pol.get("request_sequence_claim"):
        cov["sequence"] = any(x["kind"] in seq_kinds and x.get("factual") and x.get("relevant") for x in out)
    if pol.get("request_context_claim"):
        cov["context"] = any(x["kind"] == "context_value" and x.get("factual") for x in out)
    if pol.get("request_computation_claim"):
        cov["computation"] = any(x["kind"] in ("linear_combination", "rule_application") and x.get("factual") for x in out)
    def rate(key):
        v = [x[key] for x in out if x[key] is not None]
        return (sum(1 for x in v if x) / len(v)) if v else None
    return {"claims": out, "n_claims": len(out), "n_schema_valid": sum(1 for x in out if x["schema_valid"]),
            "factual_rate": rate("factual"), "support_rate": rate("supported"), "relevance_rate": rate("relevant"),
            "epistemic_rate": rate("epistemic_ok"), "coverage": cov,
            "coverage_rate": (sum(cov.values()) / len(cov)) if cov else None,
            "cites_hidden_target": any(x.get("cites_hidden_target") for x in out)}


# ----------------------------------------------------------------------------------------- entry points

def score_record(answer_bytes, gold):
    if gold.get("scorer") != SCORER_ID:
        raise ValueError("gold is not a regmech_v1 record")
    parse_status, err, preds, perrs, claims, cerrs = parse_answer(answer_bytes, gold)
    if parse_status in ("absent", "invalid"):
        reward, loss, pstatus, det = 0.0, 1.0, "missing", {"failure": err}
    else:
        reward, loss, pstatus, det = _primary(gold, preds)
    evidence = _score_claims(gold, preds, claims) if parse_status in ("valid", "partial_components") else None
    pid = gold["primary_target_id"]
    primary_ok = pid in preds and preds[pid].get("point") is not None
    rec = {
        "schema_version": "regmech.score.v1", "scorer": SCORER_ID, "scorer_version": SCORER_VERSION,
        "episode_id": gold["episode_id"], "track": gold["track"], "answer_protocol": gold.get("answer_protocol", ANSWER_SCHEMA),
        "parse_status": parse_status, "parse_error": err, "prediction_status": pstatus,
        "prediction_errors": perrs, "claim_errors": cerrs,
        "predictions": {k: {"point": v.get("point"), "interval": v.get("interval"), "abstain": v.get("abstain", False)}
                        for k, v in sorted(preds.items())},
        "reward": float(reward), "loss": float(loss), "details": det, "evidence": evidence,
        "completed": parse_status != "absent",
        "valid_output": parse_status in ("valid", "partial_components"),
        "prediction_schema_valid": parse_status in ("valid", "partial_components") and not perrs,
        "evidence_schema_valid": parse_status in ("valid", "partial_components") and not cerrs and
                                 all(c["schema_error"] is None for c in claims),
        "primary_submitted": bool(primary_ok),
    }
    rec["complete_output_schema_valid"] = parse_status == "valid"
    return rec


REWARD_KEYS = ("reward", "valid_output", "completed", "prediction_schema_valid", "evidence_schema_valid",
               "complete_output_schema_valid", "primary_submitted")


def reward_fields(rec):
    """reward.json: always the same keys, all finite numbers (Harbor requires numeric values)."""
    return {k: float(rec[k]) if k == "reward" else (1.0 if rec[k] else 0.0) for k in REWARD_KEYS}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
