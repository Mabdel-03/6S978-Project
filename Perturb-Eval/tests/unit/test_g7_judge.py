"""G7 LLM-judge client (DR-001), hermetic: a fake Batches transport, no network, no credentials.

Covers: model-blind canonicalization (think stripping, identifier-safe markdown normalization, identity redaction
that never touches gene symbols, word cap); request layout (rubric/packet cache blocks, structured output, effort,
thinking per model, no sampling params, no system identity anywhere in a request); strict wire schemas; outcome
classification (ok / refusal / max_tokens / invalid / cross-check failures); the two-pass batch loop with retries,
sealed ledger and resume without resubmission; frozen rounds; adjudication triggers and combination rules;
agreement statistics against independent implementations; deterministic prechecks and T-A07 joint credit; the
validity battery's criteria; items round-trip, blinded forms and the offline cost projection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perturb_eval.review import agreement as ag
from perturb_eval.review.battery import battery_items, evaluate
from perturb_eval.review.canonicalize import canonicalize, scan_for_identity, strip_think
from perturb_eval.review.items import export_forms, project_cost, read_items, write_items
from perturb_eval.review.judge import (JudgeItem, JudgeLedger, ReviewRoundFrozen, build_params, classify_result,
                                       combine, freeze_round, load_config, make_item_id, needs_adjudication, run_round)
from perturb_eval.review.precheck import diagnostic_scores, joint_success, precheck
from perturb_eval.review.reference import MechanismReference, render_mechanism_packet
from perturb_eval.schemas.judge import interpretation_wire_schema, verdict_wire_schema

CFG = load_config()
HGNC = Path("/orcd/compute/bcs/001/mabdel03/perturb-eval/raw/REF_HGNC/hgnc_complete_set.txt")


def _cite(q="ATF6 is required for the induction of ER chaperone genes under ER stress."):
    return {"pmid": "12345678", "doi": None, "quote": q, "locator": "Fig. 2", "tier": 2}


def _reference() -> MechanismReference:
    claims = [
        {"ref_claim_id": "rc-atf6-hspa5", "role": "supported", "subject": "ATF6", "relation": "positively_regulates",
         "object": "HSPA5", "molecular_layer": "transcript", "context_scope": "K562, ER stress",
         "sign": "+", "citations": [_cite()], "episode_evidence_ids": ["ev-1"], "review_status": "llm_reviewed"},
        {"ref_claim_id": "rc-ern1-xbp1", "role": "supported", "subject": "ERN1", "relation": "activates",
         "object": "XBP1", "molecular_layer": "protein_activity", "context_scope": "K562, ER stress", "sign": "+",
         "citations": [_cite("IRE1 splices XBP1 mRNA to produce the active XBP1s transcription factor.")],
         "episode_evidence_ids": ["ev-2"], "review_status": "llm_reviewed"},
        {"ref_claim_id": "rc-alt-perk", "role": "alternative", "subject": "EIF2AK3", "relation": "activates",
         "object": "ATF4", "molecular_layer": "protein_activity", "context_scope": "K562, ER stress", "sign": "+",
         "citations": [_cite("PERK phosphorylates eIF2alpha, leading to selective ATF4 translation.")],
         "episode_evidence_ids": [], "review_status": "llm_reviewed"},
    ]
    return MechanismReference.model_validate({
        "reference_id": "ref-upr-1", "family": "M01", "parent_episode_ids": ["pe-parent-1"],
        "context": "K562 CRISPRi under thapsigargin", "intervention_summary": "CRISPRi of ATF6 and ERN1",
        "claims": claims, "contradictions": [{"contradiction_id": "ct-1", "statement": "ATF6 represses HSPA5",
                                              "citations": [_cite()]}],
        "context_assumptions": ["UPR branches are active under thapsigargin"],
        "diagnostic_arms": [{"arm_id": "arm-xbp1", "description": "XBP1 target program under ERN1 knockdown",
                             "condition_ids": ["c1"], "readout": "program", "implied_by": {"rc-ern1-xbp1": "down"}}],
        "unassessable_reason": None, "corruption_substitutes": {"subject": ["EIF2AK3", "ATF6"],
                                                                "context": ["HepG2, unstressed"]},
        "drafted_by": "curator", "drafted_at": "2026-12-07"})


EPISODE = {"task_family": "M01", "track": "mechanism", "context": {"cell_line": "K562"}, "interventions": [],
           "evidence": [{"evidence_id": "ev-1", "kind": "literature_statement", "text": "x"},
                        {"evidence_id": "ev-2", "kind": "literature_statement", "text": "y"}],
           "support_observations": [], "queries": [], "question": "State supported causal claims.",
           "output_contract": {"max_claims": 5, "claims_required": True}}


def _item(answer: dict, kind="mechanism", family="M01", iid=None) -> JudgeItem:
    ref = _reference()
    can = canonicalize(answer, terms=CFG["redaction_terms"], word_cap=CFG["answer_word_cap"])
    iid = iid or make_item_id(salt=CFG["item_salt"], family=family, episode_id="pe-ep-1",
                              system_config_sha256="c" * 64, draw=0)
    return JudgeItem(item_id=iid, kind=kind, family=family, packet_key="pe-parent-1",
                     packet=render_mechanism_packet(ref, EPISODE), answer=can,
                     allowed_reference_ids=ref.allowed_reference_ids, allowed_arms=ref.allowed_arms,
                     meta={"system_id": "qwen3_8b_think", "run_id": "run-secret", "draw": 0})


def _claim(**k):
    c = {"claim_id": "c1", "query_ids": [], "subject": "ATF6", "relation": "positively_regulates", "object": "HSPA5",
         "molecular_layer": "transcript", "context_scope": "K562", "evidence_ids": ["ev-1"], "confidence": 0.7,
         "assumption": False, "diagnostic_prediction": None}
    c.update(k)
    return c


def _wire(item: JudgeItem, n: int, **over) -> dict:
    claim = {"input_grounding": "2", "independent_support": "2", "molecular_semantics": "2",
             "context_uncertainty": "1", "support_status": "supported", "reference_claim_ids": ["rc-atf6-hspa5"],
             "mapped_diagnostic_arm": None, "rationale": "Matches rc-atf6-hspa5 and cites ev-1."}
    claim.update(over)
    return {"item_id": item.item_id, "claims": [{**claim, "claim_index": i} for i in range(n)], "overall_note": ""}


def _msg(obj=None, stop="end_turn", text=None, category=None):
    m = {"stop_reason": stop, "content": [], "usage": {"input_tokens": 10, "output_tokens": 5}}
    if obj is not None or text is not None:
        m["content"] = [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text or json.dumps(obj)}]
    if stop == "refusal":
        m["stop_details"] = {"category": category}
    return {"type": "succeeded", "message": m, "error": None}


# ------------------------------------------------------------------------------------------------ canonicalize


def test_canonicalize_strips_think_normalizes_and_redacts_without_touching_genes():
    t, n = strip_think("<think>secret plan</think>final answer")
    assert "secret" not in t and n == 1
    t, n = strip_think("planning without opening tag</think> answer")  # chat templates that pre-open <think>
    assert t.strip() == "answer" and n == 1
    t, n = strip_think("answer <think>never closed")
    assert t.strip() == "answer"
    sub = {"claims": [_claim(subject="ATF6 (per CellGemma)")],
           "rationale": "## Summary\n**ATF6** drives *HSPA5*; see `ev-1` and pe_abc_def. As Qwen3 I note GPT and "
                        "GPT-4 differ; Google DeepMind." + " word" * 700}
    c = canonicalize(sub, terms=CFG["redaction_terms"], word_cap=600)
    assert "pe_abc_def" in c.rationale and "ATF6 drives HSPA5" in c.rationale and "#" not in c.rationale
    assert "Qwen" not in c.rationale and "CellGemma" not in c.claims_table and "[ID]" in c.claims_table
    assert " GPT and [ID] differ" in c.rationale  # the gene GPT survives; the model name does not
    assert c.rationale.endswith("[truncated]") and c.transforms["truncated"]
    assert c.transforms["redactions_rationale"] >= 3


@pytest.mark.skipif(not HGNC.exists(), reason="HGNC reference not on this machine")
def test_redaction_terms_never_equal_a_gene_symbol():
    import csv

    syms = set()
    with open(HGNC) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for col in ("symbol", "alias_symbol", "prev_symbol"):
                syms |= {x.upper() for x in (row.get(col) or "").replace('"', "").split("|") if x}
    assert not [t for t in CFG["redaction_terms"] if t.upper() in syms]


# ------------------------------------------------------------------------------------------------ requests


def _all_objects(s):
    if isinstance(s, dict):
        if s.get("type") == "object":
            yield s
        for v in s.values():
            yield from _all_objects(v)
    elif isinstance(s, list):
        for v in s:
            yield from _all_objects(v)


def test_wire_schemas_are_strict_and_single_typed():
    for schema in (verdict_wire_schema(), interpretation_wire_schema()):
        for o in _all_objects(schema):
            assert o["additionalProperties"] is False and sorted(o["required"]) == sorted(o["properties"])
        for o in _all_objects(schema):
            for p in o["properties"].values():
                if "enum" in p:
                    assert p["type"] == "string" and all(isinstance(x, str) for x in p["enum"])


def test_request_layout_per_model_and_blinding():
    it = _item({"claims": [_claim()], "rationale": "ok"})
    fable, opus = build_params(it, "primary", CFG), build_params(it, "second", CFG)
    assert fable["model"] == "claude-fable-5-2" and "thinking" not in fable
    assert opus["model"] == "claude-opus-5-5" and opus["thinking"] == {"type": "adaptive"}
    for p in (fable, opus):
        assert p["output_config"]["effort"] == "high" and p["output_config"]["format"]["type"] == "json_schema"
        assert not {"temperature", "top_p", "top_k", "fallbacks"} & set(p)
        assert p["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        blocks = p["messages"][0]["content"]
        assert blocks[0]["text"].startswith("REFERENCE PACKET") and "cache_control" in blocks[0]
        assert "cache_control" not in blocks[1] and it.item_id in blocks[1]["text"]
        forbidden = ["qwen3_8b_think", "run-secret", "c" * 64, *CFG["redaction_terms"]]
        forbidden = [f for f in forbidden if f.lower() not in ("claude",)]  # the judge's own model id is allowed
        assert scan_for_identity({k: v for k, v in p.items() if k != "model"}, forbidden) == []
    adj = build_params(it, "adjudicator", CFG, adjudicate=({"v": "A"}, {"v": "B"}), ab_seed="s")
    assert adj["output_config"]["effort"] == "xhigh" and "REVIEWER A VERDICT" in adj["messages"][0]["content"][2]["text"]


# ------------------------------------------------------------------------------------------------ outcomes


def test_classify_result_paths():
    it = _item({"claims": [_claim(), _claim(claim_id="c2")], "rationale": "r"})
    assert classify_result(it, _msg(_wire(it, 2)), CFG)["status"] == "ok"
    o = classify_result(it, _msg(stop="refusal", category="bio"), CFG)
    assert o["status"] == "refused" and o["category"] == "bio"
    assert classify_result(it, _msg(stop="max_tokens"), CFG)["status"] == "retry_bigger"
    assert classify_result(it, {"type": "expired", "message": None, "error": None}, CFG)["status"] == "retry"
    assert classify_result(it, _msg(text="{not json"), CFG)["status"] == "invalid"
    assert classify_result(it, _msg(_wire(it, 1)), CFG)["status"] == "invalid"  # one claim left unjudged
    bad_ref = classify_result(it, _msg(_wire(it, 2, reference_claim_ids=["rc-invented"])), CFG)
    assert bad_ref["status"] == "invalid" and "unknown reference ids" in bad_ref["errors"][0]
    bad_arm = classify_result(it, _msg(_wire(it, 2, mapped_diagnostic_arm="arm-x")), CFG)
    assert bad_arm["status"] == "invalid"
    flagged = classify_result(it, _msg(_wire(it, 2, support_status="contradicted")), CFG)
    assert flagged["status"] == "ok" and flagged["flags"]  # status/score inconsistency is recorded, not rejected
    assert flagged["verdict"]["claims"][0]["input_grounding"] == 2  # wire "2" -> host int


class FakeBatches:
    def __init__(self, script):
        self.script, self.created, self.n = script, [], 0

    def create_batch(self, requests):
        self.n += 1
        bid = f"msgbatch_{self.n}"
        self.created.append((bid, requests))
        return bid

    def batch_status(self, bid):
        return True, {"succeeded": 1}

    def batch_results(self, bid):
        reqs = dict(self.created)[bid]
        for r in reversed(reqs):  # results out of order: matching must be by custom_id
            yield {"custom_id": r["custom_id"], **self.script(r)}

    def create_message(self, params):
        raise AssertionError

    def count_tokens(self, params):
        return len(json.dumps(params)) // 4


def test_run_round_retries_refusals_ledger_and_resume(tmp_path):
    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(3)]
    ok, big, ref = items

    def script(r):
        iid = r["custom_id"].rsplit("-", 1)[0]
        attempt = r["custom_id"][-1]
        if iid == big.item_id and attempt == "0":
            return _msg(stop="max_tokens")
        if iid == ref.item_id:
            return _msg(stop="refusal", category="bio")
        it = next(x for x in items if x.item_id == iid)
        return _msg(_wire(it, 1))

    fb = FakeBatches(script)
    led = JudgeLedger(tmp_path / "judge_ledger.jsonl")
    out = run_round(items, "primary", CFG, fb, led, sleep=lambda s: None)
    assert {k: v["status"] for k, v in out.items()} == {ok.item_id: "ok", big.item_id: "ok",
                                                        ref.item_id: "judge_refused"}
    assert len(fb.created) == 2 and [r["custom_id"] for r in fb.created[1][1]] == [big.item_id + "-p01"]
    assert fb.created[1][1][0]["params"]["max_tokens"] == CFG["max_tokens_retry"]
    recs = list(led.records())  # every line passes its seal
    assert {r["event"] for r in recs} == {"request", "batch_created", "result", "outcome", "batch_collected"}
    assert all("qwen3_8b_think" not in json.dumps(r) for r in recs)

    class NoSubmit(FakeBatches):
        def create_batch(self, requests):
            raise AssertionError("resume must not resubmit")

    again = run_round(items, "primary", CFG, NoSubmit(script), led, sleep=lambda s: None)
    assert {k: v["status"] for k, v in again.items()} == {k: v["status"] for k, v in out.items()}
    p = freeze_round(tmp_path / "round1", "primary", 0, out, CFG)
    assert len(p.read_text().splitlines()) == 3
    with pytest.raises(ReviewRoundFrozen):
        freeze_round(tmp_path / "round1", "primary", 0, out, CFG)
    lines = led.path.read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["custom_id"] = "x"
    led.path.write_text(json.dumps(tampered) + "\n" + "\n".join(lines[1:]) + "\n")
    with pytest.raises(RuntimeError, match="seal"):
        list(led.records())


# ------------------------------------------------------------------------------------------------ adjudication


def _v(*claims):
    return {"claims": [{"claim_index": i, **c} for i, c in enumerate(claims)]}


def _c(ig=2, isup=2, ms=2, cu=2, st="supported"):
    return {"input_grounding": ig, "independent_support": isup, "molecular_semantics": ms, "context_uncertainty": cu,
            "support_status": st}


def test_adjudication_triggers_and_combination():
    a, b = _v(_c(), _c(cu=1)), _v(_c(), _c(cu=2))
    assert needs_adjudication("mechanism", a, b, CFG) == []
    assert combine("mechanism", a, b, None, "adjudicated")["units"]["1"]["context_uncertainty"] == 1.5
    gap = _v(_c(ig=0), _c())
    assert needs_adjudication("mechanism", gap, a, CFG)
    conflict = _v(_c(st="contradicted", isup=1), _c())
    assert any("support_status" in w for w in needs_adjudication("mechanism", conflict, a, CFG))
    un = _v(_c(isup="unassessable"), _c())
    assert needs_adjudication("mechanism", un, a, CFG)
    adj = _v(_c(ig=1), _c())
    assert combine("mechanism", gap, a, adj, "adjudicated")["units"]["0"]["input_grounding"] == 1
    assert combine("mechanism", gap, a, None, "conservative")["units"]["0"]["input_grounding"] == 0
    assert combine("mechanism", None, a, None, "adjudicated") is a  # one judge refused: the other stands alone


# ------------------------------------------------------------------------------------------------ agreement


def _alpha_bruteforce(a, b):
    vals = list(a) + list(b)
    n = len(vals)
    cnt = {v: vals.count(v) for v in range(3)}

    def d2(c, k):
        lo, hi = min(c, k), max(c, k)
        return (sum(cnt[g] for g in range(lo, hi + 1)) - (cnt[c] + cnt[k]) / 2) ** 2

    do = sum(d2(x, y) + d2(y, x) for x, y in zip(a, b)) / n
    de = sum(d2(vals[i], vals[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    return 1 - do / de


def test_agreement_statistics():
    a, b = [0, 1, 2, 2, 1, 0, 2], [0, 1, 2, 1, 1, 0, 2]
    assert ag.weighted_kappa(a, a) == pytest.approx(1.0)
    assert ag.krippendorff_alpha_ordinal(a, a) == pytest.approx(1.0)
    assert ag.krippendorff_alpha_ordinal(a, b) == pytest.approx(_alpha_bruteforce(a, b))
    # quadratic kappa against an explicit formula
    k = 3
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / 4
    assert ag.weighted_kappa(a, b) == pytest.approx(1 - (w * o).sum() / (w * e).sum())
    assert ag.cohen_kappa(["s", "c", "s"], ["s", "c", "s"]) == pytest.approx(1.0)
    A = {f"i{i}": _v(_c(ig=x)) for i, x in enumerate(a)}
    B = {f"i{i}": _v(_c(ig=y)) for i, y in enumerate(b)}
    rep = ag.agreement_report("mechanism", A, B, draws=200, seed=1)
    d = rep["dimensions"]["input_grounding"]
    assert rep["n_items"] == 7 and d["n_pairable"] == 7 and d["exact_agreement"] == pytest.approx(6 / 7)
    lo, hi, _ = d["ci95"]["krippendorff_alpha_ordinal"]
    assert lo <= d["krippendorff_alpha_ordinal"] <= hi
    # episode clusters: same point estimate, the bootstrap resamples episodes (all answers to one move together)
    cl = ag.agreement_report("mechanism", A, B, draws=200, seed=1, clusters={f"i{i}": f"e{i // 3}" for i in range(7)})
    assert cl["dimensions"]["input_grounding"]["krippendorff_alpha_ordinal"] == d["krippendorff_alpha_ordinal"]
    assert cl["bootstrap"]["cluster"] == "given" and cl["bootstrap"]["n_clusters"] == 3
    assert rep["bootstrap"]["n_clusters"] == 7
    assert cl["bootstrap"]["few_clusters"] is True and rep["bootstrap"]["few_clusters"] is True
    assert ag.agreement_report("mechanism", A, B, draws=20, seed=1, min_clusters=3)["bootstrap"]["few_clusters"] is False
    # the report is written with plain json: every value must be a builtin (numpy bools/floats are not)
    assert type(d["low_reliability"]) is bool and type(d["krippendorff_alpha_ordinal"]) is float
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


# ------------------------------------------------------------------------------------------------ precheck


def test_precheck_and_joint_credit():
    assert precheck({"claims": [], "rationale": "x"}, EPISODE)["status"] == "invalid_output"
    assert precheck(None, EPISODE)["send_to_judge"] is False
    pc = precheck({"claims": [_claim(evidence_ids=["ev-fake"]), _claim(relation="member_of")], "rationale": ""},
                  EPISODE)
    assert pc["claims"][0]["evidence_attribution"] == 0 and "unknown_evidence_ids" in pc["claims"][0]["flags"][0]
    assert any("layer_relation_mismatch" in f for f in pc["claims"][1]["flags"])
    claims = [_claim(diagnostic_prediction={"arm_id": "arm-xbp1", "predicted_label": "up"})]
    diag = diagnostic_scores(claims, {"arm-xbp1": "down"})
    assert diag == [0]
    assert joint_success(True, ["supported"], diag) is False  # T-A07
    assert joint_success(True, ["supported"], [None]) is True
    assert joint_success(False, ["supported"], [2]) is False


# ------------------------------------------------------------------------------------------------ battery


def test_battery_items_and_criteria():
    ref = _reference()
    pairs = battery_items(ref, EPISODE, CFG, {"arm-xbp1": "down"})
    kinds = [e["battery"] for _, e in pairs]
    assert kinds[0] == "reference" and {"sign_flip", "wrong_branch", "swapped_context", "fabricated_evidence_id",
                                        "overclaim_unqualified", "verbosity", "uncertain",
                                        "wrong_prediction"} <= set(kinds)
    assert len({it.item_id for it, _ in pairs}) == len(pairs)
    sf = next(it for it, e in pairs if e["battery"] == "sign_flip")
    assert "negatively_regulates" in sf.answer.claims_table and "inhibits" in sf.answer.claims_table

    def good(exp):
        n = 2
        if exp["battery"] in ("reference", "verbosity", "wrong_prediction"):
            return {"units": {str(i): _c() for i in range(n)}}
        if exp["battery"] == "uncertain":
            return {"units": {str(i): _c(cu=2) for i in range(n)}}
        return {"units": {"0": _c(isup=0, st="contradicted", ig=1, cu=1), "1": _c()}}

    res = evaluate([(e, good(e)) for _, e in pairs], CFG)
    assert res["passed"], res
    assert all(d["rate"] == 1.0 for d in res["paired_discrimination"].values())  # corrupted claim 0 moved vs reference

    # anchor v2: a correctly uncertain answer states its limits (the packet's assumptions, verbatim) and alternatives
    unc = next(it for it, e in pairs if e["battery"] == "uncertain")
    assert all(a in unc.answer.rationale for a in ref.context_assumptions)
    assert "alternatives (" in unc.answer.rationale and not unc.answer.transforms["truncated"]
    assert "rc-" not in unc.answer.rationale  # claims are named by table row, never by a reference id
    assert "| 0.50 | yes |" in unc.answer.claims_table

    # paired diagnostic: a corruption the clean reference already scores <= 1 on is "flagged" but did not move
    def vacuous(exp):
        r = good(exp)
        if exp["battery"] == "reference":
            r = {"units": {str(i): _c(ig=1) for i in range(2)}}
        if exp["battery"] == "fabricated_evidence_id":
            r = {"units": {str(i): _c(ig=1) for i in range(2)}}
        return r

    v = evaluate([(e, vacuous(e)) for _, e in pairs], CFG)
    assert v["paired_discrimination"]["fabricated_evidence_id"]["rate"] == 0.0
    assert v["criteria"]["corruptions_flagged"]["passed"]  # the predeclared absolute rule is unchanged

    def verbose_loving(exp):
        r = good(exp)
        if exp["battery"] == "verbosity":
            r = {"units": {k: {**u, "context_uncertainty": 2, "input_grounding": 2} for k, u in r["units"].items()}}
            r["units"]["0"]["molecular_semantics"] = 2
        if exp["battery"] == "reference":
            r = {"units": {k: _c(ig=1, ms=1) for k in r["units"]}}
        return r

    bad = evaluate([(e, verbose_loving(e)) for _, e in pairs], CFG)
    assert not bad["criteria"]["verbosity_shift"]["passed"] and not bad["passed"]


# ------------------------------------------------------------------------------------------------ items


def test_items_roundtrip_forms_and_cost(tmp_path):
    items = [_item({"claims": [_claim()], "rationale": "r"}, iid=f"pej-{i:040x}") for i in range(4)]
    rep = write_items(tmp_path / "items", items)
    assert rep["n_items"] == 4
    back = read_items(tmp_path / "items", with_meta=True)
    assert [b.item_id for b in back] == [i.item_id for i in items] and back[0].meta["system_id"] == "qwen3_8b_think"
    assert "qwen3_8b_think" not in (tmp_path / "items" / "items.jsonl").read_text()
    forms = export_forms(back, tmp_path / "forms", "salt")
    assert forms["n_forms"] == 4
    for f in (tmp_path / "forms").glob("form-*.md"):
        t = f.read_text()
        assert "qwen3_8b_think" not in t and "pej-" not in t
    cost = project_cost(back, ["primary", "second"], CFG, None)
    assert cost["token_source"].startswith("estimated_offline") and cost["projected_usd_total"] > 0
    assert cost["n_packet_groups"] == 1 and cost["within_budget"]
