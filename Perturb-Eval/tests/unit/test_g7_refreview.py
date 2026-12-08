"""DR-051 reference review against cached abstracts, hermetic: no network, a fake transport.

Covers: abstract extraction from PubMed XML (labels, entities, whitespace); the packet carries every quote and every
cited source and nothing about any model answer; validation (coverage of every statement, revise needs wording,
reference id); the overlay rule (keep -> llm_reviewed, otherwise unassessable; contradictions not kept dropped;
hash-bound to the frozen reference) and its write-once seal.
"""

from __future__ import annotations

import json

import pytest

from perturb_eval.review import refreview as RR
from perturb_eval.review.judge import load_config
from perturb_eval.review.reference import render_mechanism_packet

from test_g7_judge import EPISODE, _reference

CFG = load_config()
XML = """<?xml version="1.0" ?><PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID><Article>
<ArticleTitle>ATF6 and the  UPR.</ArticleTitle><Abstract><AbstractText Label="BACKGROUND">ER stress &amp; UPR.</AbstractText>
<AbstractText>ATF6 is required for the induction of ER chaperone genes under ER stress.  IRE1 splices XBP1 mRNA to
produce the active XBP1s transcription factor. PERK phosphorylates eIF2alpha, leading to selective ATF4 translation.
</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def _src(tmp_path):
    p = tmp_path / "12345678.xml"
    p.write_text(XML)
    return [RR.abstract_of(p)]


def _review(ref, rec="keep", drop=None, wording=None):
    checks = [{"reference_claim_id": i, "span_status": "verbatim", "semantic_status": "consistent",
               "recommendation": rec if i == "rc-ern1-xbp1" else "keep", "revised_wording": wording, "note": "ok"}
              for i in RR.statement_ids(ref) if i != drop]
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(
        {"reference_id": ref.reference_id, "checks": checks})}]}


def test_abstract_and_packet(tmp_path):
    s = _src(tmp_path)[0]
    assert s["title"] == "ATF6 and the UPR."
    assert s["abstract"].startswith("BACKGROUND: ER stress & UPR. ATF6 is required")
    ref = _reference()
    pk = RR.review_packet(ref, [s])
    for c in ref.claims:
        for x in c.citations:
            assert x.quote in pk and x.quote in s["abstract"]
    assert "PMID:12345678" in pk and "ct-1" in pk
    p = RR.build_params(ref, [s], CFG)
    assert "tools" not in p and p["model"] == CFG["reference_reviewer"]["model"]
    assert p["output_config"]["format"]["schema"]["required"] == ["reference_id", "checks"]


def test_validate_and_overlay(tmp_path, monkeypatch):
    ref = _reference()
    v, errs = RR.validate(ref, _review(ref))
    assert v is not None and not errs
    assert RR.validate(ref, _review(ref, drop="ct-1"))[1]  # every statement must be checked
    assert RR.validate(ref, _review(ref, rec="revise"))[1]  # revise needs wording
    assert RR.validate(ref, {"stop_reason": "refusal", "content": []})[1]

    v, _ = RR.validate(ref, _review(ref, rec="revise", wording="ERN1 is required for XBP1 splicing"))
    st = {c["reference_claim_id"]: RR.effective_status(c) for c in v["checks"]}
    assert st["rc-ern1-xbp1"] == "unassessable" and st["rc-atf6-hspa5"] == "llm_reviewed"
    ov = {"references": {ref.reference_id: {"reference_sha256": ref.sha256(), "effective_status":
                                            {**st, "ct-1": "unassessable"}}}}
    judged = RR.apply_overlay(ref, ov)
    assert {c.ref_claim_id: c.review_status for c in judged.claims}["rc-ern1-xbp1"] == "unassessable"
    assert judged.contradictions == []
    pk = render_mechanism_packet(judged, EPISODE)
    assert "rc-ern1-xbp1" in pk.split("CLAIMS THE REFERENCE CANNOT RESOLVE")[1]
    with pytest.raises(RuntimeError):  # bound to the frozen reference's hash
        RR.apply_overlay(ref, {"references": {ref.reference_id: {"reference_sha256": "0" * 64,
                                                                 "effective_status": st}}})


def test_i02_reference_from_gold_and_hgnc(tmp_path):
    from perturb_eval.review.collect import hgnc_table, i02_reference

    p = tmp_path / "hgnc.txt"
    p.write_text("hgnc_id\tsymbol\tname\tgene_group\n"
                 "HGNC:14278\tMRPL13\tmitochondrial ribosomal protein L13\tLarge subunit mitochondrial ribosomal proteins\n")
    g = {"episode_id": "pe-x", "queries": [
        {"query_id": "q01", "categorical_label": "Large subunit mitochondrial ribosomal proteins", "strata": {}},
        {"query_id": "q02", "cluster_id": "I02:HGNC:14278", "strata": {}}]}
    text, rid = i02_reference(g, hgnc_table(p))
    assert rid == "i02-ref-HGNC:14278"
    assert "Reference process class: Large subunit mitochondrial ribosomal proteins" in text and "MRPL13" in text
    with pytest.raises(ValueError):
        i02_reference({**g, "queries": [g["queries"][0], {**g["queries"][1], "cluster_id": "I02:HGNC:1"}]},
                      hgnc_table(p))
