"""G4 I01 (PerturbQA GSE interpretation): ROUGE-1 recall equals torchmetrics on a fixture; the GSE inventory and its
locked checksums are hard-stop checked; public episodes carry member genes but never the annotation; gold validates
with truth_type curated_annotation; the verifier scores the compatibility metric, enforces the output contract
(contract failures are 0 and not judge-eligible) and the oracle scores 1.0 (T-H02)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.scoring.metrics import rouge1_recall_perturbqa, rouge_tokens
from perturb_eval.tasks.build import private_roots
from perturb_eval.tasks.interpretation import (EXPECTED_ANNOTATED, EXPECTED_TOTAL, GSE_FILES, InventoryMismatch,
                                               gold_i01, labels_by_key, load_groups, member_index, public_i01)
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "i01_rouge1_parity.json"
RES = {"METTL3": "HGNC:17563", "METTL14": "HGNC:29330", "ZC3H13": "HGNC:20368"}
SYM = {v: k for k, v in RES.items()}


def test_rouge1_recall_matches_torchmetrics_fixture():
    d = json.loads(FIX.read_text())
    assert "torchmetrics" in d["generator"] and len(d["pairs"]) >= 20
    for x in d["pairs"]:
        assert rouge1_recall_perturbqa(x["pred"], x["true"]) == x["rouge1_recall"], x
    assert rouge_tokens("Unfolded-protein  response!") == ["unfolded", "protein", "response"]


def _gse_dir(tmp_path: Path, n_ann=None) -> tuple[Path, dict[str, str]]:
    n_ann = n_ann or EXPECTED_ANNOTATED
    d = tmp_path / "ds"
    d.mkdir(parents=True)
    locked = {}
    for kind, fname in GSE_FILES.items():
        groups = []
        for i in range(EXPECTED_TOTAL[kind]):
            lab = f"{kind} process {i}" if i < n_ann[kind] else None
            genes = ["METTL3", "METTL14", "ZC3H13", "NOTAGENE1"] if i == 0 else [f"G{kind}{i}a", f"G{kind}{i}b"]
            groups.append({"genes": genes, "label": lab})
        (d / fname).write_text(json.dumps(groups))
        locked[fname] = hashlib.sha256((d / fname).read_bytes()).hexdigest()
    return d, locked


def test_inventory_and_lock_are_hard_stops(tmp_path):
    d, locked = _gse_dir(tmp_path)
    g = load_groups(d, locked)
    assert sum(1 for x in g["pert"] if x["label"]) == 52 and sum(1 for x in g["gene"] if x["label"]) == 25
    with pytest.raises(InventoryMismatch, match="sha256"):
        load_groups(d, {**locked, GSE_FILES["pert"]: "0" * 64})
    d2, locked2 = _gse_dir(tmp_path / "b", {"pert": 51, "gene": 25})
    with pytest.raises(InventoryMismatch, match="annotated"):
        load_groups(d2, locked2)


def _tests_dir(tmp: Path, ep: Episode, gold: Gold) -> Path:
    t = tmp / "tests"
    t.mkdir(parents=True)
    (t / "episode.json").write_bytes(canonical_bytes(ep))
    (t / "gold.json").write_bytes(canonical_bytes(gold))
    (t / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                "scorer_version": SCORER_VERSION}))
    return t


def _grade(tmp: Path, ep: Episode, gold: Gold, sub: dict, name: str) -> tuple[dict, dict]:
    t = _tests_dir(tmp / name, ep, gold)
    art = tmp / name / "art"
    art.mkdir()
    b = submission_bytes(sub)
    (art / "submission.json").write_bytes(b)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(b, ep)))
    r = grade(t, art, tmp / name / "v")
    return r, json.loads((tmp / name / "v" / "metrics.json").read_text())


def test_episode_gold_scoring_and_oracle(tmp_path):
    d, locked = _gse_dir(tmp_path)
    groups = load_groups(d, locked)
    rows = member_index(groups, RES.get)
    assert len(rows) == 77 and {r["kind"] for r in rows} == {"pert", "gene"}
    assert all("label" not in r for r in rows)
    labels = labels_by_key(groups)
    row = rows[0]
    assert row["members"] == ["METTL3", "METTL14", "ZC3H13", "NOTAGENE1"] and row["n_unmapped"] == 1
    rec = public_i01(row, SYM.get)
    ep = Episode.model_validate(rec.episode)
    blob = canonical_bytes(ep).decode()
    assert labels[row["group_key"]] not in blob and "process 0" not in blob
    assert "HGNC:17563" in blob and "NOTAGENE1 [no HGNC match" in blob
    q = ep.queries[0]
    assert q.prediction_kind.value == "free_explanation" and q.readout.kind == "set"
    assert ep.track.value == "interpretation" and ep.output_contract.rationale_max_words == 200
    gold = Gold.model_validate(gold_i01(rec, labels[row["group_key"]]))
    assert gold.truth_type.value == "curated_annotation" and gold.provenance.partition == "test"
    assert gold.queries[0].strata["exposure"].startswith("development_exposed")

    r, m = _grade(tmp_path, ep, gold, oracle_submission(ep, gold), "oracle")
    assert r["reward"] == 1.0 and m["reward_scope"] == "compatibility_diagnostic"
    assert m["per_query"][0]["rubric"] == "pending_judge" and m["per_query"][0]["judge_eligible"] is True

    base = {"schema_version": ep.schema_version, "episode_id": ep.episode_id, "claims": [], "profile_artifacts": []}
    ans = {"query_id": "q01", "prediction_kind": "free_explanation", "effect_scale": "categorical"}
    sub = {**base, "answers": [{**ans, "label": "mRNA methylation by METTL3 complex"}],
           "rationale": "METTL3 and METTL14 form the m6A writer; ZC3H13 is an adaptor."}
    r, m = _grade(tmp_path, ep, gold, sub, "partial")
    assert r["reward"] == pytest.approx(rouge1_recall_perturbqa("mRNA methylation by METTL3 complex", "pert process 0"))
    long = " ".join(["word"] * 33)
    for name, s_, code in (("cap", {**base, "answers": [{**ans, "label": long}], "rationale": "x"},
                            "summary_over_word_cap"),
                           ("norat", {**base, "answers": [{**ans, "label": "pert process"}]}, "missing_rationale"),
                           ("empty", {**base, "answers": [{**ans, "label": "  "}], "rationale": "x"},
                            "missing_explanation"),
                           ("abst", {**base, "answers": [{**ans, "abstain": True}], "rationale": "x"}, "abstained")):
        r, m = _grade(tmp_path, ep, gold, s_, name)
        assert r["reward"] == 0.0 and m["per_query"][0]["status"] == code
        assert m["per_query"][0]["judge_eligible"] is False


def test_public_phase_cannot_read_gse_or_pertreason(tmp_path):
    roots = {str(p) for p in private_roots(tmp_path)}
    assert str(tmp_path / "raw" / "D01" / "perturbqa_datasets") in roots
    assert str(tmp_path / "raw" / "D07") in roots
