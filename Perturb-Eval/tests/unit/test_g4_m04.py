"""G4 M04 (PertReasonQA reference replication): the allowlist parser accepts a release-format record only when the
template re-creates the prompt byte-for-byte (a tampered prompt is rejected); public episodes contain only allowlisted
fields, re-create the native prompt from public bytes alone, and never contain the label or (no_path) a reference
edge; dev reconstruction uses label-free thresholds and excludes ambiguous levels; gold validates; the verifier scores
class correctness (oracle 1.0) and attaches the reference-path overlap diagnostic; lineage links map items to our
conditions and partitions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.scoring.metrics import reference_path_overlap
from perturb_eval.tasks import pertreason as pr
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

EX = '[[\\"A\\", \\"inhibits\\", \\"B\\"], [\\"B\\", \\"activates\\", \\"C\\"], [\\"C\\", \\"regulates\\", \\"D\\"]]'
RES = {"GENEA": "HGNC:1", "GENEB": "HGNC:2", "GENEC": "HGNC:3", "GENED": "HGNC:4"}
SYM = {v: k for k, v in RES.items()}


def _prompt(variant: str) -> str:
    """Hand-written in the release's format (independent of ``render_native``)."""
    head = ("You are an expert biologist. Your goal is to determine: Is the expression of GENED up, down, or "
            "unchanged after genetic perturbation CRISPRi knockdown of GENEA in hepg2?\n")
    instr = ("Answer the question based on the context. You must reason using your own knowledge on the biological "
             "pathway that connects the perturbation to the effect gene.\n") if variant == "no_path" else (
        "Answer the question based on the context and the retrieved knowledges. Note that the retrieved knowledges "
        "may contain irrelevant information. Focus only on pathways that causally connect the perturbation to the "
        "effect gene.\n")
    body = ("\n## Task Information\n- **Cell Type:** hepg2\n- **Perturbation (genetic):** CRISPRi knockdown of GENEA "
            "(CRISPRi represses GENEA)\n- **Effect Gene:** GENED\n\n## Basal Expression Context\nThe basal gene "
            "expression levels in the pathway are:\n- GENEB: medium\n- GENED: low\n- GENEA: low\n")
    kg = ("\n## Retrieved Knowledges\n- GENEA activates GENEB\n- GENEB inhibits GENED\n- GENEA regulates GENEC\n"
          if variant != "no_path" else "")
    q = ("\n## Question\nIs the expression of GENED up, down, or unchanged after the genetic perturbation CRISPRi "
         "knockdown of GENEA in hepg2? Answer with either \"up\", \"down\", or \"unchanged\".\nPlease reason step by "
         "step. Structure your response in exactly 3 blocks:\n1. <thinking>Your step-by-step biological reasoning "
         "here.</thinking>\n2. <answer>up</answer> OR <answer>down</answer> OR <answer>unchanged</answer>\n3. "
         f"<triplet>A JSON list of causal edges from your reasoning, e.g., {EX}. Entities must come from this set: "
         '["GENEA", "GENEB", "GENED"].</triplet>')
    return head + instr + body + kg + q


REF = [["GENEA", "activates", "GENEB"], ["GENEB", "inhibits", "GENED"]]


def _record(variant: str) -> dict:
    return {"id": "hepg2_GENEA_GENED", "label": "up", "pert_type": "genetic", "prompt": _prompt(variant),
            "input": {"cell_type": "hepg2", "split_pert": "ood_test", "split_cell": "id", "pert": "GENEA",
                      "gene": "GENED", "task": "3way"},
            "output": {"reasoning_id": 0, "triplets_ref": REF,
                       "triplets_cell_cond": [["GENEA", "activates", "GENEB"], ["GENEB", "inhibits", "GENED"],
                                              ["GENEA", "regulates", "GENEC"]],
                       "triplets_uncond": REF + [["GENEA", "regulates", "GENEX"]]},
            "basal_context": {"GENEA": 0.1, "GENEB": 0.8, "GENED": 0.2, "GENEX": 0.5}, "data_type": "reasoning"}


ROW = {"fold": "geneticRNv3|cell_id|pert_ood_test", "family": "geneticRNv3", "split_cell": "id",
       "split_pert": "ood_test", "source_file": "x.jsonl", "orig_id": "hepg2_GENEA_GENED", "partition": "test",
       "prompt_reconstructed": False, "lineage": {"source": "D03", "exposure": ["development_exposed:target_exact"]}}


def test_fold_names_and_template_roundtrip():
    fo = pr.fold_of("prqa_s_genetic_combo-split_cell_id-split_pert_ood_test-task_3way_01.jsonl")
    assert fo["fold"] == "s_genetic_combo|cell_id|pert_ood_test"
    with pytest.raises(pr.InventoryMismatch):
        pr.fold_of("prqa_bad.jsonl")
    for v in pr.VARIANT_DIRS:
        rec = _record(v)
        f = pr.parse_released(rec, v)
        assert f is not None and pr.render_native(f) == rec["prompt"]
        assert f["entities"] == ["GENEA", "GENEB", "GENED"] and f["basal"][0] == ["GENEB", "medium"]
        assert (f["retrieved"] is None) == (v == "no_path")
        bad = dict(rec, prompt=rec["prompt"].replace("## Question", "Hint: the answer is up.\n\n## Question"))
        assert pr.parse_released(bad, v) is None
    assert pr.short_text("genetic", "CRISPRa overexpression of A and B (CRISPRa activates A and B)") == \
        "CRISPRa overexpression of A and B"
    assert pr.short_text("chemical", "Selisistat (EX 527)") == "Selisistat (EX 527)"


def _tests(tmp: Path, ep: Episode, gold: Gold, sub: dict, name: str) -> dict:
    t = tmp / name / "tests"
    t.mkdir(parents=True)
    (t / "episode.json").write_bytes(canonical_bytes(ep))
    (t / "gold.json").write_bytes(canonical_bytes(gold))
    (t / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                "scorer_version": SCORER_VERSION}))
    art = tmp / name / "art"
    art.mkdir()
    b = submission_bytes(sub)
    (art / "submission.json").write_bytes(b)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(b, ep)))
    reward = grade(t, art, tmp / name / "v")
    return {"reward": reward, "metrics": json.loads((tmp / name / "v" / "metrics.json").read_text())}


def test_public_episode_native_prompt_gold_and_scoring(tmp_path):
    for v in pr.VARIANT_DIRS:
        rec = _record(v)
        f = pr.parse_released(rec, v)
        r = pr.public_m04({**ROW, "variant": v, "fields": f, "prompt_sha256": "0" * 64}, RES.get, SYM.get)
        ep = Episode.model_validate(r.episode)
        assert pr.native_prompt(r.episode) == rec["prompt"]  # public bytes alone re-create the native prompt
        blob = canonical_bytes(ep).decode()
        assert "unchanged" in blob and '"label"' not in blob and "triplets_ref" not in blob
        kg = [e for e in ep.evidence if e.kind == "knowledge_graph_edge"]
        if v == "no_path":
            assert not kg and "GENEA activates GENEB" not in blob and ep.information_regime.value == "closed"
        else:
            assert [e.text for e in kg] == ["GENEA activates GENEB", "GENEB inhibits GENED", "GENEA regulates GENEC"]
        q = ep.queries[0]
        assert q.prediction_kind.value == "class_choice" and q.candidates == ["up", "down", "unchanged"]
        assert ep.interventions[0].kind.value == "crispri" and ep.interventions[0].targets == ["HGNC:1"]
        gold = Gold.model_validate(pr.gold_m04(r, "up", REF, f["entities"], "development_exposed:target_exact"))
        assert gold.scorer.config["reference_triplets"] == REF and gold.provenance.partition == "test"
        assert gold.queries[0].strata["variant"] == v
        o = _tests(tmp_path, ep, gold, oracle_submission(ep, gold), f"oracle{v}")
        assert o["reward"]["reward"] == 1.0
        sub = oracle_submission(ep, gold)
        sub["answers"][0].update(label="down", probabilities={"up": 0.2, "down": 0.7, "unchanged": 0.1})
        sub["claims"] = [{"claim_id": "c1", "query_ids": ["q01"], "subject": "GENEA", "relation": "activates",
                          "object": "GENEB", "molecular_layer": "protein_activity", "context_scope": "hepg2",
                          "evidence_ids": [], "confidence": 0.6},
                         {"claim_id": "c2", "query_ids": ["q01"], "subject": "geneb", "relation": "activates",
                          "object": "GENED", "molecular_layer": "transcript", "context_scope": "hepg2",
                          "evidence_ids": [], "confidence": 0.5}]
        w = _tests(tmp_path, ep, gold, sub, f"wrong{v}")
        pq = w["metrics"]["per_query"][0]
        assert w["reward"]["reward"] == 0.0 and pq["label"] == "down" and pq["gold"] == "up"
        ov = pq["reference_path_overlap"]
        assert ov["pair_precision"] == 1.0 and ov["n_sign_comparable"] == 2 and ov["sign_agreement"] == 0.5


def test_dev_reconstruction_thresholds_and_ambiguity():
    obs = [("hepg2", "geneticRNv3", 0.1, "low"), ("hepg2", "geneticRNv3", 0.3, "low"),
           ("hepg2", "geneticRNv3", 0.5, "medium"), ("hepg2", "geneticRNv3", 1.4, "medium"),
           ("hepg2", "geneticRNv3", 1.6, "high")]
    th = pr.fit_thresholds(obs)
    assert th["hepg2|geneticRNv3"]["separable"]
    t = th["hepg2|geneticRNv3"]
    assert [pr.level_of(x, t) for x in (0.0, 0.3, 0.9, 2.0, 0.4, 1.5)] == ["low", "low", "medium", "high", None, None]
    rec = _record("no_path")
    valid = {"id": rec["id"], "input": {**rec["input"], "pert_type": "geneticRNv3", "split_pert": "valid",
                                        "label": "up"},
             "output": rec["output"], "basal_context": rec["basal_context"]}
    f, why = pr.reconstruct_valid(valid, "geneticRNv3", th, "reference_path_conditioned")
    assert why is None and f["entities"] == ["GENEA", "GENEB", "GENED"]
    assert f["basal"] == [["GENEA", "low"], ["GENEB", "medium"], ["GENED", "low"]]
    assert f["perturbation_text"] == "CRISPRi knockdown of GENEA (CRISPRi represses GENEA)"
    assert "unchanged" in pr.render_native(f) and "up\"," in pr.render_native(f)
    amb = dict(valid, basal_context={**valid["basal_context"], "GENEB": 1.5})
    assert pr.reconstruct_valid(amb, "geneticRNv3", th, "no_path") == (None, "discretization_ambiguous")
    assert pr.reconstruct_valid(valid, "chemical", th, "no_path") == (None, "no_threshold_for_cell_family")


def test_audit_helpers_and_lineage():
    assert pr.implied_direction(REF, ["GENEA"], "GENED", "crispri") == "up"  # knockdown of an activator of a repressor
    assert pr.implied_direction(REF, ["GENEA"], "GENED", "crispra") == "down"
    assert pr.implied_direction([["GENEA", "regulates", "GENED"]], ["GENEA"], "GENED", "crispri") == "none"
    acc = pr.AuditAccumulator()
    rec = _record("no_path")
    acc.add("f", rec, pr.parse_released(rec, "no_path"), "crispri")
    rep = acc.report()["f"]
    assert rep["graph_dependence"]["entities==ents(cell_cond)&(basal|pert|gene)"] == 1
    assert rep["sign_composition_vs_label"]["triplets_ref"]["agreement"] == 1.0
    exp = [{"source_id": "D03", "store": "hepg2_store", "context_key": "cell_line=HepG2|screen=essential",
            "condition_id": "D03:abcd1234:crispri:HGNC:1:g1", "intervention_key": "crispri:HGNC:1",
            "status": "development_exposed", "level": "target_exact"},
           {"source_id": "D06", "store": "sciplex", "context_key": "cell_line=MCF7|screen=sciplex3",
            "condition_id": "D06:ef012345:chemical:compound:Drug X@10nM", "intervention_key":
                "chemical:compound:Drug X@10nM", "status": "development_exposed", "level": "condition_exact"}]
    node = "cond:D03:hepg2_store:abcd1234:crispri:HGNC:1"
    idx = pr.lineage_index(exp, {"G01": {node: "test"}, "G02": {node: "train"}})
    f = pr.parse_released(rec, "no_path")
    lk = pr.link_item(f, "crispri", RES.get, idx, {"hepg2": {"test": {"HGNC:1"}}})
    assert lk["source"] == "D03" and lk["partitions"] == {"G01": ["test"], "G02": ["train"]}
    assert lk["perturbqa"] == "test" and lk["exposure"] == ["development_exposed:target_exact"]
    chem = dict(f, perts=["drug x"], cell="mcf7")
    assert pr.link_item(chem, "chemical", RES.get, idx, {})["source"] == "D06"
    assert pr.link_item(dict(f, cell="B cells"), "crispri", RES.get, idx, {})["source"] == "none"
    # parquet nulls arrive as NaN (truthy): a level-less status must not become "<status>:nan"
    exp_nan = [dict(exp[0], status="audited_no_known_overlap", level=float("nan"))]
    lk_nan = pr.link_item(f, "crispri", RES.get, pr.lineage_index(exp_nan, {}), {})
    assert lk_nan["exposure"] == ["audited_no_known_overlap"]
    ov =reference_path_overlap([("GENEA", "binds", "GENEZ")], REF, ["GENEA", "GENEB", "GENED"])
    assert ov["pair_precision"] == 0.0 and ov["n_claims_outside_entity_set"] == 1 and ov["sign_agreement"] is None
