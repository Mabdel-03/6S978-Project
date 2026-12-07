"""G4 P05 builders: every program of the context's frozen definition is queried in balanced outcome-blind shards; the
public episode carries membership and the control-only margin but no label, effect or split field; gold joins the
private program labels and masks unresolved/ineligible programs; the verifier scores an oracle submission to 1."""

from __future__ import annotations

import json

import pandas as pd

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.measured import gold_p05, public_p05
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

CTX = "cell_line=K562|day=8|screen=essential|species=human"
NAMES = [f"HALLMARK_P{i:02d}" for i in range(40)] + [f"REACTOME:R-HSA-{i}" for i in range(30)]


def _inputs():
    parents = pd.DataFrame({"condition_id": ["D02:e:crispri:HGNC:791:ATF6", "D02:e:crispri:HGNC:9:X"],
                            "node": ["n1", "n2"], "intervention_key": ["crispri:HGNC:791", "crispri:HGNC:9"],
                            "context_key": [CTX, CTX], "hgnc_id": ["HGNC:791", "HGNC:9"], "control_group": ["", ""],
                            "compound_id": [None, None], "dose_value": [None, None]})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 9000}
    prog = {"handle": "prog-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "c" * 64,
            "n_control_cells": 9000, "eps": {"eps_prog": 0.0731234567},
            "programs": {n: {"n_members": 12, "source": "reactome" if n.startswith("R") else "msigdb_hallmark",
                             "title": "Some pathway" if n.startswith("R") else None} for n in NAMES},
            "members": {n: [f"HGNC:{k}" for k in range(1, 13)] for n in NAMES}}
    return parents, asset, prog


def _recs():
    parents, asset, prog = _inputs()
    return public_p05("D02", "K562_essential", parents, {"G01": {"n1": "test", "n2": "train"}, "G02": {"n1": "dev"}},
                      lambda c, g: asset, lambda c: prog, lambda h: f"SYM{h[5:]}")


def test_public_p05_queries_every_program_and_leaks_nothing():
    recs = _recs()
    assert len(recs) == 10  # n2 is train-only; n1: 70 programs -> 10 shards of 7 (DR-045 native-context shard size)
    assert sorted(len(r.episode["queries"]) for r in recs) == [7] * 10
    assert {r.meta["shard_scheme"] for r in recs} == {"k7"}
    from perturb_eval.tasks.common import opaque  # the pre-DR-045 id of shard 0 is never reused
    assert opaque("P05", recs[0].meta["condition_id"], "baseline_profile", 0) not in {r.episode_id for r in recs}
    asked = sorted(q["readout"]["id"] for r in recs for q in r.episode["queries"])
    assert asked == sorted(NAMES)
    assert recs[0].meta["membership"] == {"G01": "test", "G02": "dev"}
    for r in recs:
        ep = Episode.model_validate(r.episode)
        assert str(getattr(ep.task_family, "value", ep.task_family)) == "P05" and {q.readout.kind for q in ep.queries} == {"program"}
        assert {q.equivalence_margin for q in ep.queries} == {0.073123}
        kinds = [b.kind for b in ep.baseline_inputs]
        assert kinds == ["profile", "program_definition"]
        progs_ev = [e for e in ep.evidence if e.kind == "pathway_membership"]
        assert len(progs_ev) == len(ep.queries)  # membership of exactly the queried programs
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G01", "G02", '"test"', '"dev"', "partition", "label_x", '"delta"', '"lower"', "unresolved",
                    "D02:e", "\"membership\""):
            assert bad not in blob, bad


def test_gold_p05_masks_unresolved_and_oracle_scores_one(tmp_path):
    recs = _recs()
    cid = recs[0].meta["condition_id"]
    states = ["up", "down", "equivalent_mean", "unresolved"]
    lab = {(cid, n): {"label_x100": states[k % 4], "eligible": k != 1, "delta": 0.05 * k, "lower": 0.0,
                      "upper": 0.1} for k, n in enumerate(NAMES)}
    golds = [Gold.model_validate(gold_p05(r, lab, LabelPolicy(), "audited_no_known_overlap")) for r in recs]
    qs = [q for g in golds for q in g.queries]
    assert len(qs) == 70
    n_unres = sum(1 for k in range(70) if k % 4 == 3)
    assert sum(q.eligible for q in qs) == 70 - n_unres - 1
    assert all(g.provenance.split_profile == "G01" and g.provenance.partition == "test" for g in golds)
    assert {q.strata["program_source"] for q in qs} == {"msigdb_hallmark", "reactome"}
    # oracle submission through the verifier
    ep = Episode.model_validate(recs[0].episode)
    gold = golds[0]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id,
                                                    "episode_public_sha256": sha256_obj(ep),
                                                    "scorer_version": SCORER_VERSION}))
    art = tmp_path / "artifacts"
    art.mkdir()
    sub = submission_bytes(oracle_submission(ep, gold))
    (art / "submission.json").write_bytes(sub)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
    res = grade(tests, art, tmp_path / "verifier")
    assert res["reward"] == 1.0, res
    m = json.loads((tmp_path / "verifier" / "metrics.json").read_text())
    st = {q["status"] for q in m["per_query"]}
    assert st <= {"scored", "ineligible"} and "scored" in st
