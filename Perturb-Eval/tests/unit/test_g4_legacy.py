"""G4 legacy P01/P02: dev carved from TRAIN perturbations only (B3), deterministic; episodes validate for gene and
set readouts and both views; gold encodes 1->de / 1->up; oracle scores 1."""

from __future__ import annotations

import json

from perturb_eval.data.importers.perturbqa import Row, shard_plan
from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.legacy import dev_perts, dev_shard_plan, gold_legacy, legacy_episode
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes

RES = {"ATF6": "HGNC:791", "XBP1": "HGNC:12801", "HSPA5": "HGNC:5238"}


def _rows(subset, kind):
    out, n = [], 0
    for p in [f"P{i}" for i in range(40)] + ["ATF6"]:
        split = "test" if p == "ATF6" else "train"
        for g in (["XBP1", "HSPA5", "NOVELX"] if subset != "k562_set" else ["3-UPR", "7-heme"]):
            n += 1
            out.append(Row(subset, kind, p, g, str(n % 2), split, n))
    return out


def test_dev_is_train_only_and_deterministic():
    rows = _rows("k562", "de")
    d1, d2 = dev_perts(rows, "k562"), dev_perts(rows, "k562")
    assert d1 == d2 and len(d1) == 4 and "ATF6" not in d1
    plan = dev_shard_plan(rows, "k562")
    assert {s["pert"] for s in plan} == d1
    assert dev_perts(rows, "rpe1") != d1  # salted per subset


def test_legacy_episodes_gold_and_oracle(tmp_path):
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 9}
    for subset, kind in (("k562", "de"), ("k562_set", "dir")):
        rows = _rows(subset, kind)
        by = {r.legacy_id: r for r in rows}
        sh = shard_plan(rows)
        assert len(sh) == 1 and sh[0]["pert"] == "ATF6"
        for view in ("metadata_only", "baseline_profile"):
            rec = legacy_episode(sh[0], by, "test", view, RES.get, lambda h: {v: k for k, v in RES.items()}.get(h),
                                 asset)
            ep = Episode.model_validate(rec.episode)
            assert ep.interventions[0].targets == ["HGNC:791"]
            assert bool(ep.baseline_inputs) == (view == "baseline_profile")
            kinds = {q.readout.kind for q in ep.queries}
            assert kinds == ({"set"} if subset == "k562_set" else {"gene"})
            if subset == "k562":
                assert "symbol:NOVELX" in {q.readout.id for q in ep.queries}
            gold = Gold.model_validate(gold_legacy(rec, by, "development_exposed:source_aggregate"))
            labs = {q.categorical_label for q in gold.queries}
            assert labs <= ({"de", "not_de"} if kind == "de" else {"up", "down"})
            blob = canonical_bytes(rec.episode).decode()
            assert "test" not in blob.replace("protocol", "") and "legacy_ids" not in blob
            t = tmp_path / f"{subset}{view}"
            (t / "tests").mkdir(parents=True)
            (t / "tests" / "episode.json").write_bytes(canonical_bytes(ep))
            (t / "tests" / "gold.json").write_bytes(canonical_bytes(gold))
            (t / "tests" / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id,
                                                                  "episode_public_sha256": sha256_obj(ep),
                                                                  "scorer_version": "pe-scorer-1.0.0"}))
            (t / "art").mkdir()
            sub = submission_bytes(oracle_submission(ep, gold))
            (t / "art" / "submission.json").write_bytes(sub)
            (t / "art" / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
            assert grade(t / "tests", t / "art", t / "v")["reward"] == 1.0
