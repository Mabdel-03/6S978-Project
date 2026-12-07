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
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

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
                                                                  "scorer_version": SCORER_VERSION}))
            (t / "art").mkdir()
            sub = submission_bytes(oracle_submission(ep, gold))
            (t / "art" / "submission.json").write_bytes(sub)
            (t / "art" / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
            assert grade(t / "tests", t / "art", t / "v")["reward"] == 1.0


def test_legacy_fit_rows_drop_the_dev_union_of_every_file_of_the_cell_line():
    """Task card P01/P02: carves are per file, so a P01-dev perturbation can be P02-train. Fits drop the union."""
    from dataclasses import dataclass

    from perturb_eval.tasks.legacy import dev_perts, dev_union_by_cell, legacy_fit_rows

    @dataclass
    class R:
        pert: str
        split: str

    de = [R(f"G{i}", "train") for i in range(40)] + [R("T0", "test")]
    dr = [R(f"G{i}", "train") for i in range(20, 60)]
    rows = {("k562", "de"): de, ("k562", "dir"): dr, ("k562_set", "de"): [R(f"G{i}", "train") for i in range(10, 30)],
            ("rpe1", "de"): [R("G1", "train"), R("G2", "train")]}
    u = dev_union_by_cell(rows)
    want_k562 = dev_perts(de, "k562") | dev_perts(dr, "k562") | dev_perts(rows[("k562_set", "de")], "k562_set")
    assert u["K562"] == want_k562 and len(want_k562) > len(dev_perts(de, "k562"))
    fit = legacy_fit_rows(rows)
    for k, rs in fit.items():
        assert all(r.split == "train" for r in rs)
        assert not {r.pert for r in rs} & u["K562" if k[0].startswith("k562") else "RPE1"]
    # the cross-file case the card describes: dev in one kind, train in the other -> excluded from both
    cross = (dev_perts(de, "k562") - dev_perts(dr, "k562")) & {r.pert for r in dr}
    assert all(r.pert not in cross for r in fit[("k562", "dir")])


def test_legacy_query_order_is_salted_and_keeps_shard_counts():
    """DR-029: rows inside a perturbation are ordered by a salted hash of the legacy row ID (outcome-blind); shard
    counts per perturbation are those of source order (T-D01)."""
    from collections import Counter

    from perturb_eval.data.importers.perturbqa import Row, shard_plan
    from perturb_eval.tasks.legacy import query_order

    rows = [Row("k562", "de", f"P{i % 3}", f"G{i}", str(i % 2), "test", i) for i in range(200)]
    flipped = [Row(r.subset, r.kind, r.pert, r.gene, str(1 - int(r.label)), r.split, r.line) for r in rows]
    o1, o2 = query_order(rows), query_order(flipped)
    assert [r.legacy_id for r in o1] == [r.legacy_id for r in o2]  # labels never move a row
    assert [r.legacy_id for r in o1] != [r.legacy_id for r in rows]
    a, b = shard_plan(rows), shard_plan(o1)
    assert Counter((s["pert"], s["n_shards"]) for s in a) == Counter((s["pert"], s["n_shards"]) for s in b)
    assert sorted(i for s in a for i in s["legacy_ids"]) == sorted(i for s in b for i in s["legacy_ids"])
