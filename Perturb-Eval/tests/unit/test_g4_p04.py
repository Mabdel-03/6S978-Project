"""G4 P04: public episode validates; the verifier scores delta_profile / ranked_genes artifacts against private vector
gold over GOLD-SELECTED sets (absent genes = predicted 0, stated in the prompt; DR-028); constant predictions have
undefined correlation; native-scale profiles get scale-free metrics only; kind/scale/frame are enforced."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.outcomes import Outcomes
from perturb_eval.hashing import canonical_bytes, sha256_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.common import TaskRecord
from perturb_eval.tasks.measured import gold_p04, gold_p04_arrays, p04_n_affected, public_p04
from perturb_eval.tasks.smoke import oracle_execution_obj
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

U = 60
GENES = [f"HGNC:{i}" for i in range(1, U + 1)]
CTX = "cell_line=RPE1|day=7|screen=essential|species=human"


def _outcomes(tmp_path):
    rng = np.random.default_rng(0)
    d = rng.normal(0, 0.3, (1, U)).astype(np.float32)
    d[0, :10] = [1.5, -1.2, 0.9, -0.8, 0.7, 1.1, -1.4, 0.6, -0.9, 1.0]
    m0 = np.full(U, 1.0, np.float32)
    m0[-5:] = 0.01  # unexpressed: ineligible
    p = tmp_path / "o.npz"
    np.savez(p, hgnc_ids=np.array(GENES), m0=m0, det0=np.full(U, 0.5, np.float32), condition_ids=np.array(["c1"]),
             delta=d, se_raw=np.full((1, U), 0.05, np.float32), m_p=d, det_p=d, n_cells=np.array([100]),
             self_idx=np.array([0]), primary=np.array([True]))
    return Outcomes(p)


def _bundle(tmp_path):
    parents = pd.DataFrame({"condition_id": ["c1"], "node": ["n1"], "intervention_key": ["crispri:HGNC:1"],
                            "context_key": [CTX], "hgnc_id": ["HGNC:1"], "control_group": [""],
                            "compound_id": [None], "dose_value": [None]})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 900}
    recs = public_p04("D02", "rpe1", parents, parents, {"G01": {"n1": "test"}, "G02": {"n1": "train"}},
                      lambda c, g: asset, lambda h: "SYM")
    assert len(recs) == 1 and recs[0].meta["membership"] == {"G01": "test"}
    ep = Episode.model_validate(recs[0].episode)
    o = _outcomes(tmp_path)
    arrays = gold_p04_arrays(o, "c1", ["HGNC:1"], LabelPolicy())
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    gb = buf.getvalue()
    gold = Gold.model_validate(gold_p04(TaskRecord("P04", recs[0].episode, None, recs[0].meta), sha256_bytes(gb),
                                        LabelPolicy(), "audited_no_known_overlap",
                                        n_affected=p04_n_affected(arrays)))
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                    "scorer_version": SCORER_VERSION}))
    (tests / "gold_profile.npz").write_bytes(gb)
    return ep, arrays, tests


def _submit(tmp_path, ep, name, profile=None, ranked=None, scale="mean_log1p_tp10k_delta", frame="matched_control",
            dup_kind=False):
    art = tmp_path / name
    (art / "profiles").mkdir(parents=True)
    pa, answers, hashes = [], [], []
    for qid, kind, data in (("q01", "delta_profile", profile), ("q02", "ranked_genes", ranked)):
        if data is None:
            continue
        genes, vals = data
        buf = io.BytesIO()
        np.savez(buf, genes=np.array(genes), values=np.asarray(vals, np.float32))
        b = buf.getvalue()
        rel = f"profiles/{kind}.npz"
        (art / rel).write_bytes(b)
        pa.append({"path": rel, "sha256": sha256_bytes(b), "shape": [len(genes)], "gene_universe_sha256": "a" * 64,
                   "effect_scale": scale if kind == "delta_profile" else "signed_rank",
                   "reference_frame": frame, "kind": kind})
        hashes.append({"path": rel, "sha256": sha256_bytes(b), "size_bytes": len(b)})
        answers.append({"query_id": qid, "prediction_kind": "numeric_delta" if qid == "q01" else "signed_rank",
                        "effect_scale": "mean_log1p_tp10k_delta" if qid == "q01" else "signed_rank"})
    if dup_kind:  # a second artifact of the same kind under another path
        (art / "profiles" / "delta_profile2.npz").write_bytes((art / pa[0]["path"]).read_bytes())
        pa.append({**pa[0], "path": "profiles/delta_profile2.npz"})
        hashes.append({**hashes[0], "path": "profiles/delta_profile2.npz"})
    sub = json.dumps({"schema_version": "1.0.0", "episode_id": ep.episode_id, "answers": answers,
                      "profile_artifacts": pa}).encode()
    (art / "submission.json").write_bytes(sub)
    env = oracle_execution_obj(sub, ep)
    env["profiles"] = hashes
    (art / "execution.json").write_bytes(canonical_bytes(env))
    return grade(tmp_path / "tests", art, tmp_path / f"out-{name}"), json.loads(
        (tmp_path / f"out-{name}" / "per_query.jsonl").read_text().splitlines()[0])


def test_p04_oracle_noise_constant_and_missing(tmp_path):
    ep, arrays, _ = _bundle(tmp_path)
    g, d = list(arrays["genes"]), arrays["delta"]
    order = np.argsort(-np.abs(d))
    ranked = ([g[i] for i in order], np.sign(d[order]))
    rew, q1 = _submit(tmp_path, ep, "oracle", (g, d), ranked)
    assert abs(q1["pearson"] - 1.0) < 1e-6 and q1["coverage"] == 1.0
    assert q1["n_eligible"] == U - 5 - 1  # 5 unexpressed + the target gene excluded
    noisy = d + np.random.default_rng(1).normal(0, 0.5, U)
    _, q1n = _submit(tmp_path, ep, "noisy", (g, noisy), None)
    assert 0 < q1n["pearson"] < 1
    _, q1c = _submit(tmp_path, ep, "const", (g, np.zeros(U)), None)
    assert q1c["pearson"] is None and q1c["mae"] > 0 and q1c["correct"] == 0.0
    half = (g[:30], d[:30])
    _, q1h = _submit(tmp_path, ep, "half", half, None)
    assert q1h["coverage"] < 0.6 and q1h["all.n_submitted"] < q1h["all.n"]  # coverage is reported per set
    rew_m, q1m = _submit(tmp_path, ep, "missing", None, ranked)
    assert q1m["status"] == "missing_answer" and q1m["correct"] == 0.0  # no q01 answer, no artifact


def test_p04_oracle_profiles_from_gold_score_perfectly(tmp_path):
    from perturb_eval.tasks.oracle import oracle_profiles

    ep, arrays, _ = _bundle(tmp_path)
    blobs = oracle_profiles(arrays)
    z = {k: np.load(io.BytesIO(v), allow_pickle=False) for k, v in blobs.items()}
    dp, rk = z["profiles/delta_profile.npz"], z["profiles/ranked_genes.npz"]
    rew, q1 = _submit(tmp_path, ep, "gold-oracle", (list(dp["genes"]), dp["values"]),
                      (list(rk["genes"]), rk["values"]))
    assert abs(q1["pearson"] - 1.0) < 1e-6 and q1["mae"] < 1e-6 and q1["coverage"] == 1.0
    per = [json.loads(x) for x in (tmp_path / "out-gold-oracle" / "per_query.jsonl").read_text().splitlines()]
    q2 = per[1]
    n_aff = int(((arrays["affected_sign"] != 0) & arrays["eligible"] & ~arrays["target"]).sum())
    assert q2["signed_recall_at_100"] == 1.0 or n_aff == 0  # every affected gene ranked first with its sign
    assert q2["signed_precision_at_20"] == min(n_aff, 20) / 20


def test_p04_rank_reward_is_normalized_and_q02_needs_affected_genes(tmp_path):
    from perturb_eval.scoring.profile_scorer import score_ranked

    _, arrays, _ = _bundle(tmp_path)
    keep = arrays["eligible"] & ~arrays["target"]
    aff = np.where((arrays["affected_sign"] != 0) & keep)[0]
    n_aff = len(aff)
    assert 10 <= n_aff < 50  # the fixture: a perfect ranking cannot reach raw precision@50 = 1
    genes = arrays["genes"][aff]
    m = score_ranked(arrays, genes, arrays["affected_sign"][aff].astype(np.float32))
    assert m["signed_precision_at_50"] == n_aff / 50 and m["reward"] == 1.0
    half = aff[: n_aff // 2]
    m2 = score_ranked(arrays, arrays["genes"][half], arrays["affected_sign"][half].astype(np.float32))
    assert abs(m2["reward"] - (n_aff // 2) / n_aff) < 1e-12
    flipped = score_ranked(arrays, genes, -arrays["affected_sign"][aff].astype(np.float32))
    assert flipped["reward"] == 0.0
    rec_meta = {"membership": {"G01": "test"}, "cluster_id": "c", "condition_id": "c1", "source_id": "D02",
                "context_key": CTX, "modality": "crispri", "node": "n1"}
    from perturb_eval.tasks.measured import P04_MIN_AFFECTED_FOR_RANK

    g = gold_p04(TaskRecord("P04", {"episode_id": "pe-x", "parent_episode_id": "p"}, None, rec_meta),
                 "d" * 64, LabelPolicy(), "x", n_affected=P04_MIN_AFFECTED_FOR_RANK - 1)
    q02 = g["queries"][1]
    assert q02["eligible"] is False and "fewer than" in q02["ineligibility_reason"]
    assert q02["categorical_label"] is None and g["queries"][0]["eligible"] is True


def test_p04_cherry_picking_cannot_beat_the_full_answer(tmp_path):
    """Regression (task card P04): the old q01 reward was Pearson over the genes the system CHOSE, so three exact
    values scored 1.0. Sets are now gold-selected and an unlisted gene is a predicted 0."""
    ep, arrays, _ = _bundle(tmp_path)
    g, d = list(arrays["genes"]), arrays["delta"].astype(np.float64)
    keep = arrays["eligible"] & ~arrays["target"]
    top3 = [i for i in np.argsort(-np.abs(d)) if keep[i]][:3]
    _, q_pick = _submit(tmp_path, ep, "pick3", ([g[i] for i in top3], d[top3]), None)
    _, q_full = _submit(tmp_path, ep, "full", (g, d), None)
    assert q_full["correct"] == 1.0 and q_full["pearson"] > 0.999999
    assert q_pick["correct"] < q_full["correct"] and q_pick["submitted.pearson"] > 0.999999  # the old metric, kept
    assert q_pick["gold_top50.n_submitted"] == 3 and q_pick["reward_set"] == "gold_top50"
    assert q_pick["all.mse"] > q_full["all.mse"] == 0.0


def test_p04_gold_sets_ignore_the_submission_and_break_ties_by_id():
    from perturb_eval.scoring.profile_scorer import gold_sets

    genes = np.array([f"HGNC:{i}" for i in (5, 3, 9, 1, 7)])
    arrays = {"genes": genes, "delta": np.array([0.5, -0.5, 0.1, 0.5, 2.0], np.float32),
              "eligible": np.array([True] * 5), "target": np.array([False, False, False, False, True]),
              "affected_sign": np.array([1, -1, 0, 1, 1], np.int8)}
    s = gold_sets(arrays)
    assert set(s["all"].tolist()) == {0, 1, 2, 3}  # the target (index 4) is excluded everywhere
    # ties at |0.5| among HGNC:5, HGNC:3, HGNC:1 -> string order "HGNC:1" < "HGNC:3" < "HGNC:5"
    from perturb_eval.scoring import profile_scorer as ps

    old = ps.KS
    try:
        ps.KS = (2,)
        s2 = gold_sets(arrays)
    finally:
        ps.KS = old
    assert sorted(genes[s2["gold_top2"]].tolist()) == ["HGNC:1", "HGNC:3"]
    assert sorted(s["affected"].tolist()) == [0, 1, 3]


def test_p04_native_scale_gets_scale_free_metrics_only(tmp_path):
    ep, arrays, _ = _bundle(tmp_path)
    g, d = list(arrays["genes"]), arrays["delta"]
    _, q_on = _submit(tmp_path, ep, "on", (g, d * 3.0), None)
    _, q_nat = _submit(tmp_path, ep, "nat", (g, d * 3.0), None, scale="cellgemma_log1p_delta")
    assert q_nat["status"] == "scored" and q_nat["numeric_scale"] is False
    assert q_nat["mae"] is None and q_nat["all.mse"] is None and q_nat["all.skill_vs_no_change"] is None
    assert q_nat["correct"] == q_on["correct"] and q_nat["pearson"] == q_on["pearson"]  # scale-free reward
    assert q_on["mae"] is not None and q_on["all.skill_vs_no_change"] < 0  # 3x too large: worse than no change
    _, q_bad = _submit(tmp_path, ep, "badscale", (g, d), None, scale="program_activation")
    assert q_bad["status"] == "wrong_profile_scale" and q_bad["correct"] == 0.0
    _, q_fr = _submit(tmp_path, ep, "badframe", (g, d), None, frame="other_context")
    assert q_fr["status"] == "wrong_reference_frame" and q_fr["correct"] == 0.0


def test_p04_duplicate_profile_kind_is_invalid(tmp_path):
    ep, arrays, _ = _bundle(tmp_path)
    g, d = list(arrays["genes"]), arrays["delta"]
    rew, q1 = _submit(tmp_path, ep, "dupkind", (g, d), None, dup_kind=True)
    assert rew["valid_submission"] == 0 and rew["reward"] == 0.0


def test_p04_readthrough_constituents_are_masked_as_targets(tmp_path):
    o = _outcomes(tmp_path)
    a = gold_p04_arrays(o, "c1", ["HGNC:1", "HGNC:2"], LabelPolicy())
    assert a["target"][0] and a["target"][1] and not a["target"][2]
    parents = pd.DataFrame({"condition_id": ["c1"], "node": ["n1"], "intervention_key": ["crispri:HGNC:1"],
                            "context_key": [CTX], "hgnc_id": ["HGNC:1"], "control_group": [""],
                            "compound_id": [None], "dose_value": [None],
                            # data.build stores the constituents as approved SYMBOLS (audit B1, DR-055)
                            "readthrough_constituents": ["ERN1|EIF2AK3"]})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 900}
    approved = {"ATF6": "HGNC:1", "ERN1": "HGNC:2", "EIF2AK3": "HGNC:3"}
    recs = public_p04("D02", "rpe1", parents, parents, {"G01": {"n1": "test"}}, lambda c, gg: asset, lambda h: "SYM",
                      approved=approved)
    assert recs[0].meta["readthrough_ids"] == ["HGNC:2", "HGNC:3"]
    with pytest.raises(ValueError, match="approved map"):  # a symbol field is never silently left unresolved
        public_p04("D02", "rpe1", parents, parents, {"G01": {"n1": "test"}}, lambda c, gg: asset, lambda h: "SYM")
    assert "exactly 0" in recs[0].episode["question"]
