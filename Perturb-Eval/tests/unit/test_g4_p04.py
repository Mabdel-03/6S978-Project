"""G4 P04: public episode validates; the verifier scores delta_profile / ranked_genes artifacts against private vector
gold; absent genes reduce coverage (never zero-filled); constant predictions have undefined correlation."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.outcomes import Outcomes
from perturb_eval.hashing import canonical_bytes, sha256_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.common import TaskRecord
from perturb_eval.tasks.measured import gold_p04, gold_p04_arrays, public_p04
from perturb_eval.tasks.smoke import oracle_execution_obj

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
                                        LabelPolicy(), "audited_no_known_overlap"))
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                    "scorer_version": "pe-scorer-1.0.0"}))
    (tests / "gold_profile.npz").write_bytes(gb)
    return ep, arrays, tests


def _submit(tmp_path, ep, name, profile=None, ranked=None):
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
                   "effect_scale": "mean_log1p_tp10k_delta" if kind == "delta_profile" else "signed_rank",
                   "reference_frame": "matched_control", "kind": kind})
        hashes.append({"path": rel, "sha256": sha256_bytes(b), "size_bytes": len(b)})
        answers.append({"query_id": qid, "prediction_kind": "numeric_delta" if qid == "q01" else "signed_rank",
                        "effect_scale": "mean_log1p_tp10k_delta" if qid == "q01" else "signed_rank"})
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
    assert q1h["coverage"] < 0.6  # absent genes are missing, not zeros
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
