"""G4 P06: both_hidden and source_supported episodes validate with named contexts; no split/label field leaks; the
contrast query references both conditions; gold masks unresolved contrasts (a non-significant contrast is NOT
invariant); an oracle submission scores 1 through the verifier."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.contrast_tasks import gold_p06, public_p06
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

GENES = [f"HGNC:{i}" for i in range(100, 148)]
CA = "cell_line=HepG2|screen=essential|species=human"
CB = "cell_line=Jurkat|screen=essential|species=human"


def _panels(variant, swapped=False):
    return pd.DataFrame({"profile": "G02", "variant": variant, "pair_id": "hepg2_vs_jurkat", "swapped": swapped,
                         "partition": "test", "supported_partition": "train" if variant != "both_hidden" else "test",
                         "condition_supported": "D03:h:crispri:HGNC:791", "condition_scored": "D03:j:crispri:HGNC:791",
                         "context_supported": CA, "context_scored": CB, "source_supported": "D03",
                         "source_scored": "D03", "store_supported": "hep", "store_scored": "jur",
                         "node_supported": "nA", "node_scored": "nB", "gene": GENES,
                         "pool": ["training_responsive"] * 16 + ["knowledge_proximal"] * 32, "rank": range(48),
                         "shortfall": False})


class _Row:
    intervention_key = "crispri:HGNC:791"
    hgnc_id = "HGNC:791"
    control_group = ""
    compound_id = None
    dose_value = None


def _build(variant, sup=True):
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 900}
    s = {"handle": "sup-0123456789ab", "sha256": "c" * 64, "n_cells": 120} if sup else None
    return public_p06(_panels(variant), lambda *a: _Row(), lambda *a: asset, lambda p, c: s, lambda h: f"S{h[5:]}")


@pytest.mark.parametrize("variant,n_shards,per_gene", [("both_hidden", 5, 3), ("source_supported", 3, 2)])
def test_public_p06_shapes_and_no_leaks(variant, n_shards, per_gene):
    recs, skipped = _build(variant)
    assert len(recs) == n_shards and not skipped
    assert sum(len(r.episode["queries"]) for r in recs) == 48 * per_gene
    for r in recs:
        ep = Episode.model_validate(r.episode)
        assert len(ep.queries) <= 32 and set(ep.contexts) == {"ctxA", "ctxB"}
        cq = [q for q in ep.queries if q.contrast is not None]
        assert cq and all(q.equivalence_margin == 0.15 and q.effect_scale.value == "context_contrast_mean_log1p_tp10k"
                          for q in cq)
        if variant == "source_supported":
            assert ep.support_observations[0].handle == "sup-0123456789ab"
            assert [i.context_id for i in ep.interventions] == ["ctxB"]
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G02", '"test"', '"train"', "partition", "D03:", "label_", "pool", "nA", "swapped",
                    "training_responsive"):
            assert bad not in blob, bad


def test_missing_support_export_is_skipped_and_counted():
    recs, skipped = _build("source_supported", sup=False)
    assert recs == [] and skipped == {"missing_support_export": 1}


def test_gold_p06_and_oracle(tmp_path):
    recs, _ = _build("both_hidden")
    lab = {}
    for k, g in enumerate(GENES):
        lab[("G02", "hepg2_vs_jurkat", "D03:h:crispri:HGNC:791", "D03:j:crispri:HGNC:791", g)] = {
            "label_a": "down", "label_b": ["down", "equivalent_mean"][k % 2],
            "label_c015": ["up", "unresolved", "equivalent_mean"][k % 3], "delta_a": -0.5, "delta_b": -0.1 * (k % 2),
            "contrast": 0.4, "lower_a": -0.7, "upper_a": -0.3, "lower_b": -0.2, "upper_b": 0.0, "lower_c": 0.2,
            "upper_c": 0.6, "eligible_a": True, "eligible_b": True, "eligible_c": True}
    golds = [Gold.model_validate(gold_p06(r, lab, LabelPolicy(), "audited_no_known_overlap")) for r in recs]
    cq = [q for g in golds for q in g.queries if q.strata["component"] == "c"]
    assert len(cq) == 48 and sum(q.eligible for q in cq) == 32  # 16 unresolved contrasts masked
    assert {q.strata["change_class"] for q in cq} == {"changing", "invariant", "undetermined"}
    ep, gold = Episode.model_validate(recs[0].episode), golds[0]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                    "scorer_version": SCORER_VERSION}))
    art = tmp_path / "art"
    art.mkdir()
    sub = submission_bytes(oracle_submission(ep, gold))
    (art / "submission.json").write_bytes(sub)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
    assert grade(tests, art, tmp_path / "v")["reward"] == 1.0


def test_support_export_refuses_held_out_arms(tmp_path):
    import numpy as np

    from perturb_eval.baselines.support import ProhibitedSupport, SupportPolicy
    from perturb_eval.data.outcomes import Outcomes
    from perturb_eval.tasks.support import audit_support, export_support

    p = tmp_path / "o.npz"
    np.savez(p, hgnc_ids=np.array(["HGNC:1", "HGNC:2"]), m0=np.ones(2, np.float32), det0=np.ones(2, np.float32),
             condition_ids=np.array(["c_tr", "c_te"]), delta=np.zeros((2, 2), np.float32),
             se_raw=np.full((2, 2), 0.1, np.float32), m_p=np.zeros((2, 2)), det_p=np.zeros((2, 2)),
             n_cells=np.array([80, 90]), self_idx=np.array([0, 1]), primary=np.array([True, True]))
    o = Outcomes(p)
    pol = SupportPolicy("G02", {"n_tr": "train", "n_te": "test"})
    recs = export_support(o, [("c_tr", "n_tr")], pol, tmp_path / "sup")
    assert len(recs) == 1 and recs[0]["partition"] == "train"
    with pytest.raises(ProhibitedSupport):
        export_support(o, [("c_tr", "n_tr"), ("c_te", "n_te")], pol, tmp_path / "sup2")
    assert not (tmp_path / "sup2").exists() or not list((tmp_path / "sup2").glob("*.npz"))  # nothing written
    idx = {r["handle"]: r for r in recs}
    assert audit_support(idx, {"G02": {"n_tr": "train"}}) == []
    assert audit_support(idx, {"G02": {"n_tr": "dev"}}) == [recs[0]["handle"]]  # re-split -> re-audit fails
