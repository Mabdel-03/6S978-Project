"""G4 P07/P08: combination items reuse the AB panel; single_support only when both singles are TRAIN; the P08
interaction query references AB, A and B; seen strata are recorded; oracle scores 1; P03 excludes doubles."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from perturb_eval.data.combination import seen_stratum
from perturb_eval.data.effects import LabelPolicy
from perturb_eval.hashing import canonical_bytes, sha256_obj
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.scoring.grader import grade
from perturb_eval.tasks.combination_tasks import gold_combination, public_combination
from perturb_eval.tasks.measured import public_p03
from perturb_eval.tasks.oracle import oracle_submission
from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes
from perturb_eval.scoring.episode_scorer import SCORER_VERSION

GENES = [f"HGNC:{i}" for i in range(200, 248)]
CTX = "cell_line=K562|screen=norman2019|species=human"


class _R:
    def __init__(self, key, hid):
        self.intervention_key, self.hgnc_id, self.control_group = key, hid, ""


CONS = {"ab": _R("crispra:HGNC:1+crispra:HGNC:2", "HGNC:1+HGNC:2"), "a": _R("crispra:HGNC:1", "HGNC:1"),
        "b": _R("crispra:HGNC:2", "HGNC:2")}


def _panels(ok):
    return pd.DataFrame({"profile": "G06", "partition": "test", "condition_ab": "ab", "node_ab": "nab",
                         "condition_a": "a", "node_a": "na", "condition_b": "b", "node_b": "nb",
                         "seen": "both_seen" if ok else "one_seen", "single_support_ok": ok, "source_id": "D04",
                         "store": "norman", "context_key": CTX, "gene": GENES, "pool": "expression_stratified",
                         "rank": range(48)})


def _build(fam, ok=True, sup=True):
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 900}
    s = (lambda p, c: {"handle": f"sup-{c}0123456789", "sha256": "c" * 64, "n_cells": 100}) if sup else (lambda p, c: None)
    return public_combination(fam, _panels(ok), CONS.get, lambda c, g: asset, s, lambda h: "SYM")


def test_seen_strata():
    assert seen_stratum("train", "train") == "both_seen" and seen_stratum("test", "train") == "one_seen"
    assert seen_stratum("test", None) == "neither_seen"


@pytest.mark.parametrize("fam", ["P07", "P08"])
def test_variants_and_validation(fam):
    recs, sk = _build(fam)
    assert {r.meta["variant"] for r in recs} == {"components_hidden", "single_support"} and not sk
    assert len(recs) == 4  # 2 variants x 2 shards of 24
    for r in recs:
        ep = Episode.model_validate(r.episode)
        if fam == "P08":
            refs = ep.queries[0].contrast.condition_ids
            assert len(refs) == 3 and ep.queries[0].effect_scale.value == "interaction_mean_log1p_tp10k"
        if r.meta["variant"] == "single_support":
            assert [o.observation_id for o in ep.support_observations] == ["s1", "s2"]
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G06", '"test"', "seen", "partition", "nab", "label_"):
            assert bad not in blob, bad
    recs2, _ = _build(fam, ok=False)
    assert {r.meta["variant"] for r in recs2} == {"components_hidden"}  # singles not both TRAIN: no support
    recs3, sk3 = _build(fam, sup=False)
    assert sk3 == {"missing_support_export": 1}


def test_gold_and_oracle_p08(tmp_path):
    recs, _ = _build("P08")
    lab = {("G06", "ab", g): {"label_i010": ["up", "down", "equivalent_mean", "unresolved"][k % 4], "eligible": True,
                              "interaction": 0.1 * k, "lower": 0.0, "upper": 0.2} for k, g in enumerate(GENES)}
    golds = [Gold.model_validate(gold_combination(r, lab, LabelPolicy(), "audited_no_known_overlap", "label_i010"))
             for r in recs]
    assert all(q.strata["seen"] == "both_seen" for g in golds for q in g.queries)
    ep, gold = Episode.model_validate(recs[0].episode), golds[0]
    t = tmp_path / "tests"
    t.mkdir()
    (t / "episode.json").write_bytes(canonical_bytes(ep))
    (t / "gold.json").write_bytes(canonical_bytes(gold))
    (t / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                "scorer_version": SCORER_VERSION}))
    art = tmp_path / "art"
    art.mkdir()
    sub = submission_bytes(oracle_submission(ep, gold))
    (art / "submission.json").write_bytes(sub)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
    assert grade(t, art, tmp_path / "v")["reward"] == 1.0


def test_p03_excludes_combination_arms():
    cons = pd.DataFrame({"condition_id": ["ab", "a"], "intervention_key": ["crispra:HGNC:1+crispra:HGNC:2",
                                                                         "crispra:HGNC:1"],
                         "context_key": [CTX, CTX], "hgnc_id": ["HGNC:1+HGNC:2", "HGNC:1"], "control_group": ["", ""],
                         "compound_id": [None, None], "dose_value": [None, None]})
    pan = pd.DataFrame({"profile": "G06", "partition": "test", "condition_id": ["ab", "a"], "node": "n",
                        "gene": ["HGNC:9", "HGNC:9"], "pool": "p", "rank": [0, 0], "shortfall": False})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 1}
    recs = public_p03("D04", "norman", pan, cons, lambda c, g: asset, lambda h: None)
    assert [r.meta["condition_id"] for r in recs] == ["a"]
