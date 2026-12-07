"""P09 dose shape: label-sequence shapes are never forced monotone; incomplete or unresolved series are unresolved."""

from perturb_eval.data.dose import dose_shape


def test_dose_shapes():
    assert dose_shape(["equivalent_mean"] * 4) == "flat"
    assert dose_shape(["equivalent_mean", "equivalent_mean", "up", "up"]) == "monotone_increasing"
    assert dose_shape(["equivalent_mean", "down", "down", "down"]) == "monotone_decreasing"
    assert dose_shape(["equivalent_mean", "up", "equivalent_mean", "down"]) == "nonmonotone"
    assert dose_shape(["up", "equivalent_mean", "up", "up"]) == "nonmonotone"
    assert dose_shape(["up", "unresolved", "up", "up"]) == "unresolved"
    assert dose_shape(["up", "up", "up"]) == "unresolved"  # missing level is never imputed
    assert dose_shape(["up", "ineligible", "up", "up"]) == "unresolved"


def test_p09_episodes_gold_and_oracle(tmp_path):
    import json

    import pandas as pd

    from perturb_eval.data.effects import LabelPolicy
    from perturb_eval.hashing import canonical_bytes, sha256_obj
    from perturb_eval.schemas.episode import Episode
    from perturb_eval.schemas.gold import Gold
    from perturb_eval.scoring.grader import grade
    from perturb_eval.tasks.dose_tasks import gold_p09, public_p09
    from perturb_eval.tasks.oracle import oracle_submission
    from perturb_eval.tasks.smoke import oracle_execution_obj, submission_bytes

    ctx = "cell_line=A549|screen=sciplex3|species=human|time=24.0"
    genes = [f"HGNC:{i}" for i in range(300, 348)]
    parts = {10.0: "train", 100.0: "test", 1000.0: "test", 10000.0: "train"}
    doses = json.dumps({str(d): {"condition_id": f"c{int(d)}", "node": f"n{int(d)}", "partition": p}
                        for d, p in parts.items()}, sort_keys=True)
    pan = pd.DataFrame({"profile": "G08i", "partition": "test", "compound_id": "CHEM:dex", "context_key": ctx,
                        "source_id": "D06", "store": "s", "series_complete": True, "doses": doses, "gene": genes,
                        "pool": "expression_stratified", "rank": range(48)})

    class _R:
        control_group = "P1+P2"

    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 50}
    recs, sk = public_p09(pan, lambda c: _R(), lambda c, g: asset,
                          lambda p, c: {"handle": "sup-" + __import__("hashlib").sha256(c.encode()).hexdigest()[:12],
                                         "sha256": "c" * 64, "n_cells": 60})
    assert {r.meta["variant"] for r in recs} == {"hidden", "dose_support"} and not sk
    for r in recs:
        ep = Episode.model_validate(r.episode)
        assert len(ep.queries) <= 32
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G08i", '"test"', '"train"', "partition", "c100", "n100", "interpolation"):
            assert bad not in blob, bad
        if r.meta["variant"] == "dose_support":
            assert len(ep.support_observations) == 2 and len(ep.interventions) == 2
    lab = {("G08i", f"c{int(d)}", g): {"label_e010": "up" if d > 50 else "equivalent_mean", "eligible": True,
                                       "delta": 0.3, "lower": 0.15, "upper": 0.45} for d in parts for g in genes}
    shapes = {("G08i", "CHEM:dex", ctx, g): {"shape": "monotone_increasing" if k % 3 else "unresolved"}
              for k, g in enumerate(genes)}
    golds = [Gold.model_validate(gold_p09(r, lab, shapes, LabelPolicy(), "audited_no_known_overlap")) for r in recs]
    ep, gold = Episode.model_validate(recs[0].episode), golds[0]
    t = tmp_path / "tests"
    t.mkdir()
    (t / "episode.json").write_bytes(canonical_bytes(ep))
    (t / "gold.json").write_bytes(canonical_bytes(gold))
    (t / "receipt.json").write_text(json.dumps({"episode_id": ep.episode_id, "episode_public_sha256": sha256_obj(ep),
                                                "scorer_version": "pe-scorer-1.0.0"}))
    art = tmp_path / "art"
    art.mkdir()
    sub = submission_bytes(oracle_submission(ep, gold))
    (art / "submission.json").write_bytes(sub)
    (art / "execution.json").write_text(json.dumps(oracle_execution_obj(sub, ep)))
    assert grade(t, art, tmp_path / "v")["reward"] == 1.0
