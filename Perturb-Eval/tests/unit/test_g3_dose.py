"""P09 dose shape: label-sequence shapes are never forced monotone; incomplete or unresolved series are unresolved."""

from perturb_eval.data.dose import dose_shape
from perturb_eval.scoring.episode_scorer import SCORER_VERSION


def test_dose_shapes():
    assert dose_shape(["equivalent_mean"] * 4) == "flat"
    assert dose_shape(["equivalent_mean", "equivalent_mean", "up", "up"]) == "monotone_increasing"
    assert dose_shape(["equivalent_mean", "down", "down", "down"]) == "monotone_decreasing"
    assert dose_shape(["equivalent_mean", "up", "equivalent_mean", "down"]) == "nonmonotone"
    assert dose_shape(["up", "equivalent_mean", "up", "up"]) == "nonmonotone"
    assert dose_shape(["up", "unresolved", "up", "up"]) == "unresolved"
    assert dose_shape(["up", "up", "up"]) == "unresolved"  # missing level is never imputed
    assert dose_shape(["up", "ineligible", "up", "up"]) == "unresolved"
    # a constant non-zero series is monotone in its own sign (regression: all-down used to be "increasing")
    assert dose_shape(["down"] * 4) == "monotone_decreasing"
    assert dose_shape(["up"] * 4) == "monotone_increasing"
    assert dose_shape(["down", "down", "equivalent_mean", "equivalent_mean"]) == "monotone_increasing"
    assert dose_shape(["up", "up", "equivalent_mean", "equivalent_mean"]) == "monotone_decreasing"


def test_dose_shape_sign_symmetry():
    """Flipping every label's sign flips increasing<->decreasing and leaves flat/nonmonotone/unresolved alone."""
    import itertools

    flip = {"up": "down", "down": "up", "equivalent_mean": "equivalent_mean"}
    swap = {"monotone_increasing": "monotone_decreasing", "monotone_decreasing": "monotone_increasing"}
    for seq in itertools.product(["up", "down", "equivalent_mean"], repeat=4):
        a, b = dose_shape(list(seq)), dose_shape([flip[x] for x in seq])
        assert b == swap.get(a, a), (seq, a, b)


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

    import hashlib

    class _R:  # each dose arm sits on its own plate pair (DR-014)
        def __init__(self, c):
            self.control_group = f"plate{c}+plate9"

    def asset_of(c, g):
        return {"handle": "ctrl-" + hashlib.sha256(g.encode()).hexdigest()[:12], "gene_universe_sha256": "a" * 64,
                "sha256": hashlib.sha256(g.encode()).hexdigest(), "n_cells": 50}

    recs, sk = public_p09(pan, lambda c: _R(c), asset_of,
                          lambda p, c: {"handle": "sup-" + hashlib.sha256(c.encode()).hexdigest()[:12],
                                        "sha256": "c" * 64, "n_cells": 60}, symbol_of=lambda h: "SYM" + h[5:])
    assert {r.meta["variant"] for r in recs} == {"hidden", "dose_support"} and not sk
    for r in recs:
        ep = Episode.model_validate(r.episode)
        assert len(ep.queries) <= 32
        blob = canonical_bytes(r.episode).decode()
        for bad in ("G08i", '"test"', '"train"', "partition", "c100", "n100", "interpolation"):
            assert bad not in blob, bad
        if r.meta["variant"] == "dose_support":
            assert len(ep.support_observations) == 2 and len(ep.interventions) == 2
            assert ep.information_regime.value == "support"
        else:
            assert ep.information_regime.value == "closed"
        # one context and one plate-matched control per dose; every arm bound to its own dose's control
        assert len(ep.baseline_inputs) == 4 and len({b.handle for b in ep.baseline_inputs}) == 4
        ctl = {b.context_id: b.handle for b in ep.baseline_inputs}
        arms = [*ep.interventions, *(x for o in ep.support_observations for x in o.interventions)]
        assert {a.context_id for a in arms} <= set(ctl) and len({a.context_id for a in arms}) == len(arms)
        for a in arms:
            want = asset_of(None, f"plate{r.meta['doses'][str(a.dose.value)]}+plate9")["handle"]
            assert ctl[a.context_id] == want
        assert ep.evidence and ep.evidence[0].kind == "gene_annotation"
        assert all(f"{q.readout.id}=SYM{q.readout.id[5:]}" in ep.evidence[0].text for q in ep.queries)
    lab = {("G08i", f"c{int(d)}", g): {"label_e010": "up" if d > 50 else "equivalent_mean", "eligible": True,
                                       "delta": 0.3, "lower": 0.15, "upper": 0.45} for d in parts for g in genes}
    shapes = {("G08i", "CHEM:dex", ctx, g): {"shape": "monotone_increasing" if k % 3 else "unresolved"}
              for k, g in enumerate(genes)}
    golds = [Gold.model_validate(gold_p09(r, lab, shapes, LabelPolicy(), "audited_no_known_overlap")) for r in recs]
    # the private builder reads meta back from a sort_keys JSON index: gold must still follow the public query order
    from perturb_eval.tasks.common import TaskRecord

    for r in recs:
        rt = TaskRecord("P09", r.episode, None, json.loads(json.dumps(r.meta, sort_keys=True)))
        g = gold_p09(rt, lab, shapes, LabelPolicy(), "audited_no_known_overlap")
        assert [q["query_id"] for q in g["queries"]] == [q["query_id"] for q in r.episode["queries"]]
    assert any(len(r.meta["held_out_doses"]) == 2 for r in recs)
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


def test_shape_distribution_counts_the_shape_column_per_profile():
    """The label-file summary counts series shapes (2026-12-07: it counted DataFrame.shape, e.g. {"7": 1, "8736": 1})."""
    from perturb_eval.data.dose import shape_distribution

    rows = ([{"profile": "G08i", "shape": "flat"}] * 3 + [{"profile": "G08i", "shape": "nonmonotone"}]
            + [{"profile": "G08e", "shape": "unresolved"}] * 2)
    assert shape_distribution(rows) == {"G08e": {"unresolved": 2}, "G08i": {"flat": 3, "nonmonotone": 1}}
    assert shape_distribution([]) == {}


def test_served_readout_hash_covers_dose_shape_not_the_label_builder(monkeypatch):
    """A summary edit in data/dose.py must not move any served system's config hash; a dose_shape change must."""
    from perturb_eval.data import dose
    from perturb_eval.models import manifest

    h0 = manifest._dose_shape_sha()
    monkeypatch.setattr(dose, "DOSE_ORDER_NM", (1.0, 10.0, 100.0, 1000.0))
    assert manifest._dose_shape_sha() != h0
    monkeypatch.undo()
    monkeypatch.setattr(dose, "shape_distribution", lambda rows: {})
    assert manifest._dose_shape_sha() == h0
