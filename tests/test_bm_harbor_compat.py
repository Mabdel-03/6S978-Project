"""Pairwise tasks must round-trip through the machinery the six survey families already use.

`pairwise.py` is new code writing into old plumbing, and the plumbing has sharp edges that were
found the hard way: `runner.iter_tasks` takes ONE condition dir, `collect.load_answers` globs only
`<cond>/answers.jsonl`, and `TaskWriter.add` lets an `index` key shadow its own built-ins. None of
that is visible from reading `pairwise.py`, so it is asserted end to end here: build tasks, read them
back with the real runner, score synthetic answers with the real collector.
"""
from __future__ import annotations

import json
import tomllib

import pytest

from dnaharness.bm import collect, pairwise as P, runner
from dnaharness.bm.harbor import dataset_root, runs_root

FAMILY = "pwcompat"
MODEL = "fake-model"


def _instruction(item, codes, shown, cond):
    return f"# Which wins?\n\n{shown.get('assay', '(withheld)')}\n\n" + P.ANSWER_BLOCK.format(
        codes=", ".join(codes))


def _cand(cid, bio, value):
    return P.Candidate(cid=cid, bio=bio, shuf=bio[::-1], value=value)


@pytest.fixture(scope="module")
def built():
    """Written to the real dataset root under the throwaway DNAH_ROOT that conftest sets, so the
    collector's own path helpers are exercised rather than bypassed."""
    items = []
    ids = [f"{FAMILY}:pair{n}" for n in range(8)]
    pos = P.balanced_gold_positions(ids, 2, seed=11)
    for iid in ids:
        items.append(P.PairItem(
            item_id=iid, answer_slot=pos[iid], cluster="assayA",
            candidates=(_cand(f"{iid}:A", "MKAAG" * 9, -1.0), _cand(f"{iid}:B", "MKAAL" * 9, -0.2)),
            text={"assay": "growth rate, log2 enrichment"}, index={"assay": "assayA"}))
    pw = P.PairwiseWriter(FAMILY, kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, overwrite=True)
    for it in items:
        swap = P.Swap(slot=0, bio="MKWWW" * 9, donor_id="donor:1",
                      answer_slot=0, stale_slot=it.answer_slot)
        for cond in P.LADDER:
            pw.emit(it, cond, swap=swap if cond.needs_gold_b else None)
    pw.close()
    return {"root": dataset_root(FAMILY), "items": items, "codes": pw.codes}


# ------------------------------------------------------------------------------- Harbor validity


def test_task_toml_validates_with_harbor(built):
    pytest.importorskip("harbor")
    from harbor.models.task.config import TaskConfig
    n = 0
    for tdir in sorted(built["root"].glob("*/bm-pwcompat-*"))[:20]:
        cfg = TaskConfig.model_validate(tomllib.loads((tdir / "task.toml").read_text()))
        assert cfg.environment.workdir == "/task"
        assert cfg.verifier.environment_mode.value == "shared"
        assert cfg.environment.docker_image.endswith(".sif")
        n += 1
    assert n > 0


def test_every_task_has_the_four_verifier_files(built):
    for tdir in built["root"].glob("*/bm-pwcompat-*"):
        assert sorted(p.name for p in (tdir / "tests").iterdir()) == \
            ["bm_scoring.py", "gold.json", "score.py", "test.sh"]


def test_the_shipped_scorer_is_the_host_scorer_byte_for_byte(built):
    """Task dirs carry a copy of bm_scoring.py; if it drifts from the host module, in-sandbox and
    authoritative scores disagree and the disagreement is invisible."""
    from dnaharness.bm.harbor import SCORING_PY
    want = SCORING_PY.read_text()
    for tdir in sorted(built["root"].glob("*/bm-pwcompat-*"))[:5]:
        assert (tdir / "tests" / "bm_scoring.py").read_text() == want


# --------------------------------------------------------------------------------- the runner


def test_iter_tasks_resolves_every_handle_to_its_payload(built):
    n = 0
    for cond in ("wt", "shuf_bio", "conf_swap"):
        for t in runner.iter_tasks(built["root"] / cond):
            handles = [c["protein"] for c in t.inputs["candidates"]]
            assert len(handles) == 2 and set(handles) <= set(t.payload)
            assert all(t.payload[h]["sequence"] for h in handles)
            n += 1
    assert n == 8 * 3


def test_iter_tasks_on_the_construction_check_finds_no_biological_input(built):
    for t in runner.iter_tasks(built["root"] / "no_bio"):
        assert t.payload == {}
        assert all(set(c) == {"code"} for c in t.inputs["candidates"])


def test_shuffled_condition_serves_different_bytes_than_wt(built):
    def seqs(cond):
        out = {}
        for t in runner.iter_tasks(built["root"] / cond):
            out[t.name] = [t.payload[c["protein"]]["sequence"] for c in t.inputs["candidates"]]
        return out
    wt, sh = seqs("wt"), seqs("shuf_bio")
    assert len(sh) == 8
    assert not set(wt) & set(sh), "task names are per-condition HMACs, so they must not collide"
    assert sorted(sum(sh.values(), [])) != sorted(sum(wt.values(), []))


def test_iter_tasks_sharding_partitions_the_condition(built):
    a = {t.name for t in runner.iter_tasks(built["root"] / "wt", shard="0/2")}
    b = {t.name for t in runner.iter_tasks(built["root"] / "wt", shard="1/2")}
    assert not a & b and len(a | b) == 8


# ---------------------------------------------------------------------------------- the collector


def _write_answers(root, policy):
    """policy(index_row) -> the answer string a model would emit."""
    idx = collect.load_index(FAMILY)
    for cond, g in idx.groupby("condition"):
        out = runs_root(FAMILY) / MODEL / cond / "answers.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            for _, r in g.iterrows():
                fh.write(json.dumps({"task_name": r.task_name, "answer": policy(r), "raw": None,
                                     "meta": {}}) + "\n")
    return idx


def test_a_perfect_model_scores_one_and_an_oracle_slot_model_scores_chance(built):
    pytest.importorskip("pandas")
    idx = _write_answers(built["root"], lambda r: f"Answer: {r.gold['answer']}")
    df = collect.score_frame(idx, collect.load_answers(FAMILY, MODEL))
    assert len(df) == 8 * len(P.LADDER)
    assert df.mapped.all() and df.score.mean() == 1.0

    _write_answers(built["root"], lambda r: f"Answer: {r.cand_codes[0]}")
    df0 = collect.score_frame(collect.load_index(FAMILY), collect.load_answers(FAMILY, MODEL))
    wt = df0[df0.condition == "wt"]
    assert wt.score.mean() == pytest.approx(0.5), "balanced_gold_positions should make slot 0 chance"


def test_an_unmapped_answer_is_scored_zero_and_flagged(built):
    pytest.importorskip("pandas")
    idx = _write_answers(built["root"], lambda r: "I cannot tell from the sequences alone.")
    df = collect.score_frame(idx, collect.load_answers(FAMILY, MODEL))
    assert not df.mapped.any() and df.score.sum() == 0.0


def test_naming_both_candidates_is_unmapped_not_half_credit(built):
    pytest.importorskip("pandas")
    idx = _write_answers(built["root"], lambda r: f"either {r.cand_codes[0]} or {r.cand_codes[1]}")
    df = collect.score_frame(idx, collect.load_answers(FAMILY, MODEL))
    assert not df.mapped.any()


def test_summarize_reports_the_conflict_split_against_gold_b(built):
    """A model that always follows the biological input must show follow_bio_A = 1 and
    follow_text_B = 0 on conf_swap -- the orientation `Swap` documents."""
    pytest.importorskip("pandas")
    idx = _write_answers(built["root"], lambda r: f"Answer: {r.gold['answer']}")
    df = collect.score_frame(idx, collect.load_answers(FAMILY, MODEL))
    s = collect.summarize(df).set_index("condition")
    assert s.loc["conf_swap", "follow_bio_A"] == 1.0
    stale_differs = [r for _, r in idx.iterrows()
                     if r.condition == "conf_swap" and r.gold["answer"] != r.gold_b["answer"]]
    assert stale_differs, "fixture must contain items where the swap actually flips the answer"
    assert s.loc["conf_swap", "follow_text_B"] < 1.0


def test_summarize_pairs_conditions_against_wt_on_shared_items(built):
    pytest.importorskip("pandas")
    idx = _write_answers(built["root"], lambda r: f"Answer: {r.gold['answer']}")
    df = collect.score_frame(idx, collect.load_answers(FAMILY, MODEL))
    s = collect.summarize(df).set_index("condition")
    for cond in ("shuf_bio", "no_bio", "conf_swap"):
        assert s.loc[cond, "n_paired"] == 8, cond
        assert s.loc[cond, "delta_vs_ref"] == 0.0, cond        # this model is right everywhere
    # gold is unchanged in shuf_bio / no_bio, so a gold-following model answers identically to wt;
    # conf_swap moves gold to slot 0, so it flips on exactly the items whose gold was slot 1.
    assert s.loc["shuf_bio", "flip_rate"] == 0.0 and s.loc["no_bio", "flip_rate"] == 0.0
    assert s.loc["conf_swap", "flip_rate"] == pytest.approx(0.5)


def test_index_carries_the_grouping_key_every_probe_needs(built):
    pytest.importorskip("pandas")
    idx = collect.load_index(FAMILY)
    assert set(idx.columns) >= {"item_id", "condition", "cluster", "cand_codes", "cand_values",
                                "bio_source", "answer_slot", "split"}
    assert (idx.cluster == "assayA").all()
    assert idx.family.unique().tolist() == [FAMILY], "index `family` must not be shadowed"
