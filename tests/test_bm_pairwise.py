"""The shared pairwise task shape (`dnaharness.bm.pairwise`).

Three things here can fail silently and make every downstream number wrong, so each gets a test that
asserts the mechanism rather than the output:

  1. option codes that collide with the model's own prose or with the item's text -> a clear answer
     comes back unmapped (or, worse, two options hit and the item is dropped from the mapped pool);
  2. a positional prior -- if gold sits in slot 0 more often than chance, a difference probe reads it
     off the intercept and every residual in the family is inflated;
  3. a gold leak into an agent-visible file, which turns the whole family into a text task.
"""
from __future__ import annotations

import json
import tomllib
from collections import Counter

import pytest

from dnaharness.bm import bm_scoring as S
from dnaharness.bm import pairwise as P

# --------------------------------------------------------------------------------- option codes


def test_code_pool_is_large_and_unique():
    assert len(P.CODE_POOL) == len(set(P.CODE_POOL)) == 16 * 5 * 16 * 8


def test_every_code_contains_a_digit_so_it_cannot_be_an_english_word():
    """The one property that makes prose collisions impossible rather than merely unlikely."""
    assert all(any(ch.isdigit() for ch in c) for c in P.CODE_POOL)


def test_codes_are_one_token_for_the_pick_scorer():
    for c in (P.CODE_POOL[0], P.CODE_POOL[777], P.CODE_POOL[-1]):
        assert S.pick_tokens(c) == [c.casefold()]


def test_codes_are_deterministic_and_condition_independent():
    a = P.assign_codes("item-1", 2, key="dms")
    assert a == P.assign_codes("item-1", 2, key="dms")
    assert len(set(a)) == 2


def test_codes_differ_between_items_and_between_families():
    assert P.assign_codes("item-1", 2, key="dms") != P.assign_codes("item-2", 2, key="dms")
    assert P.assign_codes("item-1", 2, key="dms") != P.assign_codes("item-1", 2, key="stab")


def test_codes_avoid_tokens_present_in_the_items_own_text():
    first = P.assign_codes("item-1", 2, key="dms")
    got = P.assign_codes("item-1", 2, key="dms", forbidden_text=[f"the assay used {first[0]} buffer"])
    assert first[0] not in got and len(set(got)) == 2


def test_assign_codes_rejects_k_below_two():
    with pytest.raises(ValueError):
        P.assign_codes("item-1", 1)


@pytest.mark.parametrize("sentence", [
    "{0}",
    "Answer: {0}",
    "reasoning</think>The less fit variant is {0}.",
    "**{0}**",
    "{0}-is-less-fit",                 # hyphen-joined: regression guard for pick_tokens
    "I pick {0}, not the other one.",
])
def test_a_code_is_mappable_in_realistic_prose(sentence):
    codes = P.assign_codes("item-xyz", 2, key="dms")
    gold = {"scorer": "pick", "answer": codes[1], "options": codes}
    got = S.score(sentence.format(codes[1]), gold)
    assert (got["mapped"], got["correct"]) == (True, True), sentence


def test_naming_both_codes_is_unmapped_not_guessed():
    codes = P.assign_codes("item-xyz", 2, key="dms")
    got = S.score(f"Between {codes[0]} and {codes[1]} it is hard to say", {
        "scorer": "pick", "answer": codes[1], "options": codes})
    assert (got["mapped"], got["correct"]) == (False, False)


# ----------------------------------------------------------------------------- positional balance


def test_gold_positions_are_exactly_balanced():
    ids = [f"i{n}" for n in range(1000)]
    pos = P.balanced_gold_positions(ids, 2, seed=7)
    assert Counter(pos.values()) == {0: 500, 1: 500}


def test_gold_positions_balanced_for_k_of_four():
    ids = [f"i{n}" for n in range(400)]
    assert Counter(P.balanced_gold_positions(ids, 4, seed=1).values()) == {0: 100, 1: 100, 2: 100, 3: 100}


def test_every_prefix_is_balanced_because_blocks_are_local():
    """A seeded screening slice is a PREFIX of the full corpus (configs/bm_gate.yaml `screen`), so a
    globally shuffled assignment would leave the screen and the build differently balanced."""
    ids = [f"i{n}" for n in range(3000)]
    pos = P.balanced_gold_positions(ids, 2, seed=3)
    for cut in (100, 500, 3000):
        c = Counter(pos[i] for i in ids[:cut])
        assert abs(c[0] - c[1]) <= 1, cut


def test_gold_positions_are_not_all_the_same_slot():
    pos = P.balanced_gold_positions([f"i{n}" for n in range(20)], 2, seed=0)
    assert len(set(pos.values())) == 2


# ------------------------------------------------------------------------------ item + condition


def _cand(cid, bio, value):
    return P.Candidate(cid=cid, bio=bio, shuf=bio[::-1], value=value)


def _item(item_id="A1:assay1:v1_v2", answer_slot=0):
    return P.PairItem(item_id=item_id,
                      candidates=(_cand("V12G", "MKAAG" * 8, -1.2), _cand("L44P", "MKAAL" * 8, -0.1)),
                      answer_slot=answer_slot, text={"assay": "growth rate in yeast, log2 enrichment"},
                      extra_text={"mutations": "V12G vs L44P"}, cluster="assay1",
                      index={"assay": "assay1"})


def test_pair_item_rejects_an_out_of_range_answer_slot():
    with pytest.raises(ValueError):
        P.PairItem(item_id="x", candidates=(_cand("a", "MK", 0.0),), answer_slot=3)


def test_condition_rejects_an_unknown_bio_channel():
    with pytest.raises(ValueError):
        P.Condition("weird", bio="sideways")


def test_stock_ladder_covers_the_four_documented_rungs():
    assert [c.name for c in P.LADDER] == ["wt", "shuf_bio", "no_bio", "conf_swap"]
    assert [c.bio for c in P.LADDER] == ["wt", "shuf", "x", "swap"]
    assert sum(c.needs_gold_b for c in P.LADDER) == 1


# ------------------------------------------------------------------------------- the written tasks

def _instruction(item, codes, shown, cond):
    lines = "\n".join(f"- `{c}`" for c in codes)
    return (f"# Which variant is less fit?\n\n{shown.get('assay', '(assay withheld)')}\n\n"
            f"{lines}\n" + P.ANSWER_BLOCK.format(codes=", ".join(codes)))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("bm-pwtest")
    pw = P.PairwiseWriter("pwtest", kind="PROT", bio_key="protein",
                          text_keys=("assay", "mutations"), instruction=_instruction, out_dir=out)
    items = [_item(f"A1:assay1:pair{n}", answer_slot=n % 2) for n in range(6)]
    for it in items:
        swap = P.Swap(slot=1, bio="MKWWW" * 8, donor_id="donor:Q9XYZ1",
                      answer_slot=1, stale_slot=it.answer_slot)
        for cond in P.LADDER:
            pw.emit(it, cond, swap=swap if cond.needs_gold_b else None)
    res = pw.close()
    idx = {json.loads(l)["task_name"]: json.loads(l)
           for l in (out / "_meta" / "index.jsonl").read_text().splitlines() if l.strip()}
    payload = {json.loads(l)["handle"]: json.loads(l)
               for l in (out / "_meta" / "payload.jsonl").read_text().splitlines() if l.strip()}
    return {"dir": out, "res": res, "index": idx, "payload": payload, "items": items, "pw": pw}


def test_one_task_per_item_per_condition(built):
    assert built["res"]["emitted"] == 6 * len(P.LADDER)
    assert built["res"]["index_size"] == 6 * len(P.LADDER)
    assert sorted(p.name for p in built["dir"].iterdir() if p.is_dir() and p.name != "_meta") == \
        sorted(c.name for c in P.LADDER)


def test_environment_holds_only_inputs_json(built):
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        assert sorted(p.name for p in (tdir / "environment").iterdir()) == ["inputs.json"]


def test_input_keys_are_whitelisted(built):
    allowed = built["pw"].allowed_input_keys()
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        assert set(inputs) <= allowed, tdir
        assert set(inputs["candidates"][0]) <= {"code", "protein"}


def test_no_bio_condition_shows_codes_but_no_handles(built):
    """The construction check as a file-level fact: with the handles gone the item is unanswerable,
    so any above-chance score in `no_bio` is a prompt leak, not model skill."""
    n = 0
    for tdir in (built["dir"] / "no_bio").iterdir():
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        assert all(set(c) == {"code"} for c in inputs["candidates"])
        assert "PROT:" not in json.dumps(inputs)
        n += 1
    assert n == 6


def test_gold_never_appears_in_an_agent_visible_file(built):
    """Every code appears -- they are the option list. What must not appear is any candidate
    identity, measured value or donor provenance, since each of those names the winner."""
    n = 0
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        meta = built["index"][tdir.name]
        visible = ((tdir / "instruction.md").read_text()
                   + (tdir / "environment" / "inputs.json").read_text()
                   + (tdir / "task.toml").read_text())
        for leak in [*meta["cand_ids"], *(str(v) for v in meta["cand_values"]),
                     str(meta["swap_donor"] or "")]:
            if leak:
                assert leak not in visible, (tdir, leak)
        n += 1
    assert n == 6 * len(P.LADDER)


def test_task_name_is_an_opaque_hmac_carrying_neither_item_nor_condition(built):
    """A substring check on the condition name would be vacuous here ('wt' is inside 'pwtest'), so
    the real property is the shape: family prefix plus 12 hex digits and nothing else."""
    import re
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        meta = built["index"][tdir.name]
        assert re.fullmatch(r"bm-pwtest-[0-9a-f]{12}", tdir.name), tdir.name
        assert meta["item_id"] not in tdir.name
    # the same item in two conditions gets two unrelated names
    names = {(m["item_id"], m["condition"]): m["task_name"] for m in built["index"].values()}
    one = [v for (i, _c), v in names.items() if i == "A1:assay1:pair0"]
    assert len(set(one)) == len(P.LADDER)


def test_the_same_sequence_gets_different_handles_in_different_items(built):
    """Handles are keyed on item_id, so a repeated sequence cannot be recognised across items."""
    by_seq = {}
    for h, p in built["payload"].items():
        by_seq.setdefault(p["sequence"], set()).add(h)
    reused = [s for s, hs in by_seq.items() if len(hs) > 1]
    assert reused, "fixture should reuse sequences across items"
    for s in reused:
        assert len(by_seq[s]) > 1


def test_codes_are_identical_across_conditions_for_one_item(built):
    per_item = {}
    for meta in built["index"].values():
        per_item.setdefault(meta["item_id"], set()).add(tuple(meta["cand_codes"]))
    assert all(len(v) == 1 for v in per_item.values())


def test_gold_answer_follows_the_items_answer_slot(built):
    for meta in built["index"].values():
        if meta["bio_source"] != "swap":
            assert meta["gold"]["answer"] == meta["cand_codes"][meta["item_answer_slot"]]


def test_shuffled_condition_changes_the_payload_but_not_the_question(built):
    wt = {m["item_id"]: m for m in built["index"].values() if m["condition"] == "wt"}
    for meta in built["index"].values():
        if meta["condition"] != "shuf_bio":
            continue
        assert meta["gold"] == wt[meta["item_id"]]["gold"]
        assert meta["bio_source"] == "shuf"


def test_conflict_condition_carries_gold_b_oriented_bio_first(built):
    n = 0
    for meta in built["index"].values():
        if meta["condition"] != "conf_swap":
            continue
        assert meta["gold"]["answer"] == meta["cand_codes"][1]              # what the swapped bio implies
        assert meta["gold_b"]["answer"] == meta["cand_codes"][meta["item_answer_slot"]]
        assert meta["swap_slot"] == 1 and meta["swap_donor"] == "donor:Q9XYZ1"
        n += 1
    assert n == 6


def test_only_the_conflict_condition_has_gold_b(built):
    assert {m["condition"] for m in built["index"].values() if "gold_b" in m} == {"conf_swap"}


def test_swap_replaces_exactly_one_slots_sequence(built):
    for tdir in (built["dir"] / "conf_swap").iterdir():
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        seqs = [built["payload"][c["protein"]]["sequence"] for c in inputs["candidates"]]
        assert seqs[1] == "MKWWW" * 8 and seqs[0] != "MKWWW" * 8


def test_solution_solves_the_task(built):
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        gold = json.loads((tdir / "tests" / "gold.json").read_text())
        answer = (tdir / "solution" / "solve.sh").read_text().split("EOF_ANSWER")[1].strip()
        assert S.score(answer, gold)["correct"] is True, tdir


def test_task_toml_metadata_is_opaque(built):
    for tdir in built["dir"].glob("*/bm-pwtest-*"):
        meta = tomllib.loads((tdir / "task.toml").read_text())["metadata"]
        assert meta["benchmark"] == "bm-pwtest" and meta["access"] == "eval"
        assert "answer" not in json.dumps(meta).lower()


# --------------------------------------------------------------------------- guards on the writer


def test_emit_refuses_an_index_key_that_would_shadow_a_taskwriter_builtin(tmp_path):
    """goprot overwrote its own `family` column exactly this way."""
    pw = P.PairwiseWriter("pwguard", kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, out_dir=tmp_path)
    it = _item()
    it.index = {"family": "clobbered"}
    with pytest.raises(ValueError, match="overwrite TaskWriter built-ins"):
        pw.emit(it, P.LADDER[0])


def test_emit_refuses_a_text_field_outside_the_whitelist(tmp_path):
    pw = P.PairwiseWriter("pwguard2", kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, out_dir=tmp_path)
    it = _item()
    it.text = {"assay": "x", "sneaky_hint": "the answer is the first one"}
    with pytest.raises(ValueError, match="not in text_keys"):
        pw.emit(it, P.LADDER[0])


def test_swap_condition_without_a_swap_raises(tmp_path):
    pw = P.PairwiseWriter("pwguard3", kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, out_dir=tmp_path)
    with pytest.raises(ValueError, match="needs a Swap"):
        pw.emit(_item(), P.Condition("conf_swap", bio="swap"))


def test_shuffled_condition_without_shuf_content_raises(tmp_path):
    pw = P.PairwiseWriter("pwguard4", kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, out_dir=tmp_path)
    it = P.PairItem(item_id="x", answer_slot=0, text={"assay": "a"},
                    candidates=(P.Candidate("a", "MKAA"), P.Candidate("b", "MKAB")))
    with pytest.raises(ValueError, match="no `shuf` content"):
        pw.emit(it, P.Condition("shuf_bio", bio="shuf"))


def test_writer_rejects_a_lowercase_handle_kind(tmp_path):
    with pytest.raises(ValueError, match="uppercase"):
        P.PairwiseWriter("pwguard5", kind="prot", bio_key="protein", text_keys=(),
                         instruction=_instruction, out_dir=tmp_path)


def test_writer_rejects_a_scorer_that_is_not_pick_or_rank(tmp_path):
    with pytest.raises(ValueError, match="pick or rank"):
        P.PairwiseWriter("pwguard6", kind="PROT", bio_key="protein", text_keys=(),
                         instruction=_instruction, scorer="choice", out_dir=tmp_path)


def test_rank_scorer_emits_a_full_order(tmp_path):
    pw = P.PairwiseWriter("pwrank", kind="PROT", bio_key="protein", text_keys=("assay",),
                          instruction=_instruction, scorer="rank", out_dir=tmp_path)
    it = P.PairItem(item_id="r1", answer_slot=1, text={"assay": "a"},
                    candidates=tuple(_cand(f"c{n}", "MK" + "A" * n, float(n)) for n in range(3)))
    pw.emit(it, P.LADDER[0])
    pw.close()
    meta = [json.loads(l) for l in (tmp_path / "_meta" / "index.jsonl").read_text().splitlines() if l.strip()][0]
    gold = meta["gold"]
    assert gold["scorer"] == "rank" and gold["order"][0] == meta["cand_codes"][1]
    assert sorted(gold["order"]) == sorted(meta["cand_codes"])


def test_manifest_rows_are_parquet_safe(tmp_path):
    pd = pytest.importorskip("pandas")
    items = [_item(f"i{n}", answer_slot=n % 2) for n in range(4)]
    df = pd.DataFrame(P.manifest_rows(items, codes={i.item_id: P.assign_codes(i.item_id, 2) for i in items}))
    df.to_parquet(tmp_path / "m.parquet")
    back = pd.read_parquet(tmp_path / "m.parquet")
    assert len(back) == 4 and set(back.columns) >= {"item_id", "cluster", "answer_slot", "cand_ids"}
    assert json.loads(back.cand_ids.iloc[0]) == ["V12G", "L44P"]
