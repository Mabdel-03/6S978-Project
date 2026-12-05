"""The `pick` and `rank` scorers (OOD-reasoning families). The design rule under test throughout:
an ambiguous answer must come back UNMAPPED, never confidently wrong. A wrong-but-mapped answer is
indistinguishable from a model that read the biological input and got it wrong, which is exactly the
distinction these families exist to measure."""
from __future__ import annotations

import pytest

from dnaharness.bm import bm_scoring as S

OPTS = ["KIM", "ZOR"]
PICK = {"scorer": "pick", "answer": "ZOR", "options": OPTS}


# ------------------------------------------------------------------------------------------- pick


@pytest.mark.parametrize("answer, pred, correct", [
    ("ZOR", "ZOR", True),
    ("KIM", "KIM", False),
    ("zor", "ZOR", True),                                   # casefolded
    ("Answer: ZOR", "ZOR", True),
    ("long reasoning</think>Answer: ZOR", "ZOR", True),
    ("The less fit variant is ZOR.", "ZOR", True),
    ("ZOR<|im_end|>", "ZOR", True),
])
def test_pick_unambiguous(answer, pred, correct):
    got = S.score(answer, PICK)
    assert (got["predicted"], got["mapped"], got["correct"]) == (pred, True, correct)


def test_pick_refuses_to_guess_when_both_options_appear_on_one_line():
    """The case that makes `choice` unsafe here. With options ["A","B"], map_choice would return "A"
    for an answer that said B, via its prefix rule. `pick` reports unmapped instead."""
    got = S.score("I compared KIM and ZOR carefully.", PICK)
    assert got["mapped"] is False
    assert got["predicted"] is None
    assert got["correct"] is False
    assert got["n_hits"] == 2


def test_pick_last_decisive_line_breaks_a_tie():
    got = S.score("Candidates: KIM vs ZOR\nMy answer is ZOR", PICK)
    assert (got["predicted"], got["mapped"], got["correct"]) == ("ZOR", True, True)
    assert got["n_hits"] == 2


def test_pick_tie_break_ignores_blank_trailing_lines():
    got = S.score("KIM or ZOR?\nZOR\n\n   \n", PICK)
    assert got["predicted"] == "ZOR"


def test_pick_tie_break_still_unmapped_if_last_lines_stay_ambiguous():
    got = S.score("ZOR beats KIM\nKIM beats ZOR", PICK)
    assert got["mapped"] is False


def test_pick_no_substring_or_prefix_matching():
    """`ZO` must not match ZOR, and a word merely containing an option must not match."""
    assert S.score("ZO", PICK)["mapped"] is False
    assert S.score("ZORRO", PICK)["mapped"] is False
    assert S.score("unZORed", PICK)["mapped"] is False


def test_pick_handles_as_options():
    """An option may itself be a handle; _PICK_TOKEN matches it as a single token."""
    h = ["<PROT:0123456789abcdef>", "<PROT:fedcba9876543210>"]
    gold = {"scorer": "pick", "answer": h[1], "options": h}
    got = S.score(f"The answer is {h[1]}", gold)
    assert (got["predicted"], got["correct"]) == (h[1], True)


def test_pick_supports_more_than_two_options():
    opts = ["KIM", "ZOR", "VAX", "QUB"]
    gold = {"scorer": "pick", "answer": "VAX", "options": opts}
    assert S.score("VAX", gold)["correct"] is True
    assert S.score("QUB", gold)["correct"] is False


def test_pick_unmapped_implies_not_correct():
    for answer in (None, "", "no idea", "KIM and ZOR"):
        got = S.score(answer, PICK)
        if not got["mapped"]:
            assert got["correct"] is False, answer


# ------------------------------------------------------------------------------------------- rank

ORDER = ["AAA", "BBB", "CCC"]
RANK = {"scorer": "rank", "order": ORDER, "options": ORDER}


def test_rank_perfect_order():
    got = S.score("AAA BBB CCC", RANK)
    assert got["rho"] == pytest.approx(1.0)
    assert got["correct"] == pytest.approx(1.0)
    assert got["exact"] is True
    assert got["mapped"] is True
    assert got["n_parsed"] == 3


def test_rank_fully_reversed():
    """rho = -1 maps to correct = 0.0, so the harness reward stays non-negative."""
    got = S.score("CCC BBB AAA", RANK)
    assert got["rho"] == pytest.approx(-1.0)
    assert got["correct"] == pytest.approx(0.0)
    assert got["exact"] is False


def test_rank_single_swap_hand_computed():
    """"BBB AAA CCC": d^2 = 1 + 1 + 0 = 2, rho = 1 - 6*2/(3*8) = 0.5, correct = 0.75."""
    got = S.score("BBB AAA CCC", RANK)
    assert got["rho"] == pytest.approx(0.5)
    assert got["correct"] == pytest.approx(0.75)


def test_rank_partial_answer_is_scored_but_unmapped():
    """Unnamed options are appended in presented order, so a partial answer still gets credit,
    while `mapped` records that the parse was incomplete."""
    got = S.score("BBB", RANK)
    assert got["n_parsed"] == 1
    assert got["mapped"] is False
    assert got["predicted"] == "BBB"
    assert got["rho"] == pytest.approx(0.5)      # full order becomes BBB, AAA, CCC


def test_rank_first_occurrence_wins_and_dedups():
    got = S.score("AAA then BBB then AAA again then CCC", RANK)
    assert got["predicted"] == "AAA BBB CCC"
    assert got["exact"] is True


def test_rank_reads_only_the_final_segment():
    got = S.score("CCC BBB AAA</think>Answer: AAA BBB CCC", RANK)
    assert got["exact"] is True


def test_rank_correct_is_in_unit_interval_for_every_permutation():
    import itertools
    for perm in itertools.permutations(ORDER):
        got = S.score(" ".join(perm), RANK)
        assert 0.0 <= got["correct"] <= 1.0
        assert -1.0 <= got["rho"] <= 1.0


def test_rank_k_of_five_hand_computed():
    order = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    gold = {"scorer": "rank", "order": order, "options": order}
    # swap the two ends: d^2 = 16 + 0 + 0 + 0 + 16 = 32; rho = 1 - 6*32/(5*24) = 1 - 192/120 = -0.6
    got = S.score("EEE BBB CCC DDD AAA", gold)
    assert got["rho"] == pytest.approx(-0.6)
    assert got["correct"] == pytest.approx(0.2)


def test_rank_options_defaults_to_order():
    got = S.score("AAA BBB CCC", {"scorer": "rank", "order": ORDER})
    assert got["exact"] is True


def test_rank_single_option_is_trivially_perfect():
    """k = 1 would divide by zero in the rho formula; it is special-cased."""
    got = S.score("AAA", {"scorer": "rank", "order": ["AAA"], "options": ["AAA"]})
    assert got["rho"] == pytest.approx(1.0)
    assert got["correct"] == pytest.approx(1.0)
