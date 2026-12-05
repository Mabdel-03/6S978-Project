"""bm_scoring.py is copied byte-for-byte into every generated task's tests/ dir, so a change to it
silently changes how six finished families score. These are the frozen contracts: the four original
scorers' exact outputs, the helpers they rest on, and the stdlib-only import rule."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from dnaharness.bm import bm_scoring as S

SCORING_PY = Path(S.__file__)

# ---------------------------------------------------------------------------- the helper contracts


@pytest.mark.parametrize("raw, want", [
    (None, ""),
    ("  T cell  ", "t cell"),
    ("Line\nbreak", "line break"),
    # + - ' / are kept; `\w` is Unicode-aware, so non-ASCII letters survive too
    ("CD4+ T-cell's/α", "cd4+ t-cell's/α"),
    ("T cell (CD4+)", "t cell cd4+"),             # other punctuation -> space, then collapsed
    ("a   b", "a b"),
])
def test_norm_frozen(raw, want):
    assert S.norm(raw) == want


@pytest.mark.parametrize("raw, want", [
    ("plain", "plain"),
    ("reasoning</think>  final  ", "final"),
    ("a</think>b</think>c", "c"),                  # the LAST closing tag wins
    ("blah Answer: yes", "yes"),
    ("Answer: a\nAnswer: b", "b"),                 # the LAST cue wins
    ("yes<|im_end|>trailing", "yes"),
    ("yes<end_of_turn>x", "yes"),
    ("think</think>Answer: ZOR<|eot_id|>", "ZOR"),  # tag then cue then end token
    (None, ""),
])
def test_final_segment_frozen(raw, want):
    assert S.final_segment(raw) == want


CELLS = ["T cell", "B cell"]


@pytest.mark.parametrize("answer, options, want", [
    ("T cell", CELLS, "T cell"),                                    # 1 exact
    ("t cell.", CELLS, "T cell"),                                   # 2 normalised
    ("I think this is a T cell, probably.", CELLS, "T cell"),       # 3 unique containment
    ("mono", ["monocyte", "macrophage"], "monocyte"),               # 5 unique prefix
    ("mo", ["monocyte", "macrophage"], None),                       # prefix needs len >= 3
    ("T cell or B cell", CELLS, None),                              # ambiguous -> unmapped
    ("", CELLS, None),
    (None, CELLS, None),
])
def test_map_choice_cascade_frozen(answer, options, want):
    assert S.map_choice(answer, options) == want


def test_map_choice_longest_contained_wins():
    """Step 4: several options contained, the strictly longest decides."""
    assert S.map_choice("this is a regulatory T cell", ["T cell", "regulatory T cell"]) == "regulatory T cell"


@pytest.mark.parametrize("answer, want", [
    ("GO:0005515", ["GO:0005515"]),
    ("GO:0005515 GO:0005515", ["GO:0005515"]),                      # de-duplicated, order kept
    ("b GO:0003674 a GO:0005515", ["GO:0003674", "GO:0005515"]),
    ("GO:123", []),                                                 # exactly 7 digits required
    ("<think>GO:0005515</think>", ["GO:0005515"]),                  # parsed over the WHOLE answer
    (None, []),
])
def test_parse_go_frozen(answer, want):
    assert S.parse_go(answer) == want


# ---------------------------------------------------------------- the four original scorer contracts

CHOICE_GOLD = {"scorer": "choice", "answer": "T cell", "options": CELLS}
BINARY_GOLD = {"scorer": "binary", "answer": "yes"}
GO_GOLD = {"scorer": "go_set", "terms": ["GO:0005515"]}
TEXT_GOLD = {"scorer": "text", "reference": "Binds actin."}

CONTRACT = [
    # (gold, answer, expected subset of the returned dict)
    (CHOICE_GOLD, "T cell", {"predicted": "T cell", "mapped": True, "correct": True}),
    (CHOICE_GOLD, "B cell", {"predicted": "B cell", "mapped": True, "correct": False}),
    (CHOICE_GOLD, "reasoning</think>Answer: T cell", {"predicted": "T cell", "mapped": True, "correct": True}),
    (CHOICE_GOLD, "no idea", {"predicted": None, "mapped": False, "correct": False}),
    (CHOICE_GOLD, None, {"predicted": None, "mapped": False, "correct": False}),

    (BINARY_GOLD, "Yes.", {"predicted": "yes", "mapped": True, "correct": True}),
    (BINARY_GOLD, "no", {"predicted": "no", "mapped": True, "correct": False}),
    (BINARY_GOLD, "The answer is yes", {"predicted": "yes", "mapped": True, "correct": True}),
    # both labels present and the first word is a label, but a label follows -> unmapped, NOT "yes"
    (BINARY_GOLD, "yes, because no other option fits", {"predicted": None, "mapped": False, "correct": False}),
    (BINARY_GOLD, "yes and no", {"predicted": None, "mapped": False, "correct": False}),

    (TEXT_GOLD, "think</think>  Binds actin.  ", {"predicted": "Binds actin.", "mapped": True, "correct": None}),
    # score_text strips the think tag but NOT the "Answer:" cue -- deliberate, it keeps whole descriptions
    (TEXT_GOLD, "Answer: Binds actin.", {"predicted": "Answer: Binds actin.", "mapped": True, "correct": None}),
    (TEXT_GOLD, None, {"predicted": "", "mapped": False, "correct": None}),
]


@pytest.mark.parametrize("gold, answer, want", CONTRACT)
def test_original_scorer_contract(gold, answer, want):
    got = S.score(answer, gold)
    for k, v in want.items():
        assert got[k] == v, f"{gold['scorer']}({answer!r})[{k}]: {got[k]!r} != {v!r}"


def test_go_set_returns_f1_not_bool():
    """`correct` is a FLOAT for go_set. collect.score_frame casts it, so this must not become a bool."""
    got = S.score("GO:0005515 and GO:0003674", GO_GOLD)
    assert got["correct"] == pytest.approx(2 / 3)
    assert got["precision_raw"] == pytest.approx(0.5)
    assert got["recall_raw"] == pytest.approx(1.0)
    assert got["n_pred"] == 2
    assert S.score("nothing here", GO_GOLD)["correct"] == 0.0


def test_text_scorer_correct_is_none():
    """None, not 0.0: the host computes corpus metrics. tests/score.py turns it into 0.0 in
    reward.json while collect keeps it NaN -- both rely on None here."""
    assert S.score("anything", TEXT_GOLD)["correct"] is None


# ------------------------------------------------------------------------------- the module contract


def test_scorer_registry_exact():
    assert set(S.SCORERS) == {"choice", "binary", "go_set", "text", "pick", "rank"}


def test_unknown_scorer_raises_keyerror():
    with pytest.raises(KeyError):
        S.score("x", {"scorer": "nope"})


def test_every_scorer_tolerates_none_answer():
    golds = [CHOICE_GOLD, BINARY_GOLD, GO_GOLD, TEXT_GOLD,
             {"scorer": "pick", "answer": "KIM", "options": ["KIM", "ZOR"]},
             {"scorer": "rank", "order": ["KIM", "ZOR"], "options": ["KIM", "ZOR"]}]
    for g in golds:
        got = S.score(None, g)
        assert got["mapped"] is False, g["scorer"]


def test_scoring_module_is_stdlib_only():
    """It runs inside the task sandbox with PYTHONPATH=/opt/dnah and no third-party packages."""
    allowed = {"re", "typing", "__future__", "collections", "json", "math"}
    tree = ast.parse(SCORING_PY.read_text())
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            seen.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            seen.add(node.module.split(".")[0])
    assert seen <= allowed, f"non-stdlib imports in bm_scoring.py: {sorted(seen - allowed)}"


def test_scoring_module_defines_no_module_level_io():
    """No open()/Path/environ at import time: the sandbox imports this with HF_HUB_OFFLINE and a dead proxy."""
    src = SCORING_PY.read_text()
    for forbidden in ("open(", "os.environ", "requests", "urllib", "subprocess"):
        assert forbidden not in src, forbidden
