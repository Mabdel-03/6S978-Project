"""Paths, seeds and thresholds for bm-regcomp."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "regcomp"
RAW = FAM / "raw"
V1 = FAM / "v1"
EMB = FAM / "emb"
RESULTS = REPO / "results" / "bm" / "regcomp"

SEED = 20261127
CELLS = ("HepG2", "K562", "WTC11")
CELL_TEXT = {"HepG2": "liver-derived HepG2 cells", "K562": "erythroleukemia K562 cells",
             "WTC11": "induced pluripotent WTC11 stem cells"}
# Top QUARTILE = high (True), bottom quartile = low (False), the middle half UNKNOWN (gate v7). The first screen
# used terciles: every composition split's ceiling fell short (pairs-id 0.644, pairs-ood 0.696, triads 0.588) with
# healthy premiums (+0.09 to +0.14), i.e. extraction-limited -- too many facts sat near the activity boundary.
# "Raise the margin" is repair 1 on docs/BM_GATE.md's menu. First-screen metrics: results/bm/regcomp/v1_first_screen.
LO_Q, HI_Q = 1 / 4, 3 / 4
EVAL_FRACTION = 0.25
OVERLAP_K = 40                     # an eval element sharing ANY 40-mer with a train element is purged
HELD_OUT_CELL_PAIR = ("K562", "WTC11")   # never composed together in training, in either order
SPLITS = ("train-atoms", "train-pairs", "atoms", "pairs-id", "pairs-ood", "triads")
EVAL_SPLITS = ("atoms", "pairs-id", "pairs-ood", "triads")
MAX_ITEMS = {"train-atoms": 30000, "train-pairs": 30000, "atoms": 3000, "pairs-id": 3000, "pairs-ood": 3000,
             "triads": 3000}
MAX_ELEMENTS = {"train": 60000, "eval": 20000}    # seeded subsample of the pool per side


def phrase(prop: str, negated: bool, code: str) -> str:
    """`prop` is `<ENTITY>.<cell>`; e.g. ('A.HepG2', False, 'KIM4') -> 'element KIM4 drives high expression in ...'."""
    cell = prop.split(".", 1)[1]
    level = "low" if negated else "high"
    return f"element {code} drives {level} expression in {CELL_TEXT[cell]}"
