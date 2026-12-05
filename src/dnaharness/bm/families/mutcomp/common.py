"""Paths, seeds and caps for bm-mutcomp.

  R/bm/mutcomp/raw/         ProteinGym_v1 parquet shards + reference_files/DMS_substitutions.csv
  R/bm/mutcomp/v1/          assay groups, split, <split>.items.jsonl, embedding jobs
  R/bm/mutcomp/emb/         ESM3 features (bm.esm3_embed), keyed "<DMS_id>|<mutant>" ("|WT" for wild type)
  R/datasets/bm-mutcomp-<split>/   Harbor tasks
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "mutcomp"
RAW = FAM / "raw"
PG = RAW / "ProteinGym_v1" / "DMS_substitutions"
REF = RAW / "ref" / "DMS_substitutions.csv"
V1 = FAM / "v1"
EMB = FAM / "emb"
RESULTS = REPO / "results" / "bm" / "mutcomp"

SEED = 20261127
MAX_LEN = 1024                   # ESM3 context used by bm.esm3_embed
IDENTITY_MIN = 0.30              # wild types linked if local identity >= 30% ...
COVERAGE_MIN = 0.50              # ... over >= 50% of the shorter sequence ...
Z_MIN = 8.0                      # ... AND the alignment score is >= 8 SD above residue-shuffled nulls
NULL_SHUFFLES = 5
EVAL_FRACTION = 0.30
MIN_DEEP_EVAL_GROUPS = 3         # eval must hold at least this many groups that carry k >= 3 variants
# Every deep-capable group goes to eval (gate v6). The first screen put only 4 deep assays (3 homology groups) in
# eval, and the deep bio probe's assay-clustered CI spanned 0.511-0.717 -- an underpowered test that failed
# `residual_lo` on power, not effect. Variants with >= 3 substitutions are never trained, so no deep-capable
# protein is needed in training at all. The first screen's metrics are kept in results/bm/mutcomp/v1_first_screen.
DEEP_ALL_EVAL = True
K_DEEP = (3, 8)                  # the held-out composition depth: 3 <= k <= 8
# A pair's scores must differ by >= 1.0 SD of its assay's scores (gate v7: repair 1 on docs/BM_GATE.md's menu,
# "raise the pair margin"). At 0.5 SD the deep split's bio probe was 0.568 [0.508, 0.634] over 9 assays -- many deep
# pairs are two near-dead variants whose difference is within the assay's noise. Screens at 0.5 SD are kept in
# results/bm/mutcomp/v1_first_screen (4 deep assays) and v1_v6_screen (9). This is the last change to family M:
# whatever the v7 screen shows is the result.
MARGIN_SD = 1.0
MAX_USES = 2                     # a variant appears in at most two pairs per split
SPLITS = ("train-singles", "train-k2", "singles", "k2", "deep")
EVAL_SPLITS = ("singles", "k2", "deep")
MAX_ITEMS = {"train-singles": 20000, "train-k2": 20000, "singles": 3000, "k2": 3000, "deep": 3000}

COARSE = {"Activity": "an activity", "Binding": "a binding", "Expression": "an expression",
          "OrganismalFitness": "an organismal-fitness", "Stability": "a stability"}
