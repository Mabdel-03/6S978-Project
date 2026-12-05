"""Paths, seeds, caps and pre-registered gate thresholds for bm-coup -- family T of the mechanism
suite (docs/MECHANISM_EVAL_PLAN.md).

  R/bm/coup/raw/MegaScale/      HF RosettaCommons/MegaScale: dataset2 (deltaG, 776,298 rows over 479
                                domains) + AlphaFold_model_PDBs (862 structures). CC-BY-4.0
  R/bm/coup/v1/                 triples.jsonl.gz, domains.fasta, clusters.tsv, split.json,
                                <split>.pairs.jsonl
  R/datasets/bm-coup-<split>/   Harbor tasks
  results/bm/coup/v1/           gate metrics

The law: ddG_double = ddG_1 + ddG_2 + coupling, and coupling is concentrated in residues that touch
in the folded structure (Carter 1984, Horovitz & Fersht 1990; Anfinsen 1973 for the premise).

Two facts measured at step 0 (docs/MECHANISM_EVAL_PLAN.md section 12) set the design:

1. Coupling is NEGATIVE in 87-96% of triples at every distance, median -1.0 kcal/mol. That is global
   thermodynamic diminishing-returns epistasis, not structural contact. So "is the double less
   destabilizing than the sum?" is answered by one word, and the naive baseline W is additivity
   PLUS global saturation -- never plain additivity.
2. Only after conditioning on an unsaturated double and MATCHING on the additive prediction does
   distance separate: fraction with |coupling| > 1 kcal/mol is 0.232 within 8 A against 0.103 beyond
   12 A.

Hence an item is a matched pair of doubles from one domain, one contacting and one distant, with the
same additive prediction and the same stability headroom, asking which deviates more from additivity.
Matching is what puts the text-only baseline at chance; the structure is the only thing left to read.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "coup"
RAW = FAM / "raw" / "MegaScale"
V1 = FAM / "v1"
RESULTS = REPO / "results" / "bm" / "coup"

SEED = 20261129

# ---- measurement quality -------------------------------------------------------------------------
CI_MAX = 0.5              # kcal/mol: drop any deltaG whose own 95% CI is wider than this
UNFOLDED_FLOOR = 0.5      # the double must sit this far above the unfolded baseline (deltaG = 0) ...
HEADROOM_MIN = 0.5        # ... and its additive prediction must stay this far inside the WT budget.
                          # Both exclude the saturated regime where coupling is an artefact of the
                          # assay's dynamic range rather than a property of the protein.

# ---- geometry ------------------------------------------------------------------------------------
CONTACT_A = 8.0           # C-beta distance below which two positions count as in contact
DISTANT_A = 12.0          # ... and at or above which they count as distant
BURIAL_A = 10.0           # neighbour-counting radius for the burial proxy
SEQ_NEAR, SEQ_FAR = 6, 15  # |i-j| bands for the decorrelation strata

# ---- matching, which is what makes the numbers in the prompt uninformative -----------------------
ADD_MATCH = 0.10          # kcal/mol: max difference in additive prediction within a pair. 0.30 was
                          # the first screen and it LEAKED: "larger additive prediction" and the
                          # identical "less headroom" probe both scored 0.567, over the 0.55 bar.
                          # Every number in results/bm/coup/v1/ is at 0.10.
HEADROOM_MATCH = 0.75     # kcal/mol: max difference in stability headroom within a pair
MARGIN_MULT = 1.0         # |coup_a| - |coup_b| must exceed this times the propagated 95% CI
MAX_USES = 2              # a double appears in at most this many pairs per split

# ---- splits --------------------------------------------------------------------------------------
CLUSTER_ID = 0.30         # mmseqs2 easy-cluster identity for domain clusters; splits are by CLUSTER
CLUSTER_COV = 0.50
EVAL_FRACTION = 0.30
SPLITS = ("train-atoms", "pairs-id", "pairs-ood", "pairs-designed")
EVAL_SPLITS = ("pairs-id", "pairs-ood", "pairs-designed")
MAX_ITEMS = {"train-atoms": 40000, "pairs-id": 3000, "pairs-ood": 3000, "pairs-designed": 3000}

# ---- pre-registered gate (docs/MECHANISM_EVAL_PLAN.md section 8) ---------------------------------
# Measured on pairs-ood, bootstrapped by domain cluster. Written down before the gate was run.
GATE = {
    "mechanism_identifiability": 0.15,   # R - W must be at least this, CI excluding 0
    "naive_headroom_max": 0.70,          # W must leave room: W <= this
    "statistics_floor": 0.03,            # S <= W + this on held-out clusters
    "shortcut_max": 0.55,                # every single-feature shortcut <= this
    "min_clusters": 8,                   # eval needs this many domain clusters for a usable CI
}

DESIGNED = re.compile(r"_rd\d+_")        # Rocklin/Baker de novo design naming, e.g. EEHEE_rd3_0019


def is_designed(domain: str) -> bool:
    """True for a de novo designed mini-domain: no natural homolog, so no conservation signal and
    nothing to recall. These are the cleanest items in the family."""
    return bool(DESIGNED.search(domain))
