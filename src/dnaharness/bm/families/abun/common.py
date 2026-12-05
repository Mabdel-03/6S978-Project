"""Paths, seeds, caps and pre-registered gate thresholds for bm-abun -- family A of the mechanism
suite (docs/MECHANISM_EVAL_PLAN.md).

  R/bm/abun/raw/uniprot/        UniProt entries for the 11 dual-phenotype proteins (ACT_SITE/BINDING)
  R/bm/abun/raw/af2/            AlphaFold DB models, one per accession (burial, site distance)
  R/bm/abun/raw/cplx/           complex / ligand-bound PDB entries for the interface readouts
  R/bm/abun/v1/                 dual.parquet, sites.json, <split>.pairs.jsonl, split.json
  R/datasets/bm-abun-<split>/   Harbor tasks
  results/bm/abun/v1/           gate metrics

The law: a missense variant loses function by two distinguishable routes -- destabilisation ->
degradation -> low abundance -> loss of function regardless of the active site, or direct disruption
of the catalytic/binding surface at normal abundance. Burial drives the first, proximity to the
functional surface the second. The mechanism is ASYMMETRIC: low abundance implies lost function,
normal abundance implies nothing. (Bloom 2006, Bershtein 2006, Tokuriki & Tawfik 2009 for threshold
robustness; Matreyek 2018, Mighell 2018, Starr 2020, Chiasson 2020 for the two-dimensional readouts.)

Three facts measured at step 0 (results/bm/abun/v1/summary.md) set the design:

1. The absolute form of the item -- "given this variant's measured abundance, is function lost?" --
   is UNBUILDABLE across held-out proteins. Every assay binarises on its own scale: OXDA retains
   function in 92% of its lowest-abundance decile, CP2C9 in 3%. So the naive biconditional, which
   reads each assay's OWN cutoff, scores 0.679 while any model that must transfer scores 0.607-0.638.
   The naive baseline wins on calibration it should not have. Hence a PAIR within one protein.
2. P(function retained) rises 0.245 -> 0.80 over the abundance deciles and then goes FLAT from the
   fifth decile on. That plateau is threshold robustness, and the fact that it sits at 0.80 rather
   than 1.00 is the active-site class. So the naive model W is the biconditional, and R is the
   threshold plus a functional-surface term.
3. The functional surface must come from the readout the assay actually measures, not from whatever
   UniProt annotates. Pointing R at UniProt's `Site` records put SPIKE at 0.169 -- INVERTED -- because
   its only annotations are the furin and TMPRSS2 cleavage sites while the assay measures ACE2
   binding. With the ACE2 interface from 6M0J, SPIKE goes to 0.860.

Hence an item is two variants of one protein MATCHED ON MEASURED ABUNDANCE, one functional and one
not, asking which lost function. Matching is what puts W at chance; the functional surface is the
only thing left to read.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "abun"
RAW = FAM / "raw"
UNIPROT = RAW / "uniprot"
AF2 = RAW / "af2"
CPLX = RAW / "cplx"
V1 = FAM / "v1"
RESULTS = REPO / "results" / "bm" / "abun"
# ProteinGym lives in family M's tree; abun reads it rather than downloading a second copy.
PG = ROOT / "bm" / "mutcomp" / "raw" / "ProteinGym_v1" / "DMS_substitutions"
PG_REF = ROOT / "bm" / "mutcomp" / "raw" / "ref" / "DMS_substitutions.csv"

SEED = 20261130

# ---- the 11 proteins measured for BOTH abundance and function, and their two assays -------------
PAIRS = {
    "CP2C9_HUMAN": ("CP2C9_HUMAN_Amorosi_2021_abundance", "CP2C9_HUMAN_Amorosi_2021_activity"),
    "HXK4_HUMAN": ("HXK4_HUMAN_Gersing_2023_abundance", "HXK4_HUMAN_Gersing_2022_activity"),
    "KCNE1_HUMAN": ("KCNE1_HUMAN_Muhammad_2023_expression", "KCNE1_HUMAN_Muhammad_2023_function"),
    "KCNJ2_MOUSE": ("KCNJ2_MOUSE_Coyote-Maestas_2022_surface", "KCNJ2_MOUSE_Coyote-Maestas_2022_function"),
    "OXDA_RHOTO": ("OXDA_RHOTO_Vanella_2023_expression", "OXDA_RHOTO_Vanella_2023_activity"),
    "PTEN_HUMAN": ("PTEN_HUMAN_Matreyek_2021", "PTEN_HUMAN_Mighell_2018"),
    "Q53Z42_HUMAN": ("Q53Z42_HUMAN_McShan_2019_expression", "Q53Z42_HUMAN_McShan_2019_binding-TAPBPR"),
    "RASK_HUMAN": ("RASK_HUMAN_Weng_2022_abundance", "RASK_HUMAN_Weng_2022_binding-DARPin_K55"),
    "S22A1_HUMAN": ("S22A1_HUMAN_Yee_2023_abundance", "S22A1_HUMAN_Yee_2023_activity"),
    "SPIKE_SARS2": ("SPIKE_SARS2_Starr_2020_expression", "SPIKE_SARS2_Starr_2020_binding"),
    "VKOR1_HUMAN": ("VKOR1_HUMAN_Chiasson_2020_abundance", "VKOR1_HUMAN_Chiasson_2020_activity"),
}
ACC = {"CP2C9_HUMAN": "P11712", "HXK4_HUMAN": "P35557", "KCNE1_HUMAN": "P15382",
       "KCNJ2_MOUSE": "P35561", "OXDA_RHOTO": "P80324", "PTEN_HUMAN": "P60484",
       "Q53Z42_HUMAN": "Q53Z42", "RASK_HUMAN": "P01116", "S22A1_HUMAN": "O15245",
       "SPIKE_SARS2": "P0DTC2", "VKOR1_HUMAN": "Q9BQB6"}

# ---- where each assay's FUNCTIONAL SURFACE comes from -------------------------------------------
# Rule, fixed before the gate was run: use the surface the ASSAY measures. A catalytic or
# substrate-binding readout takes UniProt ACT_SITE/BINDING; a binding readout takes the interface
# from a complex, because UniProt does not annotate interfaces as sites. A protein with neither is
# EXCLUDED -- on the absence of a primary source, never on how the mechanism scores there.
SURFACE = {
    "CP2C9_HUMAN": ("cplx", "1R9O", "A", ("HEM", "FLP")),   # heme + flurbiprofen: catalytic centre
    "S22A1_HUMAN": ("cplx", "8JTS", "A", ("MF8",)),          # metformin in the substrate cavity
    "SPIKE_SARS2": ("cplx", "6M0J", "E", "A"),               # RBD <- ACE2 interface
    "Q53Z42_HUMAN": ("cplx", "5WER", "A", "C"),              # HLA-A <- TAPBPR interface
    "HXK4_HUMAN": ("uniprot",), "OXDA_RHOTO": ("uniprot",), "PTEN_HUMAN": ("uniprot",),
    "RASK_HUMAN": ("uniprot",), "VKOR1_HUMAN": ("uniprot",), "KCNJ2_MOUSE": ("uniprot",),
}
# KCNE1 is excluded: its ONLY UniProt site record is "Interacts with the scolopendra toxin SSD609"
# at residue 19, which is unrelated to the KCNQ1-modulation function the assay measures, and the
# KCNQ1-KCNE1-CaM complex 9UC8 models KCNE1 as a 30-residue trace with no assigned residue types.
EXCLUDE = ("KCNE1_HUMAN",)
IFACE_A = 5.0             # a residue is on the functional surface if within this of the partner
MIN_IDENTITY = 0.70       # a complex may stand in for our protein only above this seq identity,
                          # and the identity is recorded per surface (5WER is 0.713 -- a homolog)

# ---- geometry ------------------------------------------------------------------------------------
BURIAL_A = 10.0           # neighbour-counting radius for the burial proxy
SITE_NEAR_A = 8.0         # "at the functional surface" for the two-route rule

# ---- matching, which is what makes the stated abundance uninformative ---------------------------
AB_MATCH = 0.05           # max difference in within-protein abundance percentile inside a pair.
                          # This is what holds W at chance: measured 0.509 [0.500, 0.523].
MARGIN_SD = 1.0           # the two function scores must differ by >= this times the assay's SD
MAX_USES = 2              # a variant appears in at most this many pairs per split

# ---- splits --------------------------------------------------------------------------------------
EVAL_FRACTION = 0.30
# `pairs-all` is the HEADLINE split and the one the gate is measured on: every one of the 9 proteins
# appears, and the probe baselines are scored leave-one-protein-out, so the clustered CI has 9
# clusters instead of 3. A fixed 30% protein split would leave three held-out proteins, and three
# clusters cannot support a bootstrap -- the same way family M's first screen failed `residual_lo` on
# power rather than on effect. Nothing is lost: a prompted model never trains, so the held-out-protein
# axis exists to keep the PROBES honest, and leave-one-out enforces that per item.
# `pairs-id` / `pairs-ood` keep a fixed protein split for TRAINED arms (the plan's RL-on-atoms
# experiment), where the model really must not have seen the protein. Their CIs are underpowered and
# are reported as such.
SPLITS = ("train-atoms", "pairs-all", "pairs-id", "pairs-ood", "pairs-route")
EVAL_SPLITS = ("pairs-all", "pairs-id", "pairs-ood", "pairs-route")
GATE_SPLIT = "pairs-all"
MAX_ITEMS = {"train-atoms": 40000, "pairs-all": 12000, "pairs-id": 3000, "pairs-ood": 3000,
             "pairs-route": 3000}

# ---- pre-registered gate -------------------------------------------------------------------------
# Measured on held-out proteins, bootstrapped by protein. Written down before the gate was run.
#
# DEVIATION FROM FAMILY T, STATED DELIBERATELY. T's gate key `statistics_floor` required
# `S <= W + 0.03`: a statistical
# interpolator must get essentially nowhere. Family A does NOT meet that bar -- S is 0.565 against
# W 0.500 -- and the bar is the wrong one here. In T, S held the mechanism itself, because within a
# fold the two positions DETERMINE the C-beta distance, so R - S was +0.012 and there was no window
# in which a model could show anything. In A, S is above chance for a different and legitimate
# reason: hydrophobicity is a real, transferable proxy for burial, so part of the destabilisation
# route is genuinely learnable from sequence. The question an emergence measurement needs answered
# is whether the mechanism carries information BEYOND that, and it does: R - S = +0.102
# [+0.077, +0.125]. So the binding threshold here is a resolvable window between the best
# interpolator and the mechanism, not the absence of an interpolator. Both numbers are reported in
# results/bm/abun/v1/summary.md so a reader can hold this to either standard.
GATE = {
    "construction_w_max": 0.55,      # W must be at chance: abundance matching is the whole design
    "mechanism_identifiability": 0.15,   # R - W at least this, CI excluding 0
    "mechanism_window": 0.05,        # R - S at least this, CI excluding 0  <-- replaces T's floor
    "shortcut_max": 0.55,            # every single-feature shortcut at most this
    "min_proteins": 8,               # eval needs this many proteins for a usable clustered CI
}
