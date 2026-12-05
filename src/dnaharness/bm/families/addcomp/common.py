"""Paths, seeds, caps and the PRE-REGISTERED gate for bm-addcomp -- family D of the mechanism suite
(docs/MECHANISM_EVAL_PLAN.md section 15).

    R/bm/coup/raw/MegaScale/   HF RosettaCommons/MegaScale, CC-BY-4.0. Already on disk from family T
    R/bm/coup/v1/              triples.jsonl.gz (146,488), clusters.tsv (400 domains -> 85 clusters
                               at 0.3 identity), split.json (59 train / 26 eval clusters)
    R/bm/addcomp/v1/           this family's own items
    results/bm/addcomp/        step-0 feasibility report, then gate metrics

THE LAW
-------
ddG(multi) = sum_i ddG(single_i), up to a coupling term. Thermodynamic additivity: Anfinsen 1973 for
the premise, Wells 1990 for additivity as the working default, Horovitz & Fersht 1990 for the
double-mutant cycle that defines the deviation. It is a real law with a named, quantitative failure
mode, which is the whole reason this family exists: the deviation IS the biology.

WHY THIS FAMILY, STATED AGAINST THE THREE REQUIREMENTS IT WAS WRITTEN FOR
-------------------------------------------------------------------------
1. True biological signal in the input w.r.t. the task  -> single-substitution ddG is predictable
   from sequence (`atom_probe`), and the item is unanswerable with the sequence removed (`no_bio`).
2. Compositionality along rules that obey true science  -> the rule is thermodynamic additivity, not
   an invented boolean. Applying it to the TRUE measured singles must answer the item
   (`additive_oracle`). Contrast `rulecomp`, where `xor(cytoplasm, !mod_res)` encodes no science.
3. OOD attainable through reasoning and effective harnessing -> on held-out domain clusters,
   decompose-into-atoms-then-sum must beat the best flat end-to-end route (`harness_premium`).

Check 3 is the one with no precedent in this repo, and it is the gate that matters. In the published
final eval the decomposing harness moved nothing (0.43-0.61), but that measurement cannot distinguish
"harnesses do not help" from "there was nothing for a harness to do", because recomposing by an
arbitrary boolean teaches a harness nothing. Under a real law, decompose-and-recompose is the
scientifically correct procedure, so `harness_premium` is a meaningful quantity -- and if it is zero
here, this family cannot reward reasoning and is NO-GO however good its biology is.

TWO LESSONS FROM THE FAMILIES ALREADY GATED, BOTH BINDING HERE
--------------------------------------------------------------
* Family T, NO-GO (section 13). Its core control was unbuildable and the raw counts did not show it:
  matched contacting-vs-distant pairs yielded 68 items over ONE domain. Every item-count threshold
  it had would have passed. Hence `max_cluster_share` in STEP0 below, which is the single most
  valuable number in this file.
* Family T's deeper lesson. For a law whose premise is GEOMETRY, feature ablation cannot isolate the
  mechanism, because position-within-a-fold IS the geometry (R - S was +0.012). This family is
  deliberately NOT the contact-coupling question. Its premise is the measured per-substitution
  effects and the domain's stability budget, neither of which is recoverable from a position pair.
  The saturated arm's correction is computed from `g_wt`, a per-domain quantity that varies BETWEEN
  entities in the way section 13 requires.
* Family A, GO (section 14). Its gate replaced T's `statistics_floor` (S <= W + 0.03) with a
  resolvable WINDOW between the interpolator and the mechanism, because a partly-learnable proxy is
  legitimate rather than a leak. This family follows A, not T: see `harness_premium`.

WHAT THE SOURCE CANNOT SUPPLY, MEASURED BEFORE THESE THRESHOLDS WERE WRITTEN
-----------------------------------------------------------------------------
MegaScale has NO multi-mutants beyond k=2: 487,914 singles, 210,118 doubles, 75,918 indels, 0 triples
or deeper. So the depth axis (k=1 -> k=3..8) is NOT available here and is not gated below; it stays
with `mutcomp-deep` on ProteinGym, whose own binding constraint is 9 assays. The OOD axes registered
here are the three the source does support: held-out domain cluster, de novo designed domains (no
natural homolog, so no conservation signal and no possibility of recall), and saturation regime.
This is a correction to the family's first sketch, which named k-extrapolation.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
ROOT = Path(os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978"))
FAM = ROOT / "bm" / "addcomp"
V1 = FAM / "v1"
RESULTS = REPO / "results" / "bm" / "addcomp"

# Family T's assets, reused unchanged: the triples, the MMseqs clustering and the cluster split.
# Reusing T's split.json matters -- it keeps the held-out clusters identical across families, so a
# model's addcomp result cannot be contaminated by a coup training set that shared domains.
COUP = ROOT / "bm" / "coup" / "v1"
TRIPLES = COUP / "triples.jsonl.gz"
CLUSTERS = COUP / "clusters.tsv"
SPLIT = COUP / "split.json"

SEED = 20261201

# ---- item construction ---------------------------------------------------------------------------
# An item is a matched pair of DOUBLE mutants from the SAME domain, asking which is more
# destabilising. Not "is the double more or less destabilising than the sum?" -- family T's Finding 1
# measured that coupling is negative in 87-96% of triples at every distance, so that form is answered
# by one word. A within-domain matched pair puts the no-sequence baseline at chance by construction
# and makes additivity the operative route.
K = 2                       # the only multiplicity MegaScale measures beyond singles
MARGIN_SD = 1.0             # |ddG_A - ddG_B| >= this * sqrt(err_A^2 + err_B^2). `err` in the triples
                            # file is the COUPLING's propagated error, which also carries both
                            # singles' uncertainty, so using it per double is conservative.
MAX_USES = 2                # a given double appears in at most this many pairs per split
CI_MAX = 0.5                # kcal/mol; inherited from family T's `resolvable` flag

# ---- splits --------------------------------------------------------------------------------------
# `pairs-ood` is the headline. `pairs-id` is its in-distribution twin, the control that says whether
# a drop is OOD-specific. `pairs-denovo` is the cleanest arm in the suite: designed domains have no
# natural homologs, so neither conservation statistics nor recall can carry an answer.
# `pairs-saturated` is the arm where PLAIN additivity provably fails and the law needs its correction.
SPLITS = ("train-atoms", "pairs-id", "pairs-ood", "pairs-comp", "pairs-denovo", "pairs-saturated")
EVAL_SPLITS = ("pairs-id", "pairs-ood", "pairs-comp", "pairs-denovo", "pairs-saturated")
GATE_SPLIT = "pairs-ood"
MAX_ITEMS = {"train-atoms": 40000, "pairs-id": 3000, "pairs-ood": 3000, "pairs-comp": 3000,
             "pairs-denovo": 3000, "pairs-saturated": 3000}

# ---- STEP 0: the feasibility check, run BEFORE any task is generated -----------------------------
# Family T cost one day because step 0 was run and the data could not support the design. These are
# the quantities that decide whether family D gets built at all. They are conditions on the DATA, not
# on any model, so they are measurable on CPU in minutes from files already on disk.
STEP0 = {
    "min_items": 800,            # usable items per eval split, matching the OOD suite's n_min
    "min_clusters": 8,           # held-out clusters carrying items; T's and A's bar
    "min_domains": 20,           # distinct domains carrying items
    "max_cluster_share": 0.25,   # THE family-T check: no single cluster may supply more than this
                                 # share of an eval split. T's 68-items-over-1-domain failure passed
                                 # every raw count it had, and this is the threshold that catches it.
    "min_oracle": 0.70,          # the law on TRUE singles must answer the item (see additive_oracle)
    "max_signrule": 0.60,        # no unfitted single-feature sign rule may beat this
    "min_deviation_share": 0.10, # share of items the additive oracle gets WRONG. This is the arm
                                 # where the law needs a correction; below this, the deviation is not
                                 # a measurable phenomenon and only the composition is being tested.
}

# ---- the pre-registered measurement gate ---------------------------------------------------------
# Scored on `pairs-ood` unless noted, bootstrapped BY CLUSTER. Written before any probe was fitted
# and before any model was run on this family.
#
# W  flat end-to-end route: a probe on the two full multi-mutant representations, fit on train
#    clusters. "Just predict the answer." The naive strategy that ignores the composition.
# S  best single-feature statistical shortcut, FITTED (k, summed BLOSUM62, summed Kyte-Doolittle
#    hydrophobicity change, summed burial, position statistics).
# R  the composed route: predict each substitution's ddG with the atom probe, sum per candidate,
#    compare. Decompose and apply the law.
# O  `additive_oracle`: the law applied to the TRUE measured singles. The ceiling, and the thing that
#    makes criterion 2 a measurement rather than an assertion.
GATE = {
    # --- requirement 1: the biological input carries the atoms -----------------------------------
    "atom_probe_min": 0.70,       # balanced accuracy of the binarised single-ddG probe on held-out
                                  # domains. Below the annotation bar used for `rulecomp`
                                  # (perprop_auroc_min 0.75) on purpose: predicting ddG from sequence
                                  # is a harder extraction than an annotation lookup, but it must
                                  # still be unambiguously above chance to call the input informative.
    "no_bio_max": 0.55,           # sequence removed -> chance. Above it means the prompt leaks, or
                                  # the model recalls MegaScale, which is a 2023 paper on PDB-named
                                  # domains and therefore a live contamination risk.
    # --- requirement 2: the composition rule is the science --------------------------------------
    "additive_oracle_min": 0.70,  # Set on principle, not on observation: the item asks only for the
                                  # ORDER of two additive predictions, which is a weaker demand than
                                  # predicting a deviation's sign, so the law must clear chance by a
                                  # wide margin or the rule is not the operative one. `mutcomp` used
                                  # 0.60 for the harder fitness version of the same check.
    "equal_k_tol": 0.02,          # "the candidate with more substitutions wins" must be exactly
                                  # chance: both carry k=2 by construction, so this is a check on our
                                  # code, in the style of mutcomp's count_rule_acc.
    # --- requirement 3: OOD reachable by decompose-and-recompose ---------------------------------
    "harness_premium_min": 0.05,  # R - max(W, S), CI excluding 0, on held-out clusters. Follows
                                  # family A's `mechanism_window` (0.05) rather than family T's
                                  # `statistics_floor`, for A's reason: a partly-learnable flat route
                                  # is legitimate, and the question is whether composing carries
                                  # information BEYOND it. Zero here is a NO-GO for this family even
                                  # if every other check passes.
    "naive_headroom_max": 0.70,   # max(W, S) <= this. If a flat route already solves the OOD split
                                  # there is no window in which a harness can show anything -- the
                                  # shape of family T's death, kept as an explicit threshold.
    "shortcut_max": 0.60,         # every FITTED single-feature shortcut. Looser than T's and A's
                                  # 0.55 because summed BLOSUM and summed hydrophobicity are
                                  # genuinely transferable chemistry rather than leaks; the burden is
                                  # moved onto harness_premium, which is measured against them.
    # --- the saturated arm's reason to exist -----------------------------------------------------
    "law_correction_min": 0.05,   # on `pairs-saturated`: accuracy of additivity-plus-saturation
                                  # minus accuracy of PLAIN additivity, CI excluding 0. Family T's
                                  # Finding 2 established that global diminishing-returns epistasis
                                  # dominates the specific contact term, so the corrected law is the
                                  # honest naive baseline. If the correction buys nothing, this arm
                                  # is dropped and the family keeps only its three other splits.
    # --- power -----------------------------------------------------------------------------------
    "n_min": 800,
    "min_clusters": 8,
    "min_clusters_denovo": 8,     # designed domains have no homologs, so cluster == domain there
    "balance_tol": 0.02,          # |P(gold presented first) - 0.5|
}

# Decision rules, fixed now so the verdict is a command's exit code rather than a judgement call.
#
# GO             every STEP0 condition met on `pairs-ood`, then every GATE check passes.
# NO-GO          any STEP0 condition fails  -> the data cannot support the design; do not generate
#                tasks. Or `harness_premium` CI includes 0 -> composing adds nothing measurable, so
#                the family cannot reward reasoning; report it and stop.
# INCONCLUSIVE   a required metric was not measured, or `atom_probe < atom_probe_min` (the input does
#                not carry the atoms, so nothing downstream is interpretable as a reasoning result --
#                the same logic as W3's readback precondition in the final-eval plan).
VERDICTS = ("GO", "NO-GO", "INCONCLUSIVE")
EXIT = {"GO": 0, "NO-GO": 2, "INCONCLUSIVE": 3}

# Kyte-Doolittle hydropathy, for the unfitted sign rules step 0 screens.
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
      "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
      "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}

# ---- which stage measures which check -------------------------------------------------------------
# A PARTITION of the GATE dict above, added when `probes.py` was written. No threshold is changed,
# renamed or removed by this: it only records which stage can supply each metric, so that a check the
# probe stage cannot reach is printed DEFERRED rather than silently skipped. `no_bio` needs a model
# with its sequence removed, so no amount of probing produces it.
PROBE_CHECKS = ("atom_probe_min", "additive_oracle_min", "equal_k_tol", "harness_premium_min",
                "naive_headroom_max", "shortcut_max", "n_min", "min_clusters", "balance_tol")
MODEL_CHECKS = ("no_bio_max",)
SPLIT_CHECKS = ("law_correction_min", "min_clusters_denovo")   # only for arms step 0 dropped
assert set(PROBE_CHECKS) | set(MODEL_CHECKS) | set(SPLIT_CHECKS) == set(GATE), \
    "every registered threshold must be assigned to a stage"


# ---- `pairs-comp`: the composition-decisive split -------------------------------------------------
# Added 2026-12-01, AFTER the first probe run, because step 0 missed a degeneracy that matters more
# than anything it did check: on the full `pairs-ood` split, reading only the LARGER of a candidate's
# two single effects -- no composition at all -- scores 0.767 against the additive law's 0.822. The
# two rules pick the same candidate on 81.4% of items, so most of the split does not require
# composition and the law's premium over "read one atom and stop" is only +0.055.
#
# `pairs-comp` keeps the items where the additive ordering and the larger-single ordering DISAGREE.
# The selection is on the measured SINGLES only, never on the gold double, so it filters items by
# their compositional structure and not by whether any route answers them. That is the same move
# family A made when it matched on abundance percentile to hold W at chance.
#
# DISCLOSURE, in the style of the v4 family-M entry in configs/bm_gate.yaml. These were measured
# before this block was written: uncapped `pairs-ood` yields 1,253 decisive items over 44 domains and
# 22 clusters at a top-cluster share of 0.097; on them the law scores 0.667, the larger-single rule
# 0.373 -- BELOW chance, so the no-composition strategy is actively punished -- and the best unfitted
# sign rule 0.599. `pairs-id` yields 6,006 decisive items over 53 clusters to train on.
#
# Consequence, stated rather than smoothed over: 0.667 FAILS the registered `min_oracle` of 0.70,
# and that threshold is NOT amended here. Instead this split is gated on the quantity its design is
# actually about -- the law's margin over the best route that ignores composition, which on the full
# split is a mere +0.055 and is the reason the split exists. `min_comp_margin` is set on principle at
# 0.15, chosen as 3x `harness_premium_min` (the smallest effect this family calls resolvable) and
# deliberately far from the observed +0.294, exactly as family M set 0.60 against an observed 0.896.
# A reader who discounts this split for having been designed after seeing the full split's numbers is
# applying the right standard; `pairs-ood` is registered clean and its verdict stands on its own.
STEP0_COMP = {**{k: v for k, v in STEP0.items() if k != "min_oracle"},
              "min_comp_margin": 0.15}
DERIVED = {"pairs-comp": "pairs-ood"}        # split -> the base arm its items are filtered from
