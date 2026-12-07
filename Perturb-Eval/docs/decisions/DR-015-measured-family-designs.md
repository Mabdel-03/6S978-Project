# DR-015: Gold and episode design for the measured families P04–P09

Status: accepted (2026-12-06), before any test-partition gold was opened.
Scope: spec §7 P04–P09, §13.1. The plan's "Task families" table covers the families. This record fixes the
choices the spec leaves open.

## Common rules (all families)

**Outcome-blind query sets.** Every query set (panel) is chosen without looking at the parent's own outcome.
- P03, P06, P07/P08 and P09 use the K = 48 three-pool panel (`tasks/panels.py`).
  - The responsive pool comes from the profile's TRAINING arms.
  - P05 queries every frozen program.
  - P04 asks for the whole mapped universe.
- The private labels step writes a label-free panels file, which is the only input the public builders read
  (T-L05).

**Philox keys are shared across families.** Every arm's bootstrap uses the same key as its P03 intervals,
`(seed, source, control context, condition_id)`. A gene's component interval is therefore the same in every family
that asks about it.

**Answer format.** Direction answers are `direction3` with a stated margin on a declared scale. Contrasts reuse
`direction3` on their own scale (`context_contrast_mean_log1p_tp10k`, `interaction_mean_log1p_tp10k`).
- `up` = above +margin
- `down` = below −margin
- `equivalent_mean` = the whole interval inside ±margin

An unresolved interval is never equivalent. It is ineligible and reported, never dropped.

**Measured support** is limited to TRAINING arms of the episode's own profile.
- It is exported only by `tasks support`, through `SupportPolicy(purpose="retrieve")`. A dev or test arm raises
  `ProhibitedSupport`, which is a hard stop.
- Exported handles are re-audited against the current splits before every build (T-L06).

## P04: vector response

**Gold.** The gold is the stored outcome vector: Δ and se, eligibility from the control rule, the target mask, and the
affected sign at c_ref = 3 against ε.

**Scoring.**
- Numeric scoring covers the eligible, non-target genes present in the submission. Coverage is reported, and absent
  genes are never zero-filled.
- Rank-only outputs get signed precision and recall at 20, 50 and 100 only.
- The episode is profile-independent: one per condition, with profile membership in private metadata.

## P05: program activation (not enrichment)

**Programs.** The programs are frozen (`configs/programs.yaml`): all 50 MSigDB Hallmark sets plus a rule-pinned
subset of 50 Reactome leaf pathways. Members are restricted to the measured universe, with at least 10 members
required.

**Effect scale.** For one cell, activity is the mean over a program's member genes of (z − μ0)/σ0, with μ0 and σ0 from
the context's control cells. The effect is treated activity minus control activity. Because this is linear, a
per-gene Δ̂ maps exactly to it: Δ_prog = mean over members of Δ_g/σ0_g. The public program asset ships σ0 and the
membership so that profile models can be converted.

**Margin.** ε_prog is the 95th percentile of |pseudo-arm − pool| over size-matched pseudo-arms. The pseudo-arms come
from one half of the control cells, compared with the other half (control cells only).
- Sensitivity margins are 0.5× and 2× ε_prog.
- The public asset is proven control-only by test: scrambling every treated cell leaves it byte-identical.
- The private labels step re-derives ε_prog and hard-stops if it disagrees with the public asset.

## P06: matched-context contrast

**Contrast.** C = Δ_B − Δ_A, each Δ against its own matched control. Because the two experiments are independent,
their bootstraps are independent. Max-t is taken over the panel separately for each component and for the contrast.
Baseline expression differences cannot enter C. A test checks this: a pure baseline shift with identical relative
responses must come out invariant.

**Margin.** ε_C = 0.15 is the primary contrast-equivalence margin. A difference of two independent estimates has
about √2 times the spread of one, and √2 × 0.10 ≈ 0.14, rounded to 0.15. Sensitivity margins are 0.10 and 0.20.

**Pairs** (`configs/contrasts.yaml`):

| Pair | Role |
|---|---|
| HepG2↔Jurkat | primary |
| K562-essential↔RPE1 | secondary |
| K562-essential↔K562-GWPS | invariance control and replicate ceiling |
| sci-Plex3 lines at 24 h, matched on compound + dose | chemical |

**Variants.**
- `both_hidden`: both arms are held out in the same partition, and contrasts use the configuration's orientation.
- `source_supported`: one arm is TRAIN and is supplied as support; the other is held out. The contrast is oriented
  supported → scored, which can reverse the configuration's orientation; this is recorded as `swapped`.
- Mixed held-out partitions (dev and test) are not items.

## P07/P08: combinations (Norman D04)

**Items.** Items are held-out double arms whose two singles were measured in the same context. A missing single
blocks the item (`blocked_missing_single_arm`) and nothing is imputed. Both families reuse the double's
outcome-blind P03 panel.
- P07 gold is the P03 label of the double. P03 releases exclude doubles so that no item is scored twice.
- P08 gold is I = Δ_AB − Δ_A − Δ_B, computed with joint draws. The shared control enters once.
- Every item records its seen stratum: both, one or neither single in training.

**Variants.** `components_hidden` and `single_support`, which requires both singles to be TRAIN. `partial_support` is
not built in v0.1.

## P09: dose series (sci-Plex3; G08i interpolation, G08e extrapolation)

**Series and panel.** A series is one compound × context at the frozen dose order 10, 100, 1,000 and 10,000 nM, with
plate-matched controls per arm. The panel is common to the series (parent = compound|context).

**Shape.** The shape is a label-sequence shape over the four per-dose labels.
- `flat`, `monotone_increasing`, `monotone_decreasing` or `nonmonotone`.
- Any unresolved, ineligible or missing level makes the shape unresolved. It is never imputed and never forced to be
  monotone.

**Variants.** `hidden`, and `dose_support`, in which the training doses of the same series are supplied.

## Consequences

- Duplicates across families are avoided by ownership: doubles belong to P07/P08, and G08 dose folds to P09.
- Diagnostics that need a family's own panel, such as a contrast-enriched subset, are built as separately marked
  strata, never as headline cohorts.
