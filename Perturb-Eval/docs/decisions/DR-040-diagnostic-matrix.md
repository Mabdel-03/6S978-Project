# DR-040: The v0.1.0 diagnostic (DGN) matrix

Date: 2026-12-07. Status: accepted for G7. Scope: spec §14.1, DGN01–DGN12.

## Context

Spec §14.1 requires twelve input diagnostics. Each one is a paired intervention on the evaluation inputs of the same
parents. DR-036 registers two of them as primary comparisons:

- PC7 = DGN01 on P03 / G02;
- PC8 = the I02 signature contrast.

Everything else in this matrix is exploratory.

Most diagnostics need no new data. They are views already built into I02 and P01/P02, gold strata of the synthetic
families, or pairings of existing P03 episodes. This record fixes, before any diagnostic estimate is computed, which
view or stratum realizes each DGN and how its pairs are formed.

## Pairing rules

- **Same unit.** A DGN contrast compares a system with itself on the same experimental unit and draw:
  - I02 views share `parent_episode_id`;
  - P01, P02, P03 and P05 views pair on `pair_key` = family | split profile | experimental units. For P01/P02 the
    unit is the query's PerturbQA row, so one pair is one legacy row under both views.
  - *Erratum (2026-12-07, before any DGN estimate was reported).* This record first said P01/P02 views share
    `parent_episode_id`. They do not: P01/P02 parents are per legacy shard **and** view. The first DGN01 trial run
    paired 0 of 1,715 P01 rows. P01/P02 now key on the PerturbQA row, and the same run pairs 1,715/1,715 P01 rows
    (58 clusters) and 356/356 P02 rows. Query order within a shard is identical across views, so the query id
    agrees as well. Test: `test_dgn01_legacy_views_pair_on_the_perturbqa_row_not_the_view_specific_parent`.

  `analysis.primary.align` with `by_parent=True` raises if any pair is missing, so a dropped view row is never a
  silently smaller set (T-A05).
- **Bootstrap.** The paired cluster bootstrap resamples gold clusters, so each pair stays together.
- **Denominators.** Each view keeps its own failures. Model failures count as incorrect in both views. Infra and
  declared-unsupported cells are reported, not paired.
- **Control views.** Views without a gold class (I02 `corrupted`, `conflicting_metadata`) are summarized by their
  answer distributions with Wilson intervals (DR-021). They are never scored.

## Matrix

| DGN | Realization in v0.1.0 | Contrast | Status |
|---|---|---|---|
| DGN01 `metadata_only` | P01/P02 `metadata_only` vs `baseline_profile` (legacy). P03 task set `v0.1.0-view-metadata_only` (build job 32042965) vs `v0.1.0`. | Full-input gain, paired | P01/P02 built and piloted; P03 builds at G7 (PC7) |
| DGN02 `no_identity_prior` | I02 `evidence_only` (target identity hidden; signature unchanged) vs `full` | Identity contribution | built |
| DGN03 `measured_context_swap` | Pairs of existing P03 episodes with the same target in two measured contexts: HepG2↔Jurkat, and K562 essential↔RPE1. Each episode carries its own context's matched control, panel and gold. Profile systems regenerate every context-dependent input per episode, so no input is mixed across contexts. | Agreement between the predicted change of label across contexts and the measured change | analysis at G7; no new tasks |
| DGN04 `irrelevant_evidence` | I02 `evidence_only` vs `background_removed`, which removes the 10 expression-matched irrelevant genes | Stability: a change is a failure | built |
| DGN05 `relevant_evidence_remove` | I02 `evidence_only` vs `members_masked` (signature genes belonging to any option class removed); `full` vs `name_only` (all measured evidence removed; = PC8) | Value of evidence and uncertainty (`insufficient_evidence` rate) | built |
| DGN06 `corrupt_profile` | I02 `corrupted`: signature values permuted across the displayed genes. A control view with no gold class. | Sensitivity only: the answer distribution vs `evidence_only` | built (stress only, per spec) |
| DGN07 `identity_evidence_conflict` | I02 `conflicting_metadata`: the name of one class over the signature of another | Name-class vs signature-class answer rates (Wilson) | built |
| DGN08 `composition_depth` | S01 gold strata `motif` and `depth`. S02 seen vs withheld gate compositions (topology/composition hold-out proven at generation). | Accuracy by depth or composition, primitives controlled | built (strata) |
| DGN09 `reasoning_budget` | Qwen3 thinking vs non-thinking on the same checkpoint, episodes and draws. Thinking caps 8,192 (protocol 1) vs 16,384 (DR-033). | Accuracy, consistency across draws, and tokens per answer, within a model | piloted. The budgets are not equal-total, so this is reported as a budget–accuracy curve, not a fixed-budget test. |
| DGN10 `retrieval_controls` | No v0.1.0 system retrieves; every evidence packet is fixed by the task | — | `not_applicable` |
| DGN11 `paraphrase` | Not built. A second frozen wording per family would be a new protocol text, and DR-034 allows protocol changes only before test predictions. | — | `planned` (v0.2) |
| DGN12 `underspecified` | S03 identifiable vs underdetermined targets (exact gold from the compatible-model set). M02 `not_identifiable_from_candidates`. I02 `insufficient_evidence`. | Appropriate abstention on underdetermined items, and false abstention on identifiable ones | built |

## Systems

- **Answering systems.** A DGN is reported for every system that answers both views of a pair. A system that
  declares one view unsupported has no pair, and this is reported as such. For example, C2S and CellWhisperer have no
  I02 pairs.
- **CellWhisperer.** For DGN01 on CellWhisperer, removing the embedding (`*_noz`) is a different intervention from
  removing text. It is reported as its own ablation (spec §14.1 note), never pooled into DGN01.
- **CellGemma.** CellGemma has no `metadata_only` input of its own: its native prompt requires the control profile.
  It is `unsupported` for DGN01, which is reported, never imputed.

## Consequences

- The only new build is P03 `metadata_only` (DGN01 and PC7). Its release is `v0.1.0-dgn` with
  `P03@v0.1.0-view-metadata_only`.
- DGN03 needs no build. Its analysis restricts to targets present in both contexts of a pair (HepG2∩Jurkat,
  K562-essential∩RPE1, as built) and states the context pair.
- Every DGN table carries:
  - the pair count;
  - unpaired counts by reason;
  - the predicted-class distribution of each view;
  - checkpoint and development exposure (T-L09/T-L10).
