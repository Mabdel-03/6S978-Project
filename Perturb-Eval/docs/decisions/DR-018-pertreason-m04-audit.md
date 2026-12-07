# DR-018 — PertReasonQA (M04): what the release's prompts depend on, and how M04 reports it

Date: 2026-12-07 · Status: accepted · Source: D07 `hf:yiminggao618/PertReasonQA@73ee605` ·
Audit artifact: `derived/audits/v0.1.0/M04_pertreason_audit.json` (aggregates only; built by `m04-index`).

## Context

Spec §7 M04 requires two things:
- `no_path` is the primary view and `reference_path_conditioned` is reported separately;
- positive input allowlisting, plus an audit of which input fields depend on graph or outcome fields before any
  result is claimed.

PertReasonQA builds each prompt from:
- three triplet sets per item: `triplets_ref`, `triplets_cell_cond` and `triplets_uncond`;
- a `basal_context` dict;
- a 3-way label.

The audit below covers every no_path test item in the ten official 3-way test folds. All 22 used files (10 test
folds × 2 variants, plus 2 valid folds) were hash-checked against `locks/sources.lock.json`.

## Findings

### 1. The released prompt is fully determined by the allowlisted fields

Every one of the 29,477 test items per variant re-renders byte for byte from these fields: cell type, perturbation
type and text, effect gene, listed basal levels, retrieved edges and entity set. There are 0 template mismatches and
0 duplicate ids. Both variants agree on the shared fields in 29,477/29,477 items.

### 2. The no_path context is selected through a graph field

The no_path context is not outcome-blind.

| relation (per item) | share of items, per test fold |
|---|---|
| entities = ents(`triplets_cell_cond`) ∩ (basal keys ∪ perturbation ∪ effect gene) | **100%** in all 10 folds |
| basal genes listed = entities ∩ basal keys | **100%** in all 10 folds |
| entities = ents(`triplets_ref`) | 14–78% |
| entities ⊇ ents(`triplets_ref`) | 16–87% |
| entities = ents(`triplets_uncond`) ∩ (basal ∪ pert ∪ gene) | 11–60% |

The no_path prompt therefore shows a gene set and basal levels chosen through the cell-conditioned knowledge graph,
which is cell-type specific. It does not show any edge. M04 reports it as `graph_field_dependent_context: true` (a
stratum on every item). It is the primary M04 view, but it is never described as clean forward prediction.

### 3. The cell-conditioned retrieval mostly contains the reference paths

- `triplets_ref` ⊆ `triplets_cell_cond` holds in 91.3–98.2% of items per fold.
- The two sets are equal in 35–83% of items.
- The reference variant therefore usually shows the paths that the release considers consistent with the outcome,
  and it is reported only as `reference_path_conditioned` (information regime `knowledge`).

### 4. Signed reference paths agree with the label almost always; the shown graphs much less

To measure this, we composed the signs along simple signed paths from the perturbation to the effect gene (up to 6
hops). The relations used are activates, "activates (AGONIST)" and "increases the amount of" (+1), and inhibits,
blocks and "decreases the amount of" (−1). Unsigned edges break a path. CRISPRi flips the sign. We then took the
majority over paths.

Agreement is computed among items whose label is up or down and whose paths decide a direction:

| triplet set | agreement with label, per fold |
|---|---|
| `triplets_ref` | 0.969–1.000 in 9 folds; 0.837 in `s_genetic_combo` |
| `triplets_cell_cond` (shown in the reference variant) | 0.562–0.825 |
| `triplets_uncond` | 0.409–0.766 |

`triplets_ref` is therefore selected for consistency with the outcome. Among the 9,737 test items labelled
`unchanged`, 2,722 (28%) still have reference paths that imply a direction, mostly "down". The reference set is not a
clean explanation for "unchanged".

This is why the verifier reports graph overlap only as a diagnostic (`reference_path_overlap`, spec §M01) and never as
reward.

### 5. Dev reconstruction is label-free and reproduces the release's discretization exactly

- The official `valid` split has no prompts. We reconstruct them with per-(cell type, dataset family) low, medium and
  high thresholds, fitted on the basal values of the released test prompts. These are input fields only.
- There are 13 keys, and all of them have separable ranges.
- The thresholds reproduce **149,053/149,053** released test levels.
- 10 valid items per variant fall in a gap between ranges and are excluded (`discretization_ambiguous`): 5 chemical
  and 5 geneticRNv3.
- Dev is 15,933 items per variant: 7,149 chemical and 8,784 geneticRNv3.

### 6. Label balance

| label | test items | share |
|---|---|---|
| down | 13,841 | 47.0% |
| unchanged | 9,737 | 33.0% |
| up | 5,899 | 20.0% |

The majority class varies by fold, and in the genetic OOD folds it reaches 70–76% "down". Results must be read
against per-fold majority and stratified baselines, never against 1/3.

### 7. Overlap with our conditions (lineage)

Items are linked to our condition graph (D02–D06) at the condition level:
- genetic items by (cell line, modality, HGNC target);
- chemical items by (cell line, compound name).

| test family | items linked | linked conditions / source |
|---|---|---|
| chemical (4 folds) | 3,759 / 19,155 (19.6%) | 45 / 122 conditions (summed over folds) → D06 (sci-Plex3); exposure condition_exact or source_aggregate |
| geneticRNv3 (4 folds) | 5,000 / 6,779 (73.8%) | 173 / 266 conditions → D02 and D03; mixed target_exact, target_blanket, source_aggregate and audited_no_known_overlap |
| s_genetic_combo | 900 / 900 | D04 (5 conditions); audited_no_known_overlap |
| s_genetic2chemical | 0 / 2,643 | — |

In total, 9,659 of 29,477 test items (32.8%) and 9,889 of 15,933 dev items (62.1%) touch one of our conditions.

The per-fold partition of every linked condition under each built split profile (G01–G09) is in
`lineage_per_fold`.

For single-target CRISPRi conditions in a cell line that has a PerturbQA subset, we flag the PerturbQA split
(condition counts):

| fold | PerturbQA test | PerturbQA train | absent |
|---|---|---|---|
| cell_id / pert_id_test | 21 | 90 | 49 |
| cell_id / pert_ood_test | 8 | 19 | 5 |
| cell_ood_test / pert_id_test | 11 | 49 | 2 |
| cell_ood_test / pert_ood_test | 4 | 8 | 0 |

Consequences:
- M04 is a reference replication. It is not a clean held-out split relative to our families.
- Each gold item carries:
  - `lineage_source`;
  - the worst development exposure of its linked conditions (`exposure`);
  - `public_release_exposure: exposure_possible:pertreasonqa_public_release`.
- M04 results must never be pooled with P-family results, and P-family test conditions that are linked here are
  exposed through this public release.

## Decision

1. **Allowlisting.** M04 public episodes come only from the allowlisted, round-trip-verified fields. Labels, triplet
   sets, reasoning and raw basal values stay private.
   - The public builder re-derives the native prompt from each episode and requires its sha256 to equal the indexed
     prompt hash.
   - The private phase rejects any `triplets_ref` edge that appears in a no_path episode.
   - Either failure is a hard stop.
2. **Variants.** The two variants are separate episodes, each with its own `parent_episode_id` (parent = item ×
   view, the repository convention). They are linked by `fold` and `orig_id` in the index meta and are never pooled.
   - `no_path` is the primary view, with the caveat from finding 2.
   - `reference_path_conditioned` is never reported as forward prediction.
3. **Partitions.** The official test folds are `test`. The reconstructed `valid` split is `dev`, and its stratum
   `prompt_reconstructed: true` is reported apart from test.
4. **Metrics.**
   - The verifier reward is class correctness on `class_choice` over up, down, unchanged.
   - Host-side replication metrics are outcome accuracy and macro-F1 over the three classes, per fold and per
     variant. They come with per-class precision, recall and F1, the distribution of predicted classes, and the
     majority baseline for each fold.
   - The release at @73ee605 ships no evaluation code. These definitions follow the paper's description, and
     **parity with the paper's numbers is unverified**.
   - The reference-path overlap is reported as a diagnostic only. It comprises pair precision, reference-pair recall,
     sign agreement and claims outside the entity set.
5. **Strata.** Every item carries fold, dataset family, split_cell, split_pert, variant, modality, is_combo,
   prompt_reconstructed, graph_field_dependent_context, exposure and lineage_source.

## Consequences

- M04 numbers measure reference replication on a graph-curated context. They are not evidence of causal mechanism
  knowledge.
- Chat systems can answer M04 today with class probabilities. Claims and rationale need the free-explanation and
  claims path in `models/prompting.py`, which is not built yet.
