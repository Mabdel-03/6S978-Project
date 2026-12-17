# DR-037: G3 label freeze at ε = 0.10 and what class insufficiency means

Date: 2026-12-07. Status: decided before any P03–P09 model prediction exists.

**Superseded in part by DR-053 (2026-12-09, option A).**
- The 10% class-share rule below no longer decides which cells may headline. It is still computed and published as the
  `class_balance` descriptor.
- Headline eligibility is now the count criterion: every class needs Kish effective train/dev clusters ≥ 30
  (`configs/runs/headline_rules.yaml`, `$PE/reports/headline/headline_eligibility.json`).
- The label freeze, ε = 0.10 and everything else in this record stand. The reporting rules for cells whose class
  shares fall below 10% also stand.

## Context

`labels summarize` (job 32012024) reads only TRAIN and DEV label rows. It found:

- **Parity:** 13 of 13 label files reproduce their stored outcomes.
- **NT pseudo-perturbation null:** at most 0.5% of NT pseudo-panels contain any determinate call. The worst file is
  sci-Plex3 `6fb528a9`; the limit is 5%.
- **ε yield study:** see the table below.

Spec §6.4 proposes ε = 0.10 on `mean_log1p_tp10k_delta` as the development default, with 0.05 and 0.20 as
sensitivity analyses, frozen before test. The plan added a class-sufficiency rule: each of up, down and
equivalent_mean must be at least 10% of determinate labels per family × source. A cell that fails is reported but is
not a single-source headline.

ε yield on TRAIN+DEV, profile G01 panels. "Det." is the determinate share of eligible queries. The class shares are
up / down / equivalent_mean among determinate labels.

| Source | ε = 0.05: det., shares | ε = 0.10: det., shares | ε = 0.20: det., shares |
|---|---|---|---|
| D02 Replogle (520,944 eligible) | 3.4%; 23 / 60 / 16 | 27.1%; 1.7 / 4.8 / 93.6 | 81.4%; 0.2 / 0.7 / 99.0 |
| D03 Nadig (117,216) | 6.7%; 24 / 71 / 4.6 | 12.1%; 8.5 / 24.8 / 66.6 | 58.8%; 0.8 / 2.2 / 97.0 |
| D04 Norman (9,408) | 22.9%; 13.5 / 60.6 / 25.9 | 50.7%; 3.9 / 16.7 / 79.4 | 79.3%; 1.3 / 3.6 / 95.1 |
| D05 Adamson (816) | 25.0%; 9.3 / 35.8 / 54.9 | 72.5%; 0.8 / 8.6 / 90.5 | 95.5%; 0.1 / 4.2 / 95.6 |
| D06 sci-Plex3 (94,443) | 2.8%; 34.9 / 65.1 / 0.0 | 4.0%; 16.7 / 28.1 / 55.1 | 29.6%; 1.2 / 1.8 / 97.1 |

Class sufficiency at ε = 0.10 holds for **D06 only**. No single ε makes every source sufficient:

- At 0.05, D02 and D04 pass but D03 and D06 fail.
- At 0.20, every source fails.

The imbalance is biological rather than a labeling fault. Most panel genes do not move by more than 0.10
log1p(TP10K) under a knockdown, and knockdowns of essential genes push more genes down than up.

## Decision

1. **Freeze ε = 0.10 as primary.** This is the spec's predeclared default. ε = 0.05 and ε = 0.20 are reported for
   every measured-label table.
   - ε is not re-chosen to balance classes. Choosing the margin from the yield table would change the estimand after
     seeing its consequences. A smaller margin would also only "fix" balance by keeping the few most extreme genes:
     at 0.05, D02 is 97% unresolved.
   - No P03–P09 model output existed when this was decided. The G6 pilot so far covers P01, P02, I02, M01, M02, M04
     and S01–S03.
2. **Per-source P03 cells for D02, D03, D04 and D05 are labeled `class_deficient` at the primary ε.** They are
   reported with their class distribution but are not single-source headlines. D06 cells may headline.
3. **The preregistered pooled comparisons stay exactly as registered** (DR-036: PC1–PC4 balanced accuracy on
   P03 × G02/G04).
   - Balanced accuracy weights each class equally, so a constant or majority predictor scores 1/3. Imbalance changes
     the precision of these comparisons, not their validity.
   - The DEV cohort shows the minority classes span many independent clusters. Counts below are eligible queries
     (target clusters):

     | Profile | Clusters | up | down | equivalent_mean |
     |---|---|---|---|---|
     | G02 | 1,367 | 694 (187) | 1,992 (227) | 24,911 (1,350) |
     | G04 | 370 | 585 (177) | 1,673 (219) | 4,176 (312) |

   - Beside every primary estimate the report adds per-class recall with cluster-bootstrap intervals and the
     predicted-class distribution.
4. **The all-eligible continuous endpoint is mandatory** (spec §6.4) and accompanies every selected-subset result.
   That endpoint is P04 Δ error and skill against the mean shift, and P03 within-gene AUROC where estimable.

## Consequences

- `configs/labels.yaml` is written by `labels summarize --freeze` and carries `class_sufficient_at_primary`.
  Releases record its sha256 (`labels_config_sha256`).
- Class sufficiency for the extended sources (GX-b: D08, D09, D11) is computed under this frozen policy.
