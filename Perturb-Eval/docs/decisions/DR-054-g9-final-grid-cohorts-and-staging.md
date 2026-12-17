# DR-054: G9 final-grid cohorts, exposure policy and staging

Status: **accepted 2026-12-09**, before any test-partition prediction, B* freeze or `run freeze`. The user asked to
start the G9 GPU runs. Builds on DR-036 and DR-044 (the primary-comparison registry and its B* rule), DR-046 (P09
runs first in the final grid), DR-048 (G6 scope and the adapted systems), DR-049 (ties) and DR-053 (headline rules).

## 1. Context

G6 projected the full test grid at **6,773 GPU-h** at pilot rates, with a draw multiplier of 1.4. P05 alone was 55%
of requests, and CellGemma, which runs on the HF engine, was 2,166 GPU-h. On 2026-12-09:

- the account's GPU fair-share factor is 0;
- the GPU partitions are saturated, and the C2S-2B fine-tunes waited days and were preempted five times;
- OpenRouter judging needs about $850 against a balance of about $27.

The registry already restricts the primary cohort to clean units: `deterministic_group_sample` with
`exclude_development_exposed`.

## 2. Decision

**Cohorts.** `configs/runs/final_g9.yaml` defines one cohort per family × split profile; `runs/final.py` and
`perturb-eval run final-plan` implement them.
1. Take the TEST episodes under the cohort's profile and group them into **units**:
   - P03/P04/P05: profile + condition.
   - P06: profile + pair + scored condition.
   - P07/P08: profile + condition.
   - P09: profile + compound + context.
   - P01/P02: subset + perturbation + shard.
   - Episode-level families: the episode itself.

   A unit keeps every shard and every paired view. A P03 G02 unit missing its metadata_only twin is dropped, so PC7
   stays paired.
2. **Exposure**, read from gold provenance and per-query `strata.exposure` only, never from a label:
   - A unit that touches a G6-pilot lineage component (`derived/exposure/pilot_g6.lineage.json`, 461 components) is
     always dropped.
   - A unit with a `development_exposed` query is dropped (`inventory: exclude`, the registry rule). The exception is
     families that are exposed by construction (P01, P02, I01, M01, M02 and P09 on sci-Plex3; DR-007 and DR-046).
     These run as the **development-exposed stratum** (`inventory: stratum`), which is reported as such and is never
     primary.
3. Kept units are ordered by sha256(salt `pe-final-g9-v1` | order key | unit key). Each stage takes the first `cap`
   units, so stages are nested. P03 and P04 share order keys per profile.
4. **Draws.** Draw 0 for every episode. A second salted hash marks 20% of units for draws 1 and 2 (variability only;
   the registry tests draw 0).

**Stages.**

| Stage | Systems | Cohorts |
|---|---|---|
| `primary` | the registry systems `cellgemma_e4b` and `qwen3_8b_think` | the registry cohorts P03 G02 (both views), P03 G04, P04 G02, P07 G06 and I02 G02, uncapped: every clean unit |
| `grid` | every unblocked system | every cohort, capped per family (100–300 units; P05 30 and P09 30 because of their episode fan-out) |

Every cap was fixed before any test output existed, and no cap depends on a label.

**Writing the files.** The plan is written once to `$PE/runs/_plans/final_g9/`:
- per cohort, `<cohort>.json`;
- per stage and task set, `<stage>.<task_set>.ids` and `.multi.ids`;
- `summary.json`.

Re-running is byte-identical. A changed selection is a hard stop (`PlanChanged`).

**B\* comparators.** `B*_P03_G02` and `B*_P03_G04` are the dev-best non-LLM baselines over the **full** P03 dev
partition. That is 2,729 G02 parents and 1,076 G04 parents, run with `baselines episodes` and `select_comparator`. The
name and fit-manifest sha of each are frozen by `perturb-eval run freeze-comparators` to
`runs/<run>/primary/comparators.json`:
- **once**;
- **before any test prediction of the run** (refused once the run directory holds anything else);
- **from a full dev report only** (a sample, id subset or variant subset is refused).

At analysis time `check_comparators` requires that the test baseline fit has the frozen sha. PC5 (`mean_shift`) and
PC6 (`additive`) are fixed by the registry.

*Check on the dev-sample B\*.* On the 50-parent dev sample, `gene_prior` reaches balanced accuracy 0.824. It is fitted
on TRAIN arms only (`SupportView` `fit`, FitManifest preflight T-L07), and it is constant per readout gene, so its
within-gene AUROC is 0.5 by construction. Its strength is the systematic response of training-responsive panel genes
across knockdowns. That is what a strong comparator should capture, and it is not leakage.

**Systems.** The final freeze (`run freeze`, T-H09) records every registry system. The following are excluded with
their reason:

| System | Reason |
|---|---|
| `gemma2_2b`, `gemma2_27b` | `blocked_license` |
| `c2s_2b_adapted_legacy` | `blocked_pending_validation`: trained 2026-12-08 (8.2 GPU-h, locked, dev sanity written), but its DR-048 G6 dev addendum has not run |
| `c2s_2b_adapted_g02` | `blocked_pending_compute`: preempted 5 times, still pending |

Either C2S-2B model enters G9 only through a **recorded refreeze**, after its addendum. The old freeze moves to
`_superseded/`. Only `models/systems.yaml` changes, and every frozen system keeps its identity.

## 3. The written plan (2026-12-09)

`summary.json` totals:

| Stage | Task set | Episodes | Multi-draw | Requests per system (all draws) |
|---|---|---|---|---|
| primary | v0.1.0 | 2,113 | 349 | 2,811 |
| primary | v0.1.0-view-metadata_only | 946 | 162 | 1,270 |
| grid | v0.1.0 | 7,901 | 1,560 | 11,021 |
| grid | v0.1.0-view-metadata_only | 200 | 28 | 256 |

Units by cohort ("test" = test units; dropped = pilot lineage / inventory; stratum = kept as exposed):

| Cohort | Test | Dropped | Kept | Stage episodes |
|---|---|---|---|---|
| P03 G02 (PC1, PC2, PC7) | 2,598 | 28 / 2,097 | 473 | primary 946 per view; grid 200 per view |
| P03 G04 (PC3, PC4) | 12,015 | 148 / 11,763 | 104 | primary 208; grid 200 |
| P04 G02 (PC5) | 2,598 | 28 / 2,097 | 473 | primary 473; grid 100 |
| P07 G06 (PC6) | 14 | 1 / 0 | 13 | 38 |
| I02 G02 (PC8) | 152 | 1 / 87 | 64 | 448 (7 views) |
| P03 G01 / G03 / G06 / G07 / G09a | 2,681 / 1,945 / 16 / 2,843 / 105 | | 489 / 301 / 16 / 2,255 / 104 | grid 200 / 200 / 32 / 200 / 200 |
| P04 G04 / G07 | 12,154 / 2,843 | | 215 / 2,255 | grid 100 / 100 |
| P05 G02 | 2,598 | | 473 | grid 420 (30 units) |
| P06 G01 / G02 / G04 / G07 | 1,270 / 848 / 3,996 / 876 | | 121 / 70 / **0** / 552 | grid 130 / 200 / 0 / 200 |
| P07 all / P08 all | 289 / 289 | 35 / 0 each | 254 / 254 | grid 540 / 540 |
| P09 G08i / G08e (sci-Plex3) | 591 each | 22 / stratum | 569 stratum | grid 300 / 180 |
| P01 G00 / P02 G00 / I01 | 4,467 / 1,496 / 77 | stratum | all | grid 600 / 300 / 77 |
| M01 / M02 / M04 | 2 / 36 / 29,477 | stratum / stratum / 0, 5,925 | 2 / 36 / 23,552 | grid 2 / 36 / 600 |
| S01 / S02 / S03 | 600 / 200 / 600 | | all | 600 each |

## 4. Consequences

- **PC6 is not estimable:** 13 combination clusters against `MIN_CLUSTERS` 30. The registry has said so since DR-044
  (14 clusters). It enters Holm with p = 1.
- **P06 G04 is empty.** Every K562-held-out contrast unit is development-exposed, so the cell is reported as
  `not_assessed (exposed)`.
- **P03 G04** keeps 104 of 12,015 test units, because exposure removes nearly all K562 held-out conditions. PC3 and
  PC4 are estimable only if those 104 clusters carry at least 30 clusters per needed class; the engine reports
  otherwise.
- **Extended sources are not in this G9.** D08, D09 and D11 have stores and labels (GX-b), but no tasks in any release
  (DR-031). So the DR-053 headline cell **P09 D11 is not assessed in this grid**. It needs an extended `tasks build`,
  a release, the G4 contract scan and a recorded refreeze before it can join.
- **Cost at G6 pilot rates** (`analysis.budget.project` over the plan's per-family requests):

  | Stage | GPU-h | Detail |
  |---|---|---|
  | primary | ≈ 48 | `qwen3_8b_think` 6.0; CellGemma ≤ 41.9, costed per request, but a profile is generated once per unique input and draw, about 830 profiles ≈ 10 GPU-h |
  | grid | ≈ 137 | over 21 systems; CellGemma ≤ 63, composites 5–8 each, `qwen3_8b_think` 15.6 |

  Judging the grid needs OpenRouter credit, deferred until the balance allows it. The later-day judge retest is owed
  then (G7).
- **Order of work:**
  1. Write the plan.
  2. Run B\* on full dev.
  3. `run freeze` (configs, systems, releases core-a…d, dgn, legacy-r2, reference-r2).
  4. Freeze the comparators.
  5. Run the primary-stage predicts. CellGemma uses the HF plan and production jobs; Qwen3-8B thinking uses vLLM.
  6. Run the grid stage. The composites need the CellGemma run as their tool run.
  7. Package the test trees, with the G8 tree scan first.
  8. Judge.
  9. Analyse.

  Time limits avoid the 2026-12-15 maintenance window.

## 5. Run record (2026-12-09)

**Plan.** `$PE/runs/_plans/final_g9/`. Config `final_g9.yaml` sha256 `8e4dfe8c738022d4…`; `summary.json`
`563a222690e10bf9…`. Writing took 45 s with a 1.7 GB peak. Adapted systems read the profile-scoped files
`grid.v0.1.0.{G02,G00}test[.multi].ids`, the grid episodes that are TEST under their own profile (DR-024):
- G02: I02 448, P03 200, P04 113, P05 420, P06 200;
- G00: I01 77, P01 600, P02 300.

**Composition of the clean primary cohorts.** After exposure filtering there are no K562 CRISPRi conditions:
- **P03 G02** is RPE1 (D02: 164 units) and HepG2/Jurkat (D03: 308 units), plus 1 Norman unit. The K562 essential
  and genome-wide conditions are all development-exposed (prior pilots, DR-007, T-L10).
- **P03 G04** is Norman (D04, K562 CRISPRa).

The PC1–PC4 claims therefore describe non-K562 CRISPRi contexts and Norman. The report must say so.

**B\*** (job 32405727, 7 min 48 s, 15.9 GB peak): full dev, 2,729 G02 parents (5,458 episodes) and 1,073 G04 parents
(2,146 episodes). Report `derived/baselines/v0.1.0/episodes/v0.1.0/dev/G02+G04/summary.json` (sha256
`ab5e73333807fbe8…`).

| Cell | gene_prior | knn | ridge | mean_shift | control_expression | no_change | fit sha |
|---|---|---|---|---|---|---|---|
| G02 | **0.744** | 0.634 | 0.667 | 0.572 | 0.520 | 0.333 | `19d02b4c…`, equal to the 50-parent sample's, as the train-only fit should be |
| G04 | **0.793** | 0.711 | 0.681 | 0.647 | 0.511 | 0.333 | `acc4691d…` |

The values are dev balanced accuracy. `runs/final-g9-20261209/primary/comparators.json` (sha256 `aeab2c49867a10e8…`)
was written before the run directory held anything else.

**Freeze.** `configs/runs/final_freeze.json`, sha256 `7d2c444e992ae735…`; `run freeze --check` passes.
- 20 systems frozen, 4 excluded (gemma2 ×2, C2S-2B adapted ×2).
- 7 releases: core-a…d, dgn, legacy-r2, reference-r2.
- Scorer `pe-scorer-1.2.0`, tree `3172ebcc…`.

*Fixed while freezing:* `freeze.system_identity` refused the adapted C2S-410M systems as "unresolved". They have no
hub revision, so their identity is now their locked files digest, `locks/models/<system>.json` `revision`, which the
model manifest already covers. An adapted system without a lock is still refused (`test_g9_freeze.py`).

**Run `final-g9-20261209`.** Every job runs on `ou_bcs_normal,ou_bcs_low,mit_preemptable` with an A100 80GB and is
requeue-safe. Job lists: `launch_primary.jobs` and `launch_grid.jobs`; the grid launcher is `launch_grid.sh`.

| Stage | System | Job(s) |
|---|---|---|
| primary | CellGemma HF generation, 824 profiles (785 + 39 audit), 4 shards | 32407078, 32407081, 32407082, 32407083 |
| primary | `qwen3_8b_think`, v0.1.0 | 32407084 |
| primary | `qwen3_8b_think`, metadata_only | 32407085 |
| grid | `qwen3_8b_think` (`afterok` on both primary jobs, since the ids overlap) | 32407329 |
| grid | `qwen3_1p7b_think` | 32407330 |
| grid | `qwen3_8b_nothink`, `mistral_7b_instruct_v0p2` | 32407332 |
| grid | `gemma4_e4b_it`, `qwen3_1p7b_nothink` | 32407334 |
| grid | C2S-410M, C2S-2B, `pythia_410m` | 32407335 |
| grid | C2S-27B | 32407337 |
| grid | adapted G02 | 32407339 |
| grid | adapted G00 | 32407340 |
| grid | CellWhisperer ×4 | 32407341 |
| grid | metadata_only for the five other chat systems | 32407342 |

The CellGemma predict pass (CPU) and the CellGemma grid plan follow the primary generation; the composites follow it
with `--tool-run-id final-g9-20261209`.

**Not run on the metadata_only view:** the profile systems (CellGemma, C2S, CellWhisperer, Pythia). That view has no
expression input, so they are declared `view_absent` / unsupported in the G9 matrix, as in G7.
