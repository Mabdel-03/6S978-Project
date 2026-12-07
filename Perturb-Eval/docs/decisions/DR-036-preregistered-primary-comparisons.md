# DR-036 — Eight preregistered primary comparisons, Holm-corrected

Status: accepted (2026-12-07, at G6, before any test-partition prediction) · Spec: §1.1 (claims and required
evidence), §13.1 (separate score tables, no aggregate scalar), §13.5 (paired scoring), §13.6 (cluster bootstrap,
denominators), §13.7 (H3), T-A08 (multiple comparisons) · Config: `configs/runs/core_primary_comparisons.yaml`
(`core-primary-v1`)

## Context
The spec allows benchmark claims only against prespecified baselines with group-aware uncertainty (§1.1). It
reports every family in its own table, with no aggregate (§13.1), and it requires the report to name its
preregistered primary contrasts and their correction (T-A08). The G6 pilot is the last point before test data is
opened. Everything else (per-family tables, DGN matrix, legacy compatibility, synthetic, mechanism) stays
descriptive or exploratory.

## Decision
1. **Eight comparisons, one Holm family at α = 0.05:**

   | ID | Claim | Family / profile | System | Comparator | Metric |
   |---|---|---|---|---|---|
   | PC1 | Better prediction, unseen target | P03 / G02 | `cellgemma_e4b` | B\* (dev rule) | balanced accuracy |
   | PC2 | same, general reasoning LLM | P03 / G02 | `qwen3_8b_think` | B\* | balanced accuracy |
   | PC3 | New context (all K562 treated outcomes held out) | P03 / G04 | `cellgemma_e4b` | B\* | balanced accuracy |
   | PC4 | same, general reasoning LLM | P03 / G04 | `qwen3_8b_think` | B\* | balanced accuracy |
   | PC5 | Numeric effects, unseen target | P04 / G02 | `cellgemma_e4b` | context mean shift | MSE skill |
   | PC6 | Composition (components hidden) | P07 / G06 | `qwen3_8b_think` | additive singles | balanced accuracy |
   | PC7 | Uses baseline transcriptomics (DGN01) | P03 / G02 | `qwen3_8b_think` | its own `metadata_only` view | balanced accuracy |
   | PC8 | Uses signature evidence | I02 / G02 | `qwen3_8b_think` | its own `name_only` view | accuracy |

2. **The systems are chosen by role, never by pilot results.**
   - CellGemma is the perturbation-specialised language model. It has no combination or interpretation interface,
     so it takes PC1, PC3 and PC5.
   - Qwen3-8B with thinking is the general reasoning language model. It takes the paired input-use comparisons.
   - Every other system is reported descriptively in the per-family tables.
3. **The comparator B\* is chosen by a dev-only rule.** It is the registered non-LLM baseline with the highest dev
   metric on the same family and profile. It is frozen (name plus fit-manifest hash) before the test partition is
   opened. P04 and P07 use the comparator their primary metric names in spec §13.1: mean shift and additive singles.
4. **The test is fixed in advance.**
   - The statistic is the paired difference on the same cohort, using draw 0 only.
   - Intervals are 95% paired cluster bootstrap intervals (B = 2,000, fixed seed), resampling by target, combination
     or episode as listed.
   - p-values are two-sided bootstrap p-values.
   - A comparison that cannot be estimated takes p = 1 and stays in the family:
     - the system declares the cohort unsupported;
     - the cohort has fewer than 30 clusters;
     - the cohort has no class-sufficient cell.
   - Model failures count as incorrect.
5. **Cohorts.**
   - Selection is outcome-blind and deterministic, by group sample. It is frozen before generation.
   - Conditions in the development-exposure inventory form a separate stratum (T-L10).
   - Checkpoint training exposure is reported on every row and never filtered (T-L09). For example, CellGemma's
     training data include the Replogle and Nadig screens, so PC1, PC3 and PC5 are labelled `exposure_confirmed`.
6. **H3 is registered as not tested in v0.1** (spec §13.7) and is reported only descriptively.

## Consequences
- `analysis` refuses to run a primary comparison when the registry's sha256 differs from the one recorded at the
  first test prediction.
- PC7 needs a P03 `metadata_only` view, which is built with the DGN matrix (G7) under the same parents and cohort.
- A significant result supports only its stated claim, within its exposure label. A null result is reported with
  its interval and is never "no effect".
