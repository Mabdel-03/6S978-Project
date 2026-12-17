# DR-053: count-based headline eligibility and a direction-given-change readout

Status: **accepted 2026-12-09, option A (user decision).** Drafted the same day as a proposal (§1–§6, kept as
written). §7 records the adoption, the implementation and the adopted verdicts. Adopted before any test-partition
prediction (G9) and before `perturb-eval run freeze`. It supersedes in part DR-037: the class-share rule no longer
gates a headline.
Builds on DR-036 and DR-044 (primary comparisons), DR-037 (class sufficiency), DR-049 (ties) and DR-031 (GX-b).

## 1. Context

DR-037 lets a family × source cell headline only if each of up / down / equivalent_mean is at least 10% of its
determinate labels. A share measures **balance**, not **evidence**. What a headline needs is a per-class metric
(per-class recall, balanced accuracy) estimated precisely enough under the cluster bootstrap. That precision depends on
how many independent clusters (perturbations, compounds, combinations) carry each class. The share rule gets this
wrong in both directions:

- **P03 D02** fails the share rule (up 1.7%), yet its 2,362 "up" labels come from 960 targets.
- **P03 D06** passes the share rule, yet its "down" labels behave like 25 independent compounds: a few cytotoxic
  compounds carry many of them.

**Rejected alternatives.**
- **Subsampling the majority class.** It adds no up or down evidence. It could only be done at scoring time, since
  choosing queries by label would leak gold into the public task. Done at scoring time it reproduces balanced accuracy
  with extra variance.
- **Dropping or merging classes in the tasks.** Changed vs unchanged stays imbalanced (D08: 7.8 / 92.2). Up vs down is
  a different question, adopted here as a readout (§3.3), not as a replacement task.
- **Re-choosing ε.** DR-037 rejected this: it changes the estimand after seeing the yield.

## 2. What was known when this was drafted

- **Class shares** of every cell were known: DR-037 and the GX-b receipt.
- **Cluster counts** in §5 were computed while drafting, before this rule was fixed:
  - Script `$PE/runs/_plans/dr053/class_counts.py`, job 32318191.
  - Output `$PE/reports/dr053/class_counts.json` (sha256 `66933dd7aa397192…`).
  - Only train and dev rows were read, with the row selection of the existing verdicts. The determinate totals match
    DR-037's yield table to its rounding, and the GX-b receipt exactly.
- **The threshold and the cluster measure are not taken from those counts:**
  - 30 is the registered estimability minimum: `MIN_CLUSTERS` in `analysis/primary.py` and
    `core_primary_comparisons.yaml` (frozen 2026-12-07).
  - Kish effective size is the standard design-effect measure for unequal cluster sizes.
  - The alternative measure (distinct clusters) is reported beside it, so the effect of the choice is visible.
- **Model outputs.** None exist for any extended cell (D08, D09, D11). For core cells, the G6 dev pilot exists and its
  predicted-class distributions were inspected. No test prediction exists for any system.

## 3. Proposed decision

### 3.1 Count criterion (headline eligibility)

For a family × source cell and each class k ∈ {up, down, equivalent_mean}:

- **n_c,k** is the number of determinate train/dev labels of class k in cluster c. The test partition is never read.
- **The cluster is the task builders' `cluster_id`:**
  - genetic arms: sorted HGNC targets joined by `+` (`tasks/measured.py` `intervention_of`);
  - chemical arms: the compound (`tasks/dose_tasks.py`);
  - P09t: the series target.
- **K_eff,k = (Σ_c n_c,k)² / Σ_c n_c,k²**, Kish's effective number of clusters.
- **`count_sufficient` holds if and only if min_k K_eff,k ≥ 30.**

Why 30 and why Kish:
- **30.** It is the registry's estimability minimum. At K_eff = 30, the 95% half-width of a per-class recall near 0.5
  is about ±0.18 (1.96·√(0.25/30)), the same precision the registry accepts for a primary comparison.
- **Kish rather than distinct clusters.** A class concentrated in a few clusters gives the cluster bootstrap fewer
  effective units than its cluster count suggests. D08 P03 "up" spans 50 targets, but the largest one carries 13.7% of
  the labels, giving K_eff 18.7.
- **The choice is the stricter one here.** Counting distinct clusters would also admit D08 P03 and D11 P06 (§5).

### 3.2 The share rule becomes a descriptor

- `class_sufficient` (DR-037) is still computed and published as `class_balance`. Under the scope chosen in §4, it no
  longer gates headlines on its own.
- Every result in a cell with a class share below 10% keeps DR-037's reporting: balanced accuracy, per-class recall
  with cluster-bootstrap intervals, and the predicted-class distribution with `<tied>` as its own class (DR-049).

### 3.3 Direction-given-change readout (secondary; not in the Holm family)

**Question it answers.** When the gene really moved, did the model put more weight on the right direction?

**Families.** P03, P06, P07, P08, P09 and P09t: those with three-way labels. Legacy P02 is excluded, because it is
already conditional on differential expression.

**Population.**
- Scored test queries whose gold label at the family's primary margin is up or down.
- Models still answer every query, and no task, panel or public byte changes.
- Selecting rows by gold happens only at host-side aggregation, so no label information reaches a model.

**Score.**
- s = P(up) / (P(up) + P(down)), from the validated submission probabilities. P(no change) is ignored.
- s = 0.5, including P(up) + P(down) = 0, counts as `tied`:
  - incorrect for sign accuracy;
  - midrank for AUROC;
  - the tie rate is reported.

**Denominators** (spec §13.6).
- Model failures (`invalid_output`, `length_limit`, missing answer, `abstained`) count as incorrect.
- `unsupported_interface` is excluded and reported.

**Metrics.**
- Balanced sign accuracy: the mean of the up recall and the down recall; chance is 0.5.
- AUROC of s between gold-up and gold-down queries.
- Cluster bootstrap over the family's cluster unit (paired when two systems are compared): B = 2,000, seed 20261207.

**Where shown.**
- As a headline readout only in cells where both up and down have K_eff ≥ 30.
- Elsewhere as descriptive, with its counts.

**Implementation.**
- Host-side aggregation (`analysis/`) reads the validated submission bytes that the verifier hashed, plus the private
  gold.
- Unchanged: `pe-scorer-1.2.0`, `per_query.jsonl`, the task trees and the T-H09 freeze guard.
- The submission already carries `{down, equivalent_mean, up}` for every `direction3` answer. It was checked on G6
  pilot artifacts.

### 3.4 Unchanged

- `configs/runs/core_primary_comparisons.yaml` (PC1–PC8, Holm family, denominators).
- `configs/labels.yaml` (policy, ε = 0.10, `class_sufficient_at_primary`).
- `configs/contrasts.yaml` (ε_C = 0.15).
- All splits, panels, tasks, releases and the scorer.
- The GX-b `class_sufficiency.json` and receipt: they record the share rule as run.

## 4. Scope (decided 2026-12-09: **A**)

| Option | Rule for a headline | Headline cells (P03 unless named) | Change vs today |
|---|---|---|---|
| **A** (recommended) | count criterion, all sources | D02, D03, D04, D11 P09 | gains D02, D03, D04; loses D06 |
| B (conservative) | share **and** count, all sources | D11 P09 | loses D06; never expands |
| C | count criterion, extended sources only | D06, D11 P09 | none now; future sources only |

**Recommendation: A.**
- The share rule was a proxy for evidence, and A follows the evidence in both directions. It admits three large core
  cells and removes D06, the cell the share rule admitted.
- Its inputs (30, Kish) predate the counts, and it leaves every registered test unchanged.
- Its risk is that core dev pilot outputs exist. Their predicted-class distributions were seen, but no test result
  exists.
- B is the fallback if no eligibility may expand after the G6 pilot.

The headline cells in this table come from the drafting counts. The adopted verdicts are in §7: P03 D04 drops out and
P06 D02 and P07 D04 come in.

## 5. Consequences

Each cell shows the share verdict (DR-037 / GX-b), then for up / down / equivalent the Kish effective clusters and, in
brackets, the distinct clusters, then the verdict under each measure.

| Cell | Share verdict | K_eff up / down / equiv. [distinct] | Count (Kish) | Count (distinct) |
|---|---|---|---|---|
| P03 D02 | deficient | 531 / 594 / 4,856 [960 / 1,196 / 7,647] | **sufficient** | sufficient |
| P03 D03 | deficient | 277 / 375 / 432 [507 / 696 / 1,214] | **sufficient** | sufficient |
| P03 D04 | deficient | 82 / 95 / 148 [108 / 145 / 188] | **sufficient** | sufficient |
| P03 D05 | deficient | 2.3 / 5.4 / 6.9 [3 / 7 / 7] | deficient | deficient |
| P03 D06 | **sufficient** | 46 / **25.5** / 135 [115 / 93 / 179] | deficient | sufficient |
| P03 D08 | deficient | 18.7 / 21.3 / 166 [50 / 51 / 214] | deficient | sufficient |
| P03 D09 | deficient | 7.4 / 10.7 / 21.9 [15 / 18 / 25] | deficient | deficient |
| P07 D08 | deficient | 9.0 / 9.8 / 25.2 [11 / 12 / 32] | deficient | deficient |
| P08 D08 | deficient | 1.0 / 1.0 / 6.1 [1 / 1 / 9] | deficient | deficient |
| P06 D11 (ε_C 0.15) | deficient | **29.8 / 29.4** / 104 [136 / 148 / 181] | deficient | sufficient |
| P09 D11 | **sufficient** | 131 / 99 / 159 [183 / 183 / 183] | **sufficient** | sufficient |
| P09t D09 | deficient | 10.0 / 11.9 / 23.1 [17 / 19 / 25] | deficient | deficient |

- **D11 P06 misses by 0.2–0.6** effective clusters at its primary margin, and the rule is not adjusted to admit it. At
  ε_C 0.10, a sensitivity margin, it would reach 40.6 / 41.0, but the primary margin governs (DR-031 amendment).
- **The extended sources gain nothing under any option.** Their minority labels come from few independent
  perturbations: D09 has 25 targets, and D08's up and down labels are concentrated. That is a property of the data,
  which no rule should hide.
- **The direction readout's headline cells** (up and down K_eff ≥ 30): P03 D02, D03 and D04, and D11 P09. Everywhere
  else it is descriptive.

## 6. If adopted (done 2026-12-09; see §7)

1. `configs/runs/headline_rules.yaml`, holding the threshold, the measure, the classes, the scope and the readout
   specification. Add it to `runs/freeze.py` `GLOBAL_CONFIGS`, so the final freeze hashes it.
2. `analysis/headline.py` writes `headline_eligibility.json` from train/dev label rows. Unit tests:
   - the Kish formula;
   - test rows are never read;
   - the cluster rule equals the task builders' `cluster_id` on a fixture;
   - the §5 table reproduces from `class_counts.json`.
3. `analysis/direction_readout.py` plus its report section. Unit tests:
   - the score does not depend on P(no change);
   - tie handling;
   - failures count as incorrect;
   - only gold up and down rows are used;
   - deterministic output (T-A09).
4. Add a "superseded in part by DR-053" note to DR-037 (options A and B), and a GATES.md entry.
5. If rejected: keep this record with status `rejected`, and keep DR-037 as is.

## 7. Adoption and implementation (2026-12-09)

**Decision.** The user chose option A on 2026-12-09: the count criterion governs every family × source cell. The
threshold (30) and the measure (Kish) are as proposed.

**Implementation.** The scorer (`pe-scorer-1.2.0`), the registry (`core_primary_comparisons.yaml`), labels, splits,
tasks and releases are all unchanged. New or changed files:

- **`configs/runs/headline_rules.yaml`** (`headline-rules-v1`, sha256 `46d4f052ebcd9996…`).
  - It holds the criterion, the share descriptor, one row selection per cell and the readout specification.
  - It is in `runs/freeze.py` `GLOBAL_CONFIGS`, so the final freeze hashes it.
- **`analysis/headline.py`** builds `$PE/reports/headline/headline_eligibility.json` (sha256 `81d3985ad81b2cdb…`).
  - Command: `perturb-eval report headline-eligibility`.
  - Train/dev rows only: the partition filter is applied in the parquet read.
  - Clusters use the builders' own `intervention_of` rule (§3.1).
  - A label row with no construct row makes the cell `not_assessable` (none occurred).
  - A CLI rebuild is byte-identical to the artifact.
- **`analysis/direction_readout.py`**, called by `analysis/aggregate.py`.
  - Its output is the `direction_given_change` section of the aggregate JSON, plus a markdown table.
  - The existing per-cell fields are unchanged.

**Tests.**
- `tests/unit/test_dr053_headline.py`:
  - the Kish formula;
  - the §5 verdicts reproduce from the drafting counts (`tests/fixtures/dr053_class_counts.json`, a copy of
    `class_counts.json`);
  - test rows are never read (a spy on the parquet read, and a fixture whose 600 test rows would flip the verdict);
  - the cluster rule equals the builders' `cluster_id` for P03 genetic and chemical, P06, P07, P08 and P09;
  - the rules are frozen, with threshold = `MIN_CLUSTERS`.
- `tests/unit/test_dr053_direction_readout.py`:
  - the score ignores P(no change);
  - ties are incorrect and midranked;
  - failures are incorrect and enter AUROC at s = 0.5;
  - only gold up/down rows are used, and unsupported rows are excluded and counted;
  - the weighted bootstrap AUROC equals the midrank statistic on expanded rows;
  - paired differences use the same draws;
  - output is deterministic (T-A09).
- Full unit suite: see GATES.md.

**Three points settled while implementing.** Each was fixed before the adopted verdicts below were computed, and none
moves the threshold or the measure.

1. **P03 cells exclude combination arms.** The P03 builder never builds them (DR-015, `exclude_combinations`), so they
   are not P03 queries. The drafting counts (§5) included them, as DR-037's yield table did.
   - With that filter off, the package reproduces `class_counts.json` exactly for all 12 §5 cells: n, distinct
     clusters, K_eff and determinate totals. Logs: `$PE/logs/dr053/elig_final.out`, script
     `$PE/runs/_plans/dr053/build_and_check.py`.
   - With the filter on, **P03 D04 (Norman) becomes count-deficient**: up K_eff 26.9 across 37 single-target
     clusters. Its "up" labels in §5 leaned on combination arms.
   - D05 (592 → 259 determinate labels) and D08 (6,215 → 5,484) change and stay deficient. D02, D03, D06 and D09
     have no combination arms at G01, so their counts are unchanged.
2. **The core P06–P09 cells had no prior verdict.** They are assessed here for the first time, with the selection of
   the same family's GX-b cell (P06: G01 `eligible_c` at the primary margin ε_C 0.15, split by `source_scored`; P07:
   combination arms at G06; P08: all eligible rows; P09: eligible train rows of held-out series).
   - P07 D05 (Adamson) is `descriptive_only` by design (DR-007) and has no G06 combination rows.
   - P06 D02 pools K562 essential↔RPE1 with the essential↔GWPS invariance control. Its eligibility is carried by the
     RPE1 pair alone (K_eff 51.8 / 53.0 / 139.9). The control adds 7 up and 6 down labels (K_eff 4.5 each).
3. **The readout's headline needs a large enough scored cohort.** A cell headlines the readout only if its train/dev
   labels qualify (§3.3) **and** its scored cohort has ≥ 30 up and ≥ 30 down clusters (the registry's minimum).
   - Otherwise the readout is `descriptive` and states the reason.
   - A label-only answer (no probabilities) is scored as its one-hot vector, so a label of "no change" counts as a tie.

**Adopted verdicts** (train/dev labels; K_eff up / down / equivalent, distinct clusters in brackets):

| Cell | Share (descriptor) | K_eff up / down / equiv. [distinct] | Count criterion | Readout headline |
|---|---|---|---|---|
| P03 D02 | deficient | 531 / 594 / 4,856 [960 / 1,196 / 7,647] | **sufficient** | yes |
| P03 D03 | deficient | 277 / 375 / 432 [507 / 696 / 1,214] | **sufficient** | yes |
| P03 D04 | deficient | **26.9** / 33.8 / 76.0 [37 / 58 / 90] | deficient | no |
| P03 D05 | deficient | 1.0 / 2.6 / 3.0 [1 / 3 / 3] | deficient | no |
| P03 D06 | balanced | 46.1 / **25.5** / 135 [115 / 93 / 179] | deficient | no |
| P03 D08 | deficient | 16.2 / 18.1 / 142 [43 / 40 / 180] | deficient | no |
| P03 D09 | deficient | 7.4 / 10.7 / 21.9 [15 / 18 / 25] | deficient | no |
| P06 D02 | deficient | 55.2 / 55.2 / 200 [81 / 97 / 376] | **sufficient** | yes |
| P06 D03 | deficient | 25.3 / 24.0 / 60.4 [41 / 42 / 163] | deficient | no |
| P06 D06 | deficient | 20.4 / 19.9 / 1.0 [26 / 28 / 1] | deficient | no |
| P06 D11 | deficient | 29.8 / 29.4 / 104 [136 / 148 / 181] | deficient | no |
| P07 D04 | deficient | 49.4 / 72.9 / 82.2 [67 / 99 / 102] | **sufficient** | yes |
| P07 D05 | — | no G06 combination rows | descriptive only | no |
| P07 D08 | deficient | 9.0 / 9.8 / 25.2 [11 / 12 / 32] | deficient | no |
| P08 D04 | deficient | 5.1 / 5.3 / 21.7 [7 / 6 / 37] | deficient | no |
| P08 D08 | deficient | 1.0 / 1.0 / 6.1 [1 / 1 / 9] | deficient | no |
| P09 D06 | balanced | 47.6 / **23.9** / 146 [118 / 96 / 183] | deficient | no |
| P09 D11 | balanced | 131 / 99 / 159 [183 / 183 / 183] | **sufficient** | yes |
| P09t D09 | deficient | 10.0 / 11.9 / 23.1 [17 / 19 / 25] | deficient | no |

**Headline cells: P03 D02, P03 D03, P06 D02, P07 D04 and P09 D11.** Compared with DR-037:
- Gained: P03 D02, P03 D03, P06 D02 and P07 D04.
- Lost: P03 D06, a share-balanced cell whose "down" labels come from about 25 effective compounds.
- P09 D06 (sci-Plex3 dose) is share-balanced but count-deficient for the same reason.
- P09 D11 is unchanged.

Every other cell reports balanced accuracy, per-class recall and the predicted-class distribution, labelled
descriptive.

**What the readout check on the dev pilot showed.** The readout was run on G6 dev-pilot receipts
(`cellgemma_e4b`, `qwen3_8b_nothink`) to check that it parses real submissions. Every row scored from validated
probabilities, failures were counted, and no unsupported rows occurred. On `qwen3_8b_nothink` 86 of 104 gold up/down
rows of P03 D02 are tied (P(up) = P(down)); the readout reports the tie rate for this reason. These dev numbers are not
results and were seen only after the rule was fixed.
