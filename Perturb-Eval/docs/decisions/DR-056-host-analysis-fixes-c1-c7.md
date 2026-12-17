# DR-056: host-analysis fixes C1–C7

Status: **accepted and implemented 2026-12-12** (user request, same day: fix C1–C7 with unit tests).
Source: [AUDIT-2026-12-09](../audits/AUDIT-2026-12-09.md) §C. No G9 prediction had been packaged, scored or aggregated
when this was adopted, so no test result informed any choice here.

## What changes and what does not

All changes are in host analysis: `analysis/aggregate.py`, `direction_readout.py`, `dgn_matrix.py`, `g6_matrix.py`,
`primary.py`, and two callers in `baselines/`. Task trees, prompts, labels, releases, verifier output and the frozen
scorer are unchanged. The refreeze of DR-055 still checks clean, so pending G9 predictions are unaffected.

The registered comparisons (PC1–PC8) keep their definitions, metrics and thresholds.

## Fixes

| ID | Before | Now |
|---|---|---|
| C1 | P03 `metadata_only` rows were filed under `no_baseline_input`, so PC7 and DGN01-P03 would find no rows | The view comes from the gold stratum, else from the release index (`index/<family>/meta.jsonl`). A P03–P05 episode with no baseline input and no recorded view is an error |
| C2 | One cell pooled the variants of M04, P06, P07, P08 and P09 | `variant` is part of the cell, in the main tables and in the direction readout |
| C3 | A P04 episode with no usable submission dropped q02 from the denominator | q02 counts as a missing answer (0), like q01 |
| C4 | Accuracy, balanced accuracy and F1 marked accepted alternatives wrong | An accepted alternative counts as the gold class. Queries with opaque options get accuracy only |
| C5 | Class metrics pooled different query kinds | One set of metrics per class question (`by_kind`) |
| C6 | P04 means skipped failed and constant predictions | They count 0 |
| C7 | The P06 direction readout included arm queries | Contrast queries only (component `c`) |

## Choices that need a reason

1. **C3 is fixed on the host, not in the scorer.** The audit suggested changing `_all_fail` and bumping the scorer
   version. The scorer tree is frozen and embedded in every packaged task, so that would force another refreeze. The
   verifier row already says what happened (`protocol_only` on an eligible P04 `signed_rank` query of an episode whose
   status is `missing_submission`, `invalid_output` or `length_limit`), so the host can count it correctly. The Harbor
   reward of a failed episode is 0 either way. Anyone reading `per_query.jsonl` directly must apply the same rule.
2. **A registered comparison refuses rows from the wrong view or variant.** `primary.run_comparison` raises if the rows
   do not carry the registered `view`, `paired_views` or `variant`, or if only one of two paired views has rows. Before,
   a labelling fault looked the same as "not estimable". Both views empty is still a legitimate non-estimable result.
3. **Cell keys.** `system|draw|family|view`, with `|variant` appended only for families that have variants. Other
   keys do not change, so earlier reports stay comparable. `split_cell_key` reads both forms.
4. **No cell-level balanced accuracy or F1 when a cell asks several class questions** (P09, M02, S03). The per-question
   numbers are in `by_kind`, and the tables print them side by side. Choice kinds are split by the query's role, because
   S03 asks three different `synthetic_choice` questions.
5. **Opaque options** are names that mean nothing outside their episode: `arm1`–`arm4` (M02), `x1`–`x3` and value
   tuples (S03). Their order is shuffled per episode, so recall per option name is not a property of a model.
6. **Predicted-class distributions show the labels as answered**, including accepted alternatives.
7. **P04 skill.** A failed prediction is scored as the no-change prediction, i.e. skill 0, which is the registry's
   `missing_numeric` rule. A system on a native scale has no skill value (DR-028), so its cell reports none.
8. **Baseline summaries follow C6 too.** `baselines episodes` now counts failed and constant predictions as 0 in
   `mean_all_pearson`, so model and baseline columns share one convention. The comparator rule B* uses P03 balanced
   accuracy and is unaffected.

## Verification

- `tests/unit/test_dr056_analysis_fixes.py`: 25 tests with hand-computed expected values, most of them the audit's
  scripted examples (C3: 0.35 instead of 0.467; C5: 1.0 and 0.25 instead of a pooled 0.5; C6: 0.2 instead of 0.6).
- Full unit suite: 632 passed, 1 skipped.
- `run freeze --check` over all 20 systems and the frozen releases: no problems.
- **Re-score of the G6 pilot of record** (dev data; job 32860527, exit 0, 53 min;
  `$PE/reports/dr056/pilot-32860527/`). All 20 measured systems went through the fixed aggregator:
  - 877 cells, 259 of them new per-variant cells. No cell without a variant changed its episode count.
  - Outside the variant families, only P04, M02 and S03 numbers moved:
    - P04 mean correct in 10 cells (largest: the composite, 0.0554 → 0.0436);
    - P04 all-gene Pearson in 27 cells (largest: `qwen3_1p7b_nothink` draw 2, 0.114 → 0.0095);
    - P04 top-50 Pearson in 28 cells (largest: the composite draw 1, 0.334 → 0.111);
    - P04 skill against no-change in 19 cells (largest: `qwen3_8b_nothink`, −12.65 → −6.32);
    - M02 (39 cells) and S03 (18 cells) now report class metrics per question instead of one pooled value.
  - The draw-0 DGN matrix equals the G7 matrix of record for every system.
  - Every episode of the seven `-r2` releases resolves to a view; all 88,258 P03 episodes of `v0.1.0-dgn-r2` are
    `metadata_only`.
  - sha256: `pilot_report.json` `368495113638073f…`, `cell_diff.json` `5af7c9222994d1b5…`, `dgn_matrix.json`
    `c9f6edd0582f0846…`.

## Not covered

- **C8** (`<tied>` reporting, DR-049) and **C10** (new, found while doing this: cells still pool split profiles) were
  left open here. Both are done in [DR-057](DR-057-tie-reporting-and-per-cohort-final-report.md) (2026-12-13).
- The G6 and G7 reports of record are unchanged. Their affected numbers are superseded by the recomputed pilot report
  named above, not edited.
