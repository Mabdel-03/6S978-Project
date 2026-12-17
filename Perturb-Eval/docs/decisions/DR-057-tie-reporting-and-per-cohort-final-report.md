# DR-057: tied answers as their own class, and one G9 table per cohort

Status: **accepted and implemented 2026-12-13.** Closes C8 and C10 of
[AUDIT-2026-12-09](../audits/AUDIT-2026-12-09.md) (and the open parts of C9), which
[DR-056](DR-056-host-analysis-fixes-c1-c7.md) left for the G9 report. No G9 prediction had been packaged, scored or
aggregated when this was adopted, so no test result informed any choice here.

## What changes and what does not

Only host analysis changes: `analysis/aggregate.py`, `analysis/primary.py`, `baselines/episodes.py` (its summary) and the
new `analysis/final_report.py`. Task trees, prompts, labels, releases, configs, verifier output and the frozen scorer are
unchanged, and the final freeze still checks clean. PC1–PC8 keep their definitions, metrics and thresholds.

## 1. Tied answers (C8, DR-049 decision 2)

A model can give two or more classes the same highest probability, for example 1/3 each. The frozen scorer counts that as
the first declared class (usually `up`). The predicted-class column did the same, so a model that never chose looked like
a model that always says `up`.

- **Every predicted-class distribution now has a `<tied>` entry**: cell tables, per-question tables, control views, the
  registered comparisons (both arms) and the baseline summaries.
- **Definition.** Two or more classes within 1e-9 of the highest submitted probability. This is the rule of the G6 tie
  record. A label given without probabilities is never a tie.
- **`tie_share`** is the number of ties over valid answers, beside every distribution.
- **No metric changes.** Accuracy, balanced accuracy, F1 and AUROC are computed as before.
- **Verdict collapse is read on committed answers** (DR-049 decision 3), in `answer_reading`:

  | Reading | Rule |
  |---|---|
  | `mostly_tied` | more than half of the valid answers are ties |
  | `collapsed` | one class holds at least 90% of the committed answers, while gold's largest class holds under 90% |
  | `varied` | neither |

- **Control views** keep their rates (how often the answer follows the name or the signature). They now also say how many
  of those answers were ties.

## 2. One table per cohort (C10)

`python -m perturb_eval.analysis.final_report` builds the G9 report. It never averages over split profiles.

**Which rows go in a table.** Exactly the episode ids the plan froze for that cohort
(`runs/_plans/final_g9/<cohort>.json`). Selecting by id matters for P04 and P05: one episode can be test under several
profiles, and gold names only the first.

**Cohorts without a profile** (P07, P08, M01, M02) are split into one table per profile. P07 G06 already has its own
cohort, so it is not repeated. The two P07 cohorts chose their repeat-draw episodes separately, so the G06 table takes
both choices.

**Accounting.** Every planned (draw, episode) must be in a table, and must end in one state:

| State | Closes the cell? |
|---|---|
| `scored` | yes |
| `declared_unsupported`, `context_overflow` | yes; reported as a coverage gap, never as a zero |
| `trial_failed`, `infra`, `absent` | no |

The G9 gate needs every cell closed. A system that a table does not apply to is named as `not_in_stage`, `out_of_scope`
(an adapted model on another split) or `view_absent` (a model without text input on the metadata_only view).

**Which receipts count.** Only complete, passed receipts whose config hash, manifest hash and release are the frozen ones.
If two receipts hold the same episode, the newest counts, once. Everything left out is listed with its reason.

**What each table shows.** Draw 0 is the result. Draws 1 and 2 cover 20% of units, so they are compared with draw 0 on the
same episodes only.

**Per-source blocks (DR-053).** For the three-way direction families, each source gets its own balanced accuracy, recall
per class with intervals, tie share and status. A block is a `headline` only if all three hold:
1. the cell passes the DR-053 rule on train/dev labels;
2. the scored cohort has at least 30 clusters in every class. This is the registry's own minimum, and the direction
   readout already applies it;
3. the cohort is not a development-exposed stratum.

**What a reader needs beside the numbers.** Each table states:

- its **composition**: episodes per source and cell line. The exposure filter removed whole contexts, so a split's name
  does not say what it tests. P03 G02 holds RPE1, HepG2 and Jurkat knockdowns (and one Norman unit), with no K562 CRISPRi.
  P03 G04 is Norman only;
- the **standing limits** that apply to it, from the audit: A3 (G08 doses are public training support elsewhere), A4 (G03
  holds out single drugs) and the study/context confound of G07;
- for **M02**, the **option-count rule** (audit A2): "two arms: not identifiable; otherwise pick an arm". A 2-arm panel
  always has the first answer and a 4-arm panel never does. Over all 72 M02 episodes this rule scores 0.722 with the first
  arm, as the audit found, against 0.367 for a uniform guess. On the 36 test episodes it is 0.694 (0.75 expected with a
  random arm). M02 accuracy means little unless it clearly exceeds that.

The non-LLM baselines appear in the P03, P04 and P07 tables on exactly the same episodes.

## 3. The registered comparisons

No code selected the rows for PC1–PC8 before. `final_report.run_primary` now does:

- Rows are draw 0 of the primary-stage ids of the registered cohort. The view and variant come from the **release index**,
  and `primary.check_registered_scope` then checks the labels on the rows. A mislabelled row is therefore an error and
  cannot pass as "not estimable".
- The comparator is the frozen B* (`primary/comparators.json`) or the one the registry fixes. The test fit must have the
  frozen fit hash.
- **The report stops** if an episode is missing on either side, if a row is development-exposed, if the registry hash
  differs from the freeze, or if a paired comparison has a coverage gap on one side. Dropping pairs would need its own
  decision record.
- PC5 also shows its registered companion set (`gold_top50`), which is never tested.

**Cluster unit.** The bootstrap always resamples the gold `cluster_id`, and each result now says so. PC8 is registered with
`cluster: episode`, but its gold cluster is the target gene: 44 genes for 64 units. Resampling genes is the more
conservative choice, so it stays.

## 4. Found while doing this

- **P06 still pooled different questions.** The two arm questions (a, b; margin 0.10) and the contrast question (c; margin
  0.15) shared one balanced accuracy. They now get separate metrics, as DR-056 did for P09, M02 and S03.
- **A repeat-draw sample could have been lost.** The first dry run held 11,005 of the 11,021 planned grid requests: the
  missing 16 were repeat draws of P07 G06 episodes. They are now included, and the report refuses to run if any planned
  request is in no table.

## Verification

- `tests/unit/test_dr057_final_report.py`: 30 tests with hand-written expected values. Full unit suite: 662 passed,
  1 skipped.
- Dry run on the real plan, before any receipt existed: 42 tables over 9,961 episodes and 20 systems. The tables hold
  11,021 grid requests, 2,811 primary requests and 1,270 primary `metadata_only` requests per system, as in DR-054 §3.
- The freeze check runs inside the report and passed.
- Re-score of the G6 pilot (dev data, 20 systems, job 32886541) against the DR-056 re-score. Outside the predicted-class
  distributions, 644 values differ, all in P06 cells: the pooled scores and the pooled `direction3` question are gone,
  and one entry per component (`direction3:a`, `:b`, `:c`) replaces them. Nothing else changed.
- Tie counts, checked two ways on the nine text and composite systems. Where the new table and the G6 tie record
  (`ties.json`, read from the raw outputs) cover the same answers (58 of 179 cells), the shares are equal. The other
  cells differ because the G6 record also counts unscored queries and splits M04 by path view. A separate recount from
  the trial files, over the scored answers only (job 32891703), agrees with the table in all 116 system x family totals.
- Non-LLM baselines on the planned test episodes (job 32887184): the fits behind both frozen B* comparators have the
  frozen hashes (P03 G02 `19d02b4c...`, P03 G04 `acc4691d...`). Their scores were not read before the report.
- The full report on all 20 systems (2026-12-13): 42 tables, every planned request scored or a declared gap, and two
  separate builds byte-identical (T-A09).

## Amendment 2026-12-13: training exposure in the readable report

Made **after** the first full report had been read. The registry asks for each system's training exposure on every row
(`system_exposure: report`, T-L09). The JSON had it per cell, but the readable tables and the PC1-PC8 table did not show
it. Both now do. This matters most for CellGemma, whose training data include the sources behind PC1, PC3 and PC5.
Compared value by value with the first build, all 150,212 other values are equal; only the eight exposure fields and
the version label (`pe-final-report-2`) are new. Tests: `tests/unit/test_dr057_report_exposure.py`.

## Limits

- The report needs every registered system packaged. With `--system` it gives a partial report without the registered
  comparisons.
- Judge scores (mechanism and interpretation answers) and the DGN matrix are separate reports.
