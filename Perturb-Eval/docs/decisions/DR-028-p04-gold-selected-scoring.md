# DR-028 — P04 profile scoring on gold-selected sets; scorer pe-scorer-1.2.0

Status: accepted (2026-12-07, before any P04 episode is built or any P04 answer exists) · Code:
`scoring/profile_scorer.py`, `scoring/episode_scorer.py` (`_score_profile_queries`), `scoring/grader.py`,
`schemas/submission.py`, `schemas/enums.py`, `tasks/measured.py`, `models/prompting.py`, `data/dose.py` · Tests:
`tests/unit/test_g4_p04.py`, `tests/unit/test_g3_dose.py` · Lock: `locks/scorer.lock.json` `pe-scorer-1.2.0`

## Context
A review of the task cards (docs/task_cards/P04.md, P09.md) found four defects before any P04 or P09 episode had
been built:

1. **Gameable q01 reward.** Under pe-scorer-1.1.0, the q01 (`numeric_delta`) reward was max(0, Pearson) over the
   genes the system *chose* to submit. Three exact values scored 1.0, and coverage was recorded but never entered the
   reward. Spec §7 P04 asks instead to "select top-K evaluations using measured gold only on the scorer side; include
   all-gene metrics to reveal selection effects".
2. **Native-scale artifacts were schema-invalid.** CellGemma's and C2S's profile engines label their `delta_profile`
   artifacts `cellgemma_log1p_delta` and `c2s_rank_model_log1p_delta`, which were not `EffectScale` values. Every
   P04 submission from these systems would have failed validation as `invalid_output`. This was confirmed directly
   against `ProfileArtifact`.
3. **No kind, scale or frame checks.** The P04 path did not check the answer's kind and scale (the other families
   do). It did not check the artifact's scale or reference frame. Two artifacts of one kind silently collapsed to one.
4. **Readthrough constituents.** The targets' readthrough constituents were scored as downstream genes. P03 excludes
   them from its panel (data/labels.py).

The P09 card also found that `dose_shape` labelled a constant all-`down` series `monotone_increasing`.

## Decision
- **Evaluation sets come from gold only.** Over the eligible non-target genes, the sets are:
  - `all`;
  - `gold_top20`, `gold_top50` and `gold_top100`: the largest measured |Δ|, ties broken by HGNC ID;
  - `affected`: non-zero pointwise affected sign;
  - `submitted`: diagnostic only.

  An unlisted gene is scored as a **predicted change of 0**. The prompt (P04 question and the chat answer rule) states
  this explicitly, so a system knows that omission means "no change". Per set, the scorer reports:
  - Pearson, Spearman and sign agreement;
  - MAE, MSE and RMSE;
  - skill over no-change, 1 − MSE/MSE₀;
  - coverage.

  Skill over the context mean-shift baseline (spec §13.1) is computed host-side as a ratio of the two systems' MSEs on
  the same episodes and set. The mean-shift baseline is scored through the same verifier.
- **q01 reward** = max(0, Pearson on `gold_top50`), 0 when undefined. It is a convenience scalar; the metrics are the
  endpoints. It is scale-free, so it is comparable across systems with and without a calibrated scale. The q02 reward
  is unchanged: normalized signed precision@50. Its docstring now says so.
- **Native model scales** `cellgemma_log1p_delta` and `c2s_rank_model_log1p_delta` are added to `EffectScale`. They
  are accepted only on a `delta_profile` artifact, and they earn the **scale-free metrics only**. No numeric-error
  metric is invented for a scale that is not the query's (spec §7 P04, §13.1).
- **Checks.**
  - The answer must match the query's kind and scale.
  - The artifact must be in the query's reference frame, else `wrong_reference_frame`.
  - The artifact must be on the query's scale or, for `delta_profile`, a native scale; else `wrong_profile_scale`.
  - A submission may carry one artifact per kind. A duplicate kind is a schema error, giving `invalid_output`.
- **Target mask** = targets plus their readthrough constituents (`meta.readthrough_ids`), the same rule as P03.
- **`dose_shape`**: a constant non-zero series takes the shape of its sign. The sign-flip symmetry over all 81
  sequences is tested.
- **Versioning.** SCORER_VERSION goes to `pe-scorer-1.2.0`, with a new tree lock. Every built family is regolded with
  `slurm/pe_tasks.sbatch regold`, and the regold check proves only `scorer.version` changed. The releases pinned to
  1.1.0 (`v0.1.0-legacy`, `v0.1.0-reference`) stay immutable. They are superseded by new release names, recorded in
  `docs/GATES.md`, and no 1.1.0 release is used for a scored run.
- **Config hashes.** `data/dose.py` is now hashed into the CellGemma and C2S readout configs, because their P09
  readout uses `dose_shape`. The chat text protocol changes with the new answer rule. No production or pilot
  prediction existed under the old hashes: the pilot and composite-smoke jobs were held before this change.

## Consequences
- Every P04 table reports `gold_top50` beside `all`, and the coverage of each, so selection effects stay visible.
- A chat system that lists 200 genes and a profile model that covers its whole decoder are scored on the same
  gold-chosen genes. The chat system's unlisted genes count as zero predictions, not as missing.
- CellGemma and C2S P04 rows carry `numeric_scale = false`. Their MAE/RMSE cells are empty by construction, never
  zero.
