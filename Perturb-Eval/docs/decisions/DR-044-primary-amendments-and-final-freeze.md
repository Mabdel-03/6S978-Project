# DR-044: Primary-comparison amendments (PC5, PC6, B*) and the final-test freeze (T-H09)

Date: 2026-12-07. Status: accepted. Scope: `configs/runs/core_primary_comparisons.yaml`, `analysis/primary.py`,
`runs/freeze.py`, `cli.py` (`run predict`, `run cellgemma-hf-plan`, `baselines evaluate|legacy|episodes`),
`harbor/package.py`, `release_build.render_subset`.

**Timing.** All changes were made before G6 closes. At that point:
- no test-partition prediction exists;
- no CellGemma P04 row has been scored under any configuration. The CellGemma pilot cache-predict has not run.

The registry's rule ("changing this file after the first test prediction is a protocol violation") therefore still
allows the change. The registry records it under `amendments:`.

## 1. PC5 cannot be computed as registered

PC5 registered `cellgemma_e4b` on P04/G02 with `skill_mse_vs_mean_shift`.
- CellGemma's P04 artifact is on its native scale, `cellgemma_log1p_delta`.
- Under DR-028 (accepted before DR-036 registered the comparisons), a native scale earns the scale-free metrics only.
  `{set}.mse` and `{set}.mse_no_change` are `None` on every CellGemma row.
- `primary._mse` therefore raises on every row. PC5 was not estimable by construction.

The baseline-episodes build found this (agent report, 2026-12-07). Two further defects in the same comparison:
- P04 episodes have two eligible queries. q02 (`signed_rank`) has no numeric endpoint, but `run_comparison` did not
  filter to q01.
- A failed q01 answer carries no detail. The registered `missing_numeric: no_change` could not be applied, so
  `_mse` raised instead.

**Decision.**
- PC5 keeps its system, family, profile, scope (`all`), cluster unit (target) and comparator (`mean_shift`).
- Its metric becomes `pearson_gain_vs_mean_shift`: the mean q01 Pearson of the system minus the mean q01 Pearson of the
  mean shift, over the same aligned queries.
- A failed, absent or constant prediction counts as Pearson 0. This is the q01 reward's convention (DR-028), and the
  registry records it as `missing_numeric: zero_correlation`.
- `query_kind: numeric_delta` restricts both arms to q01.
- The claim is restated as "effect-profile prediction". Pearson tests the shape of the predicted profile, not its
  magnitude. That is all a native-scale profile supports without inventing a scale.
- `skill_mse_vs_mean_shift` stays as a reported companion (`companion:`), never tested.
  - It applies only to systems whose artifact is on the query's numeric scale (chat systems, baselines).
  - A failed row there now takes `mse_no_change` from its paired row. That value depends on gold only, so the
    registered no-change fallback works even when the failed row carries no detail.

**Rejected alternatives.**
- Keep PC5 as registered and let it enter Holm with p = 1. That spends a primary slot on a comparison known in advance
  to be impossible.
- Switch the system to a chat model. That changes which claim is tested (bio-model vs general LLM), and PC2 and PC4
  already cover the general LLM.

## 2. PC6 is not estimable by construction (no change)

The P07 G06 test components-hidden cohort has 14 combination clusters, below the registered minimum of 30. In 7 of
the 14, at least one single is not TRAIN, so the additive comparator falls back to the mean shift for that component.

PC6 stays registered and enters the Holm family with p = 1, as the denominators rule already prescribes. Replacing it
would mean choosing a new primary claim with knowledge of cohort sizes. Keeping it is the conservative choice. The
registry notes it, and P07 is reported descriptively.

## 3. B* is computed on scored dev episode rows

The registry said B* comes from `baselines evaluate`. That command has no pooled family × profile metric. It also:
- skips non-ok predictions where §13.6 counts them as incorrect;
- breaks ties with a different rule;
- records no fit fingerprint.

B* is now chosen by `baselines.episodes.select_comparator`, on the rows that `perturb-eval baselines episodes --partition dev`
scores through the same scorer as every model. In that path:
- failures are incorrect;
- ties go to the earlier candidate;
- `fit_manifest_sha256` is identical for dev and test fits, so name plus fingerprint can be frozen in
  `runs/<run>/primary/comparators.json` before the test partition is opened.

## 4. Final-test freeze (T-H09)

`perturb-eval run freeze` (module `runs/freeze.py`) writes `configs/runs/final_freeze.json` once, with O_EXCL. It records:
- **per system:** revision, production engine, model-manifest hash and system-config hash. An `UNRESOLVED` revision
  refuses the freeze. A registry-`blocked` system is listed under `excluded_systems` with its reason.
- **globally:** the text-protocol hash; the scorer version with its locked tree hash; and the sha256 of every task,
  label, split, exposure, serving, review and primary-registry config.
- **per release:** the release's merkle hash.

`check()` recomputes everything and refuses (exit 3) on any difference, a missing freeze, or a system or release absent
from it. It is called in these places:
- **`run predict` and `run cellgemma-hf-plan`:** when the plan asks for `test`, or selects an episode that is test under
  its only profile, or test under every profile it belongs to. P04/P05 pilot episodes are dev under one profile and
  test under another; they do not trigger it. Checked on every G6 plan: 0 of 1,278 pilot and 0 of 843 calibration
  episodes trigger.
- **`harbor.package`:** when the subset was rendered for `test` (`subset.json` `partitions`) or holds a task whose
  partition is `test`.
- **`baselines evaluate|legacy|episodes --allow-test`:** checks the globals.

Dev, train and calibration work never consults the freeze.

## 5. Release render: membership-aware partitions (bug fix)

`render_subset` filtered on `str(meta["partition"])`. P04/P05 metas carry a per-profile `membership` and no
`partition`, so a P04/P05 render selected nothing. The core-b pilot render (`render_coreb.sh`) would have hard-stopped
on its episode-id file. It had not run yet.
- The filter now uses `runs.predict.in_partitions`, the same rule as predict.
- `task.toml` records `partition = "dev+test"`-style labels for membership episodes.
- `subset.json` records the requested `partitions`.
- `render_coreb.sh` now asks for `dev` only. Every core-b pilot episode is dev under the profile it was drawn for.

Existing one-partition subsets render byte-identically except for the new `partitions` key. No existing subset is
re-rendered.

Tests: `tests/unit/test_g6_primary.py` (PC5 metric, q01 filter, paired no-change fallback) and
`tests/unit/test_g9_freeze.py` (touch rule, round trip, every refusal, package and baseline gating, partition labels).
