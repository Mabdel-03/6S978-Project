# DR-030 — Measured-family builder corrections before the G4 build (P03–P09)

Status: accepted (2026-12-07). P03–P09 were not yet built, so no episode, gold or answer existed under the old
builders. · Code: `tasks/measured.py`, `tasks/contrast_tasks.py`, `tasks/combination_tasks.py`,
`tasks/dose_tasks.py`, `tasks/build.py`, `configs/tasks.yaml` · Tests: `tests/unit/test_g3_dose.py`,
`tests/unit/test_g4_p03.py`, `tests/unit/test_g4_p04.py` · Related: DR-015 (amended here), DR-028 (P04 scoring)

## Context
The per-family task cards (`docs/task_cards/`) listed builder defects and spec deviations. Each one was checked
against the code before it was changed. This record lists the corrections and the deviations that are kept on
purpose.

## Corrections
1. **Information regime (spec §3.3).** Episodes that carry measured support now declare `support`:
   - P06 `source_supported`;
   - P07/P08 `single_support`;
   - P09 `dose_support`.

   The hidden variants stay `closed`, as M01 already did.
2. **P09 per-dose plate-matched controls.** In D06, 598 of 610 complete series use four distinct control groups, one
   per dose. Episodes used to show only the first held-out dose's control. Now each dose gets its own named context
   `ctx_<dose>nM` (the same public cell context). Each dose's intervention or support observation is bound to that
   context, and `baseline_profile` supplies that dose's own control asset. The question says so, and meta records
   `control_groups`. Profile engines already map baselines by `context_id` (as in P06), so CellGemma and C2S read the
   matching control for each dose.
3. **P09 gene symbols.** P09 now carries the `gene_annotation` evidence that every other measured family has.
4. **Ownership (DR-015).**
   - P03 no longer builds G08i/G08e items: dose folds belong to P09. It still excludes doubles, which belong to
     P07/P08.
   - P04 and P05 keep combination arms, because no other family scores a double's vector or program endpoint. This
     is the spec's "response profile or P03/P05 answers" of P07. These items carry strata `arm_kind = combination`,
     are reported with P07, and are never pooled into the single-perturbation P04/P05 headline.
   - P04 and P05 also keep G08 arms through their G08 membership. P09 scores dose-shape and per-dose direction, not
     vectors or programs, so no endpoint is scored twice.
5. **P05 wording.** The standardizing mean and s.d. are fixed per context from ALL of its control cells, while the
   effect is taken against the arm's matched controls (DR-014). The question previously said both statistics came
   from "the matched control cells", which is only exact where the matched control is the whole context.
6. **Release-wide exposure stratum.** Every scored measured gold query (P03–P09) carries `strata.train_in_profiles`:
   the split profiles in which the scored arm is TRAIN, so its outcome is public there as support, baseline fit or
   adapted training. The value is `none` when the arm is held out everywhere. A frozen system is stateless across
   episodes, so this is not a leak into a trial. It marks items that are not "experimentally unseen" release-wide,
   for the adapted, retrieval and exposure tables. P06 `source_supported` keeps its `variant` stratum for the
   same-target-other-context case.
7. **Registry.** `configs/tasks.yaml` `prediction_kinds` now match what the builders emit:
   - P05–P08: `direction3`, on their own scales;
   - I02: `class_choice` + `free_explanation`;
   - S02: `synthetic_choice` only.

## Deviations kept (recorded, not changed in v0.1)
- **P08 answer form.** Spec §7 P08 says that when singles are hidden, the model's interaction is computed from its
  predicted singles and double. v0.1 asks for the interaction class directly. In `components_hidden`, all three arms
  are shown as interventions. Collecting predicted singles and deriving I is a v0.2 item.
- **P08 margin.** ε stays 0.10 on the interaction scale. The margin is a biological equivalence region, not a noise
  allowance. Sampling spread (three arms plus a shared control) enters through the joint-draw simultaneous interval,
  so a wider spread yields more `unresolved` labels, not wrong ones. Labels at 0.05 and 0.20
  (`INTERACTION_MARGINS`) are built for sensitivity. P06 widened ε_C by √2 (DR-015); the two families are reported
  with their own margins and never pooled.
- **Yields.** P05 (condition, program) labels are mostly `unresolved`. P08 (double, gene) labels are 76–87%
  `unresolved`, 12–23% `equivalent_mean` and under 2% `up`/`down`. Both families therefore use balanced metrics and
  the class-sufficiency rule, and the predicted-class distribution is reported beside every score. A constant
  `equivalent_mean` answer scores high on raw accuracy in P08 by construction.
- **No G08 dev partition** (`splits/assign.py dose_fold`, spec §8.2). P09 prompt and calibration choices are made on
  other families' dev data and frozen before P09 test is opened.
