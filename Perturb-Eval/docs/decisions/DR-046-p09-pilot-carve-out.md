# DR-046: P09 has no G6 pilot (exact blocker); `dose_shape` is reported but never a headline

Date: 2026-12-07. Status: accepted. Scope: `configs/runs/pilot_g6.yaml` (P09 under `excluded`),
`docs/task_cards/P09.md`.

## Problem
G6 requires every family × system to have a verified pilot result or an exact blocker. The pilot is dev-only, and
P09's G08 dose folds have no dev partition (task card P09, "No dev partition"). All 9,456 P09 episodes are test.

## Rejected: carving pilot units out of test
The first version of this record selected 10 P09 parents from TEST by the pilot's salted hash. They would have been
marked development-exposed and removed from the final cohort. Running a model on those episodes required the T-H09
final-test guard (`runs/freeze.py touches_test`; `harbor/package.py subset_touches_test`) to treat them as
non-test.

That exemption was rejected before it was applied, because it weakens the guard that keeps every test episode away
from models until the final freeze.
- No model was run on any P09 episode.
- The only P09 work was a CPU tokenizer count of public prompts (`reports/pilot_g6/context_preflight_P09.json`; no
  labels, no gold).
- The `partition` override in `runs/pilot.py` and its test were reverted.
- The frozen selection files went to `runs/_plans/pilot_g6/_superseded/p09_carveout_rejected/`.

## Decision
P09 is listed under `excluded` in `pilot_g6.yaml` with its reason, as I01 is. The G6 matrix reports it as an exact
blocker, not an open cell. P09 is first run in the frozen final grid. What is known before then:
- **Protocol.** `tasks build --release` grades every P09 episode's oracle through the real verifier. The scorer's
  `dose_shape` kind is unit-tested, including the sign-flip symmetry over all 81 sequences and the DR-028 constant
  series.
- **Context.** P09 prompts are at most 5,797 tokens (Mistral), well inside every chat budget. The composite's worst
  case is 11,956 of 16,384. Measured on 42 public episodes; no model involved.
- **Unknown until the final grid:**
  - models' completion rates;
  - format compliance on the four per-dose contexts;
  - format compliance on `dose_shape`.

  They are reported from the final run itself. P09 caps are the systems' frozen caps from the other families.

## The shape endpoint (recorded here)
The P09 label summary had counted `DataFrame.shape`. With that fixed, a series shape resolves only when all four
per-dose labels are determinate, and roughly 5% of eligible per-dose labels are:
- 192 of 57,312 series × gene rows resolve: flat 62, monotone_decreasing 95, monotone_increasing 35;
- **none resolves as `nonmonotone`**.

Under the plan's ≥10%-per-class rule, `dose_shape` is `class_deficient`: it is scored and reported with its n, never
a headline. P09 headlines are the per-dose `direction3` queries, which are class-sufficient (G08e test: 623 down /
464 equivalent / 298 up).

2,974 of 9,456 P09 episodes have at least one eligible query. The rest are `protocol_only`. They stay in the grid,
because dropping them would select episodes by label resolution, and the final budget counts them.

## Tests
`tests/unit/test_g3_dose.py`: `shape_distribution`, and gold query order after a JSON meta round trip.
