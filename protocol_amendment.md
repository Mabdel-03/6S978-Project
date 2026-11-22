# User-approved protocol amendment

Received 2026-11-11. Supersedes Phase 4 step 2 and Phase 5 step 1 in task.md.

## Phase 4, step 2

Apply and evaluate on dev only. Keep an edit only if minority-label accuracy and
the intact-minus-shuffled gap both rise on dev.

Regression guard: build a guard set of all queries outside the 165 subset whose
genome is not in the held-out genome list. It may run up to 5 times per attempt,
separate from the 50-pass budget, exposing aggregate accuracy only. Discard an
edit if guard accuracy falls by more than 0.01. Never run held-out queries or the
full 1,449 in this phase.

## Phase 5, step 1

Freeze one candidate per attempt. Then run held-out and the full 1,449 once per
candidate. A candidate whose full-dataset accuracy falls by more than 0.01 is
reported as failing the gate. Do not revise or replace any candidate afterward.

Implementation consequence: freeze all attempted candidates before inspecting
any edited-model held-out result. Cache individual final predictions so a
held-out row need not be decoded twice when reporting both held-out and all-data
metrics under the same condition. Control conditions remain separate runs.

No amendment permits edits to Evo2, training edited neural weights, accuracy
search over weight values, or blending label-fitted edits with the main results.
