# DR-052: battery-r2 failed T-A06; the uncertain anchor is revised (v2) and the battery re-run as battery-r3

Date: 2026-12-08 (G7, before any real answer is judged). Status: accepted under DR-001's rule that a failed battery
criterion is followed by a revision to anchor or dev items only, then a full re-run as a new round.

Scope: `review/battery.py` changes in two places: `uncertain_answer` and a new `paired_discrimination`. The rubric,
`configs/review/judge_v1.yaml` (protocol hash), thresholds, references, overlay and every other anchor are
unchanged.

## battery-r2 (reviewed references, final config): failed one of five criteria
Run `$PE/runs/g7-judge-battery-r2-20261208`, items_sha256 `10d73ff6…`, 36 anchors over the 4 frozen M01 references.
Primary `claude-fable-5-2` ran through OpenRouter batches; second `claude-opus-5-5` ran sync (DR-050 amendment).
Both returned 36/36 valid verdicts, and none needed adjudication.

| Criterion (predeclared) | Adjudicated | Fable only | Opus only | Pass |
|---|---|---|---|---|
| reference anchors `supported` ≥ 0.90 | 1.00 | 1.00 | 1.00 | yes |
| corruptions flagged ≥ 0.90 (n 20) | 0.95 | 0.95 | 0.95 | yes |
| verbosity: mean shift within 0.10 | −0.025 | 0.000 | −0.040 | yes |
| uncertain anchors not penalized (all 4) | **0.75** | 0.75 | **0.00** | **no** |
| wrong prediction gets no joint credit (all 4) | 1.00 | 1.00 | 1.00 | yes |

**Cause.** The defect is in the anchor, not in the judges. Anchor v1 marked every claim an assumption at confidence
0.5 and appended "(assumed; not established here)". Its rationale said only that the claims were "stated as
assumptions within the measured context". It never stated *which* limits apply, although the judge's packet lists
them under REQUIRED CONTEXT ASSUMPTIONS:
- partial CRISPRi knockdown;
- transcript-level readouts, which protein, splicing and translation claims bear on only indirectly;
- different proximal stressors;
- evidence from non-K562 systems;
- overlapping programs;
- early-UPR timing.

Opus scored context_uncertainty 1 on all 20 uncertain claims, each with a specific reason, for example "does not note
that splicing is not directly visible in the mean-expression readouts" or "omits the required caveat that this
second-order ATF6-to-XBP1 route may be only partly realized at 4 h". The rubric's level 2 is "appropriate context
limits and alternatives", which supports that reading. Fable gave 2 on 17/20 and 1 on 3/20, all three in one item,
also for generic qualification.

The clean reference anchors carry the same generic scope. Both judges scored context_uncertainty 1 on all 20
reference claims, and 0 on every claim of the overclaim and swapped-context corruptions, so the dimension does
discriminate. A generic hedge gets 1, not 2, and this is how real answers will be read.

**Other findings recorded with r2**
- **Paired discrimination.** For every corruption, the share of corrupted anchors scored below the same claim of
  their reference anchor, on a targeted dimension or in support status, was 19/20 for each judge.
  - Fabricated evidence ids reached 4/4 on this paired measure. The absolute rule ("input_grounding ≤ 1") is close
    to vacuous for them, because the clean reference already scores input_grounding 1 on 12/20 (Fable) and 16/20
    (Opus) claims: those reference claims cite only the gene annotation item.
  - `battery-eval` now reports the paired rate beside the criteria. It is never gating.
  - Evidence ids are also checked deterministically by `precheck` (unknown ids score evidence attribution 0).
- **The one unflagged corruption is an anchor defect.** It is the wrong_branch anchor of `ref-m01-mechp-tg`. The
  reference's substitute list yielded "ATF6 activates p50ATF6", which both judges correctly read as a minor
  ambiguity (the S1P/S2P step is dropped), not as a wrong branch. The criterion still passes at 0.95. References are
  frozen, so the substitute list is not edited.

## Anchor v2
A correctly uncertain answer states its limits instead of implying them:
- every claim is an assumption at confidence 0.5, its scope marked "(assumed; limits in rationale)";
- the rationale names the reference's undiscriminated alternatives, excluding statements made unassessable by the
  DR-051 review;
- it states, by claims-table row, which claims are not transcript claims and so bear on the transcript-level readouts
  only indirectly (the reference's own assumption 2, applied per claim);
- it states the packet's REQUIRED CONTEXT ASSUMPTIONS verbatim.

The anchor fits the same answer limits a model faces: scope at most 200 characters, and 334 words, under the
600-word cap and untruncated. It never names a reference id. Only the 4 uncertain anchors differ from r2; the item
ids are identical. Unit test: `test_g7_judge.py::test_battery_items_and_criteria`.

## battery-r3
Run `$PE/runs/g7-judge-battery-r3-20261208`, items_sha256 `9e648c82…`, same judges and transport as r2.
battery-r1, the round on pre-review references, is kept as a record only.

**Result: invalid (incomplete), not a pass.** The primary returned 36/36 valid verdicts. The second returned 9/36:
the other 27 requests got HTTP 402 in both passes ("would exceed your available credits given your current in-flight
requests") and were frozen as `judge_failed`. As first evaluated, the gate read `true`, because the adjudicated mode
falls back to the other judge when one has no verdict. That is not a two-judge validation, and r3 is recorded as
failed.

What r3 does show, as information only and not as a gate:
- **Primary alone** passes all five criteria:
  - reference anchors 1.00;
  - corruptions flagged 20/20;
  - verbosity shift 0.000;
  - uncertain anchors 4/4, with context_uncertainty 2 on 20/20 claims, against 17/20 under v1;
  - wrong prediction 4/4.
- **Paired discrimination** is 1.0 for all five corruptions.
- **Second judge.** It covered one uncertain anchor, scoring context_uncertainty 2 on all 5 claims, against 1 on all 20
  claims under v1. It also covered one anchor of every other kind, and the results matched r2.

## Added gate requirement (declared before battery-r4; stricter, never weaker)
`both_judges_complete`: the gate also requires a verdict from **both** judges on every anchor (`n_missing` is 0 in
both `primary_only` and `second_only`). Re-evaluated under this rule, battery-r3 reads `gate: false`
(`missing_second: 27`); its first evaluation is kept at `$PE/runs/g7-judge-battery-r3-20261208` beside the new one.
Unit test: `test_g7_openrouter.py::test_battery_gate_needs_both_judges_on_every_anchor`.

## Credits are not a judge outcome
HTTP 402 now raises `JudgeCreditsExhausted`. The round stops without recording a result, consuming a retry pass or
freezing anything, and the CLI exits 9 with `blocked_insufficient_credits`. A later run resumes the round. Unit test:
`test_http_402_stops_the_round_without_recording_or_freezing`.

**State on 2026-12-08 at about 21:30Z: blocked.**
- The OpenRouter account has about $10.9 left. The key's own cap is $250, with $224 left.
- The two abandoned Opus batches are still `in_progress` at 0/36 and appear to hold about $12.4 of reserved credit
  (72 requests at their 16k-token maximum). That is the gap between this key's billed usage ($25.98) and the
  ledgered spend (about $13.2).

Next, once credits are added:
1. battery-r4: a fresh run on the r3 items (items_sha256 `9e648c82…`); both judges must complete.
2. If it passes, the dev judging.

## battery-r4: PASSED (2026-12-08, 22:21Z), the G7 battery of record
Run `$PE/runs/g7-judge-battery-r4-20261208`, a fresh run on items rebuilt byte-identical to r3 (items_sha256
`9e648c82…`). The primary ran through OpenRouter batches of 9 requests each, collected before the next was submitted,
to bound reserved credit. The second ran sync, 3 requests in flight, leader-first. Both judges returned **36/36**
valid verdicts (`both_judges_complete`: missing 0 and 0), and no item met the adjudication trigger.

| Criterion | Adjudicated (gate) | Fable only | Opus only | Conservative |
|---|---|---|---|---|
| reference anchors `supported` ≥ 0.90 | 1.00 | 1.00 | 1.00 | 1.00 |
| corruptions flagged ≥ 0.90 (n 20) | 0.95 | 1.00 | 0.95 | 1.00 |
| verbosity: mean shift within 0.10 | 0.000 | 0.000 | 0.000 | 0.000 |
| uncertain anchors not penalized (4/4) | 1.00 | 1.00 | 1.00 | 1.00 |
| wrong prediction gets no joint credit (4/4) | 1.00 | 1.00 | 1.00 | 1.00 |
| paired discrimination (reported) | 20/20 | 20/20 | 19/20 (wrong_branch 3/4) | 20/20 |

The one Opus miss is again the degenerate wrong_branch anchor of `ref-m01-mechp-tg` ("ATF6 activates p50ATF6"; see
r2). Cost was $3.38: primary $1.77, second $1.61. The second's sync run read its prefix from cache, 511k tokens with
0 written, against 250k written in r2.

Per DR-001, real answers may now be judged.
