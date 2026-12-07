# DR-019 — M01/M02 use two single-role split profiles; their direction3 endpoints are class-deficient

Date: 2026-12-07 · Status: accepted · Code: `tasks/mechanism.py`, `configs/mechanism.yaml` · Card:
`docs/task_cards/M01_M02.md`

## Context
1. **Overlap in the first draft.**
   - M01's first draft had two variants per stressor: supply the singles and hide the pairs, or supply the pairs and
     hide the singles. M02 asked follow-ups about single arms.
   - So within one release, an arm's measured Δ would have been public support in one episode and a hidden target in
     another. Through M01's support, single-arm follow-ups in M02 were public as well.
   - That breaks the benchmark's support rule: a support arm must be TRAIN in its profile.
2. **Class collapse after the build.** At the primary margin, every determinate direction3 label of the mechanism
   tasks is `down` (M01 41/41, M02 188/188). Near-zero effects stay `unresolved`, because the control-only eps_prog
   (Tg 0.053, Tm 0.011) is narrower than the interval half-widths (about 0.03–0.05).

## Decision
- **Two profiles, one role per arm.**
  - MECH-S makes the singles TRAIN (public support); the pairs and the triple are hidden.
  - MECH-P makes the pairs TRAIN; the singles and the triple are hidden.
  - M01 runs in both profiles. M02 draws candidates only from its profile's hidden arms; in MECH-S the
    discriminating arms for H_a vs H_b are pair_ac and pair_bc, in MECH-P they are single_a and single_b.
  - `audit_profiles`, the on-disk support re-audit and the query-vs-hidden check are hard stops.
- **No post-hoc redesign.** The margin (1× eps_prog), arms, readouts, panels and hypotheses were frozen before
  outcomes were read.
  - The class collapse was seen in a build check that printed dev **and test** labels, so nothing is changed in
    response.
  - The spec's class-sufficiency rule applies instead: the direction3 endpoints are `class_deficient` and are
    reported against a constant-`down` baseline.
  - The predeclared 0.5× and 2× margins are sensitivity strata.
  - The headline endpoints are M02 selection (design logic, balanced 36/36) and the M01 judge-scored claims with the
    T-A07 joint success.
- **Scientific note, recorded and not used to redesign.**
  - The single-requirement hypotheses H_X are often falsified by the data. Cross-branch knockdowns lower other
    branches' programs; for example, PERK knockdown lowers ATF6-chaperone activity under both stressors.
  - A model that answers follow-ups by the stated hypotheses will therefore be wrong on those arms. This is intended:
    the follow-up asks for the measurement, not the hypothesis.

## Consequences
- M01/M02 contribute few independent units: 2 stressors, and Adamson is development-exposed (DR-007).
  - Every mechanism table reports Wilson intervals and the exposure stratum.
  - No mechanism result is claimed as clean OOD.
- A future design version (`pe-mech-v2`) could choose a margin or endpoint that is not class-deficient. It must be
  chosen on dev only, and test must be re-split or newly acquired (e.g. D09 titration arms).
