# DR-038: "+" inside compound names misread as a combination

Date: 2026-12-07. Status: fixed in the task builders before any P03–P09 prediction or release. The v0.1.0 splits
are left frozen and their defect is documented here.

## Defect

A canonical intervention key joins components with "+", for example `crispra:HGNC:10760+crispra:HGNC:30011`. Two
sci-Plex3 compounds have "+" in their own names:

- `(+)-JQ1`
- `ENMD-2076 L-(+)-Tartaric acid`

Each has 4 doses × 3 cell lines, giving 28 conditions out of 18,275 split units. Several modules split keys on a bare
"+", so each of these single compounds was read as a two-part "mixed" combination.

Found while rendering the G6 pilot: 28 P04 and 112 P05 episodes carried `interventions[0].kind = "mixed"` with
target `"None"`. The Episode schema rejects that, so the pending core-b release (job 32043322) would have hard-stopped.
The job was cancelled before it started.

| Module | Effect | Action |
|---|---|---|
| `tasks/measured.py` | P04/P05 episodes invalid (`kind: mixed`). P03 skipped all 28 conditions as "combinations" (silent coverage loss). | Fixed. P03, P04 and P05 rebuilt (jobs 32044432–34). |
| `models/cellgemma_plan.py` | The 28 conditions would be skipped as combinations when planning CellGemma profiles. | Fixed. No existing plan contained them. |
| `baselines/evaluate.py` | Modality typed `mixed` for the 28 conditions. | Fixed. Dev baselines re-run (job 32044431). The earlier job was cancelled. |
| `splits/build.py` (v0.1.0, frozen) | Units typed `mixed` with target `None`, as described below. | Not rebuilt; documented here. |
| `training/select.py` | Adapted-C2S selection typed them `mixed`. | Training already running; documented. |

How the frozen splits treat the 28 units:

- G02 and G03 group both compounds under one pseudo-target `None`. All 28 are TRAIN, so nothing crosses partitions.
- G09c (chemical hold-out) puts them in DEV, while every real chemical condition is TEST. Nothing is in TRAIN, so
  there is no leak. They are reported as a G09c DEV stratum.
- G08i and G08e (dose folds) omit them, which loses coverage only.
- In G01, G04 and G05 they are assigned like any other unit.

There is no train/test leakage: in every profile the 28 units sit on one side of the partition, consistent with that
profile's grouping.

## Fix

`data/interventions.key_parts()` splits a key on "+" only when the next component starts with `<InterventionKind>:`
(or `control:`). `key_modality()` and `is_combination()` build on it. Unit tests are in
`tests/unit/test_g4_intervention_keys.py`.

## Why the splits are not rebuilt

Re-typing these 28 units would change G02, G03, G08 and G09c membership. That would cascade through responsiveness,
panels, labels, the G3 freeze and every task. None of the four defects leaks outcomes. The cost of leaving the splits
frozen is:

- 28 conditions absent from the dose folds;
- 28 chemical conditions in G09c DEV.

Both are stated wherever G08 or G09c results are reported.
