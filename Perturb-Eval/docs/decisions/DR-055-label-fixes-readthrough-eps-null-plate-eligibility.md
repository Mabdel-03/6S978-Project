# DR-055: Label fixes for readthrough masking, the ε_prog null and plate-matched eligibility

Status: **accepted 2026-12-12**. Taken before any G9 prediction was scored or aggregated. The three defects were found
by a code audit (`docs/audits/AUDIT-2026-12-09.md`, findings B1–B3), not from model results. The user asked for the
affected labels to be rebuilt. Amends DR-014 (in implementation only; its decision stands), DR-015 (ε_prog null
procedure), DR-028 (readthrough masking) and DR-037 (the label freeze is re-written under an unchanged policy).

## 1. Context

The audit found three implementation defects that touch frozen labels.

- **B1, readthrough constituents never masked.** `data/build.py` stores `readthrough_constituents` as approved HGNC
  **symbols** (`RPS10|NUDT3`). P03 panel exclusion (`labels.py`), P06 (`contrast.py`) and the P04 target mask
  (`measured.py`) compared them with HGNC **IDs**, so nothing ever matched. DR-028 decided that a readthrough
  target's constituents are part of the target and are never scored as downstream genes; the code did not do this.
  The unit test used IDs in the constructs table and so hid the bug.
- **B2, a degenerate ε_prog null.** `eps_prog_from_null` drew ONE half-split of the control cells and took all 200
  size-matched pseudo-arms from the same calibration half. When arms are about the size of that half (Adamson D05:
  arms 441–574 cells, halves 455–607 cells), the pseudo-arms are near-copies of one split and the 95th percentile is
  close to a single random draw. In 40 alternative split keys the thapsigargin margin ranged 0.006–0.049; the frozen
  value 0.0526 was above all 40. Elsewhere the shared split adds a common component to every pseudo-arm, which the
  null should not contain.
- **B3, plate-matched sources took eligibility from the plate-group control.** For sci-Plex (D06) and Tahoe (D11),
  `effects.py`, `contrast.py` and `combination.py` applied the m0/detection thresholds to the plate-group vehicle
  draws (about 676 cells). DR-014 decision 1 says "the context-pooled vehicle mean is kept for gene eligibility and
  panel selection". P04 and the support exports already used the pooled control, so P03 and P04 applied different
  eligibility to the same arm and gene. 47,543 of 1,001,952 D06 P03 rows lost eligibility this way.

## 2. Decision

Rebuild the affected labels, tasks and releases with the defects fixed. Nothing is excluded instead.

**D1. Readthrough constituents are resolved to HGNC IDs at every consumer.** `hgnc.readthrough_ids(field,
approved)` maps the stored symbols to IDs and raises on a symbol that is not approved. `build_context_labels`,
`build_pair_labels` and `public_p04` take the HGNC approved map and raise if a readthrough row arrives without it,
so the old silent no-op cannot come back. The stored constructs tables are unchanged (symbols remain the provenance
form). P04 gold now masks the constituents (`meta.readthrough_ids`), as `task_cards/P04.md` already claimed.

**D2. The ε_prog null draws an independent half-split per pseudo-arm** (`null_procedure =
per_pseudo_arm_half_split_v2`). For pseudo-arm k: permute the controls with key `__prog_nt_split_{k}__`, take the
first half as calibration and the rest as the reference pool, draw min(arm size, half) calibration cells without
replacement (key `__prog_pseudo_{k}__`), and record |mean program activity − pool mean|. ε_prog is still the 95th
percentile over 200 pseudo-arms, from control cells only.

- The fix applies **uniformly** to every program context (P05, M01, M02), not just Adamson. A per-source procedure
  chosen after seeing which source was degenerate would be a forking path; the shared-split component is wrong
  everywhere, merely small where arms are much smaller than the half.
- The public asset still records the procedure and the calibration and pool sizes. The private labels step still
  re-derives ε_prog and hard-stops unless it equals the public value exactly (DR-015).

**D3. Plate-matched sources take gene eligibility from the context-pooled control, as DR-014 says.**
`effects.base_eligibility` returns the pooled mask when given and **raises** for a plate-group control without
one; unplated controls keep their own rule bit-identically. The Δ̂, the intervals and the label still use the
plate-matched control. P03, P06 and P09 on D06 and D11 now apply the same eligibility as P04.

**D4. Scope of the rebuild.** Everything that reads one of the three code paths is rebuilt; everything else is
left byte-identical and verified so (section 4).

| Step | What | Why |
|---|---|---|
| public P05 program assets | 13 contexts | D2 |
| M01/M02 mechanism programs, labels, tasks | end to end | D2 |
| P03 labels D02, D03 | K=48 panels and labels | D1 |
| P03 labels D06 | panels and labels | D3 |
| P05 labels D02–D06 | program labels | D2 |
| P06 contrast labels, 6 pairs | panels and labels | D1 (D02/D03 pairs), D3 (sci-Plex pairs) |
| P09 dose labels D06 | series labels and shapes | D3 |
| GX-b D11 P09 doses and P06 contrasts | 50 + 49 array tasks | D3 |
| task families P03 (+ metadata_only view), P04, P05, P06, P09, M01, M02 | public and gold | follow the labels |
| releases core-a/b/c/d and dgn | `-r2` | follow the tasks |

Not rebuilt: D04/D05 P03 labels, P07, P08 (no readthrough target and no plate matching; `combination.py` now
routes through `base_eligibility`, which is the identity for unplated controls), I01, I02, P01, P02, S01–S03, M04,
legacy-r2 and reference-r2.

**D5. The label freeze is re-written, not re-decided.** `labels summarize --freeze` is re-run so that
`configs/labels.yaml` records the rebuilt summary. The policy (`conditional_bootstrap_max_t_v1`, sha `3ab092a1…`),
ε = 0.10, the sensitivity margins and the class-sufficiency rule are unchanged. The class-sufficiency verdicts are
re-computed under the same rule and reported in section 4.

**D6. Left unchanged on purpose, with a stated limitation.** The NT-null QA gate (`effects.nt_null_rate`) also uses
one calibration/pool split. It is a pass/fail gate (≤ 5% of pseudo-panels with any directional call), not an input to
any label or margin, so no label changes if it changes. Its pseudo-arms are drawn at the real arm sizes, capped at
the calibration half. How independent the 200 pseudo-panels are therefore depends on the source:

| Source / context | Arms | Median / max arm cells | Calibration half | Max arm / half |
|---|---:|---:|---:|---:|
| D02 K562 GWPS | 9,322 | 181 / 1,963 | 37,664 | 0.05 |
| D06 sci-Plex K562, A549 24 h, MCF7 | 744–749 | 221–466 / 319–832 | 1,886–3,893 | 0.16–0.21 |
| D02 K562 essential, D04 Norman, D03 Jurkat, D03 HepG2 | 232–1,830 | 71–286 / 1,213–2,555 | 2,488–6,006 | 0.34–0.49 |
| D02 RPE1; D06 sci-Plex A549 72 h | 1,604; 181 | 95 / 3,580; 484 / 655 | 5,742; 1,042 | 0.62; 0.63 |
| D05 Adamson (DMSO, Tg, Tm) | 7 each | 457–550 / 486–574 | 455–607 | 0.95–1.07 |

Most pseudo-arms are small against the half. In Adamson they are not: every pseudo-arm there is capped at nearly
the whole calibration half, so its 200 pseudo-panels are close to one draw and its NT-null pass (0 of 200 panels
with a directional call in all three contexts) is weak evidence. This is reported as a limitation of the gate. It
is not fixed here, because the gate feeds no label.

## 3. G9 consequences

The fixes land after G9 generation (run `final-g9-20261209`) and before any scoring.

- **The plan does not change.** Episode IDs are opaque hashes of family, profile, condition, view and shard, and
  cohort selection reads gold provenance and exposure, never labels. `run final-plan` must reproduce every
  `runs/_plans/final_g9/*.json` and `*.ids` file byte-for-byte; a `PlanChanged` is a hard stop.
- **Predictions whose public episode changed are regenerated.** The request ID includes the public episode hash, so
  re-running predict over the unchanged plan serves every unchanged episode from the ledger and generates only the
  changed ones. Packaging recomputes each request ID from the packaged episode, so a stale ledger entry is never
  picked up. P05 episodes carry ε_prog in every query (`equivalence_margin`), so all P05 episodes change, and the
  M01/M02 margins change too. Four P03 episodes change through D1 (re-drawn readthrough panels); none is in the plan.

  | Family | Plan episodes | Public changed (regenerate) | Gold only (rescore) |
  |---|---:|---:|---:|
  | P05 | 420 | 420 | 0 |
  | M01 | 2 | 2 | 0 |
  | M02 | 36 | 36 | 0 |
  | P09 | 480 | 0 | 432 |
  | P03, P04, P06, P03 `metadata_only` | 4,118 | 0 | 0 |

  Regeneration covers every system with a G9 receipt from before the rebuild: Qwen3-8B and Qwen3-1.7B (thinking
  and not), Mistral-7B, Gemma-4-E4B, C2S-410M, C2S-2B, Pythia-410M and the adapted C2S-410M (G02). Each uses the
  same wrapper and selection flags as its original job, restricted to the intersection of its own plan files with
  the changed episodes (`runs/_plans/dr055/regen/`). The adapted legacy model covers P01, P02 and I01 only and is
  untouched.
- **Systems that had not finished generating continue on the rebuilt tasks.** C2S-27B (timed out at 6,000 of 11,021
  requests) and the four CellWhisperer variants (the shared job timed out 6,200 requests into the first) resume
  from their ledgers; CellGemma's G9 predicts and the three composites had not run. None of them saw a pre-rebuild
  prompt that will be scored.
- **Gold-only changes are rescored, not regenerated.**
- **The run freeze is superseded by a recorded refreeze** (DR-054 procedure): the new release merkles and the new
  `configs/labels.yaml` hash are pinned, the old `final_freeze.json` moves to `_superseded/`. The scorer tree is
  unchanged (`3172ebcc…`), so the scorer stays at 1.2.0.
- **B\* comparators stay as frozen.** `runs/final-g9-20261209/primary/comparators.json` was frozen before any
  prediction and cannot be re-frozen. The dev rerun on the rebuilt labels (`runs/_plans/dr055/post/baselines_dev/`)
  picks the same comparator, and its fit is byte-identical: the fit manifests hash training outcomes, not labels.

  | Cell | Best (frozen → rebuilt) | Dev balanced accuracy | Fit manifest |
  |---|---|---|---|
  | P03 G02 | gene_prior → gene_prior | 0.7445 → 0.7441 | `19d02b4c…`, unchanged |
  | P03 G04 | gene_prior → gene_prior | 0.7928 → 0.7930 | `acc4691d…`, unchanged |

  The dev values in `comparators.json` are pre-DR-055 provenance. Test scores of the comparators are computed
  against the rebuilt gold like every other system.

## 4. Verification

Everything below compares the rebuild with a byte copy of the pre-DR-055 labels and tasks
(`derived/_snapshots/pre-dr055/`), by `runs/_plans/dr055/post/` (`diff_labels.json`, `g9_impact.json`,
`final_plan.receipt.json`, `headline_eligibility.json`, `baselines_dev/`).

**Unit tests.** 607 passed, 1 skipped, including `test_dr055_label_fixes.py`.

**Unaffected outputs are byte-identical.** P03 labels for D03 HepG2 and Jurkat; the three D02/D03 P06 contrast pairs;
all 17,978 P04 public episodes; M01/M02 primary labels (Tg 18 down / 3 unresolved, Tm 17 / 4).

**B1 (D1).** Every changed P03 row is on a readthrough condition:

| Context | Conditions changed | Rows changed | Label changes at ε = 0.10 |
|---|---:|---:|---|
| D02 K562 essential | 1 | 94 | 1 up → unresolved (train) |
| D02 K562 GWPS | 3 | 141 | none |
| D02 RPE1 | 1 | 47 | 1 unresolved → equivalent_mean (train) |

The audit's two constituent rows (K562 GWPS test: NME1 under NME1-NME2 in G01, RPS10 under RPS10-NUDT3 in G04) are
gone, and no constituent remains in any P03 or P06 panel. The other changed conditions changed because removing the
constituents from the candidate pool shifts the stratified panel draw. P06 had no constituent in any panel before
the fix either (the audit's count of one P06 row was wrong). P04 gold changed in 14 of the 15 readthrough episodes;
CCDC169-SOHLH2 is unchanged because its constituents were not in its gold sets.

**B2 (D2).** ε_prog changed in all 13 program contexts (two sci-Plex contexts by less than 10⁻⁵); the P05 card lists
old and new values. The M01/M02 margins moved from 0.0526 to 0.0350 (thapsigargin) and from 0.0110 to 0.0336
(tunicamycin), both inside the audit's 40-key ranges; M01/M02 primary labels did not change, only their ×0.5 and ×2
sensitivity counts (`task_cards/M01_M02.md`). Program labels move with the margin: where ε fell, `equivalent_mean` calls became `unresolved`
(Adamson Tg: 100 of 700); where it rose, the reverse. The private step re-derived every ε_prog and matched the public
value exactly.

**B3 (D3).** On D06 P03, 47,543 of 1,001,952 rows became eligible (train 27,653, dev 5,050, test 14,840), exactly the
audit's count. Most became `unresolved` (42,827), 4,617 `equivalent_mean`, 99 directional. Because the max-t
family now holds more readouts, the critical value rises and 592 previously determinate rows became `unresolved`
(435 of them `equivalent_mean`). The same pattern holds for P09 D06 (10,954 newly eligible rows; 78 series shapes
`unresolved` → `flat`, 2 other shape changes) and the three sci-Plex P06 pairs (26,090 newly eligible contrast
rows at the 0.15 margin).

On Tahoe (D11, GX-b), B3 moves more rows. In train and dev, P09 D11 goes from 1,413,209 to 1,576,512 rows and from
375,698 to 439,544 determinate ones. Across all partitions, `flat` series go from 17,348 to 49,252 and `unresolved`
from 789,657 to 757,505. P06 D11 goes from 230,949 to 263,040 rows. GX-b class sufficiency keeps its verdicts
(`derived/gx/class_sufficiency.json` `1c93d7a9…`, previous copy in `_superseded/`):

| Cell | Up / down / equivalent, % (before → after) | Verdict |
|---|---|---|
| P09 D11 | 18.9 / 15.1 / 65.9 → 16.2 / 12.8 / 70.9 | sufficient |
| P06 D11, ε_C 0.15 | 2.2 / 3.1 / 94.7 → 1.9 / 2.7 / 95.4 | class_deficient |
| P06 D11, ε_C 0.10 | 13.0 / 17.1 / 70.0 → 11.7 / 15.5 / 72.9 | sufficient (sensitivity) |

The other GX-b cells (D08, D09) are unchanged. The GX-b receipt was rewritten over the rebuilt labels
(`derived/gx/gxb_receipt.json` `94892ba3…`, was `5e789bdd…`; jobs 32787001 and 32795354).

**Label gates and freeze (D5).** Parity and the NT null pass. Class sufficiency at the primary margin is unchanged
(D06 sufficient; D02–D05 not). `configs/labels.yaml` changes only `summary_sha256` (`011e3881…` → `d2458a61…`); a
second `summarize` run reproduced the summary byte for byte.

**G9 plan and headline cells.** `run final-plan` reproduced the plan (exit 0). The DR-053 headline set is unchanged:
P03 D02, P03 D03, P06 D02, P07 D04 and P09 D11, with the same class-balanced cells (P03 D06, P09 D06, P09 D11). Only
plate-matched cells moved; none crossed a threshold:

| Cell | Binding class k_eff (before → after) | Headline |
|---|---|---|
| P03 D06 | down 25.5 → 25.5 | no |
| P06 D06 | equivalent_mean 1.0 → 2.0 | no |
| P06 D11 | down 29.4 → 29.1 | no |
| P09 D06 | (balanced) | no |
| P09 D11 | (balanced) | yes, unchanged |

The canonical report (`reports/headline/headline_eligibility.json`, previous copy in `_superseded/`) was rewritten after the
last GX-b D11 contrast task finished. Its P06 D11 cell has 263,040 rows (230,949 before; B3) and the same binding
class and k_eff as the table; every other cell matches the check run.

**Releases.** Five `-r2` releases were written (merkles: core-a `7183296c…`, core-b `bedeebb3…`, core-c `dbaa845f…`,
core-d `f22e7c13…`, dgn `75b09f1e…`). Against the old releases, P07, P08, I02 and S01–S03 are byte-identical; P04,
P06 and P09 differ only in gold (and P04 in its index); P05, M01, M02 and P03 differ in public and gold. The host
oracle scores every episode objective 1.0 or protocol-only. The scorable-episode counts moved as the labels predict:
P03 69,240 → 69,390, P06 47,698 → 48,172, P09 2,974 → 3,108 (B3), P05 90,650 → 86,157 (more unresolved programs
where ε fell). The manifests record `code_version` `a3ac48d` (git HEAD); the DR-055 code was uncommitted in that
tree, so the commit that lands this record is the code of record for the `-r2` releases.

**Refreeze.** The old freeze failed only on `labels.yaml`. It moved to
`configs/runs/_superseded/final_freeze.pre-dr055.json`, and `run freeze` recorded the same 20 systems and 4
exclusions with identical identities, the same scorer (`3172ebcc…`) and text protocol, `labels.yaml` as the only
changed config, and the five `-r2` releases in place of the old ones (`final_freeze.json` sha256 `ec1d99b0…`).
`run freeze --check` is clean. G9 packaging renders from the `-r2` releases.

## 5. Consequences

- `task_cards/P04.md`, `P03.md` and `M01_M02.md` describe the masked constituents and the per-arm null.
- The audit report marks B1–B3 fixed by this record.
- Unit tests: `tests/unit/test_dr055_label_fixes.py` (readthrough resolution and raising, P03 panel exclusion,
  pooled eligibility for plate groups, bit-identity for unplated controls, contrast arms, and a null that stays
  stable when arms fill half the controls); `test_g4_p04.py` now uses symbols, as the real constructs tables do.
