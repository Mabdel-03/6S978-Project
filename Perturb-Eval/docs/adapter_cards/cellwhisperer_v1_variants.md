# cellwhisperer_v1_variants — addendum: variant identities and the G6 pilot for the CellWhisperer family

**This is an addendum, not a separate card.** The card of record for all four ids is
[`cellwhisperer_v1.md`](cellwhisperer_v1.md): `cellwhisperer_v1`, `cellwhisperer_v1_noz`, `cellwhisperer_v1_loglik`
and `cellwhisperer_v1_loglik_noz`. That card holds the release and lock, native path, protocol 3, tracks, the T-M03
proof, unsupported interfaces, serving, parity and the protocol-2/3 smokes. Nothing here overrides it. This file adds:
- the per-variant registry and identity table;
- the G6 dev pilot for all four ids, which `cellwhisperer_v1.md` predates;
- what each variant contrast isolates.

## Variant registry and identity

All four share one locked snapshot (`ckpt` sha256 `f152d591…`, chat archive `8c7215e7…`, files_digest `b333cf8f…`),
one worker (`serving.yaml` `cw_worker`, `pe-cw-worker-1`), protocol `pe-cw-protocol-3` (DR-020) and parity status
`failed_primary_near_tie`.

| System | Track | `drop_embedding` | Ablation label | Engine (pilot) | System-config hash (pilot) | `required` |
|---|---|---|---|---|---|---|
| `cellwhisperer_v1` | `generate` | false | — | `cw-generate` | `c7dea48d…` | true |
| `cellwhisperer_v1_noz` | `generate` | true | `embedding_dropped` | `cw-generate-noz` | `17147308…` | false |
| `cellwhisperer_v1_loglik` | `loglik` | false | — | `cw-loglik` | `c57d686a…` | false |
| `cellwhisperer_v1_loglik_noz` | `loglik` | true | `embedding_dropped` | `cw-loglik-noz` | `1c5f3380…` | false |

- `generate`: one conversation per query, pre-filled `qNN:`, greedy, 1,024-token cap, strict label parser.
- `loglik`: teacher-forced per-option mean log-likelihood, softmax over the options, no generated tokens,
  `deterministic = True`.
- `noz`: no Z is computed or sent and there is no `<image>` placeholder. It is checked per conversation by the
  projector-call counter (0 calls).
- Fitted components: none, for any variant. The loglik softmax has no temperature or calibrator.

## Interfaces in practice (G6 pilot, identical for all four)

The same 802 of 956 requests were `unsupported_interface`, so the Z and no-Z populations are identical by
construction:

| Family | Unsupported | Reason (engine detail) |
|---|---|---|
| P01 | 82 (all `metadata_only`) | "no control profile in this view (CellWhisperer needs a transcriptome)" |
| P02 | 40 (all `metadata_only`) | same |
| I02 | 210 | "no control profile in this view …" (these episodes carry no control transcriptome) |
| M01 | 4 | "claims are required; CellWhisperer answers queries only" |
| M04 | 304 | "no control profile in this view …" |
| S01 / S02 / S03 | 52 / 63 / 47 | "no control profile in this view …" |

Answered families: P01 and P02 `baseline_profile`, and **M02** (32 requests: `direction3` and `class_choice`
queries).

## G6 dev pilot (`pilot-g6-20261207`, 956 requests each, draws 0 to 2, infrastructure errors 0)

- Summaries: `$PE/runs/pilot-g6-20261207/predict/<system>.<job>.json`.
- Jobs: 32033309 (`cellwhisperer_v1`, `_noz` and `_loglik` from one worker) and 32033321 (`_loglik_noz`).

| System | ok | `invalid_output` (`no_valid_answers`) | Generated / prompt tokens | Generation wall (s) | Live audit (selected = compared) |
|---|---|---|---|---|---|
| `cellwhisperer_v1` | 4 | 150 (P01 79, P02 39, M02 32) | 135,701 / 780,572 | 835.3 | 18 (`invalid_output` 6, unsupported 12) |
| `cellwhisperer_v1_noz` | 121 | 33 (M02 29, P02 3, P01 1) | 58,288 / 750,402 | 452.0 | 13 (ok 2, unsupported 11) |
| `cellwhisperer_v1_loglik` | 154 | 0 | 0 / 1,711,966 | 277.5 | 22 (ok 3, unsupported 19) |
| `cellwhisperer_v1_loglik_noz` | 154 | 0 | 0 / 1,649,906 | 265.9 | 17, all matched (ok 1, unsupported 16; report "17/17") |

### Generate track: format collapse with Z

- **`cellwhisperer_v1` (Z).** Of 3,109 asked queries, 4 were answered and 3,105 were dropped as
  `label_not_in_options` (parse report `$PE/runs/pilot-g6-20261207/parse/cellwhisperer_v1.32033309.jsonl`).
  - The model writes a sentence restating the query, with the label in parentheses, e.g. "<GENE> (HGNC:…) is
    differentially expressed relative to non-targeting control cells (de) in the HepG2 cell line.". It does not
    write the bare label after `qNN:`.
  - The strict parser (DR-020) does not extract labels from prose, so the request is `invalid_output`.
  - This matches the protocol-3 smoke in `cellwhisperer_v1.md` (Z: 0 of 1,041 answered).
- **`cellwhisperer_v1_noz` (no Z).** 1,863 queries were dropped as `label_not_in_options`. The answered labels in
  the ledger (all draws) are:
  - `binary_de`: `not_de` 1,058, `de` 1;
  - `binary_direction`: `down` 120 (no `up`);
  - `class_choice`: `arm1` 3.

  This is verdict collapse to one class per kind.
- **Scored cells (gold): not yet measured** for `cellwhisperer_v1` and `_noz`. There is no
  `$PE/reports/pilot_g6/cellwhisperer_v1*/` report for them yet. With 4 answered requests, the Z generate track has
  no scoreable P01 cell.

### Log-likelihood track: one-class collapse, with Z only moving P02

Argmax tallies over every answered query in the ledger (all draws):

| Kind | `_loglik` (Z) | `_loglik_noz` (no Z) |
|---|---|---|
| `binary_de` (2,381) | `not_de` 2,381 | `not_de` 2,381 |
| `binary_direction` (502) | `down` 279 / `up` 223 | `down` 501 / `up` 1 |
| `direction3` (102) | `equivalent_mean` 102 | `equivalent_mean` 102 |
| `class_choice` (32) | `not_identifiable_from_candidates` 32 | `not_identifiable_from_candidates` 32 |
| mean P(de) | 0.140 | 0.118 |

Scored draw-0 cells, `cellwhisperer_v1_loglik_noz` only (`$PE/reports/pilot_g6/cellwhisperer_v1_loglik_noz/pilot_report.md`):

| Family | Queries | Mean correct [95% CI] | Balanced acc. | Predicted | Gold |
|---|---|---|---|---|---|
| P01 | 1,715 | 0.844 [0.817, 0.869] | 0.500 | `not_de` 1,715 | `de` 267 / `not_de` 1,448 |
| P02 | 356 | 0.528 [0.430, 0.628] | 0.497 | `down` 355 / `up` 1 | `down` 189 / `up` 167 |
| M02 | 104 | 0.125 [0.099, 0.149] | 0.200 | `equivalent_mean` 76 / `not_identifiable` 28 | `down` 76, `not_identifiable` 13, `arm1`–`arm3` 15; **no `equivalent_mean`** |

- `cellwhisperer_v1_loglik` (Z) scored cells are **not yet measured**. The report will appear at
  `$PE/reports/pilot_g6/cellwhisperer_v1_loglik/`.
- From the tallies alone: Z changes nothing on `binary_de`, `direction3` or `class_choice`, and changes the P02
  `binary_direction` argmax from 501/1 to 279/223. Whether that improves accuracy is not yet measured.
- P01 mean correct 0.844 is the majority-class rate (1,448 / 1,715). Balanced accuracy 0.5 is the informative
  number.

## What each contrast isolates

| Contrast | Same | Differs | Reading |
|---|---|---|---|
| `v1` − `v1_noz` | weights, template, text, track | Z (8 projector tokens) | the transcriptome's effect on generated answers (T-M03) |
| `v1_loglik` − `v1_loglik_noz` | weights, prompt text, options | Z | the transcriptome's effect on option scores, free of format failure |
| `v1` − `v1_loglik` | weights, Z, prompt | answer extraction (generate versus teacher-forced) | format compliance versus latent preference |
| `v1_noz` − `mistral_7b_instruct_v0p2` | no Z | weights (LLaVA fine-tune versus base) **and** protocol (CellWhisperer per-query versus shared text) | not a pure training effect (`mistral_7b_instruct_v0p2.md`) |

## Known limitations (from the pilot)

- With Z, the generate track almost never yields a parseable label: 4 of 154 requests were answered. Any claim
  about CellWhisperer's generated answers rests on a near-empty cohort.
- Both loglik variants collapse to one class on `binary_de`, `direction3` and `class_choice`. On M02 they predict
  `equivalent_mean`, a class absent from the draw-0 gold.
- Only the P02 direction score responds to Z.
- Parity status `failed_primary_near_tie` (DR-020) is carried by every record and summary of all four variants.
