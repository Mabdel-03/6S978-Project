# DR-027 — Exact-parent systems: what each parent is run on, and what blocks the rest

Status: accepted (2026-12-07) · Registry `configs/models/systems.yaml` (`parent_of`) · Serving
`configs/models/serving.yaml` · Locks `locks/models/<system>.json`

## Context
The user opted into exact-parent backbones (plan "Optional systems") as a control for biological training. A
difference between a biological model and its parent under the same protocol is attributable to the biological
training (and its data exposure), not to the backbone. Each parent therefore runs the protocol of its child, plus the
shared text QA where the parent is an instruction model.

## Decision
| Parent | Child | Runs | Status |
|---|---|---|---|
| `mistral_7b_instruct_v0p2` @63a8b081 | `cellwhisperer_v1` (its LLM) | shared text protocol (chat, greedy, 2,048 new tokens, system text merged into the first user turn) | declared |
| `gemma4_e4b_it` @4ecc2ba6 | `cellgemma_e4b` | shared text protocol (vendor sampling T 1.0 / p 0.95 / k 64, 4,096 new tokens) | declared. CellGemma's native protocol on the parent is **not implemented**: the profile runtime is keyed to CellGemma's manifest and its decoders, so it is recorded as `not_implemented` and never run silently |
| `pythia_410m` @9879c9b5 | `c2s_original_410m` | the C2S tutorial-10 profile protocol (same template, greedy decoding, rank-model readout) with a **200-gene** control sentence | declared |
| `gemma2_2b`, `gemma2_27b` | `c2s_scale_2b`, `c2s_scale_27b` | — | `blocked_license`: gated HF repositories; the token has not accepted the Gemma terms; no click-through on the user's behalf |

**Why 200 genes for Pythia.** Pythia-410M has 2,048 positions, and C2S-410M was extended to 8,192. A 1,000-gene
control sentence plus the 4 × N + 32 generation budget cannot fit 2,048 tokens.

Measured with the locked Pythia tokenizer over all 65 control assets of `public_assets/v0.1.0`:
- At **200 genes** the worst case is a 732-token prompt plus an 832-token budget, which is 1,564 of 2,048.
- At 250 genes the worst case is 1,935, leaving 113 tokens for long perturbation phrases such as compound names
  and doses.

200 is the conservative choice. The parent therefore sees a shorter control
sentence than its child (1,000 genes). The child–parent difference is confounded by input length and is reported with
that caveat, never as a pure training effect.

## Consequences
- Parent rows go in the `frozen_native` table beside their child, labeled `exact_parent_of: <child>`, never pooled.
- Exposure: a parent's exposure is its own pretraining corpus (`exposure_possible` for public literature); none of the
  measured benchmark sources are `exposure_confirmed` for any parent.
- Releasing the Gemma-2 block needs the user to accept the Gemma terms on the HF account whose token is configured.
  Nothing else changes: `models fetch` and `models resolve` then lock the pinned revision.

## Amendment (2026-12-07): caps superseded by DR-035
The 2,048 (Mistral) and 4,096 (Gemma-4) new-token caps in the table above were the pilot caps of
`pilot-g6-20261207`. DR-035 raised both to 8,192 after the pilot showed answers cut off before the JSON closed.
`configs/models/serving.yaml` holds the frozen values. The table is kept as written for provenance.
