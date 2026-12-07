# gemma2_parents — Gemma-2 2B and 27B, exact parents of C2S-Scale (blocked: licence)

Systems: `gemma2_2b` (`parent_of: c2s_scale_2b`) and `gemma2_27b` (`parent_of: c2s_scale_27b`)
(`configs/models/systems.yaml`: class `base_lm`, regime `frozen_native`, engine `vllm`, `required: false`,
`gated: true`). Decision: DR-027. Spec §11.8.

## Status: `blocked_license`, not run

The registry entry for both ids reads: "blocked_license: gated HF repo; token has not accepted the Gemma terms
(checked 2026-12-06); no click-through on the user's behalf".

| Item | `gemma2_2b` | `gemma2_27b` |
|---|---|---|
| Checkpoint | `google/gemma-2-2b` | `google/gemma-2-27b` |
| Pinned revision | `UNRESOLVED` | `UNRESOLVED` |
| Lock file | none (`locks/models/` has no Gemma-2 lock) | none |
| Serving block | none in `configs/models/serving.yaml` | none |
| Model card | not readable: the repo is gated, and an unauthenticated request returns "Access to model google/gemma-2-2b is restricted" | not read |
| Parity, smoke, pilot | not applicable; not run | not applicable; not run |

The C2S-Scale model cards name these repos as `base_model` (`c2s_scale.md`).

## Intended protocol, once unblocked (DR-027)

DR-027's table lists "—" under *Runs* for these parents: no protocol is declared yet. By the rule DR-027 applies to
the other parents ("each parent therefore runs the protocol of its child"), the natural mapping is the following.
It is **not declared** and must be written into `serving.yaml` (and a DR) before any run.

| Aspect | Natural mapping (not declared) | Open question |
|---|---|---|
| Native input | the C2S tutorial-10 profile protocol of `c2s_scale_*` (`c2s_original_410m.md`) | control-sentence length: Gemma-2 has 8,192 positions, the same as the child, so 1,000 genes would fit without the Pythia-style reduction |
| Decoding | greedy, as the child | — |
| Readout | rank model → Δ̂ → `ProfileEngine` maps, uncalibrated | — |
| Supported | P01–P09 profile kinds, `baseline_profile` views | — |
| Unsupported | I, M and S families; `metadata_only` | `tasks.yaml` class `base_lm` lists S as `exploratory` |
| GPU | 27B would need the child's H200 class (DR-023) | — |

## What unblocking requires (DR-027)

"Releasing the Gemma-2 block needs the user to accept the Gemma terms on the HF account whose token is configured.
Nothing else changes: `models fetch` and `models resolve` then lock the pinned revision." Until then, every result
table lists both ids as `blocked_license`, never as zeros.

## Fitted components, modifications, limitations

- **Fitted components**: none. A calibrator would follow the child's train-only path.
- **Modifications**: none, because nothing has run.
- **Exposure**: not assessed. The model card and its data statement could not be read under the gate. DR-027 says
  of all parents: "a parent's exposure is its own pretraining corpus (`exposure_possible` for public literature)".
- **Limitation**: with both parents blocked, the C2S-Scale child–parent comparison cannot be made, and any statement
  that C2S-Scale's biological training helps is unsupported by a parent control.
