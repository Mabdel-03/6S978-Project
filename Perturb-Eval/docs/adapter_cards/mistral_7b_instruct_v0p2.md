# mistral_7b_instruct_v0p2 — Mistral-7B-Instruct-v0.2, exact parent of CellWhisperer's chat model (frozen native text QA)

System: `mistral_7b_instruct_v0p2` (`configs/models/systems.yaml`: class `qwen`, i.e. the shared text protocol;
`parent_of: cellwhisperer_v1`; regime `frozen_native`; engine `vllm`; `required: false`; opted in 2026-12-06).
Decision: DR-027 (exact parents). Spec §11.8 ("optional exact-parent controls").

Code: the shared text protocol and chat engine, exactly as in `qwen3.md` (`models/prompting.py`,
`services/openai_engine.py`). Only the serving block differs.

## Release and lock

- Checkpoint `mistralai/Mistral-7B-Instruct-v0.2` @`63a8b081895390a26e140280378bc85ec8bce07a`.
- Lock `locks/models/mistral_7b_instruct_v0p2.json`: `files_digest` `5b889e7c…`, 12 files (README, configs,
  tokenizer, three safetensors shards), licence `apache-2.0`, `model_type` mistral, `max_position_embeddings`
  32,768.
- These are the same base weights as CellWhisperer's chat model: the `cellwhisperer_v1` lock names
  `chat_base: mistralai/Mistral-7B-Instruct-v0.2@63a8b081…`, and CellWhisperer's released chat archive is a
  LLaVA fine-tune of it.
- Current system-config hash `79b7ff33…` (text protocol 3, DR-042; cap 8,192, DR-035). Superseded: protocol 2 /
  8,192 `7a7fbb84…` (DR-035), protocol 2 / 2,048 `8916b8ce…` (DR-034).
- Upstream training data: the model card says only "an instruct fine-tuned version of the Mistral-7B-v0.2". It
  names no datasets and states no cutoff. Upstream weights were committed 2023-12-11/12 (HF file history at the
  pinned revision). Exposure goes in `exposure_matrix.csv`.

## Serving

- vLLM 0.21.0 in `pe-vllm`, with the same `vllm_defaults` as `qwen3.md` (bf16, seed 0, prefix caching,
  `--generation-config vllm`).

| Setting | Value | Source |
|---|---|---|
| `max_model_len` | 32,768 | checkpoint config |
| `max_new_tokens` | 8,192 (DR-035; 2,048 in the first pilot) | one cap for every non-thinking chat system |
| sampling | `temperature: 0.0` (greedy) | "no vendor sampling in generation_config.json; transformers default (greedy)" |
| system role | `merge_into_first_user` | the v0.2 chat template rejects a system role |
| chat template kwargs | none | — |

- The system text is prepended to the first user turn with a blank line between them. The template then wraps it as
  `[INST] … [/INST]`.
- There is no thinking mode. The engine still declares `deterministic = False`, because the server batches requests.

## Native path, answer contract, readout

These are identical to `qwen3.md`:
- the same `SYSTEM_PROMPT` text (merged into the user turn);
- the same per-view rendering (`metadata_only`, `baseline_profile`, `no_baseline_input`, I02 views, support);
- the same JSON answer contract and strict per-query parser (DR-025, DR-034);
- the same `length_limit` and infrastructure semantics;
- the same DR-032 lenient sensitivity.

There are no fitted components. Supported families are P01–P10, I01, I02, M01, M02, M04 and S01–S03; no
`unsupported_interface` is declared.

## What the parent comparison does and does not isolate

DR-027 runs this parent on the **shared text protocol**, not on CellWhisperer's protocol:
- CellWhisperer uses LLaVA `mistral_instruct`, one query per conversation, a pre-filled `qNN:`, an 8-token Z, a
  2,048-token prompt limit and a 1,024-token cap (`cellwhisperer_v1.md`).
- So `cellwhisperer_v1*` versus this system differs in weights (the LLaVA fine-tune) **and** in protocol. The
  difference is not a pure training effect.
- The closest same-weights ablation is `cellwhisperer_v1_noz` (CellWhisperer's fine-tuned chat weights, no Z); see
  `cellwhisperer_v1_variants.md`.

## Parity and smoke (G5)

No engine parity is declared for chat systems: there is no block in `configs/models/parity.yaml` and no G5 row. The
only engine check is served == declared (lock, serving block, env).

## G6 dev pilot

The pilot made 956 requests on dev (P01, P02, I02, M01, M02, M04, S01–S03).

**Superseded configuration only:** text protocol 2, 2,048-token cap, job 32020273, config `8916b8ce…`. Summary at
`$PE/runs/pilot-g6-20261207/predict/_superseded/nothink_cap_v1/`, report at
`$PE/reports/pilot_g6/mistral_7b_instruct_v0p2/`. The current-config re-run at 8,192 (DR-035) is **not yet on
disk**. It will appear under the same predict directory and `reports/pilot_g6/`.

| Outcome (956 requests) | Count |
|---|---|
| ok | 776 |
| `invalid_output` | 172 (`no_valid_answers` 116, `unparseable_json` 56) |
| `length_limit` | 8 (M01 4/4, I02 3/210, M04 1/304) |

Selected draw-0 cells (strict):

| Family / view | Mean correct | Balanced acc. | Predicted classes |
|---|---|---|---|
| P01 `baseline_profile` (1,715 queries, gold de 267) | 0.259 | 0.517 | de 1,447 / not_de 232; 36 failed |
| P01 `metadata_only` | 0.154 | 0.494 | de 1,712; 3 failed |
| P02 `baseline_profile` (356) | 0.514 | 0.537 | up 312 / down 43 |
| I02 `full` / `evidence_only` | 0.55 / 0.05 | — | I02 had 97 of 210 requests `invalid_output` |
| M02 (104) | 0.154 | 0.245 | 28 failed |
| M04 (200) | 0.290 | 0.322 | up 119 |
| S01 / S02 / S03 | 0.168 / 0.468 / 0.202 | — | many failed queries (51 / 58 / 46) |

Observed failure modes:
- **Verdict collapse.** On P01 the model answers `de` almost always, including 1,712 of 1,715 queries without
  baseline. On P02 it answers `up`.
- **High invalid-output rate on I02.**
- **M01 truncation.** All four M01 outputs truncated at the 2,048 cap inside a well-formed answer object (rationale
  section), not in a loop. This is the evidence for DR-035.

## Modifications from upstream

- The system prompt is merged into the first user turn, because the template has no system role.
- Greedy decoding: there is no vendor sampling recommendation and the transformers default is greedy.
- The cap was raised once, from 2,048 to 8,192 (DR-035). DR-027's table still lists 2,048 and is superseded on this
  point.
