# DR-039: Registry metadata errata, recorded but not edited in v0.1.0

Date: 2026-12-07. Status: accepted. Found by the adapter-card audit of all 24 registered systems.

## Context

Several descriptive registry fields disagree with what the code actually does or with the cited cards. These fields
change no output: routing, prompts and capability come from the engines and from `serving.yaml`.

The registry entry of a system does, however, enter its `system_config_sha256`, and that hash enters every request
ID. Editing an entry mid-pilot would turn every existing ledger record of that system into a served ≠ declared
mismatch, which is a hard stop. The same goes for the source-hash-frozen modules until the pilot and calibration runs
are packaged.

## Errata

| Where | Says | Actually |
|---|---|---|
| `systems.yaml` `gemma4_e4b_it` | `engine: hf` | Text QA runs on `vllm-chat`, like every chat system (DR-027). |
| `systems.yaml` `cellgemma_e4b` | `engine: hf_then_vllm_after_parity` | Production is HF (`generation_engine: hf_batch`), because vLLM parity failed (DR-004). |
| `systems.yaml` `mistral_7b_instruct_v0p2`, `gemma4_e4b_it` | `class: qwen` | The class is used only as "chat text-QA" (capability row, budget). They are not Qwen models. |
| `tasks.yaml` `capabilities` | The spec §11.2 matrix, e.g. `c2s_scale` S `supported`, `c2s_original` I/M `exploratory`, `cellwhisperer` I/M `supported`, `base_lm` S `exploratory` | What a system actually answers is whatever its engine returns. C2S engines answer profile families only and return `unsupported_interface` elsewhere. CellWhisperer answered only M02 among I/M in the pilot. Pythia is profile-only. |
| `locks/models/*.json` for Qwen3 and the three C2S checkpoints | `license: null` | The cards state apache-2.0 (Qwen3) and cc-by-4.0 (C2S). |
| `models/c2s.py` docstring | Rank model fit "on the control profile's own top genes" | `fit_rank_model` fits all positive genes. |
| `models/cellgemma.py` docstring | "a gene's first place kept" | Reconstruction keeps repeats (DR-016). |
| CellGemma card vs lock | Card prose links `google/gemma-4-E4B` and states a 16K context | Card metadata says `base_model: google/gemma-4-E4B-it`; the lock's config gives `max_position_embeddings` 131,072. Prompts are built for 16K. |
| `systems.yaml` `baselines:` (added 2026-12-07, found by the baseline-episodes build) | `train_gene_prior, context_mean_shift, knn_transfer, additive_singles, perturbqa_within_gene_prior, control_expression_only` | The code and the primary registry use `gene_prior, mean_shift, knn, additive, control_expression` (`baselines/models.BASELINES`); the PerturbQA within-gene prior is the legacy `gene_prior` of `baselines/legacy.py`. Reports use the code names. |

## Decision

1. **v0.1.0 leaves these fields and docstrings as they are.** They are listed here and in the adapter cards.
2. **Every report uses realized capability.** A family × system cell is `declared_unsupported` exactly when the engine
   returned `unsupported_interface` (packaging classification, §13.6). It is never taken from `tasks.yaml`. The
   §11.2 matrix is reported as the spec's intended capability, beside the realized one.
3. Licences in reports come from the cards above, not from the lock field.
4. The fixes ship as one registry and docstring correction after the v0.1.0 results are frozen. That is a new
   config-hash generation, recorded with its own release.
