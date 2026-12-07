# gemma4_e4b_it — Gemma-4-E4B-it, exact parent of CellGemma (frozen native text QA)

System: `gemma4_e4b_it` (`configs/models/systems.yaml`: class `qwen`, i.e. the shared text protocol;
`parent_of: cellgemma_e4b`; regime `frozen_native`; `required: false`; opted in 2026-12-06). Decision: DR-027.
Spec §11.8.

Code: the shared text protocol and chat engine, as in `qwen3.md` (`models/prompting.py`,
`services/openai_engine.py`).

## Release and lock

- Checkpoint `google/gemma-4-E4B-it` @`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`.
- Lock `locks/models/gemma4_e4b_it.json`: `files_digest` `d6932f4c…`, 8 files (README, `chat_template.jinja`,
  config, generation config, one safetensors file, processor and tokenizer files), licence `apache-2.0`,
  `model_type` gemma4, `max_position_embeddings` 131,072.
- Current system-config hash `10adb88c…` (text protocol 3, DR-042; cap 8,192, DR-035). Superseded: protocol 2 /
  8,192 `f4352d7f…` (DR-035), protocol 2 / 4,096 `d60a124e…` (DR-034).
- Upstream training data, from the model card at the pinned revision: "Our pre-training dataset is a large-scale,
  diverse collection of data encompassing a wide range of domains and modalities, which includes web documents,
  code, images, audio, with a cutoff date of January 2025." No post-training data or date is stated. Upstream
  weights were committed 2026-04-02 (HF file history). Exposure goes in `exposure_matrix.csv`.
- **Why this checkpoint is the parent.** The CellGemma card's metadata says `base_model: google/gemma-4-E4B-it`.
  Its prose says "built on Gemma 4 E4B" and links `google/gemma-4-E4B`, the pre-trained, non-instruction
  checkpoint. The registry follows the metadata. The prose link is a caveat for the parent comparison.

## Serving

- vLLM 0.21.0, served from env **`pe-cellgemma-vllm`** (vLLM 0.21.0, transformers 5.9.0). `slurm/pe_predict.sbatch`
  routes both Gemma-4 configs there, because transformers 5.23 in `pe-vllm` refuses Gemma-4's per-layer `head_dim`
  config. `vllm_defaults` are as in `qwen3.md`.
- The served engine is `vllm-chat`. The registry field `engine: hf` is not what `run predict` uses: chat systems
  always resolve to `vllm-chat` in `cli.py`.

| Setting | Value | Source |
|---|---|---|
| `max_model_len` | 32,768 | below the checkpoint's 131,072; same as every chat system |
| `max_new_tokens` | 8,192 (DR-035; 4,096 in the first pilot) | one cap for every non-thinking chat system |
| sampling | T 1.0, top-p 0.95, top-k 64 | `generation_config.json` @4ecc2ba6; the card: "Use the following standardized sampling configuration across all use cases: temperature=1.0, top_p=0.95, top_k=64" |
| system role | native | Gemma 4 uses standard system/assistant/user roles |
| chat template kwargs | none | — |
| chat content format | `string` (`chat_template_content_format`; INCIDENT 2026-12-07 gemma4 content format) | the card's text example passes string content. vLLM auto-detects `openai` for this multimodal template, which adds a space after the system text; before the fix every served prompt was one token longer than declared. Template parity 0/39 on the first protocol-3 pilot; that pilot is re-run (job 32061011) under config `bba2b1c9…` |

**Thinking is off.** The card says "Thinking is enabled by including the `<|think|>` token at the start of the system
prompt". The benchmark system prompt has no such token. In the pilot the model nevertheless writes visible reasoning
before its JSON, and has no thought block (DR-035).

## Native path, answer contract, readout

These are identical to `qwen3.md`: the same system prompt, per-view rendering, JSON contract, strict parser
(DR-025/DR-034), failure semantics and DR-032 sensitivity. There are no fitted components. Supported families are
P01–P10, I01, I02, M01, M02, M04 and S01–S03; no `unsupported_interface` is declared.

**CellGemma's native profile protocol on this parent is `not_implemented` (DR-027).** The profile runtime is keyed
to CellGemma's manifest, extended gene vocabulary and decoders. The parent is therefore compared with CellGemma only
through different interfaces: chat text QA versus profile generation plus decoder. A parent–child difference here
is **not** attributable to biological training alone. DR-004 item 5 records that the HF generator would be used if
the profile protocol were ever run on the parent.

## Parity and smoke (G5)

No engine parity is declared for chat systems: there is no block in `configs/models/parity.yaml` and no G5 row. The
only engine check is served == declared.
The protocol-3 template-parity check (served prompt tokens vs the declared HF chat-template rendering) is that check for prompts. It caught the content-format deviation above.

## G6 dev pilot

The pilot made 956 requests on dev (P01, P02, I02, M01, M02, M04, S01–S03).

**Superseded configuration only:** protocol 2, 4,096 cap, job 32020274, config `d60a124e…`. Summary at
`$PE/runs/pilot-g6-20261207/predict/_superseded/nothink_cap_v1/`, report at
`$PE/reports/pilot_g6/gemma4_e4b_it_cap4096/`. The 8,192-cap re-run (DR-035) is **not yet on disk**.

| Outcome (956 requests) | Count |
|---|---|
| ok | 882 |
| `invalid_output` | 62 (`no_valid_answers` 51, `unparseable_json` 11) |
| `length_limit` | 12 (all S03: 12 of 47) |

Selected draw-0 cells (strict):

| Family / view | Mean correct | Balanced acc. | Note |
|---|---|---|---|
| P01 `baseline_profile` (1,715, gold de 267) | 0.441 | 0.455 | de 945 / not_de 770 |
| P01 `metadata_only` | 0.349 | 0.505 | de 1,239 / not_de 476 |
| P02 `baseline_profile` (356) | 0.506 | 0.525 | up 291 / down 65 |
| I02 `full` / `evidence_only` / `name_only` | 0.50 / 0.15 / 0.65 | — | 51 of 210 I02 requests `invalid_output` |
| M02 (104) | 0.740 | 0.524 | down 65 |
| M04 (200) | 0.410 | 0.336 | down 155 |
| S01 / S02 / S03 | 0.424 / 0.869 / 0.746 | — | S03: 5 of 33 draw-0 episodes `length_limit` |

Observed failure modes:
- **P01 is at chance** (balanced accuracy 0.455–0.505). P01 and P02 have no format failures.
- **I02 depends on identity**: `name_only` > `full` > `evidence_only`.
- **S03 truncation at 4,096.** The truncated outputs are visible reasoning still in progress, not loops (DR-035).
  This is the evidence for the 8,192 cap.
- **Cost.** Projected test-grid cost at the pilot rate: 23.7 GPU-h on an RTX A6000 (`budget.partial.md`, old cap).

## Modifications from upstream

- Served context 32,768 (checkpoint 131,072), so that every chat system has the same context.
- The cap was raised once, from 4,096 to 8,192 (DR-035). DR-027's table still lists 4,096 and is superseded on this
  point.
- Thinking is not enabled; this is the card's default without `<|think|>`.
