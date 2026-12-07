# qwen3 — Qwen3-1.7B and Qwen3-8B, thinking and non-thinking (frozen native text QA)

Systems: `qwen3_1p7b_think`, `qwen3_1p7b_nothink`, `qwen3_8b_think`, `qwen3_8b_nothink`
(`configs/models/systems.yaml`: class `qwen`, regime `frozen_native`, engine `vllm`, `required: true`). Spec §11.1–§11.3.
The composites `cellgemma_plus_qwen3_8b*` reuse the `qwen3_8b_think` serving block unchanged (see
`cellgemma_plus_qwen3_8b.md`). Mistral-7B-Instruct-v0.2 and Gemma-4-E4B-it use the same text protocol (their own
cards).

Code:
- `models/prompting.py`: the shared text protocol (renderer, answer contract, strict parser). Its sha256 is the
  text-protocol hash, `93bc0a11…` (protocol 3, DR-042; set readouts get the universe listing). Protocol 2
  (`4e9af634…`, DR-034) is superseded.
- `services/openai_engine.py` (`ChatEngine`): one `/v1/chat/completions` call per episode.
- `models/manifest.py` (`system_config`, `serve_spec`), `cli.py run predict`, `slurm/pe_predict.sbatch`.
- `analysis/lenient_parse.py`: the registered lenient-parse sensitivity (DR-032). It is never the primary score.

## Release and lock

| System | Checkpoint @ revision | Lock (`files_digest`) | Current system-config hash |
|---|---|---|---|
| `qwen3_1p7b_think` | `Qwen/Qwen3-1.7B` @`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `locks/models/qwen3_1p7b_think.json` (`03455ab5…`) | `8438a55f…` (DR-034) |
| `qwen3_1p7b_nothink` | same | `locks/models/qwen3_1p7b_nothink.json` (`03455ab5…`) | `5effcc97…` (DR-035) |
| `qwen3_8b_think` | `Qwen/Qwen3-8B` @`b968826d9c46dd6066d109eabc6255188de91218` | `locks/models/qwen3_8b_think.json` (`1ce445e6…`) | `2aceec95…` (DR-034) |
| `qwen3_8b_nothink` | same | `locks/models/qwen3_8b_nothink.json` (`1ce445e6…`) | `2c724dc5…` (DR-035) |

- The locks pin config, generation config, tokenizer files and every safetensors shard by sha256 (9 files for 1.7B,
  12 for 8B). `run predict` refuses a served snapshot that differs from the lock (served == declared, exit 3).
- Both configurations of a size share one snapshot. They differ only in their `serving.yaml` block: thinking flag,
  sampling and cap.
- `config.json` declares `max_position_embeddings` 40,960. The served context is 32,768, Qwen3's native length
  (model card: "32,768 natively"). No YaRN or rope scaling is applied.
- Licence: the model cards state `apache-2.0`. The locks record `license: null`, because the README is not part of
  the locked snapshot.
- Upstream training data: the model cards name no training datasets and state no knowledge cutoff. Checkpoint
  exposure is recorded in `exposure_matrix.csv` (spec §23.1), not here.

## Serving

- vLLM 0.21.0 in env `pe-vllm` (torch 2.11.0, transformers 5.23.0; `locks/env/pe-vllm.resolved.txt`).
- `vllm_defaults`: bf16, `gpu_memory_utilization` 0.88, `--seed 0`, prefix caching, and `--generation-config vllm`, so
  the checkpoint's `generation_config.json` never overrides the declared sampling. The server listens on loopback
  with a bearer key.
- `run predict` refuses to run unless `VLLM_USE_FLASHINFER_SAMPLER=0` and `VLLM_USE_DEEP_GEMM=0` are exported.
- No server-side reasoning parser is enabled. If a server ever returns `reasoning_content`, the engine folds it
  back into `<think>…</think>` before parsing.

| Config | Chat template kwargs | Sampling | `max_new_tokens` | Context |
|---|---|---|---|---|
| `*_think` | `enable_thinking: true` | T 0.6, top-p 0.95, top-k 20, min-p 0 | 16,384 (DR-033; was 8,192) | 32,768 |
| `*_nothink` | `enable_thinking: false` | T 0.7, top-p 0.8, top-k 20, min-p 0 | 8,192 (DR-035; was 2,048) | 32,768 |

- Sampling is the model card's recommendation for each mode ("For thinking mode, use Temperature=0.6, TopP=0.95,
  TopK=20, and MinP=0"; "For non-thinking mode, we suggest using Temperature=0.7, TopP=0.8, TopK=20, and MinP=0").
  The optional `presence_penalty` is not used.
- `max_tokens` = min(declared cap, the request's `budget.max_generated_tokens`).
- The request seed is derived from the episode and the draw, never from batch position. Sampled decoding on a
  batching server is still not bit-reproducible, so the engine declares `deterministic = False`. Live audits (2 %
  of requests) compare distributions, not bytes.

## Native path (what the model sees)

One episode is one conversation with two messages:
1. **System** (native role): `SYSTEM_PROMPT` in `models/prompting.py`, verbatim: "You are an expert in molecular and
   cellular biology answering structured questions about measured perturbation experiments or explicitly specified
   synthetic systems. Use only the information given and your own knowledge. When you are uncertain, express it
   through the probabilities. After any reasoning, output exactly one JSON object in the required format and nothing
   after it."
2. **User**: these sections, in this order, separated by blank lines:
   - the episode question;
   - `Context:` (species, cell line/type, state, donor, protocol, time), plus any named extra contexts;
   - `Interventions:`, one line each: `<id>: <kind> of SYMBOL (HGNC:…)`, with dose and unit, context and value
     where present;
   - `Evidence:`, the non-annotation evidence items. Gene-annotation evidence is inlined as symbols, and is listed
     as citable items only where the contract allows claims;
   - `Baseline measurements:` and `Supplied measured support:`, only if the episode carries those public assets;
   - tool blocks (composite systems only);
   - `Queries (query_id | readout | condition | kind | options):`, one line per query;
   - the answer contract (below).

The template is applied by vLLM from the locked tokenizer with `add_generation_prompt` and the declared
`enable_thinking`.

**Inputs per view.** The view is a property of the public episode; the adapter renders whatever the episode carries.

| View (families) | Numeric biological input in the prompt |
|---|---|
| `metadata_only` (P01, P02) | None: cell line, perturbation and readout gene as text (the legacy prompt). |
| `baseline_profile` (P01, P02, M01, M02) | For each **queried** gene: matched-control mean log1p(counts per 10,000) and % of control cells detected, or "not measured". For program readouts: up to 60 members per queried program (top by control expression). |
| `no_baseline_input` (M04, S01–S03) | None. Synthetic systems and reference items are fully specified in the question and evidence. |
| I02 views (`full`, `evidence_only`, `name_only`, `background_removed`, `members_masked`, `corrupted`, `conflicting_metadata`) | The view's signature evidence, rendered verbatim (I02 task card). |
| `support` regime | For each queried gene: measured treated − matched-control change with s.e.; for programs, the exact activity change and member changes. |

- Numeric context is rendered for queried genes only, never for the whole profile. A chat model therefore never sees
  a transcriptome-wide input, unlike CellWhisperer (Z), CellGemma (top-1,000 `Source:`) and C2S (1,000-gene
  sentence).
- The renderer reads only the public episode and allowlisted public assets (`PublicAssets`). Labels, gold and
  private outcomes never reach the prompt.

## Answer contract and readout

The contract asks for one JSON object `{"answers": [...]}` after any reasoning. Examples are shown for the first
two queries, then for the first query of every answer key the episode still needs (DR-034).

| Query kind | Answer key | Mapping |
|---|---|---|
| closed classes / candidates | `probabilities` over exactly the listed options | label = argmax (scorer); no separate label is requested |
| direction queries | optional `predicted_effect` next to `probabilities` | kept as stated |
| `synthetic_value` | `value` | → `predicted_effect` |
| `numeric_delta` (P04) | `genes`: ≤ 200 `{gene, delta}` | → `delta_profile` (`mean_log1p_tp10k_delta`, matched control) + `ranked_genes` by \|delta\|. An unlisted eligible gene is scored as exactly 0, and the prompt says so (DR-028). |
| `signed_rank` (P04) | `ranked`: `{gene, sign}` | → `ranked_genes` |
| `free_explanation` | `summary` (a `label` field is accepted and recorded as `aliased`) | judge-scored text |
| top level, where allowed | `claims` (≤ `max_claims` typed claims), `rationale` (≤ word cap) | each claim validated against `Claim`; a list over the cap is dropped whole |

Gene names in P04 lists are mapped to HGNC IDs through the frozen HGNC table. Unmapped names are dropped and counted,
never guessed. Under protocol 3 the P04 prompt lists the 1,000 highest-expressed universe genes by approved symbol
in control-mean bins, and asks for symbols or HGNC IDs (DR-042). Protocol-3 config hashes: `qwen3_1p7b_think`
`7b1f90fb…`, `qwen3_1p7b_nothink` `cef17f33…`, `qwen3_8b_think` `b6cd9466…`, `qwen3_8b_nothink` `ad97ffe5…`.

**Strict parsing** (`prompting.parse`; DR-025):
- The parser reads the text after the last `</think>` and removes code fences. It takes the last JSON object that has
  an `answers` key, rejecting duplicate keys and non-finite literals. An unterminated `<think>` means no answer was
  produced.
- Class answers:
  - Keys must be a subset of the options. An unknown key drops the answer (`probability_keys_mismatch`).
  - Omitted options get zero mass and are recorded (`zero_filled`).
  - Negative or non-finite values drop the answer.
  - A sum within max(0.02, 0.005 × K) of 1 for K options is renormalized and recorded. Any other sum drops the
    answer.
- A query answered twice voids both copies.
- Request-level outcomes:
  - no parsable object → `invalid_output` / `unparseable_json`;
  - zero valid answers → `invalid_output` / `no_valid_answers`;
  - `finish_reason == "length"` → `length_limit` / `max_new_tokens`, with the raw text kept;
  - a server context rejection → `length_limit` / `context_overflow`;
  - transport or 5xx errors → infrastructure error, with no reward.
- Usage records prompt and completion tokens from the server, and reasoning tokens counted with `/tokenize` on the
  thinking span.

**Sensitivity, never primary (DR-032, `pe-lenient-parse-1`).** Host-side, from ledgered raw text, applied only to
`invalid_output/unparseable_json`. It makes two repairs: it drops a stray `"` glued to a number, and it takes the
complete `answers` object that ends last when stray closers follow it. The repaired JSON goes through the same strict
parser.

## Fitted components

None. Probabilities are self-reported. They are never mixed with fitted or candidate-likelihood probabilities
(T-M10).

## Supported and unsupported interfaces

- Engine capabilities: P01–P10, I01, I02, M01, M02, M04, S01–S03 (`TEXT_FAMILIES`). Every view is rendered,
  including `metadata_only`, and no `unsupported_interface` is declared. The G6 pilot had 0 unsupported requests.
- `configs/tasks.yaml` class `qwen`: P01–P03 supported, P04 exploratory (no native transcriptome simulator), P05–P09
  supported, I/M supported, S supported.
- Families built so far (release log in `docs/GATES.md`): P01, P02, I01, I02, M01, M02, M04, S01–S03. P03–P09 are
  not yet built.

## Parity and smoke (G5)

- **No engine parity is declared for chat systems.** `configs/models/parity.yaml` has no chat block, and
  `docs/GATES.md` has no G5 row for these four required systems. The only engine check is the served == declared
  identity check: the lock, the serving block and the vLLM env.
- Smoke runs:
  - `$PE/runs/smoke-g5-20261207` (`qwen3_1p7b_nothink`);
  - `$PE/runs/smoke-g5-claims-20261207` (jobs 32013854 `qwen3_1p7b_nothink` and 32013855 `qwen3_8b_think`; 42
    episodes over P01, P02, I01, I02, M01, M02, M04, S01–S03). This smoke is the evidence for DR-025.

## G6 dev pilot

The pilot made 956 requests per configuration on dev over P01, P02, I02, M01, M02, M04 and S01–S03: draw 0, plus
draws 1–2 on 144 episodes. Sources: `$PE/runs/pilot-g6-20261207`, `$PE/runs/pilot-g6-think16k-20261207` and
`$PE/reports/pilot_g6/`.

| Config (cap, text protocol) | Predict summary (job) | ok | invalid_output | length_limit | Status |
|---|---|---|---|---|---|
| `qwen3_8b_think` (16,384, p2) | think16k / 32032885 | 929 | 26 (`unparseable_json`) | 1 | current config `2aceec95…` |
| `qwen3_1p7b_think` (16,384, p2) | think16k / 32032887 | 811 | 143 (`no_valid_answers` 95, `unparseable_json` 48) | 2 | current config `8438a55f…` |
| `qwen3_8b_think` (8,192, p1) | pilot-g6 / 32020209 | 917 | 29 | 10 | superseded (DR-033/034), unscored |
| `qwen3_1p7b_think` (8,192, p1) | pilot-g6 / 32020262 | 775 | 176 | 5 | superseded, unscored |
| `qwen3_8b_nothink` (2,048, p2) | `_superseded/nothink_cap_v1` / 32035312 | 913 | 43 (`unparseable_json`) | 0 | superseded (DR-035), unscored |
| `qwen3_1p7b_nothink` (2,048, p2) | `_superseded/nothink_cap_v1` / 32035314 | 569 | 384 (`no_valid_answers` 254, `unparseable_json` 130) | 3 | superseded (DR-035), unscored |

The current-config non-thinking pilots (8,192 cap; DR-035 re-runs) are **not yet on disk**. They will appear as
`$PE/runs/pilot-g6-20261207/predict/qwen3_*_nothink.<job>.json` and `$PE/reports/pilot_g6/qwen3_*_nothink/`.

Selected draw-0 cells, strict parsing. "mc" is the mean correct per eligible query and "bal" is balanced accuracy.
The 8B no-think column is the superseded 2,048-cap run (`reports/pilot_g6/qwen3_8b_nothink_cap2048/`).

| Family / view | `qwen3_8b_think` | `qwen3_1p7b_think` | `qwen3_8b_nothink` (2,048 cap) |
|---|---|---|---|
| P01 `baseline_profile` (1,715 queries, gold de 267) | mc 0.160, bal 0.498; predicted de 1,701 / not_de 14 | mc 0.429, bal 0.499; de 1,032 / not_de 683 | mc 0.680, bal 0.583; not_de 1,191 / de 499 |
| P01 `metadata_only` | mc 0.297, bal 0.524 | mc 0.279, bal 0.503 | mc 0.661, bal 0.503 |
| P02 `baseline_profile` (356, gold up 167) | mc 0.449, bal 0.475; up 314 / down 21 | mc 0.517, bal 0.529 | mc 0.360, bal 0.341; 94 queries failed |
| I02 `full` / `evidence_only` (primary), 20 each | 0.85 / 0.25 | 0.00 / 0.00 | 0.60 / 0.10 |
| M02 (104) | 0.827 | 0.635 | 0.481 |
| M04 (200) | 0.390 | 0.210 | 0.305 |
| S01 / S02 / S03 | 0.952 / 1.000 / 0.886 | 0.539 / 0.904 / 0.325 | 0.226 / 0.624 / 0.281 |

Observed failure modes (dev, pilot):
- **Verdict collapse on P01.** Balanced accuracy is about 0.5 in every configuration and view. `qwen3_8b_think`
  answers `de` for 99 % of queries at a 16 % de base rate. Read an "at chance" P01 result as collapse, not as
  measured discrimination.
- **Direction bias on P02.** `qwen3_8b_think` answers `up` for 314 of 356 queries.
- **I02 depends on identity.** Accuracy is high when the gene is named (`full`, `name_only`) and near zero when it is
  hidden. This measures name knowledge (the I02 card's prefix shortcut), not signature reading.
- **Format failures.**
  - `qwen3_1p7b_think`: most failures are structural JSON errors. DR-032 recovers 28 of 176 at the 8,192 cap.
  - `qwen3_1p7b_nothink`: 40 % of requests are `invalid_output` (superseded cap).
  - `qwen3_8b_nothink`: a quote glued to a number on P02. The DR-032 sensitivity recovered all 46 such failures in
    the protocol-1 run.
- **Truncation.** At 8,192, 8B thinking cut off 9 of 47 S03 outputs mid-reasoning. This led to the 16,384 cap
  (DR-033); 1 request still truncates.
- **Cost.** From `$PE/reports/pilot_g6/budget/budget.partial.md`, projected on the test grid (H100, pilot rate):
  `qwen3_8b_think` 25.6 GPU-h, `qwen3_1p7b_think` 13.9 GPU-h, `qwen3_8b_nothink` 5.6 GPU-h (the last at the old
  cap).

## Modifications from upstream (and why)

- **Caps.** The thinking cap is 16,384, below the card's recommended 32,768-token output, which would need rope
  scaling beyond the native context (DR-033). The non-thinking cap is 8,192, shared by every non-thinking chat
  system (DR-035). Both were frozen once on dev completion rates only.
- **Answer contract and parser.** These are benchmark-defined (DR-025, DR-034), with a strict primary parser and a
  registered lenient sensitivity (DR-032).
- **Generation config.** The server ignores the checkpoint's `generation_config.json` (`--generation-config vllm`)
  and receives the declared sampling per request. The values equal the vendor recommendation.
- **Superseded configurations.** Protocol-1 and earlier-cap outputs are kept as evidence and never scored. Their
  config hashes differ, so their request IDs can never be replayed under a current config.
