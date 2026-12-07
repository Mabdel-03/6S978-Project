# cellgemma_plus_qwen3_8b — Qwen3-8B (thinking) with CellGemma's cached prediction as a tool block (composite system)

Systems:

| System | Tool mode | Role |
|---|---|---|
| `cellgemma_plus_qwen3_8b` | `real` | the composite |
| `cellgemma_plus_qwen3_8b_shuffledtool` | `shuffled` | ablation: gene identity destroyed |
| `cellgemma_plus_qwen3_8b_withheldtool` | `withheld` | ablation: no CellGemma information |

All three are class `composite`, regime `composite_system`, engine `composite`, `required: false`, with components
`[cellgemma_e4b, qwen3_8b_think]` (`configs/models/systems.yaml`). Spec §3.3, §11.2 ("a helper Qwen explaining
CellGemma outputs is a separately registered composite"). Decision: DR-026, with caps from DR-033 and the protocol
from DR-034.

Code:
- `models/composite.py`: `ToolBlockBuilder`, `TOOL_HEADER`, `decoder_index` and `tool_config_record`.
- `services/composite_engine.py` (`CompositeEngine`): `ChatEngine` plus one tool section.
- The `tool_blocks` hook in `models/prompting.render`.
- `cli.py run predict --tool-run-id`.

## Components, release and identity

- **Chat component**: exactly `qwen3_8b_think`. That means `Qwen/Qwen3-8B` @`b968826d…`, its lock, vLLM server,
  sampling (T 0.6, top-p 0.95, top-k 20, min-p 0), cap (16,384, DR-033), context (32,768), system prompt, answer
  contract and strict parser (see `qwen3.md`).
- **Tool component**: `cellgemma_e4b` @`6212145e…`. Its generations are **read, never sampled**: decoders,
  pseudocell, prompt, sampling and reconstruction are exactly as in `cellgemma_e4b.md`.
- **Model manifest**: the pair of component manifests. Serving verifies both. The chat snapshot must be the one
  served, and the tool decoders are read from the locked CellGemma snapshot.
- **System config**: hashes the tool record (tool version `pe-composite-tool-1`, mode, `top_k`, `top_k_profile`,
  `draw_map`), both components' full system configs, and the sources of the composite module, the composite engine
  and the chat engine.
  - Any change to Qwen's serving or to CellGemma's config changes the composite hash.
  - Recorded hash for `cellgemma_plus_qwen3_8b`: `4b92ab0a…` (DR-034). The two ablation hashes are not recorded in
    any DR.
  - DR-034 predates the DR-004 switch of the tool's engine to `hf-cellgemma`, which is part of the tool's config. A
    hash recorded before that switch may therefore not be current. The live value is in each predict summary.
- `serving.yaml composite_systems`: `chat: qwen3_8b_think`, `tool: cellgemma_e4b`, `top_k: 25`,
  `top_k_profile: 50`, `draw_map: same_draw`.

## Tool source (cache-only)

- `run predict --tool-run-id RUN` names a **finished** `cellgemma_e4b` run. The first composite predict in a run
  writes `runs/<run>/composite/<system>.tool_source.json`. A later predict that names another source is a hard stop
  (exit 3), so two CellGemma sources can never meet in one composite ledger.
- The cache keys are identical to CellGemma's own: decoder, control asset, exact native prompt, sampling, budget and
  engine. The composite therefore sees the same generation CellGemma's own answers came from.
- `same_draw`: composite draw d reads CellGemma draw d.
- A profile the episode needs but the cache lacks raises `EngineUnavailable`. That is an infrastructure error with
  no reward, never a prompt silently built without the tool.
- The live audit regenerates only the Qwen completion. The tool block always comes from the ledgered CellGemma
  generation.

## Native input mapping (what the chat model sees)

The prompt is the `qwen3_8b_think` prompt for the same episode (system prompt, context, interventions, evidence,
baseline and support sections per view; see `qwen3.md`). One extra **"Tool outputs"** section goes after the
measured inputs and before the queries:

1. **Header**, verbatim (`TOOL_HEADER`): "Tool outputs. CellGemma-E4B, a single-cell perturbation model, was run on
   the public inputs of this task (the perturbation and the matched-control expression profile). For each condition
   it reports its PREDICTED change in expression versus matched control, on its own log1p expression scale, which is
   not the scale of the query margins. These are model predictions, not measurements, and they may be wrong."
2. **Per condition** the queries reference (single conditions and every contrast member, in query order):

   | Mode | Content |
   |---|---|
   | `real` | (a) the top 25 predicted increases and the top 25 predicted decreases of Δ̂ over CellGemma's decoder genes, or top 50 when the episode has P04 vector queries, which matches precision@50. Each gene is shown as its symbol plus its HGNC ID where the public control asset maps it. (b) Δ̂ for every queried gene, or "outside CellGemma's gene set". (c) For program readouts: activity = mean over covered members of Δ̂_g / control s.d._g, with coverage stated. This is the benchmark's own definition, applied to the prediction. |
   | `shuffled` | The same text built from Δ̂ permuted across the decoder genes. The seed comes from (tool version, profile key, draw), so it is deterministic. Format and magnitudes are kept; gene identity is destroyed. |
   | `withheld` | The header, then "no prediction available." for every condition. This arm never reads the cache. |

3. **Unavailable conditions**, stated with their reason in `real` and `shuffled`: no matched-control profile in this
   view, no decoder for the dataset, or an intervention CellGemma's format cannot express. This includes
   `metadata_only` views, where CellGemma has no input.

Tool provenance per condition goes to the parse report: profile key, draw, decoder, finish reason and text hash, or
the reason it is unavailable. The tool text is inside the request body, so `input_transform_sha256` covers it.

## Output mapping and readout

These are identical to `qwen3_8b_think`: the JSON answer contract, the strict per-query parser (DR-025/DR-034), P04
gene lists to `delta_profile` / `ranked_genes`, claims and rationale, and the `length_limit` and infrastructure
semantics. Probabilities are Qwen's self-reported ones. CellGemma's calibrator is **not** applied: the composite
shows Δ̂ values and Qwen answers. The DR-032 lenient sensitivity applies as for every chat system.

## Fitted components

None of its own. The tool block inherits CellGemma's released ExpressionDecoders and `mean_delta_global`, which
are not fitted here.

## Supported and unsupported interfaces

- **Supported** through the chat protocol: P01–P09, I01, I02, M01, M02, M04 (`COMPOSITE_FAMILIES`). Where CellGemma
  cannot run (e.g. `metadata_only`, M04, I-family items with no profile), the episode is still answered; the tool
  block says the prediction is unavailable.
- **`unsupported_interface`**, with no server call: S01–S03, because CellGemma has no input for an abstract SCM. This
  matches `configs/tasks.yaml` class `composite` (S unsupported).
- Every result row carries tool coverage: conditions ok, unavailable (with reason), or withheld.

## Parity and smoke (G5)

- **No parity of its own.** The chat side has no engine parity, as for every chat system. The tool source carries
  CellGemma's `failed_finish_length_rate` status (DR-004). Composite production must read an HF-generated
  (`hf_batch`) CellGemma run.
- **Composite smoke: not yet measured.**
  - DR-033 and DR-004 refer to a composite smoke (`smoke-g5-composite-20261207`, jobs 32019091/92/94/96). It was held
    because it read a vLLM-generated smoke cache, to be re-run against an HF tool cache.
  - Only its episode list, `$PE/runs/_plans/composite-smoke.ids`, is on disk. No run directory, predict summary or
    report exists.
  - Results will appear as `$PE/runs/<run>/predict/cellgemma_plus_qwen3_8b*.json` with `tool_source` in the summary.
- **G6 pilot: not yet run.** It needs a finished `cellgemma_e4b` pilot run as the tool source, and that run is in
  progress.

## Comparisons this system supports (DR-026)

- `real` − `withheld`: what CellGemma's information adds to Qwen3-8B, with format and prompt length held fixed.
- `real` − `shuffled`: gene-level content versus distributional cues (for example "many large changes").
- `real` versus `cellgemma_e4b` alone: whether Qwen's reasoning improves on CellGemma's calibrated readout, on the
  families both support (P01–P09).

All three systems are reported in their own `composite_system` table, never pooled with native systems.

## Known limitations

- **Scale.** Tool values are on CellGemma's decoder log1p scale, not the query-margin scale; the header says so. Qwen
  must map them to classes by its own judgement.
- **Truncated list.** Only the top 25 or 50 genes each way are shown, plus the queried genes. Genes CellGemma
  leaves unlisted show the mean-shift Δ̂ (see `cellgemma_e4b.md`).
- **Inherited exposure.** The composite inherits CellGemma's `exposure_confirmed` sources (D02, D03, D04, D06, D10,
  D11; DR-026) on top of Qwen3-8B's.
- **Prompt length.** Prompts are longer than Qwen's own. The 16,384-token cap leaves 16,384 tokens of prompt room at
  32,768 context (DR-033).
