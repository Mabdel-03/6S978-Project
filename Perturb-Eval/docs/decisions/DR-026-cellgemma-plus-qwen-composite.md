# DR-026 — Composite `cellgemma_plus_qwen3_8b`: CellGemma's cached Δ̂ as a labeled tool block for Qwen3-8B

Status: accepted (2026-12-07, before any composite answer is scored) · Code: `models/composite.py`,
`services/composite_engine.py`, the `tool_blocks` hook in `models/prompting.render`, the `ChatEngine.tool` hook ·
Config: `configs/models/serving.yaml` `composite_systems`, `configs/models/systems.yaml` · Tests:
`tests/unit/test_g5_composite.py`

## Context
The user opted into a composite system (plan "Optional systems"): Qwen3-8B (thinking) answers the text protocol with
CellGemma's reconstructed prediction available as tool output. This needs four decisions: what the tool shows, where
its numbers come from, which ablations separate "uses CellGemma" from "longer prompt", and how the system is
identified so a ledger can never mix tool sources.

## Decision
- **Chat component.** Exactly `qwen3_8b_think`: same snapshot, server flags, sampling, caps, system prompt, answer
  contract and strict parser. The composite's system config embeds the chat component's full system config, so any
  change to Qwen's serving changes the composite hash too.
- **Tool source.** The composite never samples CellGemma. It reads generations that a `cellgemma_e4b` run already
  ledgered, through a cache-only `CellGemmaRuntime` (no server URL):
  - Cache keys are identical (decoder, control asset, exact native prompt, sampling, budget), so the composite sees
    the same native generation CellGemma's own answers came from.
  - `run predict --tool-run-id RUN` names that run. The first composite predict in a run writes
    `runs/<run>/composite/<system>.tool_source.json`, and any later predict naming another source is a hard stop
    (exit 3). Two CellGemma sources can never meet in one composite ledger.
  - A profile the episode needs but the cache lacks is `EngineUnavailable`: an infrastructure error with no reward,
    never a prompt silently built without the tool.
  - `draw_map: same_draw`: composite draw d reads CellGemma draw d.
  - The live audit regenerates only the Qwen completion.
- **Tool content (`real`).** A fixed header says the values are CellGemma's PREDICTED change versus matched control,
  on its own log1p scale (not the query-margin scale), that they are predictions rather than measurements, and that
  they may be wrong. Then, for every condition the queries reference, in query order:
  1. The top `top_k = 25` predicted increases and decreases over the decoder genes. Episodes with P04 vector queries
     use `top_k_profile = 50`, which matches the precision@50 endpoint. Each gene is shown as its symbol plus its
     HGNC ID where the public control asset maps it.
  2. Δ̂ for every queried gene, or "outside CellGemma's gene set".
  3. For program readouts: activity = mean over the covered members of Δ̂_g / control s.d._g. This is the
     benchmark's own definition, applied to the prediction, and the block states the coverage.

  A condition CellGemma cannot run on is stated as unavailable, with the reason: no matched-control profile in this
  view, no decoder for the dataset, or an intervention its input format cannot express.
- **Ablations: separate systems with distinct system configs and tables.**
  - `cellgemma_plus_qwen3_8b_shuffledtool` permutes Δ̂ across decoder genes. The seed comes from (tool version,
    profile key, draw), so it is deterministic. Format and magnitudes are kept; gene identity is destroyed.
  - `cellgemma_plus_qwen3_8b_withheldtool` keeps the header and writes "no prediction available." for every condition.
    Format is kept and no CellGemma information remains; this arm never reads the cache.

  Composite minus withheld measures what CellGemma's information adds. Composite minus shuffled separates gene-level
  content from distributional cues such as "many large changes".
- **Interfaces.** P01–P09, I01, I02, M01, M02 and M04 go through the chat protocol. Synthetic S01–S03 return
  `unsupported_interface` without a server call, because CellGemma has no input for an abstract SCM. This matches
  `configs/tasks.yaml` `composite.S`.
- **Identity.**
  - The model manifest is the pair of component manifests (chat: qwen3_8b_think; tool: cellgemma_e4b). Serving verifies
    both locks: the chat snapshot is served, and the tool decoders are read from the CellGemma snapshot.
  - The system config hashes the tool record (tool version, mode, k, draw map), both components' system configs, and
    the source of the composite module, the composite engine and the chat engine.
- **Shared gene lookup.** Writing the tool block exposed a case where CellGemma's own readout reported a queried gene
  as outside its decoder although the dataset's symbol for the same HGNC ID was inside it: the approved symbol
  differs from the dataset's (older) symbol. The lookup is now `models.composite.decoder_index`, used by the composite
  AND by CellGemma's readout: the approved symbol first, then the matched-control asset's symbol for the same HGNC ID.
  The control input is already aligned on that symbol. The function's source is hashed into the CellGemma and C2S
  profile-system configs. No CellGemma answer had been scored, and generation cache keys do not depend on the readout,
  so no generation is invalidated.

## Consequences
- Composite rows are reported in their own `composite_system` table with the two ablations beside them, never pooled
  with native systems. Every row carries tool coverage: conditions ok, unavailable (with reason) or withheld.
- Exposure: the composite inherits CellGemma's `exposure_confirmed` sources (Replogle, Nadig, Norman, sci-Plex3,
  Parse, Tahoe) on top of Qwen's.
- CellGemma's HF↔vLLM parity status (DR-004) applies to the tool source. Composite production uses whichever CellGemma
  production run passed. The composite smoke used profiles from the parity run, and only plumbing is claimed from it.
