# DR-016 — CellGemma adapter: native protocol, benchmark inputs and readout

Date: 2026-12-07 · Status: accepted · Code: `models/cellgemma.py`, `services/cellgemma_engine.py`,
`configs/models/cellgemma.yaml` · Checkpoint: `google/cellgemma-e4b` @6212145e (lock `locks/models/cellgemma_e4b.json`)

## Kept exactly from the model card ("Getting Started" and "Best Practices")
* **Turn wrapper and tokenization.**
  * Wrapper: `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`.
  * Tokenized with `add_special_tokens=False`.
  * No system prompt and no thinking token.
* **Prompt.** The card's preamble verbatim, then the perturbation text, then `Source:` (top 1,000 genes of
  the control), then `Mean Global prediction:` (top 1,000 genes of `max(0, ctrl + mean_delta_global)`), then
  `Target: `.
* **Sampling.**
  * Temperature 0.7, with the checkpoint's generation_config top-k 64 and top-p 0.95.
  * 8,192 new tokens.
  * Stop on `<turn|>` (106) or `<eos>` (1).
* **Reconstruction.**
  * Uses the card's `ExpressionDecoder`: BN(13) → 3×(Linear+ReLU) → Linear, then the ELU-like transform,
    with `x̂ = baseline + residual` and `Δ̂ = x̂ − ctrl`.
  * The numpy port equals the card's torch decoder to 2.5e-15 in float64 and 5e-7 in the card's float32,
    measured on the k562 decoder with a 300-gene output that contains repeats and unknown tokens.
* **List semantics are the card's `parse_genes`.**
  * Every `+`/`-` token whose gene is in the universe is a decoder row, and **repeats are kept**: they move
    later ranks and the list lengths.
  * Up rows come before down rows, and a gene listed twice takes the delta of its **last** row.
  * An earlier draft de-duplicated to first place before decoding, which silently changed every row's
    features whenever the model repeated a gene. It was fixed before any production generation.
  * First-place de-duplication is kept only for the rank endpoint (`ranked`) and the `listed` feature.

## Benchmark-specific choices (deviations are marked)
1. **Control input: pseudocell (DEVIATION).**
   * The card prompts a single control cell. Our public control input is the matched-control pseudobulk:
     `mean_tp10k` restricted to the decoder universe, rescaled to the decoder's target library size, then
     `log1p`.
   * Target size: the released control cells' median library size where the release has them (k562 12,142;
     tahoe 1,543), else the matched controls' median library size (`controls/library.json`).
   * A single sampled cell would add cell-choice noise and need a selection rule that is not in the card.
   * Genes outside the measured matrix are 0 in the pseudocell, so coverage is reported per asset. For
     example, Replogle/Nadig files measure about 8k of 18,238 universe genes.
2. **Tie order in `Source:`.**
   * The card ranks with `np.argsort(v)[::-1]`: numpy's non-stable sort, platform-defined for ties. We use
     value descending, ties by decoder order.
   * Measured: a released single K562 cell has only 130 distinct values among its top 1,000 genes (median
     tied fraction 0.88 over the 100 released cells), so the tie rule decides most positions there.
   * Our pseudobulk prompts had **zero** tied values in the top 1,000 of every one of the 17 parity control
     assets, and none at the cutoff. The rule therefore does not change benchmark prompts.
   * The card's official example is run with the card's own `build_prompt`
     (`engines/cellgemma_hf.py card`).
3. **Decoder per store.** "Pick the decoder whose dataset best matches your assay":
   * D02 K562 → k562; RPE1 → rpe1; HepG2 → hepg2; Jurkat → jurkat;
   * D04 Norman → norman;
   * D05 Adamson → k562, since K562 CRISPRi has no Adamson decoder;
   * D06 sci-Plex3 → sciplex.
4. **Perturbation text.**
   * Knockdown: `Gene knockdown: <KG sentence>`, the card's form.
   * Combinations are one line per perturbed gene.
   * CRISPRa uses `Gene activation:`, which the card does not document. It is **exploratory** and flagged
     per profile.
   * Chemicals: `Drug name` and `Concentration: <x> uM`. The `Drug SMILES` line is omitted because the
     sci-Plex3 metadata carry no SMILES. It is flagged per profile.
   * Missing KG sentences fall back to the bare symbol and are flagged.
5. **Generation identity.**
   * A generation is keyed by the weights manifest, the exact prompt sha256, sampling, budget, stop ids and
     the asset. It is stored content-addressed and shared by every family, view and shard that asks about
     the same condition in the same control context.
   * Readout code (parse, reconstruct, calibrate) is part of the system config hash instead. A readout fix
     re-derives answers from stored generations without re-sampling.
6. **Closed classes.**
   * Probabilities come from a train-only multinomial calibrator over model-derived features
     (`models/calibration.py`), frozen and hashed into the system config before any dev/test answer.
   * Before it is frozen, the pilot uses a fixed monotone map and is marked `uncalibrated`.
   * No `predicted_effect` is emitted, because Δ̂ is on the decoder's log1p scale, not the query's declared
     scale.
7. **Coverage.**
   * Genes outside the decoder universe are `unsupported`: no answer, counted, never filled.
   * Views without a control profile, and the I/M/S tracks, are `unsupported_interface`.
8. **Serving.** vLLM uses the k_norm overlay (DR-004) only after HF-vs-vLLM distributional parity. The
   criteria were declared before any parity output in `configs/models/parity.yaml`.
