# cellgemma_e4b — CellGemma-E4B + released ExpressionDecoders (frozen backbone, train-only calibration)

System: `cellgemma_e4b` (`configs/models/systems.yaml`: class `cellgemma`, regime `frozen_calibrated`,
`required: true`). Spec §11.2, §11.4. Decisions: DR-016 (adapter), DR-004 (generation engine), DR-026 (shared gene
lookup). The composite `cellgemma_plus_qwen3_8b*` reads this system's cached generations (see its card).

Code:
- `models/cellgemma.py`: native protocol. It covers the prompt, pseudocell, perturbation text, parsing and a numpy
  port of the card's `ExpressionDecoder`.
- `services/cellgemma_engine.py`:
  - `CellGemmaRuntime`: profile keys and the content-addressed cache;
  - `ProfileEngine`: episode → answers, shared with C2S.
- `models/calibration.py` and `models/calibrate.py`: the train-only calibrator.
- `models/cellgemma_plan.py` and `cli.py run cellgemma-hf-plan`: which profiles to generate.
- `engines/cellgemma_hf.py` (`card`, `prompts`, `generate`) and `slurm/pe_cellgemma_prod.sbatch`: HF generation.
- `models/cellgemma_parity.py`: HF↔vLLM parity.
- `configs/models/cellgemma.yaml`: decoders, sampling, engine and calibrator. It is part of the system-config hash.

## Release and lock

- Checkpoint `google/cellgemma-e4b` @`6212145e0131d3744171739ea5232afc6aaa7c76`.
- Lock `locks/models/cellgemma_e4b.json`: `files_digest` `9a092235…`, 50 files. They are:
  - the README, config, tokenizer and three safetensors shards;
  - `kg_sentences.json` and `controls_sample.json`;
  - 13 decoders (`dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`,
    `tahoe`, `tisch`, `vcc`), each with `config.json`, `mean_delta_global.json` and `model.safetensors`.

  Licence `apache-2.0`; `model_type` gemma4_text.
- Context: `max_position_embeddings` 131,072 in config, while the card states a 16K context. The declared
  `max_model_len` is 16,384.
- `locks/models/cellgemma_e4b.overlay.json` is the vLLM k_norm overlay: 18 placeholder tensors, shard `bfa13d3b…`.
  It was used only for the HF↔vLLM parity run and scores nothing (DR-004).
- System-config hash in the HF-engine smoke: `0539a083…` (`$PE/runs/smoke-cg-hf-20261207`). The hash includes the
  engine (`hf-cellgemma`), the HF generator's file sha256 and batch settings, the readout sources (`cellgemma.py`,
  engine, calibration, gene lookup, dose shape) and the calibrator sha (currently `null`).
- Upstream training data (card at the pinned revision):
  - pre-training on "CZ CELLxGENE Discover & Human Cell Atlas (HCA)", "scBaseCount" and "WikiCrow";
  - perturbation fine-tuning on "Tahoe-100M", "SciPlex 3", "EmeraldBay", "LINCS L1000", "Norman Combinatorial
    CRISPRa", "Nadig & Replogle Perturb-seq … across four cell lines (HepG2, Jurkat, K562, and RPE1)", "Virtual Cell
    Challenge (VCC)", "Parse 10M PBMC", "Dong PBMC" and "TISCH2 Clinical Cohorts".
  - The card states no cutoff. The weights were committed 2026-12-01 (HF file history).
- Exposure statuses already in the repo: D02, D03, D04, D06, D10 and D11 are `exposure_confirmed`; D08 and D09 are
  `exposure_possible` (DR-022 §7, DR-026, `configs/datasets.yaml`). The full matrix belongs in
  `exposure_matrix.csv`.

## Generation engine (DR-004)

Production generations come from the **HF reference generator** (`generation_engine: hf_batch`):
- `engines/cellgemma_hf.py generate` in env `pe-vllm` (torch 2.11.0, transformers 5.23.0), on an H100;
- bf16, batch 8, rows batched by prompt length, transformers `generate(do_sample=True)`;
- the batch seed is the sha256 of the sorted member ids. Regeneration is distributionally equivalent but not bitwise.

The work runs in three phases:
1. **Plan (CPU).** `run cellgemma-hf-plan` lists every profile `run predict` will read and that is not yet cached
   (`runs/<run>/cellgemma/plans/hf_needed.<tag>.jsonl`).
2. **Generate (GPU).** `pe_cellgemma_prod.sbatch` writes each record once, atomically, to the exact cache path.
3. **Predict (CPU, no server).** The runtime is cache-only. A missing profile raises `EngineUnavailable`, an
   infrastructure error with no reward.

Cache records are namespaced by engine (`engine: hf_batch`). A record from another engine is refused. vLLM
CellGemma serves nothing that is scored.

## Native path (what the model sees)

A **profile** is one CellGemma completion for one (decoder, matched-control asset, perturbation text, draw). Every
family, view and shard that asks about the same condition in the same control context reuses it.

1. **Decoder per store** (`cellgemma.yaml`, by the card rule "pick the decoder whose dataset best matches your
   assay"):

   | Store | Decoder |
   |---|---|
   | D02 K562 essential, D02 K562 GWPS | `k562` |
   | D02 RPE1 | `rpe1` |
   | D03 HepG2 / Jurkat | `hepg2` / `jurkat` |
   | D04 Norman | `norman` |
   | D05 Adamson (K562 CRISPRi; no Adamson decoder) | `k562` |
   | D06 sci-Plex3 | `sciplex` |

   No mapping is declared yet for D08, D09 or D11. A store with no decoder yields no profile.
2. **Source input (DEVIATION: pseudocell, DR-016).**
   - The input is the public matched-control pseudobulk `mean_tp10k`, restricted to the decoder's gene universe,
     rescaled to a target library size and log1p-transformed.
   - The target library size is the decoder's released control cells where the release has them (k562 12,142;
     tahoe 1,543). Otherwise it is the matched controls' median library size (`controls/library.json`).
   - Genes the source matrix does not measure are 0, and coverage is recorded per asset.
3. **Prompt** (card "Best Practices"):
   - Turn wrapper `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`, tokenized with `add_special_tokens=False`. No
     system prompt and no thinking token.
   - Body: the card's preamble verbatim, then the perturbation text, then `Source:` (top 1,000 genes of the
     pseudocell, value descending, ties by decoder order), then `Mean Global prediction:` (top 1,000 of
     `max(0, ctrl + mean_delta_global)` of that decoder), then `Target: `.
4. **Perturbation text.**

   | Intervention | Text |
   |---|---|
   | CRISPRi | `Gene knockdown: <KG sentence from kg_sentences.json>`. If a gene has no sentence, the bare symbol is used and flagged. |
   | Combination | one line per perturbed gene |
   | CRISPRa | `Gene activation: <KG sentence>`. The prefix is **not documented** by the card, so the result is exploratory and flagged per profile. |
   | Chemical | `Drug name: <name>`, then `Drug SMILES:` (omitted when absent, as in sci-Plex3 metadata; flagged), then `Concentration: <x> uM` |
   | CRISPR knockout, or any other kind | unsupported: no profile |

5. **Sampling** (card): `do_sample`, T 0.7, with the checkpoint generation config's top-k 64 and top-p 0.95;
   `max_new_tokens` 8,192. It stops at `<turn|>` (106) or `<eos>` (1).
6. **Generation key.** The key is the sha256 of:
   - the weights manifest, decoder, asset and asset sha256;
   - the exact prompt sha256;
   - sampling, budget, stop ids and target sum;
   - the engine.

   Readout code is **not** in the key; it is in the system-config hash. A readout fix therefore re-derives answers
   from stored generations without re-sampling.

## Readout (deterministic given the stored generation)

- **Parse** (card `parse_genes`). Only `+GENE` / `-GENE` tokens whose gene is in the decoder universe count.
  Repeats are kept, up rows come before down rows, and a gene listed twice takes the delta of its last row.
  First-place de-duplication is used only for the rank list and the `listed` feature.
- **Reconstruct** (numpy port of the card's decoder: BN(13) → 3×(Linear+ReLU) → Linear, then the ELU-like
  transform):
  - x̂ = baseline + residual, with baseline = max(0, ctrl + mean_delta_global);
  - Δ̂ = x̂ − ctrl over the decoder universe.
  - An unlisted gene keeps the mean-shift value. That is the system's numerical prediction, not a confident
    "unchanged" (spec §11.4).
- **Gene mapping.** `models.composite.decoder_index` tries the approved HGNC symbol first, then the control asset's
  symbol for the same HGNC ID (DR-026). A gene outside the decoder universe is unanswered (`missing`), counted, and
  never filled.
- **Value per query.** Single condition: Δ̂_g. Context contrast: Δ̂_B − Δ̂_A. Interaction: Δ̂_AB − Δ̂_A − Δ̂_B.
- **Closed classes.** Probabilities come from model-derived features only (`listed` = the gene is in the model's own
  list):

  | Kind | Features | Uncalibrated pilot map (no fitted parameters) |
  |---|---|---|
  | `binary_de` (P01) | \|v\|, listed | P(de) = \|v\| / (1 + \|v\|) |
  | `binary_direction` (P02) | v, listed | P(up) = logistic(v) |
  | `direction3` | v/ε, \|v\|/ε, listed (ε = query margin) | softmax(2(r − 1), 2(−r − 1), 0) with r = v/ε |

  - `dose_shape` is the exact distribution over the 3ⁿ per-dose direction3 sequences.
  - No `predicted_effect` is emitted, because Δ̂ is on the decoder's log1p scale.
- **P04.** `delta_profile` (Δ̂ over the mapped universe, scale `cellgemma_log1p_delta`) and `ranked_genes` (the
  model's own output order).
- The engine declares `deterministic = False` (sampled generation). The live audit regenerates 2 % of profiles into
  `audit/`.

## Fitted components

| Component | Fitted by | Data | Status |
|---|---|---|---|
| ExpressionDecoders + `mean_delta_global` | Google (released) | the card's fine-tuning datasets, which include D02/D03/D04/D06 | used as released. Historical source exposure (spec §11.4). |
| Closed-class calibrator (multinomial logistic per kind) | this benchmark (`models/calibrate.py`) | **train only**: `derived/tasks/v0.1.0-calib`, perturbations that are train in every file of their cell line and outside the dev union. 5 folds grouped by a salted hash of the gold `cluster_id`; L2 from {1e-3, 1e-2, 1e-1, 1} by out-of-fold log loss; ≥ 200 rows and ≥ 20 per class, else not fitted | **not yet fitted**. `cellgemma.yaml calibrator: null`, so the pilot uses the uncalibrated map and is marked `uncalibrated`. The calibration-set HF plan needs 192 generations (`$PE/runs/calib-cellgemma-20261207/cellgemma/plans/hf_needed.calib.jsonl`); 8 were cached at the time of writing. The output will be `locks/calibrators/cellgemma_e4b.legacy.v1.json` plus a report. |

## Supported and unsupported interfaces

- **Supported** (engine capabilities): P01–P09, through the profile-readable kinds `binary_de`,
  `binary_direction`, `direction3`, `dose_shape`, `numeric_delta` and `signed_rank`.
- **`unsupported_interface`** (reported separately, never zeros):
  - I01, I02, M01, M02, M04, S01–S03;
  - `metadata_only` views (no control profile);
  - episodes where no query is readable from a profile.
- **Missing per query:** genes outside the decoder universe, conditions with no decoder, and unsupported
  interventions.
- **Exploratory per profile:** CRISPRa (D04 Norman).

## Parity and smoke (G5)

**HF↔vLLM distributional parity: FAIL** (`$PE/runs/g5-cellgemma-parity/cellgemma/parity.json`, sha256 `87cd07aa…`;
`parity.yaml cellgemma_e4b_outcome: failed_finish_length_rate`). The run sampled 72 profiles (12 each of k562,
rpe1, hepg2, jurkat, norman and sciplex), 2 draws per engine, on H100 (HF job 32018557, vLLM job 32017261).

| Criterion (declared before output) | Observed | Verdict |
|---|---|---|
| `signed_jaccard` D lower CI ≥ −0.05 | 0.000 [−0.026, 0.024] | pass |
| `residual_pearson` | −0.017 [−0.044, 0.010] | pass |
| `signed_top50` | −0.019 [−0.041, 0.005] | pass |
| finish_length rate \|vLLM − HF\| ≤ 0.05 | \|0.368 − 0.3125\| = **0.056** | **fail** |
| unknown-token rate gap ≤ 0.02 | 0.0035 | pass |
| list-length ratio in [0.85, 1.15] | 1.100 | pass |

- The card example reproduces in HF. Card decoder versus numpy port: ≤ 1.4e-6 in float32 and 3.6e-15 in float64.
- Within-HF agreement between two draws of the same prompt is low: signed Jaccard 0.363, residual Pearson 0.421,
  Δ̂ Pearson 0.677.
- Consequence: production is HF (above). The status `failed_finish_length_rate` is carried by every predict summary.

**HF-engine smoke** (`$PE/runs/smoke-cg-hf-20261207`): 14 dev requests (P01 11, P02 3), all `ok`, served from the HF
cache, with the live audit 1/1 ok. This shows plumbing only.

## G6 dev pilot

**In progress; no predict summary or pilot report yet.** The HF plan
`$PE/runs/pilot-g6-20261207/cellgemma/plans/hf_needed.pilot.jsonl` lists 135 generations. At the time of writing the
cache held 87 records (all `hf_batch`): 46 finished by stop and 41 hit the 8,192 cap. Results will appear as
`$PE/runs/pilot-g6-20261207/predict/cellgemma_e4b.<job>.json` and `$PE/reports/pilot_g6/cellgemma_e4b/`.

## Deviations from the reference implementation (DR-016)

- **Pseudocell instead of a single control cell.** Every system gets the same public matched-control input. A
  sampled cell would add cell-choice noise and need a selection rule the card does not give.
- **Tie order in `Source:`.**
  - Our rule is value descending, ties by decoder order. The card's `np.argsort(v)[::-1]` is unstable for ties.
  - The 17 parity control assets had zero ties in their top 1,000, so the rule does not change benchmark prompts.
  - The card example is run with the card's own `build_prompt`.
- **CRISPRa prefix** `Gene activation:` is undocumented (exploratory).
- **SMILES omitted** for compounds without one (sci-Plex3).
- **Decoder for Adamson** is `k562`; there is no Adamson decoder.
- **Closed-class probabilities** come from a train-only calibrator over model-derived features, not from the model.
- **Production engine** is HF, not vLLM (DR-004).

## Known limitations

- **Coverage.** Replogle and Nadig files measure about 8k of the 18,238 decoder-universe genes (DR-016). Unmeasured
  genes enter `Source:` as 0.
- **Truncation.** A truncated list is a complete native artifact (`models/cellgemma.py` cites "DR-005"; no DR-005
  file exists). HF hit the 8,192 cap on 31 % of parity draws.
- **Sampling variance.** Low within-HF self-consistency (above) means one draw is a noisy estimate. Draws are model
  samples, not biological replicates.
- **Training exposure.** The released `k562`, `rpe1`, `hepg2`, `jurkat`, `norman` and `sciplex` decoders and the LM
  fine-tune were trained on the benchmark's own sources. Released-system results on D02/D03/D04/D06 are not clean
  OOD (spec §8.3).
