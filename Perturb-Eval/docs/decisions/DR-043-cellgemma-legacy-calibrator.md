# DR-043: CellGemma legacy calibrator frozen

Date: 2026-12-07. Status: accepted. Scope: `cellgemma_e4b`, and the composite `cellgemma_plus_qwen3_8b` (+ ablations),
whose config nests the tool's. This is plan B5 and DR-016's calibration rule, applied the same way as DR-041 for C2S.

## What was fitted

- **Profiles.** HF reference engine (DR-004), run `calib-cellgemma-20261207`. Generations come from jobs
  32033926/27/28: 3 shards, 192 parent profiles, one per TRAIN parent of the `v0.1.0-calib` task set (P01/P02).
- **Episodes.** The cache-only predict (job 32050032) read those profiles for 843 TRAIN episodes:
  - 770 `ok`;
  - 73 `unsupported_interface`: the 72 `metadata_only` views have no control profile, and one perturbation has no
    CellGemma knowledge-graph sentence.
- **Fit.** `models calibrate` (job 32050609) used model-derived features only (B5):
  - `abs_v` or `v`: the reconstructed Δ̂ of the queried gene;
  - `listed`: whether the gene is in the generated list.

  Folds group by perturbation (181 clusters for DE, 173 for direction). L2 is chosen by out-of-fold log loss.

| Kind | Out-of-fold log loss: base rate / uncalibrated map / fitted | Fitted AUROC (pooled) | Standardized weights (Δ̂, listed) |
|---|---|---|---|
| binary_de | 0.408 / 0.297 / **0.255** | 0.897 | 0.46, 0.37 |
| binary_direction | 0.675 / 0.565 / **0.452** | 0.873 | 1.12, 0.02 |

Calibrator `locks/calibrators/cellgemma_e4b.legacy.v1.json`, sha256 `f3c301f637202d4e…`.

## Read before any calibrated answer exists

- **Where the weight sits.** Unlike C2S (DR-041), where `listed` carried almost all the weight, CellGemma's fitted
  maps rest mostly on its own Δ̂:
  - binary_de: the magnitude |Δ̂| weighs more than listing;
  - binary_direction: almost all the weight is on the sign and size of Δ̂.

  The pooled AUROCs are still pooled across genes, so they can include the gene-prior shortcut (T-A01). P01 is read
  through within-gene AUROC, beside the `control_expression_only` baseline (A6).
- **Exposure.** CellGemma's card lists Replogle and Nadig among its training data. PerturbQA (D01) is computed from
  those screens, so every legacy row is `exposure_confirmed` for this system (T-L09,
  `configs/exposure/checkpoints.yaml`). These numbers describe a model that saw the source screens. They are not
  out-of-distribution skill.

## Decision

1. **Name the calibrator.** `configs/models/cellgemma.yaml` now has `calibrator: cellgemma_e4b.legacy.v1.json`.
   - `cellgemma_e4b` has a new `system_config_sha256` on the HF engine: `1777efec…`.
   - The composite's config nests the tool config, so it changes too: `20593d403b26…`.
   - Profile cache keys do not include the calibrator, so no generation is repeated.
2. **Pilot rows.** P01/P02 pilot rows produced before this used the uncalibrated map and stay labelled
   `uncalibrated`. The CellGemma pilot cache-predict runs after this change, under the calibrated config.
3. **P03.** P03 `direction3` stays on the DR-041 margin rule for every profile system. The calibration task set
   covers only P01/P02.
