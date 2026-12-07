# DR-041: C2S legacy calibrators frozen; P03 direction uses the margin rule for profile systems

Date: 2026-12-07. Status: accepted. Scope: `c2s_original_410m`, `c2s_scale_2b` (plan B5; DR-016's calibration rule
applied to C2S).

## What was fitted

`models calibrate` ran on job 32046236 (CPU, cache-only), using run `calib-c2s-20261207` (jobs 32033931/32033932).
That run covers 843 TRAIN episodes of the `v0.1.0-calib` task set (P01/P02):

- 771 `ok`;
- 72 `unsupported_interface`, which are `metadata_only` views with no profile input.

The features are model-derived only (B5):

- `abs_v` or `v`: the reconstructed Δ̂ of the queried gene;
- `listed`: whether the gene appears in the generated cell sentence.

Folds group by perturbation (181 clusters for DE, 173 for direction). L2 is chosen by out-of-fold log loss.

| System | Kind | Out-of-fold log loss: base rate / fixed map / fitted | Pooled AUROC fitted | Calibrator sha256 |
|---|---|---|---|---|
| `c2s_original_410m` | binary_de | 0.411 / 0.774 / **0.238** | 0.872 | `1f2150f3…` |
| | binary_direction | 0.676 / 0.699 / **0.645** | 0.639 | |
| `c2s_scale_2b` | binary_de | 0.411 / 0.733 / **0.246** | 0.872 | `9293f40b…` |
| | binary_direction | 0.676 / 0.739 / **0.656** | 0.583 | |

## Caveat recorded before any calibrated answer exists

The two models have the same fitted binary_de AUROC to four decimals: 0.8724.

- The `listed` coefficient carries almost all the weight: about 0.83 per SD, against 0.03 for `abs_v`.
- A C2S output sentence largely continues the control cell's expression ranking. `listed` is therefore close to
  "highly expressed in the control".
- Both models list nearly the same genes, so their 2×2 tables coincide.

The AUROC above is **pooled across genes**. That is the gene-prior shortcut, which T-A01 shows can be high with no
within-gene signal. It is not a skill estimate. C2S P01 results are read through within-gene AUROC, which is primary,
and always next to the `control_expression_only` baseline (A6).

## Decision

1. Freeze both calibrators:
   - `locks/calibrators/c2s_original_410m.legacy.v1.json`
   - `locks/calibrators/c2s_scale_2b.legacy.v1.json`

   Name them in `serving.yaml` `profile_systems.<system>.calibrator`. This changes those two systems'
   `system_config_sha256`.
   - The P01/P02 pilot rows recorded before this were under the fixed map and are marked `uncalibrated`. They stay as
     evidence and are not scored as the current config.
   - The core-b pilot predicts both systems under the new config, adding the P01/P02 pilot episodes in the same job.
     Cached profiles are reused, so no new generation is needed for those episodes.
2. **P03 `direction3` for every profile system uses the margin rule**, which is the label definition applied to the
   model's own Δ̂:
   - up if Δ̂ > ε;
   - down if Δ̂ < −ε;
   - otherwise equivalent_mean.

   No direction3 calibrator is fitted in v0.1.0, because the calibration task set covers P01/P02 only. A fitted
   multinomial on a 94%-equivalent training distribution would mostly move the thresholds toward `equivalent_mean`.
   That is not a better readout for balanced accuracy, which is the primary metric (DR-036/DR-037). P03 probability
   metrics (Brier, log loss) for profile systems are labelled `uncalibrated (margin rule)`.
3. `c2s_scale_27b` and `pythia_410m` get calibrators only if they produce calibration-set profiles. Until then they
   use the fixed map, labelled `uncalibrated`.
