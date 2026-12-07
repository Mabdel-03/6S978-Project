# c2s_scale — C2S-Scale-Gemma-2 2B and 27B, tutorial-10 perturbation completion (frozen native, profile systems)

Systems: `c2s_scale_2b` and `c2s_scale_27b` (`configs/models/systems.yaml`: class `c2s_scale`, regime
`frozen_native`, engine `vllm`, `required: true`). Spec §11.4. Decisions: DR-006 (frozen perturbation completion is
**exploratory**) and DR-023 item 3 (own parity verdicts on matched GPUs: L40S for 2B, H100 for 27B per the DR-023 amendment).

The native protocol, readout, fitted components and interfaces are **identical to `c2s_original_410m`**. That
covers the template, control sentence, phrase, budget, parser, rank model, Δ̂, query readout and unsupported
interfaces; see `c2s_original_410m.md`. This card records only what differs.

## Release and lock

| | `c2s_scale_2b` | `c2s_scale_27b` |
|---|---|---|
| Checkpoint | `vandijklab/C2S-Scale-Gemma-2-2B` | `vandijklab/C2S-Scale-Gemma-2-27B` |
| Pinned revision | `5ddf28b8f1c81b7ab7a9be192924da82b6c5d512` | `44c2ff7dd5edc26daf9c3f4106e18e162a55676a` |
| Lock | `locks/models/c2s_scale_2b.json`, `files_digest` `8ba8ec66…`, 8 files | `locks/models/c2s_scale_27b.json`, `files_digest` `66458ed9…`, 18 files |
| Architecture | `Gemma2ForCausalLM`, 8,192 positions | same |
| Base model (card) | `google/gemma-2-2b` | `google/gemma-2-27b` |
| Upstream weights committed (HF file history) | 2025-10-08 | 2025-10-12 |
| Licence | lock `null`; card "CC-by-4.0" | same |
| Exact parent control | `gemma2_2b` (blocked; `gemma2_parents.md`) | `gemma2_27b` (blocked) |

Training data, model card quote: "Fine-tuning Data: A comprehensive collection of over 800 datasets from CellxGene
and the Human Cell Atlas, totaling over 57 million human and mouse cells."
- The card's intended uses include "predict perturbational changes".
- The paper (bioRxiv 10.1101/2025.04.14.648850) describes "targeted fine-tuning supported by modern reinforcement
  learning techniques" for perturbation response prediction.
- Neither the card nor the paper abstract says whether the released checkpoints contain that perturbation stage, or
  which perturbation datasets it used. DR-006 treats the released checkpoints as **not** trained on the tutorial-10
  template.
- Exposure goes in `exposure_matrix.csv`.

## Serving (`configs/models/serving.yaml` `profile_systems`)

These are the same as the 410M system: vLLM 0.21.0 `/v1/completions`, `max_model_len` 8,192, greedy
(`temperature: 0.0`), budget `min(4 × genes + 32, 8,192 − prompt tokens)` = 4,032 at 1,000 genes, `top_genes`
1,000, template `t10`, `calibrator: null`.

- The tokenizer is Gemma-2's. The same sentence costs a different number of prompt tokens than with Pythia; the
  per-generation budget is computed through `/tokenize`.
- Gemma-2 control tokens can appear in generations. The card example ended in `<ctrl100>` (below). The parser
  treats such words as unknown words.

## Parity and smoke (G5)

**`c2s_scale_2b`: PASSED** (`parity.yaml` `c2s_scale_2b_outcome`: `parity_status: passed`).
- Receipt `$PE/runs/g5-c2s-parity/c2s_scale_2b/parity.json` (sha256 `4a3ac2d3…`), job 32003196, L40S.

| Criterion | Declared | Result |
|---|---|---|
| `jaccard_top100` | mean ≥ 0.80, CI low ≥ 0.70 | 0.965 [0.941, 0.983] |
| `residual_pearson` | mean ≥ 0.80, CI low ≥ 0.70 | 0.955 [0.936, 0.967] |
| `list_length_ratio` | [0.85, 1.15] | 1.006 |
| card cell-type example, exact match | 1.0 | 3/3 |

Secondary metrics:
- `exact_text` 0 of 24; median first divergent gene at position 31.5.
- All 24 prompts ended `length` in both engines.
- HF copy rate: mean 0.521. HF sentence length: median 695 distinct genes (range 236–915).
- Card example: all three sci-Plex3 control cells (A549, K562, MCF7) gave `"cultured cell.<ctrl100>"` on both
  engines. That matches the cell-type label sci-Plex carries in CELLxGENE ("cultured cell"), which is circumstantial
  evidence of D06 exposure (see the exposure matrix), not proof.

**`c2s_scale_27b`: PASS** (receipt `$PE/runs/g5-c2s-parity/c2s_scale_27b/parity.json`, sha256 `0288502c…`;
`parity.yaml c2s_scale_27b_outcome`). HF reference job 32003197 and vLLM job 32003198, both on H100 80GB (the
production GPU, DR-023 amendment).

| Criterion | Declared | Result |
|---|---|---|
| `jaccard_top100` | mean ≥ 0.80, CI low ≥ 0.70 | 0.877 [0.781, 0.950] |
| `residual_pearson` | mean ≥ 0.80, CI low ≥ 0.70 | 0.867 [0.818, 0.909] |
| `list_length_ratio` | [0.85, 1.15] | 0.959 |
| card cell-type example, exact match | 1.0 | 3/3 |

Secondary metrics:
- `exact_text` 0 of 24; median first divergent gene at position 23.5.
- All 24 prompts ended `length` in both engines.
- 22 of 24 prompts have top-100 Jaccard ≥ 0.70. Two diverge early (0.218 and 0.239), which is why 27B agreement is
  lower than 2B's.
- The card example answers `"cultured cell.<ctrl100>"` for all three sci-Plex3 lines on both engines, as for 2B.

Every predict summary carries the declared parity outcome (`parity_status`, `parity`; `cli.py run predict`). The 27B G6
pilot summary (job 32085426) predates this verdict and says `not_assessed`. `parity.yaml` is not part of the config
hash, so the config stays `05a11c7f`, and later runs carry `passed`.

## G6 dev pilot

**`c2s_scale_2b`:**
- Run `pilot-g6-20261207`, job 32033265, config `0d6521f1…`. Summary
  `$PE/runs/pilot-g6-20261207/predict/c2s_scale_2b.32033265.json`; report `$PE/reports/pilot_g6/c2s_scale_2b.md`.
- 956 requests: ok 107, `unsupported_interface` 849, `invalid_output` 0, infrastructure errors 0. The
  unsupported-by-family split is identical to the 410M. The live audit selected and compared 24.
- 53 parse records reached the profile stage but had no readable query.

| Draw 0, `baseline_profile` | Episodes | Queries | Mean correct [95% CI] | Balanced acc. | Predicted | Gold |
|---|---|---|---|---|---|---|
| P01 | 56 | 1,652 | 0.841 [0.826, 0.858] | 0.655 | de 216 / not_de 1,436 | de 226 / not_de 1,426 |
| P02 | 21 | 289 | 0.516 [0.448, 0.578] | 0.512 | down 168 / up 121 | down 150 / up 139 |

- The readout is uncalibrated, on the same 56-of-60 P01 cohort as the 410M.
- Profile cache: 133 generations (93 distinct prompts, draws 0–2). 132 ended `length` at 4,032 tokens and 1 ended
  `stop`.
- Draws 1 and 2 are identical (greedy decoding).

**`c2s_scale_27b`:** piloted on H100 (calibrated replay job 32085426, config `05a11c7f`, DR-041 addendum 2). Results are in the G6 report. Its parity verdict (jobs 32003197/98, H100) is PASS, recorded after the pilot ran.

## Modifications from upstream

The modifications are the 410M table (`c2s_original_410m.md`): pseudobulk control sentence, vLLM serving, rank-model
readout, and an optional calibrator (none fitted). Scale-specific points:
- Parity compares HF and vLLM at bf16 on the GPU type DR-023 declares for each size.
- 27B is served on H100 80GB (bf16, `max_model_len` 8192; G6 pilot jobs 32064095, 32085426). Its parity verdict is measured on the same GPU type (DR-023 amendment; first declared as H200).

## Known limitations and failure modes

- **Budget saturation**, as for the 410M: 132 of 133 pilot generations hit the budget.
- **Lower copy rate than the 410M** (0.52 versus 0.75 in HF parity). The 2B's outputs move more genes, but in the
  pilot P01 and P02 are no better than the 410M's (balanced accuracy 0.655 versus 0.693; 0.512 versus 0.541).
- **Control-token leakage** (`<ctrl100>`) in generated text. It is harmless to the parser but shows prompt-format
  mismatch, which the card warns about: "Performance of the models on input prompt formats that greatly deviate
  from training prompt formatting is not guaranteed."
- **Exploratory status** (DR-006).
- **Possible D06 exposure.** sci-Plex is a CELLxGENE collection, and the card example answers with sci-Plex's
  CELLxGENE label.
