# c2s_original_410m — C2S-Pythia-410M, tutorial-10 perturbation completion (frozen native, profile system)

System: `c2s_original_410m` (`configs/models/systems.yaml`: class `c2s_original`, regime `frozen_native`, engine
`vllm`, `required: true`). Spec §11.4. Decisions: DR-006 (frozen perturbation completion is **exploratory**; the
control input is a pseudobulk, not a single cell) and DR-023 (parity outcome).

Code:
- `models/c2s.py`: the tutorial-10 protocol, prompt, budget, parser and rank-model readout.
- `services/c2s_engine.py`: `C2SRuntime` (control sentence, prompt, generation cache) and `C2SEngine`.
- `services/cellgemma_engine.py` `ProfileEngine`: the query readout and calibrator hook. It is shared with
  CellGemma.
- `engines/c2s_hf.py` (HF reference worker: card example and tutorial-10 prompts, bf16, batch 1) and
  `models/c2s_parity.py` (`perturb-eval models c2s-parity`): HF↔vLLM parity.

## Release and lock

- Checkpoint `vandijklab/C2S-Pythia-410m-diverse-single-and-multi-cell-tasks`
  @`51f7c9d46776273ea4732ddaf494d1db733ca5d6`. Upstream weights were committed 2024-09-03 (HF file history).
- Lock `locks/models/c2s_original_410m.json`: `files_digest` `5409174f…`, 7 files (including `trainer_state.json`),
  `model_type` gpt_neox, `max_position_embeddings` 8,192.
  - The lock records licence `null`. The model card front matter says `cc-by-4.0` and adds: "Codebase has Apache
    2.0 license, weights shared on HuggingFace are CC-by-4.0".
- The card describes the base: "based on the Pythia-410m architecture … The context length of the default Pythia
  model was extended using rotary positional embeddings prior to C2S training". Its exact parent control is
  `pythia_410m` (`pythia_410m.md`).
- Training data, card quote: "This model was trained on over 57 million human and mouse cells gathered from over
  800 single-cell RNA sequencing datasets from CellxGene and the Human Cell Atlas." The card lists no individual
  datasets. Its task list contains **no perturbation task**: cell-type, tissue, generation, abstract and gene-set
  tasks only. Exposure goes in `exposure_matrix.csv`.

## Serving, sampling and caps (`configs/models/serving.yaml` `profile_systems.c2s_original_410m`)

| Setting | Value | Source |
|---|---|---|
| engine | vLLM 0.21.0 `/v1/completions` (raw completion, no chat template) | DR-023: production on vLLM despite the parity FAIL |
| `max_model_len` | 8,192 | checkpoint positions |
| decoding | `temperature: 0.0` (greedy), `n: 1`, no stop strings | "upstream greedy (cell2sentence helpers call HF generate without sampling settings)" |
| generation budget | `min(4 × n_genes + 32, max_model_len − prompt_tokens)`, with prompt tokens counted by the server's `/tokenize`; 4,032 at 1,000 genes | tutorial 10 limit |
| too-long prompt | budget < 16 → `finish_reason: prompt_too_long`, empty text | `MIN_NEW_TOKENS` |
| `top_genes` | 1,000 | the sentence length C2S was trained on |
| calibrator | `null` (see Fitted components) | — |

- A per-request seed is derived from (profile key, draw, audit flag) and sent. Under greedy decoding it has no
  effect.
- Draws 1 and 2 are therefore identical to draw 0 up to server batching, and are reported as such.

## Native input mapping per view

The model sees one **cell sentence** built from public inputs only, inside the tutorial-10 template, verbatim
(`TEMPLATE_T10`):

> Given the following cell sentence of {num_genes} expressed genes representing a cell's basal state, predict the
> cell sentence after applying the perturbation: {perturbation}.\nControl cell sentence: {control_cell_sentence}.\n\nPerturbed cell sentence:

- **Control cell sentence.** The matched-control profile's top 1,000 genes, built as follows:
  - Source: the public control asset's `mean_tp10k` pseudobulk, transformed with log1p.
  - Only positive values; highest first; ties broken by upper-case symbol.
  - Symbols are upper-cased; duplicate symbols are kept once.
  - This is a pseudobulk of matched control cells, **not one cell** (DR-006 deviation).
- **Perturbation phrase** (`perturbation_phrase`):

  | Intervention kind | Phrase |
  |---|---|
  | `crispri` | "CRISPRi knockdown of A" (combinations: "A and B") |
  | `crispra` | "CRISPRa activation of A" |
  | `chemical` | "<compound> at <dose:.6g> <unit>" (the compound name alone if there is no dose) |
  | any other kind | not expressible: the condition has no profile |

  As in the tutorial, no targets, pathways or other text are added. Multiple interventions are joined with " and ".

| View | What the model receives |
|---|---|
| `baseline_profile` | one prompt per (condition, control asset): the control sentence of the condition's context plus the phrase. Contrasts and interactions generate each member separately. |
| `metadata_only` | nothing; `unsupported_interface` ("no control profile in this view"). |
| `no_baseline_input` (I, M, S episodes without a profile) | nothing; `unsupported_interface`. |

- Generations are cached by profile key `pe-c2s-profile-1`. The key covers the system, model manifest, control asset
  and its sha256, prompt sha256, decoding and budget constants. The cache is at `<run>/<system>/profiles/` (and
  `audit/`).
- Every family, view and episode that asks about the same condition in the same control context reuses one
  generation.

## Output mapping and readout

1. **Answer text** (`clean_completion`): the first non-empty line, with the final period removed.
2. **Parse** (`parse_sentence`): words are split on whitespace, stripped of ",;" and upper-cased. Words outside the
   universe are counted as `n_unknown`; repeats are counted and dropped. The universe is the control asset's
   distinct upper-case symbols.
3. **Rank model** (`fit_rank_model`): OLS of the control profile's sorted positive log1p values on log10(1 + rank),
   floored at 0. It is fitted per control asset on public input only.
   - The module docstring says it is fitted "on the control profile's own top genes". The code fits **all**
     positive genes of the profile.
4. **Δ̂** (`readout`, `READOUT_VERSION` `pe-c2s-readout-1`, scale `c2s_rank_model_log1p_delta`): for every universe
   gene, Δ̂ = rank-model value at the gene's rank in the predicted sentence − rank-model value at its rank in the
   control sentence. A gene absent from a sentence counts as 0.
   - Copying the control gives Δ̂ = 0 everywhere.
   - A gene in the control sentence but missing from the prediction gets a negative Δ̂.
   - Genes with Δ̂ ≠ 0 are "listed" and ranked by |Δ̂|.
5. **Query readout** (`ProfileEngine`, as for CellGemma): single-condition Δ̂; `context_contrast` vB − vA;
   `interaction` AB − A − B.

   | Prediction kind | Uncalibrated map (calibrator `null`) |
   |---|---|
   | `binary_de` | P(de) = \|v\| / (1 + \|v\|) |
   | `binary_direction` | P(up) = logistic(v) |
   | `direction3` | softmax(2(r − 1), 2(−r − 1), 0), with r = v / ε (ε = the query's equivalence margin) |
   | `numeric_delta`, `signed_rank`, `dose_shape` | from Δ̂ directly, on the C2S scale; no `predicted_effect` is claimed on the query's scale |

6. Profile provenance per condition goes to the parse report and the raw record: key, draw, finish reason, text
   sha256, `n_up`, `n_down`, `n_unknown`, `n_repeats` and the rank-model fit.

## Fitted components

- The **rank model** is refitted per control asset from public input. It is not outcome-fitted.
- **Calibrator: none fitted.** The train-only multinomial-logistic calibrator path exists (`models/calibration.py`,
  `calibrate.py`; output `locks/calibrators/<system>.legacy.v1.json`). `serving.yaml` sets `calibrator: null`, and
  no `locks/calibrators/` directory exists. Any future calibrator is train-split only (5 folds by salted cluster id,
  L2 grid {1e-3, 1e-2, 1e-1, 1}) and would get its own system-config hash.

## Supported and unsupported interfaces

- **Supported** (`capabilities()`): P01–P09 profile kinds (`binary_de`, `binary_direction`, `direction3`,
  `dose_shape`, `numeric_delta`, `signed_rank`), in `baseline_profile` views.
- **`unsupported_interface`** (reported separately, never zeros):
  - I01, I02, M01, M02, M04, S01–S03;
  - `metadata_only` views;
  - intervention kinds other than CRISPRi, CRISPRa and chemical;
  - requests in which no query is readable from a profile ("no query readable from its profiles").
- `configs/tasks.yaml` marks class `c2s_original` I/M and S as `exploratory`. The engine refuses them all. See the
  inconsistencies list in the G7 report.

## Parity and smoke (G5)

HF↔vLLM greedy parity, declared in `configs/models/parity.yaml` `c2s`:
- Setup: 24 parity prompts plus the 3-cell model-card cell-type example. HF job 32003191, vLLM job 32003193, both
  H100.
- Receipt: `$PE/runs/g5-c2s-parity/c2s_original_410m/parity.json` (sha256 `633ccb84…`).
- Outcome `parity_status: failed_list_length_ratio` (DR-023).

| Criterion | Declared | Result | Verdict |
|---|---|---|---|
| `jaccard_top100` (first 100 distinct genes) | mean ≥ 0.80, CI low ≥ 0.70 | 0.939 [0.919, 0.956] | pass |
| `residual_pearson` (Δ̂ over moved genes) | mean ≥ 0.80, CI low ≥ 0.70 | 0.833 [0.783, 0.882] | pass |
| `list_length_ratio` (vLLM / HF sentence length) | [0.85, 1.15] | 0.835 | **FAIL** |
| card cell-type example, exact match | 1.0 | 3/3 identical | pass |

Secondary metrics (report only):
- `exact_text` 0 of 24. The median first divergent gene is position 8.
- All 24 prompts ended `length` at the 4,032-token budget, in both engines.
- HF sentences: median 297 distinct genes (range 100–400). vLLM: median 216.
- HF copy rate (predicted genes that are in the control sentence): mean 0.753, median 0.812.
- The card example answers are identical across engines **but biologically wrong**: A549 and K562 → "kidney loop of
  Henle thick ascending limb epithelial cell."; MCF7 → "luminal epithelial cell of mammary gland." Parity measures
  engine agreement, not correctness.

Consequence:
- Production stays on vLLM, and the criteria are not re-declared. The outcome is recorded in `parity.yaml`
  `c2s_original_410m_outcome`. `run predict` copies it into every predict summary: the G6 pilot summaries (jobs
  32049222, 32064255, 32076111) carry `parity_status: failed_list_length_ratio`.
- An endpoint-level sensitivity (`c2s_endpoint_sensitivity`: 48 dev parents, HF versus vLLM scored endpoints,
  report only) was declared before any output existed. **Not yet measured**: there is no output on disk. It will
  appear under `$PE/runs/` and in the G5 section of `docs/GATES.md`.

## G6 dev pilot

- Run `pilot-g6-20261207`, job 32033264. Summary `$PE/runs/pilot-g6-20261207/predict/c2s_original_410m.32033264.json`;
  report `$PE/reports/pilot_g6/c2s_original_410m/pilot_report.md`.
- System-config hash `fc7b9f0b…`. 956 requests: ok 107, `unsupported_interface` 849, `invalid_output` 0,
  infrastructure errors 0. Live audit 11/11.
- Unsupported by family: I02 210, M01 4, M02 32, M04 304, P01 86, P02 51, S01 52, S02 63, S03 47.
- 52 parse records reached the profile stage but had no readable query (M02 32, P02 12, P01 4, M01 4).

| Draw 0, `baseline_profile` | Episodes | Queries | Mean correct [95% CI] | Balanced acc. | Predicted | Gold |
|---|---|---|---|---|---|---|
| P01 | 56 | 1,652 | 0.862 [0.846, 0.878] | 0.693 | de 210 / not_de 1,442 | de 226 / not_de 1,426 |
| P02 | 21 | 289 | 0.543 [0.459, 0.621] | 0.541 | down 164 / up 125 | down 150 / up 139 |

- These are uncalibrated readouts. They cover 56 of the 60 P01 baseline episodes (1,652 of the 1,715 queries the
  chat systems answer), so they are not directly comparable with chat-system cells.
- All 133 cached profile generations (93 distinct prompts across draws 0–2, in the run's
  `c2s_original_410m/profiles/` cache) ended `length` at the 4,032-token budget.

## Modifications from upstream (deviations)

| Upstream (tutorial 10, `vandijklab/cell2sentence` @6599c9d5) | Here | Why |
|---|---|---|
| control sentence from one cell | from the matched-control pseudobulk (mean tp10k, log1p) | public input is a pseudobulk; DR-006 |
| HF `generate` | vLLM `/v1/completions`, greedy | throughput; parity FAIL on list length is recorded (DR-023) |
| free-text output | read back with a rank model fitted on the control profile, to give Δ̂ | the benchmark needs per-gene effects |
| no calibration | optional train-only calibrator (none fitted) | DR-006; spec §11.4 |

## Known limitations and failure modes

- **Budget saturation.** Every pilot generation hit the 4,032-token budget. The emitted sentence is therefore cut at
  the budget, not where the model would stop. vLLM sentences are shorter than HF's (length ratio 0.835 in parity).
- **Copying.** In HF parity outputs 75 % of predicted genes are control genes. Much of Δ̂ comes from rank shifts and
  from control genes left out of a truncated sentence. Missing genes read as decreases, which can push P02 toward
  `down` (pilot: predicted down 164 versus gold 150 of 289).
- **Exploratory status.** The checkpoint lists no perturbation task (DR-006). Results are reported as exploratory.
- **Greedy draws.** Draws are identical, so per-draw variance is zero by construction.
