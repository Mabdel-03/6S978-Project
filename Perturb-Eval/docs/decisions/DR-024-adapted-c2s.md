# DR-024 — Adapted C2S: train-only fine-tunes of the C2S parents in the benchmark's own protocol

Status: accepted (2026-12-07) · Scope: `c2s_410m_adapted_legacy`, `c2s_410m_adapted_g02`, `c2s_2b_adapted_legacy`,
`c2s_2b_adapted_g02` (regime `adapted`, separate tables; `configs/models/systems.yaml`) · Config:
`configs/training/c2s_adapted.yaml` (every value fixed before any adapted output existed) · Code:
`src/perturb_eval/training/` · Job script: `slurm/pe_train_c2s.sbatch` · Tests: `tests/unit/test_g5_adapted_c2s.py`

## Why
The frozen C2S parents are scored as exploratory (DR-006, DR-023). A parent decoding our tutorial-10 prompt degenerates
until the 4,032-token cap. The question this answers: does the published C2S perturbation fine-tuning recipe, run
only on training data, make the models usable on our tasks? The adapted systems are reported in their own tables and
are never pooled with frozen or native results.

## Recipe (upstream cell2sentence tutorial 10 at commit 6599c9d5, read only; never executed)
- **Prompt.** `models.c2s.TEMPLATE_T10` verbatim: the exact string the C2S engine sends, built by `c2s.build_prompt`.
- **Phrase.** `c2s.perturbation_phrase` on the intervention exactly as the task builders write it:
  - sorted HGNC targets, written as HGNC approved symbols;
  - "CRISPRi knockdown of A and B" / "CRISPRa activation of A";
  - chemicals as "<compound> at <dose:.6g> nM".

  Arms of unsupported (mixed) modality are skipped.
- **Response.** The perturbed sentence + `"."` (tutorial `answer_template`) + EOS. Loss is on the response tokens only
  (`loss_on_response_only`): prompt labels are masked.
- **Control sentence.**
  - Take a random subset of the arm's MATCHED control cells: same store and context, and for sci-Plex3 the same
    plates.
  - Size: `min(n, 2,000)` cells.
  - Pseudobulk with the public control assets' arithmetic: z = float32 log1p TP10k; mean_tp10k = mean(expm1(float64 z))
    cast to float32.
  - Then `c2s.control_sentence`: top 1,000 genes, ties broken by symbol.
- **Target sentence.** The same rule on a random `ceil(0.8 n)` of the arm's cells.
- **Draws.**
  - Each draw is keyed by SHA-256(salt, profile, node, resample) through Philox.
  - The example list is therefore a pure function of the selection and the canonical stores.
  - Resamples per training arm: G00 16, G02 4. This gives a similar number of optimizer steps, since G00 keeps far
    fewer arms.
- **Optimiser.**
  - AdamW (0.9, 0.999, 1e-8), weight decay 0, lr 1e-5.
  - Cosine schedule, no warmup, 1 epoch.
  - Effective batch 8; grad-norm clip 1.0.
  - fp32 master weights with bf16 autocast.
  - Fixed data order (Philox permutation, seed 1234).
- **Early stopping (dev only).**
  - Dev loss is the token-weighted mean cross-entropy on 128 dev arms chosen by salted hash (1 draw each).
  - It is evaluated at step 0 (the frozen parent), then every `max(50, total // 12)` steps, and at the end.
  - Training stops after 3 evaluations without a new best.
  - The exported weights are the best-dev-loss evaluation.
- **Budget.**
  - The response must fit the inference generation budget `c2s.max_new_tokens` (4 × genes + 32, capped by the
    8,192-token context).
  - A response over budget would drop whole trailing genes; every drop is counted in the training manifest.
  - Prompt (~3.3k tokens) + response (~3.3k) ≈ 6.7k < 8,192, so no truncation is expected. Observed drops are listed
    under Results.

## Deviations from tutorial 10 (each deliberate; nothing in the inference protocol was changed)
| Upstream | Here | Why |
|---|---|---|
| single-cell sentences, one random control cell per perturbed cell | pseudobulk sentences of random cell subsets (control ≤ 2,000 matched cells, target 80% of the arm), several seeded resamples per arm | the benchmark's inference input is a pseudobulk control asset and the scored answer is an arm-level profile |
| `top_k_genes` 200 ("normally would use full cell sentence") | 1,000 | `c2s.TOP_GENES`, our inference sentence length |
| global control pool | matched controls (same context; sci-Plex3 plates) | = the public control asset of the arm |
| padded micro-batches of 2 × accumulation 4 (HF `Trainer` loss normalisation) | micro-batch 1 × accumulation 8, no padding, token-weighted mean over the effective batch | ~6.7k-token sequences; same effective batch of 8 sequences |
| response tokenized with default special tokens | response without special tokens (EOS appended) | Gemma's tokenizer adds `<bos>` on every call. Upstream would put a BOS token inside the sequence that inference never produces. Pythia is unaffected |
| eval every 50 steps on ≤ 500 samples, no early stopping, `max_steps` 500 ("shortened for tutorial purposes") | 1 epoch; dev loss on 128 dev arms every max(50, total/12) steps; best-dev-loss weights, patience 3 | dev is the only selection signal; test is never touched |
| HF `Trainer` (transformers 4.x), weights saved in the loaded dtype (fp32) | own loop (transformers 5.23, torch 2.11); saved in the parent's stored dtype (Pythia float32, Gemma-2 bfloat16) | same optimizer, schedule and precision. Saving in the parent's dtype keeps the snapshot the parent's format; serving is bf16 for both |
| Gemma-2 attention: transformers 4.x default | `eager` (410M: `sdpa`) | transformers 5.23 `sdpa` refuses Gemma-2 logit soft-capping; eager is exact |
| — | Gemma-2 2B with gradient checkpointing | memory; numerically identical |

## Train-only selection (leakage-critical)
- **G02** (`split_profile` G02, split v0.1.0):
  - training arms = `train` nodes of the G02 assignment; early stopping = `dev` nodes;
  - G02 must be built and pass its audits;
  - `test` nodes are never read.
- **G00** (legacy PerturbQA). Candidate arms are single-target CRISPRi D02/D03 arms (K562 essential + genome-wide,
  RPE1, HepG2, Jurkat). An arm is EXCLUDED if any of these holds:
  - its target's target-identity component (readthrough constituents included) contains a target in ANY PerturbQA
    subset's TEST split;
  - its symbol is an unresolved PerturbQA test symbol;
  - it shares a hardened material-lineage component with a held-out node (derived PerturbQA rows; essential↔GWPS
    near replicates).

  Of the remaining arms:
  - an arm whose target is in the legacy dev carve-out (`tasks.legacy.dev_perts`, per subset and kind) is an
    early-stopping arm when that carve-out is its own cell line's, and unused otherwise;
  - every other arm is a training arm only if its target is a PerturbQA TRAIN target of its own cell line.
- **Arm rule.** The primary QC-passing construct of the condition; else the QC-passing construct with the most cells
  (ties by construct id).

## Leakage machine check (`training/leakage.py`; any violation = HARD STOP + INCIDENT record, exit 3)
- **L1.** Every training arm is `train` (`SupportPolicy` purpose `fit`). Every early-stopping arm is `dev` (purpose
  `select`).
- **L2.** No training or early-stopping arm is a test node.
- **L3.** No training or early-stopping target is in a held-out target-identity component (G00: also no unresolved
  held-out symbol).
- **L4.** No shared hardened material-lineage component with a held-out node.
- **L5.** Training and early-stopping arms are target-disjoint.
- **L6** (after reading). Every treated read lies inside a selected arm. No read overlaps a held-out condition's rows.
  Control reads are control-construct rows of the arm's context.

L1–L5 run on metadata BEFORE any cell is read. The private-read guard covers outcomes, labels, gold, releases and
task privates. Every path is opened with purpose `fit_train`. The control path is also checked against inference:
for every context, the full matched-control pool through the training arithmetic must equal the public control
asset's `mean_tp10k` bit for bit.

The data manifest (`$PE/models/adapted/_data/pe-c2s-adapt-data-1/<profile>/manifest.json`) records:
- per-arm draws (seeds, cell counts);
- the SHA-256 of the canonical example list per partition;
- the read-ledger hash;
- the leakage-check hash.

The trainer refuses data whose leakage check did not pass, or whose hashes differ from the manifest.

**Incident (resolved).** `INCIDENT-2026-12-07-adapted-c2s.md`: the first smoke builds tripped L6 with a checker
false positive. A control read spanning two adjacent control constructs was flagged. No held-out row was read; the
fix and the evidence are in the incident record.

## Exposure statement
An adapted system is evaluated ONLY on the test split of its own profile:
- `*_legacy` → G00;
- `*_g02` → G02.

It is `exposure_confirmed` for every training arm listed in its data manifest (and the early-stopping arms are
selection-exposed). It is never scored on another profile's test split, and never pooled with frozen or native
systems.

## Outputs
- **Weights.** `$PE/models/adapted/<system>/final/`, read-only:
  - `model.safetensors` (the parent's tensor names, shapes and dtype; best-dev-loss weights);
  - the parent's config, generation config and tokenizer files, byte-identical;
  - `training_manifest.json`.
- **Lock.** `locks/models/<system>.json`, in the existing lock format, written by `models.resolve.lock_snapshot`.
  `revision` = files digest; `regime: adapted`; `parent_system`.
- **Serving.** `models.manifest.serve_spec` / `verify_snapshot` work on the local snapshot unchanged; no manifest code
  change. Serving needs a `profile_systems` block per adapted system in `configs/models/serving.yaml` (orchestrator).
- **Step-0 identity.** Before training, the exported step-0 weights must equal the parent's tensors bit for bit. This
  proves the transformers-5 name mapping (`embed_out` ↔ `lm_head`) and the dtype round trip.
- **Dev-only sanity.** `$PE/models/adapted/<system>/sanity_dev.json`: 32 dev arms, greedy HF bf16, adapted vs frozen
  parent. Metrics: valid, exact copy and near copy of the control, stop rate, top-100 Jaccard and readout Pearson to
  the full-arm truth. Plus the model card's cell-type example. No test evaluation.

## Results

### Training data (`$PE/models/adapted/_data/pe-c2s-adapt-data-1/<profile>/`; leakage check passed, 0 violations)
| Profile | Train arms × draws = examples | Early-stopping (dev) arms | Test nodes held out | Held-out target components | `data_sha256` |
|---|---|---|---|---|---|
| G00 | 2,184 × 16 = 34,944 | 128 (of 384) | 4,181 | 1,224 | `2e667c3a0dea298c…` |
| G02 | 12,915 × 4 = 51,660 | 128 (of 2,734) | 2,598 | 1,417 | `6ba810ecaad30bfc…` |

- **G00 exclusions:**
  - 8,238 arms whose target is not a PerturbQA train target of their cell line;
  - 612 dev-carve-out targets of another cell line.
- **G00 train examples by source:** D02 25,792; D03 9,152.
- **Read ledger:** 20,941 row ranges, none in a held-out condition.
- **Control path:** for every context, the full matched-control pool reproduced the public control asset bit for bit.
- **G02 exclusions:** 28 training arms of mixed modality (no engine phrase).
- **G02 train examples by source:** D02 36,160; D03 8,172; D06 6,384; D04 860; D05 84.
- **G02 read ledger:** 40,786 row ranges, none in a held-out condition.
- **G02 token lengths** (100 examples per source): longest sequence 6,975 (Pythia) / 6,936 (Gemma); no gene dropped,
  no example skipped.
- **G00 dev carve.** After the shared `tasks.legacy.dev_union_by_cell` landed (2026-12-07), it was checked to equal
  our per-cell-line dev carve: every symbol resolved, identical HGNC sets. None of the 2,184 G00 training arms touches
  a dev-union target, component or symbol of ANY cell line. `select.legacy_partitions` now asserts this equality on
  every run.
- **Token lengths** (sample of 300 G00 examples):

  | Model | Prompt (median / max) | Response + EOS (median / max) | Longest sequence |
  |---|---|---|---|
  | Pythia | 3,415 / 3,429 | 3,372 / 3,418 | 6,839 |
  | Gemma | 3,348 / 3,374 | 3,302 / 3,363 | 6,733 |

  The budget was 4,032 on every example, so no gene was dropped and no example was skipped.
- **Control vs target.** The control and target sentences share 92% of their top-100 genes on average. Copying the
  control is therefore a strong trivial answer, and the sanity check reports copy rates explicitly.

### Systems
| System | Data | Planned optimizer steps (eval every) | GPU (requested) | Job | Status 2026-12-07 |
|---|---|---|---|---|---|
| `c2s_410m_adapted_legacy` | G00 | 4,368 (364) | L40S, mit_preemptable / mit_normal_gpu | 32024798 | queued |
| `c2s_410m_adapted_g02` | G02 | 6,458 (538) | L40S, mit_preemptable / mit_normal_gpu | 32026580 | queued |
| `c2s_2b_adapted_legacy` | G00 | 4,368 (364) | H200, mit_preemptable / mit_normal_gpu | 32024799 | queued |
| `c2s_2b_adapted_g02` | G02 | 6,458 (538) | H100, mit_preemptable / ou_bcs_normal | 32026582 | queued |

Each job writes these when it finishes; the numbers are not reported here until they exist:
- `$PE/models/adapted/<system>/export_summary.json`: best step, best and parent dev loss, steps, GPU-h;
- `final/training_manifest.json`: full curve and compute segments;
- `sanity_dev.json`: adapted vs parent on 32 dev arms, plus the card example.

**Pre-GPU verification (CPU smoke, scratch only).** Both architectures (Pythia-410M and Gemma-2-2B) passed:
- a step-0 dev eval;
- the step-0 export bit-identical to the parent;
- one optimizer step, then a deadline checkpoint and exit 75;
- resume at step 1, step 2 and the final eval;
- best-weight export with the parent's tensor names, shapes and dtype.

The sanity path also ran end to end on 2 arms. With parent weights standing in for the adapted model, the card
example reproduced the parent's HF answers exactly. A unit test checks that the trainer's loss equals the HF
causal-LM loss with the prompt labels masked.
