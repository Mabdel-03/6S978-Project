# c2s_adapted — train-only tutorial-10 fine-tunes of C2S-Pythia-410M and C2S-Scale-2B (regime `adapted`)

Systems:

| System | Parent | Split profile | Class |
|---|---|---|---|
| `c2s_410m_adapted_legacy` | `c2s_original_410m` | G00 (legacy PerturbQA) | `c2s_original` |
| `c2s_410m_adapted_g02` | `c2s_original_410m` | G02 | `c2s_original` |
| `c2s_2b_adapted_legacy` | `c2s_scale_2b` | G00 | `c2s_scale` |
| `c2s_2b_adapted_g02` | `c2s_scale_2b` | G02 | `c2s_scale` |

All four are regime `adapted`, engine `vllm`, `required: false` (`configs/models/systems.yaml`). Spec §11.4, §3.3.
Decision: DR-024. Incident: `INCIDENT-2026-12-07-adapted-c2s.md` (resolved). Recipe and data:
`configs/training/c2s_adapted.yaml` (schema 1.0.0, split v0.1.0). Code: `training/` (`select.py`, `build_data.py`,
`leakage.py`, `examples.py`, `trainer.py`, `export.py`, `sanity.py`).

## Status (2026-12-07, G6)

| System | Training job | Optimizer steps (eval every) | Dev loss, parent → adapted | GPU-h | Lock (files digest) | G5 | G6 pilot |
|---|---|---|---|---|---|---|---|
| `c2s_410m_adapted_legacy` | 32024798 (L40S) | 4,368 of 4,368 (364), no early stop | 2.053 → 1.336 | 1.9 | `8e3696a9…` | PASS | done (32089410) |
| `c2s_410m_adapted_g02` | 32026580 (L40S) | 6,458 of 6,458 (538), no early stop | 2.117 → 1.296 | 2.83 | `549e3e21…` | PASS | done (32066039, 32088202) |
| `c2s_2b_adapted_legacy` | 32024799 | 4,368 (364) planned | — | — | — | blocked_pending_compute | blocked (DR-048) |
| `c2s_2b_adapted_g02` | 32026582 | 6,458 (538) planned | — | — | — | blocked_pending_compute | blocked (DR-048) |

- **410M.** Both fine-tunes finished, exported and locked. Paths: `$PE/models/adapted/<system>/final/`,
  `export_summary.json` and `final/training_manifest.json`. The best-dev checkpoint was the last step in both cases.
  The dev-only sanity numbers are in the `docs/GATES.md` G5 rows; the receipts are `sanity_dev.json`.
- **2B.** Both jobs have been queued since 2026-12-06 behind the shared per-user GPU QOS and have not started. The
  registry carries `blocked` (DR-048). They join through a G6 addendum after training, lock and sanity.

## Checkpoint, revision and lock

- The **base** is the parent's locked snapshot: C2S-410M @`51f7c9d4…` (lock digest `5409174f…`), or C2S-Scale-2B
  @`5ddf28b8…` (`8ba8ec66…`).
- The **adapted** checkpoint is a local snapshot. It contains `model.safetensors` (the parent's tensor names, shapes
  and stored dtype: Pythia float32, Gemma-2 bfloat16; best-dev-loss weights) and the parent's config, generation
  config and tokenizer files, byte-identical. Its lock is written by `models.resolve.lock_snapshot` at export.
- **Step-0 identity**: before training, the exported step-0 weights must equal the parent's tensors bit for bit.
  This was checked in the CPU smoke for both architectures.

## Training data and fitted components (train-only provenance)

Everything in the fine-tune is fitted on train arms. Selection uses dev arms only; test is never read.

| Profile | Train arms × resamples = examples | By source | Early-stopping dev arms | Test nodes held out | `data_sha256` |
|---|---|---|---|---|---|
| G00 | 2,184 × 16 = 34,944 | D02 25,792; D03 9,152 | 128 (of 384) | 4,181 | `2e667c3a…` |
| G02 | 12,915 × 4 = 51,660 | D02 36,160; D03 8,172; D06 6,384; D04 860; D05 84 | 128 (of 2,734) | 2,598 | `6ba810ec…` |

- **Data version** `pe-c2s-adapt-data-1`, at `$PE/models/adapted/_data/pe-c2s-adapt-data-1/{G00,G02}/`, with a
  manifest of per-arm seeds and cell counts, example-list sha256, read-ledger hash and leakage-check hash.
- **Example**: (TEMPLATE_T10 prompt with the control sentence → target sentence + EOS). Both are top-1,000-gene
  pseudobulk sentences:
  - control: ≤ 2,000 random matched-control cells;
  - target: a random 80 % of the arm's cells;
  - resamples are seeded.
- **G00 selection**: single-target CRISPRi D02/D03 arms. An arm is excluded if its target-identity component
  touches any PerturbQA test target, or if it is an unresolved test symbol or shares a hardened lineage component
  with a held-out node. Only PerturbQA train targets of the arm's own cell line are kept, and dev carve-out targets
  become early-stopping arms.
- **G02 selection**: `train` nodes of the G02 assignment; `dev` nodes for early stopping. 28 mixed-modality training
  arms are excluded because no engine phrase exists for them.
- **Leakage machine check** (`training/leakage.py`; a violation is a hard stop with exit 3):
  - L1: train arms are `train` and early-stopping arms are `dev`;
  - L2: no test node;
  - L3: no held-out target component or symbol;
  - L4: no shared lineage component;
  - L5: train and dev are target-disjoint;
  - L6: every read lies inside a selected arm, and controls are control rows of the arm's context.

  The control arithmetic must reproduce each public control asset bit for bit. Both profiles passed with 0
  violations. The first L6 failure was a checker false positive: a control read spanning two adjacent control
  constructs (the INCIDENT, resolved).
- **Calibrator**: none. `serving.yaml` sets `calibrator: null` for all four.

## Recipe (`recipe` block; upstream tutorial 10 at `vandijklab/cell2sentence` @6599c9d5, read, not executed)

| Setting | Value |
|---|---|
| objective | causal LM loss on response tokens + EOS only (prompt labels −100) |
| optimizer | AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0 |
| learning rate | 1e-5, cosine schedule, 0 warmup |
| epochs | 1 |
| batch | micro-batch 1 × accumulation 8 (effective 8), no padding, token-weighted loss |
| gradient clip | 1.0 |
| precision | fp32 master weights, bf16 autocast |
| shuffle seed | 1234 |
| early stopping | dev loss on 128 dev arms every max(50, total // 12) steps, plus step 0 and the end; patience 3; export the best-dev-loss weights |
| attention / memory | 410M `sdpa`; 2B `eager` with gradient checkpointing |
| checkpointing | full state every 30 min and on SIGTERM; resumable |

## Native input mapping, output mapping, readout (inference)

These are **identical to the parent**, so any difference from the parent is the fine-tune:
- tutorial-10 prompt; 1,000-gene matched-control pseudobulk sentence; CRISPRi, CRISPRa and chemical phrases;
- greedy decoding, `max_model_len` 8,192, budget 4,032 at 1,000 genes;
- first-line parser, rank-model Δ̂ and `ProfileEngine` maps.

Views: `baseline_profile` only. `metadata_only` and profile-less views are `unsupported_interface`. See
`c2s_original_410m.md` for the full mapping.

## Supported and unsupported families; evaluation scope

- Supported: P01–P09 profile kinds. Unsupported: I01, I02, M01, M02, M04, S01–S03 and `metadata_only`.
- **Scope (DR-024)**: each system is evaluated **only on its own profile's test split** (`*_legacy` → G00,
  `*_g02` → G02). It is reported in a separate `adapted` table, never pooled with frozen systems.
  - `run predict` (`cli.py`) has no `split_profile` check for adapted systems. The restriction rests on the run plan
    and on the analysis.
- **Exposure**: `exposure_confirmed` for every training arm in its data manifest, on top of the parent's exposure.
  Early-stopping arms are selection-exposed.

## Parity and smoke

- **Engine parity**: none is declared for adapted systems. They are served exactly like the parent, and the parents'
  HF↔vLLM verdicts apply as context only: 410M `failed_list_length_ratio`, 2B `passed`.
- **Dev-only sanity** (declared before any output; `sanity` block): **not yet measured**.
  - Setup: 32 dev arms, greedy HF bf16 batches of 8, adapted versus frozen parent.
  - Metrics:
    - valid rate (≥ 100 in-universe genes and ≤ 20 % unknown or repeated words);
    - exact copy and near copy (≥ 95 % of the first 100 genes at the control's rank);
    - stop rate;
    - top-100 Jaccard and readout Pearson against the full-arm truth;
    - the model-card cell-type example.
  - It will be written to `$PE/models/adapted/<system>/sanity_dev.json`.
- **Pre-GPU CPU smoke** (scratch only; DR-024): both architectures passed:
  - step-0 dev eval and bit-identical step-0 export;
  - one step, deadline checkpoint and exit 75;
  - resume and final eval;
  - best-weight export.

  A unit test checks that the trainer loss equals the HF causal-LM loss with the prompt masked.

## G6 dev pilot

The pilot used the `all15` plan scoped to each system's own split profile (DR-024; `scoped_plan` reads the plan's
per-family files, DR-048 §3). It ran in `pilot-g6-20261207` on draw 0, plus draws 1–2 on the multi-draw subset, with a
2% live audit.

| System (config) | Job | Requests | `ok` | `unsupported_interface` | Infra errors | Live audit |
|---|---|---|---|---|---|---|
| `c2s_410m_adapted_legacy` (`c8495879`) | 32089410 | 244 (P01 164, P02 80) | 107 | 137: 122 `metadata_only` view; 15 K562-Set `baseline_profile` (readouts are cluster names, as for the frozen parent) | 0 | 6 compared, clean |
| `c2s_410m_adapted_g02` (`876b14bb`) | 32066039 | 392 (P03 68, P04 24, P07 2, P08 4 `ok`; I02 and P05 unsupported) | 98 | 294 | 0 | 14 compared, clean |
| `c2s_410m_adapted_g02` (`876b14bb`) | 32088202 (P06, DR-048 §3) | 20 | 20 | 0 | 0 | none selected |

Packaging:
- `legacy` was packaged on `v0.1.0-legacy-r2`.
- `g02` was packaged on `v0.1.0-core-b` and `-core-d`. Its `core-a` and `core-c` receipts are unsupported-only
  (`classification.json`).

Each system answers only in its own profile's cells. The other cells are declared out of scope in the G6 matrix and
are not failures.

## Modifications from upstream (DR-024 "Deviations")

| Upstream tutorial 10 | Here | Why |
|---|---|---|
| single-cell sentences, one random control cell per perturbed cell | pseudobulk sentences (control ≤ 2,000 matched cells, target 80 % of the arm), seeded resamples | the inference input is a pseudobulk control asset; the scored answer is arm-level |
| `top_k_genes` 200 | 1,000 | `c2s.TOP_GENES`, the inference sentence length |
| global control pool | matched controls (same context; sci-Plex3 plates) | equals the public control asset |
| micro-batch 2 × accumulation 4, padded | micro-batch 1 × accumulation 8, unpadded, token-weighted | ~6.7k-token sequences; same effective batch |
| response tokenized with special tokens | without special tokens (EOS appended) | Gemma's tokenizer would put a `<bos>` inside the sequence |
| eval every 50 steps, `max_steps` 500, no early stopping | 1 epoch; dev-loss early stopping (patience 3) | dev is the only selection signal |
| HF `Trainer`, transformers 4.x, saved fp32 | own loop (transformers 5.23, torch 2.11), saved in the parent's dtype | same optimizer, schedule and precision |
| Gemma-2 default attention | `eager` (410M: `sdpa`) | transformers 5.23 `sdpa` refuses Gemma-2 logit soft-capping |
| — | gradient checkpointing for 2B | memory; numerically identical |

## Known limitations

- **Copying is a strong trivial answer.** Control and target sentences share 92 % of their top-100 genes on average
  (DR-024). The sanity file reports copy rates explicitly.
- **G00 versus G02 are not comparable cohorts.** They differ in train arms (2,184 versus 12,915), sources and
  resamples, and each is scored only on its own test split.
- **No exact-parent control for the 2B line.** The Gemma-2 parents are `blocked_license`.
- **The parent's budget saturation carries over.** If the fine-tune does not teach the model to stop, generations
  will still hit 4,032 tokens. This is not yet measured.
