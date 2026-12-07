# DR-004 — CellGemma vLLM parity failed one declared bound; production generations use the HF reference engine

Status: accepted (2026-12-07) · Scope: `cellgemma_e4b` and every system that reads its profiles
(`cellgemma_plus_qwen3_8b*`) · Criteria: `configs/models/parity.yaml` `cellgemma_e4b`, declared before any parity
output · Receipt: `$PE/runs/g5-cellgemma-parity/cellgemma/parity.json` (sha256 `87cd07aa…`) · Outcome block:
`parity.yaml` `cellgemma_e4b_outcome` · Code: `configs/models/cellgemma.yaml` (`generation_engine`),
`services/cellgemma_engine.py`, `engines/cellgemma_hf.py generate`, `cli.py run cellgemma-hf-plan`,
`slurm/pe_cellgemma_prod.sbatch` · Tests: `tests/unit/test_g5_cellgemma_hf_prod.py`

## Context
The plan made the vLLM k_norm overlay the production engine for CellGemma only after HF-vs-vLLM distributional
parity on 50–100 parents. If parity failed, HF production was the declared fallback. Both sides sampled the same 72
profile prompts twice:
- HF reference: `engines/cellgemma_hf.py prompts`, bf16, batch 8, job 32018557, H100.
- vLLM 0.21 overlay: job 32017261, H100.

The prompts cover 12 each of k562, rpe1, hepg2, jurkat, norman and sciplex.

## Result

| Criterion | Declared | Observed | Verdict |
|---|---|---|---|
| `signed_jaccard`: D = cross − within-HF, CI lower bound ≥ −0.05 | ≥ −0.05 | D 0.000 [−0.026, 0.024] | pass |
| `residual_pearson` | ≥ −0.05 | D −0.017 [−0.044, 0.010] | pass |
| `signed_top50` | ≥ −0.05 | D −0.019 [−0.041, 0.005] | pass |
| finish_length rate, \|vLLM − HF\| | ≤ 0.05 | \|0.368 − 0.3125\| = **0.056** | **fail** |
| unknown-token rate, \|vLLM − HF\| | ≤ 0.02 | 0.0035 | pass |
| list-length ratio, vLLM / HF | [0.85, 1.15] | 1.100 | pass |

**Overall verdict: FAIL.** The bound is not re-declared and the receipt stays FAIL (the DR-020 and DR-023 precedents).

Descriptive context, reported but not used to decide:
- **Truncation gap.** The paired prompt-level bootstrap CI of the gap is [−0.014, 0.132]. Taken alone, the gap is
  compatible with sampling noise.
- **Output length.** vLLM outputs are longer: 4,140 vs 3,667 completion tokens on average, 486 vs 405 repeated
  genes per output, and 1,538 vs 1,398 listed genes.
- **Self-consistency.** vLLM draws are less consistent with each other than HF draws on every metric:

  | Metric | Within HF | Within vLLM |
  |---|---|---|
  | signed Jaccard | 0.363 | 0.348 |
  | residual Pearson | 0.421 | 0.380 |
  | Δ̂ Pearson over the universe | 0.677 | 0.637 |
  | signed top-50 | 0.488 | 0.458 |

  Each difference is small, but they all point the same way: a slightly more diffuse sampling distribution. Possible
  causes are the sampler implementation or the overlay's placeholder k_norm weights. The cross-engine D stays inside
  tolerance.
- **Card example.** The card example reproduces in HF. The card-vs-numpy reconstruction differs by at most 1.4e-6 in
  float32 and 3.6e-15 in float64.

## Decision
1. **Production engine.** Production CellGemma generations use the **HF reference engine**, the same `_generate`
   code that produced the parity reference (bf16, transformers-native sampling, T 0.7 plus the checkpoint's top-k 64 /
   top-p 0.95, 8,192 new tokens, eos `<eos>`/`<turn|>`). `configs/models/cellgemma.yaml` declares
   `generation_engine: hf_batch`. The vLLM CellGemma engine serves nothing that is scored. Unlike DR-023 (C2S-410M
   stayed on vLLM: about 100 GPU-h of HF production for a system whose perturbation use is already exploratory), the
   fallback here was declared in advance and is affordable. The parity reference measured about 37 s per generation
   at batch 8, so roughly 5k parents need about 50 H100-h. CellGemma is a required, non-exploratory system.
2. **Three phases.**
   - **Plan (CPU).** `perturb-eval run cellgemma-hf-plan` takes the same selection arguments as `run predict`. It
     builds the same requests with the same live-audit selector, and drives the real engine through a collecting
     runtime. Every profile generation (and audit regeneration) the predict run will read, and that is not yet
     cached, goes to `runs/<run>/cellgemma/plans/hf_needed.<tag>.jsonl`. The input is public episodes only. Nothing
     is generated or written to the cache.
   - **Generate (GPU).** `slurm/pe_cellgemma_prod.sbatch RUN TAG` runs `engines/cellgemma_hf.py generate`:
     - the snapshot is verified against the lock (a mismatch is a hard stop);
     - rows are batched by prompt length;
     - each record is written once, atomically, to the runtime's exact cache path;
     - the job is requeue-safe and shardable.
   - **Predict (CPU).** `run predict --system cellgemma_e4b` runs with no server. The runtime is cache-only: a missing
     profile is `EngineUnavailable`, an infrastructure error with no reward, never a degraded answer. Packaging is
     unchanged (DR-003).
3. **Identity.**
   - The engine is part of every non-vLLM profile key (`"engine": "hf_batch"`). The parity and smoke caches therefore
     keep their keys, and an HF and a vLLM record can never be confused. A cached record whose `engine` differs from
     the runtime's is refused. Records written before the field existed count as vLLM.
   - The CellGemma system config hashes `hf-cellgemma` with the HF generator's file sha256 and the batch settings,
     instead of the vLLM overlay and defaults. Every request ID therefore differs from any vLLM-era ID.
   - The composite's tool config follows the declared engine.
   - The predict summary records `generation_engine` and the parity outcome.
4. **Seeds and reproducibility.** The batch seed is the sha256 of the sorted (key, draw, audit) members, recorded on
   every record with the batch membership. Regeneration is distributionally equivalent but not bitwise reproducible
   (bf16 batching, padding). The stored record is the result of record, and the ledger replays it exactly. The live
   audit regenerates 2% of requests into `audit/` with their own batch seeds, through the same generator.
5. **Gemma-4-E4B-it parent (DR-027).** When the exact parent runs CellGemma's profile protocol, it uses the same HF
   generator, so that parent and child differ only in weights. Its chat QA stays on vLLM like every other chat system.
   *Status (2026-12-07):* that protocol is not implemented for the parent. The profile runtime is keyed to
   CellGemma's manifest and decoders, so DR-027 records it as `not_implemented`. This item applies only if the
   protocol is implemented later.

## Consequences
- **Every generation planned before this decision is void for scoring.** No production or pilot CellGemma generation
  existed. The composite-smoke jobs (32019091/92/94/96) read a vLLM-generated smoke cache. They were held and are
  re-run against an HF tool cache.
- **Calibration.** The train-only calibrator (DR-016 item 6) is fitted on HF generations of training perturbations.
- **Throughput.** It is planned from the measured 37 s per generation per H100 at batch 8. Generation shards run on
  preemptible partitions.
