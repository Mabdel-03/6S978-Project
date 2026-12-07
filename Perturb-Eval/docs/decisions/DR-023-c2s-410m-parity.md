# DR-023 — C2S-Pythia-410M HF↔vLLM parity failed one declared bound; production stays on vLLM with the status on every row

Status: accepted (2026-12-07) · Scope: `c2s_original_410m` (G5) · Criteria: `configs/models/parity.yaml` `c2s`
(declared before the runs) · Receipt: `$PE/runs/g5-c2s-parity/c2s_original_410m/parity.json` (sha256 `633ccb84…`)

## Result (jobs 32003191 HF reference / 32003193 vLLM 0.21; both H100, greedy, same 24 perturbation prompts)
| Criterion | Declared | Observed | Verdict |
|---|---|---|---|
| Card example (3 cells, cleaned cell-type answer identical) | 1.0 | 3/3 | pass |
| `jaccard_top100` (first 100 distinct genes) | mean ≥ 0.80, CI lower ≥ 0.70 | 0.939 [0.919, 0.956] | pass |
| `residual_pearson` (Δ̂ over genes moved in either engine) | mean ≥ 0.80, CI lower ≥ 0.70 | 0.833 [0.783, 0.882] | pass |
| `list_length_ratio` (mean genes vLLM / HF) | [0.85, 1.15] | **0.835** | **fail** |

**Overall verdict: FAIL.** The bound is not re-declared and the receipt stays FAIL (the DR-020 precedent).

## Cause (checked before deciding; no hard stop)
- **No served-config difference.**
  - The checkpoint's `generation_config.json` has no sampling or repetition controls: eos = bos = 0 and `use_cache: false`.
  - Both engines decode greedily with the same token budget.
  - HF runs without a KV cache. That path is slower (72 s/prompt) but mathematically equivalent.
  - So the hard-stop condition "served config ≠ declared" is not met.
- **Every prompt in both engines stops at the 4,032-token cap** (`finish_reason=length`). Greedy text first diverges at
  a median of the 8th gene. After that, the sentence drifts and degenerates differently in each engine: repeated
  genes, pseudogenes, and run-on ribosomal blocks. Per-prompt gene counts then range from 97 to 400 *in both
  directions* (for example 207→100 and 102→299). The list-length gap is therefore post-divergence degeneration under
  bf16 numerics, not a systematic serving bias. The first 100 genes, which matter most for rank endpoints, agree at
  0.94.

## Decision
1. Production for `c2s_original_410m` runs on vLLM. Every raw record, parse report and summary row carries
   `parity_status: failed_list_length_ratio` (`parity.yaml` `c2s_original_410m_outcome`), and every table footnotes it.
   This system's frozen perturbation use is already `exploratory` (DR-006).
2. **Endpoint-level sensitivity**, declared in `parity.yaml` `c2s_endpoint_sensitivity` before any of its outputs
   exist. HF and vLLM regenerate 48 salted-hash dev parents, and the scored endpoints derived from each are compared:
   - direction3 call agreement;
   - Δ̂ Pearson over moved genes;
   - top-100 Jaccard;
   - length ratio.

   This is reported next to the main results and never changes the verdict.
3. The Scale-2B and Scale-27B checkpoints get their own verdicts against the same unchanged criteria, on matched GPU
   types: L40S for 2B, H200 for 27B.

## Consequences
- Tail-of-list genes (control ranks beyond about 100) carry engine-dependent dropout in Δ̂. Analyses that depend on
  them, such as P04 numeric profiles, are footnoted. Rank endpoints in the top 100 are the more stable read-out.
- HF production would cost about 100 GPU-h per checkpoint for 410M alone and is out of budget for 27B, so the HF
  engine is used only for parity and the sensitivity subset.

## Amendment (2026-12-07, G6): 27B parity on the production GPU type (H100), not H200

Item 3 set the 27B verdict on H200. "Matched GPU type" means that HF and vLLM run on the same GPU type. Production
should also be that type, so the verdict describes what is served.
- The 27B is served on H100 80GB: G6 pilot jobs 32064095 and 32085426 on `ou_bcs_high`, bf16, `max_model_len` 8192.
  It was never served on H200.
- The parity jobs requested H200 and found no allocation in a day.
- The HF reference runs at batch 1 over 24 prompts, so the 27B (about 54 GB of bf16 weights plus about 3 GB of KV
  cache for one 8k sequence) fits on an 80 GB H100.

The 27B parity jobs (HF 32003197, vLLM 32003198) therefore run on H100, with the criteria unchanged. Both jobs record
the GPU in their logs and receipts. The C2S card's earlier "27B is not served on smaller GPUs" was wrong and is
corrected.
