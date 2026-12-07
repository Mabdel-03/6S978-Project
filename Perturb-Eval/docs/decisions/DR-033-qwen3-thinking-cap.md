# DR-033 — The Qwen3 thinking-mode generation cap is frozen at 16,384 tokens

Status: accepted (2026-12-07, at G6, dev data only) · Spec: §12.3 / initial engineering caps ("measure completion
rates before locking the new cap"; "no cap can exceed the model's effective context room") · Config:
`configs/models/serving.yaml` `chat_systems.qwen3_{1p7b,8b}_think.max_new_tokens` · Evidence:
`$PE/runs/pilot-g6-20261207` (8,192 cap) → re-run `$PE/runs/pilot-g6-think16k-20261207` (16,384 cap)

## Context
The G6 dev pilot ran the four Qwen3 configurations at the spec's initial engineering caps: 8,192 generated tokens
when thinking, 2,048 when not. Each configuration made 956 requests over P01, P02, I02, M01, M02, M04 and S01–S03.

| Config (cap) | `length_limit` overall | By family | Generated tokens p50 / p90 / p99 |
|---|---|---|---|
| `qwen3_8b_think` (8,192) | 10 / 956 | **S03 9/47 (19%)**, M02 1/32 | 1,924 / 3,782 / 8,192 (capped) |
| `qwen3_1p7b_think` (8,192) | 5 / 956 | S03 3/47, M01 1/4, S02 1/63 | 1,824 / 3,940 / 7,477 |
| `qwen3_8b_nothink` (2,048) | 1 / 956 | M01 1/4 | — |

Every truncated output was read. The 8B outputs truncated on S03 are **reasoning still in progress, not loops**:
- They substitute structural equations and check identifiability candidates.
- Only 4–26% of sentences in the last 6,000 characters repeat.
- None closed `</think>`.

One truncated 1.7B output is a degenerate loop (99% repeated sentences), and one finished thinking and was cut off
inside its JSON.

The pilot prompts peak at 7,584 tokens (M01); every other family is at most 2,076. The served context is 32,768,
Qwen3's native length without rope scaling.

## Decision
1. **Cap.** For both thinking configurations (and the `cellgemma_plus_qwen3_8b*` composites, which use the
   `qwen3_8b_think` block), `max_new_tokens` goes from 8,192 to **16,384**. The reasons:
   - It is double the engineering cap and more than four times the observed p90.
   - With `max_model_len` 32,768 it leaves 16,384 tokens of prompt room. That is more than twice the largest pilot
     prompt, so no cap can push a fixed input into overflow. Overflow would be a protocol or configuration error,
     spec §13.6.
   - It stays below the vendor's suggested 32,768-token output length, which would need rope scaling beyond the native
     context.
   - Non-thinking caps (2,048), Mistral (2,048) and Gemma-4-E4B-it (4,096) are unchanged; none exceeded 1/956.
     *Superseded by DR-035 (same day): under text protocol 2, Mistral M01 truncated 4/4 and Gemma-4 S03 12/47, so
     every non-thinking chat system now shares a cap of 8,192.*
2. **The change is made once.** The thinking pilots are re-run at 16,384 (`pilot-g6-think16k-20261207`, same
   episodes, draws and audit fraction), and the cap is then frozen whatever their completion rates are. A remaining
   `length_limit` is a model-budget failure, counted in every denominator (spec §13.6).
3. **The 8,192 runs are kept, not scored.** Their ledgers stay in `pilot-g6-20261207` as the record of this decision.
   They are not packaged for G6 tables. DGN09 (`reasoning_budget`) will register budget arms as separate system
   configs, rather than reusing these ledgers, so every scored request keeps a declared configuration.

## Consequences
- The thinking and composite system-config hashes change: `qwen3_8b_think` 457e0068… → 0f580fd8…,
  `qwen3_1p7b_think` 1adb6e19… → 84cc1615…, `cellgemma_plus_qwen3_8b` 61f02f98… → db9eb147…. Their request IDs
  change too, so no 8,192-cap response can ever be replayed under the new config. Hashes of non-thinking systems are
  unchanged (checked).
  *Amended by DR-034 (same day): the answer-contract fix changes the text protocol, so the live hashes are
  `qwen3_8b_think` 2aceec95…, `qwen3_1p7b_think` 8438a55f…, `cellgemma_plus_qwen3_8b` 4b92ab0a…; the 16,384-cap
  pilots run under protocol 2.*
- **Cost.** The extra tokens come from the roughly 1% of requests that used to truncate, plus the long tail on S03
  and M01. The pilot re-run measures this before the full-grid budget is derived.
- The composite smoke (`smoke-g5-composite-20261207`) was held while the cap changed and then released, so it runs
  under the new hash.
