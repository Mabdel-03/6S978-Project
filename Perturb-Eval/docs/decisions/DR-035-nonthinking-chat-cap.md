# DR-035 — Non-thinking chat systems share one generation cap of 8,192 tokens

Status: accepted (2026-12-07, at G6, dev data only, before any test-partition prediction) · Spec: §12.3 / initial
engineering caps ("measure completion rates before locking the new cap"; "no cap can exceed the model's effective
context room"), §13.6 (`length_limit` is a model failure only under an adequate protocol) · Config:
`configs/models/serving.yaml` `chat_systems.{qwen3_1p7b_nothink, qwen3_8b_nothink, mistral_7b_instruct_v0p2,
gemma4_e4b_it}.max_new_tokens` · Evidence: `$PE/runs/pilot-g6-20261207` (text protocol 2, DR-034),
`$PE/reports/pilot_g6/budget/budget.partial.{json,md}`

## Context
DR-033 raised the Qwen3 thinking cap to 16,384 and left the non-thinking caps unchanged (Qwen3 no-think 2,048,
Mistral-7B-Instruct-v0.2 2,048, Gemma-4-E4B-it 4,096). It used the evidence then available: Qwen3 no-think hit the
cap once in 956 requests. The protocol-2 pilots, which use the same 956 requests per system, now include Mistral and
Gemma-4:

| System (cap) | `length_limit` | Where | Longest compliant output elsewhere |
|---|---|---|---|
| `qwen3_8b_nothink` (2,048) | 0 / 956 | — | 1,617 (M01) |
| `qwen3_1p7b_nothink` (2,048) | 3 / 956 | I02 3/210 | — |
| `mistral_7b_instruct_v0p2` (2,048) | 8 / 956 | **M01 4/4 (100%)**, I02 3/210, M04 1/304 | 1,489 (S02) |
| `gemma4_e4b_it` (4,096) | 12 / 956 | **S03 12/47 (26%)** | 3,750 (S01), 3,119 (M02) |

Every truncated M01 and S03 output was read:
- **Mistral, M01.** All four are well-formed answer objects: about 11 answers, then claims, then a rationale. They
  are cut off inside the rationale. They are not loops: 33–39% of the words in the last 300 are distinct, and no
  12-gram repeats. The M01 contract allows up to 5 typed claims and a rationale of up to 400 words next to its
  answers, so **a compliant M01 answer can exceed 2,048 tokens**. The cap, not the model, decides this cell.
- **Gemma-4, S03.** Gemma-4-E4B-it reasons in visible text before its JSON. It has no `<think>` block in this
  configuration. All 12 truncated outputs are reasoning still in progress: 52–58% of the words in the last 400 are
  distinct, and no 12-gram repeats more than twice. None reached its JSON.

The largest pilot prompt is 8,348 tokens (Mistral M01). The served context is 32,768 for all four systems.

## Decision
1. **One cap.** Every non-thinking chat system gets `max_new_tokens = 8,192`:
   - It is at least twice the longest compliant output in any family. It is also DR-033's former thinking cap, so
     a no-think system is never allowed less room than a thinking one had.
   - With the 32,768-token context it leaves 24,576 tokens for the prompt. That is about three times the largest
     prompt, so no fixed input can overflow.
   - One shared value removes a per-system confound from cross-system comparisons. The cap only bounds the tail,
     and the cost scales with the tokens actually generated.
2. **The change is made once.** The four no-think pilots are re-run at 8,192 in the same run, with the same
   episodes, draws and audit fraction. The cap is then frozen whatever their completion rates are. Any remaining
   `length_limit` is a model failure in every objective denominator (spec §13.6).
3. **Completion rates only, never accuracy.** The decision uses completion rates on dev episodes alone. No test
   prediction exists.

## Consequences
- Four configuration hashes change: `qwen3_1p7b_nothink`, `qwen3_8b_nothink`, `mistral_7b_instruct_v0p2` and
  `gemma4_e4b_it`. Their 2,048- and 4,096-cap pilot summaries and receipts are kept as evidence under
  `predict/_superseded/nothink_cap_v1/`, and `pilot_report` excludes their receipts as `stale_config`. The new
  hashes are recorded in the G6 row of `docs/GATES.md`.
- The thinking systems, CellWhisperer (official 1,024-token worker cap, not lifted), the C2S profile systems,
  CellGemma (8,192, native) and the composite (`qwen3_8b_think` block) are unchanged.
- DR-033's sentence "Non-thinking caps … are unchanged; none exceeded 1/956" is superseded for these four systems.
