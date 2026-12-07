# DR-034 — The answer contract shows an example for every answer key an episode needs

Status: accepted (2026-12-07, at G6, dev data only, before any test-partition prediction); protocol 2 superseded by
protocol 3 for set readouts (DR-042), with the answer contract otherwise unchanged · Spec: §9.5–§9.7
(the output contract must be fully specified in the prompt), §13.6 (a malformed answer is a model failure only when
the format was stated) · Code: `models/prompting.py` `_format_block`, `answer_key`, `_example` · Test:
`tests/unit/test_g6_format_block.py` · Evidence: `$PE/runs/pilot-g6-20261207/harbor/_superseded/qwen3_8b_nothink_protocol1/`,
`$PE/reports/pilot_g6/qwen3_8b_nothink.protocol1.{json,md}`

## Context
In the hand inspection of the G6 dev pilot, 111 of 666 `qwen3_8b_nothink` S01 queries were `missing_answer`, all
inside episodes whose parse status was `ok`. Here is a typical raw answer to a `direction3` query:

    {"query_id": "q03", "value": 24.5, "predicted_effect": 24.5, "up": 1.0}

The prompt for that episode showed examples for its first two queries only. Both were `synthetic_value`, so the
prompt contained `{"query_id": "q01", "value": 1.5}` twice. The rule text said "give probabilities for exactly the
listed classes" without naming the key. **The `"probabilities"` key never appeared in the prompt.** The model's answer
is a fair reading of an under-specified contract, so this is a protocol defect, not a model failure.

Each v0.1.0 store was checked for episodes in which some answer key needed by a query is never shown in an
example:

| Family | Episodes | Missing an example | Missing key |
|---|---|---|---|
| S01 | 750 | 339 | `probabilities` 175 (never named anywhere); `value` 164 (named in the rules) |
| S03 | 750 | 750 | `value` (named in the rules: "give the exact numeric value as \"value\"") |
| I01, I02, M01, M02, M04, P01, P02, S02 | — | 0 | — |

The families still to be built at G4 (P03–P09) mix `direction3`, `numeric_delta` and `signed_rank` in one episode,
so the defect would have spread to them.

## Decision
1. `_format_block` keeps the first two queries' examples. It then adds the first query of **every answer key that is
   needed but not yet shown** (`probabilities`, `value`, `genes`, `ranked`); `summary` examples are still added once
   per free-explanation query. The class rule now names the key: `give "probabilities" for exactly the listed
   classes`.
2. **`predicted_effect` placement is stated.** The rule said only "You may add `predicted_effect` … to direction
   queries". The parser reads it as a sibling of `probabilities`, but four `qwen3_8b_nothink` M02 answers put it
   *inside* `probabilities`. That made the class keys mismatch and dropped the whole answer. The rule now says to
   add it next to `"probabilities"`, gives an example, and says never to put it inside. This is the only other
   contract gap found. Re-parsing every protocol-1 `missing_answer` found only model failures under a stated
   contract:
   - I02: probabilities summing to 0.90–1.95, and one misspelled class (`Insufficient_evidence`).
   - S03: `value` missing on identifiable queries.
3. Every v0.1.0 episode was re-checked with the new code. In every family, 0 episodes miss an example for a key they
   need (P01, P02 and M04 checked on their first 3,000 episodes).
4. **This is a protocol fix, not a leniency.** The parser is unchanged: an answer that ignores a shown example is
   still a model failure (spec §13.6, DR-025), and the DR-032 sensitivity is unchanged.

## Consequences
- The text protocol hash (`sha256(prompting.py)`) changes to `4e9af634…`, and with it every configuration that
  includes it:

  | Class | System | Config hash |
  |---|---|---|
  | chat | `qwen3_8b_think` | `2aceec95…` |
  | chat | `qwen3_1p7b_think` | `8438a55f…` |
  | chat | `qwen3_8b_nothink` | `70bad83c…` |
  | chat | `qwen3_1p7b_nothink` | `bf8068a0…` |
  | chat | `mistral_7b_instruct_v0p2` | `8916b8ce…` |
  | chat | `gemma4_e4b_it` | `d60a124e…` |
  | CellWhisperer | `cellwhisperer_v1` | `c7dea48d…` |
  | CellWhisperer | `cellwhisperer_v1_noz` | `17147308…` |
  | CellWhisperer | `cellwhisperer_v1_loglik` | `c57d686a…` |
  | CellWhisperer | `cellwhisperer_v1_loglik_noz` | `1c5f3380…` |
  | composite | `cellgemma_plus_qwen3_8b` | `4b92ab0a…` |

  Request IDs therefore differ, and no protocol-1 response can be replayed under protocol 2. **CellGemma and C2S do
  not use the text protocol, so their hashes, plans and jobs are unchanged.**
- **Superseded pilot outputs.** These are kept unscored as evidence:
  - `qwen3_8b_nothink`: 9 receipts and its report.
  - `qwen3_1p7b_nothink` (job 32020272): ledger only.
  - `qwen3_8b_think` 16k (job 32032885): the 85 ledger records written before the job was requeued
    (created before 07:01:26Z). They carry protocol-1 request IDs, so they are never replayed. The requeued run
    of the same job completed under protocol 2 (config `2aceec95…`). Its 956 requests are the scored pilot.
    This was checked on 2026-12-07: every request ID in `qwen3_8b_think.32032885.requests.jsonl` is among the
    other 956 ledger records.

  Every chat, CellWhisperer and composite pilot runs, or is re-run, under protocol 2 with the same episodes, draws
  and audit fraction.
- DR-033's thinking-cap comparison is between the 8,192 cap under protocol 1 and the 16,384 cap under protocol 2.
  The format change touches only the answer-contract block, so it does not bear on generation length. The DR-033
  hashes are superseded by the ones above.
- Protocol changes are allowed only on dev evidence and only before test predictions exist. After that, a contract
  defect is reported as a limitation and the protocol is not edited.
