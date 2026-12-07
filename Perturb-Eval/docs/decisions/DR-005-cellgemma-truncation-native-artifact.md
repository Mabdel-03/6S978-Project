# DR-005: A truncated CellGemma gene list is a complete native artifact

Date: 2026-12-07. Status: accepted. This records a rule already applied since G5 and cited by `models/cellgemma.py`.
It was planned with the original DR list, but this file was never written; the gap was found by the adapter-card
audit.

## Context

CellGemma's native output is a ranked list of signed `+GENE` / `-GENE` tokens. The card's decoding is temperature
0.7, top_k 64, top_p 0.95, with a cap of 8,192 new tokens. A large share of generations reach that cap before
emitting `<turn|>` or `<eos>`. In the G5 parity runs (DR-004, 72 profiles × 2 draws per engine) the finish_length
rate was 0.3125 on the HF reference and 0.368 on vLLM.

A chat system that hits its cap has usually not closed its JSON answer, so its trial is `length_limit` and scores 0
(DR-033, DR-035). CellGemma's list has no closing structure: every token emitted before the cap is a valid,
ordered entry, and the decoder reconstructs Δ̂ from whatever entries exist. Genes not listed keep the baseline
value.

## Decision

1. A CellGemma profile that ends with `finish_reason = length` is **complete and scored**. It is never
   `length_limit`, never `invalid_output`, and never regenerated with a larger cap. The 8,192 cap is the card's and
   is not changed.
2. Truncation is **recorded**, never hidden:
   - every cached profile stores its `finish_reason`;
   - every predict response sets `usage.truncated` when any profile it used hit the cap;
   - generation accounting reports `finish_length` counts per run.
3. Reports state the truncation rate beside CellGemma results. A sensitivity cut that keeps only non-truncated
   profiles is exploratory.

## Consequences

- Genes ranked beyond the truncation point read as "not listed", so they keep the baseline value. Truncation
  therefore lowers coverage of small effects, not the validity of the listed ones.
- The vLLM overlay truncated more often than HF. That difference is why the DR-004 parity criterion failed and
  production uses HF (`generation_engine: hf_batch`).
