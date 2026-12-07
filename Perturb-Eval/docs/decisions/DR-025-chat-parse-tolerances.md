# DR-025 — Chat answer parsing: two-decimal rounding tolerance per option count, omitted options carry zero mass

Status: accepted (2026-12-07, pre-pilot; the text protocol freezes at G6) · Code: `models/prompting.py` (`renorm_tol`,
`ParseReport.zero_filled`) · Evidence: smoke run `$PE/runs/smoke-g5-claims-20261207`
(jobs 32013854 `qwen3_1p7b_nothink`, 32013855 `qwen3_8b_think`; 42 episodes over P01, P02, I01, I02, M01, M02, M04,
S01, S02, S03)

## Context
The strict per-query parser dropped two kinds of class answer that are unambiguous, so it scored them as missing:
1. **Rounding over many options.**
   - What happened: a fixed tolerance of |Σp − 1| ≤ 0.02 rejected 13-option I02 answers written with two decimals.
     The 1.7B model's uniform 0.08 × 13 = 1.04 was dropped 5 times; the 8B model wrote 1.02, 1.10 and 0.95 (under the
     new rule 1.10 is still rejected).
   - Why that is wrong: two-decimal rounding of K probabilities can move the sum by up to K × 0.005.
2. **Listing only the options with mass.**
   - What happened: the 8B thinking model often wrote `{"down": 1.0}` or `{"Mediator complex": 0.9,
     "insufficient_evidence": 0.1}`. That was 35 dropped queries in the 42 generated episodes, over I02, M02, S01, S02 and S03, and two M02 and one
     S02 episodes became `invalid_output`.
   - Why that is wrong: the omitted options' mass is zero by construction.

## Decision (applies to every chat system identically)
- **Tolerance.** A sum is accepted and renormalized when |Σp − 1| ≤ max(0.02, 0.005 × K) for K options. Anything else
  still makes that answer absent. Every renormalization is recorded (`renormalized`).
- **Omitted options.** A probability object whose keys are a non-empty **subset** of the declared options is completed
  with zeros, recorded per query (`zero_filled`), and then passes through the same sum rule. A partial object that does
  not sum to 1 is still dropped. An **unknown** key still invalidates the answer (`probability_keys_mismatch`).
- No other leniency. Malformed JSON, bare-string answers (as in M04 from the 1.7B model), duplicates and non-finite
  values remain model failures (`invalid_output`).

## Consequences
- Parse reports carry `zero_filled` and `renormalized` per request, and the pilot reports their rates per system and
  family.
- The change alters `prompting.py`, so it changes `text_protocol_sha256` and therefore the chat system-config hash.
  Smoke ledgers keep their old hash, and no scored result predates this decision.
