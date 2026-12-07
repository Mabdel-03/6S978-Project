# DR-032 — Strict parsing stays primary; a registered lenient-parse sensitivity repairs two unambiguous JSON slips

Status: accepted (2026-12-07, at G6, before any test-partition prediction) · Amends: DR-025 (adds a sensitivity, changes
nothing in the primary rule) · Code: `analysis/lenient_parse.py`, `analysis/aggregate.py --lenient-parse` · Tests:
`tests/unit/test_g6_lenient_parse.py` · Evidence: `$PE/runs/pilot-g6-20261207` (raw native outputs of the chat pilots)

## Context
In the G6 dev pilot, many chat outputs were `invalid_output` with `unparseable_json`. Classifying every such raw
output showed three different things:

| System | Invalid (strict) | Stray quote glued to a number | Complete object + stray closers | Other (structural) |
|---|---|---|---|---|
| `qwen3_8b_nothink` | P02 44/80, P01 2/164 | 46 | 0 | 0 |
| `qwen3_8b_think` (8,192 cap) | I02 14/210, M04 7/304, P02 8/80 | 8 (P02) | 10 (I02 4, M04 6) | 10 |
| `qwen3_1p7b_think` (8,192 cap) | 176/956 | 0 | 28 (P01 5, P02 18, I02 1, S02 4) | 148 |

- **Stray quote after a number.** For example `{"up": 0.2, "down": 0.8"}`: a tokenizer-level slip that closes a
  string that was never opened. The number itself is unambiguous.
- **Complete object, then stray closers.** For example `{...}}`, `{...}]}`, or `{...}]}\n\n**`. The strict extractor
  scans backwards from the last `}`, so one extra closer hides a complete, valid answer.
- **Structural errors are not repairable without guessing.** Examples: claims written as `[{...}], [{...}]`, or 119
  M04 answers from the 1.7B model that are bare strings (`["unchanged"]`, which DR-025 already names a model
  failure). Another is a probability vector summing to 0.95, outside the DR-025 tolerance.

## Decision
1. **Primary scoring stays strict.** DR-025 holds unchanged. Malformed JSON is a model failure and counts in every
   denominator (spec §13.6). `models/prompting.py` is **not** modified. The text protocol hash, every chat
   system-config hash and every request ID are therefore unchanged, and the pilot jobs already running are unaffected.
2. **A registered sensitivity, `pe-lenient-parse-1`**, is reported beside every chat table and is never used for
   headline claims. It is computed host-side from the ledger's raw native outputs, with no regeneration, and applies
   only to requests whose strict outcome is `invalid_output/unparseable_json`. It applies exactly two repairs, trying
   these candidates in order and keeping the first that succeeds:
   1. Drop a `"` that sits **outside every JSON string**, glued to a numeric object value (`:<number>"`) and followed
      by `,` `}` or `]`. The scanner tracks string state and escapes from the first `{`, so a closing quote such as
      the one in `"q01"` or `"x: 3"` is never touched.
   2. Decode forward from every `{` and keep the complete object with an `answers` key that ends last (the outermost
      on ties). The candidate order is: the repaired text with (1) only; then (2) on the original text; then both.
3. **The repaired JSON goes through the same strict `prompting.parse`.** Duplicate keys, non-finite literals, the
   DR-025 tolerances and every per-query rule apply unchanged. A repair can therefore only turn a request into one
   the primary parser would have accepted had the JSON been well-formed. A request that parses strictly is never
   re-parsed.
4. **Reporting.** `aggregate --lenient-parse` writes `sensitivity.lenient_parse` (cells and version) plus per-receipt
   repair counts by family (`repaired:<kinds>`, `unrepaired:<code>`, `strict_invalid`). Answers that need profile
   artifacts (P04 numeric and rank) cannot be re-scored host-side, so they keep their strict result and are counted as
   `repaired_needs_profiles_kept_strict`.

## Consequences
- On the pilot, the sensitivity recovers all 46 `qwen3_8b_nothink` failures and 18 of 29 `qwen3_8b_think` failures
  (8B think at the 8,192 cap). For `qwen3_1p7b_think` it recovers only 28 of 176: its failures are mostly structural
  and stay failures.
- A model whose headline number moves a lot between strict and lenient has a format problem, not a biology problem.
  The report states this per system and family instead of hiding it in either direction.
- No new leniency can be added after test predictions exist. A future repair would need a new version string and a
  new DR, and would be reported as a further sensitivity.
