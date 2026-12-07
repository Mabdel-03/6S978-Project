# DR-045: P05 shards sized by the measured native context budget; fixed-input overflow is a coverage gap

Date: 2026-12-07. Status: accepted. Scope: `tasks/measured.py` (`public_p05`), `harbor/package.py` (`classify`),
`analysis/{aggregate,pilot_report,g6_matrix}.py`, the G6 pilot plan (`runs/_plans/pilot_g6`).

## What the protocol-3 pilot showed

`qwen3_8b_think` (job 32049219, run `pilot-g6-think16k-20261207`) sent 284 P05 requests, and vLLM refused all 284
before generating. The prompt plus the declared 16,384-token generation cap (DR-033) exceeded the 32,768-token native
context. No earlier pilot contained P05; it entered with the union plan.

A CPU count with the served chat template (Qwen3 tokenizer, `enable_thinking`) over the 196 draw-0 P05 pilot
episodes:
- prompts span 21,632 to 36,545 tokens, median 26,422;
- all 196 exceed the thinking budget (32,768 − 16,384 = 16,384);
- 155 exceed the 24,576 budget of every 8,192-cap text system.

So P05 overflowed for every text system and was not answerable as built. The cause is per-program input, not the
queries. A shard of 24 to 32 programs carries one `pathway_membership` evidence item and one 60-member control row
per program, about 17k tokens of baseline and 9k of evidence.

## Decision 1: P05 shards hold at most 7 programs

Spec §3.2: the default shard has at most 32 queries, "further reduced if a model's native context budget requires
it". T-M04: measured tokenizer budgets govern, and an inflated context setting is rejected. Raising Qwen3's context
with YaRN, beyond its native 32K, would be such an inflation. Shortening the prompt would change the frozen text
protocol (`prompting.py`, protocol 3) mid-pilot. The spec's own remedy is the shard size.

**Measurement** (`scratchpad/p05_budget.py`, every P05 context, three text tokenizers with their served templates):
- Each program's cost is its single-program prompt minus the shared overhead. The overhead is estimated from each
  shard as (Σ single − full)/(n − 1), and the maximum over shards is used.
- The worst case for k programs is the overhead plus the k most expensive programs of the context. Shards are
  hash-balanced and outcome-blind, so any k programs can share one.

| tokenizer | max program cost | overhead | worst k=6 | worst k=8 | worst k=12 |
|---|---|---|---|---|---|
| Qwen3 | 1,940 | 630 | 11,659 | 15,219 | 22,282 |
| Mistral-7B-v0.2 | 2,126 | 702 | 12,636 | 16,508 | 24,186 |
| Gemma-4-E4B-it | 1,895 | 652 | 11,258 | 14,703 | 21,530 |

**Binding budget.** The smallest prompt budget among systems that answer P05 in text is Qwen3 thinking: 16,384
tokens, shared by `cellgemma_plus_qwen3_8b`. The composite adds its tool block. That block lists the top 25 predicted
increases and top 25 decreases plus one activity line per queried program, and is bounded at 1,310 tokens for 7
programs.
- At k=8 the worst case is 15,219 + 1,310 = 16,529, which does not fit.
- At k=7 it is about 13,450 + 1,310 = 14,760, which fits with a 1.6k margin.
- Every 8,192-cap system has 24,576 tokens and fits with a wide margin.

`P05_PROGRAMS_PER_SHARD = 7` applies uniformly: one P05 episode set for every system, so comparisons stay paired.
Contexts hold 96 to 100 programs, so a parent has 14 or 15 shards of 6 or 7 programs.
- **Unchanged:** parents (`parent_id(node, view)`), program definitions, labels and gold per (condition, program),
  margins, and the CellGemma profile per parent.
- **Changed:** only the grouping of queries into episodes.
- **Ids.** The episode id now includes the scheme tag (`opaque("P05", condition, view, "k7", shard)`), so no new
  episode reuses an id with different content. The meta records `shard_scheme`.

**What was done with the old build.**
- The 24–32-program build (70,099 episodes, 17,978 parents) is kept for provenance:
  - public and index files in `derived/_superseded/tasks-v0.1.0-P05-shard32/`;
  - gold under the guarded `derived/gold/_superseded/`.
- The rebuild is job 32056001.
- The core-b release (32049240) was held before it could snapshot the old P05 and is released after the rebuild and
  the P05 contracts scan.
- The union pilot plan lost its 196 + 44 old P05 ids before the queued pilot jobs started. Originals are in
  `runs/_plans/pilot_g6/_superseded/p05_shard32/`. The new P05 pilot is every k7 shard of the same 50 frozen pilot
  parents, and the same 11 multi-draw parents. It is predicted for every P05-capable system in its own jobs.

**Incident (2026-12-07T10:13Z, no data affected).** `run predict` opens every built family's index even when the id
plan excludes it. Moving the old P05 directory aside made the non-think union job (32049220) fail at selection for
both systems (`FileNotFoundError` on `P05/index/meta.jsonl`) before any request was sent. Two fixes:
- empty P05 placeholder files were written until the rebuild replaces them (`write_jsonl` swaps atomically);
- `select_episodes` now applies the id filter before the meta lookup, so a family that is mid-rebuild is never read
  for an unselected episode.

The job was resubmitted as 32057390. The parents job (32049221) passed selection after the placeholders existed.

**Amendment (2026-12-07T11:10Z): release split, rebuild resubmitted.**
- Job 32056001 waited about six hours in the CPU queue without starting. It was cancelled and replaced by two
  `mit_quicktest` jobs: 32061802 (public phase, under the private-read guard) and 32061805 (gold, `afterok`). Earlier
  P05 builds took 4 to 6 minutes.
- Holding P03/P04/P07/P08 for P05 kept every system's core-b cells open, so the held release 32049240 was cancelled.
  `v0.1.0-core-b` is now P03 P04 P07 P08 (job 32061894). `coreb.ids` / `coreb.multi.ids` (414 / 60) are those
  families' frozen pilot ids, and the previous files are kept in `runs/_plans/pilot_g6/_superseded/coreb_with_p05/`.
- P05 (k7) goes to a later release, `v0.1.0-core-c` (P05 and P09; P09 for the final grid only, because it has no
  pilot, DR-046). P06 gets its own release, `v0.1.0-core-d`, once built, so P05 packaging does not wait for the P06
  labels. `p05_k7_plan.py` no longer edits the core-b id lists. `p05_k7_after.sh` runs the contracts scan, the k7 plan, the `run pilot-plan` re-derivation and the context
  preflight.

## Decision 2: a refused fixed-input prompt is `context_overflow`, a coverage gap (spec §9.7)

Spec §13.6 and §9.7 separate three cases:
- a deterministic fixed-input overflow is a preflight capability gap, recorded in coverage;
- an unexpected one is a protocol failure;
- model-controlled budget exhaustion is a model failure.

The engines record the server's refusal faithfully as `length_limit` with code `context_overflow`, and the packager
counted those records as `packaged`. They would have been replayed as model failures and scored 0. That is the
wrong denominator.

`harbor/package.py` now classifies a request as `context_overflow` when its ledger response is `length_limit` with
failure code `context_overflow` **and** finish reason exactly `context_overflow`, meaning every call was refused.
- This applies to chat engines and to the CW log-likelihood track, which each refuse in one call.
- CW generation merges per-query conversations, and its finish reason is `mixed:...` when a refusal is mixed with
  model-controlled `max_new_tokens` exhaustion. Such an episode stays a packaged model failure.

A `context_overflow` task is never a trial and never a zero. The aggregate, pilot report and G6 matrix count it with
`declared_unsupported` to close a cell and also report it separately. The predict summaries keep their raw
`length_limit:context_overflow` counts, so completion rates are never silently improved.

After Decision 1, no P05 shard can overflow any text system's budget. Decision 2 is the rule for any family where a
fixed input still exceeds a system's native context.

Tests:
- `tests/unit/test_g4_p05.py`: shards of 7, the scheme tag, no id reuse.
- `tests/unit/test_g6_package.py`: gap rule; CW mix stays a failure.
- `tests/unit/test_g6_budget.py`: gap-only receipts.
- `tests/unit/test_g6_matrix.py`: closure and separate report.
