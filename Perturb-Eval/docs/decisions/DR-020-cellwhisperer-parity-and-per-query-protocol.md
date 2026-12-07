# DR-020 — CellWhisperer: primary parity failed (near-tie), runs proceed stamped; per-query generate protocol

Date: 2026-12-07 · Status: accepted (decisions by the coordinator) · Code: `models/cw_prompting.py`,
`services/cw_engine.py`, `cli.py` (`run predict`) · Config: `configs/models/parity.yaml`
(`cellwhisperer_v1`, `cellwhisperer_v1_extended`, `cellwhisperer_v1_outcome`), `configs/models/serving.yaml`
(`cw_tracks.generate`) · Card: `docs/adapter_cards/cellwhisperer_v1.md`

## Context

### 1. Official-output parity (G5)
The reference is bio_reasoning cw_bench's recorded outputs (torch 2.7.1, bf16). Ours ran in `pe-cw` (torch 2.1.2)
on an H100. The tolerances were declared in `parity.yaml` before the run.

| Stage | Result | Declared | Verdict |
|---|---|---|---|
| (a) Z, batched, 1,621 fl samples | max abs 1.69e-6, min cos 0.99999976 | 1e-3, 0.9999 | pass |
| (a2) Z through the served path, 28 samples | min cos 0.99999994 | ≥ 0.999 | pass |
| (b) control scoring, 192 items / 16 questions | max \|Δ logp_mean\| 0.0429, median 0.0041 | 0.05, 0.01 | pass |
| (b) argmax agreement, sum / mean | 1.000 / **0.9375** | ≥ 0.95 both | **FAIL** |
| (c) generation, 12 replies | exact-or-prefix16 0.917 | ≥ 0.80 | pass |

- The failure is one flip out of 16 questions, at a reference gap of 0.006 nats/token: "naive thymus-derived
  CD4-positive, alpha-beta T cell" −0.5710 against "CD4-positive, alpha-beta T cell" −0.5769. The per-item
  differences are up to 0.043.
- With n = 16, the declared 0.95 threshold allowed no flips at all.
- An extended parity (fl, ra, ss, t1dm: 66 samples, 132 questions, 1,430 items) was declared after the failure and
  before any extended output existed. It passed: max \|Δ\| 0.0494, median 0.00366, argmax agreement 0.985 by sum and
  by mean.
- Receipts: `$PE/runs/g5-cw-parity/receipt.json` (primary) and `$PE/runs/g5-cw-parity/extended/pooled.json`.

### 2. Generate coverage (protocol 2 smoke `smoke-cw-20261207`)
Protocol 2 put every query of an episode in one prompt and prefilled the assistant turn with the first query id
(`q01:`).
- Every reply was one line answering only q01, out of 1,041 queries asked across 40 P01 dev episodes.
- With Z, 37/41 replies failed the strict format.
- This is a protocol artifact: CellWhisperer was trained on short single-question conversations, and the prefill
  named only the first query.

## Decision

### 1. Parity outcome
- **G5 row for `cellwhisperer_v1` = `failed_primary_parity`** (one near-tie flip, reference gap 0.006). The primary
  criterion is NOT re-declared.
- The extended pooled pass is recorded as **post-hoc exploratory evidence only**.
- **CW runs proceed.** Every CW result row and summary carries `parity_status: failed_primary_near_tie`.
- The value is declared once, in `parity.yaml` block `cellwhisperer_v1_outcome`, which lists all four CW systems.
  `services/cw_engine.cw_parity_status` reads it; nothing in code hard-codes it.
- `run predict` reads the value inside its served==declared hard-stop block, so a CW system without a declared status
  is a hard stop (exit 3). The value is stamped into:
  - each request's raw native record (`native_output_ref`, both tracks);
  - each parse-report line (`<run>/parse/<system>.<writer>.jsonl`);
  - `engine.capabilities()`;
  - the predict summary (`<run>/predict/<system>.<writer>.json`: `parity_status`, `parity`) and its receipt.
- The strict `Usage` schema (`schemas/execution.py`, shared) has no free field, so the status is carried by the raw
  record, which the response references by sha256, not by `usage`.
- The status is provenance, not configuration: it is not part of `system_config`, so it does not change request ids.

### 2. Per-query generate protocol (`pe-cw-protocol-3`) for `cellwhisperer_v1` and `cellwhisperer_v1_noz`
Each closed-class (and `synthetic_value`) query of an episode gets its own conversation. A conversation contains:
- the same header: question, context, interventions and non-annotation evidence;
- the same Z (or none, for `_noz`);
- exactly one query line;
- the format line;
- the assistant prefill `qNN:` for that query.

These are byte-identical to the log-likelihood track's per-query prompts. The loglik prompts are unchanged.

How a run proceeds:
- **Batching.** The N conversations of an episode run concurrently through one engine-side pool, bounded by
  `inflight_conversations: 32`. The worker batches them with other episodes' conversations (max 8 per batch, Z and
  no-Z never mixed), as before.
- **Merging** (`cw_prompting.merge`).
  - Each conversation contributes only an answer to its own query. Lines naming other episode queries are counted as
    `foreign_query_ids` and ignored.
  - The episode is `ok` if any query is answered; the other queries are scored missing.
  - If none is answered, the episode is `length_limit` when every conversation hit a length limit (code
    `context_overflow` if any conversation was refused, else `max_new_tokens`); otherwise it is `invalid_output` /
    `no_valid_answers`.
- **Limits, per conversation.**
  - The released 2,048-token limit is checked per conversation (HTTP 422 → that query is dropped as
    `context_overflow`). It is never lifted or truncated.
  - The cap is `max_new_tokens_per_conversation: 1024`, the official cap, not lowered. A capped conversation drops its
    query as `max_new_tokens`.
  - `budget.max_generated_tokens` applies per conversation. `usage.n_calls` is the number of conversations, and
    `usage.prompt_tokens` / `generated_tokens` are sums over conversations.
- **T-M03, per conversation.**
  - With Z, the projector must have run on every row of that conversation's batch: calls ≥ 1, rows = batch size,
    output `[B, 8, 4096]`, input norm ≈ 1. Without Z there must be 0 calls.
  - The first-forward spliced length must equal the declared length.
  - Any violation is an infrastructure error for the whole request.
  - The raw record keeps each conversation's counters plus a summary: projector calls per conversation, number
    called, spliced-length matches and batch sizes.
- **Unchanged.** Unsupported interfaces stay unsupported: `metadata_only` views, multi-profile episodes, claims, and
  `numeric_delta` / `signed_rank` / `program_activation` queries. The parser rules are unchanged; only a
  foreign-query counter was added.
- **Hashes and identity.** `CW_PROTOCOL_VERSION` is now `pe-cw-protocol-3`. The `cw_tracks.generate` block
  declares the protocol, the per-conversation cap, the in-flight bound and the merge rule. The system-config hashes
  change through that block and the `cw_prompting` / `cw_engine` source hashes; for example, `cellwhisperer_v1`
  went from 0583cd6c… (protocol 2) to ba2fc48b… (protocol 3 with the transport fix, 2026-12-07). The worker changed only for the transport fix below.

### Infrastructure fix found by the re-smoke (not a protocol change)
- **Symptom.** The first two protocol-3 smoke attempts (archived as `…-attempt1` and `…-attempt2`) had 3–8 %
  `service_error` / `engine_crashed`. The worker logged nothing.
- **Cause.** The engine's new diagnostics record (each infrastructure failure's cause written to the parse report)
  showed `ConnectionResetError: [Errno 104]` on every failure. Protocol 3 opens up to 32 concurrent `/generate`
  connections, and the worker's default listen backlog of 5 overflowed on the compute node, where the kernel reset
  the excess connections.
- **Fix.**
  - The worker listens with a backlog of 512 (`WorkerHTTPServer`).
  - The client retries a reset or refused connection up to 3 times with back-off. Retries are counted in the predict
    summary as `transport_retries`.
  - Errors raised on the worker's GPU thread are now always 500 with a logged traceback. They were previously
    reported as 400 when the exception type was ValueError.
- Answers, prompts and parsing are unchanged. The worker sha changed (served identity compares it with the source),
  and so did the system-config hashes.

### 3. Discipline
- Everything above was decided from raw model text and parse diagnostics only.
- No gold, labels or private paths were read. Dev partition only.

## Consequences
- Every CW table carries `parity_status = failed_primary_near_tie`. Any CW result is reported with the caveat that
  closed-choice ranking was not shown to match the reference at the declared threshold. The miss is one near-tie on
  a 16-question check, but it is still a miss.
- Protocol-2 and protocol-3 generate results are not comparable, because their config hashes and request ids
  differ. The protocol-2 smoke stays archived as history (`$PE/runs/smoke-cw-20261207`, protocol 1 under
  `…-protocol1`).
- Per-query generation costs about N× the prompt prefill of protocol 2; P01 has about 26 queries per episode.
- Re-smoke on the same dev P01 episodes: `$PE/runs/smoke-cw-protocol3-20261207`. The results are in the adapter card.
