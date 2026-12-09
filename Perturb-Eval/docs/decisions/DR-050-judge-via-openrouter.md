# DR-050: the LLM judges are called through OpenRouter

Date: 2026-12-08 (G7, before any real answer is judged). Status: accepted (user decision 2026-12-08: "For LLM as a
judge use the OpenRouter API key in the .env file").

Scope:
- `review/judge.py`: `OpenRouterTransport`, `make_transport`, `credentials_status`, and batch chunking in
  `run_round`;
- `review/__main__.py`;
- `configs/review/judge_v1.yaml` (`transport`).

The judges, rubric, request bodies, blinding, ledger, adjudication and battery are unchanged (DR-001).

## What changes
- **Wire.** Requests go to OpenRouter:
  - sync calls to `POST https://openrouter.ai/api/v1/messages`, OpenRouter's Anthropic Messages-format endpoint, with
    Bearer auth;
  - rounds to its Batch API: `POST /api/v1/batches` with `endpoint: "/v1/messages"`, then `GET /batches/{id}`, then
    `GET /batches/{id}/results`, paged by `next_cursor`.

  The request body is the same Messages body the official SDK would send. That includes the `system` rubric and the
  packet `cache_control` blocks (1 h TTL), `output_config.effort`, `output_config.format` (json_schema), and adaptive
  thinking for Opus. The only differences are the model slug and a `provider` routing block. `transport.kind:
  anthropic` still selects the official SDK, with no other change.
- **Judge identity is pinned.** The config's judge ids (`claude-fable-5-2`, `claude-opus-5-5`) remain the judge
  identity, and `transport.model_map` gives each its OpenRouter slug and served snapshot:

  | Judge | OpenRouter slug | Pinned snapshot |
  |---|---|---|
  | `claude-fable-5-2` | `anthropic/claude-fable-5.2` | `anthropic/claude-fable-5.2-20261109` |
  | `claude-opus-5-5` | `anthropic/claude-opus-5.5` | `anthropic/claude-opus-5.5-20260921` |

  The snapshots were observed 2026-12-08 in the `openrouter_metadata` of sync calls and the `model` of the batch
  object.
- **Routing.** Every request carries `provider: {only: [anthropic], allow_fallbacks: false}`, so it never routes to
  Bedrock or Vertex. No `models` or `fallbacks` field is ever sent.
- **Served must equal declared.** These cases raise `JudgeServedMismatch`, a hard stop like a served-config mismatch:
  - any response or batch whose `provider` is not `Anthropic`;
  - a `model` that is not the judge's slug or snapshot;
  - a selected endpoint other than the pinned snapshot.
- **Batch API details.**
  - It rejects `provider.data_collection` (HTTP 400, observed). The batch provider block therefore omits it; sync
    calls send `data_collection: deny`.
  - It caps the requests per batch, so `run_round` submits chunks of `max_batch_requests` (500) and only then
    collects them.
  - A batch returns per-request `usage.cost: null` and the cost on the batch object. That object's `usage` is ledgered
    in `batch_collected`, and `python -m perturb_eval.review cost` sums it.
- **No token counting.** OpenRouter has no `count_tokens`. The preflight uses the offline estimate (characters / 4,
  flagged `estimated_offline_chars_div_4`). Measured usage and cost from the battery replace the assumptions before
  real items are judged.
- **Credentials.** `OPENROUTER_API_KEY` is read from the environment, else from the repo-root `.env` (gitignored,
  never staged). The status check is presence-only and warns when the file is readable by group or other.

## Verification (2026-12-08)
- **Sync smoke, one request per judge.** HTTP 200, provider `Anthropic`, snapshots as pinned, `stop_reason
  end_turn`. The text was JSON with exactly the schema's keys, which the prompt never names, so `output_config.format`
  reaches the model. The 1 h cache write registered (2,354 tokens). `usage.cost` was $0.042 (Fable) and $0.021 (Opus).
- **Batch smoke, two Fable requests.** Accepted with HTTP 202 and completed in about 5 min. The results were keyed by
  `custom_id`, the second request read the cached prefix, and the batch cost was $0.024 in total, consistent with
  half the sync price.
- **Unit tests.** `tests/unit/test_g7_openrouter.py` checks:
  - body shape and provider pinning;
  - each served-identity hard stop;
  - errors that never echo the key;
  - tolerance of a just-submitted 404;
  - paged results with per-item errors;
  - batch chunking;
  - presence-only credentials.

## Data handling
- **Batch retention.** OpenRouter's Batch API keeps requests and results for 30 days and cannot run under zero data
  retention. Sync requests ask providers not to collect data (`data_collection: deny`).
- **Content.** Requests carry benchmark content only: public episode inputs, frozen references, and canonicalized,
  identity-redacted answers. They never carry system or run ids, user details or paths.
- **Exposure.** DR-001's exposure note still applies. Any later evaluation of a Claude-family system on these items is
  `exposure_possible`, and the same holds for content routed through OpenRouter.

## Amendment 2026-12-08: synchronous fallback for stalled batches
- **Observed.** Both Opus 5.5 battery batches (`second`, rounds battery-r1 and battery-r2) stayed `in_progress` with
  0/36 completed for more than 2 h, while every Fable batch ended in 5–10 min. OpenRouter's documentation states that
  most batches finish in minutes but allows up to 24 h, and that only OpenAI and Vertex batches can be cancelled. An
  Anthropic batch cannot be cancelled (HTTP 409), and a cancelled non-OpenAI batch returns no results.
- **Change (transport only).** `run_round` gains `mode="sync"`: the identical request bodies go through
  `POST /messages`, at most `--concurrency` at a time. Results are ledgered as `request`, `result` and `outcome` events
  with `mode: "sync"` and classified by the same `classify_result`, with the same two passes.
  - Transient HTTP failures (408, 409, 425, 429, 5xx) and network errors are retried in place with backoff (15 s,
    doubling, at most 5 tries) before any result is recorded. Anything else is recorded as `errored` and retried in
    pass 1, as a batch error would be.
  - A served-identity mismatch is still a hard stop.
  - Sync calls carry `provider_sync`, which adds `data_collection: deny` to the batch routing block.
  - **Leader-first scheduling.** One request per packet (episode) is sent first. That packet's other requests are
    released only when the first has returned, so they read the cached rubric and packet prefix (0.05× input)
    instead of each writing it (2× input). battery-r2's Opus run predates this: with 8 requests in flight it wrote
    250k cache tokens, against 12k for the batched Fable run of the same 36 items.
- **Abandonment.** A stalled batch is not cancelled; an operator marks it abandoned (`--abandon-open-batches REASON`,
  ledger event `batch_abandoned`, with the batch status at that moment).
  - Its requests are re-issued in the same pass under fresh custom ids (attempt digit + 2), so abandonment does not
    consume a retry pass and no custom id is ever reused.
  - Anything the abandoned batch returns later is never collected or used. OpenRouter still bills it, which is
    accepted.
  - Without the flag, an open batch is always collected, never skipped.
- **Unchanged.** The judges, pinned snapshots, rubric, request bodies, blinding, schema, validation, adjudication rule
  and battery thresholds are all as before. `configs/review/judge_v1.yaml` is not edited, so the protocol hash is
  unchanged. The only cost is price: sync is 2× the batch price, and Opus 5.5 sync costs the same per token as a Fable
  batch.
- **Applied.** The second judge on battery-r2 (36 items) and on the dev items. The primary (Fable) and the adjudicator
  stay on batches. battery-r1, a pre-review record only, keeps its Opus batch open as a latency probe.
- **Tests.** `tests/unit/test_g7_openrouter.py::test_sync_mode_*` checks four things:
  - an open batch is collected unless abandoned;
  - abandonment issues fresh ids in the same pass and nothing is re-sent on resume;
  - in-place retry covers 429/503 but not 400;
  - a served mismatch stops the run before anything is recorded.

## Amendment 2026-12-08: credit reservations
- **Observed.** OpenRouter reserves each in-flight request's maximum possible cost: the full `max_tokens` of 16,000
  output tokens at the request's price. A request is refused with HTTP 402 ("would exceed your available credits given
  your current in-flight requests") when the reservations would exceed the account balance. That happened to 27/36
  second-judge requests of battery-r3 (DR-052), with a balance of about $11.
- **Handling.**
  - HTTP 402 raises `JudgeCreditsExhausted`. The round stops with no result recorded, no retry pass consumed and
    nothing frozen; the CLI exits 9 (`blocked_insufficient_credits`), and a re-run resumes.
  - `--batch-chunk N` submits at most N requests per batch and collects each batch before submitting the next. As
    run: battery-r4 N = 9; dev-r1 Fable and adjudicator N = 100 (about $33 reserved at a time instead of about $515
    for 1,559 requests at once); the Fable retest N = 50.
  - `max_tokens` is unchanged, because it is a protocol parameter.
- **Tests.**
  - `test_http_402_stops_the_round_without_recording_or_freezing`
  - `test_batch_chunk_collects_each_batch_before_submitting_the_next`
