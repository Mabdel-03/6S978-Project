# DR-058: a sandbox teardown race failed 29 G9 packaging parts

Status: **accepted and implemented 2026-12-13.** Host tooling only. Task trees, prompts, releases, configs, predictions
and the frozen scorer are unchanged, and `harbor/hpc/guard.py` is not part of the final freeze.

## What happened

Packaging replayed the stored answers of the 17 finished G9 systems: 303 parts (one system, release and draw each),
116,938 trials. Nothing was missing or duplicated, every answer came from the ledger, and every trial used the separate
verifier. 55 trials in 29 parts recorded a `ProcessLookupError`.

**Cause.** When Harbor 0.27 stops a sandbox it sends SIGTERM, waits 5 seconds, then calls `kill()`. If the server exits
just as the wait ends, asyncio raises because there is no process left to kill. Harbor records that as a trial exception
and skips the rest of the cleanup.

**Effect on results.** None on grading: the agent had finished, and all 55 trials were still graded. But the packaging
rule says that any trial exception fails the whole part, and the final report uses passed parts only (DR-057 §2).

## Decision

1. **The rule stays.** A part with a trial exception is not evidence, even when the exception looks harmless.
2. **The race is fixed in our guard hook.** If `stop()` raises `ProcessLookupError` and the server has exited, `stop()`
   runs again: it skips the kill and finishes the cleanup. If the server has not exited, the error is still raised. The
   hook counts these cases as `stop_races` in the Harbor log.
3. **The 29 parts are packaged again** from the same ledger, with the same id lists (checked by hash). The failed receipts
   stay on disk, and the report lists them as `not_passed`.

## Verification

- `tests/unit/test_dr058_guard_stop.py`: the cleanup finishes after the race, a live server still raises, other errors
  are not swallowed, and asyncio behaves as described.
- Receipt check (`runs/_plans/final_g9/package/check_receipts.py`): every job gave its three receipts, and every config
  and manifest hash is in the final freeze.
- Repeat jobs (`runs/_plans/final_g9/package/repack.jobs`): all 29 parts passed on 2026-12-13. The 17 systems now have
  116,938 accepted trials with no exception, no missing trial and no duplicate. In the parts packaged with the fixed
  hook, it handled 13 further races.
- Host regrade of every accepted trial of the 17 systems: 116,938 of 116,938 byte-identical to the container's files
  (`runs/g9-regrade-*`).

## Also recorded

- **The first host regrade jobs did nothing.** The wrapper stopped within a second on a shell pipe error. They were
  submitted again after the fix, to run on passed receipts only.
- **Some G9 rewards were seen before the final report.** While checking a receipt on 2026-12-13, the printed summary
  included the mean rewards of one system, `qwen3_8b_think`, draw 0, on I02, M01, M02 and S01–S03. The plan was to read
  no G9 score before the report. The analysis code, tables, comparators and registered comparisons were already fixed
  (DR-056, DR-057, the final freeze), and nothing was changed in response. Receipt checks no longer print rewards.
