# INCIDENT 2026-12-07: chat readout voided two-query P04 submissions (duplicate `ranked_genes` artifact)

Status: resolved (readout fixed, readout hashed into the chat config, chat pilots regenerated). Found by: G6
hand inspection of the dry-run matrix (`$PE/reports/g6/20261207T151234Z`). P04 `ok` rates there were 0.00–0.22 for
every chat system and 1.00 for the profile systems.

## What happened
A P04 episode asks two queries:
- q01 `numeric_delta`: the model answers `genes`, a list of {gene, delta};
- q02 `signed_rank`: the model answers `ranked`, a list of {gene, sign}.

`services/openai_engine.py ChatEngine._profiles` turned the parsed answer into profile artifacts:
- a `delta_profile` from q01;
- **a `ranked_genes` derived from q01** (genes ordered by |delta|);
- then a second `ranked_genes` from q02.

The submission schema allows one artifact per path and kind, so it rejected the submission ("duplicate profile artifact
path"). The front-end ledgered the request as `invalid_output` / `schema`, which is a model failure. Whenever a model
answered both queries, the whole P04 episode, q01 included, scored zero.

This was not a model property, and no hard-stop class was involved:
- no gold or label was visible;
- the scorer and gold are unchanged;
- served == declared held for the code that ran.

## Scope (current configs at the time, G6 pilot, draw 0–2)

| system (config) | P04 requests | voided by the duplicate | other `invalid_output` | `length_limit` | `ok` |
|---|---|---|---|---|---|
| `qwen3_8b_nothink` (`ad97ffe5`) | 74 | 37 | 5 unparseable JSON | 32 | 0 |
| `qwen3_1p7b_nothink` (`cef17f33`) | 74 | 11 | 1 | 61 | 1 |
| `gemma4_e4b_it` (`bba2b1c9`) | 74 | 71 | 2 | 1 | 0 |
| `mistral_7b_instruct_v0p2` (`79b7ff33`) | 74 | 0 | 24 | 47 | 3 |
| `qwen3_8b_think` (`b6cd9466`) | 74 | 7 | 34 | 11 | 22 |
| `qwen3_1p7b_think` (`7b1f90fb`) | 74 | 30 | 15 | 29 | 0 |

That is 156 of 444 chat P04 requests. Other families are unaffected: only P04 produces two profile specs. Other engines
are unaffected: CellGemma and C2S emit one artifact per kind natively, and CellWhisperer declares P04 unsupported. The
composite systems use `ChatEngine` and would have been affected, but none had run a pilot yet.

The truncation and unparseable-JSON failures in the table are the models' own and stay as measured. They are output,
not readout. For example, the `qwen3_8b_nothink` lists repeat genes (COX5A three times) until the cap.

G5 missed this. The chat smokes and template parity check prompt rendering and single-query parsing. The only
`_profiles` unit test covered a `delta_profile` alone.

## Fix
1. **Readout.** `_profiles` writes the |delta|-derived ranked list only when the answer has no explicit ranked list.
   With q02 answered, its own list is the one `ranked_genes` artifact. The scorer reads `ranked_genes` only for an
   answered `signed_rank` query, so the derived list never scores. Its only effect was the collision.
   - Test: `tests/unit/test_g5_chat_engine.py::test_p04_explicit_ranked_list_is_the_only_ranked_artifact` (both
     queries; the schema rule; q01 alone).
2. **Provenance (DR-047 amendment).** The chat readout was not part of the chat systems' config hash; only the
   composite hashed it. Old (buggy) and fixed rows would have shared request ids and ledger replays.
   - `models/manifest.system_config` now carries `readout_sha256: {chat_engine: sha256(openai_engine.py)}` for every
     chat system. Profile engines already carried theirs (DR-047).
   - New hashes: `qwen3_8b_think` ad5dfdb5, `qwen3_1p7b_think` c3853086, `qwen3_8b_nothink` b88bcafc,
     `qwen3_1p7b_nothink` bcdbe269, `mistral_7b_instruct_v0p2` e094fd6d, `gemma4_e4b_it` 0691c49a; composites
     `cellgemma_plus_qwen3_8b` cf1fddc3, `_shuffledtool` 28fde96f, `_withheldtool` 41b54f38.
   - Unchanged: CellGemma 67db0807, C2S/Pythia (DR-047 values), CellWhisperer.
3. **Regeneration.** The chat pilots were regenerated on the full `all15` plan under the new hashes:
   - jobs 32090037 (think ×2, `pilot-g6-think16k-20261207`), 32090038 (Qwen non-thinking ×2) and 32090039 (Mistral,
     Gemma-4);
   - the superseded jobs were cancelled: 32064253 think-k7 (running, old hash), and the pending P06-only and P05-only
     follow-ups 32076108, 32076110 and 32064254;
   - the composite pilots (32072689, 32076118, 32088404, 32088406) had not started and run the fixed code.

   Old-hash receipts and ledgers stay in place. The pilot report reads current configs only, so they are not used.

## Result after regeneration (G6 pilot, draws 0–2, new config hashes)

| System (config) | Job | P04 `ok` before → after | `invalid_output` after | `length_limit` after | `invalid_output:schema`, all families, after |
|---|---|---|---|---|---|
| `qwen3_8b_nothink` (`b88bcafc`) | 32090038 | 0 → 38 | 3 (unparseable JSON) | 33 | 0 |
| `qwen3_1p7b_nothink` (`bcdbe269`) | 32090038 | 1 → 13 | 2 | 59 | 0 |
| `gemma4_e4b_it` (`0691c49a`) | 32090039 | 0 → 70 | 4 | 0 | 0 |
| `mistral_7b_instruct_v0p2` (`e094fd6d`) | 32090039 | 3 → 3 | 26 | 45 | 0 |
| `qwen3_8b_think` (`ad5dfdb5`) | 32090037 | 22 → 25 | 38 | 11 | 0 |
| `qwen3_1p7b_think` (`c3853086`) | 32112417 | 0 → 29 | 22 | 23 | 0 |

- **Every request now parses or fails for the model's own reasons.** Each system made 2,634 requests on the `all15`
  plan, and no request in any family is `invalid_output:schema`.
- **Mistral is unchanged because it was never affected.** It never answered both P04 queries.
- **The remaining `qwen3_8b_think` P04 failures were read one by one.** All 38 close `</think>` and write an
  `answers` object:
  - 30 are invalid JSON: an array closed early, or a missing `{`.
  - 8 decode as a complete `{"answers": [q01]}` with q02 written after the object, plus a stray closer. This is
    the DR-032 "complete object + stray closers" class. Strict parsing keeps them invalid. The registered lenient
    sensitivity cannot re-score P04 host-side (`repaired_needs_profiles_kept_strict`), and would recover only q01
    anyway.
- **Rerun logistics for `qwen3_1p7b_think`.** Job 32090037 was cancelled right after its 8B stage ended (rc 0,
  summary written) and before its 1.7B stage wrote anything. The 1.7B run was moved to its own GPU (job 32112417),
  so two writers never generated the same request.
- **The composites ran the fixed code from their first pilot** (jobs 32072689, 32076118, 32088404, 32088406), so
  they have no "before". Their P04 results are 29, 37 and 57 `ok` of 74 for `cellgemma_plus_qwen3_8b` (`cf1fddc3`),
  `_shuffledtool` (`28fde96f`) and `_withheldtool` (`41b54f38`), with 0 `schema` failures. The 44 failures of the
  unablated composite were read: in all of them the model closes `answers` after q01 and writes q02 outside it. 23
  are invalid JSON and 21 are a complete q01-only object followed by stray text (the DR-032 class).
- **Superseded summaries** were moved to `predict/_superseded/chat_p04_ranked_readout/` in both runs. They are
  `mistral` 32049221, `gemma4` 32064094, `qwen3_{8b,1p7b}_nothink` 32063963 and `qwen3_{8b,1p7b}_think` 32049219.
- **Packaging.** Each regenerated system was packaged on all six pilot releases, draws 0–2. All 18 receipts per
  system passed, with 0 missing trials, 0 trial exceptions, and every trial served by ledger replay.

## Lesson
Any code between the model's text and the submitted artifacts is part of the served configuration, and must be in the
config hash of every engine that uses it. A G6 matrix with per-cell `ok` rates beside the counts is what surfaced it.
Complete cells alone would have hidden it.
