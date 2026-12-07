# cellwhisperer_v1 — CellWhisperer CLIP v1 + LLaVA/Mistral-7B chat (frozen native)

Systems: `cellwhisperer_v1` (primary) and the variants `cellwhisperer_v1_noz`, `cellwhisperer_v1_loglik` and
`cellwhisperer_v1_loglik_noz` (`configs/models/systems.yaml`). Spec §11.5.

Code:
- `models/cw_prompting.py`: protocol (Z input, rendering, parser, log-likelihood items).
- `services/cw_engine.py`: py3.12 engine, Z cache, served==declared check.
- `engines/cw_worker.py`: py3.10 worker in env `pe-cw`.
- `engines/cw_parity.py`: official-output parity.
- `models/cw_lock.py`: snapshot and lock.
- `slurm/pe_cw.sbatch`: worker, health check, then `run predict`.
- `slurm/pe_cw_lock.sbatch`: builds the snapshot and lock.

## Release and lock

- `locks/models/cellwhisperer_v1*.json` hold one content-addressed snapshot,
  `$PE/models/cellwhisperer_v1/snapshot`, with files_digest `b333cf8f…`. Each blob is named by its sha256, and
  `verify_snapshot` passes.
- The snapshot contains:
  - `cellwhisperer_clip_v1.ckpt` (sha256 `f152d591…`; this is the lock `revision`);
  - the chat model `chat/default` (`Mistral-7B-Instruct-v0.2__cellwhisperer_clip_v1___default`; archive sha256
    `8c7215e7…`);
  - Geneformer 12L-30M weights and the gene dictionaries;
  - BioBERT v1.1 @551ca18e for the CLIP text tower. It is loaded and then overwritten by the checkpoint state
    dict, and is offline from `snapshot/hf_hub`;
  - CellWhisperer's `config.yaml`;
  - a benchmark-generated `resources/ensembl_gene_symbol_map.csv` built from the locked HGNC table. Without this
    file the processor would call BioMart over the network. Our inputs always carry Ensembl ids, so the map is
    never consulted for them.
- Code pins:
  - epigen/cellwhisperer @29843cf;
  - its LLaVA fork @59a00c2;
  - Geneformer @17203854, from `$PE/src-mirror/Geneformer-1720385`;
  - UCE @436f9995, from `$PE/src-mirror/UCE-436f999`. UCE is imported by `cellwhisperer.jointemb` but never
    used; the git-archive install lacked the submodule.
- `configs/models/serving.yaml` `cw_worker` declares the sha256 of each installed package's `.py` files, and the
  worker reports them in `/health`.

## Native path (what the model sees)

1. Input:
   - The input is the episode's single `profile` baseline input. This is the public matched-control asset
     (`hgnc_ids`, `mean_tp10k`, …), and its file sha256 must equal the episode-declared `sha256`.
   - HGNC ids are mapped to Ensembl through the locked HGNC table. Genes with no Ensembl id, and a second HGNC id
     on the same Ensembl id, are dropped and counted.
   - The result is a 1 × G pseudobulk of `mean_tp10k` values.
   - Coverage is recorded per asset: genes mapped, in the Geneformer vocabulary, and nonzero in the vocabulary.
2. Z_CW:
   - CellWhisperer's released `GeneformerTranscriptomeProcessor` computes counts / n_counts × 10⁴ / Geneformer
     median, ranks descending and truncates at 2,048 tokens.
   - The CLIP v1 transcriptome tower (`get_transcriptome_features`, fp32) then gives a 2,048-d vector, which is
     L2-normalised.
   - Every request tokenises twice and embeds twice. The two results must be identical, otherwise the request is
     an infrastructure error.
   - Results are cached per (asset sha256, HGNC sha256, ckpt, Geneformer dictionaries, CellWhisperer and
     Geneformer code) under `<run>/cellwhisperer/z/`.
3. Chat:
   - The model is `LlavaLlamaForCausalLM`, the checkpoint's own config.json architecture, in bf16, with the slow
     sentencepiece tokenizer as in LLaVA training.
   - The `mlp2x_8t_gelu` projector turns Z into 8 prompt tokens.
   - The template is CellWhisperer's `mistral_instruct`, which gives `[INST] {user text}\n<image> [/INST]`. This
     follows the CellWhisperer training layout, with Z as the single `<image>`.
4. Limits:
   - The released `tokenizer_model_max_length` of 2,048 is NOT lifted.
   - LLaVA would silently truncate a longer spliced prompt. The worker instead refuses it with HTTP 422, which
     becomes `length_limit` / `context_overflow`.
   - The limit is checked per conversation (protocol 3). A protocol-2 all-query P01/P02 prompt was at most 1,334
     tokens (bytes + template bound) plus 7 for the image, and a single-query conversation is far shorter.
   - Generation is capped at 1,024 new tokens per conversation, the official model_worker cap. Hitting the cap drops
     that query as `max_new_tokens`.
5. Decoding:
   - Decoding is greedy (`do_sample=False`, `num_beams=1`, no repetition penalty).
   - Source: the checkpoint's `generation_config.json` sets only bos/eos (the transformers default is greedy), and
     the bio_reasoning cw_bench port generates greedily (`generation.greedy: true`).
   - The web demo's temperature 0.2, top_p 0.7 and repetition_penalty 1.2 are UI defaults, not checkpoint
     settings, and are not used.

## Prompt and answers (generate track, `cellwhisperer_v1` and `_noz`; protocol `pe-cw-protocol-3`, DR-020)

**One conversation per answerable query.** Every closed-class (and `synthetic_value`) query of an episode is asked
in its own conversation. The text is deterministic and compact, and the Z and no-Z variants get identical text. Each
conversation contains:
- the shared header: the episode question, the context, the interventions and non-annotation evidence;
- `Query:` followed by exactly one line, `qNN GENE (HGNC:…)`, plus condition, contrast and options where they differ;
- the format line, with placeholders only: `Reply with exactly one line per query and nothing else. Each line is the
  query id, a colon and your answer, optionally followed by your probability for that answer in parentheses, e.g.
  "qNN: <answer>" or "qNN: <answer> (<probability>)". Allowed answers: de, not_de.`;
- the same Z as the single `<image>` (none for `_noz`);
- the assistant turn pre-filled with that query's id and a colon (`qNN:`).

The pre-fill follows CellWhisperer's own evaluation, which starts the response with an answer prefix such as "This
cell is a". The prefix goes into the prompt after `[/INST]` using the cw_bench `encode_choice` layout. The parser
reads the prefix plus the generated text. The worker echoes the prefix, and the engine checks it. The conversation
prompts are byte-identical to the log-likelihood track's per-query prompts.

How the conversations are run and combined:
- **Batching.** The conversations of an episode go concurrently through one engine-side pool
  (`inflight_conversations: 32`). The worker batches them with other episodes' conversations, up to 8 per batch.
- **Merging** (`cw_prompting.merge`).
  - A conversation contributes only an answer to its own query.
  - Lines naming another episode query are counted (`foreign_query_ids`) and ignored.
  - The episode is `ok` if any query is answered; the rest are scored missing.
  - If none is answered, the episode is `length_limit` when every conversation hit a length limit (code
    `context_overflow` if any was refused, else `max_new_tokens`); otherwise it is `invalid_output` /
    `no_valid_answers`.
- **Limits, per conversation.**
  - The 2,048-token limit is checked per conversation. A refusal (HTTP 422) drops that query as `context_overflow`.
  - The cap is `max_new_tokens_per_conversation: 1024`, the official cap, not lowered. A capped conversation drops
    its query as `max_new_tokens`.
  - `budget.max_generated_tokens` applies per conversation.
  - `usage.n_calls` is the number of conversations, and the token counts are sums over conversations.

**Protocol history** (results below):
- **Protocol 1.** All queries were in one prompt, with a concrete example answer `"q01: de (0.80)"` in the format line
  and no pre-fill.
  - With Z, the replies were sample descriptions.
  - Without Z, the model copied the example.
- **Protocol 2.** All queries were in one prompt, with the placeholder format line above and the pre-fill `q01:`.
  - The model answered only q01: 1,041 queries asked, at most 40 answered.
  - This is a protocol artifact, not a model property.
- **Protocol 3.** One query per conversation, as above.
- Each change was decided from raw text and parse diagnostics only, with no labels.

No numeric control values are listed: the transcriptome enters only as Z. The gene-annotation evidence is used
only to name genes. Labels and gold never reach the prompt.

Parsing is strict and per line (`cw_prompting.parse`):
- A line `qNN: <option>` gives a label-only answer, with `probabilities` null. This is the schema's form for "no
  probability stated": the scorer scores the label and excludes the answer from probability metrics. It is never
  filled with a one-hot.
- `qNN: <option> (p)` on a two-class query gives `{option: p, other: 1 − p}` exactly as stated.
  - A p below 0.5 contradicts the label. It is kept as stated, so the scorer reports `internally_inconsistent`, and
    the parse report flags it.
  - On a query with more than two options, a single p becomes label-only and is flagged.
- The following make that query missing:
  - labels outside the options;
  - p outside [0, 1];
  - wrong separators.
- Duplicates void both copies. Unknown query ids and prose lines are counted.
- Zero valid answers gives `invalid_output` / `no_valid_answers`.

## Separate tracks and ablations

- **`*_loglik`** is the T-M10 closed-class track. It is a separate system config and a separate ledger, and is
  never mixed with generated answers.
  - Each closed-class query gets its own prompt: exactly the protocol-3 generate conversation for that query.
  - The assistant prefix is `qNN:`, and each option is scored teacher-forced. The cw_bench `encode_choice`
    layout is used: only the option tokens count.
  - The per-token mean log-likelihood goes through a softmax over the options to give probabilities, with no
    label.
  - Scoring batches only the items of one request, so it is bit-reproducible (`deterministic = True`).
- **`*_noz`** is the T-M03 ablation. It uses the same weights, template and text, but no Z is computed or sent and
  there is no `<image>` placeholder.
  - Its registry flag `drop_embedding: true` changes the system-config hash.
- **T-M03 proof.** A forward hook on `mm_projector` counts calls, rows and the input norm of each Z row. A
  forward pre-hook on the language model records the spliced length of the first forward.
  - Every conversation's response carries these counters. The raw record keeps them per conversation together
    with a summary: projector calls per conversation, number of conversations whose projector ran, spliced-length
    matches and batch sizes. The parse report (`<run>/parse/*.jsonl`) does the same.
  - The engine requires the following of every conversation, otherwise the whole request is an infrastructure error
    and is never scored:
    - Z conversations: at least 1 projector call, 8 spliced tokens, projector rows = output rows = batch size,
      output shape `[B, 8, 4096]`, input norm ≈ 1, and first-forward length equal to the declared spliced length.
    - No-Z conversations: 0 projector calls.
- **Parity status.** Every raw record, parse-report line and predict summary carries `parity_status` from
  `parity.yaml` `cellwhisperer_v1_outcome`. The value is `failed_primary_near_tie` (DR-020).

## Interfaces CellWhisperer does not have (`unsupported_interface`, reported separately, never zeros)

- `metadata_only` views, which have no control transcriptome. To keep the Z / no-Z populations identical, the
  `_noz` and `_loglik` variants refuse them too.
- Episodes with more than one control profile, because CellWhisperer takes one transcriptome per prompt.
- Claims.
- `numeric_delta`, `signed_rank` and `program_activation` queries: these are unanswered. `synthetic_value` is
  answered on the generate track only.

## Serving and identity

- One worker process serves every variant, because they share the same weights. It listens on 127.0.0.1 with a
  bearer key from a mode-600 file.
- Generation is batched across concurrent requests:
  - up to 8 per batch, all with Z or all without;
  - left padding, applied only for batches larger than 1;
  - the engine declares `deterministic = False`.
- `run predict` compares `/health` with the lock and with `serving.yaml` `cw_worker`. Any difference is a hard stop
  (exit 3). The comparison covers:
  - the snapshot path, the ckpt sha256, and every file's bytes, blob and sha256;
  - the Geneformer dictionaries;
  - the 2,048 limit, the cap, the projector, the template, decoding, dtypes and batching;
  - library versions and the sha256 of the package code and of the worker source.

## Parity and smoke (G5)

### Official-output parity (`$PE/runs/g5-cw-parity/`, tolerances in `configs/models/parity.yaml`)

The reference is the bio_reasoning cw_bench recorded outputs (torch 2.7.1, bf16). Ours are recomputed by
`engines/cw_parity.py` in `pe-cw` (torch 2.1.2) on an H100.

**Primary (`receipt.json`, disease fl): FAIL.** One criterion missed by one item.

| Stage | Result | Declared | Verdict |
|---|---|---|---|
| (a) Z, batched, 1,621 samples | max abs 1.69e-6, min cos 0.99999976 | 1e-3, 0.9999 | pass |
| (a2) Z through the served path (`/embed` code), 28 samples | min cos 0.99999994, tokens equal 100 % | cos ≥ 0.999 | pass |
| (b) control scoring, recorded Z, 192 items / 16 questions | max \|Δ logp_mean\| 0.0429, median 0.0041 | 0.05, 0.01 | pass |
| (b) argmax agreement, sum / mean | 1.000 / **0.9375** | ≥ 0.95 both | **FAIL** |
| (b) with served Z | max 0.053, median 0.0032, argmax 1.000 / 0.9375 | | |
| (c) generation, 12 replies, 128 tokens | exact 0.333, exact-or-prefix16 0.917 | ≥ 0.80 | pass |

The single flip is a near-tie. The reference gap is 0.006: "naive thymus-derived CD4-positive, alpha-beta T cell"
scores −0.5710 against −0.5769 for "CD4-positive, alpha-beta T cell", which is inside bf16 noise. With n = 16
questions, one flip is 0.0625, so the declared 0.95 threshold allowed no flips at all.

**G5 row: `failed_primary_parity` (DR-020).** The primary criterion is not re-declared. CW runs proceed, and every
CW result row and summary carries `parity_status: failed_primary_near_tie`, read from `parity.yaml`
`cellwhisperer_v1_outcome`.

**Extended (`extended/pooled.json`, fl + ra + ss + t1dm): PASS, recorded as post-hoc exploratory evidence only
(DR-020).** This was declared in `parity.yaml` after the primary failed and before any extended output existed. It
does not change the primary verdict.

| Pooled: 66 samples, 132 questions, 1,430 items | Result |
|---|---|
| max / median \|Δ logp_mean\| | 0.0494 / 0.00366 |
| argmax agreement, sum / mean | 0.985 / 0.985 |
| option token counts equal | 1.000 |
| Z per disease (ra 711, ss 555, t1dm 850 samples) | max abs ≤ 1.46e-6 |

Per-disease agreement (sum / mean): fl 0.982 / 0.964, ra 1 / 1, ss 1 / 1, t1dm 0.969 / 1.

### Protocol-3 smoke (`$PE/runs/smoke-cw-protocol3-20261207/`, P01 dev)

The final smoke is job 32032768, after the transport fix (DR-020): 0 infrastructure errors and 0 transport
retries. It ran on the same episodes (`--limit 20`, plus the 40 `baseline_profile` episodes):
- `cellwhisperer_v1` (Z): 917 of 917 queries dropped as `label_not_in_options`, 0 answered.
- `cellwhisperer_v1_noz`: 493 of 1,041 queries answered (0.47) and 548 dropped as `label_not_in_options`.
- `metadata_only` episodes are `unsupported_interface` (11 per system): there is no transcriptome to encode.

These are the same patterns as the two earlier attempts, archived as `…-attempt1` and `…-attempt2`, which lost
3–8 % of requests to connection resets. The table below is from attempt 2. The G6 pilot runs under text protocol 2
(DR-034), so the CW config hashes change (`cellwhisperer_v1` `c7dea48d…`); the protocol-3 conversation itself is
unchanged.

| | `cellwhisperer_v1` (Z) | `cellwhisperer_v1_noz` |
|---|---|---|
| ledgered episodes | 39 invalid_output | 35 ok, 3 invalid_output |
| queries answered / asked | 0 / 1,041 | 497 / 1,041 (0.48) |
| predicted classes | none | not_de 473, stated P(de) ≤ 0.01 |
| reply pattern | 976 sentences "GENE (HGNC:…) is differentially expressed relative to non-targeting control cells (de)…" | 473 `qNN: not_de (0.99…)`; 480 repeat the gene line |
| T-M03 | 1 projector call on all 1,041 conversations; spliced length equal 1,041/1,041 | 0 calls on all 1,041 |

- With Z, the model states "de" in prose for almost every gene. The strict parser drops these replies
  (`label_not_in_options`), so no Z answer is scored.
- Without Z, about half the queries are answered, every one `not_de`.
- Both are single-class outputs (verdict collapse), not measured discrimination.
- Audit replays (batch composition differs) gave identical text in 170 of 176 no-Z conversations.

### Protocol-2 smoke, history (`$PE/runs/smoke-cw-20261207/`, P01 dev, `--limit 20`)

The smoke ran with `PARITY_GATE=0` because the primary parity failed (see above). Jobs 32010454 and 32010543 ran on
`ou_bcs_high` H100.

| System | ok | invalid_output | unsupported_interface |
|---|---|---|---|
| `cellwhisperer_v1` | 2 | 7 (`no_valid_answers`) | 11 (`metadata_only`) |
| `cellwhisperer_v1_noz` | 9 | 0 | 11 |
| `cellwhisperer_v1_loglik` | 9 | 0 | 11 |
| `cellwhisperer_v1_loglik_noz` | 9 | 0 | 11 |

For `cellwhisperer_v1`, an extra pass (writer `$JOB-extra`) covered 40 more `baseline_profile` episodes. Over the
40 distinct ledgered episodes, 4 were ok and 36 were invalid.

Raw outputs, generate track:
- Every reply is one line and answers only `q01`, although 1,041 queries were asked across the 40 episodes.
- With Z, the 41 raw outputs are the 40 episodes plus one audit replay:
  - 23 are sentences, "GENE (HGNC:…) is differentially expressed relative to non-targeting control cells (de).",
    which the parser drops as `label_not_in_options`;
  - 14 are near-misses, "GENE (HGNC:…) - not_de (0.999999999999999)", which repeat the query line instead of
    answering after the prefix and are also dropped;
  - 4 are `q01:de (0.999999999999999)`.
  - Answered labels: de 4/4. The implied labels, unscored, are de 27 and not_de 14.
- No Z: 9/9 are `q01:not_de (0.999999999999999)`.

Log-likelihood track (probabilities over {de, not_de}):

| System | Answers | argmax | P(de) mean (median, range) |
|---|---|---|---|
| `_loglik` (incl. determinism audit replay) | 388 | not_de 388 | 0.141 (0.131, 0.029–0.339) |
| `_loglik_noz` | 194 | not_de 194 | 0.099 (0.096, 0.037–0.228) |

On the shared 194 queries, Z raises P(de) by about 0.04 on average (mean \|Δ\| 0.054). The Pearson correlation of
P(de) between Z and no-Z is 0.455.

**Class collapse.** On every track, every scored answer is a single class: de for generate with Z (4 answers),
not_de for generate without Z, and not_de by argmax for loglik. In addition, generate answers only the first query
of each episode. The with-Z text does vary (implied de 27, not_de 14), but 37 of 41 replies fail the format. Treat
any "at chance" P01 result for CellWhisperer as verdict collapse or format failure, not as a measured inability.

T-M03 counters:
- `projector_calls` was 1 on every Z request (generate batch sizes 1, 6 and 8; loglik one forward per request) and
  0 on every no-Z request.
- The spliced length always equals the declared length.

Live audit:
- `cw-loglik`: 9/9 replays are byte-equal.
- `cw-loglik-noz`: 18/18 replays are byte-equal.
- `cw-generate` is declared non-deterministic (cross-request batching), so it is audited by distribution only. Its
  one replay, at batch size 1 against batch size 8 in the ledger, produced identical text and output ids. The
  response bytes differ only because the T-M03 record carries the batch size.

Z QC (per asset):
- 2,048 Geneformer tokens, truncated at 2,048.
- HGNC→Ensembl coverage 99.98–100 %, with about 97 % of mapped genes in the Geneformer vocabulary.
- The repeat difference is 0. This is partly by construction, because the released `FrozenCachedModel` caches tower
  outputs in memory.

Protocol 1 was replaced by protocol 2. Its smoke is archived at `$PE/runs/smoke-cw-20261207-protocol1/`:
- The protocol-1 format line contained a concrete example, `"q01: de (0.80)"`.
- With Z, 49/49 replies were sample descriptions and none were answers.
- Without Z, 9/9 replies copied the example verbatim.
- The change to protocol 2 was made for format compliance only. It was based on raw-text inspection, with no labels
  or scores looked at.

## Deviations from the reference implementation (and why)

- **Pseudobulk.**
  - We use `mean_tp10k`, the mean of per-cell counts per 10⁴.
  - cw_bench uses summed raw counts, but the public asset carries no raw counts.
  - Geneformer normalises each profile to 10⁴ and then divides by the gene medians, so the ranking is identical
    up to how the per-cell normalisation is averaged.
- **Tokenizer and model class.**
  - We use the slow tokenizer and `LlavaLlamaForCausalLM`, from the checkpoint config.
  - The official web worker picks `LlavaMistralForCausalLM` with a fast tokenizer by path name. The LLaVA training
    code and cw_bench use the slow tokenizer and the config architecture.
- **Decoding.** We decode greedily with no repetition penalty (see Native path).
- **Limit.** We refuse prompts over 2,048 tokens instead of truncating silently. cw_bench lifted the limit
  instead.
- **Environment.**
  - The env `pe-cw` has torch 2.1.2+cu121, while the cw_bench reference ran torch 2.7.1+cu126; transformers is
    4.48.3 in both.
  - The chat model is bf16, so log-likelihoods differ by bf16 noise. The parity tolerances were declared before
    the run (`configs/models/parity.yaml`).
- **Batching.** Cross-request generation batches are not bit-reproducible. This is declared, and live audits
  compare distributions.
- **Private project root.**
  - `cellwhisperer.config` resolves PROJECT_ROOT from `./config.yaml`. If the config were a snapshot symlink, that
    would resolve into the blob store, the ensembl map would not be found, and the processor would call BioMart.
  - The worker therefore builds a private root under `$TMPDIR`. It holds a real copy of the locked `config.yaml`
    (sha checked) and a `resources` symlink into the snapshot. `CELLWHISPERER_CACHE` points inside the root.
  - The worker asserts that the map exists before loading.
- **Prompt protocol 2 and the assistant prefix.**
  - The protocol-1 format line had a concrete example (`"q01: de (0.80)"`) and no prefix.
  - Protocol 2 uses placeholders and pre-fills `q01:`.
  - The change was made after the protocol-1 smoke, for format compliance only, from raw text with no labels. That
    smoke is archived.
- **Worker changed after parity.** The only change was the optional assistant prefix on `/generate`. With an empty
  prefix, `encode_prompt` produces the same ids as before. Parity stage (c) calls it without a prefix, and stages
  (a), (a2) and (b) do not use it. The parity receipt therefore records the worker sha from before this change.
- **Parity gate.** The smoke ran with `PARITY_GATE=0` despite the primary parity FAIL (one near-tie flip). The
  extended parity was declared after that failure; it passed, and it does not overturn the primary verdict.
