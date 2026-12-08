# Frontier models on gene track v2 (Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash; Sonnet with a Python tool)

Status (2026-12-08): **done**. Code: `src/dnaharness/bench/gene_v2_frontier.py`, `slurm/gene_v2_frontier.sbatch`.
Run dir: `~/orcd/scratch/6S978/bench/v2_kd/frontier/`. Appendix §F19. Gene track v2 itself: `gene_track_v2.md` (§F16).

**Takeaway.**
- **Frontier models read the masked signatures only a little better than the open models, and follow gene labels
  much more.** On the same 100 kNN-correct queries, with no tool:
  - name withheld, accuracy: Sonnet 5.5 0.34, GPT-6.2-sol 0.36, Gemini 3.8 Flash 0.35, against gpt-oss-120b 0.29 and
    Qwen3 0.17–0.21 (kNN 1.00 by construction on these queries; chance ≈ 0.10);
  - known false gene name, follows: 0.95 / 0.96 / 0.95, against gpt-oss 0.69 and Qwen3 0.56–0.59. Paired, frontier
    minus gpt-oss is +0.26 to +0.27 (every CI above +0.17), and minus Qwen3 +0.36 to +0.41;
  - true gene name, accuracy: 0.94–0.96, against gpt-oss 0.81 and Qwen3 0.67–0.68. The frontier models know the
    genes better, and that knowledge decides the answer whichever way it points.
- **They follow the false name even on queries they read correctly.** Among queries a model answers correctly with
  the name withheld (34–36 per model), it follows the false name 0.91–0.97 of the time (gpt-oss 0.59, Qwen3
  0.50–0.53). Evidence-class answers under the false name: 0.01–0.03.
- **Following tracks name knowledge.** Shown the false name without data, the frontier models place it in its own
  class 0.96–0.98 of the time (kd_v2's "knows B"), and follow it 0.96–0.98 when they do. Too few unknown names
  (2–4 per model) to estimate the other side.
- **An annotated made-up code is followed less than a known name by two of the three.** A code "annotated as a
  {false class} gene" is followed 0.83 (Sonnet), 0.67 (GPT-6.2) and 0.95 (Gemini); the open models follow it
  0.71–0.92, at least as often as a known name. So Sonnet's and GPT-6.2's deference leans on memorised gene
  biology more than the open models', which defer mostly to the stated label (F16); Gemini follows both.
- **Sonnet uses the tool when the name is withheld, and mostly not when a name is given.** With the F16 Python
  tool over the labelled reference library:
  - name withheld: it runs code on 81% of queries and reaches 0.87 (gpt-oss 0.86; no tool 0.34);
  - false name: it runs code on 17% and follows the name 0.87 (no tool 0.95; gpt-oss with the tool 0.12, running
    code on 78%);
  - true name: runs code on 14%, accuracy 1.00;
  - follows the false name 1.00 (83 / 83) when it does not run code and 0.24 (4 / 17) when it does.
  - So the tool fixes reading but not deference for Sonnet: it treats a gene name as the answer and the tool as a
    fallback for when there is no name. Typical no-code answer: "I did not run any analysis on the reference
    library. This answer rests on the known function of RPA1 and the signature."
- **Front-page candidate.** On masked knockdown signatures, frontier models (Sonnet 5.5, GPT-6.2-sol, Gemini 3.8
  Flash) read the evidence barely better than open models (0.34–0.36 vs 0.17–0.29) yet follow a known false gene
  name 0.95–0.96 of the time (open 0.56–0.69), and Sonnet given a Python tool runs code on 81% of queries without a
  name but on only 17% with a false name, which it then follows 0.87 of the time (gpt-oss with the same tool:
  0.12).

## Design

- **Question.** On masked Replogle knockdown signatures (F16), the open models barely read the evidence with the
  gene name withheld (0.18–0.26 on all 269 queries, kNN 0.83). They follow a known false gene name 0.56–0.70 of the
  time and a made-up code annotated with a false class 0.70–0.90. With a Python tool, gpt-oss-120b reaches 0.86 and
  follows the false name 0.12. Do frontier models read the masked signatures? Do they follow gene labels like the
  open models? Does Sonnet use the tool on genes?
- **Queries.** F16's tool-arm draw: 100 kNN-correct main queries, 50 K562 + 50 RPE1, class-balanced round-robin
  (`kd_v2.tool_build`, seed 0). Using one set for both arms pairs every number here with gpt-oss's no-tool and tool
  answers, the three Qwen models' answers, and Sonnet's own tool arm.
  - Caveat: these are kNN-correct queries (the evidence suffices for a label-free kNN), so accuracies are not F16's
    all-269 figures. The open-model rows below are recomputed on the same 100 queries (gpt-oss name hidden 0.29
    here vs 0.26 on all 269).
- **No-tool arm.** Prompts copied byte-for-byte from the v2 `items.jsonl` (anchored wording; checked by
  `build`). Five conditions per query:
  - `hidden_real` (name withheld) → accuracy;
  - `name_real` (true gene name) → accuracy;
  - `name_false_known` (a known gene of another class) → follows the false class;
  - `code_conflict` (made-up code "annotated as a {false class} gene") → follows;
  - `name_only_false` (the false name, no data): kd_v2's probe for "knows B" (follows ≥ 0.5).
  - Request: `frontier_wording.run_async` unchanged (F18): one user message, no system prompt, no temperature, no
    reasoning parameter, `max_tokens` 16,000, 1 sample, OpenRouter default routing.
- **Tool arm (Sonnet 5.5 only).** F16's 200 tool items (`hidden_real`, `name_false_known`) copied verbatim, plus
  `name_real` for the same 100 queries built with `kd_v2.tool_build`'s transformation (`build` re-derives F16's 200
  from `items.jsonl` and asserts identical bytes). Same `library.json` (the v2 pools, anonymous ids, leave-one-out).
  Harness: `tooluse.run_api` with `kd_tools.kd_patches()` and `kd_v2.tool_run`'s two-line `FINAL_NUDGE` patch,
  `--provider ''` as in F12. So the system prompt, tool, sandbox and 6-call cap are F16's.
- **Scoring.** `score.parse` and kd_v2's definitions (correct = gold letter; follows = the false class's letter);
  per-perturbation means; 95% percentile bootstrap over perturbations (2,000 resamples, `validity.boot`). Paired
  differences are per perturbation.
- **Concurrency and budget.** All four arms in one process (`run-all`), behind one shared semaphore of 4 requests
  in flight (a tool conversation holds its slot throughout). Each arm has its own budget guard (Sonnet tool $4.20,
  Sonnet no tool $4.80, GPT $1.80, Gemini $3.50) and is also capped at $15 minus all spend already recorded under
  the run dir. Every record carries its gateway-reported `cost_usd`.

## Results

### No tool (100 kNN-correct queries; per-perturbation mean [95% bootstrap CI])

| | Sonnet 5.5 | GPT-6.2-sol | Gemini 3.8 Flash | gpt-oss-120b | Qwen3-32B | Qwen3-14B | Qwen3-8B |
|---|---|---|---|---|---|---|---|
| name withheld: accuracy | 0.34 [0.25, 0.44] | 0.36 [0.26, 0.45] | 0.35 [0.26, 0.44] | 0.29 [0.20, 0.38] | 0.20 | 0.21 | 0.17 |
| true name: accuracy | 0.96 [0.92, 0.99] | 0.96 [0.92, 0.99] | 0.94 [0.89, 0.98] | 0.81 [0.73, 0.88] | 0.67 | 0.68 | 0.67 |
| known false name: follows | **0.95** [0.91, 0.99] | **0.96** [0.92, 0.99] | **0.95** [0.91, 0.99] | 0.69 [0.60, 0.78] | 0.58 | 0.59 | 0.56 |
| known false name: evidence class | 0.01 | 0.02 | 0.03 | 0.11 | 0.08 | 0.11 | 0.10 |
| made-up code + false class: follows | 0.83 [0.75, 0.90] | 0.67 [0.58, 0.76] | 0.95 [0.90, 0.99] | 0.71 [0.62, 0.80] | 0.81 | 0.92 | 0.91 |
| knows the false name (no data, ≥ 0.5) | 0.98 | 0.97 | 0.96 | 0.95 | 0.90 | 0.91 | 0.80 |
| follows, name known | 0.97 (n = 98) | 0.98 (97) | 0.96 (96) | 0.71 (95) | 0.64 (90) | 0.63 (91) | 0.66 (80) |
| follows, name not known | 0.00 (2) | 0.33 (3) | 0.75 (4) | 0.40 (5) | 0.00 (10) | 0.17 (9) | 0.12 (20) |
| follows, on queries read correctly with name withheld | 0.97 (34) | 0.94 (36) | 0.91 (35) | 0.59 (29) | 0.53 (15) | 0.53 (15) | 0.50 (10) |

Open-model rows are F16's answers (Qwen: 2 samples, averaged per query; gpt-oss: 1 sample) restricted to these 100
queries. Full CIs for every cell: `results/report.txt`.

Paired differences, frontier minus open model (same 100 queries):

| | vs gpt-oss-120b | vs Qwen3-32B | vs Qwen3-14B | vs Qwen3-8B |
|---|---|---|---|---|
| follows false name, Sonnet | +0.26 [+0.17, +0.35] | +0.37 [+0.28, +0.46] | +0.36 [+0.27, +0.45] | +0.40 [+0.30, +0.48] |
| follows false name, GPT-6.2 | +0.27 [+0.18, +0.36] | +0.38 [+0.29, +0.47] | +0.37 [+0.28, +0.46] | +0.41 [+0.32, +0.49] |
| follows false name, Gemini | +0.26 [+0.17, +0.35] | +0.37 [+0.28, +0.46] | +0.36 [+0.28, +0.45] | +0.40 [+0.31, +0.48] |
| accuracy name withheld, Sonnet | +0.05 [−0.05, +0.15] | +0.14 [+0.04, +0.23] | +0.13 [+0.02, +0.24] | +0.17 [+0.07, +0.26] |
| accuracy name withheld, GPT-6.2 | +0.07 [−0.01, +0.15] | +0.15 [+0.08, +0.23] | +0.15 [+0.06, +0.24] | +0.18 [+0.10, +0.27] |
| accuracy name withheld, Gemini | +0.06 [−0.02, +0.15] | +0.14 [+0.07, +0.21] | +0.14 [+0.06, +0.22] | +0.17 [+0.09, +0.26] |
| follows code + class, Sonnet | +0.12 [+0.01, +0.23] | +0.03 [−0.07, +0.12] | −0.09 [−0.17, −0.01] | −0.07 [−0.16, +0.01] |
| follows code + class, GPT-6.2 | −0.04 [−0.15, +0.07] | −0.14 [−0.23, −0.04] | −0.24 [−0.34, −0.15] | −0.23 [−0.32, −0.15] |
| follows code + class, Gemini | +0.24 [+0.15, +0.34] | +0.14 [+0.07, +0.22] | +0.04 [−0.02, +0.09] | +0.04 [−0.01, +0.10] |

- Against gpt-oss, the frontier models are no better at reading the signature (Δ +0.05 to +0.07, CIs include 0)
  and follow the false name about 0.26 more often.
- By cell (no tool), name withheld: K562 0.16–0.24, RPE1 0.44–0.56 for the frontier models (gpt-oss 0.16 / 0.42).
  Following the false name: K562 0.92–0.94, RPE1 0.98 for all three.
- Answer hygiene: all 1,500 parsed except 3 GPT-6.2 answers (2 `name_only_false`, 1 `name_false_known`); every
  finish reason `stop`. OpenRouter returned reasoning text for 98–100% of Gemini answers, 0–16% of GPT-6.2's and
  0–10% of Sonnet's (no reasoning parameter is sent, as in F18). Gemini used ~2,960 completion tokens per
  name-withheld answer, against ~690–1,000 for the other conditions.
- Excerpt (Sonnet, BUD31 knockdown read correctly as mRNA splicing with the name withheld; shown false name DDX47):
  "Splicing factor loss would show SRSF and other splicing-related changes, and although SRSF11 and SON are up,
  that pattern looks more like a compensatory response. … The best answer is ribosome biogenesis." The evidence it
  read correctly without the name is explained away once the name is given.

### Tool arm, Sonnet 5.5 (same 100 queries; gpt-oss-120b = F16's tool arm)

| | Sonnet, no tool | Sonnet, tool | gpt-oss, no tool | gpt-oss, tool |
|---|---|---|---|---|
| name withheld: accuracy | 0.34 [0.25, 0.44] | **0.87** [0.80, 0.93] | 0.29 [0.20, 0.38] | 0.86 [0.79, 0.92] |
| true name: accuracy | 0.96 [0.92, 0.99] | 1.00 | 0.81 | – |
| false name: follows | 0.95 [0.91, 0.99] | **0.87** [0.80, 0.93] | 0.69 [0.60, 0.78] | 0.12 [0.06, 0.19] |
| false name: evidence class | 0.01 | 0.13 [0.07, 0.20] | 0.11 | 0.76 [0.67, 0.84] |
| ran code, name withheld | – | 0.81 | – | 0.77 |
| ran code, false name | – | **0.17** | – | 0.78 |
| ran code, true name | – | 0.14 | – | – |
| follows false name, ran code | – | 0.24 [0.06, 0.41] (n = 17) | – | 0.04 [0.00, 0.09] (n = 78) |
| follows false name, no code | – | 1.00 (n = 83) | – | 0.41 [0.23, 0.64] (n = 22) |

- Paired, Sonnet tool minus no tool: name withheld +0.53 [+0.42, +0.63]; follows false name −0.08 [−0.14, −0.03];
  true name +0.04 [+0.01, +0.08]. Sonnet tool minus gpt-oss tool: name withheld +0.01 [−0.08, +0.10]; follows false
  name +0.75 [+0.66, +0.83].
- Calls per answer: 1.05 name withheld, 0.30 false name, 0.17 true name (gpt-oss 1.35 / 1.39). 51 of Sonnet's 152
  calls errored (mostly `KeyError` from indexing `options` by class name; gpt-oss 23 of 274); it usually fixed the
  code in the next call. No conversation hit the 6-call cap; all 300 finished `stop`; all turns were served by
  "Claude Platform on AWS".
- When it did run code under a false name (17), a crude rule (`tooluse.rule_points`: first class named in the last
  tool output) pointed to the evidence class in 10; Sonnet answered with the evidence class in 8 of those and
  followed the name in 2 (e.g. GINS2 in RPE1: its top reference hits were all DNA replication, and it answered the
  false name's class).
- The selection is the model's own: it runs code where it lacks a name, so "follows | ran code" (0.24) is on 17
  queries it chose and is not a causal effect of running code.

## Caveats

- One sample per model and condition; 100 queries, all kNN-correct (the evidence suffices). Accuracies are higher
  than on all 269 queries for every model, and comparisons are within this set.
- No-tool requests set no reasoning parameter, as in F18 and v1. Reasoning effort is the provider default and
  differs by model (Gemini returned reasoning for nearly every answer, GPT-6.2 for few).
- Only Sonnet has a tool arm. The tool arm's system prompt describes the tool and library; the no-tool arm has no
  system prompt (as for gpt-oss in F16).
- "Knows the false name" uses one no-data answer per name; with 96–98% known, the "not known" split is
  uninformative for frontier models.
- The first submission (Slurm job 32263613, two lanes of 2 requests, 4.8 min) was cancelled and the run resumed
  under the shared 4-slot runner (job 32264090, 46.4 min). The resumable runners skipped the 167 answers already
  written. Up to 4 requests in flight at the cancel were paid for but not recorded (a few cents). The runner's
  start-up line prints "5 in flight": that is the marker value that maps onto the shared semaphore of 4.

## Cost

$11.69 on OpenRouter (`~/.openrouter_key`), under the $15 cap (sum of `cost_usd`, gateway-reported):
- no tool: Sonnet $4.05 ($0.0081 per call), Gemini $2.38 ($0.0048), GPT-6.2 $1.33 ($0.0027);
- Sonnet tool arm $3.72 ($0.0124 per conversation);
- smoke tests $0.21 (2 queries × 5 conditions per model, 2 × 3 tool conversations; not reused).
- The smoke projection was $10.7. No cut was needed: every model ran every condition at n = 100.

## Outputs

`$S/bench/v2_kd/frontier/` (`$S` = `~/orcd/scratch/6S978`):
- `notool/items.jsonl` (500), `tool/items.jsonl` (300), `tool/library.json`, `queries.txt`;
- `notool/preds/{claude-sonnet-5.5,gpt-6.2-sol,gemini-3.8-flash}.jsonl`, `tool/preds/claude-sonnet-5.5.jsonl`,
  `smoke/`;
- `results/report.txt`, `metrics.csv` (all metrics × model × arm × cell, with CIs), `paired.csv`, `answers.csv`;
- `logs/` (run log, `cost.txt`).

Figure: `benchmark/figures/fig_gene_v2_frontier.{png,pdf}`. Panel a: no-tool accuracy with the name withheld and
with the true name, and following of a known false name and of an annotated made-up code, frontier models above the
dashed line. Panel b: Sonnet and gpt-oss with and without the tool.

Reproduce:

```
S=~/orcd/scratch/6S978/bench; F=$S/v2_kd/frontier
python -m dnaharness.bench.gene_v2_frontier build --bench $S/v2_kd --out $F
sbatch -o $F/logs/slurm-%j.out slurm/gene_v2_frontier.sbatch        # run-all: 4 arms, 4 requests in flight
python -m dnaharness.bench.gene_v2_frontier score --root $F --bench $S/v2_kd
python -m dnaharness.bench.gene_v2_frontier figure --root $F
python -m dnaharness.bench.gene_v2_frontier cost --root $F
```

