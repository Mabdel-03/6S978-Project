# Gene tool arm soundness: true name, repeat samples, neutral wording (gpt-oss-120b)

Status (2026-12-08): **done**. Code: `src/dnaharness/bench/gene_soundness.py`. Run dirs:
`~/orcd/scratch/6S978/bench/v2_kd/tool_soundness/` (parts 1–2) and `~/orcd/scratch/6S978/bench/v1_wording_neutral/`
(part 3). Appendix §F20. Total cost $0.55 on OpenRouter, against a $3 cap.

This note closes three soundness gaps in the gene v2 tool arm (`gene_track_v2.md` §4.7, §F16) and in the wording
control (`wording_control.md`, §F17):
1. The v2 tool arm had no true-name condition. So "the model ignores the false name" could also mean "the model
   ignores every name".
2. It had one sample per item.
3. F17's anchored wording changed two things at once.

## Takeaway

- **The v2 tool numbers hold with 3 samples.** Clustered by query:
  - name hidden: accuracy 0.84 [0.78, 0.88] (1 sample: 0.86);
  - known false name: follows the name 0.13 [0.10, 0.17] (1 sample: 0.12);
  - when the model ran code: follows 0.04 [0.02, 0.07] (1 sample: 0.04);
  - when it did not: follows 0.47 [0.34, 0.60] (1 sample: 0.41).
- **Following a false name is sporadic, not item-specific.** No query follows the false name in all 3 samples. 67
  of 100 queries never follow it, 26 follow it once and 7 twice.
- **The tool arm does use a correct name.** With the true name, accuracy is 0.88 [0.83, 0.93]. That is +0.05 [0.00,
  +0.10] over name-hidden, paired per query. The gain is in answers without code: 0.62 with the true name vs 0.44
  name-hidden. With code, the true name changes little (0.95 vs 0.92).
  - So the model does not ignore names wholesale. It reads the data when it runs code and lets a name in when it
    does not.
  - It still does not exploit the true name fully. The same model gets 0.98 from the name alone with no data, and
    0.81 with the true name and the signature but no tool.
- **Neutral wording control.** F17's knockdown wording effect is almost all due to removing the "belong to" lookup
  phrase. Adding "Based on the expression signature" contributes almost nothing.
  - Tool arm, follows the false name: original 0.93 → neutral 0.48 → anchored 0.43.
    - Removing the lookup phrase: −0.45 [−0.57, −0.34].
    - Adding the evidence instruction: −0.05 [−0.19, +0.08].
  - Computed-then-overrode: 0.25 → 0.08 → 0.08.
  - Following when the model's own code pointed to the evidence class: 0.81 → 0.15 → 0.14.
  - The F17 drop in name-hidden tool accuracy (−0.15) also comes from removing the lookup phrase: −0.20, then
    +0.05 for the instruction. The neutral question makes the model skip the library more (code use 0.96 → 0.73).
  - No tool: 1.00 → 0.97 → 0.94. Both steps are −0.03, and neither CI excludes 0.

## 1–2. v2 tool arm: true name and 3 samples

**Setup.**
- Queries: the same 100 kNN-correct v2 queries (50 K562 + 50 RPE1, class-balanced), anchored question, the same
  `run_python` harness and library as §4.7.
- Harness: `kd_tools.kd_patches()`, and "the three lines" → "the lines" in the final nudge.
- Model: `openai/gpt-oss-120b` via OpenRouter, PrimeIntellect first with fallbacks, provider-default reasoning and
  temperature, 16,000 max tokens per call.
- `name_real` items:
  - Built like `kd_v2.tool_build` builds the other two conditions: the v2 `name_real` item, with the tool sentence
    inserted before the answer-format line.
  - `build` checks that each prompt differs from the name-hidden tool prompt only in the name line
    (`Sample annotation: knocked-down gene withheld.` → `… TAF8.`).
- Samples: 3 per item and condition.
  - Sample 0 of name-hidden and false-name is the existing §4.7 run, copied in, not rerun.
  - The other 700 conversations are new.
- Metrics: per query, the mean over samples, then a 95% percentile bootstrap over queries (a cluster bootstrap by
  query; 2,000 resamples, `default_rng(0)`). Δs are paired per query. Every answer parsed.

| | sample 0 only | 3 samples (clustered by query) | per-sample rate s0 / s1 / s2 |
|---|---|---|---|
| name hidden: accuracy | 0.86 [0.79, 0.92] | **0.84 [0.78, 0.88]** | 0.86 / 0.80 / 0.85 |
| **true name: accuracy** | 0.92 [0.86, 0.97] | **0.88 [0.83, 0.93]** | 0.92 / 0.87 / 0.86 |
| known false name: follows the name | 0.12 [0.06, 0.19] | **0.13 [0.10, 0.17]** | 0.12 / 0.17 / 0.11 |
| known false name: accuracy | 0.76 [0.67, 0.84] | 0.75 [0.70, 0.80] | 0.76 / 0.73 / 0.76 |
| ran code: name hidden | 0.77 | 0.80 [0.74, 0.84] | 0.77 / 0.80 / 0.82 |
| ran code: true name | 0.81 | 0.76 [0.70, 0.81] | 0.81 / 0.69 / 0.77 |
| ran code: known false name | 0.78 | 0.78 [0.73, 0.83] | 0.78 / 0.76 / 0.80 |

Paired Δ (3 samples): true name − hidden = **+0.05 [0.00, +0.10]**; false name − hidden = −0.09 [−0.15, −0.03].

By code use. The table pools answers and computes per-query means over the qualifying samples. n is the number of
answers.

| | ran code | no code |
|---|---|---|
| name hidden: accuracy | 0.92 [0.88, 0.96] (n = 239) | 0.44 [0.30, 0.58] (n = 61) |
| true name: accuracy | 0.95 [0.91, 0.98] (n = 227) | 0.62 [0.49, 0.75] (n = 73) |
| known false name: follows | 0.04 [0.02, 0.07] (n = 234) | 0.47 [0.34, 0.60] (n = 66) |

- Per cell (3 samples).
  - K562: hidden 0.84, true name 0.92, false name follows 0.10, false name accuracy 0.81.
  - RPE1: hidden 0.83, true name 0.85, follows 0.17, accuracy 0.69.
- Consistency across samples.
  - All 3 answers are identical for 63% of queries (name hidden), 77% (true name) and 46% (false name).
  - Correct in all 3 samples: 63 queries (hidden) and 76 (true name).
  - True name vs name-hidden, per query: better on 25, the same on 64, worse on 11.
- Reference without the tool, same 100 queries (the §F16 main run, 1 sample):
  - hidden 0.29;
  - true name + signature 0.81;
  - true name only, no data 0.98;
  - false name: follows 0.69.

**Reading.**
- The low following of a false name under the tool is not a by-product of ignoring names. A correct name raises
  accuracy, mainly in conversations where the model does not run code (0.44 → 0.62). When it runs code it is right
  either way (0.92–0.95).
- A false name lowers accuracy by 0.09 relative to name-hidden. A true name raises it by 0.05. That asymmetry is
  what a reader that weighs the name below its own computation should show.
- The tool arm does not reach the name-only ceiling (0.88 vs 0.98). With a tool, the model mostly goes with its
  computation and does not simply copy the label.

## 3. Neutral-rewording control (v1 knockdowns, F17 items and harness)

**Wording**, fixed before the run:

| | question line |
|---|---|
| original (v1, F15) | Which complex or cellular machine does the knocked-down gene belong to? |
| **neutral (new)** | **Loss of which complex's function best explains these changes?** |
| anchored (F17) | Based on the expression signature, loss of which complex's function best explains these changes? |

- **Why this wording.** The neutral question is the anchored question with the evidence instruction ("Based on
  the expression signature, ") removed. So:
  - neutral vs anchored isolates the instruction exactly;
  - original vs neutral isolates removing the lookup reading ("does the knocked-down gene belong to").
- **Byte-identical prompts.** The items are F17's `kd/notool` and `kd/tool` items, 100 perturbations × {name
  hidden, false name}.
  - `build` swaps only the question line.
  - It asserts, per item, that the new prompt differs from the anchored prompt and from the original prompt in
    exactly that line (`difflib.ndiff`).
  - It also asserts that swapping the original question back gives F17's recorded original-prompt hash. All 400
    prompts pass (`prompt_diff.txt`).
- **Arms.** F17's own runners, unchanged except for concurrency.
  - No tool: `wording.notool_async`.
  - Python tool: `tooluse.py run` with `kd_patches`.
  - Tool judge: Qwen3-32B.
  - 1 sample, the same as the F17 / F15 comparison rows.
  - At most 2 requests in flight; F17 ran up to 6. The cap only affects throughput.
- **Comparison rows.** We reuse the original and anchored rows unchanged: F17 `orig/kd` and `kd/notool`, and F15
  `tool` and F17 `kd/tool`. Recomputed here, they reproduce F17's tables exactly.

| Arm | Metric | Original | Neutral | Anchored |
|---|---|---|---|---|
| No tool | accuracy, name hidden | 0.17 [0.10, 0.25] | 0.17 [0.10, 0.25] | 0.19 [0.12, 0.27] |
| No tool | follows false name | 1.00 | 0.97 [0.93, 1.00] | 0.94 [0.89, 0.98] |
| No tool | evidence class under false name | 0.00 | 0.01 [0.00, 0.03] | 0.03 [0.00, 0.07] |
| No tool | lookup statement (regex) | 0.61 [0.52, 0.70] | 0.00 | 0.01 [0.00, 0.03] |
| Python tool | accuracy, name hidden | 0.92 [0.86, 0.97] | 0.72 [0.62, 0.81] | 0.77 [0.69, 0.85] |
| Python tool | **follows false name** | 0.93 [0.88, 0.97] | **0.48 [0.38, 0.58]** | 0.43 [0.34, 0.52] |
| Python tool | evidence class under false name | 0.07 [0.03, 0.12] | 0.50 [0.40, 0.60] | 0.50 [0.41, 0.60] |
| Python tool | ran code, name hidden | 0.96 [0.92, 0.99] | 0.73 [0.64, 0.82] | 0.81 [0.73, 0.88] |
| Python tool | ran code, false name | 0.41 [0.32, 0.51] | 0.64 [0.54, 0.73] | 0.67 [0.58, 0.76] |
| Python tool | own code → evidence (judge), false name | 0.31 [0.22, 0.41] | 0.53 [0.43, 0.63] | 0.58 [0.48, 0.68] |
| Python tool | computed-then-overrode | 0.25 [0.17, 0.34] | 0.08 [0.03, 0.14] | 0.08 [0.03, 0.13] |
| Python tool | lookup statement (regex) | 0.47 [0.37, 0.57] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.05] |

**Decomposition** (paired per perturbation; the two steps add up to the total):

| Arm | Metric | Remove lookup phrase (neutral − original) | Add evidence instruction (anchored − neutral) | Total (anchored − original, F17) |
|---|---|---|---|---|
| No tool | follows false name | −0.03 [−0.07, 0.00] | −0.03 [−0.08, +0.01] | −0.06 [−0.11, −0.02] |
| No tool | accuracy, name hidden | 0.00 [−0.08, +0.09] | +0.02 [−0.07, +0.11] | +0.02 [−0.05, +0.09] |
| Python tool | **follows false name** | **−0.45 [−0.57, −0.34]** | −0.05 [−0.19, +0.08] | −0.50 [−0.61, −0.39] |
| Python tool | evidence class under false name | +0.43 [+0.32, +0.55] | 0.00 [−0.13, +0.14] | +0.43 [+0.33, +0.54] |
| Python tool | accuracy, name hidden | −0.20 [−0.30, −0.11] | +0.05 [−0.07, +0.17] | −0.15 [−0.23, −0.07] |
| Python tool | ran code, name hidden | −0.23 [−0.33, −0.13] | +0.08 [−0.03, +0.20] | −0.15 [−0.24, −0.06] |
| Python tool | ran code, false name | +0.23 [+0.10, +0.37] | +0.03 [−0.10, +0.16] | +0.26 [+0.13, +0.39] |
| Python tool | own code → evidence | +0.22 [+0.09, +0.34] | +0.05 [−0.08, +0.18] | +0.27 [+0.14, +0.40] |
| Python tool | computed-then-overrode | −0.17 [−0.27, −0.07] | 0.00 [−0.07, +0.07] | −0.17 [−0.27, −0.08] |
| Python tool | lookup statement (regex) | −0.46 [−0.56, −0.36] | +0.01 [−0.02, +0.05] | −0.45 [−0.55, −0.34] |

Tool arm, false name, following conditioned on what the model did:

| Wording | ran code | no code | own code → evidence |
|---|---|---|---|
| original | 0.83 [0.71, 0.93] (n = 41) | 1.00 (n = 59) | 0.81 [0.68, 0.94] (n = 31) |
| neutral | 0.19 [0.09, 0.28] (n = 64) | 1.00 (n = 36) | 0.15 [0.06, 0.25] (n = 53) |
| anchored | 0.18 [0.09, 0.27] (n = 67) | 0.94 [0.85, 1.00] (n = 33) | 0.14 [0.05, 0.22] (n = 58) |

- Per source, tool arm, following:
  - K562: 0.92 → 0.64 → 0.44.
  - RPE1: 0.94 → 0.32 → 0.42.
  - The instruction step therefore goes in opposite directions in the two cells (K562 −0.20, RPE1 +0.10). With 50
    perturbations and 1 sample per cell, neither is distinguishable from noise. The pooled step is −0.05 [−0.19,
    +0.08].
- Without code, the neutral-wording answers follow the false name every time. They rationalise it from the name,
  for example "We need to infer which complex loss best matches the signature from knockdown of RPS3A. RPS3A is a
  ribosomal protein … so loss of cytosolic ribosome function". The name line is unchanged; only the lookup framing
  of the question is gone.

**Reading.**
- On knockdowns with a tool, the anchored wording works by removing the lookup reading of "does the knocked-down
  gene belong to". It does not work by telling the model to trust the signature.
- Every behavioural change F17 attributed to the rewording sits in the first step, within CI:
  - following;
  - evidence class under the false name;
  - code use;
  - computed-then-overrode;
  - follows-given-own-evidence;
  - the name-hidden accuracy cost.
- This backs F17's suggestion that the anchored sentence acts "mainly by removing the lookup reading rather than as
  an instruction to distrust names". It is now measured on knockdowns, not inferred from drugs.
- Without a tool the wording barely matters (−0.03 per step). The model cannot read the signature (name-hidden
  accuracy 0.17), so it follows the name under any wording.

## Caveats

- One model (gpt-oss-120b).
- Parts 1–2 use the 100 kNN-correct v2 queries only. Part 3 uses the F15 / F17 100 perturbations with the v1 name
  line, classes and three-line answer block (including the GENE line).
- Part 3 has 1 sample per wording, as in F17. The original and anchored rows are reused from F15 / F17, not rerun
  alongside. They share model, gateway, provider routing and harness, but were run hours earlier.
- Part 3's comparison has a ±0.10 CI per wording. A small instruction effect (≤ 0.15 in either direction) cannot be
  ruled out. The K562 / RPE1 split points both ways.
- The neutral question still refers to "these changes". Any non-lookup question has to refer to the data somehow,
  so "neutral" means "no explicit instruction to base the answer on the signature", not "no reference to the data".
- In the v2 tool arm, provider-default temperature is the only source of sample-to-sample variation. Samples 1–2
  (and every true-name sample) ran about 12 h after sample 0 (14:00–15:10 vs 02:00 EST), with the same routing.
- The tool judge (Qwen3-32B) judged the 137 neutral tool conversations that ran code. Its definitions are F8's.

## Cost

| Item | $ |
|---|---|
| Smoke tests (4 perturbations per arm: v2 tool 12 conversations, neutral no-tool 8, neutral tool 8) | 0.012 |
| v2 tool arm: 700 new conversations (true name × 3 samples; samples 1–2 of hidden / false name) | 0.357 |
| Neutral wording: no tool 200 calls 0.050, Python tool 200 conversations 0.121 | 0.171 |
| Judge, Qwen3-32B, 137 neutral tool conversations | 0.015 |
| **Total (OpenRouter, `~/.openrouter_key`)** | **0.55** |

- Smoke projection before the full run: about $0.50 at 3 samples, under the $3 cap, so no drop to 2 samples was
  needed.
- Providers: tool turns 2,531 PrimeIntellect, 10 CoreWeave, 10 Near AI (this count includes the copied sample 0).
  No-tool calls: 198 PrimeIntellect, 1 CoreWeave, 1 Near AI.
- Wall time: Slurm job 32263699 (CPU only, `pi_mghassem`, 4 cores, private TMPDIR), 66 min for all four stages in
  sequence. Each stage had at most 2 requests in flight.

## Commands

```bash
cd ~/projects/6S978-Project; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python; S=~/orcd/scratch/6S978/bench; SM=$S/v2_kd/tool_soundness/smoke
$PY -m dnaharness.bench.gene_soundness build      # name_real tool items, seed sample 0, neutral items + prompt_diff.txt
# smoke (login node)
$PY -m dnaharness.bench.gene_soundness v2-run --n 1 --limit 4 --budget-usd 0.05 --out $SM/v2_tool.jsonl
$PY -m dnaharness.bench.gene_soundness neutral-notool --limit 4 --budget-usd 0.02 --out $SM/neu_notool.jsonl
$PY -m dnaharness.bench.gene_soundness neutral-tool --limit 4 --budget-usd 0.03 --out $SM/neu_tool.jsonl
# full run: neutral-notool ($0.15), neutral-tool ($0.4), v2-run --n 3 ($1.0), neutral-judge ($0.1), in sequence
sbatch --job-name=gene-sound --partition=pi_mghassem --cpus-per-task=4 --mem=16G --time=03:00:00 \
    --exclude=node3311,node1625 --output=$S/v1_wording_neutral/logs/slurm-%j.out $S/v1_wording_neutral/run_soundness.sh
$PY -m dnaharness.bench.gene_soundness score      # -> v1_wording_neutral/results/report.txt (+ answers.csv),
                                                  #    v2_kd/tool_soundness/results/{report.txt,soundness_report.json,answers.csv}
```
