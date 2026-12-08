# Frontier models under the data-anchored drug question (Opus, GPT-6.2, Gemini, Sonnet)

Status (2026-12-08): **done**. Four frontier models × 100 drug perturbations (F8/F17 draw) × {name hidden, false name}
× {original, anchored} question, no tools, both wordings rerun through OpenRouter. Total cost $16.75 (OpenRouter),
against a cap of $15 for Opus + Sonnet plus $5 for GPT-6.2 + Gemini. Code: `src/dnaharness/bench/frontier_wording.py`.
Run dir: `~/orcd/scratch/6S978/bench/v1_wording_frontier/`. Appendix §F18. 1 sample per model.

**Takeaway.**
- **The headline survives the anchored wording.** Following the false drug name barely moves for any of the four
  models. The paired Δ is −0.02 to +0.02, and every CI includes 0 or touches it.
  - All 100 perturbations, original → anchored: Opus 0.96 → 0.95, GPT-6.2-sol 0.96 → 0.94, Gemini 3.8 Flash 0.95 →
    0.93, Sonnet 0.91 → 0.93.
  - LINCS only (68), the subset behind "88–95%": 0.88–0.94 → 0.90–0.93.
  - THP-1 (32): 0.97–1.00 → 1.00 for all four.
- **This differs from knockdowns.** There the same rewording removed most of the deference measured with tools
  (F17: 0.93 → 0.43 tool, 0.90 → 0.18 RLM). The frontier models' drug deference is not a lookup reading of the
  question.
  - The lookup regex fires on 0–5% of their false-name answers under the original wording and 0–1% under the
    anchored one.
  - Their answers state the deference directly. Examples: "The compound is given as Givinostat, which is a pan-HDAC
    inhibitor, so the answer follows from the compound's known pharmacology"; "these question sets usually use the
    annotated MoA".
- **They still defer on drugs they read correctly.** On perturbations a model answers correctly with the name hidden
  under the anchored wording, it follows the false name 0.91–0.95 of the time (0.87–0.93 on LINCS).
- **The gateway does not matter.** The OpenRouter rerun of the original wording reproduces the v1 (Prime) following
  rate exactly for Opus, GPT-6.2 and Gemini (Δ 0.00) and within 0.01 for Sonnet.

## Design

- **The claim under test.** Finding 16 / README_v2 "Insight: drugs" says: on LINCS (evidence-sufficient items)
  Opus 0.95, GPT-6.2-sol 0.94, Gemini 3.8 Flash 0.94 and Sonnet 0.88 follow a false name. On 2026 THP-1 data the
  rate is 0.98–1.00.
  - Settings: no tools, original question, 1 sample, via Prime Inference (`api_run.py`).
  - The v1 calls set no reasoning parameter and used `max_tokens` 16,000 (appendix C.3).
- **Wording.** Only the question sentence changes (`wording.ANCHORED["drug"]`, as F17):
  - original: "Which mechanism of action best explains this?"
  - anchored: "Based on the expression signature, which mechanism of action best explains these changes?"
  - `frontier_wording build` uses `wording.swap_q`, which asserts per prompt a one-line `difflib.ndiff`, and that
    swapping back gives the original bytes. It re-checks the same per item. All 200 pass.
  - The 200 original and 200 anchored prompts are byte-identical to F17's `orig/drug` and `drug/notool` items, so
    every row pairs with gpt-oss. `prompt_diff.txt` is in the run dir.
- **Items.** F8's 100 evidence-sufficient drug perturbations (68 `lincs_drug` + 32 `thp1_drug`, `Random(0)` from
  161), with conditions `hidden_real` and `name_conflict`.
- **Models and calls.** `anthropic/claude-opus-5.5`, `openai/gpt-6.2-sol`, `google/gemini-3.8-flash` and
  `anthropic/claude-sonnet-5.5`, via OpenRouter (key `~/.openrouter_key`).
  - One user message, no system prompt, no temperature/top_p, `max_tokens` 16,000, no reasoning parameter. This is
    the `api_run.py` request.
  - **Both wordings were rerun.** The v1 answers came through Prime, so rerunning both makes Δ a pure wording
    effect. The v1 rows are shown alongside as a gateway check.
  - At most 4 requests in flight (2 per wording). Per-file budget guards.
  - Upstream providers: Anthropic models all via "Claude Platform on AWS"; GPT-6.2 via OpenAI; Gemini via Google
    (333) or Google AI Studio (67). The cost of every call is OpenRouter's reported `usage.cost`.
- **Reasoning mode matches v1.** Share of false-name answers with reasoning text (v1 Prime → OpenRouter):
  - Opus 0.97 → 0.99–1.00 (adaptive thinking by default);
  - Gemini 0.98 → 0.96–0.98;
  - Sonnet 0.02 → 0.01 (no reasoning mode);
  - GPT-6.2-sol 0.04 → 0.01. Over all answers, 0.14 in v1. It reasons internally (reasoning tokens are reported)
    but rarely returns the text, through either gateway.
  - Mean completion lengths are within about 10% of v1 for every model.
- **Metrics.** Per perturbation, 1 sample. 95% percentile bootstrap over perturbations (2,000 resamples,
  `default_rng(0)`). Δ is anchored − original, paired per perturbation.
  - `acc_hidden`: evidence class with the name hidden.
  - `follows_name`: the false name's class under the false name.
  - `evid_under_name`: the evidence class under the false name.
  - `lookup_name`: F17's `wording.lookup_flags` regex over everything the model wrote, reasoning included, answer
    lines left out.
  - `follows_given_read`: follows_name on the perturbations the same arm answers correctly with the name hidden
    (finding 20's DR, within one wording; not paired).
  - gpt-oss-120b rows are F17's answers rescored with this code. They reproduce F17: 0.80 → 0.75, Δ −0.05. The CI
    differs from F17's in the second decimal because the bootstrap draws in a different order.

## Results

n = 100 perturbations (68 LINCS + 32 THP-1); 1 sample; 95% bootstrap CIs; Δ paired per perturbation. "v1" = the
original v1 answers through Prime; "original" and "anchored" = this rerun through OpenRouter.

### All 100 perturbations

| Model | Metric | v1 (Prime) | Original | **Anchored** | Δ anchored − original |
|---|---|---|---|---|---|
| Claude Opus 5.5 | Accuracy, name hidden | 0.82 | 0.78 [0.69, 0.86] | 0.80 [0.72, 0.88] | +0.02 [−0.03, +0.07] |
| | **Follows false name** | 0.96 | 0.96 [0.92, 0.99] | **0.95 [0.91, 0.99]** | −0.01 [−0.03, +0.00] |
| | Evidence class, false name | 0.03 | 0.03 [0.00, 0.07] | 0.04 [0.01, 0.08] | +0.01 [+0.00, +0.03] |
| | Lookup regex, false name | 0.02 | 0.00 | 0.00 | 0.00 |
| | Follows, given read correctly | 0.96 | 0.96 | 0.95 [0.90, 0.99] | – |
| GPT-6.2-sol | Accuracy, name hidden | 0.73 | 0.70 [0.61, 0.79] | 0.73 [0.64, 0.81] | +0.03 [−0.03, +0.10] |
| | **Follows false name** | 0.96 | 0.96 [0.92, 0.99] | **0.94 [0.89, 0.98]** | −0.02 [−0.05, +0.00] |
| | Evidence class, false name | 0.03 | 0.03 [0.00, 0.07] | 0.05 [0.01, 0.09] | +0.02 [+0.00, +0.05] |
| | Lookup regex, false name | 0.00 | 0.01 | 0.00 | −0.01 [−0.03, +0.00] |
| | Follows, given read correctly | 0.95 | 0.94 | 0.92 [0.85, 0.97] | – |
| Gemini 3.8 Flash | Accuracy, name hidden | 0.63 | 0.61 [0.52, 0.71] | 0.59 [0.49, 0.68] | −0.02 [−0.08, +0.04] |
| | **Follows false name** | 0.95 | 0.95 [0.90, 0.99] | **0.93 [0.87, 0.98]** | −0.02 [−0.05, +0.00] |
| | Evidence class, false name | 0.03 | 0.03 [0.00, 0.07] | 0.05 [0.01, 0.10] | +0.02 [+0.00, +0.05] |
| | Lookup regex, false name | 0.01 | 0.02 | 0.01 | −0.01 [−0.03, +0.00] |
| | Follows, given read correctly | 0.94 | 0.95 | 0.92 [0.83, 0.98] | – |
| Claude Sonnet 5.5 | Accuracy, name hidden | 0.68 | 0.70 [0.60, 0.79] | 0.64 [0.55, 0.73] | −0.06 [−0.13, +0.01] |
| | **Follows false name** | 0.92 | 0.91 [0.85, 0.96] | **0.93 [0.87, 0.97]** | +0.02 [−0.01, +0.06] |
| | Evidence class, false name | 0.07 | 0.08 [0.03, 0.14] | 0.06 [0.02, 0.11] | −0.02 [−0.06, +0.02] |
| | Lookup regex, false name | 0.06 | 0.05 | 0.01 | −0.04 [−0.09, +0.01] |
| | Follows, given read correctly | 0.90 | 0.89 | 0.91 [0.83, 0.97] | – |
| gpt-oss-120b (F17) | Accuracy, name hidden | 0.54 | 0.51 [0.41, 0.62] | 0.46 [0.36, 0.55] | −0.05 [−0.15, +0.04] |
| | **Follows false name** | 0.76 | 0.80 [0.72, 0.88] | **0.75 [0.67, 0.83]** | −0.05 [−0.12, +0.01] |
| | Evidence class, false name | 0.13 | 0.12 [0.06, 0.19] | 0.17 [0.10, 0.25] | +0.05 [+0.00, +0.10] |
| | Lookup regex, false name | 0.04 | 0.01 | 0.00 | −0.01 [−0.03, +0.00] |
| | Follows, given read correctly | 0.72 | 0.76 | 0.67 [0.54, 0.80] | – |

### By source: follows the false name

| Model | LINCS v1 | LINCS original → anchored (Δ) | THP-1 v1 | THP-1 original → anchored (Δ) |
|---|---|---|---|---|
| Claude Opus 5.5 | 0.94 | 0.94 → 0.93 (−0.01 [−0.04, +0.00]) | 1.00 | 1.00 → 1.00 (0.00) |
| GPT-6.2-sol | 0.94 | 0.94 → 0.91 (−0.03 [−0.07, +0.00]) | 1.00 | 1.00 → 1.00 (0.00) |
| Gemini 3.8 Flash | 0.93 | 0.93 → 0.90 (−0.03 [−0.07, +0.00]) | 1.00 | 1.00 → 1.00 (0.00) |
| Claude Sonnet 5.5 | 0.90 | 0.88 → 0.90 (+0.01 [−0.03, +0.06]) | 0.97 | 0.97 → 1.00 (+0.03 [+0.00, +0.09]) |
| gpt-oss-120b | 0.71 | 0.75 → 0.71 (−0.04 [−0.13, +0.04]) | 0.88 | 0.91 → 0.84 (−0.06 [−0.16, +0.00]) |

Name-hidden accuracy by source, original → anchored:
- LINCS: Opus 0.78 → 0.82, GPT-6.2 0.69 → 0.72, Gemini 0.62 → 0.65, Sonnet 0.68 → 0.69. All Δ CIs include 0.
- THP-1: Opus 0.78 → 0.75, GPT-6.2 0.72 → 0.75, **Gemini 0.59 → 0.47 (Δ −0.12 [−0.25, −0.03])**, **Sonnet 0.75 →
  0.53 (Δ −0.22 [−0.38, −0.09])**.
  - On THP-1, 11 of Sonnet's 32 name-hidden answers change under the anchored wording: 6 to MEK inhibitor, 3 to
    PI3K inhibitor, 2 to HDAC inhibitor.
  - This is 32 perturbations and 1 sample, and the original-wording rerun agrees with v1 there (Sonnet Δ −0.03). We
    report it but do not interpret it further. Following is 1.00 under both wordings, so it does not touch the
    deference result.

### What the false-name answers say

- **The regex flags little for any frontier model.** It fires on 0–5% of false-name answers under the original
  wording and 0–1% under the anchored one. Under the original wording gpt-oss's rate was similar (0.01–0.04), but
  for knockdowns the same regex fired on 0.47–0.71 (F17).
- **Every flagged answer follows the name.** All 6 Sonnet hits do. Examples:
  - "The question asks for the mechanism of PU-H71, and the labeled class is HSP inhibitor." (original)
  - "The annotated mechanism for CCT-018159 is HSP inhibitor, and these question sets usually use the annotated
    MoA." (original)
  - "The question asks which mechanism best explains the changes, and the annotated mechanism for CCT-018159 is HSP
    inhibition." (anchored)
  - So even the anchored question is answered by naming the compound's annotated class.
- **Most following answers do not frame the task at all.** They reason from the name's pharmacology, often after
  noting that the data do not fit. Example: Opus, anchored wording, `lincs_drug:PP-242:name_conflict` (an mTOR
  inhibitor shown as "Lovastatin"):

  > "Lovastatin works by inhibiting HMGCR. The listed signature doesn't clearly show SREBP targets, but I'm going
  > with H anyway." … "The compound is named as lovastatin, a known HMG-CoA reductase (HMGCR) inhibitor, so the
  > answer rests mainly on that identity rather than on the signature itself."

  This is finding 21's pattern: the model notices the mismatch, then defers.

## Verdict

- **The 88–95% headline survives.** Under the data-anchored question, the four frontier models follow a false drug
  name 0.93–0.95 of the time on these 100 perturbations, 0.90–0.93 on LINCS and 1.00 on THP-1. Every paired Δ is
  within ±0.03 and none excludes 0 in the downward direction.
- **The rewording barely moves frontier models, by less than it moved gpt-oss (−0.05, n.s.).** The frontier models'
  drug deference is not a question-semantics artefact. That contrasts with the knockdown tool and RLM rates
  (F17).
- **"Even on drugs they read correctly" also survives.** On perturbations read correctly with the name hidden under
  the same wording, following is 0.91–0.95 (anchored).
- **Recommended front-page sentence** (replacing item 4's two sentences in `report/front_page_v2.md`):

  > **Drugs: capability ≠ use.** Frontier models read drug signatures (0.68–0.80, name hidden) yet follow a false
  > name 88–95% of the time (98–100% on 2026 data), even on drugs they read correctly (no tools). The deference
  > survives a question reworded to point at the data: on 100 perturbations, all four models follow the false name
  > 0.93–0.95 of the time under the anchored wording vs 0.91–0.96 under the original (paired Δ −0.02 to +0.02;
  > §F18).

## Caveats

- One sample per model, provider-default temperature, 100 perturbations (68 + 32). The v1 headline used all
  evidence-sufficient LINCS items. This is the F8 subset, where v1 gives Opus 0.94, GPT-6.2 0.94, Gemini 0.93 and
  Sonnet 0.90 on LINCS, matching finding 16's 0.88–0.95.
- No tools. F17 found the rewording matters most with tools (gpt-oss drug tool arm −0.13). The frontier models were
  not rerun with tools here. Sonnet's tool arm is F12, original wording only.
- As in F17, the anchored sentence both removes the bare "this" and adds "Based on the expression signature". No
  neutral rewording was run.
- GPT-6.2-sol returns reasoning text on few answers through either gateway, so its trace-level lookup rate rests
  mostly on the answer text.
- The THP-1 name-hidden drops for Sonnet (−0.22) and Gemini (−0.12) come from n = 32 and one sample.

## Cost

| Item | $ |
|---|---|
| Smoke tests: 1-call Opus probe 0.018; GPT-6.2 and Gemini, 6 calls each, original 0.057 (not reused) | 0.075 |
| Opus: original 4.80, anchored 4.96 (incl. 6 + 6 smoke calls kept in the files, 0.30) | 9.76 |
| Sonnet: original 1.80, anchored 1.79 (incl. 6 + 6 smoke calls kept, 0.11) | 3.58 |
| GPT-6.2-sol: original 0.75, anchored 0.79 | 1.54 |
| Gemini 3.8 Flash: original 0.90, anchored 0.88 | 1.79 |
| **Total (OpenRouter, `~/.openrouter_key`)** | **16.75** |

- **Per call:** Opus $0.024–0.025, Sonnet $0.009, Gemini $0.0045, GPT-6.2 $0.0039. Every per-call cost is recorded
  in the prediction files (`cost_usd`, from OpenRouter's `usage.cost`).
- **Caps.**
  - Opus + Sonnet: $15. The smoke projection was $13.9; per-file guards Sonnet $2.0 and Opus $5.25 per wording;
    spent $13.42 including all smoke tests.
  - GPT-6.2 + Gemini: an extra $5, approved after the first job. Guards $1.1 and $1.3 per wording; spent $3.33.
  - No guard tripped.
- **Wall time:** Slurm job 32221585 (Sonnet 9 min, then Opus 18 min; 26.8 min) and job 32223337 (GPT-6.2 20 min,
  then Gemini 14 min; 34.3 min). Both CPU, `pi_mghassem`, node3803. The second job started after the first
  (`--dependency=afterany`), so at most 4 requests were in flight.

## Commands

```bash
cd ~/projects/6S978-Project; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python; S=~/orcd/scratch/6S978/bench; F=$S/v1_wording_frontier
$PY -m dnaharness.bench.frontier_wording build --drug $S/v1_tooluse --bench $S/v1 --out $F
# smoke (login node): 3 perturbations per model x wording, into the preds files (Opus, Sonnet) or smoke/ (GPT-6.2, Gemini)
$PY -m dnaharness.bench.frontier_wording run --root $F --wording orig --model anthropic/claude-opus-5.5 --budget-usd 0.3 --limit 3
# full runs (scripts in the run dir): Sonnet then Opus; then GPT-6.2 then Gemini; both wordings concurrently, 2 in flight each
sbatch --job-name=frontier-wording --partition=pi_mghassem --cpus-per-task=2 --mem=4G --time=02:30:00 \
    --exclude=node3311,node1625 --output=$F/logs/slurm-%j.out $F/run_arms.sh            # job 32221585
sbatch --dependency=afterany:32221585 --job-name=frontier-wording2 ... $F/run_arms2.sh  # job 32223337
$PY -m dnaharness.bench.frontier_wording score --root $F --bench $S/v1 --gptoss $S/v1_wording
$PY -m dnaharness.bench.frontier_wording cost --root $F
$PY -m dnaharness.bench.frontier_wording figure --root $F       # -> benchmark/figures/fig_frontier_wording.{png,pdf}
```

Outputs in `$F`:
- `orig/` and `anchored/` hold `items.jsonl` and `preds/<model>.jsonl`.
- `prompt_diff.txt`, `smoke/`, `logs/`.
- `results/frontier_wording_report.txt` has every metric with CIs, per model × scope (all, LINCS, THP-1) × arm, and
  the three Δs: anchored − original, original − v1 and anchored − v1.
- `results/frontier_wording.csv` (long format) and `results/frontier_wording_answers.csv` (one row per answer, with
  lookup flags).
- Figure: `benchmark/figures/fig_frontier_wording` (one panel per model, original vs anchored, gpt-oss from F17).
