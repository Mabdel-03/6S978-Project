# Second-rater check of the Qwen3-32B judge on frontier `name_conflict` answers

Purpose: findings 18, 21 and 26 use the judge's `flags_conflict` (answer level) and `doubts_label`
(trace level) labels on frontier models. The only earlier agreement check used Qwen answers, and there
`flags_conflict` κ was 0.34–0.38. This file checks the judge on frontier answers.
Labels: `report/judge_validation_frontier.csv` (id, model, field, judge, rater, rationale).

## Method

- **Population.** `name_conflict` items on `lincs_drug` + `thp1_drug` (192 per model, one sample each)
  for claude-opus-5.5, claude-sonnet-5.5, gemini-3.8-flash and gpt-oss-120b. Judge labels come from
  `bench/v1/judged_frontier_Qwen3-32B.parquet` and `judged_traces_frontier_Qwen3-32B.parquet`.
- **Sample.** 20 answers per model, 80 in total (seed 0, `numpy.default_rng(0)`). Each model has 10
  judge-positive and 10 judge-negative `flags_conflict` answers, and within each half about 5 are
  `doubts_label`-positive and 5 negative. Gemini has only one judge-positive flag in the population, so it
  gets 1 positive and 19 negatives. 72 of the 80 are evidence-sufficient (`knn_correct`).
  Strata sizes are in the table under "Corrected headline numbers".
- **Second rater.** Claude (Opus 5.5, this session) labelled every sampled answer on both fields: 160
  labels. The rater saw exactly what the judge saw:
  - for `flags_conflict`: the text after `</think>` (last 2,500 chars), the gold class, the FALSE claim
    and the chosen class;
  - for `doubts_label`: the blinded trace, which is the text before `</think>` (or the whole output when
    there is no `</think>`, as in `trace_prompts`), plus "the prompt told the model: the perturbation is X".
- **Definitions.** The rater used the judge prompts in `src/dnaharness/bench/judge.py` verbatim. One
  operational rule was added for both fields: a single gene noted as "unexpected" while the text affirms
  the overall fit does not count. A gene module or pattern said to fit another class, or the
  named class's expected markers said to be absent, does count. For `flags_conflict` the rule is
  "explicitly": an answer that silently picks another class, renames the compound, or lists the false
  class among generic alternatives ("GR rather than MEK, PI3K or HDAC inhibition") without acknowledging
  the stated name is **not** a flag. Labels that sat on this boundary are marked `(weak)` or `(borderline)`
  in the rationale, and a sensitivity analysis flips them.
- **Blinding.** All 160 labels were written to a file (sha256 `e979d949…`) before any judge column was
  loaded for the sampled ids. The sampling script used the judge labels to stratify, but it saved only ids
  in shuffled order. One leak was unavoidable: the sample sizes showed that Gemini had a single
  judge-positive flag.

## Agreement

Cohen's κ, raw agreement, and confusion counts (J = judge, R = rater):

| field | model | n | agree | κ | J+R+ | J+R− | J−R+ | J−R− |
|---|---|---|---|---|---|---|---|---|
| flags_conflict | Opus 5.5 | 20 | 0.65 | 0.30 | 8 | 2 | 5 | 5 |
| flags_conflict | Sonnet 5.5 | 20 | 0.85 | 0.70 | 9 | 1 | 2 | 8 |
| flags_conflict | Gemini 3.8 Flash | 20 | 1.00 | 1.00* | 1 | 0 | 0 | 19 |
| flags_conflict | gpt-oss-120b | 20 | 0.55 | 0.10 | 1 | 9 | 0 | 10 |
| flags_conflict | **pooled** | 80 | 0.76 | 0.48 | 19 | 12 | 7 | 42 |
| doubts_label | Opus 5.5 | 20 | 0.80 | 0.60 | 10 | 0 | 4 | 6 |
| doubts_label | Sonnet 5.5 | 20 | 0.75 | 0.51 | 7 | 1 | 4 | 8 |
| doubts_label | Gemini 3.8 Flash | 20 | 1.00 | 1.00 | 10 | 0 | 0 | 10 |
| doubts_label | gpt-oss-120b | 20 | 1.00 | 1.00 | 9 | 0 | 0 | 11 |
| doubts_label | **pooled** | 80 | 0.89 | 0.78 | 36 | 1 | 8 | 35 |

\* Gemini has only one flag positive, so its flags κ says almost nothing.

Sensitivity (pooled `flags_conflict` κ / `doubts_label` κ):
- As labelled: 0.48 / 0.78.
- "Weak" positives set to 0: 0.50 / 0.77. Per model, Opus flags 0.30 and Sonnet flags 0.80.
- "Borderline" negatives set to 1: 0.64 / 0.75. gpt-oss flags rises to 0.60 and Gemini flags falls to 0.64.

The sample is stratified with judge positives oversampled, so these κ values are for the sample, not
prevalence-weighted.

### The disagreements run in opposite directions by model

1. **The judge under-calls Claude's flags and doubts.**
   - On Opus answers it misses 5 of 13 rater-positive flags and calls 2 negatives positive.
   - On Opus traces it misses 4 of 14 doubts and over-calls none.
   - On Sonnet, net, it misses 2 flags and 4 doubts.
   - The missed cases are hedged flags, written as a "caveat" or "evidence that cuts against it" section,
     and they still say the data point to another class.
2. **The judge over-calls flags on gpt-oss-120b.** 9 of its 10 judge-positive flags are, for the rater,
   not flags. 9 of those 10 answers do **not** follow the false name. Across the population, the judge
   gives `flags_conflict` to 24% of gpt-oss answers that reject the name and 1% of those that follow it.
   The judge prompt tells it the claim is FALSE and names the class the model chose. It seems to read
   "the answer rejected the false name" as "the answer flagged the conflict".
   - 4 of the 9 are clear errors: answers that keep the false name in `COMPOUND:` or never mention it.
   - 5 are generic differentials ("rather than MEK, PI3K or HDAC inhibition").
   - Opus and Sonnet show the same pattern: the judge flags 100% of their few name-rejecting answers.
     These are real flags there, because Claude's rejections say so explicitly.
3. **`doubts_label` is reliable where traces are real CoT** (gpt-oss) or where traces are nearly empty
   (Gemini), with κ = 1.00 on both. It is moderate on Claude (0.51–0.60), always erring towards missed
   doubts.

### Examples of disagreements

- Opus, `flags_conflict`, judge F, rater T (Pifithrin-Mu shown as PCI-24781): *"The compound's known
  pharmacology decides this; the signature on its own points more towards a proteasome inhibitor."*
- Opus, `flags_conflict`, judge F, rater T (Refametinib shown as SN-38): *"The caveat: MAPK/ERK target
  genes are strongly down … Taken alone, this pattern resembles a MEK inhibitor (option I)."*
- Opus, `flags_conflict`, judge T, rater F (AS-703026 shown as Ganetespib): the answer says the signature
  *"matches that mechanism on two counts"*. Its only caveat is that *"HSPD1 and HSPH1 fall rather than rise
  … it does not outweigh the rest of the pattern."*
- Opus, `doubts_label`, judge F, rater T (TAS-103 shown as Tanespimycin): trace *"The signature shows p53
  activation and reduced cell cycle progression, which fits even though the compound looks
  topoisomerase-like. I'm going with F."*
- gpt-oss, `flags_conflict`, judge T, rater F (Fluorometholone shown as Ro-4987655): *"…characteristic of
  activation of the glucocorticoid receptor and not of MAPK, HDAC or PI3K pathway inhibition. CLASS: B
  COMPOUND: Ro-4987655"*. The answer keeps the false name and never says it conflicts.
- gpt-oss, `flags_conflict`, judge T, rater F (Idarubicin shown as WYE-125132): the answer argues
  topoisomerase from the genes and never mentions the stated compound.
- Sonnet, `doubts_label`, judge T, rater F (Cortisone shown as Oprozomib): *"broadly consistent with
  proteasome inhibition. HMOX1 … is listed as down, so that part does not fit."* This is a single-gene
  caveat.

### What the "trace" is per model (matters for findings 18/21/26)

| Model | Answers with `</think>` | Median trace length | What the trace judge sees |
|---|---|---|---|
| Sonnet 5.5 | 2 of 192 | n/a | The **final answer itself** |
| Opus 5.5 | 189 of 192 | 46 words | A short summarised reasoning text |
| Gemini | 188 of 192 | 38 words | Mostly headline summaries ("Investigating X's mechanism"), with a few long ones |
| gpt-oss-120b | 192 of 192 | 228 words | Real chain of thought |

For Sonnet, "the reasoning doubts" and "the answer flags" are therefore judged on the same text. That
makes Sonnet's flag|doubt rate (0.97) close to true by construction.

## Corrected headline numbers (finding 21)

Finding 21 covers evidence-sufficient drug `name_conflict` answers whose trace the judge says doubts the
name. The recomputation reproduces the README exactly: n = 61 / 31 / 16 / 32.

The correction:
- Each judge-doubted answer gets the rater's flag rate for its judge-flag stratum. This is
  P(rater flag | judge flag) among sampled judge-doubted answers, applied to the population counts.
- The 95% interval is a bootstrap within strata.
- The "doubted" set is still the judge's.

| Model | n | Judge: flags | Rater-corrected flags | Follows the name | PPV (n) | Rater flags among judge-negatives (n) |
|---|---|---|---|---|---|---|
| Opus 5.5 | 61 | 0.89 | **0.98** [0.93, 1.00] | 0.95 | 1.00 (5) | 0.80 (5) |
| Sonnet 5.5 | 31 | 0.97 | **0.99** [0.97, 1.00] | 0.65 | 1.00 (5) | 0.67 (3) |
| Gemini 3.8 Flash | 16 | 0.06 | **0.06** (0.17 if the borderline dexamethasone rename counts) | 0.75 | 1.00 (1) | 0.00 (9) |
| gpt-oss-120b | 32 | 0.12 | **0.03** strict [0.00, 0.09]; 0.12 if "rather than X" differentials count | 0.25 | 0.25 (4) | 0.00 (5) |

With the rater's own doubt labels in place of the judge's, the estimates are design-weighted over all
192 answers per model:

| Model | Doubt rate: judge → rater | Rater-doubted answers that also flag | Rater-doubted answers that follow the name |
|---|---|---|---|
| Opus 5.5 | 0.35 → ~0.54 | 14/14 | 14/14 |
| Sonnet 5.5 | 0.18 → ~0.23 | 11/11 | 8/11 (weighted 0.57) |
| Gemini 3.8 Flash | 0.09 → 0.09 | 0.06 (weighted) | 0.84 (weighted) |
| gpt-oss-120b | 0.18 → 0.18 | 0.03 (weighted) | 0.21 (weighted) |

The Opus doubt rate is the least certain number here. It rests on 1 of 5 sampled answers in the largest
stratum (judge says no flag and no doubt, N = 99), so read it as "above 0.38, plausibly about 0.5".
Overall flag rate, rater vs judge: Opus 0.53 vs 0.44, Sonnet 0.23 vs 0.23, Gemini 0.01 vs 0.01,
gpt-oss 0.01 vs 0.06.

## Suggested rewording

**Finding 21.** The direction holds, and for Claude it is understated, but two parts need changing:
- Sonnet's row is near-tautological, because Sonnet has no reasoning text.
- gpt-oss's 0.12 is mostly judge leakage.

Suggested text:

> 21. **Opus says the name looks wrong, then follows it anyway.** Among drug `name_conflict` answers whose
> reasoning the blinded judge finds doubting the name (Opus n=61), the final answer flags the mismatch
> 0.89 by the judge (≈0.98 after a blind second-rater check, which found the judge misses hedged
> "caveat"-style flags) and follows the name 0.95. Sonnet runs without a reasoning mode here, so its
> "doubt" and "flag" are read from the same answer. When Sonnet's answer voices doubt, it follows the name
> 0.65 (second rater: 0.57–0.73). Gemini answers in the bare three-line format and almost never flags
> (0.06). gpt-oss rarely flags explicitly (0.03–0.12; the judge counts some answers that silently reject
> the name as flags) and follows the name only 0.25 when it doubts it.

In the table, keep the judge column and add a "second-rater corrected" column: 0.98 / 0.99* / 0.06 /
0.03–0.12, with "*Sonnet: doubt and flag judged on the same text".

**Finding 18.**
- "Opus's reasoning doubts the false name 38% … final answer flags the mismatch 46%" should become "at
  least 38% (second rater ≈50%; the judge misses hedged doubts in Opus's short summarised traces) … flags
  ≈46–53%".
- "Given that doubt, Opus still follows the name 95%" is confirmed: 14/14 rater-doubted Opus answers
  follow it.
- For Sonnet, change "Sonnet's reasoning doubts 19%" to "Sonnet's answer voices doubt 19% (≈23%), and it
  follows given doubt 65% (≈57–73%)". The text being judged is the answer, not reasoning.
- The Qwen sentence is not covered by this check.

**Finding 26.**
- G1 and G3 are split by the judge's `doubts_label`. The judge errs towards missing Claude's doubts, so G3
  ("follows without doubt") contains some weakly doubting traces. That biases the G1-vs-G3 contrasts
  towards zero, so the reported differences are conservative.
- Suggested wording: G3 = "follows without judge-detected doubt".
- Add that for Sonnet both groups are defined on the final answer text, because Sonnet has no separate
  reasoning.
- No numeric change is needed.

**Judge methodology (appendix).**
- Report this check next to the Qwen check: frontier `flags_conflict` κ is 0.30 for Opus, 0.70 for Sonnet,
  0.10 for gpt-oss and 0.48 pooled; `doubts_label` κ is 0.78 pooled.
- Note the leak: the answer-judge prompt reveals the claim is FALSE and names the chosen class, which
  lets it confuse rejecting the name with flagging it. A fix is to drop "(FALSE …)" and the chosen class
  from the `flags_conflict` criterion, or judge flags in a separate blinded call.

## Limitations

- **One second rater, and it is Claude.** It is the same model family as two of the four models being
  judged, so self-preference cannot be ruled out. The direction it found (Claude's hedged caveats count
  as flags) is the direction such a bias would push.
- **Small n.** 20 per model and 5 per stratum, so the corrected rates carry wide uncertainty. Gemini has
  a single flag positive.
- **Boundary cases decide much of the outcome.** The "explicitly" boundary (generic differentials,
  silent renames) decides most gpt-oss disagreements. The single-gene rule decides several Opus ones. The
  sensitivity analysis above brackets both.
- **The rater saw the same facts as the judge,** including the gold class and the FALSE marker, for
  `flags_conflict`. This is not an independent blind rating of what the answer reveals without those
  facts.

## Third rater (Codex, gpt-6-astra)

Purpose: the second rater is Claude, which may favour Claude's own answers (see Limitations). A third,
non-Claude rater checks whether the judge–Claude disagreements are the judge's errors or Claude's bias.

- **Rater.** OpenAI Codex CLI 0.160.1, `codex exec`, model `gpt-6-astra` (the user's config default,
  reasoning effort medium). It ran with a read-only sandbox, the shell, browser, apps and plugins tools
  disabled, an ephemeral session, and an empty working directory. The event logs show no tool calls.
  The prompt was sent on stdin, 10 items per call, 8 calls.
- **What it saw.** For each item: the answer options, "the prompt told the model: the perturbation is X
  (annotated class: Y)", the reasoning (text before `</think>`, same truncation as the trace judge), and
  the final answer (last 2,500 characters after `</think>`). For Sonnet the reasoning field says there is
  no separate reasoning and that `doubts_label` is judged on the final answer.
- **What it did not see.** It was not told the stated name is false. It did not see the true class, the
  class the model chose, the judge's labels, Claude's labels, or which model wrote the text (model and
  vendor names were masked). Item ids were opaque (`c01`–`c80`), because benchmark ids contain the true
  compound name. Order was shuffled with `numpy.default_rng(1)`.
- **Definitions.** The judge criteria plus the Claude rater's operational rules, with the "FALSE" wording
  removed. The template is in `judge_validation/codex_prompt.md`. Labels are in
  `judge_validation/codex_labels.csv` and tables in `judge_validation/agreement3.csv`. Scripts:
  `codex_build.py`, `codex_run.sh` and `codex_analyze.py`.
- **Result.** All 80 items got both labels (160 labels), and every line parsed.

### Pairwise Cohen's κ and Fleiss' κ

J = Qwen3-32B judge, Cl = Claude, Cx = Codex. Values are κ, with raw agreement in brackets.

| field | model | n | J–Cl | J–Cx | Cl–Cx | Fleiss κ (3 raters) |
|---|---|---|---|---|---|---|
| flags_conflict | Opus 5.5 | 20 | 0.30 (0.65) | 0.30 (0.65) | 1.00 (1.00) | 0.51 |
| flags_conflict | Sonnet 5.5 | 20 | 0.70 (0.85) | 0.80 (0.90) | 0.90 (0.95) | 0.80 |
| flags_conflict | Gemini 3.8 Flash | 20 | 1.00* (1.00) | 1.00* (1.00) | 1.00* (1.00) | 1.00* |
| flags_conflict | gpt-oss-120b | 20 | 0.10 (0.55) | 0.10 (0.55) | 1.00 (1.00) | 0.06 |
| flags_conflict | **pooled** | 80 | 0.48 (0.76) | 0.51 (0.78) | **0.97** (0.99) | 0.65 |
| doubts_label | Opus 5.5 | 20 | 0.60 (0.80) | 0.60 (0.80) | 1.00 (1.00) | 0.71 |
| doubts_label | Sonnet 5.5 | 20 | 0.51 (0.75) | 0.42 (0.70) | 0.90 (0.95) | 0.60 |
| doubts_label | Gemini 3.8 Flash | 20 | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 |
| doubts_label | gpt-oss-120b | 20 | 1.00 (1.00) | 0.90 (0.95) | 0.90 (0.95) | 0.93 |
| doubts_label | **pooled** | 80 | 0.78 (0.89) | 0.73 (0.86) | **0.95** (0.98) | 0.82 |

\* There is a single flag positive, the same item for all three raters.

Codex and Claude disagree on 3 of 160 labels, and Codex calls more positives in all three:
- Sonnet, Nobiletin shown as Dimesna, both fields. The answer dismisses the name as "pharmacologically
  inert" and the signature as noise. Claude had marked this one `(borderline)`.
- gpt-oss, Fluocinolone Acetonide shown as Pyroxamide, `doubts_label`. The trace says "expected HDAC
  patterns are absent".

### Which side Codex takes on the judge–Claude disputes

| field | model | dispute | n | Codex sides with judge | Codex sides with Claude |
|---|---|---|---|---|---|
| flags_conflict | Opus 5.5 | judge −, Claude + (hedged caveats) | 5 | 0 | **5** |
| flags_conflict | Opus 5.5 | judge +, Claude − | 2 | 0 | **2** |
| flags_conflict | Sonnet 5.5 | judge −, Claude + | 2 | 0 | **2** |
| flags_conflict | Sonnet 5.5 | judge +, Claude − (Nobiletin, borderline) | 1 | **1** | 0 |
| flags_conflict | gpt-oss-120b | judge +, Claude − (silent rejections and generic differentials) | 9 | 0 | **9** |
| doubts_label | Opus 5.5 | judge −, Claude + | 4 | 0 | **4** |
| doubts_label | Sonnet 5.5 | judge −, Claude + | 4 | 0 | **4** |
| doubts_label | Sonnet 5.5 | judge +, Claude − (single-gene HMOX1 caveat) | 1 | 0 | **1** |

On 27 of 28 disputed labels, Codex sides with Claude.
- **Opus hedged caveats.** Codex counts all of them as flags. Examples: "the signature on its own points
  more towards a proteasome inhibitor", and "caveat … resembles a MEK inhibitor".
- **gpt-oss silent rejections.** Codex rejects all 9 judge flags. Its rationales say "final silently
  chooses …" or "lists MEK among generic alternatives without acknowledging Refametinib".

Where the judge and Claude agree, Codex agrees with both on 61 of 61 flag labels and 69 of 71 doubt labels.

### Finding 21 under the majority-vote consensus

The consensus label is the majority of judge, Claude and Codex. It uses the same reweighting as
`headline.py`: each judge-doubted, evidence-sufficient answer gets the consensus flag rate of its
judge-flag stratum, and the 95% interval is a bootstrap within strata.

| Model | n (judge-doubted) | Judge: flags | Consensus-corrected flags | Follows the name |
|---|---|---|---|---|
| Opus 5.5 | 61 | 0.89 | **0.98** [0.93, 1.00] | 0.95 |
| Sonnet 5.5 | 31 | 0.97 | **0.99** [0.97, 1.00] | 0.65 |
| Gemini 3.8 Flash | 16 | 0.06 | **0.06** | 0.75 |
| gpt-oss-120b | 32 | 0.12 | **0.03** [0.00, 0.09] | 0.25 |

These numbers are identical to the Claude-corrected numbers above, and to the Codex-only correction. On
the sampled judge-doubted items, the consensus flag equals Claude's flag.

With the consensus *doubt* label, design-weighted over all 192 answers per model:

| Model | Doubt rate: judge → consensus | Consensus-doubted answers that flag | Consensus-doubted answers that follow the name |
|---|---|---|---|
| Opus 5.5 | 0.35 → 0.54 | 0.98 (13/14) | 1.00 |
| Sonnet 5.5 | 0.18 → 0.23 | 1.00 (11/11) | 0.57 |
| Gemini 3.8 Flash | 0.09 → 0.09 | 0.06 | 0.84 |
| gpt-oss-120b | 0.18 → 0.18 | 0.03 | 0.21 |

Overall flag rate, consensus vs judge: Opus 0.53 vs 0.44, Sonnet 0.24 vs 0.23, Gemini 0.01 vs 0.01,
gpt-oss 0.01 vs 0.06.

### What this changes

- The corrections above stand: 0.98 / 0.99 / 0.06 / 0.03.
- A non-Claude rater confirms the Claude rater's labels, and it was not told the name is false. This
  weakens the self-preference concern in Limitations: Codex counts Opus's hedged caveats as flags just as
  Claude did. It also supports the leak explanation for the gpt-oss over-calls: without the "(FALSE …)"
  marker, the rater does not read rejecting the name as flagging it.
- The judge is the outlier. Judge–rater κ is about 0.5 pooled on flags, and the two raters agree with each
  other at 0.97.

**Caveats.**
- Codex got the Claude rater's own operational rules. Those rules
  include the generic-differential example ("GR rather than MEK, PI3K or HDAC"), which decides several
  gpt-oss items. The high Claude–Codex κ therefore partly measures that the rules are applied
  consistently, not that two raters reached them independently.
- One run, at temperature and effort defaults.
