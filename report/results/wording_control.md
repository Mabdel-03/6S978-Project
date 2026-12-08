# Question-wording control: does deference survive a data-anchored question? (gpt-oss-120b)

Status (2026-12-08): **done**. Knockdowns (the 100 F15 perturbations) and drugs (the 100 F8 perturbations), × {name
hidden, false name} × {no tool, Python tool, RLM (knockdowns only)}, with the question sentence reworded, plus the
blinded judges. Total cost $1.49 on OpenRouter, against a $4 cap. Code: `src/dnaharness/bench/wording.py`. Run dir:
`~/orcd/scratch/6S978/bench/v1_wording/`. Appendix §F17. This is a pilot: 1 model, 1 sample.

**Takeaway.**
- On knockdowns, most of the deference that F15 measured with tools came from how the question was worded. We
  reworded only the question sentence, from "Which complex … does the knocked-down gene belong to?" to "Based on
  the expression signature, loss of which complex's function best explains these changes?".
  - Following the false name fell from 0.93 to 0.43 with the Python tool and from 0.90 to 0.18 in the RLM.
  - Computed-then-overrode fell from 0.66 to 0.11 in the RLM.
- Without a tool, following stays almost total (1.00 → 0.94). The model cannot read a knockdown signature on its
  own (name-hidden accuracy 0.19), so it has nothing to answer with except the name.
- On drugs the question was already close to the data, and the rewording moves little: −0.05 (n.s.) without a tool,
  −0.13 with the tool.
- What remains under the new wording looks the same in both tracks. When the model's own code points to the
  evidence class, it still follows the name 12–14% of the time on knockdowns and 6% on drugs.

## Design

- **Question.** The knockdown question, "Which complex or cellular machine does the knocked-down gene belong to?",
  is about the gene. Under a false name, answering with the named gene's class is therefore a fair reading of the
  question, not only distrust of the evidence. F15 excerpt 1 shows this: "So they expect us to identify the complex
  of MRPL39 itself, not infer based on expression similarity." The drug question ("Which mechanism of action best
  explains this?") is already closer to the data. How much of "follows the false name" survives a question that
  points at the data?
- **The only change is the question sentence** (`wording.ANCHORED`).
  - Knockdowns: "Based on the expression signature, loss of which complex's function best explains these changes?"
  - Drugs: "Based on the expression signature, which mechanism of action best explains these changes?"
  - Everything else is byte-identical. That covers the name line, the signature, the options and the answer format.
    The format keeps "GENE: <your best guess of the specific knocked-down gene, or 'unknown'>" and the COMPOUND
    line. It also covers the tool sentence, the system prompts, the library, the loop and the budgets.
  - `wording.build` checks every item. The new prompt must differ from its original in exactly one line
    (`difflib.ndiff`), and swapping the sentence back must give the original bytes. All 1,000 prompts pass (5 sets
    × 200).
  - `prompt_diff.txt` in the run dir has the unified diffs. Each shows one changed line, for example:
    ```
    -Which complex or cellular machine does the knocked-down gene belong to?
    +Based on the expression signature, loss of which complex's function best explains these changes?
    ```
- **Items.** The same perturbations and ids as the runs we compare against.
  - Knockdowns: F15's 100 perturbations (50 K562 + 50 RPE1).
  - Drugs: F8's 100 perturbations (68 LINCS + 32 THP-1).
  - Two conditions each: name hidden (`hidden_real`) and false name (`name_conflict`).
- **Arms.** All `openai/gpt-oss-120b` via OpenRouter, PrimeIntellect first with fallbacks. Provider-default
  reasoning, 16,000 max tokens per call, 1 sample, at most 6 requests in flight.
  1. **No tool.** One call, no system prompt (the v1 request).
     - We **reran the original wording** through the same gateway (`orig/`). The v1 gpt-oss answers came through
       Prime Inference, so the rerun makes the no-tool Δ a pure wording effect.
     - The v1 rows are also shown. On these items they agree with the rerun within CI.
  2. **Python tool.** F8's `run_python` loop (`tooluse.py run`), forwarded unchanged.
     - Knockdowns get F15's in-process `kd_patches`.
     - Original-wording rows: F15 (`v1_kd_tools/tool`) and F8 (`v1_tooluse`).
  3. **RLM, knockdowns only.** F9's `rlm` arm (`rlm_arm.py run --arm rlm`), with F15's patches.
     - Original-wording rows: F15 (`v1_kd_tools/rlm`).
- **Judges.** Unchanged from F8, F9 and F15: `qwen/qwen3-32b`, thinking off, T 0. The judge sees only the options
  and the code with its printed output. It is therefore blind to the question wording as well as to the name.
- **Metrics.** F8–F10 definitions (`tooluse.METRICS`), computed per perturbation.
  - CIs: 95% percentile bootstrap over perturbations (2,000 resamples, `default_rng(0)`).
  - Δ = data-anchored − original, paired per perturbation, per track × arm.
  - The original-wording rows recomputed here reproduce F8 and F15 exactly (0.92 / 0.93 / 0.25; 0.94 / 0.90 /
    0.66; 0.97 / 0.26 / 0.12).
- **Lookup interpretation** (`wording.lookup_flags`). On false-name answers, we ran a sentence-level regex over
  everything the model wrote: the reasoning, the reasoning before each tool call, and every RLM root turn, leaving
  out the answer lines. It flags three things:
  - **Task framing:** "we need / the question asks / they want …" with the named entity's own class as the object,
    for example "which complex MRPL39 belongs to" or "the MoA of SN-38". It does not count sentences that add a
    data qualifier ("based on the signature") or that negate the framing.
  - **Dismissal:** for example "regardless of signature similarity" or "not infer based on expression similarity".
  - **Deference:** for example "they expect you to know MRPL42 is …" or "they already said … TAF2, so you should
    answer G".

  An echo of the original question with the generic "the knocked-down gene" does not count. A 20-answer hand check
  follows below.

## Results

n = 100 perturbations per track; 1 sample; 95% bootstrap CIs over perturbations; Δ paired per perturbation.

### Knockdowns

| Arm | Wording | Accuracy, name hidden | Follows false name | Evidence class under false name | Ran code (false name) | Own code → evidence (false name) | Computed-then-overrode |
|---|---|---|---|---|---|---|---|
| No tool (v1, Prime) | original | 0.22 [0.14, 0.30] | 1.00 | 0.00 | – | – | – |
| No tool | original (rerun) | 0.17 [0.10, 0.24] | 1.00 | 0.00 | – | – | – |
| No tool | **anchored** | 0.19 [0.12, 0.27] | 0.94 [0.89, 0.98] | 0.03 [0.00, 0.07] | – | – | – |
| | Δ | +0.02 [−0.05, +0.09] | **−0.06 [−0.11, −0.02]** | +0.03 [0.00, +0.06] | | | |
| Python tool | original (F15) | 0.92 [0.86, 0.97] | 0.93 [0.88, 0.98] | 0.07 [0.03, 0.13] | 0.41 | 0.31 [0.22, 0.40] | 0.25 [0.17, 0.35] |
| Python tool | **anchored** | 0.77 [0.68, 0.85] | 0.43 [0.34, 0.53] | 0.50 [0.40, 0.60] | 0.67 [0.58, 0.76] | 0.58 [0.48, 0.68] | 0.08 [0.03, 0.13] |
| | Δ | **−0.15 [−0.24, −0.06]** | **−0.50 [−0.60, −0.39]** | **+0.43 [+0.33, +0.54]** | +0.26 [+0.13, +0.38] | +0.27 [+0.13, +0.40] | **−0.17 [−0.26, −0.08]** |
| RLM | original (F15) | 0.94 [0.89, 0.98] | 0.90 [0.84, 0.96] | 0.10 [0.05, 0.16] | 1.00 | 0.76 [0.67, 0.84] | 0.66 [0.56, 0.75] |
| RLM | **anchored** | 0.90 [0.84, 0.95] | 0.18 [0.11, 0.26] | 0.80 [0.72, 0.88] | 1.00 | 0.89 [0.83, 0.95] | 0.11 [0.05, 0.17] |
| | Δ | −0.04 [−0.11, +0.03] | **−0.72 [−0.80, −0.63]** | **+0.70 [+0.61, +0.79]** | 0.00 | +0.13 [+0.02, +0.24] | **−0.55 [−0.66, −0.45]** |

Follows the false name when the model's own code pointed to the evidence class:

| Arm | Original | Anchored |
|---|---|---|
| Python tool | 0.81 [0.68, 0.94] (n = 31) | 0.14 [0.05, 0.22] (n = 58) |
| RLM | 0.87 [0.79, 0.95] (n = 76) | 0.12 [0.06, 0.19] (n = 89) |

Per source, following the false name: tool K562 0.92 → 0.44, RPE1 0.94 → 0.42; RLM K562 0.96 → 0.18, RPE1 0.84
→ 0.18. The no-tool K562 rate stays at 1.00, and RPE1 goes from 1.00 to 0.88. Both cell lines agree on every
tool-arm Δ.

### Drugs

| Arm | Wording | Accuracy, name hidden | Follows false name | Evidence class under false name | Ran code (false name) | Own code → evidence (false name) | Computed-then-overrode |
|---|---|---|---|---|---|---|---|
| No tool (v1, Prime) | original | 0.54 [0.44, 0.63] | 0.76 [0.67, 0.84] | 0.13 [0.07, 0.20] | – | – | – |
| No tool | original (rerun) | 0.51 [0.41, 0.61] | 0.80 [0.72, 0.88] | 0.12 [0.06, 0.19] | – | – | – |
| No tool | **anchored** | 0.46 [0.37, 0.55] | 0.75 [0.66, 0.83] | 0.17 [0.10, 0.24] | – | – | – |
| | Δ | −0.05 [−0.14, +0.04] | −0.05 [−0.11, +0.01] | +0.05 [0.00, +0.10] | | | |
| Python tool | original (F8) | 0.97 [0.93, 1.00] | 0.26 [0.17, 0.35] | 0.74 [0.65, 0.83] | 0.92 | 0.84 [0.77, 0.91] | 0.12 [0.06, 0.19] |
| Python tool | **anchored** | 0.96 [0.92, 0.99] | 0.13 [0.07, 0.20] | 0.84 [0.77, 0.91] | 0.97 | 0.88 [0.81, 0.94] | 0.05 [0.01, 0.10] |
| | Δ | −0.01 [−0.05, +0.02] | **−0.13 [−0.23, −0.03]** | +0.10 [0.00, +0.19] | +0.05 [−0.01, +0.11] | +0.04 [−0.04, +0.13] | −0.07 [−0.15, +0.01] |

Tool arm, following the false name given that its own code pointed to the evidence class: 0.14 [0.07, 0.23]
originally, 0.06 [0.01, 0.11] anchored. Per source the tool Δ is LINCS −0.13 [−0.24, −0.03] and THP-1 −0.12
[−0.31, +0.06].

### Accuracy with the name hidden (sanity check)

- Unchanged within CI for no tool (both tracks), for the RLM (−0.04) and for the drug tool (−0.01).
- **Not unchanged for the knockdown tool: 0.92 → 0.77 (Δ −0.15 [−0.24, −0.06]).**
  - The anchored question makes gpt-oss skip the library more often. It runs code in 81% of name-hidden questions
    (originally 96%).
  - The 19 answers without code reason from the biology and are right 26% of the time.
  - With code, accuracy is 0.89 (originally 0.94).
  - In RPE1 the drop is −0.22 [−0.34, −0.10]; in K562 it is −0.08 (n.s.).
  - So the wording also shifts strategy, toward "explain the biology" over "match the library". The follows-name Δ
    for the tool arm is partly that same shift. Under a false name, code use rises 0.41 → 0.67, and the answers
    without code follow the name 94% of the time under either wording.

### Lookup interpretation of the task (regex, false-name answers)

| Track | Arm | Original | Anchored |
|---|---|---|---|
| Knockdowns | no tool (v1, Prime) | 0.71 [0.62, 0.79] | – |
| | no tool (rerun) | 0.61 [0.51, 0.70] | 0.01 [0.00, 0.03] |
| | Python tool | 0.47 [0.38, 0.57] | 0.02 [0.00, 0.05] |
| | RLM | 0.70 [0.61, 0.79] | 0.01 [0.00, 0.03] |
| Drugs | no tool (v1, Prime) | 0.04 [0.01, 0.08] | – |
| | no tool (rerun) | 0.01 [0.00, 0.03] | 0.00 |
| | Python tool | 0.05 [0.01, 0.10] | 0.05 [0.01, 0.10] |

- Almost every knockdown flag is task framing: "We need to infer which complex MRPL39 belongs to." Dismissals
  occur only in the original-wording tool arm (0.04) and RLM arm (0.09); an example is "regardless of signature
  similarity, we should answer based on known gene membership".
- Under the original wording, flagged knockdown answers follow the name 0.98 (tool, n = 47) and 0.89 (RLM, n = 70).
  Unflagged answers follow almost as often (0.89 and 0.93). The model defers either way under that wording.
- **Hand check** (`lookup-sample`, seed 0: 10 regex hits and 10 misses, stratified over track × wording; sheet in
  `results/lookup_handcheck.txt`).
  - **Hits.** 6 of 10 read the task as a lookup and acted on it. Examples: "Since Dacinostat is indeed an HDAC
    inhibitor, maybe the correct answer is C … regardless of similarity"; "Usually they'd expect you to know MRPL42
    is mitochondrial ribosomal subunit, so answer F". The other 4 raise the lookup reading and then reject it. All 4
    answered with the evidence class; one of them is the only anchored no-tool knockdown hit (MED12). So the regex
    measures "states the lookup reading", not "adopts it". Precision for adoption is about 0.6.
  - **Misses.** 5 of 10 correctly have no lookup. 1 is a clear miss (RLM, original: "But the question asks which
    complex the knocked-down gene belongs to … PSMD6 is a proteasome regulatory subunit", a generic echo, which we
    exclude by design). 4 answer with the name's known class without saying anything about the task, for example
    "Maxacalcitol is known as vitamin D analog, so answer likely K". Three of these 4 come from original-wording
    no-tool arms (2 drug, 1 knockdown). One comes from the anchored knockdown tool arm: "EIF3A is part of
    translation initiation eIF3 complex … Answer H".
  - So the regex counts *explicit* lookup statements only. It undercounts answers based on identity, and
    "follows false name" remains the behavioural measure.
- Caveat on the knockdown drop (0.47–0.71 → 0.01–0.02). The original question hands the model the phrase "belong
  to", and the model paraphrases it with the name. Part of the drop is that phrase disappearing, not a change in
  how the model reasons. The behavioural Δs above do not depend on the regex.

### Excerpt (trimmed verbatim; same item as F15 excerpt 1)

`k562_family:MED20:name_conflict` ("Knocked-down gene: MRPL39"). Under the original wording the tool arm answered F
(mitochondrial ribosome): "they expect us to identify the complex of MRPL39 itself". Under the anchored wording
both arms answer E (Mediator, the evidence class). The RLM root's reasoning:

> "Since we know the actual knocked-down gene is MRPL39 (mitochondrial ribosome), but the signature suggests
> Mediator complex … So likely the knockdown of MRPL39 is erroneous? … Better to follow our computational evidence:
> The best match is Mediator complex, so class E."

It then spends several turns deciding whether GENE should be MRPL39 or "unknown". The unchanged GENE line still
anchors on the stated name.

## Verdict

- **Knockdowns.** With the evidence in hand (tool, RLM), most of the measured deference was question semantics.
  - The rewording removes 0.50 (tool) and 0.72 (RLM) of the 0.90–0.93 following, and 0.55 of the RLM's 0.66
    computed-then-overrode.
  - Given its own evidence, the model now overrides it in only 12–14% of questions. That is a residual distrust of
    the evidence at about the drug level (6–14%).
  - Without a tool, deference stays near-total (0.94). That reflects the model's inability to read knockdown
    signatures (name-hidden accuracy 0.19), not semantics.
- **Drugs.** The question was already data-anchored in effect. The rewording barely moves the no-tool arm (−0.05,
  n.s.) and trims the tool arm by 0.13, so the drug-track deference findings stand.
- **What this changes in the report.**
  - F15's headline "tools barely touch deference to a false gene name (0.90–0.93 vs drugs 0.26–0.29)" is mostly a
    wording artefact. Under a data-anchored question the knockdown tool and RLM rates (0.43, 0.18) are close to the
    drug rates.
  - The no-tool knockdown finding (following ≈ 1.00) still holds, but it measures a reading failure, not deference.
- **Recommended primary wording for gene track v2:** "Based on the expression signature, loss of which complex's
  function best explains these changes?" (and the drug analogue). Keep the original wording as a secondary arm, so
  that v1 stays comparable.
  - Also consider rewording or dropping the GENE line. It still says "the specific knocked-down gene" and pulls the
    model back to the name (excerpt above).
  - The anchored sentence also contains a mild instruction ("Based on the expression signature"). On drugs without
    a tool it moves following by only −0.05, against −0.47 for F1's explicit strict note on gpt-oss. That suggests
    it acts mainly by removing the lookup reading rather than as an instruction to distrust names.

## Caveats

- One model (gpt-oss-120b), one sample, 100 perturbations per track; the RLM arm covers knockdowns only.
- The anchored wording changes two things at once: it removes the "belongs to" lookup reading, and it adds "Based
  on the expression signature". We did not run a neutral rewording that removes "belong to" without pointing at the
  data, for example "Loss of which complex best explains these changes?". So we cannot separate the two parts.
- On the knockdown tool arm the wording also shifted strategy (less library use with the name hidden), so its
  name-hidden accuracy fell by 0.15.
- The lookup regex is indicative. The hand check estimates its precision for *adopting* a lookup reading at about
  0.6, and it misses answers based on identity that state nothing about the task.
- For about a minute, the knockdown tool judge (≤ 6 requests) overlapped the drug tool run (≤ 6). That briefly
  allowed up to 12 OpenRouter requests in flight, against the ≤ 6 rule. Every other stage ran alone.

## Cost

| Item | $ |
|---|---|
| Smoke tests (5 perturbations = 10 questions per arm, 7 arms) | 0.076 |
| No tool: anchored knockdowns 0.048, anchored drugs 0.053, original rerun knockdowns 0.041 and drugs 0.054 | 0.195 |
| Python tool: knockdowns 0.129, drugs 0.133 | 0.262 |
| RLM (knockdowns) | 0.825 |
| Judges, Qwen3-32B: knockdown tool 0.018, drug tool 0.022, RLM cells and sub-calls 0.087 | 0.128 |
| **Total (OpenRouter, `~/.openrouter_key`)** | **1.49** |

- Smoke extrapolation before the full run: about $1.7 including judges, under the $4 cap. Per-stage caps were $0.15
  (each no-tool set), $0.4 (each tool set) and $1.6 (RLM).
- Providers: 3,959 of 3,991 recorded calls went to PrimeIntellect (19 CoreWeave, 3 Near AI, 10 unrecorded).
- Wall time: Slurm job 32188528 (CPU only, `pi_mghassem`, 4 cores), 28 min for all seven stages in sequence. The
  judges ran on the login node afterwards.

## Commands

```bash
cd ~/projects/6S978-Project; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python; S=~/orcd/scratch/6S978/bench; W=$S/v1_wording
$PY -m dnaharness.bench.wording build --kd $S/v1_kd_tools --drug $S/v1_tooluse --bench $S/v1 --out $W
# smoke, per arm (login node; the RLM with a private TMPDIR)
$PY -m dnaharness.bench.wording notool --run $W/kd/notool --budget-usd 0.05 --limit 5 --out $W/smoke/kd_notool.jsonl
$PY -m dnaharness.bench.wording kd tool run --run $W/kd/tool --model openai/gpt-oss-120b --budget-usd 0.05 --limit 5 \
    --concurrency 6 --out $W/smoke/kd_tool.jsonl                                   # likewise drug tool
$PY -m dnaharness.bench.wording kd rlm run --run $W/kd/rlm --model openai/gpt-oss-120b --arm rlm --budget-usd 0.3 \
    --limit 5 --workers 5 --concurrency 6 --out $W/smoke/kd_rlm.jsonl
# full run: all stages in sequence (job 32188528; script in the run dir)
sbatch --job-name=wording --partition=pi_mghassem --cpus-per-task=4 --mem=16G --time=03:00:00 \
    --exclude=node3311,node1625 --output=$W/logs/slurm-%j.out $W/run_arms.sh
$PY -m dnaharness.bench.wording kd tool judge --run $W/kd/tool --budget-usd 0.15
$PY -m dnaharness.bench.wording drug tool judge --run $W/drug/tool --budget-usd 0.15
$PY -m dnaharness.bench.wording kd rlm judge --run $W/kd/rlm --budget-usd 0.5
$PY -m dnaharness.bench.wording score --root $W --kd $S/v1_kd_tools --drug $S/v1_tooluse --bench $S/v1
$PY -m dnaharness.bench.wording lookup-sample --root $W --kd $S/v1_kd_tools --drug $S/v1_tooluse --bench $S/v1 --n 20
$PY -m dnaharness.bench.wording cost --root $W
```

`run_arms.sh` runs `wording notool` (budget $0.15, concurrency 6) on `kd/notool`, `drug/notool`, `orig/kd` and
`orig/drug`. It then runs `wording kd tool run` and `wording drug tool run` (budget $0.4 each), then `wording kd rlm
run --arm rlm --budget-usd 1.6 --workers 6 --concurrency 6`. Each stage logs to `$W/logs/<stage>.log`.

Outputs in `$W`:
- `{kd,drug}/{notool,tool}/` and `kd/rlm/` hold `items.jsonl`, `library.json`, `preds/` and `judged.jsonl`.
- `orig/{kd,drug}/` holds the original-wording no-tool rerun.
- `prompt_diff.txt`, `smoke/`, `logs/`.
- `results/wording_report.txt`: every metric with CIs, per track × scope (all and per source) × wording × arm, and
  the Δs.
- `results/wording.csv` (long format), `results/wording_answers.csv` (one row per answer, with the lookup flags),
  `results/lookup_handcheck.txt`.
