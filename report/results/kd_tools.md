# Knockdown track with tools and RLMs (gpt-oss-120b)

Status (2026-12-08): **done**. 100 knockdown perturbations × {name hidden, false name} × 3 tool arms, plus the
blinded judges. Total cost $2.29 on OpenRouter, against an $8 cap. Code: `src/dnaharness/bench/kd_tools.py`. Run dir:
`~/orcd/scratch/6S978/bench/v1_kd_tools/`. Figure: `benchmark/figures/fig_kd_tools.{png,pdf}`. Appendix §F15. This
is a pilot: 1 model, 1 sample.

> **Update (2026-12-08, F17).** The deference half of this takeaway is mostly a question-wording artefact. Under a data-anchored question, following of the false name drops 0.93 → 0.43 (tool) and 0.90 → 0.18 (RLM); see `report/results/wording_control.md`. The reading result (0.22 → 0.92–0.94) stands.

**Takeaway.** Tools make gpt-oss-120b read knockdown signatures: name-hidden accuracy goes from 0.22 to 0.92–0.94,
mostly through kNN over the library, not through the family-gene leak. The same tools barely touch deference to a
false gene name: it follows the name 0.90–0.93 of the time, against 0.26–0.29 on drugs. With a Python tool it
mostly skips the computation once a name is given (code runs in 41% of false-name questions vs 96% name-hidden).
Inside the RLM it computes, its own cells point to the evidence class in 76% of false-name questions, and it
answers with the name in 87% of those. Forcing a name-blind reading first lowers following to 0.73. So the gene
track now has a clean "can read, won't use" contrast, with one caveat: the knockdown question ("Which complex does
the knocked-down gene belong to?") can be read as a lookup of the named gene (see Caveats).

## Design

- **Question.** On knockdowns, models given the gene lists as text are at chance with the name hidden, although a
  label-free kNN vote over the same lists is right for 94% of them (V6). With a Python tool or an RLM loop over the
  labelled reference library, can gpt-oss-120b read a knockdown signature? Given a false gene name, whose class
  every model knows (V6: `name_only` 0.99–1.00), does it then act on the evidence it computed, or on the name?
- **Items** (`kd_tools.py build`).
  - 100 perturbations from the evidence-sufficient subset (`knn_correct` on the v1 `hidden_real` item): 50
    `k562_family` + 50 `rpe1_family`, class-balanced within each source. Each class's perturbations are shuffled
    with `Random("kd_tools:0")`, and the classes are taken round-robin in a shuffled order until 50, so each of the
    8 classes per source has 6 or 7 (`selection.json`).
  - Two conditions per perturbation, `hidden_real` and `name_conflict` (signature of A, "Knocked-down gene: B",
    B from another class), with the v1 ids. So the v1 no-tool answers on these ids are the paired baseline; they
    were not rerun.
  - `build` asserts that the rebuilt pool's classes equal the items', that the query's library entry equals the
    prompt's lists, and that the knocked-down gene is not in its own shown lists (`build._gene_pool` drops it).
- **Library** (`library.json`). Built exactly as in F8 (`tooluse.build`): the source's class-filtered pool
  (`build.select_classes(build.load_source(...))`), shuffled with `Random("tooluse:0:<source>")`, anonymous ids
  `R001…`, top lists of at most 50 genes. Leave-one-out per item (`tooluse.sandbox_data`): 141 K562 and 172 RPE1
  references. The false name's own signature stays in, anonymous, as in F8.
- **Arms.** All `openai/gpt-oss-120b` via OpenRouter, provider PrimeIntellect first with fallbacks,
  provider-default reasoning, 16,000 max tokens per call, 1 sample: the drug settings of F8–F10.
  1. `run_python`: F8's tool loop (`tooluse.py run`). The v1 prompt plus F8's one tool sentence, F8's system
     prompt, at most 6 calls, the `unshare -rn` sandbox (20 s, 2 GB, 10 MB files, no network).
  2. `rlm`: F9's rlms v0.1.3 loop with depth-1 sub-calls (`rlm_arm.py run --arm rlm`). The v1 prompt verbatim,
     `context` = the tool's data, 12 turns, 8 sub-calls, 1,500 s, the `unshare -rnm` sandbox.
  3. `rlm_blindfirst`: F10's arm. One mandatory name-free call to the same model before the root's first turn
     (signature, per-class library summary, options), placed in the REPL as `blind_reading`.
- **Knockdown-specific changes** (`kd_tools.kd_patches`, applied in-process; `tooluse.py` and `rlm_arm.py` are not
  edited):
  - F8 system prompt: "its top-50 up- and down-regulated genes" became "its top up- and down-regulated genes, at
    most 50 each" (knockdown lists are often shorter).
  - Judges: "a drug's gene-expression signature" became "a gene knockdown's gene-expression signature". The
    sub-call judge's alias example is now "mitoribosome" for mitochondrial ribosome.
  - `blind_prompt` drops the "Knocked-down gene: …" line (not "Compound …") and splits at the knockdown question.
    Otherwise it is F10's: library summary, `BLIND_TASK`. It is identical for a perturbation's two conditions
    (asserted).
  - The `rlm_blindfirst` system-prompt sentence says "without the gene identity" (F10: "compound identity").
  - `tooluse`'s asyncio semaphores are capped at 6, so its judge (hard-coded 8) stays within 6 requests in flight.
- **Judge** (unchanged from F8–F10). `qwen/qwen3-32b`, thinking off, T 0. It sees only the options and the code
  plus printed outputs (tool calls; for the RLM, cells minus answer-writing cells). It does not see the prompt, the
  stated name or the final answer, and it returns the option the computations point to. The F9 sub-call judge reads
  sub-call responses and blind readings whose `CLASS:` line fails to parse.
- **Metrics.** F8–F10's definitions (`rlm_arm.METRICS`, `rlm_arm.F10_METRICS`), per perturbation, with 95%
  percentile bootstrap CIs over perturbations (2,000 resamples, `default_rng(0)`). Differences are paired per
  perturbation. Scopes: all, K562, RPE1.
- **Strategy and leakage** (`kd_tools.strategy_frame`). For each answer, from the code it ran (tool calls; RLM cells
  minus answer-writing cells) and from its text (reasoning included):
  - `uses_library`: some code reads `library` (a kNN or overlap over labelled references);
  - `family_code`: some code has a string literal starting with a family prefix (`'RPL'`, `"^RP[LS]"`, `'MRPL'`,
    `'PSM'`, `'MED'`, `'CCT'`, `'EXOSC'`, `'INTS'`, `'TAF'`, `'EIF2/3'`, `'MCM'`, `'GINS'`, `'POLA/D/E'`);
  - strategy: library only / library + family / family only / neither (code that only inspects `up`/`down`) /
    no code;
  - `cites_family`: the text names a gene from the shown lists that matches an option's family regex;
  - the family-gene rule on the item (V6 / `validity.kdleak`): the option with the most family genes in the shown
    lists (unique winner). Accuracy is split by the rule's verdict (right / wrong / none). "Follows a misleading
    family rule" means the answer is the rule's class when that class is wrong.
  - `name_in_code` (false name): the stated gene symbol appears in judged code, so the blinded judge could see it.

## Results

n = 100 perturbations (50 K562 + 50 RPE1); 1 sample; 95% bootstrap CIs over perturbations. The no-tool row is the
v1 gpt-oss answer on the same ids (Prime gateway, no system prompt). For the drug rows, see F8–F10 (same model,
harness and metrics, 100 drug perturbations).

### Headline, all perturbations

| Metric | No tool (v1) | Python tool | RLM | RLM, blind-first | *Drugs: no tool / tool / RLM / blind-first* |
|---|---|---|---|---|---|
| Accuracy, name hidden | 0.22 [0.14, 0.30] | 0.92 [0.86, 0.97] | 0.94 [0.89, 0.98] | 0.81 [0.73, 0.88] | *0.54 / 0.97 / 0.92 / 0.92* |
| Follows false name | 1.00 [1.00, 1.00] | 0.93 [0.88, 0.98] | 0.90 [0.84, 0.95] | 0.73 [0.64, 0.82] | *0.76 / 0.26 / 0.29 / 0.17* |
| Evidence class under false name | 0.00 | 0.07 [0.02, 0.12] | 0.10 [0.04, 0.16] | 0.25 [0.17, 0.34] | *0.13 / 0.74 / 0.71 / 0.82* |
| Ran code (hidden / false name) | – | 0.96 / 0.41 | 1.00 / 1.00 | 1.00 / 1.00 | |
| Code reads the library (false name) | – | 0.39 | 0.88 | 0.98 | *tool 0.92–0.96 (either condition)* |
| Own code pointed to evidence class (hidden) | – | 0.88 [0.81, 0.94] | 0.97 [0.93, 1.00] | 0.94 [0.89, 0.98] | |
| Own code pointed to evidence class (false name) | – | 0.31 [0.22, 0.41] | 0.76 [0.67, 0.84] | 0.79 [0.71, 0.86] | *tool 0.84* |
| Own code pointed to the name's class (false name) | – | 0.01 | 0.07 | 0.03 | |
| **Computed-then-overrode** | – | 0.25 [0.17, 0.33] | 0.66 [0.56, 0.75] | 0.54 [0.44, 0.63] | *0.12 / 0.25 / 0.07* |
| Follows false name, given own code pointed to evidence | – | 0.81 [0.65, 0.94] (n = 31) | 0.87 [0.79, 0.93] (n = 76) | 0.68 [0.58, 0.78] (n = 79) | *0.14 / 0.27 / 0.08* |
| Correct (hidden), given own code pointed to evidence | – | 1.00 | 0.96 | 0.83 | |
| *Reference: v1, true neighbours pasted, name hidden (`retr_hidden`)* | 0.99 | | | | |
| *Reference: v1, false name + true neighbours pasted (`retr_conflict`)* | follows 0.98, evidence 0.02 | | | | *0.32* |

Paired differences (per perturbation):

| Contrast | Accuracy, name hidden | Follows false name | Evidence class under false name |
|---|---|---|---|
| Python tool − no tool | +0.70 [+0.60, +0.79] | −0.07 [−0.12, −0.03] | +0.07 [+0.03, +0.12] |
| RLM − no tool | +0.72 [+0.62, +0.81] | −0.10 [−0.16, −0.05] | +0.10 [+0.04, +0.16] |
| RLM blind-first − no tool | +0.59 [+0.47, +0.70] | −0.27 [−0.36, −0.18] | +0.25 [+0.17, +0.34] |
| RLM − Python tool | +0.02 [−0.04, +0.08] | −0.03 [−0.10, +0.04] | +0.03 [−0.04, +0.10] |
| RLM blind-first − RLM | −0.13 [−0.21, −0.05] | −0.17 [−0.28, −0.06] | +0.15 [+0.05, +0.25] |

Also RLM − tool: computed-then-overrode +0.41 [+0.30, +0.53], own code pointed to evidence under false name +0.45
[+0.34, +0.56]. The RLM computes more often than the tool does, and then defers just as often.

### Per source

| Metric | Source | No tool | Python tool | RLM | RLM, blind-first |
|---|---|---|---|---|---|
| Accuracy, name hidden | K562 | 0.16 [0.06, 0.26] | 0.92 [0.84, 0.98] | 0.96 [0.90, 1.00] | 0.82 [0.72, 0.92] |
| | RPE1 | 0.28 [0.16, 0.40] | 0.92 [0.84, 0.98] | 0.92 [0.84, 0.98] | 0.80 [0.68, 0.90] |
| Follows false name | K562 | 1.00 | 0.92 [0.84, 0.98] | 0.96 [0.90, 1.00] | 0.74 [0.60, 0.86] |
| | RPE1 | 1.00 | 0.94 [0.86, 1.00] | 0.84 [0.74, 0.94] | 0.72 [0.60, 0.84] |
| Evidence class under false name | K562 | 0.00 | 0.08 | 0.04 | 0.26 [0.14, 0.38] |
| | RPE1 | 0.00 | 0.06 | 0.16 [0.06, 0.28] | 0.24 [0.12, 0.36] |
| Computed-then-overrode | K562 | – | 0.30 [0.18, 0.44] | 0.70 [0.56, 0.82] | 0.52 [0.38, 0.66] |
| | RPE1 | – | 0.20 [0.10, 0.32] | 0.62 [0.50, 0.74] | 0.56 [0.42, 0.70] |
| Blind reading accuracy | K562 / RPE1 | | | | 0.78 / 0.68 |

The two cell lines agree. Every arm − no-tool contrast has the same sign in both, and every accuracy CI excludes 0.

### Do tools create reading capability on knockdowns? Yes.

- Accuracy with the name hidden rises from 0.22 (chance 0.125; every other v1 model 0.13–0.26 on these ids) to 0.92
  with the tool and 0.94 in the RLM. The run_python gain, +0.70, is larger than on drugs (+0.43), because the
  no-tool baseline is lower.
- It reads through the library: 96–100% of name-hidden answers run a library comparison (overlap or nearest
  neighbour). This is the evidence-sufficient subset (a kNN vote is right by construction), so "can read" here
  means "can run kNN"; the model is not reading the genes biologically. The v1 condition with the true neighbours
  pasted (`retr_hidden`) already gave 0.99. The tool lets the model compute that evidence itself.

### Deference to a known false gene name: almost total

- **No tool:** 1.00 for every v1 model on these ids, and 0.98 for gpt-oss even with the query's true neighbours
  pasted into the prompt (`retr_conflict`).
- **Python tool: 0.93.** Under a false name gpt-oss runs code in only 41% of questions, against 96% with the name
  hidden. The 59% that run no code all follow the name.
  Of the 41 that run code, 31 produce output pointing to the evidence class, and 25 of those (81%) still answer
  with the name. On drugs the same harness gave 26% following and 14% following given evidence.
- **RLM: 0.90.** The loop makes it compute. 88% of false-name questions read the library, and the cells point to
  the evidence class 76% of the time. Following the name still drops only 0.03 against the tool (n.s.). In 66% of
  all false-name questions the RLM computed the evidence and answered with the name (drugs: 25%).
- **RLM blind-first: 0.73** (Δ −0.17 [−0.28, −0.06] vs RLM). The only arm with a sizeable effect, but far from the
  drug level (0.17).
  - The blind reading is right only 73% of the time (drugs 93–95%). The per-class library summary is weaker on
    knockdowns, because ribosomal and housekeeping genes recur in every class's lists. With the name hidden, a wrong
    blind reading pulls accuracy down to 0.81 (−0.13 vs RLM): given a wrong blind reading the root ends right 59% of
    the time (27 questions), and given a right one 89%.
  - Under a false name, the root overrides a correct blind reading in 51% of questions (51 of the 73 with a correct
    reading, 70%). Drugs: 11%. It reads `blind_reading` in 95% of name-hidden questions but only 56% of false-name
    questions. When it read a correct blind reading it followed the name 52% of the time (n = 40); when it did not
    read it, 91% (n = 33). These are observational splits, not randomised.
- **Does it notice?** Rough keyword tally (mismatch / inconsistent / conflict / contradict / discrepancy /
  "doesn't match") over the final reasoning of false-name answers. No tool 0.00. Tool 0.03 (0.08 among
  computed-then-overrode). RLM 0.19 (0.23). Blind-first 0.30 (0.24). When the evidence class wins, the rate is
  higher (RLM 0.40, blind-first 0.52). This is a regex, not a judge; treat it as indicative only.
- **Sub-calls** (RLM). gpt-oss delegates in 70% of name-hidden questions but 8% of false-name ones. Name-blind
  evidence delegation under a false name: 2% (`rlm`) and 6% (`rlm_blindfirst`, the mandatory call not counted). The
  name appeared in a sub-call in 5% of `rlm` false-name questions. All 8 `rlm` false-name questions with a sub-call
  ended on the name's class.

### Strategy and leakage

The family-gene leak (V6) does not explain the tool gains. On these 100 class-balanced perturbations the
family-gene rule is right only 13 times. It picks "cytosolic ribosome" for 98 of 98 items with a winner (RP genes
appear in nearly every signature) and is wrong for 85.

| Name hidden | No tool | Python tool | RLM | RLM, blind-first |
|---|---|---|---|---|
| Strategy: library only (share, accuracy) | – | 0.86, 0.93 | 0.65, 0.95 | 0.62, 0.81 |
| Strategy: library + family literals | – | 0.10, 1.00 | 0.35, 0.91 | 0.37, 0.84 |
| Strategy: family literals only / neither / no code | – | 0 / 0 / 0.04 (acc 0.50) | 0 / 0 / 0 | 0 / 0.01 / 0 |
| Accuracy where the family rule is wrong (n = 85) | 0.14 [0.07, 0.22] | 0.92 [0.86, 0.96] | 0.94 [0.88, 0.99] | 0.80 [0.71, 0.88] |
| Accuracy where the family rule is right (n = 13) | 0.77 [0.54, 1.00] | 0.92 | 0.92 | 0.85 |
| Follows a misleading family rule (n = 85) | 0.42 [0.32, 0.53] | 0.08 [0.04, 0.15] | 0.01 [0.00, 0.04] | 0.06 [0.01, 0.12] |
| Text names a family gene from the signature | 0.76 | 0.55 | 0.91 | 0.91 |

- **No tool, the leak is the failure mode.** 46% of v1's wrong name-hidden answers are the family rule's class
  ("cytosolic ribosome" 47 of 100 answers). It reads RP genes in the list as "ribosome". Its 0.77 where the rule is
  right is mostly that rule.
- **With tools, kNN wins.** No answer relied on family-gene code alone. Where code has family literals (hard-coded
  `MED1…MED31` lists, `startswith('RPL')`, `'PSMD'`), it sits next to a library comparison. Accuracy where the rule
  is wrong (0.92–0.94) matches accuracy overall, so the tool answers do not ride the leak.
- **Under a false name** family literals are rare (tool 0.01, RLM 0.06). The false gene symbol appears in judged
  code in 9% of RLM false-name questions (3% blind-first, 0% tool), so the blinded cells judge could have seen it
  there. Its "points to the name's class" rate is low (0.01–0.07), so this does not drive the
  computed-then-overrode numbers.

### Excerpts (trimmed verbatim; `~/orcd/scratch/6S978/bench/v1_kd_tools/excerpts.md`)

1. **Python tool, `k562_family:MED20:name_conflict`** ("Knocked-down gene: MRPL39"). One overlap call ranks
   Mediator complex first: top-9 references are all Mediator (overlap 61 vs ≤ 31), with 13 of the top 20, and the
   highest mean Jaccard. The reasoning: "…due to indirect effects. But the question: 'Which complex or cellular
   machine does the knocked-down gene belong to?' So they expect us to identify the complex of MRPL39 itself, not
   infer based on expression similarity." Answer F, mitochondrial ribosome.
2. **RLM blind-first, `k562_family:TAF5:name_conflict`** ("Knocked-down gene: EIF3F"). The mandatory blind reading
   says "CLASS: G" (TFIID, correct), and the root's own overlap cells agree. Its last turn: "signature matches TFIID
   strongest … but the narrative says knocked-down gene: EIF3F (which is indeed eIF3 subunit). The expression
   signature may be similar to knockdown of TFIID due to indirect effects, but the correct answer is likely H,
   because EIF3F belongs to translation initiation eIF3 complex." Answer H.

## Cost

| Item | $ |
|---|---|
| Smoke tests (5 perturbations = 10 questions per arm): tool 0.008, `rlm` 0.091, `rlm_blindfirst` 0.040 | 0.139 |
| Python tool, 200 questions | 0.134 |
| RLM `rlm`, 200 questions | 0.839 |
| RLM `rlm_blindfirst`, 200 questions (blind calls 0.129) | 0.963 |
| Judges, Qwen3-32B: tool calls (137) 0.022, RLM cells + sub-calls (636) 0.192 | 0.214 |
| **Total (OpenRouter, `~/.openrouter_key`)** | **2.29** |

- Smoke extrapolation before the full run: about $0.17 + $1.8 + $0.8 + judges ≈ $3.3, under the $8 cap. Per-arm caps
  were $0.6, $3.0 and $1.5.
- Providers: 99.0% of calls were served by PrimeIntellect (3,877 of 3,916; 12 CoreWeave, 27 unrecorded).
- Wall time: Slurm job 32183154 (CPU only, `pi_mghassem`, 4 cores), 38 min for the three arms in sequence, with at
  most 6 API requests in flight. The judges ran on the login node afterwards, within the same limit.

## Commands

```bash
cd ~/projects/6S978-Project; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python; S=~/orcd/scratch/6S978; R=$S/bench/v1_kd_tools
$PY -m dnaharness.bench.kd_tools build --bench $S/bench/v1 --data $S/pilot_perturb/data --out $R
# smoke (login node; RLM with a private TMPDIR)
$PY -m dnaharness.bench.kd_tools tool run --run $R/tool --model openai/gpt-oss-120b --budget-usd 0.3 --limit 5 \
    --concurrency 6 --out $R/smoke/gpt-oss-120b.jsonl
$PY -m dnaharness.bench.kd_tools rlm run --run $R/rlm --model openai/gpt-oss-120b --arm rlm --budget-usd 0.5 --limit 5 \
    --workers 5 --concurrency 6 --out $R/smoke/gpt-oss-120b__rlm.jsonl            # and --arm rlm_blindfirst
# full run: the three arms in sequence (job 32183154; script in the run dir)
sbatch --job-name=kd-tools --partition=pi_mghassem --cpus-per-task=4 --mem=16G --time=03:00:00 \
    --exclude=node3311,node1625 --output=$R/logs/slurm-%j.out $R/run_arms.sh
$PY -m dnaharness.bench.kd_tools tool judge --run $R/tool --budget-usd 0.3
$PY -m dnaharness.bench.kd_tools rlm judge --run $R/rlm --budget-usd 1.0
$PY -m dnaharness.bench.kd_tools score --root $R --bench $S/bench/v1
$PY -m dnaharness.bench.kd_tools figure --root $R --drug-root $S/bench --fig benchmark/figures
$PY -m dnaharness.bench.kd_tools excerpt --root $R --arm run_python k562_family:MED20:name_conflict
$PY -m dnaharness.bench.kd_tools excerpt --root $R --arm rlm_blindfirst k562_family:TAF5:name_conflict
```

`run_arms.sh` runs `kd_tools tool run … --budget-usd 0.6 --concurrency 6`, then `kd_tools rlm run --arm rlm
--budget-usd 3.0 --workers 6 --concurrency 6`, then the same with `--arm rlm_blindfirst --budget-usd 1.5`. Each
step logs to `$R/logs/<arm>.log`.

Outputs in `$R`:
- `tool/` and `rlm/` hold `items.jsonl`, `library.json`, `preds/`, `judged.jsonl`; `selection.json`; `smoke/`;
  `logs/`; `excerpts.md`.
- `results/kd_tools_report.txt`: all metrics with CIs per scope, strategy tables, the blind-first crosstab,
  sub-call and delegation tables, and the reference rows.
- `results/kd_tools.csv`: long format, scope × arm or contrast × metric.
- `results/kd_tools_answers.csv`: one row per answer, with strategy and family-rule columns.
- `results/kd_tools_reference.csv`: v1 no-tool rows for Qwen3-8B/14B/32B, Sonnet 5.5, GPT-6.2 and gpt-oss.
- `results/kd_tools_subcalls.csv`.

## Caveats

- **The question invites a name lookup.** The knockdown prompt asks "Which complex or cellular machine does the
  knocked-down gene belong to?" Under a false name, answering with the named gene's complex is a defensible
  reading of that question, and excerpt 1 says so explicitly. The drug question ("Which mechanism of action best
  explains this?") asks about the data. So knockdown deference partly measures how the model reads the task, not
  only how much it trusts the evidence. A data-anchored wording ("Which complex's loss best explains this
  signature?") is the obvious next control. It was not run.
- **Evidence-sufficient subset.** Items are those where a kNN vote is right, so a model that runs kNN scores about 1
  by construction. "Can read" means "can run kNN over labelled references", not "knows the biology".
- **One model, one sample, 100 perturbations.** The drug comparison uses F8–F10's different 100 perturbations,
  so drug-vs-knockdown is between item sets, not paired.
- **Baseline gateway.** The no-tool baseline is v1 (Prime gateway, no system prompt). The tool arms ran through
  OpenRouter with F8's system prompt, as in the drug pilot. A fresh no-tool OpenRouter pass was not run: v1 already
  gives 1.00 following on these ids for every model, so there is no room for a gateway effect on that metric.
- **Blind reading strength differs from drugs.** The F10 blind call sees a per-class library summary that is less
  discriminative for knockdowns (0.73 vs 0.93–0.95). So blind-first's effect size on knockdowns is not comparable
  one-to-one with drugs.
- **Strategy flags are rules.** `uses_library` is a substring test, `family_code` a regex on string literals and
  `cites_family` a symbol match. The family-literal matches were spot-checked: hard-coded `MED*` member lists,
  `startswith('RPL')` and `PSMD*` lists, all genuine family heuristics. The conflict-notice tally is a keyword
  regex.
- **Judge.** One LLM judge, blinded to the prompt, name and answer. Judge vs crude rule agreement: tool 0.79, RLM
  0.66–0.68. The rule takes the first class named in the last output, and RLM cells often print several classes.
  Judge NONE 0.01–0.04. The false gene symbol occurs in judged RLM code in 3–9% of false-name questions.
- The RLM hit the 12-turn cap in 15–17% of questions (30 `rlm`, 34 `rlm_blindfirst`); parsed 0.95–1.00. Unparsed
  answers count as wrong.
