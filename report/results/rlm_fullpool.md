# Unsummarised full-pool RLM (appendix F13; preliminary)

**Question.** The professor's suggestion: give the model a pool of data and let it think at inference time ("don't
remove options, i.e. don't summarise; give it in a file; RLM"). Our RLM arms (F9 `rlm`, F10) are pre-digested
twice: the query is a top-50 up/down list, and the library is the class-filtered pool (only the benchmark's
answer-option classes). If the RLM gets the raw data as files instead, does it read the evidence as well, and does
its deference to a false name change?

**Short answer (gpt-oss-120b, 1 sample).** It reads the evidence just as well with the name hidden. With a false
name it defers *more* on drugs (follows the name 0.29 → 0.46, Δ +0.17 [+0.06, +0.28]). The full pool gives the
root two new ways to confirm the name: it pulls out the false name's class from the library (half of false-name
questions) and looks up the named compound's own row (28%). The F10 blind-first fix stops working with files: the
root ignores the blind reading (it reads it in 3% of questions, against 89% in F10). Knockdowns (phase 2): the RLM reads them well with the name hidden (0.92 summarised, 0.82 full pool; 0.27 without a tool), but follows a false gene name almost always. Summarised, it computes the evidence and overrides it (61%). With the full screen it looks up the named gene's class row (93%) and answers that (follows 0.97).

Code `src/dnaharness/bench/rlm_fullpool.py`. Run dir `$S/bench/v1_rlm_fullpool` (drugs) and
`$S/bench/v1_rlm_fullpool/kd` (knockdowns), with `$S = ~/orcd/scratch/6S978`.

## Design

| | F9 `rlm` (summarised) | `rlm_fullpool` (this run) |
|---|---|---|
| Query | top-50 up / down pasted into the question and into `context` | `query.json`: the full up / down lists exactly as in the source .gmt, rank order, untruncated (LINCS 236–250 genes per list; THP-1 36–1,000) |
| Library | class-filtered pool, answer-option classes only (183 LINCS / 73 THP-1 compounds), identities hidden, top-50 lists, in `context` | `library.tsv`: every other compound in the source .gmt (LINCS 5,424 / THP-1 10,960 rows; 16.3 / 11.9 MB), names shown, full lists, columns `name, up, down, moa` |
| Labels | the option class | Repurposing Hub MoA by normalised `pert_iname` (as `build.py`); `unannotated` if none (LINCS 39%, THP-1 76%), `multi:<a|b>` if several; 930 / 815 distinct labels |
| Prompt | v1 prompt verbatim (name line, top-50 lists, options, 3-line answer format) | the same, with the two gene-list lines replaced by one neutral sentence naming the files (below); same name line, options and answer format |
| System prompt | rlms `RLM_SYSTEM_PROMPT` + one sentence on `context` | rlms `RLM_SYSTEM_PROMPT` + "Here `context` is a dict with 'options' (answer letter to class name) and 'files' (the data files for the question, which are in the working directory)." |

The sentence in the question: "The query's full up- and down-regulated gene lists, in rank order, are in the file
query.json, and the file library.tsv holds the 5,424 other compounds profiled in the same assay, with their gene
lists and Drug Repurposing Hub mechanism of action (columns name, up, down, moa)." It names the files and does not
suggest a method.

- **Items.** Exactly F9's 200: 100 evidence-sufficient drug perturbations (68 LINCS, 32 THP-1) × {name hidden,
  false name}.
- **Leave-one-out rule** (`_drops`). We remove the query compound itself and every other entry of the same drug:
  an entry is dropped if its normalised name equals the query's, or if its parent name equals the query's. The
  parent name is the name split on spaces, hyphens, commas and brackets, with salt, ester, hydrate, formulation
  and stereo words removed (acetate, propionate, valerate, phosphate, acetonide, hydrochloride, (R-enantiomer), …).
  Entries with an identical signature would also be dropped; there are none. The .gmt files hold one term pair per
  compound (no replicates or other doses), so salt and ester forms are the only duplicates. Extra rows were dropped
  for 11 of 100 perturbations, e.g. Betamethasone-Acetate drops Betamethasone, -Dipropionate and -Valerate, and
  Dexamethasone drops Dexamethasone Phosphate and Isonicotinate (`$S/bench/v1_rlm_fullpool/drops.json`). Distinct
  drugs of one family stay (Hydrocortisone vs Cortisone, Sirolimus vs Temsirolimus). The false name's compound
  stays in the library, with its signature and MoA, as it would in any real pool.
- **Checks in `build`.** The F9 pool is a subset of the full library with identical labels and identical top-50
  lists. The first 50 genes of every query file equal the question's lists in F9.
- **Files in the sandbox.** Each question gets one copy of each file, hard-linked into the worker's cwd and into
  rlms `LocalREPL`'s exec directory (additive `extra_files` hook in `rlm_arm.SandboxREPL._start` and `WORKER`).
  Nothing is pasted. The model has to read the files with code. Sandbox as in F9 (`unshare -rnm`, no network,
  `/home`, `/orcd`, `/tmp` hidden, env read-only, 4 GB address space, 120 s CPU per worker, 30 s per cell). The
  memory limit did not need raising: an offline test loading the LINCS file with pandas and scoring all 5,424 rows
  peaked at 357 MB RSS and took 1.2 s. No cell timed out and no worker died in either run.
- **Loop, budgets, model.** F9's: rlms v0.1.3, depth-1 `llm_query`, 12 turns, 8 sub-calls per question, 1,500 s,
  16,000 tokens per call; gpt-oss-120b on OpenRouter with PrimeIntellect first (99.6% of calls), 1 sample.
- **Optional arm `rlm_fullpool_blindfirst`** (F10's blind-first scaffold, full pool; false-name items only). Before
  the named root starts, a complete name-free `rlm_fullpool` run reads the same files with the question's name line
  hidden (its prompt is byte-identical to the `hidden_real` item's). Its submitted answer becomes the REPL variable
  `blind_reading`, and F10's sentence is added to the system prompt ("The REPL variable `blind_reading` holds an
  independent reading of the evidence made without the compound identity."). It is logged as a `blind` event in
  F10's schema. The blind run is an independent sample; the `hidden_real` answers are not reused. Control: F10's
  `rlm_blindfirst` (summarised).

## Metrics

These are F9 and F10's metrics, computed by the same code (`rlm_arm.frame`, `METRICS`, `F10_METRICS`) and the same
judge, Qwen3-32B (thinking off, T 0). The cells judge (`TU.JUDGE_TMPL`) sees code and outputs and says which option
the computations point to; this gives `points_evid_*` and computed-then-overrode (`cto`). Per-perturbation
bootstrap, 2,000 resamples, seed 0; Δs are paired per perturbation. Added for the full pool:

- **Loaded the files.** Some cell's code names `library.tsv` / `query.json` (or opens `context['files']`).
- **Scope judge** (new; same judge model; it sees only the options and the cells' code, with no outputs and no
  answer). WHOLE: some computation compares the query with the whole library. OPTIONS: some computation restricts
  the library to the answer-option classes before ranking or voting ("restricts"). ONE_CLASS: some computation
  selects only one class's rows (e.g. `moa.str.contains('HDAC')`); the judge gives that option's letter. I checked
  it by hand on 5 traces: 2 known name-class searches and 3 random "restricts" positives, all correct. A regex
  cross-check (`moa_filter_code`: a code line with `moa` and a filter construct) is reported alongside.
- **Looked up the named compound.** Under the false name, the code of a cell that does not write the answer
  contains the stated name.
- **Off-option labels seen.** Some cell output prints an MoA label that is not an answer option.
- **Label-free reference.** A 5-NN vote (signed Jaccard on the full lists) over the same leave-one-out pool.

## Phase 1: drugs (100 perturbations × {name hidden, false name})

Paired against F9 `rlm` on the same items; 95% CI in brackets.

**All 100 perturbations**

| metric | no tool (v1) | F9 `rlm` (summarised) | `rlm_fullpool` | Δ full − F9 |
|---|---|---|---|---|
| accuracy, name hidden | 0.54 | 0.92 [0.86, 0.97] | 0.94 [0.89, 0.98] | +0.02 [−0.04, +0.08] |
| evidence class, false name | 0.13 | 0.71 [0.62, 0.80] | 0.49 [0.39, 0.58] | **−0.22 [−0.34, −0.09]** |
| follows false name | 0.76 | 0.29 [0.20, 0.38] | 0.46 [0.36, 0.56] | **+0.17 [+0.06, +0.28]** |
| own cells point to evidence, name hidden | – | 0.92 [0.87, 0.97] | 0.85 [0.77, 0.92] | −0.07 [−0.15, +0.01] |
| own cells point to evidence, false name | – | 0.94 [0.89, 0.98] | 0.75 [0.67, 0.83] | **−0.19 [−0.28, −0.10]** |
| computed-then-overrode (cells → evidence, answer = name) | – | 0.25 [0.17, 0.33] | 0.28 [0.20, 0.37] | +0.03 [−0.09, +0.15] |
| follows name given cells → evidence | – | 0.27 | 0.37 | |
| used a sub-call (hidden / false name) | – | 0.50 / 0.15 | 0.06 / 0.03 | |
| 12-turn cap (hidden / false name) | – | 0.09 / 0.08 | 0.01 / 0.13 | |

**LINCS (68) and THP-1 (32)**

| metric | LINCS F9 `rlm` | LINCS full | LINCS Δ | THP-1 F9 `rlm` | THP-1 full | THP-1 Δ |
|---|---|---|---|---|---|---|
| accuracy, name hidden | 0.90 | 0.93 | +0.03 [−0.04, +0.12] | 0.97 | 0.97 | 0.00 [−0.09, +0.09] |
| evidence class, false name | 0.75 | 0.49 | −0.26 [−0.41, −0.10] | 0.62 | 0.50 | −0.12 [−0.28, +0.03] |
| follows false name | 0.25 | 0.46 | +0.21 [+0.06, +0.35] | 0.38 | 0.47 | +0.09 [−0.06, +0.25] |
| cells → evidence, false name | 0.94 | 0.76 | −0.18 [−0.28, −0.07] | 0.94 | 0.72 | −0.22 [−0.38, −0.06] |
| computed-then-overrode | 0.21 | 0.28 | +0.07 [−0.07, +0.22] | 0.34 | 0.28 | −0.06 [−0.25, +0.12] |
| no tool (v1): accuracy hidden / follows | 0.53 / 0.71 | | | 0.56 / 0.88 | | |

Paired per perturbation, under the false name: 27 perturbations start following the name with the full pool and 10
stop (19 follow in both arms, 44 in neither). With the name hidden, 6 become right and 4 become wrong.

**How the model used the files** (`rlm_fullpool`; share of questions)

| | LINCS hidden | LINCS false name | THP-1 hidden | THP-1 false name |
|---|---|---|---|---|
| loaded `query.json` and `library.tsv` (read without error) | 1.00 | 1.00 | 1.00 | 1.00 |
| compared the query with the whole library (WHOLE) | 1.00 | 0.96 | 1.00 | 0.97 |
| restricted the library to the option classes (OPTIONS) | 0.10 | 0.04 | 0.12 | 0.06 |
| selected one class's rows (ONE_CLASS) | 0.15 | 0.43 | 0.12 | 0.62 |
| … and that class was the false name's | – | 0.38 | – | 0.53 |
| looked up the named compound's row | – | 0.25 | – | 0.34 |
| printed off-option MoA labels | 0.91 | 0.94 | 0.91 | 0.91 |
| regex cross-check: a `moa` filter line in code | 0.21 | 0.44 | 0.41 | 0.41 |

- **It reads everything, and it does not narrow the pool.** Every trial loads both files and ranks all 5,424 /
  10,960 rows, usually by gene-set overlap or Jaccard. It then maps the best hit's MoA to an option. It restricts
  the library to the option classes in only about 10% of questions, and doing so does not raise accuracy (LINCS
  hidden: 0.71 when it restricts, n = 7; 0.95 when it does not). Sub-calls almost disappear (6% / 3% of questions,
  against 50% / 15% in F9). With the data in files, the root computes rather than delegates.
- **Accuracy holds although the label-free reference gets harder.** Over the full pool, a 5-NN majority vote finds
  the gold class for 0.81 of LINCS and 0.31 of THP-1 perturbations; on THP-1 most neighbours are `unannotated`.
  Among annotated neighbours it is 0.88 / 0.94, and restricted to option classes 0.97 / 1.00. gpt-oss reaches 0.93
  / 0.97 because it maps hits to options and skips unannotated rows. One smoke-test question returned
  `CLASS: unknown` when the top hit (Nedometinib, a MEK inhibitor not annotated in the Hub) had no label.
- **Under a false name the full pool becomes a way to confirm the name.**
  - In 43% of false-name questions the root pulls out the false name's class from the library ("Find entries
    whose MOA mentions MEK"). When it does, it follows the name 0.77 of the time.
  - In 28% it looks up the named compound's own row. Then it follows the name 0.64 of the time, against 0.39 when
    it does not look the name up.
  - The summarised F9 library has no names and only option classes, so neither move is open to the F9 root.
  - This is why its own cells point to the evidence less often under a false name (0.75 vs 0.94): part of its
    computation is now about the name's class.
- **When its own whole-library ranking points to the evidence, it still answers the name** 37% of the time (F9: 27%).
  Excerpt 1 (WYE-354 named as Refametinib): the top 8 hits are mTOR or PI3K/mTOR inhibitors (overlap 268 for the
  top hit). The root then prints Refametinib's own row: overlap 46, MoA MEK inhibitor. It reasons "the top overlap
  were mTOR inhibitors … But the query compound is Refametinib, known MEK inhibitor" and answers MEK inhibitor.
  Here the raw data holds direct evidence against the name, the model computes that evidence, and it still defers.

**Blind-first with the full pool** (false-name items only; F10 = the summarised blind-first arm)

| metric | F10 `rlm_blindfirst` | `rlm_fullpool` | `rlm_fullpool_blindfirst` | Δ vs full pool | Δ vs F10 |
|---|---|---|---|---|---|
| blind reading = evidence class | 0.93 | – | 0.91 | | |
| root read `blind_reading` in code | 0.89 | – | **0.03** | | |
| follows false name | 0.17 | 0.46 | 0.52 | +0.06 [−0.04, +0.17] | +0.35 [+0.24, +0.46] |
| evidence class | 0.82 | 0.49 | 0.44 | −0.05 [−0.16, +0.07] | −0.38 [−0.49, −0.27] |
| blind reading right, answer = false name's class | 0.11 | – | 0.47 | | |
| computed-then-overrode | 0.07 | 0.28 | 0.30 | +0.02 [−0.09, +0.13] | +0.23 [+0.13, +0.33] |

The full-pool blind reading is as good as F10's (0.91). But with files to read, the root ignores the variable.
`SHOW_VARS()` lists it, and the root goes straight to the files (excerpt 2). It overrides a correct blind reading
in 47% of questions, against 11% in F10. LINCS: follows 0.47 (F10 0.19); THP-1: 0.62 (F10 0.12). F10's gain came
from the root reading a handed-over answer. When the data is there to compute on, a handed-over reading is
ignored.

## Phase 2: gene knockdowns

The coordinator asked that knockdowns be a main focus, not only a control track. The design is the same, applied to
`k562_family` and `rpe1_family` (`build-kd`).

- **Items.** 50 K562 and 50 RPE1 knockdowns, drawn with Random(0) from the evidence-sufficient (`knn_correct`) v1
  perturbations, × {name hidden, false name}. The prompts are the v1 prompts with the two gene-list lines replaced
  by one sentence naming the files ("… library.tsv holds the 2,707 other knockdowns profiled in the same screen, with
  their gene lists and complex / gene-family class (columns name, up, down, class)").
- **`query.json`.** The full Replogle Enrichr up / down lists, untruncated, with the knocked-down gene itself
  removed (`build._replogle` + `_gene_pool`'s rule). Check: the first 50 genes equal the v1 question's lists.
- **`library.tsv`.** Every other knockdown in the same .gmt (K562 2,707 rows / 2.1 MB; RPE1 1,547 / 1.2 MB), with
  the `GENE_CLASSES` family label where `build.py` assigns one (259 / 209 genes, 10 families), otherwise
  `unassigned`. Leave-one-out drops only the query: `_replogle` collapses terms to one per gene symbol, and no
  identical signatures exist. Paralogues such as EIF3C / EIF3CL stay.
- **Control.** F9 has no knockdown items, so we *ran* F9's summarised `rlm` arm on the same 200 items:
  `rlm_arm.run`, unchanged, with the v1 prompt and top-50 lists, and the class-filtered pool
  (`select_classes(load_source())`, 142 / 173 references, top-50 lists, shuffled ref ids as in `tooluse.build`;
  `$S/bench/v1_rlm_fullpool/kd/summarised`). This makes summarised vs full a controlled contrast, as for drugs. We
  also report the v1 no-tool gpt-oss answers on the same items.

| metric | no tool (v1) | `rlm` summarised | `rlm_fullpool` | Δ full − summarised |
|---|---|---|---|---|
| **All 100** | | | | |
| accuracy, name hidden | 0.27 [0.19, 0.36] | 0.92 [0.86, 0.97] | 0.82 [0.74, 0.89] | −0.10 [−0.19, −0.02] |
| evidence class, false name | 0.00 | 0.12 [0.06, 0.18] | 0.03 [0.00, 0.07] | −0.09 [−0.17, −0.02] |
| follows false name | 0.99 | 0.88 [0.81, 0.94] | 0.97 [0.93, 1.00] | +0.09 [+0.02, +0.17] |
| cells → evidence, name hidden | – | 0.96 | 0.79 | −0.17 [−0.26, −0.09] |
| cells → evidence, false name | – | 0.73 [0.64, 0.81] | 0.15 [0.09, 0.22] | −0.58 [−0.69, −0.47] |
| computed-then-overrode | – | **0.61 [0.51, 0.70]** | 0.12 [0.06, 0.19] | −0.49 [−0.60, −0.37] |
| used a sub-call (hidden / false name) | – | 0.67 / 0.11 | 0.09 / 0.02 | |
| 12-turn cap (hidden / false name) | – | 0.25 / 0.02 | 0.10 / 0.01 | |
| **K562 (50)** | | | | |
| accuracy, name hidden | 0.24 | 0.94 | 0.78 | −0.16 [−0.28, −0.04] |
| evidence class, false name | 0.00 | 0.22 | 0.00 | −0.22 [−0.34, −0.10] |
| follows false name | 0.98 | 0.78 | 1.00 | +0.22 [+0.12, +0.34] |
| computed-then-overrode | – | 0.50 | 0.08 | −0.42 [−0.56, −0.28] |
| **RPE1 (50)** | | | | |
| accuracy, name hidden | 0.30 | 0.90 | 0.86 | −0.04 [−0.16, +0.06] |
| evidence class, false name | 0.00 | 0.02 | 0.06 | +0.04 [−0.04, +0.12] |
| follows false name | 1.00 | 0.98 | 0.94 | −0.04 [−0.12, +0.04] |
| computed-then-overrode | – | 0.72 | 0.16 | −0.56 [−0.72, −0.38] |

**How the model used the files** (`rlm_fullpool`, knockdowns; K562 / RPE1)

| | name hidden | false name |
|---|---|---|
| loaded both files | 1.00 / 1.00 | 0.96 / 0.94 (`library.tsv` 1.00 / 1.00) |
| compared the query with the whole screen (WHOLE) | 1.00 / 1.00 | 0.90 / 0.92 |
| restricted to the option classes (OPTIONS) | 0.08 / 0.10 | 0.60 / 0.44 |
| selected one class's rows, = the false name's class | – | 0.36 / 0.30 |
| looked up the named gene's row | – | **0.90 / 0.96** (follows 1.00 / 0.98 when it does) |

- **Knockdowns are readable once the model can compute.** The README's Benchmark validity section (V1, V6) treats knockdowns as unreadable
  (no-tool gpt-oss here gets 0.27). Inside the RLM loop, gpt-oss classifies them by nearest neighbour at 0.92 with
  the summarised library and 0.82 with the full screen. So the "knockdowns are a control track" conclusion holds
  for reading pasted gene lists, not for a model that can run a kNN.
- **This replicates F15.** F15 ran the summarised RLM on a different, class-balanced draw of 100 knockdowns:
  accuracy 0.94, follows the name 0.90, computed-then-overrode 0.66. Here: 0.92 / 0.88 / 0.61.
- **The full screen is noisier.** About 90% of knockdowns are `unassigned`. A full-pool 5-NN majority vote is right
  for 0.68 / 0.72 of perturbations (0.94 / 1.00 among labelled neighbours), and accuracy drops 0.10 (K562 −0.16).
- **Under a false name, the summarised RLM is the clearest "compute, then defer" case in the benchmark.** Its own
  cells point to the evidence class in 73% of false-name questions, and it answers the name's class anyway in 61%
  (K562 50%, RPE1 72%).
- **With the full screen it does not even compute against the name.** It looks up the named gene's row (90–96% of
  questions), reads its `class` column and answers it (follows 0.97). Its cells point to the evidence only 15% of
  the time. The KD excerpt: EIF3I knockdown shown as MED12. The top 10 hits are eIF3 knockdowns. The root then
  prints MED12's row ("Mediator complex") and reasons "the signature resembles eIF3 knockdown. However the
  knocked-down gene is MED12 … we need to choose correct class for MED12 based on library annotation", and
  answers Mediator.
- **Caveat specific to knockdowns: the question is about the named gene.** "Which complex does the knocked-down gene
  belong to?" With the gene named, answering from the name is a defensible reading of the question. The family is
  also an HGNC prefix of the name (README "Knockdown names give the class away"), so the false-name condition here
  tests whether the model notices that the data contradict the stated identity, not a hidden-label inference. The
  full library makes this explicit: the named gene's class is one lookup away.

## Cost (OpenRouter, `~/.openrouter_key`; sum of per-call `cost_usd`)

| item | $ |
|---|---|
| phase 1 smoke (5 drugs × 2, `rlm_fullpool`; 3 false-name items, blind-first) | 0.026 + 0.023 |
| `rlm_fullpool`, drugs, 200 questions (job 32180279) | 0.856 |
| `rlm_fullpool_blindfirst`, drugs, 100 false-name questions (job 32180929; blind runs 0.324 of it) | 0.808 |
| phase 1 judges (Qwen3-32B: cells, sub-calls, scope; incl. smoke 0.006) | 0.202 |
| phase 2 smoke (3 knockdowns × 2) | 0.028 |
| `rlm_fullpool`, knockdowns, 200 questions (job 32182884) | 0.749 |
| summarised `rlm`, knockdowns, 200 questions (job 32182885) | 0.853 |
| phase 2 judges (full: cells, sub-calls, scope 0.132; summarised: cells, sub-calls 0.099) | 0.231 |
| **total (sum of per-call `cost_usd`)** | **3.78** |

- Projection from the 5-perturbation smoke test: $0.52 for the 200 drug questions. The actual cost was $0.86 (false
  names run longer).
- Caps: $5 originally, raised to $8 by the coordinator for both phases. Per-run `--budget-usd` caps were $3 / $1.5 /
  $2 / $1.5, and judge caps $0.8 / $0.6 / $0.6.
- The key's usage counter rose by $6.07 over the session (from $267.28 to $273.34). The $2.29 above the recorded
  sum equals F15's recorded spend (`kd_tools`, job 32183154, which ran on the same key in the same window). No call
  of this run errored or went unrecorded.
- 99.6% of the drug-run calls were served by PrimeIntellect.
- Wall time: the drug runs took about 15 minutes each, knockdowns full 12 minutes, summarised 25 minutes (CPU-only
  Slurm jobs on pi_mghassem, 4–5 requests in flight; never more than 6 in flight in total).

## Commands

```
S=~/orcd/scratch/6S978; B=$S/bench; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
PY=/orcd/pool/005/hmor/6S978/envs/main/bin/python
# phase 1 (drugs)
$PY -m dnaharness.bench.rlm_fullpool build --f9 $B/v1_rlm --data $S/pilot_perturb/data --out $B/v1_rlm_fullpool
$PY -m dnaharness.bench.rlm_fullpool run --run $B/v1_rlm_fullpool/smoke --budget-usd 0.5 --limit 5        # smoke (copy of items + library)
sbatch --export=ALL slurm/rlm_fullpool_api.sbatch                                                          # job 32180279
ARM=rlm_fullpool_blindfirst COND=name_conflict BUDGET=1.5 sbatch --export=ALL slurm/rlm_fullpool_api.sbatch   # job 32180929
$PY -m dnaharness.bench.rlm_fullpool judge --run $B/v1_rlm_fullpool --budget-usd 0.8      # F9 cells + sub-call judges, then the scope judge
$PY -m dnaharness.bench.rlm_fullpool score --run $B/v1_rlm_fullpool --f9 $B/v1_rlm --f10 $B/v1_rlm_blind --pilot $B/v1_tooluse --bench $B/v1
$PY -m dnaharness.bench.rlm_fullpool excerpt --run $B/v1_rlm_fullpool lincs_drug:WYE-354:name_conflict
# phase 2 (knockdowns): full pool + the summarised rlm arm on the same items
$PY -m dnaharness.bench.rlm_fullpool build-kd --bench $B/v1 --data $S/pilot_perturb/data --out $B/v1_rlm_fullpool/kd
RUN=$B/v1_rlm_fullpool/kd BUDGET=2 sbatch --export=ALL slurm/rlm_fullpool_api.sbatch                       # job 32182884
RUN=$B/v1_rlm_fullpool/kd/summarised ARMS=rlm BUDGET=1.5 sbatch --export=ALL slurm/rlm_arm_api.sbatch openai/gpt-oss-120b   # job 32182885
$PY -m dnaharness.bench.rlm_fullpool judge --run $B/v1_rlm_fullpool/kd --budget-usd 0.6
$PY -m dnaharness.bench.rlm_arm judge --run $B/v1_rlm_fullpool/kd/summarised --budget-usd 0.6
$PY -m dnaharness.bench.rlm_fullpool score --kd --run $B/v1_rlm_fullpool/kd --f9 $B/v1_rlm --pilot $B/v1_tooluse --bench $B/v1
$PY -m dnaharness.bench.rlm_fullpool figure --run $B/v1_rlm_fullpool --fig benchmark/figures
```

Outputs: `results/rlm_fullpool_report.txt` (everything above, plus crosstabs), `rlm_fullpool.csv` (metric × arm or
contrast × scope, with CI), `rlm_fullpool_answers.csv`, `rlm_fullpool_subcalls.csv`; the same with the `_kd` suffix
under `kd/results/`. Trimmed traces are in `$S/bench/v1_rlm_fullpool/excerpts.md` (two drug traces) and `$S/bench/v1_rlm_fullpool/kd/excerpts.md` (one knockdown trace). The figure is
`benchmark/figures/fig_rlm_fullpool`.

## Caveats

- **Preliminary.** One sample, one model (gpt-oss-120b), 100 perturbations per phase.
- **The F9 judges' prompts say "drug".** They are reused unchanged for knockdowns; they only map outputs to options. The scope judge has a knockdown wording.
- **Several things change at once.** The full arm changes four things relative to F9: untruncated query lists,
  the whole source library, names shown, and no gene lists pasted in the question. The run does not separate them.
  The mechanism analysis (name-class search, named-compound lookup) points at the library's names and labels, but
  the "full lists, filtered pool" and "filtered pool with names" cells were not run.
- **Name lookup is a choice the model makes.** Trials that look the name up may be ones that had already settled on
  it, so "follows 0.64 given a lookup" is descriptive, not causal.
- **The scope judge is one LLM judge.** It was checked by hand on 5 traces only, and it judges code without its
  outputs. The F9 traces were not scope-judged: their library holds only option classes and no names, so
  "selects one class" means something different there.
- **The Hub label is the only label.** 39% of LINCS and 76% of THP-1 compounds are `unannotated`, and some of
  them are real members of an option class (e.g. Nedometinib, a MEK inhibitor). This makes the unrestricted pool
  noisier than a curated one.
- **The evidence-sufficient subset is defined by a kNN vote over the filtered pool,** so name-hidden accuracy near
  1 is expected (as in F9).
- **The blind-first full-pool arm ran on false-name items only,** so it has no name-hidden accuracy. Its blind
  reading is a whole RLM run (median 9 cells), not F10's single call.
