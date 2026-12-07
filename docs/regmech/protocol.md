# RegMech protocol and analysis plan (v0.1)

This document defines four things:

- what a RegMech task shows and hides;
- how a model is run and scored;
- which contrasts are confirmatory;
- which gates a result must pass before it can be stated as a claim.

The registered machine-readable versions are listed below. Their SHA-256 values go into the eval freeze record:

| File | Contents |
|---|---|
| `configs/regmech/analysis_plan.yaml` | analysis plan |
| `configs/regmech/gates.yaml` | gates and thresholds |
| `configs/regmech/conditions.yaml` | conditions |
| `configs/regmech/models.yaml` | model capability registry |

A change after the freeze is a deviation and must be written to the decision log.

## 1. The capability under test

RegMech asks whether a model **reads the DNA it is given and composes what it reads** into a correct quantitative
or logical conclusion. A model can look competent without doing this. It can:
- copy a visible value;
- answer from text priors about named transcription factors;
- emit a constant verdict;
- use an additive guess.

Each track is therefore paired with controls that separate these behaviours from reading and composing.

## 2. Tracks: what is visible, what is withheld

| Track | Task | Visible to the model | Withheld (private `_meta`) | Score |
|---|---|---|---|---|
| `protocol_sanity` | echo a given number in the answer format | the number | nothing | exact |
| `atomic` | read real 160 bp inserts: edit count / positions / span / substring, identity of two constructs | the inserts (raw text or native handles) | the answer | exact |
| `A_observed` | compose given measurements into a contrast (1 or 2 contexts) | all four measured states | nothing beyond the arithmetic | exact (2 dp, atol 0.005) |
| `A_premise` | update / invariance / relabel a contrast under a stated premise change | the measurements + the premise | nothing beyond the arithmetic | exact |
| `B_missing` (primary) | predict the hidden double-scramble activity y11 | the three single/WT activities (00, 10, 01) at one day, a train-only assay scale card, and, depending on the condition, the DNA | y11, ε, source IDs, coordinates | bounded loss on y11 |
| `B_panel`, `B_transport` | predict all four states / transport an interaction across days | DNA + context (+ other-day values for transport) | the targets | bounded loss |
| `C_grounded` | evaluate sequence predicates on synthetic DNA, then a rule graph over them | DNA (raw / native) or the predicate values (symbolic), the graph, the predicate definitions | the output and the predicate values | exact 0 / 1 |

In A, each episode is affine-reconstructable from what it shows. In B, it is not: the writer checks every episode
by exact rational elimination.

The prompts state:
- the assay, its units and the design states;
- that motif names are cluster-representative PWMs, not binding calls;
- that scramble realisations differ, so the actual sequences govern.

They contain no outcome adjectives.

## 3. Conditions (ablation ladder)

`B_missing` conditions share their queries (family × day), so every contrast is paired on the same items.

| Condition | DNA shown | Purpose |
|---|---|---|
| `b_missing_native` | the four inserts through the native DNA interface (one handle each) | full, native models |
| `b_missing_raw` | the four inserts as text | full, text models |
| `b_missing_annotations` | none; design annotations only (window coordinates, positions, labels) | H1 control |
| `b_missing_no_dna` | none | secondary control |
| `b_missing_wrongdna_native` / `_raw` | a donor quartet: same canonical label, different component, matched spacing bin and GC tertile; the recipient's values and labels are kept | H2 control (input use, not input presence) |
| `b_missing_oracle_facts` | exact sequence facts instead of sequences | diagnostic: extraction vs. use |
| `b_missing_permuted_raw` | construct order shuffled, IDs renamed, A/B swapped consistently (ε invariant) | format-invariance check |
| `*_min` | as above, minimal protocol | keeps native models measurable without JSON |

`C_grounded` renders the same episodes in several forms, paired by episode:
- `c_symbolic`: predicate values given;
- `c_raw` and `c_native`: DNA to be read;
- `*_min` variants.

`c_atoms_*` episodes ask for one predicate, with no graph.

## 4. Running a model

### Harbor

Gateway-served models run through the Harbor path:
- **Agent.** `RegMechDirectAgent` renders one user message (instruction + canonical JSON inputs) and makes **one**
  call, with no tools, no retries and no child calls.
- **Native handles.** For native models, each construct's handle appears exactly once (≤ 4 per call).
- **Gateway checks.** The gateway echoes the effective seed, decoding settings and handles resolved or
  neutralised. The agent checks the echo, and any mismatch is recorded.
- **Seeds.** Seeds are deterministic: `sha256(seed_base | call_idx)`, where `seed_base` depends on the episode,
  served model, policy and attempt.

### Batch

Models the gateway cannot serve run through the batch path (`bm.regmech.batch`). It uses offline vLLM with the
**same** renderer, handle policy, seed rule and budget.

The two paths must agree, checked by `cli agree` on an overlapping cell. Render SHA, prompt fingerprint,
effective seed and decoding must be 100% equal.

### Decoding

| Policy | Settings | Use |
|---|---|---|
| `regmech_sampled` | temperature 0.6, top-p 0.95, top-k 20, thinking on | primary |
| `regmech_greedy` | temperature 0, thinking on | agreement and deterministic reruns |
| `regmech_sampled_16k` | as `regmech_sampled`, `max_tokens` 16,384 | eval budget for a model that fails the truncation rule |

**Budget.** The `max_tokens` budget is the pilot value (12,288), frozen at the end of the pilot with this
truncation rule:
- keep it if truncation is ≤ 5% for 32B models and ≤ 10% for small models;
- otherwise raise it to 16k (`regmech_sampled_16k`, registered before the pilot was read).

Truncation is reported per cell: `finish_length` (cut anywhere) and `cut_in_think` (cut inside reasoning). The rule is
applied per model over all its pilot trials by `python -m dnaharness.bm.regmech.m2`, which writes the result into
`configs/regmech/freeze_m2.yaml`. Both execution paths take the policy and budget from the model's plan cell, so a
Harbor model and a batch model with the same budget decode identically.

**Attempts.** Primary cells get 3 attempts. Secondary cells get 1 attempt if the pilot shows run-to-run variance
below 10% of the component-level variance. Attempts are separate ledger entries and are never pooled with retries.
The locked eval runs as three plans derived from the freeze list (`m2.py plans`):

| Plan | Conditions | Attempts |
|---|---|---|
| `eval_core` | the six B_missing P0 conditions (native, raw, annotations, no DNA, wrong DNA native / raw) | 3 |
| `eval_bsec` | B secondary: oracle facts, minimal protocol, format-permuted, B_panel, B_transport | derived (1 or 3) |
| `eval_exact` | sanity, atomic, A, C (exact-scored) | 1 |

### Failures

Every expected (model × task × attempt) is in the expected ledger before submission. Unsupported cells are listed
there with their reason (`configs/regmech/models.yaml`) and are never silently dropped.

Infrastructure failures are retried only through `cli retry --infra-only`:
- server error, sandbox error, timeout before an answer, missing.

A completed answer, right or wrong, is never re-run.

## 5. Answer protocols and scoring

### Answer protocols

There are two answer protocols, never pooled:

- **`regmech.answer.v1` (strict JSON).** The answer is a bare object or exactly one fenced block.
  - Structure: `{schema_version, episode_id, predictions[, claims, limitations]}`.
  - Limits: ≤ 32 KiB; depth ≤ 8.
  - Rejected: duplicate keys, NaN or Infinity, unknown keys.
  - An invalid claim never discards a valid prediction.
- **`regmech.answer_min.v1`.** The last line is exactly `Answer: <JSON number>`, giving the single hidden
  primitive: y11 in B, the rule output in C.

### Scoring by track

| Track | Rule |
|---|---|
| A, atomic, sanity | exact against the displayed values |
| B_missing, B_transport | only the submitted y11 is scored: loss = min(\|y11_hat − y11_measured\| / c, 1), with c = 2.05; reward = 1 − loss |
| B_panel | the contrast computed from all four submitted primitives |
| C | exact 0 / 1 on the rule output |

For B_missing and B_transport:
- the implied ε uses the **displayed** singles;
- a missing or invalid answer has loss 1.

Unclipped error, interval score and coverage are reported as secondary metrics.

### Evidence claims

Typed evidence claims are optional, but requested where relevant (sequence, computation, context). They are
verified deterministically against the private evidence:
- substrings, edits, motif scanner hits, displayed measurements, linear combinations, rule applications.

Each claim is graded for factual correctness, support, relevance and epistemic status. A PWM claim labelled
"observed" fails, and citing a hidden target fails.

### Verification

The verifier is stdlib-only and runs inside the sandbox (`python3 -I -B /tests/score.py`). Every trial is
re-scored on the host, and the two records must agree byte for byte.

## 6. Endpoints and confirmatory hypotheses

### Primary endpoints

| Track | Endpoint |
|---|---|
| B_missing | component-weighted bounded loss on y11 |
| C_grounded | exact accuracy (chance 0.5) |

### Aggregation

| Track | Order | Weighting |
|---|---|---|
| B | attempts → query → family → component | components weighted equally |
| C | attempts → episode → matched set | sets weighted equally |

Intervals come from a paired percentile bootstrap over components (B) or sets (C): 10,000 resamples, seed 1729.

### Confirmatory hypotheses

These are one-sided, with Holm correction across (model × hypothesis) at α = 0.05. Each model uses its primary
representation: native for native-DNA models, raw for text models.

| ID | Hypothesis |
|---|---|
| H1 | L(full) < L(annotations_only): the DNA adds information beyond the design annotations |
| H2 | L(full) < L(matched_wrong_dna): the model uses *this* DNA, not just the presence of DNA |
| H3 | full vs. B4, the strongest no-DNA baseline (gradient boosting on visible values, day, labels and windows; fit on train + dev, predicted on eval after the freeze). Two-sided, descriptive. |
| H4 | C DNA conditions: held-out accuracy > 0.65, **and** joint success on the DNA-necessity pair (E0 + E1) > 0.25, **and** joint success on the graph-necessity pair (E0 + E2) > 0.25 |

A constant answerer, a DNA-blind answerer and a graph-blind answerer each score 0 on at least one H4 pair metric.

Secondary analyses:
- full vs. no-DNA;
- the C extraction gap (symbolic − DNA, paired by episode);
- atoms-only accuracy and E3/E4 invariance;
- A strict / update / invariance / relabel accuracy;
- minimal-protocol cells, reported separately.

**Power.** n_req = ((1.96 + 0.84) · σ_d / δ)². Here σ_d is the pilot's component-level SD of paired differences, and
δ = 0.05 log2 = 0.0244 in loss units.

**Sensitivity analyses** (`analysis.sensitivity`; each re-scores the *submitted* y11 after first reproducing the
scorer's loss exactly with the original gold; no submitted primitive keeps loss 1):
- gold redrawn 1,000 times: y11 ~ N(y11 measured, Σ_y11) per family, using the 3×3 cross-day block of the family
  covariance (the displayed singles are fixed inputs, so redrawing y11 is exact for this loss); each draw gives a
  point estimate of every H1/H2 contrast, reported as the 2.5–97.5% range;
- c/2 and 2c;
- the high-precision subset (eligible, no SE flag, moderated SE(ε) at or below the train median);
- y11 estimated from replicates b1–b3 only.

## 7. Collapse preconditions and the validity matrix

Collapse is checked **before** any input-use contrast is read.

| Track | A cell is collapsed if… |
|---|---|
| B | ≥ 80% of answers copy the additive forecast, **or** ≥ 50% of answers take one modal value, **or** ≥ 90% of answers are identical across conditions on the same query |
| C | the accept share leaves [0.35, 0.65] overall or within any depth stratum (labels are balanced at 0.50) |

A collapsed cell's contrasts are reported as **"inconclusive (collapsed)"**. They are never read as "does not use
the input".

Each track × model cell then gets a status:

| Status | Meaning |
|---|---|
| `TESTS` | the cell measures the capability; may carry the `exploratory` reason |
| `DOES_NOT_TEST` | the cell cannot measure it, with a reason: `no_signal`, `noise_dominated`, `shortcut_solvable`, `collapsed`, `interface_invalid` or `leak` |
| `NOT_RUN` | declared unsupported or not run |

A model whose protocol-sanity parse rate misses G6 is `interface_invalid` for that protocol. If sanity items were
not run, the interface is *unmeasured*, not invalid.

## 8. Gates and permitted claims

| Gate | Requirement |
|---|---|
| G1 | source inventory and state-mapping rules R1–R4 hold on the pinned bytes |
| G2 | median train replicate Pearson ≥ 0.70 (≥ 0.50: exploratory) |
| G3 | strict nucleotide-factorial families: 0 / 1,517, so every B claim is conditional on the realised scrambles |
| G4 | no forbidden strings in public files; allowlist renderer; affine audit |
| G5 | no cross-split edges; largest component ≤ 1% of families |
| G6 | sanity parse: strict JSON ≥ 0.90, minimal ≥ 0.95; slots = handles; Evo2 cache identity: cosine ≥ 0.99 on 20 recomputed sequences |
| G7 | every task's oracle answer reproduces its gold (host) |
| G8 | controlled corpus: executor = gold, label balance, shortcut audits, composition-decisive share |
| G9 | step-0 signal gate (train/dev only): `pass:validated` / `inconclusive:exploratory` / `fail:noise_dominated` / `fail:no_headroom` |
| G10 | per model: A strict ≥ 0.90, update ≥ 0.85, invariance / relabel ≥ 0.90; C symbolic held-out ≥ 0.80, depth-4 ≥ 0.65 |
| G11 | claims (below) |

Claims (G11), per model:

- **`incremental_sequence_value_supported`.** Requires H1 and H2 rejected after Holm, and the collapse
  preconditions met. It is flagged if G9 did not pass.
- **`empirical_prediction_supported`.** The full condition beats the additive and constant baselines.
- **`grounded_compositional_behavior_supported`** (controlled scope only). Requires:
  - H4;
  - E3 invariance ≥ 0.80;
  - atoms-only accuracy ≥ 0.70;
  - the cell not collapsed.

A failed G9 is not a stop. B_missing then becomes exploratory, and the grounded-reasoning claim rests on C.

## 9. Control systems (C7)

Three deterministic answerers run through the same planner, ledger, collector, host scorer and analysis
(`bm.regmech.controls`). They show that the B contrasts can come out either way and are not artefacts of the
pipeline.

| Control | Answer | Expected |
|---|---|---|
| `control-b4` (negative) | B4 (no DNA) in every condition | H1 / H2 differences exactly 0 |
| `control-dnahash` (sensitivity only) | additive + noise drawn from a hash of the DNA shown | H1 / H2 fail: reacting to the DNA is not using it |
| `control-b10` (positive) | B10 on the DNA shown: own quartet in full, donor quartet in wrong-DNA, B4 when no DNA is shown | H1 / H2 pass when G9 passes |

## 10. What is frozen, and when

Before any eval target is read, at the end of the dev pilot (`configs/regmech/freeze_m2.yaml`), the following are
frozen:
- QC thresholds, replicate set, high-precision subset and c;
- one prompt version per track;
- the token budget and attempts;
- the model matrix with its declared-unsupported cells, and the native cache choice;
- the wrong-DNA matching rule and seed;
- the C eval strata;
- the collapse thresholds;
- the G9 branch;
- the eval size (n_req);
- the hash of this analysis plan.

`regmech freeze` then:
- makes the eval release read-only;
- records the merkle hash of the public task files, the SIF SHA and Evo2 cache coverage;
- seals the record into the release manifest.

`regmech preflight` refuses to submit eval work against an unfrozen or modified release.

## 11. Stop conditions

Work stops and is reported, rather than worked around, on any of these:
- a checksum or inventory mismatch;
- an ambiguous join or a mapping-rule failure;
- a hidden target becoming visible;
- a split-independence failure;
- silent truncation;
- a scorer that cannot reproduce its gold;
- an effective serving configuration that differs from the declared one.
