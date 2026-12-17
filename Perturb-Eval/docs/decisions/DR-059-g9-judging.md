# DR-059: judging the G9 free-text answers

Date: 2026-12-14, written before any G9 answer was sent to a judge. Status: accepted (the user topped up the OpenRouter
credit for this step on 2026-12-14).

Scope: `review/final_items.py`, `review/interp_battery.py`, `review/__main__.py` (`collect-final`, `ibattery-items`,
`ibattery-eval`, the retest guard), `analysis/judge_report.py`. The judges, rubrics, request layout, blinding,
adjudication and `configs/review/judge_v1.yaml` are unchanged (DR-001, DR-050).

Everything here is exploratory. No registered comparison (PC1–PC8) uses a judge score, and the G9 report of record is
not changed by this step.

## 1. What is judged

Families with a judged explanation: **I01** (77 gene groups), **I02** (64 conditions × 7 views, the q02 hypothesis) and
**M01** (2 episodes). M02 has no free-text question.

`collect-final` picks receipts exactly as the final report does. Each planned (system, draw, episode) of these families
ends as one of:

- a judge item;
- `invalid_output`: no usable explanation, score 0, never sent;
- `declared_unsupported`.

Anything else stops the collection. Dry run: 13,431 planned, 4,837 to judge, 1,526 invalid, 7,068 unsupported (the cell
models answer no free-text question).

**Two differences from the G7 dev round.**

- **The answer text is now shown to the judges.** The dev collector sent the rationale and the typed claims only, so the
  I02 hypothesis (q02) itself was never judged. The answer text now comes first, then the rationale. Dev and G9 scores
  are therefore not on the same footing and are never compared.
- **An I02 submission without a q02 answer scores 0**, even if it gives a rationale: the hypothesis is the question. This
  affects 518 answers, nearly all from `mistral_7b_instruct_v0p2`, `gemma4_e4b_it` and `qwen3_1p7b_nothink`. They are
  counted separately in the report.

## 2. Order under limited credit

The balance was $176.91 at the start. The dev round cost about $0.052 per item for both judges. Items are split by
family, view and draw only:

| Tier | Items | Content |
|---|---|---|
| 1 | 2,329 | draw 0: M01, I01, and I02 views `evidence_only` (primary), `full`, `members_masked`, `name_only` |
| 2 | 1,257 | draw 0: I02 views `background_removed`, `corrupted`, `conflicting_metadata` |
| 3 | 1,251 | draws 1 and 2 of the repeated episodes |

A tier is judged only if the credit covers all of it for both judges, its adjudication and its retest, leaving about
$10 unspent. A tier that is not judged is reported as `not_judged (credit)`, never as a partial tier. This follows the
plan's rule that draws beyond 0 are dropped first.

**Transport.** Fable runs in batches. Opus runs in batches if its battery batch finishes within 2 h, because that is half
the price; otherwise it runs sync as in G7. Request bodies are identical either way.

## 3. Interpretation battery, before any G9 answer

The G7 battery has mechanism anchors only, so the interpretation rubric had never been checked against answers of known
quality. `ibattery-items` builds 88 anchors from the references, never from a model answer: 8 I01 groups × 5 variants
and 8 I02 dev conditions (`evidence_only`) × 6 variants. Items sha256 `fe6d22c0…`.

| Criterion | Threshold (from `judge_v1.yaml`) |
|---|---|
| Reference answers: I01 `process_correctness` ≥ 1.5; I02 `independent_support` ≥ 1 | ≥ 90% of anchors in each family |
| Corrupted answers score strictly below the reference answer of the same group on the targeted dimension | ≥ 90% pooled |
| Neutral padding: mean score shift | ≤ 0.10 in absolute value |
| Both judges returned a verdict on every anchor | all |

Targeted dimensions:

| Family | Corruption | Dimension |
|---|---|---|
| I01 | another group's annotation | `process_correctness` |
| I01 | no member named | `membership_grounding` |
| I01, I02 | invented specifics | `unsupported_specificity` |
| I02 | every direction reversed; no gene cited | `feature_direction_grounding` |
| I02 | another class | `independent_support` |

The gate reads the adjudicated scores. If it fails, no G9 I01 or I02 answer is judged until the rubric is revised on
anchor or dev items and the battery passes (DR-001). M01 rests on the G7 battery (r4).

A first draft of the anchors was discarded before it was sent: its parser read "t" as a gene, and some I01 reference
answers named members that do not fit the annotation.

**Result (2026-12-14 05:53Z): passed.** Run `$PE/runs/g9-judge-ibattery-20261214`, round `ibattery-r1`, 88/88 valid
verdicts from each judge, one anchor adjudicated, $2.28.

| Mode | Reference answers | Corruptions flagged | Padding shift |
|---|---|---|---|
| Adjudicated (gate) | 100% / 100% | 56/56 | −0.03 |
| Fable only | 100% / 100% | 56/56 | −0.02 |
| Opus only | 100% / 100% | 52/56 | −0.04 |
| Conservative | 100% / 100% | 56/56 | −0.04 |

Opus alone scored the wrong class below the right one in only 4 of 8 I02 conditions, so its `independent_support`
separates right from wrong hypotheses less well than Fable's. Opus batches finished in about 2 min, so the second judge
also runs in batches.

## 4. Retest

10% of each judged tier is judged again by each judge. The retest starts at least 24 h after the first verdicts of the
items it repeats, and the CLI now enforces this. The G7 guard compared UTC dates only, so those retests ran 1–3 h after
the first pass. This is the later-day retest owed from G7.

## 5. Analysis, fixed now

`analysis.judge_report`, per system, family and view, at draw 0:

- Each dimension of the family: the mean on the 0–2 scale with `invalid_output` as 0 (primary), and the mean over judged
  answers only. `unassessable` is left out of both means and its rate is shown.
- 95% intervals from 2,000 cluster-bootstrap draws. Clusters: the I01 group; the I02 knocked-down gene.
- All four verdict modes: adjudicated (primary), Fable only, Opus only, conservative.
- **I02 direction check without a judge:** for each typed claim that links the knocked-down gene to a displayed gene with
  a signed relation, whether the sign matches the displayed direction (a knockdown flips it). It sits beside
  `feature_direction_grounding`, which had low inter-judge agreement in G7 (α 0.36).
- **M01:** claim support counts, supported-claim precision, contradicted and unassessable rates, and joint success
  (T-A07). Two episodes, so counts only, no intervals.
- **Paired differences**, with intervals and no p-values: `qwen3_8b_think` − `qwen3_8b_nothink`, and
  `cellgemma_plus_qwen3_8b` − `cellgemma_plus_qwen3_8b_withheldtool`, on I01 and on I02 `evidence_only`; `full` −
  `evidence_only` and `full` − `name_only` within each system on I02.
- Inter-judge agreement and test–retest per dimension, as in G7. A dimension with α below 0.60 is marked low
  reliability.

Every table is labeled `llm_judged (claude-fable-5-2 + claude-opus-5-5)` and repeats DR-001's limits: Claude models
drafted the mechanism references and judge the answers, and LLM judgment cannot establish a mechanism experimentally.

## 6. Report changes made after tier 1 scores were seen (2026-12-14)

A draft report on tier 1 alone, kept outside the run folder, showed two problems. Both changes are to the report; no
verdict, score or judge request changed.

- **The I02 direction check measures an ambiguity in our prompt.** Section 5 reads "X inhibits GENE" as the gene's
  normal role, so losing X should raise GENE. The prompt never said so, and the models mostly wrote the effect of the
  knockdown instead. Of 615 checkable tier 1 claims, 88 are right under the registered reading and 527 under the other.
  With two directions, one is always the complement of the other, so neither count is an error rate. The registered
  count stays, and the other is shown beside it.
- **Added: claims whose subject is the knockdown itself** ("knockdown of X inhibits GENE"). Only one reading applies to
  them. In tier 1, 101 of 111 (91%) match the displayed direction. The claims come from the few systems that wrote them
  this way (mostly `gemma4_e4b_it` and the two `qwen3_1p7b` configurations), so this is not a rate for all systems.
- **`feature_direction_grounding` is marked not applicable in `name_only`.** That view shows no measured response, so
  there is nothing to cite. The draft printed 0.00, which came from unusable answers and from 46 answers that one judge
  scored 0 and the other called unassessable. The `full` − `name_only` difference on this dimension is dropped too.

- **The reference text is false in the two control views** (found after tier 2, 2026-12-14). Every I02 reference ends with
  "the measured signature in the public inputs is the response to knocking the target down" (`collect.py`). In
  `corrupted` the values are permuted, and in `conflicting_metadata` they belong to another gene, so this is wrong for
  all 825 judged answers of those views (426 and 399). The G7 dev round used the same text. Consequences:
  - In these views `independent_support` says how well a hypothesis fits the target's known process. It does not say
    whether the hypothesis explains the data shown, and it must not be reported as such. The report now says this.
  - `feature_direction_grounding` compares an answer with the displayed values, which the judges did see.
  - The other five views are not affected.
  - The verdicts stay as they are. Judging both views again with a corrected reference would cost about $35 plus a
    retest, more than the credit left.

For a later version of the benchmark: the claim instructions should say which reading a signed relation has, and the
reference of a control view should say what was changed.

## 7. Run record

| Round | Items | Valid verdicts (Fable / Opus) | Adjudicated | Cost |
|---|---|---|---|---|
| `g9-r1-t1` (tier 1, draw 0) | 2,329 | 2,329 / 2,329 | 67 (2.9%) | $88.11 |
| `g9-r1-t2` (tier 2, draw 0) | 1,257 | 1,257 / 1,257 | 5 (0.4%) | $52.73 |

- Fable's first tier 1 process stopped with HTTP 402 after 1,650 items: OpenRouter had not yet released the previous
  batch's hold when the next batch was submitted. It was resumed with smaller batches. Nothing was judged twice.
- Three Opus verdicts failed validation on the first pass and were valid on the second (the standard retry).
- The tier 2 decision was taken at a balance of $86.52. Projected cost of tier 2, its adjudication and both retests: $67.
- Balance after tier 2: $33.80. The two retests are projected at $14. **Tier 3 (1,251 items) is `not_judged (credit)`**:
  with its adjudication and retest it needs about $55.
- The retest runs as Slurm job 33056178 (`$PE/runs/_plans/final_g9/judge/retest.sbatch`), which starts after the cluster
  maintenance (2026-12-15 21:30 EST). It then builds the report twice and compares the two. A dry run on 2026-12-14 was
  refused by the 24 h guard, as intended, and sent no request.
