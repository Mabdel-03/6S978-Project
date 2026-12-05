# A baseline eval for biological input utilization and compositional OOD reasoning

**Purpose.** A fixed, reproducible scorecard for post-training biological reasoning models, designed so
that a number going up means the model reads its biological input better or composes what it reads
better — and not that it got better at guessing, refusing, or picking a favourite token.

**Status.** Specification. The metric definitions, split manifest and gates are final; the baseline
column is measured on the 446-cell matrix in `results/bm/final_eval` plus the per-leaf table in
`results/bm/final_eval/leaves.csv`. Rationale for every design choice is in `docs/FINAL_EVAL.md`
(what failed and how) and `docs/OOD_EVAL_SUITE.md` (how the splits were built and gated).

---

## 1. Why two axes, measured separately

A single end-to-end accuracy cannot distinguish three different failures, and in this suite all three
were present at once:

| failure | what it looks like end to end | what it actually is |
|---|---|---|
| the answer channel | accuracy = the label rate | a near-constant verdict (`accept` on 0.7-1.0 of items, gold ~0.5) |
| perception | accuracy = the label rate | the encoder's signal never reaches the text pathway |
| composition | accuracy = the label rate | facts available, combined wrongly |

They are indistinguishable from the headline number and they have opposite fixes. Worse, they are
ordered: while the answer channel is degenerate, accuracy equals the label rate **whatever the encoder
sees**, so every shuffle and ablation delta is forced to zero by arithmetic and perception is
unmeasurable. Measured on the per-leaf attribution, composition errors were the *rarest* of the three
(<= 0.07 of items everywhere), so an eval that only reports composite accuracy will conclude "cannot
compose" when the evidence says otherwise.

Hence: **Tier 0 gates, then Tier 1 perception, then Tier 2 composition.** A model that fails Tier 0
gets no Tier 1 or Tier 2 score at all — not a low one, none. That is the central discipline of this
eval.

---

## 2. Tier 0 — preconditions (PASS/FAIL per cell, not a score)

| gate | metric | threshold | why |
|---|---|---|---|
| `mapped` | share of answers the scorer maps | >= 0.90 | an unmapped answer scores 0.5, so refusal is otherwise rewarded toward chance |
| `degenerate` | share of mapped answers that are the majority answer, vs the gold share | within 0.10 of gold | a constant answer scores the label rate; this is the check that was missing |
| `leak` | accuracy with the biological input **removed** | within 0.10 of the degenerate baseline | above it means the prompt leaks the answer |
| `contamination` | per-split identity screen (`bm/identity_screen.py`) | PASS | BioReason-Pro was trained on overlapping sources |

**Never compare against 0.5.** Every cell reports what the best degenerate strategy scores on those
exact items, and is read against that. This is not pedantry; it produced three wrong readings during
development:

- gold label rate 0.51 vs a model answering `accept` 0.98 of the time — the 0.5 "at chance" result was
  not evidence of failure to read, it was arithmetic;
- a native model's mismatched-evidence floor was 0.610, not 0.5 (Evolla, B atoms), so its
  stated-evidence gain was five times smaller than it first appeared;
- leaf labels are skewed to P(accept) = 0.395, so a raw per-leaf accuracy of 0.404 read as *below
  chance* when it was exactly the constant-answer score.

---

## 3. Tier 1 — biological input utilization

### 3.1 `U_bio` — does the answer depend on the biological input?

```
U_bio = (wt - shuf) / (probe_ceiling - shuf)
```

on the fixed item set, item-paired, with the paired bootstrap CI of `(wt - shuf)`. **`U_bio` is
reported only when that CI excludes 0**; otherwise the cell reads "no detectable utilization".

- **Floor = shuffled input**, not input-removed. The shuffle keeps length and amino-acid/base
  composition and destroys every property-bearing motif, so it holds prompt shape, token count and
  refusal behaviour constant while removing the signal. Input-*removal* changes the prompt's shape and
  measurably changes refusal rates, which is why it is the leak check in Tier 0 and not the floor here.
- **Ceiling = the probe ceiling on the same items**: a linear probe on the model's own feature space,
  thresholded, with the true rule applied. It is the honest target — it is what the representation
  demonstrably contains.
- `U_bio = 0` means the answer is independent of the input. `U_bio = 1` means the model delivers
  everything a linear probe can extract. `U_bio > 1` means it beats the probe, which is the goal.

### 3.2 `S_text` — can it use evidence at all, when handed it as text?

```
S_text = (probe_facts - mismatched_probe_facts) / (probe_ceiling - mismatched_probe_facts)
```

The same probe outputs, stated in the prompt instead of encoded. This separates "cannot use
probabilistic evidence" from "cannot read its own encoder", which are different repairs. The
mismatched-facts arm is **mandatory and per-model**: for a text-only model it floors at chance, but a
native model still reads its own input, so its floor is its own reading ability and must be measured.

### 3.3 `L_leaf` — per-leaf delivery, for the composite splits

Per-leaf **balanced** accuracy (never raw — leaf labels are skewed), clustered on the composite item,
reported against the constant-answer baseline. Joins the composite items to the `*-leafatoms` sets via
`ood_sample.leaf_keys`. Implemented in `bm/leaf_eval.py`.

This is the highest-powered perception measure available: CI half-widths of 0.005-0.028 against
0.016-0.033 for the composite, on the same items, with no extra inference.

---

## 4. Tier 2 — compositional OOD reasoning

Measured **given** facts, or it is just Tier 1 again.

### 4.1 `C_ood` — premium over interpolation

```
C_ood = accuracy(OOD composite split) - accuracy(flat interpolator, same split)
```

The flat interpolator is a single readout fit across rule combinations; it succeeds in distribution and
must fail out of it. Without it, "OOD" is a word about how the split was drawn rather than a property
of the answer. Reported in two arms:

- **`C_ood | true facts`** — perception removed, so this is composition in isolation. This is the
  reasoning ceiling of the text pathway.
- **`C_ood | native`** — end to end. The gap between the two is what perception costs.

### 4.2 `P_comp` — composition purity

From the per-leaf attribution (`bm/leaf_eval.attribution`), per item: every leaf read correctly but the
composite verdict wrong. This is the only composition-error rate that is not confounded by perception,
because it conditions on the leaves demonstrably being right.

### 4.3 `B_gap` — what post-training cost the reasoner

```
B_gap = accuracy(backbone + true facts) - accuracy(model + true facts)
```

Same facts, same items, the model against its own LLM backbone. It isolates damage to the text pathway
from anything to do with the encoder, and needs no encoder work to measure.

---

## 5. Tier 3 — transfer to a real task

The compositional splits are synthetic questions over real measurements (UniProt annotations,
lentiMPRA activity, ProteinGym assays). That is deliberate — balanced, known ground truth, a computable
ceiling — but it means no single split is itself valuable biology.

**VEP (clinical variant effect) is the external referent** and the only task in the suite with a native
reader plus real agentic harnesses. Report per-variant accuracy for: the model direct, a tool-calling
agent, and a harness delegating to the native child. Baseline: 0.458 direct, 0.629 tool-calling, 0.617
delegating — with both harnesses still 0.07 below the child's own single-variant answers, which is the
interface cost.

A model that improves on Tiers 1-2 and not on Tier 3 has learned the benchmark. That is what Tier 3 is
for.

---

## 6. Split manifest

Chosen by measurable range, not by difficulty. `range/CI` is (probe ceiling - degenerate baseline)
divided by the n=300 bootstrap CI half-width: it is how many confidence intervals of headroom the split
actually has.

### Headline (8)

| role | split | terms | ceiling | range/CI | input |
|---|---|---|---|---|---|
| read | `rulecomp-atoms` | 1 | 0.827 | **6.1x** | protein |
| read | `mutcomp-singles` | 1 | 0.693 | 3.6x | protein |
| read | `regcomp-atoms` | 1 | 0.677 | 3.3x | DNA |
| compose-id | `rulecomp-flat-id` | 2 | 0.737 | 4.4x | protein |
| compose-id | `mutcomp-k2` | 2 | 0.713 | 4.0x | protein |
| compose-ood | `rulecomp-relational` | 2 | 0.767 | **5.0x** | protein |
| compose-ood | `regcomp-pairs-ood` | 2 | 0.757 | **4.8x** | DNA |
| transfer | VEP | - | - | - | DNA |

### Diagnostics — reported, never headline (4)

| split | terms | range/CI | why demoted |
|---|---|---|---|
| `rulecomp-flat-ood` | 2 | 3.3x | XOR; the one split where stated-evidence gains vanish for every system |
| `regcomp-triads` | 3 | 2.4x | depth-3 range too small to resolve |
| `rulecomp-nested` | 3 | 1.9x | as above |
| `mutcomp-deep` | 3 | **1.4x** | entire range is 0.073 against a CI half-width of ~0.05 |

**Depth is the wrong axis to scale.** The ceiling is roughly multiplicative in per-term accuracy while
the degenerate baseline stays at 0.5, so headroom shrinks faster than noise. It also buys refusals:
across all model x split cells the *leaf* mapping rate is flat with depth (0.742 at 2 terms, 0.759 at
3) while the *composite* rate falls (0.684 -> 0.562), and 24 of 58 cells have composite unmapped above
0.5 — meaning the majority of those scores are the 0.5 default, not reasoning. Add terms only after
raising per-term accuracy.

### Support sets (not scored as headline)

`rulecomp-leafatoms`, `regcomp-leafatoms` — the per-leaf join sets, and the child calls of a
decomposing harness. `rulecomp-train-*`, `regcomp-train-*`, `mutcomp-train-*` — for any training
intervention, so the eval splits stay untouched.

### Answer format

Every binary split is scored in **two formats**, and the pair is reported:

- `*` — native `accept`/`reject`;
- `*-codes` — the same single entity, same criterion, same binary decision, with two opaque per-item
  answer codes and an explicit "write X if it holds, Y if it does not" mapping.

The coded form changes only the answer vocabulary, which dissociates a token-level prior on the string
`accept` (opaque codes remove it) from a semantic yes-bias (the codes preserve it, since the mapping is
stated). A two-candidate `*-pick` form also exists but confounds the two, because it changes the task
structure as well; it is additionally impossible for single-input models (`evolla_ood.py` raises on any
task with more than one protein). Balance is enforced on the **gold code's position**, so naming a
fixed position scores 0.5, and on the gold label rate, so a fixed semantic answer also scores 0.5.

---

## 7. Arm manifest

Per model, on the 8 headline splits:

| # | arm | measures |
|---|---|---|
| 1 | native, intact input (`wt`) | end to end |
| 2 | native, shuffled input | the `U_bio` floor |
| 3 | native, input removed | Tier 0 leak check |
| 4 | native + mismatched probe facts | the per-model stated-evidence floor **(mandatory)** |
| 5 | native + probe facts | `S_text` numerator |
| 6 | native + true facts | composition given perfect perception |
| 7 | backbone + true facts | `B_gap` |
| 8 | decomposing harness (child = the model) | whether an explicit interface helps |

References, computed not run: oracle (true rule over curated values), probe ceiling (true rule over
probe outputs), flat interpolator.

Cost, from measured runs: one checkpoint over the 8 headline splits is ~20-25 min per condition on a
single H100, so arms 1-3 are ~1-1.5 h and arms 4-6 another ~1.5 h (they reuse the prompt artifacts in
`R/bm/final_eval/prompts`). Arm 7 is shared across every model with the same backbone, and the
`*-leafatoms` sets (1,996 and 1,555 items) add ~1 h once per checkpoint. Budget **~4-6 H100-hours per
checkpoint** for the full scorecard, and ~30 min for a Tier 0 + `U_bio` smoke read on
`rulecomp-atoms` alone, which is the cheapest useful signal during a training sweep.

---

## 8. The scorecard

One table per model. Baseline column is what the released checkpoints achieve today.

| axis | metric | split | best measured today | by |
|---|---|---|---|---|
| T0 | all gates pass | any | **0 of 5 models** | — |
| T1 | `U_bio` | `rulecomp-atoms` | **0.29** [+0.037,+0.140] | Evolla-10B |
| T1 | `U_bio` | `rulecomp-flat-id` | **~0.01**, CI includes 0 | Evolla-10B |
| T1 | `U_bio` | `regcomp-atoms` | **~0.00**, CI includes 0 | all DNA models |
| T1 | `L_leaf` − const | `rulecomp-nested` | **+0.075** (0.605 vs 0.530) | Evolla-10B |
| T1 | `S_text` significant cells | all 12 | **11 of 32** | — |
| T2 | `C_ood \| true facts` | `regcomp-pairs-ood` | **+0.235** (0.743 vs 0.508) | Qwen3-32B |
| T2 | `C_ood \| native` | `regcomp-pairs-ood` | **~0.00** | all |
| T2 | `P_comp` | composites | **<= 0.07** | all |
| T2 | `B_gap` | composites | **0.26-0.41** (a deficit) | — |
| T3 | VEP per-variant | VEP | **0.629** tool-calling | — |

**Read this scorecard as follows.** No released model passes Tier 0, so every Tier 1 and Tier 2 cell
below is formally uninterpretable for those checkpoints and is reported as the best available estimate,
not as a result. The one robust signal is that **biological input utilization is ~0 across the field
except Evolla on single-fact protein questions (0.29), and even Evolla falls to ~0.01 once the question
composes two facts.** Composition is not the constraint: given true facts the text pathway reaches
+0.235 over interpolation out of distribution, and composition-only errors never exceed 0.07.

**The hill to climb, in order:** (1) pass Tier 0 — it gates everything; (2) raise `U_bio` on
`rulecomp-atoms` above 0.29, the field's best; (3) hold `U_bio` up as terms are added, where even the
best model currently collapses to 0.01; (4) close `B_gap`; (5) show it on VEP.

### Tier 0 needs a training intervention, not a prompt

Measured, and pre-registered before the runs: changing the answer format does **not** pass Tier 0.

- **Two-candidate forced choice** cures the degenerate verdict — constant `accept` (0.83-0.98) becomes
  a mild second-candidate lean (position share 0.31-0.42, never above 0.70) — and buys no accuracy:
  paired deltas +0.002 to +0.077, every CI including 0, on 300 items held identical.
- **Opaque answer codes** remove the literal `accept` token and the bias largely survives: models pick
  the "holds" code on 0.58-0.84 of mapped items against a ~0.50 gold. For Evolla it is unchanged
  (0.72 -> 0.78). The BioReason-Pro checkpoints do fall (RL 1.00 -> 0.82, SFT 0.88 -> 0.63), so part of
  RL's extreme collapse is a prior on the string itself, but the semantic residual is large in every
  model and no accuracy delta excludes 0.

So the collapse is a **semantic yes-bias in the weights**, not a token artifact or a prompt-format
artifact, and Tier 0 is the one gate that prompt engineering cannot open. Calibration on balanced
binary labels is the intervention it implies; the cheapest version is a short SFT pass on
`rulecomp-train-*` / `regcomp-train-*`, with Tier 0 re-measured on the eval splits afterwards.

Two cautions for anyone running the format arms. Score them with **probe** facts, not true facts:
probabilistic evidence re-collapses even the SFT checkpoint (accept 0.52 -> 0.80 on B nested), and
probabilistic is what a real encoder emits, so the true-facts arm overstates how recoverable the bias
is. And check the mapping rate per format before reading an accuracy: Evolla answers the coded format
at only 0.25-0.61 mapped, far under the Tier 0 precondition, so its coded cells are INCONCLUSIVE rather
than low — a format a model cannot emit measures nothing about its reasoning.

---

## 9. Anti-gaming

Each of these closes a way to raise the headline without improving the capability.

| exploit | closed by |
|---|---|
| refuse the hard items (unmapped scores 0.5) | Tier 0 `mapped >= 0.90`; accuracy always reported with its mapping rate |
| answer a constant verdict | Tier 0 degenerate check; balanced labels; both answer formats |
| name a fixed answer position | gold-position balance enforced at exactly 0.5 by construction |
| exploit text covariates | Tier 0 leak check; per-split shortcut audits; the input-removed arm must sit at the degenerate baseline |
| memorise training biology | eval units share no InterPro signature with any training unit; identity screen per split |
| beat the probe in distribution only | `C_ood` requires the margin over a flat interpolator on held-out combinations |
| improve the text pathway only | `U_bio` floors on the shuffled input, so text-only gains do not move it |
| overfit the benchmark | Tier 3 transfer to VEP |

Frozen so that scores remain comparable: the 300-item sample per split
(`results/bm/ood_suite/sample.json`), the probe definitions and features, the scoring contract
(`bm/bm_scoring.py`, frozen by `tests/test_bm_scoring_contract.py`), the unmapped = 0.5 convention, and
the reference implementations. Adding a split is additive (`ood_sample.add_pick_splits` is the pattern);
re-drawing the sample invalidates every published cell and must not be done to add one.

---

## 10. What this does not measure

Stated so nobody reads more into a score than it carries.

- **Open-ended discovery.** Every item has one gold answer. "Valuable new insight" here means
  composing in-distribution observations into a held-out conclusion, not generating a novel hypothesis.
  A discovery eval needs a different instrument, and probably expert adjudication.
- **Wet-lab validity.** Ground truth is database annotation and assay quartiles, so it inherits their
  errors and their biases toward well-studied proteins and sequences.
- **Modalities not covered.** Single-cell, structure and pathway-level reasoning are absent. The
  coupling/epistasis family was built and gated **NO-GO**: only 17 of 189 domains carried any residue
  pair at >= 12 A, so the data could not support the question (`results/bm/coup/v1/summary.md`).
- **Calibration and abstention** beyond the Tier 0 mapping rate.
- **Multi-step agentic work** beyond the VEP harness.

---

## 11. Running it

```bash
R=/orcd/data/lhtsai/001/mabdel03/6S978
# 0. validate any new or rebuilt split, before any GPU time
PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.ood_validate
# 1. arms 1-3 (native, shuffled, input-removed)
sbatch --export=ALL,MT=<ckpt>,DATASETS="<headline splits>" slurm/bm/ood_brp.sbatch
# 2. arms 4-6, reusing the facts prompts
sbatch --export=ALL,MT=<ckpt>,EXTRA="--facts_arm facts_probe_mismatch" slurm/bm/ood_brp.sbatch
# 3. per-leaf perception and attribution (no GPU)
PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.leaf_eval
# 4. the matrix and the scorecard
PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.final_eval
# 5. the gate
PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.gate   # 0 GO, 2 NO-GO, 3 INCONCLUSIVE
```

Verify before trusting a number: `cells.csv` reports `incomplete: 0`; the scoring-contract tests pass
unmodified; the input-removed arm sits at the degenerate baseline; and every reported accuracy carries
its mapping rate and its degenerate baseline beside it.
