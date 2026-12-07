# Final eval: does a biological reasoning model read its input, and reason with what it reads?

Status: converged; every arm run 2026-11-30. Results: `results/bm/final_eval/summary.md`
(`python -m dnaharness.bm.final_eval`).
This document fixes the benchmark set, the systems, the metrics and the protocol for adding a system. It is the
starting point for model and harness work that aims to raise performance and biological-input use.

Builds on: `docs/OOD_EVAL_SUITE.md` (benchmark construction, gate v7), `docs/BM_GATE.md` (pre-registered
thresholds), `results/bm/ood_suite/compare/` (native models), the VEP study in `docs/STATUS.md` (Stages 4–6 and the
recursion study). Supersedes nothing; it selects from them and adds the arms that make failures diagnosable.

## 1. The question, split into four measurable parts

A biological reasoning model takes a biological input (a protein, a DNA element, a variant) plus text, and answers a
question that needs both. "Reasoning ability" is not one number. The eval asks four questions, in order, because
each one has to pass before the next is even measurable:

0. **Answering.** Does the model's verdict depend on the question at all, or does it emit the same answer
   regardless? Measured as the share of answers that are `accept`, against the gold share. This question was added
   *because the measurement demanded it*: every released model fails it (§5.1), and a model that always answers
   `accept` scores the label rate — about 0.5 — no matter what its encoder sees.
1. **Reading.** Does the model extract a fact from the biological input that the text does not contain?
   Measured on single-fact items over held-out proteins and elements, with the sequence shuffled and removed.
2. **Composing.** Given facts it can read, does it combine them correctly — the way training combined them
   (in distribution), and in combinations no training split contains (out of distribution)?
3. **Diagnosis.** When it fails, is the failure in answering, reading, reasoning, or the interface between them?
   Measured by giving a text root the facts directly (true, or as an encoder probe predicts them) and by running
   the same model inside a decomposing harness.

Accuracy alone answers none of these, and on this suite it actively misleads: a model at chance on a composite item
may be unable to read, unable to compose, or simply answering `accept` to everything — and in the measured case it
is the third. The arms in §3 separate the cases.

## 2. Benchmarks

All benchmarks come from the OOD compositional suite (`docs/OOD_EVAL_SUITE.md`), on its fixed 300-item sample
(`results/bm/ood_suite/sample.json`): every system answers the same items, each in the `wt`, shuffled and
input-removed conditions. Chance is 0.5 everywhere by construction; text-only Qwen3-32B with the input removed scores
0.493–0.505, and every shortcut probe is ≤ 0.535.

| Benchmark | Input | One item asks | Held out | Role | Gate v7 |
|---|---|---|---|---|---|
| **B atoms** | protein | one location or sequence feature of one protein | protein family | read | GO |
| **M singles** | protein variants | which of two single substitutions is fitter | protein (< 30% identity) | read | GO |
| **R atoms** | regulatory DNA | is an element's activity high in one cell type | element (no shared 40-mer) | read | GO |
| **B flat-id** | protein | a 2-term rule (and / or / xor) over two properties | protein family | compose, in distribution | GO |
| **M k2** | protein variants | which of two double mutants is fitter | protein | compose, in distribution | GO |
| **B relational** | 2 proteins | a rule over one property of each of two proteins | the two-protein form | compose, out of distribution | GO |
| **R pairs-ood** | 2 elements | a rule over two elements in a held-out cell-type pair | cell-type pair | compose, out of distribution | GO |
| B flat-ood | protein | 2-term rules over held-out (location, feature) pairs | property pair | diagnostic: read `xor` only | NO-GO (premium) |
| B nested | protein | depth-2 rules | depth | diagnostic: depth | NO-GO (ceiling) |
| M deep | protein variants | 3–8-substitution variants | number of substitutions | diagnostic: extrapolation in k | NO-GO (probe) |
| R pairs-id | 2 elements | as pairs-ood, trained cell-type pairs | — | diagnostic | NO-GO (ceiling) |
| R triads | 3 elements | depth-2 rules over three elements | depth | diagnostic: depth | NO-GO (ceiling) |

The seven GO benchmarks are the headline. The five diagnostics failed the gate as whole splits but each keeps one
clean axis: `xor` on flat-ood is the one operator an interpolator cannot fake out of distribution (flat MLP 0.496
against a probe ceiling of 0.597); M deep is the extrapolation curve (composing the true single effects answers
75–89% at every k, while a probe reading the whole variant falls to chance by k = 6).

**Positive control: VEP (DNA variant effect).** ClinVar indels and BRCA1 saturation genome editing
(`docs/STATUS.md`, Stages 4–6). It is not compositional, but it is the one task in the repo where a native model
demonstrably reads its biological input (native SFT 0.87–0.89 balanced accuracy on indels, chance with the variant
reverted), and where real agentic harnesses (coding REPL with an Evo2 score tool, RLM with a native child) were run
on the same items. It calibrates what "reading" and "a harness that uses the reader" look like (§5.3).

## 3. Systems

### 3.1 Native biological reasoning models (one call, the model's own encoder)

| Model (checkpoints) | Encoder → LLM | Benchmarks |
|---|---|---|
| BioReason-Pro 4B (SFT, RL) | ESM3 → Qwen3-4B | protein |
| BioReason-Pro 2 9B (SFT, RL) | ESM3 → Qwen3.5-9B | protein |
| Evolla-10B (base, DPO) | SaProt → Llama-3-8B | single-protein B |
| bio-posttrain Qwen3-1.7B (CPT, DNA SFT, DNA RL; Evo2 as trained and official) | Evo2-1B → Qwen3-1.7B | DNA |
| ChatNT | NT-v2 → Vicuna-7B | R single-element |
| Controls: Qwen3-4B / Qwen3-1.7B text only (each native model's base); Qwen3-32B with raw sequences as text | — | all |

### 3.2 Harness and reference arms

| Arm | What the system is | What it isolates |
|---|---|---|
| `direct` | the native model, one call | end-to-end ability |
| `decompose(child = M)` | a recursive harness: the criterion's exact tree, one child call to M per leaf fact, combined in code. Leaf verdicts read the way a root reads a reply (prose verdicts accepted); an unreadable leaf scores 0.5 | composition removed from M: what M's reading alone buys. `decompose − direct` = M's composition loss |
| `R + true facts` | a text root R given the true leaf facts in the prompt (`bm.facts_arms`) | R's reasoning ceiling with perception removed |
| `R + probe facts` | R given the leaf facts as the encoder probe predicts them from the input: P(true) per statement, predicted single-substitution effects on M. A tool already called on each handle | what reasoning over the input's *currently readable* signal buys; the target for a native model that used its input |
| `R + mismatched probe facts` | the same values taken from other units | control: must be chance, or R is not reading the facts |
| VEP agentic harnesses | `coding_repl`, `coding_repl_fm` (Evo2 score tool), `rlm`, `rlm_fm`, `rlm_vep_child` (native VEP model as child) | real tool use and delegation, on the positive control |
| References | oracle (true rule over true facts; additive rule on M), probe ceiling (true rule over thresholded probe facts, same items), flat interpolator (an MLP on encoder features + rule encoding, trained on the training splits; gate metrics, full split) | the bounds every system sits between |
| verdict bias | share of mapped answers that are `accept`, against the gold share | whether a system evaluates the criterion at all, or emits a near-constant verdict (§5.1) |

Roots R: Qwen3-32B (a strong general reasoner), Qwen3-4B (BioReason-Pro's LLM), Qwen3-1.7B (bio-posttrain's LLM).
Running each native model's own backbone as a root is what makes the diagnosis specific: "BioReason-Pro's LLM can
compose these facts when handed them; the model cannot when it must read them".

## 4. Metrics

Every accuracy scores an unmapped answer 0.5 (its expected value as a coin flip), so systems with different format
compliance compare on one scale; the mapped rate is reported beside it. 95% CIs are item bootstraps.

| Metric | Definition | Reads as |
|---|---|---|
| accuracy | per benchmark, on `wt` | — |
| input use | `wt − shuffled`, `wt − removed`, item-paired (native systems) | does the answer depend on the sequence's content? |
| reading gap | probe ceiling − native, on the read benchmarks | signal the encoder carries that the model does not deliver |
| composition loss | `decompose(child = M) − direct(M)` | what M loses by answering composites in one call instead of fact by fact |
| reasoning loss | probe ceiling − `R + probe facts` | what root R loses composing uncertain facts, relative to thresholding each and applying the rule |
| utilization gap | `backbone + probe facts` − `direct(M)` | the headroom a native model leaves by not using its input, measured against its own LLM |
| OOD premium | `R + probe facts` − flat interpolator, on compose-ood | does reasoning beat interpolation where combinations are new? |

**Read `verdict bias` before any of the others.** `input use` and `reading gap` are only interpretable once a
system's verdicts vary with the question: a constant answer is invariant to the input by construction, so it scores
a zero shuffle delta and a full reading gap whether or not the encoder is being read. On every released model
measured here that precondition currently fails (§5.1), which is why the facts arms, not the end-to-end cells,
carry the conclusions.

## 5. Results (2026-11-30)

Full matrix: `results/bm/final_eval/summary.md`; per-cell CSVs beside it. Every number below is on the 300-item
sample, unmapped = 0.5.

### 5.1 No released native model clears its own benchmark's probe ceiling, on any of the seven

| Benchmark | Best native model | Probe ceiling | Gap |
|---|---|---|---|
| B atoms | Evolla-10B 0.610 | 0.827 | −0.217 |
| M singles | BioReason-Pro 2 SFT 0.527 | 0.693 | −0.166 |
| R atoms | ChatNT 0.493 | 0.677 | −0.184 |
| B flat-id | Evolla-10B 0.523 | 0.737 | −0.214 |
| M k2 | BioReason-Pro SFT 0.503 | 0.713 | −0.210 |
| B relational | BioReason-Pro 2 RL 0.533 | 0.767 | −0.234 |
| R pairs-ood | bio-posttrain DNA SFT 0.503 | 0.757 | −0.254 |

Only Evolla's reading effect replicates: B atoms 0.610 with a shuffle cost of +0.09. Every other native cell is
within 0.04 of chance, and no shuffle or input-removal effect is significant.

**But "at chance" here does not mean guessing, and that reframes everything below.** On the binary benchmarks every
native model emits a near-constant verdict:

| System | B atoms | B flat-id | B relational | B nested | R atoms | R pairs-ood | R triads |
|---|---|---|---|---|---|---|---|
| BioReason-Pro RL (4B) | 1.00 | 0.98 | 1.00 | 0.99 | – | – | – |
| BioReason-Pro SFT (4B) | 0.88 | 0.91 | 0.89 | 0.91 | – | – | – |
| BioReason-Pro 2 RL (9B) | 0.77 | 0.83 | 0.88 | 0.92 | – | – | – |
| Evolla-10B | 0.72 | 0.78 | – | 0.90 | – | – | – |
| bio-posttrain DNA RL (official Evo2) | – | – | – | – | 1.00 | 1.00 | 1.00 |
| ChatNT | – | – | – | – | 0.91 | – | – |
| gold share | 0.50 | 0.51 | 0.49 | 0.49 | 0.48 | 0.48 | 0.55 |

(Share of mapped answers that are `accept`; full table in `summary.md`.) A model that always answers `accept`
scores exactly the gold accept rate — about 0.5 — **whatever its encoder sees**. So these 0.5s are not evidence
that the model cannot read its input; they are evidence that its answer distribution has collapsed, which makes
reading unmeasurable end to end and forces every shuffle and input-removal delta to 0. The text roots given the
same criteria track the gold rate within 0.03, so this is not a property of the benchmarks.

This is the first thing to fix in any deep dive: until a model's verdicts vary, no end-to-end number can move, and
no claim about input utilization can be made from one. The arms below measure around the collapse.

### 5.2 The LLM backbones compose these tasks almost perfectly when handed the facts

| Root | B atoms | B flat-id | B relational | B nested | M k2 | M deep | R atoms | R pairs-ood | R triads |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-32B + true facts | 1.000 | 1.000 | 0.997 | 0.990 | 0.950 | 0.840 | 1.000 | 1.000 | 1.000 |
| Qwen3-4B + true facts | 1.000 | 0.963 | 1.000 | 0.963 | 0.950 | 0.840 | 1.000 | 1.000 | 1.000 |
| Qwen3-1.7B + true facts | 1.000 | 0.927 | 0.927 | 0.847 | 0.940 | 0.807 | 0.997 | 0.990 | 0.967 |
| oracle | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 0.840 | 1.000 | 1.000 | 1.000 |

Qwen3-32B and Qwen3-4B hit the additive oracle exactly on M deep (0.840 against 0.840) — on 3–8-substitution
variants of held-out proteins, where no model reads the input at all. **Composition is not the bottleneck at any
scale down to 1.7B.** The depth-2 and 8-term items need the reasoning budget: at 4k thinking tokens 20–50% of the
probe-facts answers were cut off mid-thought, so the budget is 12k (`facts_arms.py`).

### 5.3 Reasoning over the input's *readable* signal reaches the ceiling and beats interpolation OOD

| System | B atoms | B flat-id | B relational | M k2 | R atoms | R pairs-ood |
|---|---|---|---|---|---|---|
| Qwen3-32B + probe facts | 0.807 | 0.663 | 0.737 | 0.710 | 0.662 | 0.743 |
| Qwen3-1.7B + probe facts | 0.807 | 0.605 | 0.655 | 0.713 | 0.647 | 0.735 |
| probe ceiling (same items) | 0.827 | 0.737 | 0.767 | 0.713 | 0.677 | 0.757 |
| flat interpolator (full split) | 0.781 | 0.667 | 0.500 | – | 0.661 | 0.508 |
| Qwen3-32B + mismatched probe facts | 0.477 | 0.497 | 0.513 | 0.530 | 0.517 | 0.487 |
| Qwen3-1.7B + mismatched probe facts | 0.480 | 0.477 | 0.533 | 0.527 | 0.460 | 0.510 |

All three text roots are at chance on all twelve benchmarks with mismatched facts (0.46–0.53), so their
probe-facts scores come from reading the stated values, not from the criterion's shape or a prior over the handles.

**The mismatch arm can floor differently for a native model, and that matters.** A text root cannot see the
sequence, so mismatched facts leave it at chance. A native model still reads its own input, so its floor is its own
reading ability — which is only above chance if it actually reads, and that has to be measured per model rather
than assumed. Evolla is the case in point: B atoms 0.610 end to end, 0.610 with *mismatched* facts, 0.670 with probe
facts, 0.803 with true facts. Its probe-facts score is therefore only +0.06 over its own floor — it uses
categorical `TRUE` / `FALSE` facts but largely ignores probabilistic ones — and reading it as "reasoning over the
probe's output" would be wrong. For native models, compare `+ probe facts` against `+ mismatched facts`, never
against chance.

**The control is now run for every native model, and Evolla is the only one with a floor above chance.** Its
mismatch arm clears what a constant verdict scores on three of its four splits (B atoms 0.610 [0.565, 0.657],
flat-id 0.543 [0.503, 0.583], flat-ood 0.562 [0.520, 0.603]). Every BioReason-Pro checkpoint and the
bio-posttrain DNA model sit at chance on all of theirs (0.457–0.530, every interval covering 0.50) — the one
exception is BioReason-Pro SFT on B flat-ood, 0.572 [0.518, 0.623], which is the XOR split already held out of the
headline as NO-GO. **So Evolla is the only model in the suite whose encoder measurably contributes to its
answers**, and for the other four 0.5 happens to be the right reference after all — but only because the control
says so, not by assumption.

Against that floor, the gain from stated probabilistic facts is significant in just 11 of 32 model x split cells
(paired item bootstrap, same 300 items in both arms), and it clusters on the single-fact splits and on family M's
`pick` format:

| Model | significant gains (probe − mismatch, 95% CI excludes 0) |
|---|---|
| BioReason-Pro SFT (4B) | B atoms +0.280, B flat-id +0.083, M singles +0.072 |
| BioReason-Pro RL (4B) | B atoms +0.135, M k2 +0.132, M singles +0.103 |
| bio-posttrain DNA RL | R atoms +0.133, R pairs-id +0.060 |
| BioReason-Pro 2 RL (9B) | M k2 +0.087 only |
| Evolla-10B | B atoms +0.060 only |

Everything else — including every depth-2 split and every OOD composite — is indistinguishable from the mismatch
floor. Evolla's profile is the mirror image of BioReason-Pro SFT's: the best encoder use in the suite and the
smallest gain from stated facts (+0.060), against SFT's zero encoder contribution and the largest gain (+0.280).
They fail the composites identically.

**The accept bias under probabilistic facts is content-independent, which says what causes it.** Mismatched
probabilities produce almost the same verdict bias as correct ones — BioReason-Pro SFT 0.44 / 0.72 / 0.73 / 0.77
against its probe arm's 0.57 / 0.77 / 0.78 / 0.80, RL 0.79 / 0.95 / 0.97 / 0.97 against 0.84 / 0.96 / 0.95 / 0.99.
The native models are therefore not responding to what the numbers say; the probabilistic *framing* alone moves
them toward `accept`. The text roots behave the opposite way and shift toward `reject` on mismatched facts
(Qwen3-32B 0.21 accept on B atoms, Qwen3-1.7B 0.14), which is what content-sensitivity looks like. **For the deep
dive this separates deficit (0) from deficit (1) cleanly**: the verdict prior is triggered by evidence format, not
by evidence content, so it is addressable without touching the encoder.

A root given per-statement probabilities lands within 0.02–0.10 of the ceiling that thresholds the same
probabilities and applies the rule, and on M k2 it *equals* it. Out of distribution the margin over interpolation
is large (R pairs-ood 0.743 vs 0.508; B relational 0.737 vs 0.500), which is the suite's own OOD claim reproduced
by a reasoner rather than a probe. Mismatched facts fall to chance, so the roots read the facts rather than
pattern-matching the criterion.

### 5.4 Bio post-training cost the backbone its reasoning

Handing the *native* model the same facts its backbone got (its encoder still reads the sequence):

| System | B atoms | B flat-id | B relational | B nested | M k2 | M deep |
|---|---|---|---|---|---|---|
| BioReason-Pro RL + true facts | 0.868 | 0.702 | 0.693 | 0.555 | 0.748 | 0.702 |
| Qwen3-4B (its backbone) + true facts | 1.000 | 0.963 | 1.000 | 0.963 | 0.950 | 0.840 |
| Evolla-10B + true facts | 0.803 | 0.682 | – | 0.497 | – | – |

| System | R atoms | R pairs-ood | R pairs-id | R triads |
|---|---|---|---|---|
| bio-posttrain DNA RL + true facts | 0.983 | 0.607 | 0.643 | 0.607 |
| Qwen3-1.7B (its backbone) + true facts | 0.997 | 0.990 | 0.987 | 0.967 |

**Which post-training stage caused it: RL, not SFT.** Given true facts, BioReason-Pro *SFT* tracks the gold accept
rate within 0.04 on every binary split (0.54 / 0.53 / 0.51 / 0.50 on atoms / flat-id / flat-ood / relational, gold
~0.50), while *RL* drifts upward with criterion complexity (0.63 / 0.68 / 0.66 / 0.75, and 0.84 on depth-2). Both
are collapsed end to end (SFT 0.88–0.91 accept, RL 0.98–1.00), so SFT's collapse is prompt-recoverable and RL's is
only partly. Accuracy follows: SFT 0.905 / 0.730 / 0.715 on B atoms / flat-id / flat-ood against RL's 0.868 /
0.702 / 0.717. The exception is family M, whose two-choice `pick` format RL improves (singles 0.838 vs 0.700, deep
0.702 vs 0.640) — so RL helped the format it was optimized on and cost calibration on the binary one. **For the
deep dive this localizes deficit (0) to the RL stage on binary verdicts.**

**Recoverability is graded by stage and by scale — and the 9B RL checkpoint is not recoverable at all.** The same
true-facts arm run on BioReason-Pro **2 RL (9B)** does not move it off chance on a single family-B split: 0.513 /
0.513 / 0.535 / 0.503 on atoms / flat-id / relational / nested, against probe ceilings of 0.827 / 0.737 / 0.767 /
0.603, with accept shares of 0.79 / 0.76 / 0.84 / 0.95 (gold 0.39 / 0.42 / 0.51 / 0.53). Across the three
checkpoints the collapse is therefore fully prompt-recoverable (SFT 4B, accept 0.50–0.54), partly recoverable
(RL 4B, 0.63–0.84) and not recoverable (RL 9B, 0.76–0.95) — and accuracy with perfect facts follows exactly.

**Probabilistic facts re-collapse even the SFT model. This is the lever that matters.** Swapping categorical
TRUE/FALSE for the calibrated probabilities a probe actually emits takes BioReason-Pro SFT's accept share from
0.54 / 0.53 / 0.50 / 0.52 back up to 0.57 / 0.77 / 0.78 / 0.80, and RL's from 0.63–0.84 up to 0.84 / 0.96 / 0.95 /
0.99. Accuracy drops with it (SFT 0.905 → 0.737 on atoms, 0.730 → 0.585 on flat-id). What triggers the accept bias
is therefore *uncertainty in the evidence*, not criterion depth alone — and because a real encoder's read is
probabilistic, the true-facts arm **overstates** how recoverable the collapse is in the deployed model. A fix only
counts if it holds under probabilistic evidence.

**BioReason-Pro 2's insensitivity is the verdict format, not an inability to read stated facts.** On family M's
two-choice `pick` format the same 9B checkpoint goes 0.500 → 0.805 (singles) and 0.495 → 0.727 (k2) when handed
true facts, matching the 4B checkpoints:

| System | M singles | M k2 | M deep |
|---|---|---|---|
| BioReason-Pro SFT (4B) — direct / + true / + probe | 0.497 / 0.700 / 0.595 | 0.503 / 0.713 / 0.558 | 0.522 / 0.640 / 0.527 |
| BioReason-Pro RL (4B) — direct / + true / + probe | 0.477 / 0.838 / 0.583 | 0.458 / 0.748 / 0.610 | 0.540 / 0.702 / 0.517 |
| BioReason-Pro 2 RL (9B) — direct / + true / + probe | 0.500 / 0.805 / 0.595 | 0.495 / 0.727 / 0.588 | 0.502 / 0.643 / 0.522 |
| reference | – | probe ceiling 0.713 | additive oracle 0.840 |

So it reads stated facts; the accept/reject head is what ignores them. Its mapped rate on the facts arms is also
the lowest of the three (0.69–0.80 against 0.93–0.97), so a quarter of its answers are not parseable verdicts at
all. **Any fix aimed at deficit (0) should be tested on both answer formats**, since the binary one is where every
checkpoint is worst and the `pick` one is where facts already get through.

Both native models lose 0.26–0.41 against their own LLM on composite items with *perfect* facts in the prompt.
bio-posttrain DNA RL is the sharpest case: 0.983 on single facts, 0.607 on a two-element rule its backbone answers
at 0.990 — and its verdict bias tells you why, because it is calibrated on single facts (says `accept` 0.50, gold
0.49) and collapses on the composites (0.87 and 0.93). BioReason-Pro RL shows the same gradient with true facts:
0.63 → 0.68 → 0.75 → 0.84 accept as the criterion goes from one term to depth 2. **The composite failure is the
verdict collapse returning as the criterion gains terms, not a loss of logical capability**: these are the same
items its backbone answers at 0.96–1.00. This deficit is in the text pathway, so it is measurable and fixable
without touching the encoder.

### 5.5 Harnesses do not rescue the models

The decomposing harness — one child call per leaf fact, combined in code — moves nothing: every cell is 0.43–0.61,
because each leaf is an `atoms` item the child cannot read. Its two bold cells (Evolla on B relational 0.598,
Evolla DPO on B nested 0.607) ride Evolla's single-fact reading. On the VEP positive control, where a native model
*does* read DNA, the picture is different and already measured (`docs/STATUS.md`): a tool-calling agent goes from
0.458 to 0.629 per variant, and delegating to the native child reaches 0.617 — but both stay 0.07 below that
child's own single-variant answers, and recursion adds nothing over the coding arm.

### 5.6 What this licenses for the deep dive

Four deficits are now separately measurable. The order matters: each one makes the next measurable.

0. **Collapsed verdicts** (69–100% `accept`, gold ~50%). Cheapest to fix and blocking: while a model answers yes
   to everything, its accuracy equals the label rate and no input-use metric can move. Target: the verdict-bias
   table. Likely causes to check first — the answer format the model was post-trained on, and label skew in its
   post-training data. How much is prompt-driven rather than baked into the weights varies by checkpoint:
   categorical `+ true facts` fully recalibrates BioReason-Pro SFT (accept 0.50–0.54), halves RL's bias
   (1.00 → 0.63 on B atoms) and does nothing for BioReason-Pro 2 RL 9B (0.76–0.95). Test any fix with **probe**
   facts, not true facts: probabilistic evidence re-collapses even the SFT checkpoint (0.52 → 0.80 accept on
   B nested), and probabilistic is what a real encoder gives you. The mismatch arms show the trigger is the
   probabilistic *framing* rather than the values — mismatched numbers give almost the same accept rate as correct
   ones — so this is fixable in the text pathway alone. Test it on both answer formats too — the 9B
   checkpoint that is immovable on binary verdicts gains +0.31 from the same facts on family M's `pick` format.
1. **Reading** (0.17–0.25 per benchmark, every model, both modalities). The encoder carries the fact — a linear
   probe on the model's own features proves it — and the model does not deliver it. Target: `atoms` / `singles`
   accuracy against the probe ceiling, with the shuffle control. Only measurable once (0) is fixed. The mismatch
   arms give the starting point per model: Evolla already reads (floor 0.610 on B atoms, the only model above
   chance), so for it this deficit is partly closed; for the four BioReason-Pro / bio-posttrain checkpoints the
   encoder contributes nothing measurable and the whole 0.17–0.25 is open.
2. **Backbone reasoning lost to bio post-training** (0.26–0.41, on composites with true facts). Target:
   `model + true facts` against `backbone + true facts`, no encoder work needed.
3. **The interface** (VEP: 0.07, prompt paraphrase and skipped variants). Target: the gap between a harness's
   per-item score and the child's own answers on the same items.

A change that raises end-to-end accuracy without moving (1) is not improving input use, and the probe-facts arms
give the honest target: 0.66–0.81 is what reasoning over *currently readable* signal buys. Anything above the
probe ceiling needs a better encoder or a better read of it, not better reasoning.

## 6. Adding a model or a harness

Every number above is reproducible from one fixed sample, so a new checkpoint is comparable the day it runs.

1. **A native model.** Write a runner that reads `bm.models.ood_prompt` segments (labelled slots + the text-only
   prompt; see `bm/models/brp2_ood.py` for a template) and writes `R/bm_runs/<dataset>/<tag>/<condition>/answers.jsonl`
   for every dataset in `ood_prompt.PROTEIN_DATASETS` or `DNA_DATASETS`, including the `*-leafatoms` sets (they feed
   the decompose arm). Add `(tag, name, input, "native")` to `bm.ood_compare.MODELS`.
2. **A text root.** `sbatch --export=ALL,TAG=<name>,MODEL=<path>,TP=<n> slurm/bm/facts_arms.sbatch`, then add
   `(name, display)` to `bm.final_eval.ROOTS`.
3. **A new harness over a native child.** Anything that produces per-item answers in the same layout is scored as a
   system. A harness that calls the child per leaf can reuse the leaf sets directly.
4. **Rebuild the matrix.** `python -m dnaharness.bm.final_eval` (main env, ~5 min on a login node).

Regenerating the facts arms (needed only if a benchmark is rebuilt):

```
R/envs/bm-brp/bin/python -m dnaharness.bm.facts_arms facts     # probe fits -> R/bm/final_eval/facts
R/envs/main/bin/python  -m dnaharness.bm.facts_arms prompts    # prompts    -> R/bm/final_eval/prompts
R/envs/main/bin/python  -m dnaharness.bm.facts_arms check      # shortcut audit; exits non-zero on a leak
```

`check` is the construction gate for these arms and must be clean before any facts number is read. It verifies that
the facts block names only the criterion's own properties and never contains a verdict word, and that for family M
the first-listed candidate is the gold answer at chance (0.48–0.50 measured) while "the larger sum of stated values
wins" reproduces the probe ceiling exactly (0.693 / 0.713 / 0.577 on singles / k2 / deep). That equality is what
makes the probe-ceiling comparison in §5.3 a real bound rather than a circular one.

Rules that keep the eval honest, carried over from the suite: never train on any `eval` split; exclude training
proteins by sequence (≥ 30% identity), not accession; report mapped rates; report `wt − shuffled` beside every
accuracy; and do not re-sample the fixed sample.

## 7. What is not in the eval, and why

- **Mechanism-grounded families** (`docs/MECHANISM_EVAL_PLAN.md`). Family T was gated NO-GO (structure adds +0.012
  over sequence features); family A is designed but unbuilt, and its route labels need structures and UniProt sites
  that are not on disk. Every current model would be extraction-limited on it.
- **Survey tasks** (`docs/BM_SURVEY.md`): single-task input-use probes (goprot without GO-GPT, C2S, CellWhisperer,
  Prot2Text, ChatNT, KEGG, MEDEA). They test reading only; B atoms covers protein reading with a held-out-family
  split, and goprot's organelle targeting is the same kind of fact.
- **Splits failing construction checks**: none; all twelve pass every construction check.

### W1 codes arm completed, 5/5 models (2026-12-02)

`results/bm/final_eval/codes.csv`. The fifth model (`bioreason-pro-2-9b-rl`) had been deferred behind
`ou_bcs_high`'s 4-submitted-job cap and was never run; it is now in. Paired to the binary split on the
same 300 sampled items.

| model | split | codes acc | binary acc | codes mapped | binary mapped | first-code share |
|---|---|---|---|---|---|---|
| BioReason-Pro SFT (4B) | atoms | 0.490 | 0.488 | 0.867 | 0.963 | 0.565 |
| BioReason-Pro RL (4B) | atoms | 0.482 | 0.502 | 0.930 | 0.997 | 0.530 |
| BioReason-Pro 2 RL (9B) | atoms | 0.517 | 0.527 | **0.207** | 0.187 | 0.468 |
| Evolla-10B base | atoms | 0.597 | 0.610 | **0.607** | 0.600 | 0.549 |
| Evolla-10B DPO | atoms | 0.582 | 0.558 | **0.270** | 0.403 | 0.457 |
| BioReason-Pro SFT (4B) | flat-id | 0.495 | 0.500 | 0.917 | 0.973 | 0.527 |
| BioReason-Pro RL (4B) | flat-id | 0.512 | 0.510 | 0.917 | 0.993 | 0.469 |
| BioReason-Pro 2 RL (9B) | flat-id | 0.517 | 0.512 | **0.293** | 0.237 | 0.534 |
| Evolla-10B base | flat-id | 0.552 | 0.523 | **0.537** | 0.467 | 0.509 |
| Evolla-10B DPO | flat-id | 0.522 | 0.505 | **0.250** | 0.357 | 0.480 |

**No accuracy moves.** Every model's codes accuracy is within 0.030 of its binary accuracy on the same
items. Changing only the answer vocabulary, holding the entity, criterion and decision fixed, changes
nothing.

**The opaque codes did not relocate the degeneracy into a position bias.** The share of mapped answers
naming the first-presented code is 0.457–0.565 across all ten cells, never above 0.57. That was the
false-positive control W1 was required to ship, and it passes.

**Three of five models fail the arm's own `mapped_min: 0.90` precondition** (bold), so for them the
cell is INCONCLUSIVE rather than a null. Note the cause is not the codes format: their *binary*
mapping rates are just as low (BRP-2 9B 0.187/0.237, Evolla DPO 0.403/0.357), and codes is slightly
*better* for BRP-2 9B. Only Evolla DPO degrades under codes (0.403 → 0.270).

**W1 verdict unchanged: NO-GO.** Pick cured the degenerate verdict without moving accuracy; codes
moves neither accuracy nor position. The collapse is in the weights, not in the answer format, and the
decision rule registered before the runs says to redirect effort to the interface ladder (W3).

### W1 pick arm, recorded (2026-12-05)

The pick-arm numbers backing the W1 verdict had never been written down — they existed only as raw
`answers.jsonl` under `R/bm_runs/rulecomp-flat-id-pick/`. Recorded here. **Coverage is 3 of 5 models on
1 of 2 planned splits**: Evolla base and Evolla DPO were never run on `rulecomp-flat-id-pick`, and
`regcomp-atoms-pick` has 0 of 5 (see the submission note below). Item-paired to the binary split on
the same 300 sampled items; gold sits at slot 0 on 0.507 of them.

| model | pick acc | binary acc | paired delta (95% CI) | pick mapped | binary mapped | `pos_share` | binary accept share |
|---|---|---|---|---|---|---|---|
| BioReason-Pro SFT (4B) | 0.577 | 0.500 | **+0.077 [−0.002, +0.158]** | 0.940 | 0.973 | 0.397 | 0.911 |
| BioReason-Pro RL (4B) | 0.512 | 0.510 | +0.002 [−0.078, +0.083] | 0.950 | 0.993 | 0.305 | 0.977 |
| BioReason-Pro 2 RL (9B) | 0.528 | 0.512 | +0.017 [−0.033, +0.068] | 0.630 | **0.237** | 0.423 | 0.831 |

**Pick does cure the degeneracy, and that is a real effect.** The binary accept share is 0.831–0.977
against a ~0.5 gold rate; `pos_share` is 0.305–0.423. The constant verdict is gone, so accuracy on the
pick split is a measurement rather than an arithmetic consequence of the label rate. Pick also rescues
the 9B's *mapping*, 0.237 → 0.630 — the single largest interface effect anywhere in the suite.

**But no model's `fmt_delta_lo` excludes 0.** SFT comes closest at −0.002, and it is the only model
whose point estimate is even suggestive. The registered W1 NO-GO rule is "`pos_share >= 0.70` on at
least 3 of 5 models, **or** no model's `fmt_delta_lo` excludes 0"; `pos_share` never approaches 0.70,
so the verdict rests entirely on the second clause, which is satisfied. **W1 NO-GO stands**, now with
the pick numbers on the record rather than asserted.

Two honest qualifications on that verdict:

1. **The residual bias is positional, and it points the other way.** `pos_share` 0.305–0.423 is a mild
   preference for the *second*-presented candidate, not a balanced answer distribution. The registered
   `pos_share_tol` is 0.10, which only the 9B (0.423) clears; BRP RL at 0.305 is outside it. So the
   pick format did not fully balance the answer distribution either — it replaced a large verdict bias
   with a small positional one.
2. **A GO was never reachable on 3 models.** GO required `fmt_delta_lo > 0` on at least 2 of 5. With
   Evolla absent, the arm could at most have returned 2 of 3. The NO-GO clause, by contrast, is
   satisfiable on a partial arm, which is an asymmetry the pre-registration did not anticipate. The
   verdict is sound but the arm should be called 3/5, not complete.

#### Submission note: `fe-bptdna-pick` (31363999) was a no-op

The job exited 0 after 4:51 having written a 0-line `answers.jsonl`. Cause: `--datasets` was never
passed, so `bioposttrain_dna_ood.py` fell back to its default `O.DNA_DATASETS`, which does not contain
`regcomp-atoms-pick`. The job faithfully re-confirmed the 13 already-complete non-pick cells
("0 tasks (300 done)") and stopped. The string `pick` does not appear anywhere in its log.

This is the **third** instance in this project of a job exiting 0 having done nothing — after the Evo2
cache no-op ("0 sequences to encode", COMPLETED in 36s) and the empty `sequences.jsonl`. The shared
shape is a *missing input read as an empty work list*. The Evo2 case was fixed by making `write()`
refuse to emit an empty file; the same guard belongs here: the runner should refuse a `--datasets` list
that resolves to zero pending tasks when it was invoked for a named split, rather than reporting
success. `regcomp-atoms-pick` remains unrun on all five models.
