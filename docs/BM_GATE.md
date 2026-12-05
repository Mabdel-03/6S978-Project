# Pre-registration: gates for the OOD-reasoning task families

**Registered 2026-11-27, version 7 (amendment log below), before any screening task was generated.**

`configs/bm_gate.yaml` is authoritative; this document explains it. Enforced by
`python -m dnaharness.bm.gate` and by each family's `analysis.py gate`.

## Why this exists

The BioMirage survey (`docs/BM_SURVEY.md`) built two complete task families — `kegg` and `medea` —
whose decisive number turned out to be zero:

- KEGG: the DNA probe (0.736) beat the paper's text baseline (0.708), which looked like signal. A
  text-plus-variant-class rule scores 0.784, and the DNA adds **+0.00** on top of it.
- MEDEA: the recomputed residual over a gene-identity prior is **+0.015**, and the released
  embedding store turned out to be misaligned with its own gene labels.

In both cases the tasks, the encoders, the native runs and the probes were all built and paid for
before anyone knew. A threshold chosen after seeing that result is not a gate; it is a
rationalisation. So the thresholds below are fixed in advance, the screening slice is small, and the
decision is a command with an exit code rather than a judgement call.

## Protocol

1. Generate a **3,000-item screening slice** per sub-family, at seed `20261127`, with
   `split = "screen"`. The sampler is seeded, so the screen is a strict prefix of the eventual
   full corpus — no distribution shift between what is gated and what is built, and no wasted work
   (`reset_dir` skips existing dirs, so full-scale generation never rewrites screened tasks).
2. Compute features, run the native arm on `wt` / `shuf_bio` / the text-only condition, and fit the
   probes on the screen split with held-out grouping.
3. Run the gate. **GO** proceeds to full-scale generation; **NO-GO** stops; **INCONCLUSIVE** means a
   required metric was not measured.

Changing any threshold invalidates every screen measured under the old version: bump `version`,
record the reason in the amendment log below, and re-screen.

## Metric definitions

Ambiguity here is how a gate gets quietly defeated, so each name is pinned.

| Metric | Definition |
|---|---|
| `n` | usable screening items after filtering |
| `gold_at_pos0` | P(the gold candidate is presented first). Pairwise families only |
| `answer_yes` | P(gold answer is "yes"). Binary families only |
| `mapped` | native-arm scorer mapping rate, i.e. 1 − unmapped |
| `prompt_text_acc` | **model** accuracy in the condition where the biological handles are removed |
| `text_probe` | best **text-only probe** accuracy |
| `bio_probe` | probe on the biological representation |
| `joint_probe` | probe on biological representation + text |
| `resid` / `resid_lo` | `joint_probe − text_probe`, and its paired-bootstrap lower bound |
| `model_wt` / `model_shuf` | native-arm accuracy with intact / shuffled biological input |
| `text_cue_acc` | A1 only: model accuracy when the substitution is **named** in the text |
| `additive_acc` | A3 only: accuracy of summing the measured single-mutant effects |
| `oracle` | B only: true rule applied to curated property values |
| `ceiling` | B only: true rule applied to **probe-predicted** properties |
| `perprop_auroc` | B only: mean per-property probe AUROC |
| `rule_text_leak` | B only: bag-of-words probe on the rule text alone |
| `no_rule_acc` | B only: **model** accuracy with the rule removed. Chance by construction (C2) |
| `composition_premium` | B only: `ceiling − joint_probe`. **B's headline** — see below |
| `covariate_leak` | B only: probe on covariates alone — organism, length, annotation score, entry existence, reference count |
| `site_text_leak` | A1 only: probe on site features derivable from the **shown** text alone |
| `flat_probe_ood` | B only: flat probe fit on rule-answers, scored on **held-out rule combinations** |

### Every accuracy is computed on mapped items only

"Chance by construction" holds only if the model is forced to answer. `score_pick` and `score_binary`
return `mapped = False` on a refusal or an ambiguous answer, and the verifier writes `correct = 0`,
so an asymmetric refusal rate would move every measured chance level without anyone noticing. So each
chance check is computed on mapped items, with the mapping rate printed beside it, and `scorer`
gates the mapping rate itself at 0.90.

### Chance is not always 0.5

`chance` is per-family. A3's question is three-way (`more_extreme` / `as_predicted` /
`less_extreme`), so its chance level is **1/3**, and its `text_probe_max`, `bio_min` and
`additive_max` all scale with that. A 0.5 target there would make the construction check unpassable
and silently mark a correctly built family NO-GO.

### `prompt_text_acc` and `text_probe` are different things, deliberately

An earlier draft of this plan conflated them, which would have made the gate either vacuous or
impossible to pass.

- `prompt_text_acc` must be **at chance**. In the text-only condition the handles are removed
  entirely, so the model has nothing with which to tell the candidates apart; anything above chance
  means the *prompt* leaks — a stray mutation name, a length hint, an ordering artefact. This is a
  construction check on our own task generator.
- `text_probe` is **not** at chance and should not be. It carries real features — mutation type,
  position, BLOSUM, hydrophobicity change, rule shape — and is the strong, honest baseline the
  residual is measured against. It is exactly the baseline KEGG lacked. The gate only requires that
  it leave *headroom* (`≤ 0.80`), because a text baseline near ceiling leaves nothing to attribute
  to the biological input even if the input is informative.

## Thresholds

Shared defaults:

| Check | Threshold | Rationale |
|---|---|---|
| `items` | `n ≥ 800` | below this the residual CI is too wide to act on |
| `balance` / `balance_binary` | within 0.02 of 0.5 | a positional or yes-bias is a shortcut we created |
| `scorer` | `mapped ≥ 0.90` | a low mapping rate means the scorer, not the model, is being measured |
| `construction` | `|prompt_text_acc − 0.5| ≤ 0.03` | the prompt must not leak |
| `text_headroom` | `text_probe ≤ 0.80` | headroom must exist above the text baseline |
| `bio_signal` | `bio_probe ≥ 0.60` | the input must carry the signal at all |
| `residual` | `resid ≥ 0.05` | the KEGG/MEDEA threshold: anything less is not worth training against |
| `residual_lo` | `resid_lo ≥ 0.02` | and the CI must exclude zero |

Per sub-family:

| Sub-family | Extra | Rationale |
|---|---|---|
| `dms` | `text_cue_acc ≤ 0.60` | if naming the substitution alone beats this, the text channel carries the signal and the "unmemorizable" claim weakens |
| `epi` | `resid ≥ 0.04`; `additive_acc ≤ 0.75` | **the additive null is the real adversary.** If summing the measured singles already wins the comparison, the epistasis residual is zero by construction |
| `dms` | `site_text_leak ≤ 0.55` | **the KEGG trap for A1**: position + from/to residue + BLOSUM predicts DMS scores well, so none of it may reach the shown text |
| `epi` | `chance = 1/3`; `text_probe ≤ 0.40`; `bio_probe ≥ 0.38`; `additive_acc ≤ 0.40` | three-way question; the additive null is chance *by construction*, so this check proves the balancing worked |
| `rulecomp` | `oracle ≥ 0.98`; `ceiling ≥ 0.70`; **`composition_premium ≥ 0.08`**; `perprop_auroc ≥ 0.75`; `rule_text_leak ≤ 0.55`; `covariate_leak ≤ 0.55`; `flat_probe_ood ≤ 0.55` | see below |
| `mpra-gpra` | `resid ≥ 0.06` | a random-sequence library has no homology prior, so a smaller residual is harder to interpret |

### The `rulecomp` checks, and the sharpest one in the study

`oracle ≥ 0.98` is a **correctness check on our own code**, not a model result: applying the true
rule to curated property values must be essentially exact, and anything lower is a bug in the rules
engine. `ceiling` is the realistic target — compose each property as well as a probe can read it,
then reason perfectly.

**Family B is not gated on the residual, and that is deliberate.** A linear probe cannot represent
AND / OR / XOR over *latent* properties with the rule supplied as a side feature, so `joint − text`
systematically **understates** what is achievable on this family — the probe is not merely
memorization-friendly here, it is handicapped. Gating B on `resid` would therefore reject a family
that a reasoner could do well on. B is gated on the **composition premium** instead:

> `composition_premium = ceiling − joint_probe`

where `ceiling` fits one probe per property on train-split proteins only, grouped by InterPro family,
then applies the **true** rule to the thresholded predictions. It is what a perfect reasoner over an
imperfect extractor would score. If the premium is ~0, a linear probe already does rule composition
and the family does not test reasoning at all.

`perprop_auroc ≥ 0.75` guards the other end: if the properties cannot be read from the embedding,
even a perfect reasoner is near chance and the family measures nothing.

Two construction checks, not one: `prompt_text_acc` (text-only, chance by C1) **and** `no_rule_acc`
(bio-only, chance by C2). Only their conjunction forces integration — balancing per rule alone
leaves a protein-level prior, and balancing per protein alone leaves a rule-level prior.

`covariate_leak ≤ 0.55` catches the subtlest leak in the whole design: richer UniProt entries are
likelier to have *any* feature annotated, so under a conjunctive rule "accept" correlates with entry
quality. KEGG never checked its analogue of this.

`flat_probe_ood ≤ 0.55` is the check the whole study rests on. If a flat probe fit on rule-answers
*transfers* to held-out rule combinations, then the task is solvable by interpolation and the family
tests nothing the survey did not already test. The family is interesting **only** if the probe fails
out of distribution while the signal is demonstrably present — that conjunction is what makes
reasoning necessary rather than decorative.

## Build parameters are not gate checks

`configs/bm_gate.yaml` holds only thresholds that decide **GO / NO-GO**. Parameters that shape how a
corpus is *built* — the single-property determination cutoff, the pair margin, the block count `b` —
are pre-registered in `docs/OOD_REASONING_TASKS.md` instead, with their rationale. Keeping them out
keeps this file's version meaningful: a build-parameter change must not invalidate a measured screen,
and bumping `version` for one would imply it does.

One of those parameters has an arithmetic subtlety worth flagging here, because picking it naively
would silently empty family B: for a 2-term `and`/`or` over independent balanced properties, each
term's balanced accuracy against the rule's answer is exactly **5/6**, with nothing collapsed. The
determination cutoff is therefore 0.95, not the 0.80 that looks reasonable. The floor was computed
before any corpus was built.

## Decision rule

- **GO** (exit 0): every check passed. Proceed to full-scale generation.
- **NO-GO** (exit 2): at least one check failed. Either take the documented repair branch below, or
  drop the sub-family and record the negative in its `summary.md`. A recorded negative is a result:
  it is what KEGG and MEDEA should have produced for the price of a screen.
- **INCONCLUSIVE** (exit 3): a required metric was not measured. Measure it; do not interpret.

### The NO-GO repair branch

A failed `construction` check is always repaired, never accepted — it means our generator leaks.
A failed `balance` check is repaired by resampling. A failed `residual`, `bio_signal` or
`additive` check is a property of the data, and the only legitimate moves are:

1. raise the pair margin threshold (compare items further apart in the measured quantity, which
   raises the ceiling for everything including the text baseline), or
2. change the arity or operator mix (`rulecomp`), or
3. drop the sub-family.

Each of 1 and 2 is an amendment: bump `version`, log it, re-screen. Re-using a screen measured under
different sampling is exactly the error this document exists to prevent.

## Declined: a numeric/tolerance scorer

Items could have asked for a predicted value (ΔΔG, expression level) scored within a tolerance. This
was declined, for the record:

- there is no defensible cross-assay tolerance — ProteinGym assays have incommensurate units and
  Tsuboyama's ΔG values carry per-mutant error bars;
- a tolerance reward rewards regression to the mean, which is the opposite of the behaviour under study;
- an absolute value is exactly the memorizable quantity the design is trying to avoid.

Comparison (`pick`) and ordering (`rank`) cover every readout the gate needs, and both give per-item
verifiable rewards suitable for RL.

## Amendment log

| Version | Date | Change | Reason |
|---|---|---|---|
| 1 | 2026-11-27 | initial registration | — |
| 2 | 2026-11-27 | **Revised before first use; no screen had been measured under v1.** (a) `epi` chance set to 1/3 with its text/bio/additive thresholds rescaled — v1 would have marked a correctly built A3 NO-GO. (b) `rulecomp` gated on `composition_premium` instead of `resid`, because a linear probe cannot represent boolean composition over latent properties. (c) Added `construction_bio` (B's bio-only chance check), `covariate_leak` (annotation-completeness meta-leak) and `site_text_leak` (A1's BLOSUM/position trap). (d) `perprop_auroc_min` 0.70 → 0.75. | External dataset verification and a review of the family-B ceiling argument. Logged rather than silently edited, because the file's value is that it cannot be quietly revised after a measurement. |
| 3 | 2026-11-27 | **Family B redesigned before any of its probes or model runs were measured.** Added sub-families `rulecomp-atoms`, `rulecomp-flat-id`, `rulecomp-flat-ood`, `rulecomp-nested`, `rulecomp-relational`; the v2 `rulecomp` entry is superseded but kept. New checks: `perprop_floor` (worst property's AUROC >= 0.60) and `shortcut` (subset-reader shortcut <= its analytic floor + 0.05). `rulecomp-nested` gets `ceiling_min` 0.65, not 0.70, because three extractions compound. `rulecomp-flat-id` carries no premium check: it is the in-distribution control. | Building the corpus showed that without configuration balancing a reader of ONE property that knows the rule scored 0.87-0.99 for every operator, `xor` included, so v2's checks could not have caught the leak that mattered most. The goal also changed to compositional OOD generalization, which needs separate in-distribution and held-out splits to be measurable at all. Only corpus-construction diagnostics had been computed; no probe, ceiling, premium or model accuracy. |
| 4 | 2026-11-27 | Added family M: `mutcomp-singles`, `mutcomp-k2`, `mutcomp-deep`. New checks `composable` (additive oracle >= 0.60) and `count_leak` (fewer-substitutions rule within 0.02 of 0.5). | New family. **Disclosure:** the additive oracle was observed while building the corpus (k2 0.896, deep 0.709) before this entry was written, so its bar is set on principle -- composing the pieces must clearly beat chance -- well below the observed values. No probe or model metric had been measured. |
| 5 | 2026-11-27 | Added family R: `regcomp-atoms`, `regcomp-pairs-id`, `regcomp-pairs-ood`, `regcomp-triads`, with family B's checks (it uses family B's construction). | New family. Within-element cross-cell-type rules were measured infeasible BEFORE this entry (discordant configurations 32-318 per cell-type pair at tercile thresholds), which is why every rule spans distinct elements; no regcomp probe or model metric had been measured. |
| 6 | 2026-11-27 | **No threshold changed.** Family M's deep split re-sampled: every homology group carrying >= 300 decomposable 3-8-substitution variants is now held out (9 assays), not a seeded draw of >= 3 groups (4 assays). Family B's eval proteins re-sampled to exclude BioReason-Pro's released post-training set, with per-split covariate strata (invariant 4). | **Disclosed: both followed a measurement.** (1) The first M screen (kept in `results/bm/mutcomp/v1_first_screen/`) failed `residual_lo` on the deep split: bio probe 0.613, assay-clustered CI [0.511, 0.717] over 4 assays -- a power failure, not an effect failure, and resampling is not on this document's repair menu, so it is recorded here rather than presented as a first result. Holding out every deep-capable group costs nothing the design needs: >= 3-substitution variants are never trained. (2) Family B's covariate probe failed on the first corpus (0.60-0.71) and the eval set was 61% contaminated for BioReason-Pro; both are construction leaks, which this document says are always repaired, never accepted. The FIRST corpus's probe, ceiling and premium values had been measured before these repairs (kept in `results/bm/rulecomp/v3_first_screen/`); the repairs were motivated only by the covariate leak and the contamination, and the strata were chosen by a four-design sweep (`R/bm/rulecomp/sweep/`) on construction metrics alone -- sizes, stratum and configuration balance, shortcut excess, covariate leak. |
| 7 | 2026-11-27 | **No threshold changed.** Two applications of repair 1 ("raise the margin"). Family R: facts are top vs bottom activity QUARTILE (was tercile); the middle half is unknown. Family M: a pair's scores must differ by >= 1.0 assay SD (was 0.5). | Both followed a NO-GO screen, both are on this document's repair menu, and both are the LAST change to their family -- the v7 screens are the results, whatever they show. R's tercile screen (`results/bm/regcomp/v1_first_screen/`) was extraction-limited: every composition ceiling short (0.588-0.696) with premiums +0.09 to +0.14. M's 0.5-SD screen over 9 deep assays (`results/bm/mutcomp/v1_v6_screen/`): deep bio probe 0.568 [0.508, 0.634]. Family B received no repair: flat-ood fails `premium` (+0.059) and nested fails `ceiling` (0.632), and the menu's operator-mix repair cannot pass flat-ood on both bars (the ceiling needs xor weight <= 0.39, the premium >= 0.63), so both are recorded as NO-GO. |
