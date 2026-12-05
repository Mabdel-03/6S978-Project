# OOD compositional-reasoning evals over biological inputs

**What this is.** Twelve evaluation splits in Harbor format, in three families, each pairing a natural-language
criterion with one or more biological inputs (proteins or regulatory DNA) behind opaque handles. Every split asks
for a *new combination* of in-distribution pieces -- facts a model can read from the biological input, combined in
a way no training split contains. They are built so that the biological input is necessary, the composition is
necessary, and the shortcuts that defeated earlier benchmarks are closed by construction and then measured.

**Final eval** (2026-11-29): [`FINAL_EVAL.md`](FINAL_EVAL.md) selects the benchmark set from these splits, adds the
harness and facts arms that make failures diagnosable, and holds the systems x benchmarks matrix.

Companion documents: [`POSTTRAIN_DATASETS.md`](POSTTRAIN_DATASETS.md) (what to train on so a model can
generalize here), [`BM_GATE.md`](BM_GATE.md) (the pre-registered thresholds and every amendment),
[`OOD_REASONING_TASKS.md`](OOD_REASONING_TASKS.md) (design history). Live metrics and verdicts:
`results/bm/ood_suite/` (`python -m dnaharness.bm.ood_report`).

## The question the suite answers

The survey (`docs/BM_SURVEY.md`) found that biological reasoning models often ignore their biological input,
and that the benchmarks could not tell "cannot read the input" from "need not read it". RL with chain of thought
does not fix this on its own: BioReason-Pro-RL reads ESM3 not at all on its GO task, because a text shortcut was
available and RL sharpened it.

This suite removes the shortcut and asks the sharper question: **given facts that are demonstrably readable from
the biological input, can a model compose them in ways it has never seen?** A model that learned the pieces and
how to combine them can answer; a model that interpolated over training combinations cannot. Linear probes and
flat MLPs are the interpolation baselines; the target is reasoning that beats them.

## The three families at a glance

| Family | Biological input | Pieces (in distribution) | Held-out compositions (the evals) |
|---|---|---|---|
| **B `rulecomp`** | protein (ESM3 handle) | 13 properties: 7 subcellular locations, 6 sequence features | `flat-ood`: rules over held-out (location, feature) pairs · `nested`: depth-2 rules · `relational`: rules over two proteins |
| **M `mutcomp`** | protein variants (ESM3 handles), one per variant and one per constituent mutation | single-substitution fitness effects; doubles | `deep`: 3-8-substitution variants on held-out proteins |
| **R `regcomp`** | regulatory DNA (ChatNT-encoder handles) | per-cell-type activity of an element | `pairs-ood`: the held-out cell-type pair · `triads`: depth-2 rules over three elements |

Each family also ships an **atoms** (or `singles`) split -- the pieces themselves on held-out units -- and an
**in-distribution composition control** (`flat-id`, `k2`, `pairs-id`): the same kind of composition the
training split contains, on units the training split never saw. The contrast between the control and the
held-out split is what isolates compositional generalization from ordinary out-of-sample difficulty.

## What a task looks like

Family B, `nested`, as the agent sees it (instruction excerpt):

```
Criterion:

ALL of the following hold:
  - it is not found in the endoplasmic reticulum
  - EXACTLY ONE of the following holds:
      - it is not found in the cytoplasm
      - it is found in the nucleus

Write exactly one word, `accept` or `reject`, to `/logs/agent/answer.txt`.
```
with `environment/inputs.json` = `{"protein": "<PROT:6740b6905f95f922>", "organism": "a fungus", "criterion": "..."}`.

Family M, `deep`: two candidate codes, each with a `variant` handle and eight `parts` handles (one per
substitution), plus a `wildtype` handle; "Which candidate has the HIGHER measured fitness?". Family R, `triads`:
three elements with codes and DNA handles, and a nested criterion such as "element PID9 drives high expression in
liver-derived HepG2 cells" composed with statements about the other two.

Every task directory has the standard layout: `task.toml`, `instruction.md`, `environment/inputs.json` (the only
agent-visible input), `tests/{test.sh, score.py, bm_scoring.py, gold.json}`, `solution/solve.sh`. Host-only:
`_meta/index.jsonl` (gold, `gold_b`, the leaf values, provenance) and `_meta/payload.jsonl` (handle -> sequence).

## Why the answers cannot be hacked

The construction enforces invariants; the measurement then checks each one on the emitted corpus.

| A reader that uses only... | is held to | by | measured as |
|---|---|---|---|
| the criterion text | exactly chance | every rule exactly balanced, accept vs reject | `rule_text_leak`; a text-only LLM on `no_bio` |
| the biological input, ignoring the criterion | exactly chance | every unit (protein, dyad, triad) exactly balanced | -- |
| some but not all of a rule's facts | the operator's arithmetic floor (0.5 for `xor`, 5/6 for `and`/`or`) | within each rule, every configuration of its facts filled to within one item | `shortcut_excess` (cross-fit, so it can detect a skew it was not told about) |
| covariates x the criterion (organism, length, annotation depth; GC for DNA) | chance | within every covariate stratum, every rule exactly balanced | `covariate_leak` |
| the identity of the protein | nothing to start from | handles are per-item HMACs; sequences never reach the agent | -- |
| memorized annotations | absent from the evaluated model's post-training | eval proteins exclude BioReason-Pro's released post-training set | -- |
| the number of mutations (M) | chance | both candidates carry the same k | `count_rule_acc` |
| position | chance | gold position balanced block-locally | `gold_at_pos0` |

Three of these were found missing by measurement during the build and are recorded because each produced a
plausible corpus. **Configuration balance:** without it, a reader of one property that knew the rule scored
0.87-0.99 for every operator, `xor` included. **Covariate strata:** without them, organism x rule alone scored
0.56-0.62 -- and organism is shown to the agent. **Contamination:** 61% of the first family-B eval set was in
BioReason-Pro's post-training data. The constructions that fixed each are in
`src/dnaharness/bm/families/rulecomp/rules.py` (`assign_config_balanced`, `assign_stratified`), with tests.

The handles deserve a sentence of their own. A harness agent never receives a sequence: the gateway resolves a
handle host-side into the native model's encoder input. So the obvious hack -- recover the protein, look up its
annotations -- has nothing to start from, even with network access.

## Conditions, and what each falsifies

| Condition | Present in | If the model is reading the input and composing, then... |
|---|---|---|
| `wt` | all | -- (the reference) |
| `shuf_*` | eval splits | ...accuracy falls toward chance (residue- or base-shuffled sequences: composition kept, content destroyed) |
| `no_*` | eval splits | ...accuracy is exactly chance (the construction check; anything above is a prompt leak) |
| `conf_*` | eval splits | ...the answer follows the SHOWN biology (`gold`), not the original item (`gold_b`) |

## How to read a result

For each split the analysis reports, alongside model accuracy:

- **atoms accuracy** -- can the model read the facts at all, on unseen proteins/elements;
- **ceiling** -- the true rule applied to a probe's readings of the facts: what perfect reasoning over a
  probe-quality extractor would score. A model above its own atoms-implied ceiling is doing something the probe
  cannot; one far below it is failing at composition, not extraction;
- **flat MLP** -- an interpolator trained on the training distribution (and, for `relational`/`triads`, also
  by cross-validation on the split itself). **Composition premium** = ceiling - flat MLP: what composing
  explicitly buys over interpolating;
- **composition consistency** -- run a model on `<family>-leafatoms` (one single-fact question for every
  (unit, leaf) of the composition splits) and on a composition split, apply the true rule to its OWN leaf
  answers, and compare with its composition answer (`python -m dnaharness.bm.composition_consistency`). The
  same join gives **decomposed accuracy**: what a recursive harness using this model as its child would score.
  Read consistency against the text-only baseline, not against 0.5: Qwen3-32B, reading no facts at all, is
  0.55-0.73 consistent from answer style alone (`results/bm/ood_suite/consistency_*_qwen3-32b.json`).

The clearest single number per family is the **held-out minus in-distribution-control** gap at fixed extraction
quality: if `flat-ood` (or `deep`, or `pairs-ood`) is much worse than its control while `atoms` is unchanged, the
model is not composing.

## Amenable to recursive harnesses and inference-time scaling

Every criterion is an explicit tree, and every leaf is one fact about one handle. A recursive harness (an RLM) can
therefore issue one child call per leaf -- "`<PROT:...>`: is it found in the nucleus?", exactly an `atoms` item --
and combine the answers with the stated operators, in code. The decomposition is exact, so:

- composition errors become **zero** for a decomposing harness, and its accuracy becomes the rule applied to its
  child model's atom accuracy -- directly comparable to the probe ceiling;
- **inference-time compute scales along an explicit axis**: depth (atoms -> flat -> nested / triads) and arity
  (k = 2 -> 8 parts in `deep`) set how many sub-calls an item needs, and repeated sampling per leaf (self-
  consistency) improves the extraction term, which the ceiling shows is where the remaining error lives;
- the `atoms` splits double as the **child-model calibration set**.

Family M is decomposable the same way: each candidate's `parts` are the single-substitution variants whose effects
compose into it, so a harness can score each part and aggregate -- the additive composition of true part effects
answers 84.5% of `deep` pairs (the rest are epistatic), and of the model's own part estimates, the ceiling.

## Results (gate v7, 2026-11-27)

Full table: `results/bm/ood_suite/summary.md`; per-split gate printouts: `results/bm/ood_suite/gate_*.txt`.

| Verdict | Splits |
|---|---|
| **GO** (every pre-registered check passed) | B `atoms`, `flat-id`, `relational` · M `singles`, `k2` · R `atoms`, `pairs-ood` |
| **NO-GO** | B `flat-ood` (premium +0.059 < 0.08) · B `nested` (ceiling 0.632 < 0.65) · M `deep` (bio probe 0.579 < 0.60) · R `pairs-id` (ceiling 0.642 < 0.70) · R `triads` (ceiling 0.617 < 0.65) |

**What holds everywhere.** The construction check is clean on all twelve splits: Qwen3-32B with the biological
input removed scores 0.493-0.505 with 99-100% of answers mapped, and with ~2,000 tokens of thinking per item on
the three B held-out splits 0.493-0.497 -- reasoning over priors finds no leak. Shown the handles it cannot read,
it stays at chance (0.486-0.532). The oracle is 1.000 on every composition split; shortcut excess is 0.000; the
organism x rule probe is exactly 0.500; every covariate probe is <= 0.535. The biological input carries the facts
on held-out units: protein properties AUROC 0.67-0.99 (mean 0.88) on contamination-clean, family-disjoint
proteins from BioReason-Pro's own ESM3 features; lentiMPRA activity 0.75-0.84 from ChatNT's own encoder;
single-substitution comparisons 0.72 on proteins < 30% identical to any training protein.

**The headline: interpolation fails out of distribution exactly where composition is necessary.**

| B `flat-ood` (held-out pairs) | ceiling | flat MLP | premium |
|---|---|---|---|
| `and` | 0.733 | 0.762 | -0.029 |
| `or` | 0.781 | 0.703 | +0.078 |
| `xor` | 0.597 | **0.496** | **+0.101** |

The interpolator generalizes to held-out property pairs only for operators a single fact can answer (it even beats
the ceiling on `and`, riding the 5/6 single-property floor); on `xor`, where both facts are required, it is at
chance out of distribution (0.541 in distribution). The split as a whole misses the premium bar, and no operator
mix can pass both bars (the ceiling needs `xor` weight <= 0.39, the premium >= 0.63), so it is recorded NO-GO --
but read per operator it is the cleanest evidence in the suite. The same pattern is stronger elsewhere: on B
`relational` an MLP fit by cross-validation ON relational items scores 0.500 against a ceiling of 0.752; on R
`pairs-ood` the interpolator is 0.508 against 0.728, and it is at chance even in distribution (`pairs-id` 0.503).

**Why the NO-GO splits fail, and what that says.** Four of the five fail on the ceiling or on signal, not on
leakage or composition: they are extraction-limited. Depth-2 rules compound three readings (B `nested` 0.632, R
`triads` 0.617; both have healthy premiums, +0.119 and +0.117); R `pairs-id` is held back by HepG2, its weakest
cell type (AUROC 0.749). M `deep` is the instructive one: composing the TRUE single-substitution effects answers
77-88% of pairs at every depth k = 3..8, while a probe reading the whole variant decays toward chance (k = 3 0.646,
k = 6 0.501) -- the answer is composable from the pieces, and reading the pieces is the bottleneck. These splits
remain valid tests (no leak, balanced, held out); they do not meet the pre-registered bar for a headline claim.
A model, or a decomposing harness, that extracts better than a linear probe is exactly what would lift them.

**What was changed after a measurement, all logged in `docs/BM_GATE.md` amendments 6-7:** the B eval set was made
BioReason-Pro-clean and covariate-stratified (construction leaks: always repaired); M's deep split was enlarged to
every deep-capable homology group, then its pair margin raised to 1.0 SD; R's facts moved from terciles to
quartiles; M's construction-condition prompt dropped a sentence that made a text model refuse 81% of items. No
threshold was changed. First-screen metrics are kept beside the final ones (`results/bm/*/v*_first_screen`).

## Trained biological reasoning models on the suite (2026-11-28)

Full tables: `results/bm/ood_suite/compare/summary.md` (`python -m dnaharness.bm.ood_compare`; CSVs beside it).

**Protocol.** Every model answers the same fixed sample (`results/bm/ood_suite/sample.json`, `bm.ood_sample`):
300 items per split, each item in all three conditions (`wt`, sequence shuffled, input removed), plus the leaf
atoms of every sampled composite item, 14,351 task instances in all. One call per task in the model's released
format. The text is the text-only arm's prompt, unchanged, preceded by one labelled slot per sequence
(`bm.models.ood_prompt`), so a native model and its text-only base differ only in whether the encoder sees the
sequence. Decoding is greedy, with thinking on where the model has it, and at most 2,000 new tokens. Scoring
uses `bm_scoring`. `acc` scores an unmapped answer 0.5, so chance is 0.5 everywhere. CIs are 95% item bootstrap.

| Model (checkpoints) | Reads | Splits | Runner |
|---|---|---|---|
| BioReason-Pro 4B, wanglab (SFT, RL) | ESM3 -> Qwen3-4B | all protein (multi-protein in one call) | `brp_ood` |
| BioReason-Pro 2 9B, NVIDIA (SFT, RL) | ESM3 -> Qwen3.5-9B | all protein | `brp2_ood` (NVIDIA's code, `envs/bm-brp2`) |
| Evolla-10B (base, DPO) | SaProt, sequence-only 3Di | single-protein B splits; `wt`, `shuf` | `evolla_ood` |
| bio-posttrain Qwen3-1.7B (base, CPT, DNA-SFT, DNA-RL) | Evo2-1B (SFT/RL) | all DNA; Evo2 as trained and official | `bioposttrain_dna_ood` |
| ChatNT | NT-v2 | R single-element questions, own phrasing | `chatnt_ood` |
| Qwen3-4B / Qwen3-1.7B (text only) | -- | matched bases of BioReason-Pro / bio-posttrain | `text_llm --sample` |
| Qwen3-32B (sequences as text) | raw sequence in the prompt | all | `text_llm --sample --seq_as_text` |

**What the measurements say.**

1. **No checkpoint composes.** On every composite split (B flat-id, flat-ood, nested, relational; M k2, deep;
   R pairs-id, pairs-ood, triads) every model's `wt` accuracy is within 0.458-0.553, and no composite split
   shows a replicated effect of shuffling or removing the input.
2. **One model reads single facts: Evolla-10B.**
   - B atoms: 0.610 [0.57, 0.65] (DPO 0.558); shuffling the sequence costs +0.088 [+0.04, +0.14] (DPO +0.065).
   - Its leaf atoms: balanced accuracy 0.579.
   - The same facts composed: 0.52-0.54. Composing them exactly from its own leaf answers instead scores
     0.57 / 0.52 / 0.56 / 0.62 on flat-id / flat-ood / nested / relational (n 197-243, leaves read leniently).
     That is what a decomposing harness with Evolla as the child would score; relational is a task Evolla
     cannot take directly.
   - Read with care: Evolla was trained on Swiss-Prot-derived QA, and these are Swiss-Prot proteins, so atoms
     may be recall rather than reading. Its accuracy is higher on proteins with homologs in BioReason-Pro's
     training set (0.638 vs 0.563).
3. **Nothing else reads its input.** BioReason-Pro v1 and v2, both checkpoints, are at chance on every split
   (0.458-0.542; v2 RL's B atoms 0.527 [0.50, 0.55] is the closest to an effect, with a shuffle effect of 0.03,
   n.s.). Shuffle effects are indistinguishable from 0, on the homolog-free subsets too. The bio-posttrain DNA series
   is at chance with zero shuffle effect under both Evo2 readings. ChatNT answers the lentiMPRA single-element
   question at 0.493. Qwen3-32B reading the raw sequence as text is near chance: B atoms 0.538, M singles 0.547
   (CIs include 0.5). Its one marginal cell is B relational, 0.545 [0.51, 0.58] with a shuffle effect of +0.052
   [+0.01, +0.10], unreplicated.
4. **Checkpoint comparisons** (item-paired `wt` differences, every split):
   - SFT -> RL changes nothing for BioReason-Pro v1 or v2 or for the bio-posttrain DNA model: every CI
     includes 0. RL on these models' own tasks did not create input use that transfers here.
   - Base -> DPO hurts Evolla: -0.052 [-0.10, -0.01] on atoms, -0.047 on flat-ood.
   - Biological CPT changes nothing.
   - BioReason-Pro v1 4B -> v2 9B changes nothing.
   - Swapping the DNA models' Evo2 rows from the trained path to the official one changes nothing.
5. **The construction check holds for these models too.**
   - Every text-only base is at chance on `wt`.
   - Two of ~70 input-removed cells have a CI just above 0.5: BioReason-Pro 2 RL on B flat-id 0.552, and DNA-SFT
     on R triads 0.578. Both come from label bias meeting sample imbalance, not from the rule text. A 300-item
     sample is not exactly balanced (triads accept rate 0.547) and DNA-SFT says `accept` 80% of the time.
   - The full-split check (Qwen3-32B, every item) is 0.493-0.505.

**Caveats.**
- **Format compliance.** Only 12-38% of BioReason-Pro 2's family-B answers are in the requested format; most
  are its trained GO-annotation report. For Evolla it is 27-60%; it states verdicts in prose. Accuracy counts
  those as 0.5. A lenient verdict reading (`ood_compare.lenient_binary`, diagnostic only) moves none of the
  conclusions; the largest change is +0.070 (Evolla DPO flat-id 0.505 -> 0.575; Evolla atoms 0.610 -> 0.668).
- **Evolla's verdicts are fragile.** Changing only the batch composition (16 -> 8) changes 22% of its atom
  verdicts, 12.5% of those mapped both times; accuracy moves 0.558 -> 0.547.
- **Multiple comparisons.** About 150 within-model and between-checkpoint tests are reported. Isolated CIs that
  just exclude 0 are expected, e.g. BioReason-Pro 2 RL relational wt - no_bio +0.072 with no shuffle effect; only
  the replicated Evolla atoms effect is treated as established.
- **Runtime corrections.** Each was verified before any reported run:
  - The DNA SFT/RL checkpoints need a top-level `rope_theta` for vLLM.
  - Evolla's released `use_cache=False` was replaced by a cached greedy loop. Its adapter needs a sliced query
    mask; the loop matches the uncached logits to bf16 precision (max |delta logit| <= 0.47 over 40
    teacher-forced steps; argmax differed only at exact ties).

**What it means for the suite.** It has full headroom on the composite splits. The single-fact splits (B atoms,
R atoms, M singles) separate a model that reads its encoder from one that does not. And the composition premium
is measurable as soon as a model reads facts: for Evolla, decomposing beats answering directly. The RL and DPO
post-training of the released models did not move the axis the suite measures. That is the case for the
post-training proposals in `docs/POSTTRAIN_DATASETS.md`, which train the in-distribution pieces with a reward
on the facts.

## The splits

Sizes, gate verdicts and every metric: `results/bm/ood_suite/summary.md`. Units and holdouts:

| Split | Dataset | Units | Held out from training by |
|---|---|---|---|
| B atoms | `bm-rulecomp-atoms` | proteins | family signature + not in BioReason-Pro post-training |
| B flat-id | `bm-rulecomp-flat-id` | proteins | (as above); rules over TRAINING pairs |
| B flat-ood | `bm-rulecomp-flat-ood` | proteins | + rules over HELD-OUT (location, feature) pairs |
| B nested | `bm-rulecomp-nested` | proteins | + depth 2 |
| B relational | `bm-rulecomp-relational` | protein pairs (same covariate stratum) | + two-entity structure |
| M singles | `bm-mutcomp-singles` | variant pairs | wild type < 30% identity to every training wild type |
| M k2 | `bm-mutcomp-k2` | double-mutant pairs | (as above) |
| M deep | `bm-mutcomp-deep` | 3-8-substitution pairs | + depth; every deep-capable homology group |
| R atoms | `bm-regcomp-atoms` | elements | no shared 40-mer with any training element |
| R pairs-id | `bm-regcomp-pairs-id` | element pairs | (as above); training cell-type pairs |
| R pairs-ood | `bm-regcomp-pairs-ood` | element pairs | + the K562 x WTC11 pair |
| R triads | `bm-regcomp-triads` | element triples | + depth 2 |

Training counterparts (the pieces only; registered as `train` in `configs/data_access.yaml`):
`bm-rulecomp-train-atoms`, `bm-rulecomp-train-flat`, `bm-mutcomp-train-singles`, `bm-mutcomp-train-k2`,
`bm-regcomp-train-atoms`, `bm-regcomp-train-pairs`.

## Running them

```bash
# a text-only model on any condition (the construction check is the `no_*` condition)
sbatch --export=ALL,TAG=qwen3-32b,DATASETS="R/datasets/bm-rulecomp-flat-ood/no_prot" slurm/bm/text_llm.sbatch
# score any arm's answers with the shared scorer
python -m dnaharness.bm.collect --family rulecomp-flat-ood --model qwen3-32b
# every gate verdict, from every family's metrics
python -m dnaharness.bm.ood_report
# trained models on the fixed comparison sample (one job per checkpoint / dataset group), then the comparison
sbatch --export=ALL,MT=rl,DATASETS="rulecomp-atoms rulecomp-flat-id" slurm/bm/ood_brp.sbatch     # also ood_brp2
sbatch --export=ALL,EM=base slurm/bm/ood_evolla.sbatch
sbatch --export=ALL,M=sft,EVO2=blocked slurm/bm/ood_bpt_dna.sbatch                                # base|cpt|sft|rl
python -m dnaharness.bm.ood_compare            # -> results/bm/ood_suite/compare/
python -m dnaharness.bm.identity_screen        # MMseqs2 homology of the sample's protein units
```

A native biological model reads the same task directories through `bm.runner.iter_tasks` (handles resolve to
sequences via `_meta/payload.jsonl`); a Harbor harness runs them directly.

## What was dropped, and why

| Design | Why it is not in the suite |
|---|---|
| A1 DMS and A2 stability as single pairwise comparisons | not compositional: one comparison, no pieces to combine. Their data became family M's pieces |
| Family B v2's flat rule set without configuration balance | a one-property reader scored 0.87-0.99 |
| Family R rules over ONE element's activity in two cell types | cell-type-specific configurations are rare (32-318 per cell-type pair at terciles, 4-50 three-way): too few items, labels at the assay's noise floor |
| GPRA random promoters (family C-GPRA) | not built in this round; the same within-element issue applies to its carbon-source conditions |

## Known limitations

- **Homology screening for family B is by InterPro signature, not sequence identity; a 30%-identity screen
  (2026-11-28, `python -m dnaharness.bm.identity_screen`, MMseqs2 -s 7.5, >= 30% identity over >= 80% coverage of
  both sequences, E < 1e-3) of the 1,078 protein units of the model-comparison sample finds:**
  - against the suite's own training units: 32 of 1,043 family-B proteins (3.1%) have a homolog -- the InterPro
    split is close to, but not exactly, a 30%-identity split; family M's 35 wild types have none.
  - against BioReason-Pro's released SFT + RL training sequences: 655 of 1,043 family-B proteins (63%; 166 at
    >= 90% identity, 34 with an IDENTICAL sequence under another accession) and 11 of 35 family-M wild types
    (31%; 3 identical). Excluding BioReason-Pro's accessions did not exclude its sequences. Any claim about
    BioReason-Pro on family B is therefore reported on the homolog-free subset as well
    (`results/bm/ood_suite/compare/summary.md`); a future rebuild should exclude by sequence, not accession.
  Per-unit results: `results/bm/ood_suite/identity_screen.csv`.
- **Labels are database annotations.** Experimental-evidence-only positives and absent-at-every-evidence-level
  negatives make them as clean as UniProt allows, but annotation depth still varies; the covariate strata make it
  uninformative about the answer, not absent.
- **Family R's facts are harder to read than family B's** (held-out AUROC 0.75-0.84 at quartile thresholds,
  vs 0.67-0.99), so its ceilings sit lower; its premiums are the largest in the suite, because an interpolator
  is at chance on cross-element rules even in distribution.
- The `relational` / `triads` registered interpolation baseline is undefined (no such structure in training) and
  set to chance; the within-split cross-validated MLP is reported beside it as the stricter comparison.
