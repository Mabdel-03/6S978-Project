# OOD reasoning tasks: can reasoning over a biological input generalize where memorization cannot?

> **Status (2026-11-27): this is the design history.** The finalized suite is specified in
> [`OOD_EVAL_SUITE.md`](OOD_EVAL_SUITE.md), with post-training data in
> [`POSTTRAIN_DATASETS.md`](POSTTRAIN_DATASETS.md) and results in `results/bm/ood_suite/summary.md`.
> What changed from the plan below: families A1/A2 (single pairwise comparisons) were dropped as
> non-compositional; A3 became family M (`mutcomp`); family B was rebuilt as five splits with two
> further invariants (configuration and covariate-stratum balance) and a BioReason-Pro-clean eval set;
> family C became family R (`regcomp`, lentiMPRA) with every rule spanning distinct elements. Sections
> below that disagree with `OOD_EVAL_SUITE.md` are superseded by it.


Started 2026-11-27. This is the follow-on study to `docs/BM_SURVEY.md`. The survey asked which
published task leaves biological signal unused. This study asks a sharper question that the survey's
tasks cannot answer, and builds the task families needed to answer it.

**The question.** Can reasoning — chain-of-thought plus RL post-training — over a biological input
drive out-of-distribution generalization on information that cannot be memorized?

## Why the survey's tasks cannot answer it

Two measured results from the survey set up the problem.

**1. RL and chain-of-thought did not, on their own, produce input utilization.** BioReason-Pro-RL
*is* an RL-post-trained reasoning model, and it reads its ESM3 protein input not at all: shuffling
the protein changes full-CAFA F_max by −0.0005. The SFT checkpoint behaves identically, so the RL
stage bought nothing in input use. The same holds for BioReason on KEGG, which is GRPO-trained with
reasoning traces, scores near chance on unseen genomes, and whose Evo2 embedding nonetheless lets a
linear probe read the variant base at 0.975 on held-out genes.

Two mechanisms explain this, and both are addressable by task design rather than by model scale:

- *RL optimizes the reward, and the reward was reachable from text.* GO-GPT's output was in every
  training prompt and following it alone scores 0.847 against the model's 0.852. There was no
  gradient toward the embedding, so RL sharpened the shortcut instead of exploring past it.
- *Chain-of-thought operates on tokens, and the embedding is not token-expressible.* Reasoning can
  only manipulate what the model can state. The projected protein embedding arrives as soft tokens
  never trained to decode into any verbalizable claim, so a reasoning trace has no handle on them.
  Shuffling the protein changes the emitted GO set for 87–98% of proteins while leaving accuracy
  unmoved: the vector perturbs the generation without informing it.

**2. Going out of distribution on the existing benchmark does not open a gap.** On the goprot
temporal holdout, GO-GPT alone falls 0.847 → 0.591 while the model falls 0.852 → 0.588. The shortcut
survives OOD because GO-GPT is *itself* a sequence model. The joint probe reaches 0.443 against the
model's 0.446, so the residual that is large on the proteome is absent on the holdout. The survey's
"unused biological input" is more precisely "the sequence is read elsewhere and handed over as text".

So reasoning does not induce utilization on its own: **utilization is a precondition for reasoning to
have anything to generalize with.** The tasks below are built to make that precondition testable.

## The design principle

Every family in the survey was scored by how far the model fell short of a **linear probe** on the
biological representation. But a probe is the memorization-friendly baseline: it interpolates within
the label distribution it was fit on, and it has no mechanism to read an instruction. So the tasks
worth building are ones where **reasoning should beat a probe, not merely catch up to it** — where
the answer requires composing an embedding-derived fact with something stated in the text, so a fixed
readout structurally cannot transfer.

That yields three criteria. A family that misses any one of them is not worth training on.

| # | Criterion | Why it matters | How it is enforced |
|---|---|---|---|
| 1 | **Item-level unmemorizable** | no annotation exists to recall, so the answer cannot come from pretraining | the object is a mutant, a designed domain, or a random DNA sequence |
| 2 | **Text-only at chance *by construction*** | this is exactly what KEGG and MEDEA lacked — a weak text baseline is not the same as a provably uninformative one | the text is identical across the compared items; the label is balanced within every rule |
| 3 | **Composition held out** | interpolation must fail, so that transfer is evidence of reasoning | held-out rule combinations, rule-length generalization, singles → doubles |

Criterion 2 deserves emphasis. In KEGG the DNA probe (0.736) beat a text-only baseline (0.708), which
looked like signal; a text-plus-variant-class rule scores 0.784 and the DNA adds +0.00 on top. A task
whose text baseline is merely *weak* cannot distinguish a model that cannot read its input from one
that need not. Only a text channel that is uninformative *by construction* can.

## Task inventory

| Sub-family | Dataset | Source | Biological input (encoder) | Text input | Item → answer | Scorer |
|---|---|---|---|---|---|---|
| `dms` (A1) | `bm-dms` | ProteinGym v1 | two variant sequences (ESM3) | assay description, shared by both | which variant is less fit | `pick` |
| `stab` (A2) | `bm-stab` | Tsuboyama et al. 2023 | two domain sequences (ESM3) | assay description | which is less stable | `pick` |
| `epi` (A3) | `bm-epi` | ProteinGym multi-mutant assays | the double mutant's sequence (ESM3) | both single-mutant effects | more or less deleterious than additive | `pick` |
| `rulecomp` (B) | `bm-rulecomp` | UniProt + GOA | one protein (ESM3) | a boolean rule over k properties | accept / reject | `binary` |
| `mpra-gpra` (C) | `bm-mpra-gpra` | de Boer random-promoter GPRA | two 80-mers (Evo2) | growth condition | which drives higher expression | `pick` |
| `mpra-lenti` (C) | `bm-mpra-lenti` | lentiMPRA | two 230 bp elements (Evo2) | cell type | which drives higher expression | `pick` |

One dataset root per sub-family, not one per family letter. `TaskWriter.close()` rewrites
`_meta/index.jsonl` in full from memory, so a shared root makes every incremental write O(n) and
makes two concurrent writers lose rows silently, last-writer-wins.

Each sub-family's `item_id`, caps and seeds live in its package's `common.py`; its step order lives
in `slurm/bm/<package>_README.md`. Gate thresholds live in `configs/bm_gate.yaml`, not in
`common.py`, so that one file is the single auditable record of what was pre-registered.

### Why the answer is an opaque code, not "A" or "first"

Items are comparisons, so the obvious encodings are letters or positional words. Both are unsafe
with the repo's existing scorers, and the failure mode is silent:

- `choice` with options `["A", "B"]`: the answer "A protein B is better" normalises to
  "a protein b is better"; both options are contained, the longest-contained tie-break fails (both
  length 1), and `map_choice`'s prefix rule returns **"A"** — a confidently wrong score for an answer
  that said B.
- `binary` with labels `("first", "second")`: "the first is less fit than the second" contains both
  labels as whole words, so `score_binary` returns **unmapped** for a perfectly clear answer.
- `binary` with labels `("yes", "no")` is unsafe for **family B** for exactly the same reason:
  "yes, it has no transmembrane segment" contains both labels, so it comes back unmapped. Family B
  therefore uses `accept` / `reject`, which have no prose collision.

So candidates are named by short opaque codes (`KIM`, `ZOR`) drawn per item, and scored by a new
`pick` scorer that matches whole tokens only, with no substring or prefix fallback. Its failure mode
is `mapped = False`, which shows up in `collect`'s `mapped` rate, rather than a wrong answer that
looks like a model error. The codes are keyed on `item_id` alone, never on the condition, so the same
item has the same option vocabulary everywhere and `collect.summarize`'s `flip_rate` and
`delta_vs_ref` stay meaningful across conditions.

`rank` is the k-way variant, scored by Spearman rho rescaled to [0, 1]. It is the bridge to
ProteinGym's and lentiMPRA's published within-assay Spearman numbers, and it gives a dense reward
with no plumbing change, because `correct` is already a float in the harness reward path.

## Data sources, verified against live endpoints 2026-11-27

**Two hosts are blocked from this cluster**, which decides the acquisition route:

- **Zenodo file content → HTTP 403** ("unusual traffic from your network") on every URL form, with
  or without a Referer or a Range header. The metadata API still works, so Zenodo DOIs remain
  citations, not download routes. This rules out the obvious Tsuboyama route.
- **ENCODE portal and its JSON API → 403** behind an AWS WAF human-verification challenge.
- `www.ncbi.nlm.nih.gov/geo/query/acc.cgi` is behind reCAPTCHA, but
  `&targ=self&form=text&view=brief` returns the full SOFT record, and **GEO FTP works**.
- ProteinGym's primary host `marks.hms.harvard.edu` is unreachable (no HTTP response at all), so its
  published zero-shot scores must be recomputed rather than downloaded.
- For papers, `europepmc.org/webservices/rest/<PMCID>/fullTextXML` works where nature.com and PMC
  do not.

| Family | Operative route | Verified detail |
|---|---|---|
| A1, A3 | HF `OATML-Markslab/ProteinGym_v1`, config `DMS_substitutions`, plus GitHub `reference_files/DMS_substitutions.csv` | **v1.3**: 217 substitution assays, 2,465,767 variants = 696,311 singles + 1,769,456 multiples; 69 assays contain multi-mutants. MIT, ungated |
| A2 | HF `RosettaCommons/MegaScale`, `dataset2` | 776,298 curated measurements (from 1,841,285 raw) over **331 natural + 148 de novo designed domains, 40–72 aa**; ΔG/ΔΔG in kcal/mol. CC-BY-4.0, ungated. Zenodo 7992926 is the citation only |
| B | UniProt REST + GOA GAF + InterPro — **already wired** in `families/goprot/build_data.py` | GET works with an explicit User-Agent; `size=0` returns `x-total-results` for free row counts |
| C-GPRA | **GEO FTP** GSE104878, plus GSE254493 (the DREAM-2022 library) as a held-out-generation eval tier | 102,371,025 sequences across **five** experiments and two scaffolds; GSE254493 adds 71,103 high-depth test promoters |
| C-lentiMPRA | **GitHub** `autosome-ru/human_legnet`, `datasets/original/*_averaged.tsv` | HepG2 122,926 / K562 196,664 / WTC11 46,185 elements; `seq` exactly 230 bp; carries the paper's own 10 CV `fold` labels. MIT / CC-BY-4.0 |

### Three verified facts that would each have broken a family silently

1. **A1 and A2 overlap.** 64 of ProteinGym's 217 substitution assays have
   `selection_type == "cDNA display proteolysis"` — they *are* Tsuboyama assays. A1 must exclude
   them, or A1 and A2 share items and their two "independent" results are one measurement twice.
2. **lentiMPRA IDs are not comparable across cell types.** Matching on `seq_id` gives
   HepG2∩K562 = 14,642 but **HepG2∩WTC11 = 0 and K562∩WTC11 = 0**. Matching on strand-collapsed
   *sequence* gives 15,640 / 4,868 / 8,770, and 4,762 in all three. A build that matched on ID would
   produce a cross-cell-type family that looks fine and tests nothing. **Match on sequence.**
3. **The GPRA sequences are not clean 80-mers.** They include the scaffold flanks verbatim and vary
   in length (100 / 106 / 109 nt observed) because of synthesis indels. Trim to the 80-N window
   using the flanks, drop inserts outside 78–82 nt, and length-match within every pair, because
   length correlates with expression.

### A bonus axis the original design missed

pTpA was assayed in **three carbon sources** (glucose, galactose, glycerol) on the same library, so
for a GPRA conflict condition **both golds are real measurements of the same sequences**. That is the
only fully grounded `conf_*` condition in the whole design; everywhere else `gold_b` comes from a
different item. The tension it creates — one sequence appearing in both train-glucose and
eval-glycerol — is resolved by requiring held-out-media eval sequences to be absent *by hash* from
the training media files. That is feasible because each experiment sampled a different subset of a
>10⁸ library, and it must be verified rather than assumed.

## Contract every family follows

This extends the seven-point contract in `docs/BM_SURVEY.md`, which still applies in full. The
additions are points 8–11, which exist because this study's claims are stronger than the survey's.

1. **Source data and manifest.** `R/bm/<family>/` holds raw downloads, a `manifest.parquet` (one row
   per item: `item_id`, `split`, text fields, biological-input refs, gold, `cluster`) and probe
   embeddings `emb/<fm>.npz`.
2. **Harbor tasks.** Written with `bm.harbor.TaskWriter` to `R/datasets/bm-<family>/<condition>/<task>/`.
   Agent-visible: `instruction.md` + `environment/inputs.json` only. Biological inputs are opaque
   handles; `_meta/payload.jsonl` maps each handle to its sequence. Gold lives only in
   `tests/gold.json` and `_meta/index.jsonl`; `conf_*` conditions also carry `gold_b`.
3. **Conditions.** `wt`, `shuf_<input>`, `no_<input>`, `conf_<spec>`.
4. **Native arm.** `src/dnaharness/bm/models/<model>.py`, released prompt format, prompt built only
   from `inputs.json` plus handle payload.
5. **Scoring.** `python -m dnaharness.bm.collect --family F --model M`.
6. **Probes.** `bm.probe.residual_signal` on the same held-out items, grouped. Residual = joint − text.
7. **Report.** `results/bm/<family>/summary.md` plus CSVs, with a `## Ranking-table rows` section.
8. **A construction check, not just a baseline.** Every family carries a condition in which the text
   is the *only* input, and that condition must score at chance. If it does not, the construction
   leaks and no other number from the family means anything. This is a gate, not a note.
9. **A label-free reference.** Supervised probes overstate what is learnable, because they are fit on
   the same label distribution they are scored on. Every family reports at least one reference that
   needs no task labels: ESM likelihood ratios (A1, A2), the additive model from measured single
   mutants (A3), property base rates (B), a motif/PWM model (C).
10. **A separation of extraction from composition.** Families whose answer requires combining a
    biological fact with a stated rule carry a condition that asks for the fact alone. Without it, a
    failure cannot be attributed: a model that cannot read the input and a model that can read it but
    cannot compose look identical.
11. **A pre-registered gate.** Thresholds are written into this document and into the family's
    `common.py` *before* the screening slice runs, and `probes.py gate` enforces them. The survey
    produced two families whose residual turned out to be zero after the tasks were built; the gate
    exists so that outcome costs a 3k-task slice instead of a full build.

## Conditions, and what each one falsifies

| Condition | Present in | Falsifies |
|---|---|---|
| `wt` | all | — (the reference) |
| `shuf_bio` / `shuf_prot` | all | "the model is reading sequence *content*" — if accuracy is unchanged, it is not |
| `no_bio` / `no_prot` | all | "the text is uninformative" — **must** be at chance, else the construction leaks |
| `no_rule` | B | "a failure is a composition failure" — isolates whether the property can be extracted at all |
| `no_text` | A3 | "the text is doing the work" — sequence only, no single-mutant effects |
| `conf_swap` / `conf_prot` / `conf_singles` | all | "the model prefers the biological input over the text when they disagree"; scored against `gold_b` |
| `wt_mutname` | A1 | "the mutation string alone is uninformative" — a built-in text baseline that names the substitution. Written `+mutname` in earlier drafts; the directory name is `wt_mutname`, since a condition is a filesystem path |

Conditions are declared as `pairwise.Condition(name, bio=..., drop_text=..., add_text=...)`, where
`bio ∈ {wt, shuf, x, swap}`. The stock ladder `pairwise.LADDER` is exactly the first four rows; a
family extends it (A1 adds the text-cue rung) or replaces it (A3).

## Shared implementation (Wave 1, built 2026-11-27)

Three modules carry everything whose correctness is a property of the task *shape* rather than of
the data, because those are the parts that fail silently and are shared across families:

| Module | Owns | Tests |
|---|---|---|
| `src/dnaharness/bm/pairwise.py` | option codes, positional balance, the condition ladder, handle assignment, `inputs.json`/gold/index emission | `tests/test_bm_pairwise.py` (44) |
| `src/dnaharness/bm/pairmetrics.py` | the pairwise difference probe, balanced class cuts, the additive null, within-group Spearman, oracle composition, Bradley–Terry | `tests/test_bm_pairmetrics.py` (29) |
| `src/dnaharness/bm/families/rulecomp/rules.py` | family B's grammar, leak diagnostics and the block construction | `tests/test_bm_propcomp_balance.py` (52) |

plus `tests/test_bm_harbor_compat.py` (13), which builds real task directories and reads them back
through `runner.iter_tasks` and `collect.score_frame` — the plumbing has edges (`iter_tasks` takes
one *condition* dir, `collect.load_answers` globs only `<cond>/answers.jsonl`, and `TaskWriter.add`
lets an `index` key shadow its own built-ins) that are invisible from reading the new code.

**Option codes are three letters plus a digit** (`KIM4`, `ZOR7`). The digit is the mechanism: no
English word contains one, so a code cannot collide with the model's own prose. `assign_codes` also
refuses any code occurring as a token in the item's own visible text, which covers collisions with
mutation strings, accessions and assay names that no blocklist would have anticipated. Codes are
keyed on `item_id` alone, never on the condition, so `collect.summarize`'s `flip_rate` and
`delta_vs_ref` stay comparable across the ladder.

**Positional balance is block-local, not global.** `balanced_gold_positions` permutes gold position
within consecutive blocks of k rather than across the whole corpus. Global shuffling would leave a
seeded screening prefix differently balanced from the corpus it is a prefix of; block-local keeps
every prefix balanced to within k−1 items and the full set exactly, which is what lets the screen
stand in for the build.

**One change to `bm_scoring.py` was needed after all** (the plan said none). `-` and `_` are token
characters in `_PICK_TOKEN`, because an option code may contain them — which alone makes hyphenated
prose unmatchable: `KIM4-is-less-fit` is one token, so the option `KIM4` would not be found and a
clear answer would come back unmapped. `pick_tokens` now also yields each match's `-`/`_`-separated
parts. The four original scorers are untouched and still pinned by
`tests/test_bm_scoring_contract.py`; `pick`/`rank` are used by no built family, so nothing can
regress.

**`pair_residual` refuses an unbalanced label.** For "which of a, b wins", the honest probe is
antisymmetric, so the features are `f(a) − f(b)`. That makes balance load-bearing: an 80/20 label
lets a difference probe score 0.8 from the intercept alone, and it would be reported as biological
signal. The function raises rather than trusting the sampler. It also reports `text_constant`, which
distinguishes "the text carries nothing" from "we forgot to build text features" — both score 0.5.

## Baselines and ceilings

Computed on the screening slice, before any training run.

| Family | Label-free reference | Probe | The ceiling that matters |
|---|---|---|---|
| A1, A2 | ESM likelihood-ratio zero-shot, the standard DMS predictor | logistic on the mutant-minus-wildtype embedding difference | joint probe |
| A3 | the additive model from the measured singles — strong and honest | probe on the double mutant's embedding | joint |
| B | property base rates; covariates alone (organism, length, annotation score) | per-property probe = the extraction ceiling | **oracle composition** minus the linear joint probe = the *composition premium*. Boolean composition over latent properties is not linearly representable, so `joint − text` understates B's ceiling and is not its headline |
| C | motif/PWM or gkm-SVM | Evo2 probe | joint |

Family B additionally fits a **flat probe on rule-answers**, which must *fail* on held-out rule
combinations. That failure is the evidence that reasoning is necessary rather than decorative: if a
flat readout transfers across rule combinations, the composition split is not really held out, and the
family tests nothing the survey did not already test.

## Pre-registered gates

**Registered 2026-11-27, version 1, before any screening task was generated.** The thresholds, their
rationale, the decision rule and the amendment log are in `docs/BM_GATE.md`;
`configs/bm_gate.yaml` is authoritative. Enforced by `python -m dnaharness.bm.gate` and by each
family's `analysis.py gate`, which **exits 0 on GO, 2 on NO-GO and 3 on INCONCLUSIVE** — so
full-scale generation is guarded by a shell chain rather than by someone remembering:

```
... analysis gate --sub dms --model M && ... pairs dms --n 60000
```

Summary of the checks: enough usable items; positional and yes/no balance; an adequate scorer
mapping rate; the construction check; headroom above the text probe; the input carries signal; the
residual clears 0.05 with its CI excluding zero; plus per-sub-family checks — the A1 text cue, A3's
additive null, and B's oracle, ceiling, per-property AUROC, rule-text leak and held-out-composition
flat probe.

### Two distinct text baselines, which an earlier draft of this document conflated

Getting these confused would make the gate either vacuous or impossible to pass, so they are named
separately and both are measured:

- **`prompt_text_acc` must be at chance.** This is the *model* in the condition where the biological
  handles are removed entirely, so it has nothing with which to tell the candidates apart. Anything
  above chance means our own generator leaks — a stray mutation name, a length hint, an ordering
  artefact. A failure here is always repaired, never accepted.
- **`text_probe` is not at chance, and should not be.** This is the strong text-only *probe*, with
  real features: mutation type, position, BLOSUM, hydrophobicity change, rule shape. It is the
  baseline the residual is measured against — exactly the baseline KEGG lacked. The gate only
  requires that it leave headroom (≤ 0.80), because a text baseline near ceiling leaves nothing to
  attribute to the biological input even when the input is informative.

A family that clears every check proceeds to full generation. A family that fails signal or residual
is dropped and the negative recorded in its `summary.md` — that is the result the survey's two dead
ends should have produced for the price of a screen rather than a full build.

## Family B: the construction, in detail

Family B is the only family whose validity depends on our sampling rather than on the source data, so
its algorithm and its failure modes are written out here.

**The task.** The biological input supplies the facts; the instruction text supplies a boolean
predicate over k properties ("suitable if it is secreted, has no transmembrane segment, and contains a
disulfide bond"). The protein's name and identity are never given — only an opaque handle and a
coarsened organism — so the answer cannot be recalled.

**Why a linear probe is the wrong ceiling here, and what replaces it.** Boolean composition over
*latent* properties, with the rule supplied as a side feature, is **not linearly representable**. So
`residual_signal`'s `joint − text` systematically *understates* what is achievable on this family:
the probe is not merely memorization-friendly here, it is handicapped. Family B's headline is
therefore the **composition premium**:

> `composition_premium = oracle_composition − joint_linear_probe`

where `oracle_composition` fits one probe per property on train-split proteins only, grouped by
InterPro family, then applies the **true** rule to the thresholded predictions. It is what a perfect
reasoner over an imperfect extractor would score. If the premium is ~0, a linear probe already does
rule composition and the family does not test reasoning. This is why `configs/bm_gate.yaml` gates
`rulecomp` on `premium` rather than on `residual`.

**Double balancing.** Two invariants, both asserted in `tests/test_bm_propcomp_balance.py`:

1. *Per rule*: within each rule, accept/reject is balanced **exactly**, so text-only is 0.5 within
   every rule, not merely on average. This is also what makes `rule_text_leak` 0.5 by construction.
2. *Per protein*: every eval protein appears with equal accept and reject counts, aimed at `b` of
   each (target `b = 2`), so a predictor reading only the embedding is exactly 0.5 on every protein.

Only the combination forces integration, and the two are **logically independent** — neither implies
the other, which is tested in both directions. So a procedure that establishes one says nothing
about the other, and two sequential balancing passes are unsound in principle however they happen to
come out on a given pool.

**The construction: blocks, not a flow.** `assign` tiles the corpus out of *blocks*. One block is
two rules and two proteins:

```
(r, p, accept)   (r, q, reject)       rule r:    1 accept, 1 reject
(r', p, reject)  (r', q, accept)      rule r':   1 accept, 1 reject
                                      protein p: 1 accept, 1 reject
                                      protein q: 1 accept, 1 reject
```

A block is balanced in **both** dimensions at once, so any *union* of blocks is too. That closure is
the whole point: the corpus cannot be assembled into an unbalanced state, and trimming it by whole
blocks — which is what the screening prefix does — cannot break either invariant.

Two earlier designs for this step were wrong, and both are recorded because each looked right:

- **Two max-flows, one per label, with per-rule capacities fixed in advance** (what an earlier
  version of this document specified). Capacities were handed to rules in index order, including to
  rules with no candidate protein on one side, so feasibility was **not monotone** in the size
  parameter: measured on an 8-protein, 60-rule pool, `b = 1` failed while `b = 4`, `8` and `12` all
  succeeded. Any bisection over the size is then meaningless. Worse, a shortfall left a partially
  filled corpus that passed a per-rule spot check while being globally 60 accept / 4 reject.
- **Blocks paired by a blind circulant on the protein list.** A block needs two proteins that some
  rule *separates*, and a pool with repeated property combinations contains pairs that no rule
  separates at all — 64 proteins over 16 distinct combinations fail on 1 pair in 16. Pairing runs on
  the compatibility graph, as a greedy b-matching, not on the index.

Consequently `max_feasible_b` **scans** downward rather than bisecting, which does not rest on a
monotonicity assumption whichever solver is underneath.

**A shortfall costs size, not validity.** Because blocks are closed under union, a corpus in which
some proteins reached fewer than `b` blocks is still exactly balanced in both dimensions; it is just
smaller. So `assign` returns those items and reports the deficit *per protein*, rather than a single
flag. On a realistically skewed pool (most proteins sharing the common phenotype) this is the normal
outcome, and the thing a caller must not assume is that every protein carries the same item count.

**Leak routes that must be checked and reported:**

- a rule whose answer is determined by a single one of its properties, which collapses the task back
  to property extraction. **Threshold 0.95 on balanced accuracy**, and both halves of that matter:
  - *balanced* accuracy, not raw agreement, because on a pool that is 90% accept a property that is
    *constant* — carrying no information whatever — agrees with the answer 90% of the time. Raw
    agreement would fire this diagnostic on base rate, which is a different quantity with its own
    measurement (`answer_base_rates`).
  - *0.95*, because there is an arithmetic floor that is **not** a leak: for a 2-term `and` or `or`
    over independent balanced properties, each term's balanced accuracy is exactly **5/6 = 0.833**
    (for `and`, one conjunct has perfect recall on the accept class and 2/3 on the reject class) and
    nothing has collapsed. `xor` sits at 0.5. A plausible-looking 0.80 cutoff would therefore reject
    every conjunctive rule in the family. The floor was computed first and the threshold set above
    it, before any data was built; it is a build parameter, not a gate check, so it lives here rather
    than in `configs/bm_gate.yaml`, which holds only GO/NO-GO thresholds.
- correlated properties — a signal peptide and a secreted location are near-equivalent, which makes a
  k=2 rule effectively k=1;
- property base rates that make a rule guessable without reading the protein;
- protein identity recoverable from organism plus sequence length, which is why organism is coarsened.

**The evidence-code problem, and why the properties come in two tiers.** Many UniProt feature
annotations are assigned *by sequence-based predictors* — evidence code `ECO:0000255`, "match to
sequence model evidence". Using those as ground truth turns the extraction half of this family into
"recover SignalP's output from an ESM embedding": not independent of sequence models, and trivially
learnable by a probe. This is structurally the same flaw as GO-GPT in the goprot family, where the
"text" input was itself a sequence model.

**The shared pool**, measured 2026-11-27:

```
reviewed:true AND cc_scl_term_exp:* AND length:[50 TO 1024] AND database:interpro  ->  64,112
```

Conditioning on an experimentally evidenced subcellular location does three jobs at once: absence of
a further annotation is far better evidence of absence than in the full 576,073 reviewed set; every
protein gets at least one free Tier-1 property bit; and every protein has an InterPro grouping key.

Measured positives within that pool:

| Property | Tier 1 (`*_exp`) | Tier 2 (all evidence) |
|---|---|---|
| location: cytoplasm / secreted / nucleus | ~17k / ~13k / ~13k | (same — locations are Tier 1 regardless) |
| location: membrane / mitochondrion / ER / Golgi | ~9k / ~4.2k / ~3.1k / ~1.8k | — |
| modified residue | 5,641 | 18,935 |
| ligand binding | 3,418 | 17,631 |
| disulfide bond | 3,113 | 12,438 |
| signal peptide | 2,544 | 12,921 |
| glycosylation | 2,004 | 10,532 |
| active site | 976 | 9,673 |
| transmembrane | **0 usable** (767 reviewed) | 13,891 |

**Dropped from Tier 1 entirely** as too thin to survive held-out-family splits *and* the double
balancing: transmembrane, GPI-lipidation (780), transit peptide (889), propeptide (1,775),
cross-link (1,318), intramembrane (111), and — not merely thin but effectively non-existent at
experimental evidence — coiled coil (112), zinc finger (75), DNA binding (64).

Two consequences for the rule grammar:

- **Tier 1 rules must be `location × feature`, not `feature × feature`.** The location bit is known
  for all 64,112 proteins; a feature bit for 976–5,641. A `feature × feature` rule needs both known
  at once, and those intersections are small and badly correlated — measured, `secreted ∧ disulfide`
  = 2,454 but `nucleus ∧ disulfide` = **130**.
- **Tier 1 k=3 is infeasible.** The k=2 → k=3 generalization axis runs on Tier 2, with a Tier-1
  spot check on the few feasible location × location × feature triples.

**Negative evidence is asymmetric, deliberately.** Absence of annotation is not absence of property.
For a Tier-1 feature, positive = `ft_x_exp:*` and negative = `NOT ft_x:*` — absent at *every*
evidence level, including the sequence predictors. If even SignalP declines to call it, absence is
far better supported than mere silence. Proteins where the property is predicted but not
experimentally confirmed (`ft_x:* AND NOT ft_x_exp:*`) are set to **`unknown` and excluded from
Tier-1 rules**; that exclusion is what keeps the headline clean. Measured feasibility:
`secreted AND NOT ft_disulfid:*` = 7,152.

A caution for whoever sizes GO-based properties: UniProt's `go_exp:` index is **not
ancestor-propagated** — `go_exp:0005829` (cytosol) returns 96 against `go:0005829`'s 128,264. Size
GO properties by propagating over the GAF with `goprot`'s own loader, never with UniProt REST.

So the properties are stratified, and each tier supports a different claim:

- **Tier 1, experimental evidence only.** The headline result. Supports the strong claim that the
  property is independent of sequence predictors. Transmembrane is dropped — 767 proteins cannot
  support held-out-family splits on top of the double balancing.
- **Tier 2, all evidence.** Training volume. The composition claim still holds here, because what is
  held out is the *rule*, not the property.

GO cellular-component under curated evidence codes is the larger substitute, reusing the GOA download
and evidence filter already in `src/dnaharness/bm/families/goprot/build_data.py`.

**Splits.** Held-out rule combinations; rule-length generalization (train k=2, test k=3); held-out
InterPro family; held-out property (train on rules over P1..P6, test on rules involving P7).

## Splits and grouping keys

Every probe and every reported metric uses grouped splits, with the grouping key stated so that
disjointness is checkable.

| Family | Grouping key | OOD axis |
|---|---|---|
| A1 | assay, then protein family | held-out assays |
| A2 | domain | held-out domains; `designed` vs `natural` reported separately |
| A3 | protein | train on singles, test on doubles |
| B | InterPro family, and the rule combination | held-out rule combinations; k=2 → k=3; held-out family; held-out property |
| C | library, cell type, and genomic region where applicable | held-out cell type; random-sequence library is novel by construction |

Train splits are separate datasets (`bm-<family>-train`), registered in `configs/data_access.yaml`
under `train` with their grouping key recorded, following the convention the VEP family established.
Eval datasets are registered under `eval` and are report-only.

## What would count as an answer

Stated in advance, so the study can come out negative.

- **Support for the hypothesis**: after training in which the text shortcut is unavailable, the model
  closes a measurable part of the gap to the joint probe, *and* the gain on held-out compositions is
  at least as large as the gain in distribution, *and* shuffle sensitivity appears where it was
  previously absent.
- **Against it**: the model matches the probe in distribution but not on held-out compositions, which
  would say that training produced a better readout rather than reasoning.
- **Uninformative**: the gain disappears once the format-adaptation control is included. Every
  training arm therefore carries a control trained on the same prompt format with the biological input
  shuffled; whatever that control recovers is adaptation, and only the gain above it is utilization.

That last control matters because of what the survey already found: removing GO-GPT puts the prompt
outside BioReason-Pro's training distribution, so part of its 0.52 within-family AUROC is distribution
shift rather than unused signal. The defensible claim was never that the architecture cannot learn to
read the input, only that training with a shortcut never taught it to.

## Related documents

- `docs/BM_SURVEY.md` — the survey this follows from, including the full ranking table and the
  evidence behind every number quoted above.
- `results/bm/goprot/summary.md` — the candidate task, and the clearest example of a text shortcut
  that is itself a sequence model.
- `results/bm/<family>/summary.md` — per-family results as each one completes.
