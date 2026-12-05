# Mechanism-grounded OOD reasoning: a plan for the next suite

Status: plan, nothing built. Supersedes nothing — the existing suite (`docs/OOD_EVAL_SUITE.md`)
stays as the composition-over-stated-rules benchmark. This is a second, harder suite whose
composition rule is a biological law the model must supply itself.

## 1. What this fixes

The current suite composes real biological facts with **arbitrary logic that is written into the
prompt**. That made it measurable (balance every configuration, guarantee the answer is in no
database) at the cost of biological meaning: no cell computes "nuclear XOR unmodified", and a model
handed the true facts scores 1.0 by executing logic it was given. Only family M composes facts by a
real rule (effects of substitutions add), and even there the additive oracle gets full credit while
the 15% of pairs that are epistatic — the part where mechanism lives — are not scored separately.

So the current suite tests *grounded rule-following*. It cannot test whether a model has internalised
how biology works, because nothing in it requires knowing that.

Three changes make the reasoning mechanistic:

1. **The composition rule is not stated.** The model must supply the mechanism from biological
   knowledge. The rule becomes the object of measurement rather than the scaffolding.
2. **The label is a measurement, not an annotation.** Ground truth is an experiment, so the answer
   cannot be reached by logic alone and cannot be looked up.
3. **OOD is a regime shift, not a novel property combination.** Train where the naive model is
   correct; test where the naive model and the literature mechanism diverge. Getting the test items
   right *requires* the mechanism, because the statistics of the training regime point the other way.

Point 3 is the load-bearing one and it is what makes "emergent" measurable rather than rhetorical.

## 2. The design principle

For each family, name a mechanism that the literature has characterised well enough to write down,
then find the regime where the textbook simplification fails.

| | |
|---|---|
| **Atoms** | facts measurable on one entity, and the only thing ever trained: single-mutant ΔΔG, a variant's abundance, a splice-site disruption, an element's activity in a trained cell type, a single gene's perturbation signature |
| **Law** | the literature mapping from atoms to a *different* measured observable, with a functional form |
| **Naive model W** | the standard simplification — strict additivity, abundance ⇔ function, "any indel is null", cell-type-agnostic activity, multiplicative independence. Correct in the training regime |
| **Mechanistic model R** | the law including the term W drops — contact coupling, the active-site route, frame restoration and NMD escape, TF availability, pathway buffering |
| **Eval regime** | items where W and R disagree, drawn from held-out entities. W is wrong here by construction |

Both W and R are evaluated on *true* atom values, so they are oracles: they bound what any amount of
reasoning can buy on top of perfect perception. The eval is informative only where `R − W` is large,
which becomes a pre-registered gate (§8).

## 3. What gets measured

### 3.1 Law-acquisition fraction

With S the best statistical interpolator trained on the atom distribution (a probe, no law):

```
λ = (model − W) / (R − W)
```

λ = 0 means the model behaves like the textbook simplification; λ = 1 means it behaves like the
mechanism. **Emergence is claimed only when λ > 0 with a CI excluding 0, the model beats
max(S, W), and no composite item was ever in training.** That is a quantitative, falsifiable version
of "the reasoning generalises because it has the law".

### 3.2 Five instruments, because accuracy alone is forgeable

| Instrument | What it is | What it rules out |
|---|---|---|
| **Premise flips** | each item has a twin with one mechanistic premise changed so the measured answer flips: the second substitution moved to a non-contacting site, the variant moved to a surface non-active-site position, the premature stop moved into the last exon, the TF removed from the cell's expressed list, the partner gene swapped to another pathway. Score the fraction of twins where the answer moves in the right direction | memorisation and item-level priors. A memoriser can score well on accuracy and near 0 on flips. Cheapest and most diagnostic instrument in the suite; twins are drawn from measurements, never hand-written |
| **Mechanism faithfulness** | gold intermediates host-only; score whether the chain of thought names the right one — contact or not, which route, the splice outcome and the resulting frame, which TF, which complex | right answer for the wrong reason. Report λ against faithfulness: understanding moves both, a shortcut moves only λ |
| **Functional-form calibration** | the law's *shape*, not its sign: coupling must decay with contact distance, abundance→function must be a threshold rather than a line, motif dose–response must saturate, interaction strength must track signature similarity. Scored as rank correlation and monotonicity | pattern-matching the direction without the quantitative law |
| **Stated-mechanism sensitivity** | three prompt arms — correct mechanism stated, a plausible wrong mechanism stated, none. Accuracy must rise with the correct one and fall with the wrong one | a model whose accuracy is identical across arms is not reasoning from the mechanism, whatever its chain of thought says |
| **Regime-distance curves** | accuracy against distance from the training regime: contact distance, number of substitutions, net indel length mod 3, cell-type expression similarity, pathway distance | statistics decay with distance; a law is flat. The slope is the generalisation claim |

Instruments 1, 3 and 5 reuse the same items, so they cost scoring, not generation.

## 4. The five families

Each is a different level of biological organisation, so a model cannot pass the suite with one trick.

### T — thermodynamic coupling (protein biophysics)

**Law.** Mutational effects on folding free energy add when the sites are independent, and deviate by
a coupling energy when they interact; coupling is concentrated in residues in spatial contact
(Anfinsen 1973 for the thermodynamic premise; Carter et al. 1984 and Horovitz & Fersht 1990 for
double-mutant cycles; Wells 1990 for additivity as the working default).

**Item.** *Revised by the step-0 measurement in §12.* Two double mutants of the same domain, matched
on their additive prediction and on stability headroom, with all four single ΔΔG values given
numerically: which deviates more from additivity? The obvious form — "is this double more or less
destabilising than the sum?" — is unusable, because the answer is "less" in 87–96% of real triples,
so "always say sublinear" scores above 0.87. Catching that before building is what step 0 is for.

**Why it needs mechanism.** Predicting the deviation requires knowing whether the two positions
touch in the folded structure, which is available only from the sequence. W (strict additivity) is
right in the training regime and wrong on contacting pairs by construction.

**The control that makes or breaks it.** Sequence separation |i−j| must be decorrelated from 3-D
distance: strata of (near in sequence, far in space) and (far in sequence, near in space). Without
this the family measures "are the mutations close in the string".

**OOD axes.** Trained on non-contacting pairs → tested on contacting pairs; held-out domain clusters;
and the **148 de novo designed domains**, which have no natural homologs and therefore no
conservation signal and no possibility of recall — the cleanest items in the whole plan.

**Data, downloaded and measured (§12).** HF `RosettaCommons/MegaScale`, configs `dataset2` and
`AlphaFold_model_PDBs`, 281 MB at `R/bm/mech_T/raw/MegaScale`. CC-BY-4.0. 776,298 rows over 479
domains: 487,914 singles, 210,118 doubles with `pair_name`, plus 50,643 insertions and 25,275
deletions that were not expected and are free training signal. 862 structures ship with it, and
PDB residue numbering agrees with the mutation positions on all 146,488 triples with zero
disagreements.

**Naive baseline W, corrected.** Not plain additivity. Coupling is negative in 87–96% of triples at
*every* distance, median −1.0 kcal/mol — the signature of global, thermodynamic
diminishing-returns epistasis rather than specific structural coupling. The honest W is therefore
**additivity plus global saturation**, which is also what the epistasis literature requires be
removed before any specific interaction is claimed. R is the specific contact term on top of that.

### A — abundance versus function (protein cell biology)

**Law.** A missense variant can lose function by two distinguishable routes: destabilisation →
degradation → low cellular abundance → loss of function regardless of the active site; or direct
disruption of the catalytic or binding site at normal abundance. Burial drives the first, active-site
and interface proximity the second. The mechanism is **asymmetric**: low abundance implies lost
function, but normal abundance implies nothing. (Threshold robustness: Bloom et al. 2006, Bershtein
et al. 2006, Tokuriki & Tawfik 2009. Two-dimensional MAVE readouts: Matreyek et al. 2018, Mighell
et al. 2018, Starr et al. 2020, Chiasson et al. 2020.)

**Item.** A variant in a held-out protein with its *measured abundance* stated, asking for its
functional class; plus the inverse item, which asks which route explains an observed
normal-abundance/loss-of-function variant.

**Why it needs mechanism.** W is the biconditional (abundance ⇔ function), which is the empirically
dominant pattern and therefore what any statistical learner absorbs. It fails exactly on
normal-abundance/no-function variants, i.e. the active site — the variants that matter clinically.

**OOD axes.** Held-out protein, with no assay of either phenotype seen; and held-out *route* — train
on buried destabilising variants, test on active-site variants. Conservation, hydrophobicity and
position-in-sequence are balanced across strata, because conservation is the shortcut a protein
language model already has.

**Data, already on disk.** ProteinGym v1 at `R/bm/mutcomp/raw` contains 11 proteins measured for both
abundance and function, **53,499 variants with both phenotypes**:

| protein | abundance | function | both |
|---|---|---|---|
| S22A1 (OCT1) | 9,803 | 10,094 | 9,715 |
| HXK4 (glucokinase) | 8,396 | 8,570 | 8,255 |
| KCNJ2 | 6,917 | 6,963 | 6,789 |
| OXDA | 6,769 | 6,396 | 6,387 |
| PTEN | 5,083 | 7,260 | 4,839 |
| CP2C9 | 6,370 | 6,142 | 4,421 |
| SPIKE RBD | 3,798 | 3,802 | 3,797 |
| Q53Z42 | 3,344 | 3,344 | 3,344 |
| KRAS | 3,066 | 3,084 | 2,948 |
| KCNE1 | 2,339 | 2,315 | 2,312 |
| VKOR1 | 2,695 | 697 | 692 |

Active-site and interface labels from UniProt `ACT_SITE`/`BINDING` plus contacts in the PDB entries
ProteinGym already names for all 217 assays (`pdb_file`, `pdb_range`); burial from the same
structures. Needs no download.

### C — the causal chain: variant → splicing → frame → NMD → protein

**Law.** Four steps, each characterised separately: splice-site consensus and exon definition; the
triplet code; premature termination; and nucleotide-position-dependent NMD, where a stop more than
~50–55 nt from the last exon junction triggers decay and one inside the last exon escapes it (Nagy &
Maquat 1998; Lindeboom et al. 2016 for the rules at scale).

**Item.** A variant in its exon/intron sequence context, asking whether protein is lost. The gold
intermediate at every step is stored host-only, so steps are scored individually and the chain gets
partial credit.

**Why it needs mechanism.** This is the only family whose composition is *causal* rather than
logical: each step's output is the next step's input, so a wrong intermediate propagates. W ("any
frameshift or premature stop is null") fails on two measurable classes — compensating indel pairs
whose net length is a multiple of three, and stops that land in the last exon and escape decay.

**OOD axes.** Trained on one- and two-step consequences (a nonsense variant mid-gene; a canonical
splice-site variant with a frame-preserving skip) → tested on four-step items (cryptic-site
activation shifting the frame into a last-exon stop). Held-out genes and held-out exon architectures.

**Data, to verify first.** Frame and stop position are computable exactly from GENCODE, which makes
the arithmetic steps free and unmemorisable. The measured steps need a source: MFASS (Cheung et al.
2019) for splice disruption at scale, Vex-seq for exon inclusion, and an NMD-efficiency dataset for
the escape step. Zenodo record 7772953 is a candidate splicing screen found while planning. **This is
the family with real data risk, hence last in the order.** ClinVar may be used for cross-checking
only, never as a label, since annotations are memorisable.

### R — cis-regulatory logic: motif content × TF availability

**Law.** An element's output requires both its binding sites and the transcription factors that read
them to be present in that cell; occupancy follows binding thermodynamics, so added sites increase
output with saturation rather than linearly (Spitz & Furlong 2012; Bintu et al. 2005 for the
thermodynamic formulation).

**Items.** (a) An element's activity in a **held-out cell type**, with that cell type's TF expression
profile given in the text. (b) A designed dose–response series — k copies of a motif in a fixed
background — asking for the ordering and where it saturates.

**Why it needs mechanism.** W is cell-type-agnostic activity, the average over trained cell types,
which is what a probe learns. Only the conjunction (motif present AND its TF expressed here) predicts
the held-out cell type. Item type (b) tests the law's *shape*, which no amount of memorisation
produces on a novel background.

**OOD axes.** Held-out cell type is the main one; also held-out TF family, and designed sequences.

**Data.** lentiMPRA is on disk (`R/bm/regcomp`, 3 cell types: K562, HepG2, WTC11), so one cell type
can be held out immediately. TF expression per cell line from ENCODE RNA-seq, motifs from JASPAR —
both small downloads. The dose–response items need a measured designed library; candidates are the
de Boer GPRA promoter libraries (yeast, includes designed TF-site series) and published synthetic
motif-combination STARR-seq libraries. To verify at step 0.

### G — genetic interaction and pathway buffering (network level)

**Law.** Perturbation effects combine multiplicatively when genes act independently; deviation from
that expectation measures a genetic interaction, and its sign and magnitude reflect shared pathway or
complex membership — buffering gives positive epistasis, synthetic lethality strong negative
(Costanzo et al. 2016 for the global structure; Horlbeck et al. 2018 and Norman et al. 2019 for
mammalian dual perturbation).

**Item.** Two genes with their single-perturbation signatures supplied, asking for the double's
phenotype relative to the multiplicative expectation, or which of two pairs interacts more strongly.

**Why it needs mechanism.** W is multiplicative independence. R requires inferring the pathway
relationship from the two single-perturbation signatures, which is the mechanism: similar signatures
imply shared pathway, which implies buffering or synthetic lethality. Gold pathway membership
(CORUM, Reactome) is host-only and used for faithfulness scoring, never shown.

**OOD axes.** Held-out gene pairs, held-out pathway or complex, and held-out cell line (K562 → RPE1).

**Data, verified reachable.** scPerturb (Zenodo record 13350497) carries
`NormanWeissman2019_filtered.h5ad` (combinatorial), `ReplogleWeissman2022_K562_essential`,
`_K562_gwps` and `_rpe1` (genome-wide singles for the atoms, two cell lines), plus
`JoungZhang2023_combinatorial`. The repo's existing C2S path already handles single-cell inputs.

## 5. Shared construction rules

Carried over from the current suite and extended:

- **Handles, never sequences in text**, so identity cannot be recovered and nothing is lookup-able.
- **Balance within every rule and every stratum**, so a partial reader earns only the arithmetic floor.
- **Conservation is the universal confound** in every mutation family, because it is exactly what
  protein language models encode (the neutral-theory link between constraint and conservation is why
  it works). Every stratum is conservation-matched; family T's designed domains have none at all.
- **Margins above assay noise.** Reuse `families/mutcomp/common.py`'s `MARGIN_SD` discipline: a pair
  is admissible only when the measured difference exceeds the assay's replicate noise by a fixed
  factor, so a wrong answer is a reasoning failure and not a measurement artefact.
- **Twins share everything but one premise**, and both members' answers come from measurements.
- **Gold intermediates host-only** (`_meta/index.jsonl`), never in `environment/inputs.json`.

## 6. The emergence protocol

The claim "reasoning emerged and generalised" needs the training side pinned down, not just the eval.

1. **Atoms-only training.** Train on atoms and general biology. Never on composite items. Verify by
   explicit overlap checks and by sequence-level homology screens, not accession exclusion — the
   lesson from the current suite, where 63% of family-B proteins turned out to have a ≥30% homolog in
   BioReason-Pro's training set despite accession exclusion.
2. **Sweeps.** Checkpoint sweep within a run and a size sweep across runs, reusing the comparison
   harness built for the current suite (`bm/ood_compare.py`, `bm/models/*_ood.py`), so every new
   checkpoint is directly comparable on a fixed sample.
3. **The headline experiment.** RL with verifiable rewards **on atoms only**, then measure λ, flip
   rate and faithfulness on the composites. If λ rises without composite training, law-level
   generalisation emerged from atom-level training. That is the strongest claim this design supports,
   and it is a clean experiment rather than an interpretation.
4. **Negative control.** The same training with the mechanism's premise scrambled in the data (atoms
   kept, structural/pathway context randomised) must not produce the λ rise.

A hard prerequisite, learned the expensive way: **every model tested so far fails at the atoms.** On
the current suite only Evolla reads its protein at all (0.61 on single facts), and the rest are at
chance, so the composition half was never reached. Running this suite on today's released checkpoints
would produce five more "extraction-limited" verdicts and measure nothing about reasoning. The
atoms-first training in step 1 is not optional — it is what makes the suite readable.

## 7. Post-training data, per family

General-purpose, atom-level, and chosen so that the composites stay out of distribution:

| Family | Atom-level training data |
|---|---|
| T | MegaScale singles (ΔΔG regression and comparison); contact and burial prediction from sequence; published double-mutant cycles as worked mechanism text |
| A | every VAMP-seq-style abundance assay; UniProt `ACT_SITE`/`BINDING`; burial; mechanism text on why variants lose function |
| C | splice-site recognition at scale; translation and frame arithmetic; the NMD position rule; exon architecture from GENCODE |
| R | JASPAR motif recognition; ENCODE TF expression per cell type; lentiMPRA activity in the trained cell types only |
| G | Replogle genome-wide single-perturbation signatures; CORUM and Reactome membership; pathway mechanism text |

Note the asymmetry that makes this honest: the training data teaches *facts and mechanisms
separately*. It never teaches a composite answer.

## 8. Pre-registered gates

Measured on a ~3k-item slice with held-out groups, written into each family's `common.py` as
thresholds and into its doc as prose, before the slice runs — the discipline `docs/BM_GATE.md`
already establishes.

| Gate | Threshold | If it fails |
|---|---|---|
| **Mechanism identifiability** | `R − W ≥ 0.15` | the law buys nothing on this split; the split is untestable, not the model wanting |
| **Naive-model headroom** | `W ≤ 0.70` | no room to show the law |
| **Statistics floor** | `S ≤ W + 0.03` on held-out groups | an interpolator already gets it; the regime shift is not real |
| **Shortcut balance** | conservation-only, \|i−j\|-only, net-length-only, cell-agnostic-only each ≤ 0.55 | a confound carries the signal |
| **Measurement reliability** | pair margin ≥ `MARGIN_SD` × assay replicate noise | labels are noise |
| **Twin validity** | every twin's gold answer differs, from measurement | the flip instrument is circular |
| **Extraction feasibility** | an atom-level probe reaches ≥ 0.70 on the atoms of held-out groups | the facts are unreadable, so the composite result would be extraction-limited and uninformative |

The last gate is new and is the direct lesson of the current round.

## 9. Build order, cost, risk

| Step | Why here |
|---|---|
| 0. Verify sources: MegaScale download; scPerturb; MFASS and alternatives; ENCODE TF expression; a designed regulatory library | one day, no commitment; three of five families are already confirmed |
| 1. **Family T** | all data ungated and small, structures included, designed domains give a conservation-free set, and W/R separation is textbook-clean |
| 2. **Family A** | data entirely on disk, highest biological and clinical value, needs only annotation joins |
| 3. **Family R** | reuses `regcomp` and the Evo2 feature path already standing |
| 4. **Family G** | reuses the C2S single-cell path; new biology level, moderate new code |
| 5. **Family C** | richest mechanism, biggest data risk; the computable steps can ship even if the measured ones do not |

Risks worth stating: family C may not find a usable measured splice dataset, in which case it
degrades to frame arithmetic plus NMD rules, which is weaker but still a real test. Family R's
dose–response items depend on locating a measured designed library. Family T's coupling signal may be
small relative to ΔG measurement error on some domains — the margin gate will say so, and the
designed domains are the fallback set. Family A's route labels depend on annotation quality for the
active site, so proteins with structurally defined interfaces (SPIKE RBD, KRAS) are the primary set.

## 10. Code and tests

New `src/dnaharness/bm/mechanism.py` owns what all five families share: the W/R oracle protocol, twin
generation, regime strata, faithfulness scoring against host-only intermediates, and λ with its
bootstrap CI. Families follow the established layout (`common.py` holding every path, seed and cap;
then `build_data.py`, `features.py`, `tasks.py`, `probes.py`, `analysis.py`, `report.py`). No change
to `bm_scoring.py` or `harbor.py`, so the finished families cannot regress.

Tests, extending the existing `tests/test_bm_*.py` set: stratum balance and conservation matching per
family; twin gold answers differ; gold intermediates absent from every agent-visible file; W and R
oracles reproduce their published behaviour on a fixture (additivity off-contact, the biconditional's
failure on active sites, the NMD position rule, multiplicative independence); λ is 0 when the model
output equals W and 1 when it equals R.

## 11. Honest limits

- **λ measures use of a law, not discovery of one.** Testing discovery needs rule induction from
  in-context examples, which is a later extension and cheap to add once the families exist.
- **The laws are approximations.** Additivity-plus-contact-coupling misses higher-order coupling; the
  NMD position rule has known exceptions; multiplicative independence is a convention. So `R < 1.0`,
  and R is reported as the ceiling rather than as truth.
- **A pass is evidence of mechanistic reasoning in one scoped regime**, not of understanding biology.
  What it would license is narrower and still worth having: that the model composes measured facts
  through a characterised mechanism into a prediction it was not trained to make, and that the
  prediction survives moving the mechanism's premises around.

## 12. Step 0: source verification and family-T measurement (2026-11-29)

Nothing is built. This section records what the sources actually contain, measured rather than
assumed, and the two design changes that fell out of it.

### Sources

| Family | Source | Status |
|---|---|---|
| T | HF `RosettaCommons/MegaScale`, `dataset2` + `AlphaFold_model_PDBs` | **downloaded**, 281 MB at `R/bm/mech_T/raw/MegaScale`; contents measured below |
| A | ProteinGym v1 | **already on disk**, 53,499 variants with both abundance and function over 11 proteins |
| C | `KosuriLab/MFASS` (Cheung et al. 2019) | **confirmed**: `processed_data/snv/snv_data_clean.txt`, 41 MB, measured exon-inclusion index per SNV, plus an SRE library in two intron backbones. Frame and stop position come free from GENCODE |
| R | lentiMPRA on disk; ENCODE RNA-seq; a designed motif library | lentiMPRA on disk; ENCODE has 77 released RNA-seq experiments across K562/HepG2/WTC11. Designed dose–response candidates found: a lentiMPRA of ~5,000 designed sequences varying TFBS copy number, spacing and order (Nat Commun 2023, the closest match since the assay is the same as ours); TRE-MPRA, 6,144 synthetic promoters with homotypic motif units (Zahm et al. 2024); and a 60,714-design TF-motif MPRA in three cell lines including K562 (bioRxiv 2025, preprint — check before relying on it). None advertises a measured saturation curve, so the dose–response item needs its source confirmed at build time |
| G | scPerturb, Zenodo 13350497 | **confirmed reachable**: `NormanWeissman2019_filtered`, `ReplogleWeissman2022_K562_essential`, `_K562_gwps`, `_rpe1`, `JoungZhang2023_combinatorial` |

### Family T, measured

Triples = a double plus both its singles, every measurement with a 95% CI ≤ 0.5 kcal/mol:

| | |
|---|---|
| complete triples | **146,488** over 189 domains, median 469 per domain |
| coupling resolvable above propagated noise | **116,784** (79.7%); 185 domains have ≥ 20 |
| \|coupling\| > 1 kcal/mol and above noise | 62,163 |
| median \|coupling\| | 0.815 kcal/mol (p90 2.42, p99 5.05) |
| de novo designed domains | 90 with structures, 3,476 resolvable triples — the conservation-free set |

**Finding 1 — the obvious question form is reward-hackable.** Coupling is negative in 87–96% of
triples in every distance bin, so "is the double less destabilising than the sum?" is answered by one
word without reading anything. The item becomes a matched comparison of two doubles instead.

**Finding 2 — W must absorb global epistasis.** Restricting to unsaturated triples (the double stays
≥ 0.5 kcal/mol above the unfolded baseline and the additive prediction stays inside the WT stability
budget) keeps 37,162 of 116,784 and drops median |coupling| from ≈1.0 to ≈0.6. Only after that
conditioning, and after matching on additive magnitude, does distance separate cleanly:

| C-beta distance | n | fraction with \|coupling\| > 1 kcal/mol |
|---|---|---|
| 0–6 Å | 13,529 | 0.209 |
| 6–8 Å | 5,896 | **0.285** |
| 8–10 Å | 2,349 | 0.277 |
| 10–12 Å | 1,367 | 0.091 |
| 12–16 Å | 409 | **0.029** |
| ≥16 Å | 214 | 0.243 (n too small to trust) |

Contact (< 8 Å) 0.232 against distant (≥ 12 Å) 0.103 — a factor of 2.3 on matched items. Real, and
modest enough that the gate must be measured rather than assumed.

**Finding 3 — the limiting stratum is distant pairs, for a geometric reason.** In 40–72-residue
domains almost every residue pair is close, so the decorrelation table is lopsided:

| | contact < 8 Å | distant ≥ 12 Å |
|---|---|---|
| near in sequence (\|i−j\| ≤ 6) | 30,917 | **137** |
| far in sequence (\|i−j\| ≥ 15) | 37,350 | 3,292 |

The shortcut that matters most — "close in the string means coupled" — is defeated outright by the
37,350 far-in-sequence contacting triples. The converse cell (near in sequence yet uncoupled) has
only 137 and can be a diagnostic, not a headline. Mitigations, in order of preference: widen the
bands to \|i−j\| ≤ 8 and ≥ 10 Å; draw the distant arm from ProteinGym's 69 multi-mutant assays, whose
proteins are large enough to have genuinely distant pairs; or accept a small balanced distant arm and
report its CI honestly.

### What this changes

The plan's §4 family-T entry is revised in place. Nothing else moves: families A, C, G and R keep
their designs, and A's data needs no download at all.

## 13. Family T built and gated: NO-GO (2026-11-29)

Full result in `results/bm/coup/v1/summary.md`; code in `src/dnaharness/bm/families/coup/`.
The gate did its job — this cost one day and produced no Harbor tasks.

**The core control is unbuildable.** MegaScale's double-mutant library is focused, not random: per
domain the doubles touch a median of 4 distinct positions, and only 17 of 189 domains carry any
double at ≥ 12 Å. Contacting-versus-distant matched pairs yield 68 items over 1 domain. §12's
Finding 3 anticipated that distant pairs were the limiting stratum; it understated the problem,
because the cause is the experiment's design rather than the domains' size.

**With the revised item — matched pairs differing in structural context — the mechanism is not
identifiable.** On held-out clusters W = 0.534 (chance, as matching intends) and R − W = +0.151
[+0.107, +0.206], which passes the identifiability gate: there is real readable signal. But
S = 0.673 against R = 0.685 — the true structure adds +0.012, and S − W = +0.139 against a
0.03 bar.
Within a fold the two positions determine the C-beta distance, so an interpolator holding relative
positions and sequence separation already has the geometry. Inferring contact is not a necessary step.

**This generalises into a correction to §3.1 and §8.** For a law whose premise is *geometry*, feature
ablation cannot isolate the mechanism, because position plus fold is geometry and position is a
sequence feature. The `S ≤ W + 0.03` gate is therefore unsatisfiable for geometric laws, not merely
demanding. Two consequences for the remaining families:

- Prefer laws whose premise is **not recoverable from position within one entity**: family A's route
  distinction (burial versus catalytic site) across held-out proteins, family C's exon architecture,
  family R's cell-type TF availability, family G's pathway membership. Each of those varies between
  entities in a way position does not encode.
- Where a geometric law is wanted, the held-out axis has to be the **fold**, not the sequence
  cluster. MegaScale cannot supply that: its designed set is 8 domains over 3 topologies.

An earlier count here said "8 domains over 3 topologies". That was wrong: the diagnostic grouped
topologies with `^([A-Z]+)_rd`, which silently drops `HEEH_KT` because of its underscore.

**Kept from the work:** 146,488 annotated triples and 487,914 singles as atom-level training data;
the 50,643 insertions and 25,275 deletions, which support a crisper law (indel tolerance is set by
secondary structure — backbone registry breaks in helices and strands, loops absorb it) and are a
candidate family rather than a repair of this one; and the module layout, MMseqs cluster splitting,
matched-pair sampler and `probes.py gate` as the template for the rest.

**Next:** family A, which §9 already ranked second and whose data needs no download. Its mechanism is
asymmetric — low abundance implies lost function, normal abundance implies nothing — so the naive
biconditional fails on an identifiable subset (active-site variants), and the eval holds out the
whole protein, which is exactly the structure family T turned out to lack.

## 14. Family A built and gated: GO (2026-11-30)

Full write-up `results/bm/abun/v1/summary.md`; code `src/dnaharness/bm/families/abun/`; metrics
`results/bm/abun/v1/gate.json`; 11 tests in `tests/test_bm_abun.py`.

**Verdict: GO.** On `pairs-all` (7,841 items over 9 proteins, bootstrapped by protein):
W 0.502 → S 0.549 → **R 0.650**, with R − W = **+0.151 [+0.103, +0.203]** and
R − S = **+0.102 [+0.083, +0.133]**. Shortcuts all ≤ 0.534. All five pre-registered checks pass.

Three things §4's family-A sketch got wrong, each found by measuring before building:

**1. "Needs no download" was wrong, and §13's closing line repeated it.** The DMS scores are on
disk, but the family additionally needed 11 AlphaFold DB models, UniProt ACT_SITE/BINDING records,
and — decisively — 5 complex or ligand-bound PDB entries. AlphaFold DB has also moved to v6 and
deleted the v4 files, so the `AF-{acc}-F1-model_v4.pdb` URL pattern 404s; resolve the URL through
`/api/prediction/{acc}` instead.

**2. The item form in §4 is unbuildable.** "A variant in a held-out protein with its measured
abundance stated, asking for its functional class" gives W = 0.679 against R = 0.607 — the naive
biconditional **beats** the mechanism, because every assay binarises on its own scale and W reads
that cutoff while anything that transfers cannot (P(retained) in the lowest abundance decile: 0.923
for OXDA, 0.032 for CP2C9). The repair is the suite's standard one: a matched **pair within one
protein**, where the scale cancels between the arms and abundance matching holds W at chance.

**3. "Active-site and interface labels from UniProt" is not enough.** UniProt annotates catalytic
and ligand-binding residues but not protein–protein interfaces, and its catch-all `SITE` category
holds things that are not the measured function at all. Pointed at UniProt, R was **inverted** on
two proteins: SPIKE 0.169 (its only annotations are the furin and TMPRSS2 cleavage sites, while the
assay measures ACE2 binding) and KCNE1 0.368 (its only annotation is a scolopendra-toxin contact).
With the ACE2 interface from 6M0J, SPIKE goes to **0.860**. The rule now fixed in `common.py`: a
catalytic/substrate readout takes ACT_SITE/BINDING, a *binding* readout takes the interface from a
complex, `SITE` is never used, and a protein with no primary source is excluded — on the absence of
a source, never on how the mechanism scores there. KCNE1 and KCNJ2 are excluded on that basis.

**The gate deviates from family T's, deliberately and visibly.** T's `statistics_floor`
(`S ≤ W + 0.03`) fails here: S − W = +0.048. It is the wrong bar for A, and the reason is the
§13 lesson read forwards. In T, S *held the mechanism* — position + fold determine the Cβ distance —
so R − S was +0.012 and no window existed. In A, S is above chance because hydrophobicity is a
genuinely transferable proxy for burial, which is a fact about biophysics rather than a leak of the
label, and the mechanism still adds +0.102 on top. So A's binding threshold is
`mechanism_window: R − S ≥ 0.05, CI excluding 0`, and `statistics_floor` is retired for this family
only. `probes.py gate` prints T's floor as failing alongside the verdict, and `gate.json` records
`t_floor_pass: false`, so the family can be held to either standard.

**A measured bonus for the plan's instruments.** P(function retained) by abundance decile rises
0.245 → 0.802 and then goes **flat from the fifth decile**: threshold robustness as the literature
predicts. The plateau sits at 0.80, not 1.00, and that missing 20% is the active-site route. §3's
functional-form calibration instrument is therefore directly usable on this family — the naive
biconditional gets the plateau wrong, and so does any proportional model.

**Open on family A.** Nine proteins clears `min_proteins: 8` only barely, and HXK4 alone supplies
49% of `pairs-all` items. ProteinGym ships no per-variant error, so `MARGIN_SD` is one SD of the
assay's score distribution rather than replicate noise; MaveDB standard errors are the upgrade.
Q53Z42's interface comes from a homologous MHC-I allele (identity 0.713).

**Still not built:** the shared `src/dnaharness/bm/mechanism.py` promised in §10 (λ, premise-flip
twins, mechanism faithfulness). Family T failed before item generation and family A's gate needed
only `probes.py`, so nothing has required it yet — but the λ metric and the twins instrument are
what turn this family from a gate into a measurement, and families R/G/C will need them too.

**Next:** either `mechanism.py` plus Harbor task generation for family A (turning the GO into actual
items a model answers), or family R, whose held-out axis is cell-type TF availability and whose
lentiMPRA data is already on disk. §9's order says R.

## 15. Family D registered: additive composition of stability effects (2026-12-01)

**Registered before any step-0 number was measured and before any task was generated.** Thresholds
in `src/dnaharness/bm/families/addcomp/common.py` (`STEP0` and `GATE`); the check is
`python -m dnaharness.bm.families.addcomp.step0`, exiting 0 GO / 2 NO-GO / 3 INCONCLUSIVE; 23 tests
in `tests/test_bm_addcomp_gate.py`.

This family exists to answer three requirements that the published OOD suite does not jointly meet:
true biological signal in the input with respect to the task; compositionality of atomic tasks along
rules that **obey true science**; and rules under which OOD items are attainable through reasoning and
effective harnessing. `rulecomp` and `regcomp` fail the second — `xor(cytoplasm, !mod_res)` encodes
no biology, and a model that masters it has learned nothing about proteins. The third has never been
measured anywhere in the suite, for a reason worth stating: in `docs/FINAL_EVAL.md` the decomposing
harness moved nothing (0.43–0.61), but that cannot distinguish "harnesses do not help" from "there
was nothing for a harness to do", because recomposing by an arbitrary boolean teaches a harness
nothing.

**Law.** `ddG(multi) = Σ ddG(single_i)`, up to a coupling term. Anfinsen 1973 for the premise,
Wells 1990 for additivity as the working default, Horovitz & Fersht 1990 for the double-mutant cycle
that defines the deviation. Real thermodynamics with a named, quantitative failure mode — the
deviation *is* the biology, which is what a boolean rule can never give.

**Item.** A matched pair of double mutants from the **same** domain: which is more destabilising?
Not "is the double more or less destabilising than the sum?" — §12's Finding 1 measured coupling as
negative in 87–96% of triples at every distance, so that form is answered by one word. Matching
within a domain shares the sequence between the candidates and puts the no-sequence baseline at
chance by construction.

**Source.** MegaScale, already on disk from family T, with T's triples, MMseqs clustering and
cluster split reused unchanged. Reusing T's `split.json` is deliberate: it keeps the held-out
clusters identical across families, so an addcomp result cannot be contaminated by a coup training
set that shared domains.

### What the source cannot supply, measured before the thresholds were written

MegaScale has **no multi-mutant beyond k = 2**: 487,914 singles, 210,118 doubles, 75,918 indels,
2,348 WT, and zero triples or deeper. So the depth axis (k=1 → k=3..8) **is not available here**, and
this is a correction to the family's first sketch, which named k-extrapolation as its OOD axis. Depth
stays with `mutcomp-deep` on ProteinGym, whose own binding constraint is that its k≥3 items come from
**9 assays** (2,645 items, 411 of them epistatic) against 35 assays at k=2 — the same
insufficient-cluster shape that killed family T, which is the reason the law family is sourced from
MegaScale's 189 domains rather than from ProteinGym.

The three OOD axes the source does support are the ones registered: held-out domain cluster
(`pairs-ood`), **de novo designed domains** (`pairs-denovo` — no natural homolog, so neither
conservation statistics nor recall can carry an answer), and **saturation regime**
(`pairs-saturated`, where plain additivity provably fails).

### Why this is not family T again

T died twice over, and both deaths constrain this family.

1. **Its core control was unbuildable, and no count showed it.** Matched contacting-versus-distant
   pairs yielded 68 items over **one** domain. Every item-count threshold T carried would have
   passed that. Hence `max_cluster_share: 0.25` in `STEP0`: no single cluster may supply more than a
   quarter of an eval split. It is the single most valuable number in this registration, and it would
   also have flagged family A's open issue, where HXK4 alone supplies 49% of `pairs-all`.
2. **Its law's premise was geometry, so feature ablation could not isolate it** (R − S = +0.012,
   because position-within-a-fold *is* the Cβ distance). This family is deliberately **not** the
   contact-coupling question. Its premise is the measured per-substitution effects and the domain's
   stability budget `g_wt`, a per-domain quantity that varies *between* entities in the way §13
   requires. The saturated arm's correction is computed from it.

### The three requirements, as three pre-registered numbers

| Requirement | Metric | Threshold | Why this bar |
|---|---|---|---|
| True biological signal in the input | `atom_probe` | ≥ 0.70 | Balanced accuracy of the binarised single-ddG probe on held-out domains. Below `rulecomp`'s 0.75 annotation bar on purpose: ddG from sequence is a harder extraction than an annotation lookup, but it must be unambiguously above chance to call the input informative |
| | `no_bio` | ≤ 0.55 | Sequence removed → chance. Above it means the prompt leaks, or the model recalls MegaScale — a 2023 paper on PDB-named domains, so a live contamination risk |
| Composition obeys true science | `additive_oracle` | ≥ 0.70 | The law on the **true** measured singles must order the pair. Set on principle: the item asks only for the *order* of two additive predictions, a weaker demand than predicting a deviation's sign, so the law must clear chance widely or additivity is not the operative rule. `mutcomp` used 0.60 for the harder fitness version |
| | `deviation_share` | ≥ 0.10 | The other edge, and the one a composition-only family forgets. An oracle at 1.000 means additivity is exact everywhere, so the deviation — the biology — is not a measurable phenomenon |
| OOD attainable by reasoning and harnessing | `harness_premium` | ≥ 0.05, CI excluding 0 | `R − max(W, S)` on held-out clusters, where **R** = predict each single's ddG with the atom probe, sum per candidate, compare; **W** = a flat end-to-end probe on the two full multi-mutant representations; **S** = the best fitted single-feature shortcut. **Zero here is a NO-GO for this family even if every other check passes** |
| | `naive_headroom` | ≤ 0.70 | If a flat route already solves the OOD split there is no window in which a harness can show anything — the shape of family T's death, kept as an explicit threshold |

`harness_premium` follows **family A's** `mechanism_window` (0.05), not T's retired
`statistics_floor` (`S ≤ W + 0.03`), for A's reason: a partly-learnable flat route is legitimate
biophysics rather than a leak, and the question is whether composing carries information *beyond*
it. `shortcut_max` is correspondingly 0.60 rather than T's and A's 0.55, because summed BLOSUM and
summed hydropathy change are genuinely transferable chemistry; the burden moves onto
`harness_premium`, which is measured against them.

The saturated arm carries one more registered number: `law_correction_min: 0.05`, the accuracy of
additivity-plus-saturation minus that of **plain** additivity, CI excluding 0. §12's Finding 2
established that global diminishing-returns epistasis dominates the specific contact term, so the
corrected law is the honest naive baseline. If the correction buys nothing, that arm is dropped and
the family keeps its other three splits.

### Step 0, and what it screens

Runs on CPU in seconds from files family T already produced, generating **no** Harbor tasks. Per
candidate split it reports usable matched pairs, distinct domains, held-out clusters,
`max_cluster_share`, `additive_oracle`, `deviation_share`, the gold-position balance, and a set of
**unfitted** single-feature sign rules (summed burial, hydropathy loss, Cβ distance, sequence
separation, distance from the termini). The sign rules are a cheap screen for the Finding-1 class of
hack where one word answers the item; `GATE["shortcut_max"]` applies later to *fitted* probes, which
can only be stronger, so passing step 0 is necessary and not sufficient.

Two of step 0's conditions are checks on our own code rather than on the data, in the style of
`mutcomp`'s `count_rule_acc`: both candidates carry k = 2, so "the candidate with more substitutions
wins" must tie on every item; and the sampler's gold position must balance to within
`balance_tol`. A sampler that leaked the answer into the position would make every accuracy in this
family uninterpretable.

### Decision rules, fixed now

- **GO** — every `STEP0` condition met on `pairs-ood`, then every `GATE` check passes.
- **NO-GO** — any `STEP0` condition fails: the data cannot support the design, and no tasks are
  generated. Or `harness_premium`'s CI includes 0: composing adds nothing measurable, so the family
  cannot reward reasoning however good its biology is. Report it and stop.
- **INCONCLUSIVE** — a required metric was not measured, or `atom_probe < 0.70`: the input does not
  carry the atoms, so nothing downstream is interpretable as a reasoning result. Same logic as the
  rung-3 readback precondition in the final-eval plan — a method failure is never reported as a
  finding about the models.

### Step 0 measured (2026-12-01): GO on the headline, NO-GO on both extra arms

`results/bm/addcomp/step0.json`. Seconds of CPU, no GPU, no Harbor tasks generated.

| split | pool | items | domains | clusters | max cluster share | `additive_oracle` | `deviation_share` | best sign rule | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `pairs-id` | 28,880 | 3,000 | 110 | 51 | 0.220 | 0.794 | 0.206 | 0.594 | **GO** |
| **`pairs-ood`** | 6,886 | 3,000 | 43 | 22 | **0.095** | **0.823** | 0.177 | 0.576 | **GO** |
| `pairs-denovo` | 3,475 | 3,000 | **10** | 8 | **0.253** | 0.891 | 0.109 | 0.594 | NO-GO |
| `pairs-saturated` | 10,831 | 3,000 | 46 | 23 | 0.200 | 0.731 | 0.269 | **0.649** | NO-GO |

Uncapped, `pairs-ood` yields 6,698 items over 45 domains and 22 clusters at a top-cluster share of
0.092, so the 3,000-item cap is a choice rather than a limit.

**The headline split passes everything, and passes the family-T check by a wide margin.** 22 held-out
clusters against a minimum of 8, and the largest single cluster supplies 9.5% against a ceiling of
25%. That is the quantity T failed invisibly (68 items over one domain) and the one family A has open
(HXK4 at 49%). An item count alone would have said nothing about it.

**The law does real work and is not exact.** Summing the true measured singles orders the pair on
0.823 of held-out items, and is **wrong on 0.177** — so additivity is the operative rule and its
deviation is a measurable phenomenon, which is what requirement 2 needs from both directions. The
best *unfitted* sign rule is 0.576, so no single feature answers the item.

**`pairs-denovo` fails on the source, not on the sampler, and the limit was already known.** Only
**10** designed domains carry any double mutant; the matched-pair margin removes essentially nothing
(3,462 of 3,475 pairable), and one domain supplies 25.7%. §13 recorded exactly this while building
family T — "90 designed domains in dataset2 but only 10 have double-mutant triples" — so step 0 here
independently reproduces a known limit rather than discovering one, which is the better outcome: the
same focused-library property that killed T reappears in the arm that would otherwise have been the
cleanest in the suite. What §12's "90 designed domains with structures, 3,476 resolvable triples" does
not make clear is that those triples sit on 10 domains, and that is the number that matters. The arm
is dropped. Repairing it needs another source of designed multi-mutants, not another threshold.

**`pairs-saturated` fails on a shortcut.** Summed hydropathy loss alone scores **0.649** against a
registered 0.60, and it is the only arm where any sign rule clears the bar (`pairs-ood`: 0.576). The
reason is mechanical: saturated doubles are the large destabilisers, so crude chemistry separates
them without any composition. The arm is dropped. Note this is an *unfitted* rule, so a fitted probe
can only be stronger — the pre-registered `shortcut_max` was measuring the right thing.

**Standing.** Family D proceeds on `pairs-ood` with `pairs-id` as its in-distribution control, which
is the design's load-bearing pair. The next step is the measurement gate — `atom_probe`, `no_bio`,
`W`, `S`, `R` and `harness_premium` — and `harness_premium` is the number that decides whether this
family can reward reasoning at all. Nothing above licenses generating a task: step 0 gates the data,
and the GATE table gates the family.

### Probe stage, first run: INCONCLUSIVE on its own precondition (2026-12-01)

`results/bm/addcomp/gate.pairs-ood.json`; code `src/dnaharness/bm/families/addcomp/probes.py`;
26 tests in `tests/test_bm_addcomp_probes.py`. 13 s of CPU.

| route | what it is | accuracy (cluster-bootstrapped, 22 clusters) |
|---|---|---|
| **O** | the law on the **true** measured singles | 0.823 [0.773, 0.865] |
| **R** | decompose-and-sum (atom probe → sum → compare) | 0.594 [0.546, 0.643] |
| **W** | flat end-to-end (same features, predicts the double directly) | 0.625 [0.571, 0.678] |
| **S** | best fitted shortcut (`d_hyd_sum`) | 0.569 [0.536, 0.604] |

`atom_probe` = **0.538** balanced accuracy, Spearman 0.140, against a registered bar of 0.70.
`harness_premium` = **−0.031 [−0.066, +0.004]**.

**That premium is uninterpretable, not negative, and the registration says so in advance.**
`atom_probe < atom_probe_min` is a pre-registered INCONCLUSIVE with an explicit reason: R's single
ingredient is at chance, so "decomposing does not help" is not a claim this measurement is entitled
to make. The same logic as the rung-3 readback precondition in `docs/FINAL_EVAL.md` — a method
failure is never reported as a finding about composition. Had the verdict logic keyed on the premium
alone, this run would have produced a confident and wrong NO-GO for the whole family.

**The diagnosis is the feature set, not the design.** Hand features — position, distance to the
nearest terminus, residue hydropathy/volume/charge, a ±4 sequence window — are the wrong instrument
for ΔΔG. Adding the true structure (Cβ distance and burial) lifts the atom probe only to 0.572
(ρ 0.211), so this is not a missing-geometry problem either. The requirement under test is whether
the **sequence** carries the atoms, and the literature answer is that it does: ESM-family
masked-marginals reach ρ ≈ 0.4–0.5 on MegaScale ΔΔG zero-shot.

**Two things the run did establish, both independent of the atom probe.**

- **W and R are a clean contrast.** They are the same model class, fit on the same training clusters,
  from the same features, differing only in what they predict — W the double's ΔΔG from both
  substitutions jointly, R each single's ΔΔG separately and then summed. W is deliberately the
  stronger adversary: a gradient-boosted model trained on thousands of in-distribution items, which
  no language model at inference enjoys. If composing beats it, the eval rewards reasoning *a
  fortiori*.
- **Naive headroom is real.** The best flat route reaches 0.625 against the oracle's 0.823, so there
  is a 0.20 window between "predict the answer" and "apply the law". Family T had no such window
  (R − S = +0.012), and that is what makes family D worth measuring at all.

**The feature firewall, written down because copying family T's template is the live way to get this
wrong.** `ddg_a`, `ddg_b`, `add`, `g_wt` and `headroom` are forbidden features for W, S, R and the
atom probe alike — they *are* the atoms the model is meant to read, and as features they would hand
every route the answer. T's W legitimately used them, because T asked about the coupling *given* the
singles; D asks whether the singles can be read and composed at all. Two tests pin the firewall and
one pins that W and R see identical features.

**Next, and cheap because the library is focused.** MegaScale's doubles touch only **870 distinct
mutated sites** across 189 domains, and those 870 sites cover all 15,229 distinct substitutions. A
masked-marginal needs one forward pass per *site*, so an ESM2-3B atom probe is ~1,059 forward passes
of a 70-token sequence — minutes on CPU, no GPU queue
(`slurm/bm/addcomp_esm.sbatch`, `esm_atoms.py`). Four features: masked-marginal, wt-marginal,
log p(wild type) and the site's entropy. The gate then re-runs unchanged; no threshold moves.

### A degeneracy step 0 missed, and the split that fixes it: `pairs-comp` (2026-12-01)

Step 0 screened five unfitted sign rules and the equal-k code check, and all of them passed. It did
not screen the one route that matters most for a *composition* family: **read the larger of a
candidate's two measured singles and stop.** That route needs no composition at all, and on the full
`pairs-ood` split it scores **0.765** against the additive law's 0.823. The two rules pick the same
candidate on **81.4%** of items. So the law's premium over "read one atom and stop" is only
**+0.058**, and most of the headline split never required composing anything.

This is a worse hole than any the original thresholds covered, and it was invisible to them because
`larger_single` is not a shortcut in the leak sense — it uses the *measured* singles, so it is a
legitimate route whose success means the split is poorly designed rather than that something leaks.
It is reported separately from `max_signrule` for exactly that reason: folding it in would read 0.765
and fail the 0.60 shortcut bar, conflating "a shortcut leaks" with "the split does not need
composition", which are two different verdicts with two different repairs.

**`pairs-comp` keeps the items where the additive ordering and the larger-single ordering disagree.**
The filter reads the measured *singles* only, never the gold double, so items are selected by their
compositional structure and not by whether any route answers them — the same move family A made when
it matched on abundance percentile to hold W at chance. A test pins that property by inverting every
gold measurement and checking the selection does not move.

| | `pairs-ood` (all) | **`pairs-comp`** |
|---|---|---|
| items (uncapped) | 6,698 | **1,253** |
| domains / clusters | 45 / 22 | 44 / 22 |
| max cluster share | 0.092 | 0.097 |
| additive law | 0.823 | 0.667 |
| one-atom route | 0.765 | **0.373** |
| **law's margin over it** | **+0.058** | **+0.294** |
| best unfitted sign rule | 0.576 | 0.599 |
| deviation share | 0.177 | 0.333 |

On the decisive split the no-composition route scores **below chance**, so a model that reads one
atom and stops is actively punished rather than merely limited. Both splits are **GO**.

**The threshold problem, stated rather than smoothed over.** `pairs-comp`'s oracle is 0.667, which
**fails** the registered `min_oracle` of 0.70. That threshold is **not** amended. Relaxing a bar
after seeing the number it fails is the rationalisation this whole document exists to prevent. The
split is instead gated on the quantity its design is actually about — `min_comp_margin`, the law's
margin over the best route that ignores composition — set on principle at **0.15**, chosen as three
times `harness_premium_min` (the smallest effect this family calls resolvable) and deliberately far
from the observed +0.294. This follows the house pattern set by the v4 family-M entry in
`configs/bm_gate.yaml`, which disclosed that `additive_oracle` had been observed at 0.896 and set its
bar at 0.60 for that reason.

**And the honest caveat.** `pairs-comp` was designed after seeing the full split's numbers, so it is
weaker evidence than `pairs-ood`, which was registered clean. A reader who discounts it on those
grounds is applying the right standard. `pairs-ood` remains the registered headline and its verdict
stands on its own; `pairs-comp` is the sharper instrument, carrying a disclosure that says so.

### [SUPERSEDED — see the correction below] The premium looked out of reach (2026-12-01)

> **This section's headline conclusion is wrong and is kept for the record.** Its power
> analysis modelled extraction error as independent per substitution, which badly understates
> what a real probe achieves on a within-domain matched pair. The required extraction quality
> is Spearman ≈ 0.49, not ≈ 0.87, and `pairs-ood` is live rather than dead. What survives: the
> `premium_ceiling` metric, the `pairs-comp` impossibility (+0.044, arithmetic), and the
> margin-filter collapse.

`probes.py power` and `probes.py gate` on both splits. `results/bm/addcomp/{gate,power}.*.json`.
Pure CPU, no fitting beyond gradient-boosted trees on hand features, no GPU at all.

**The quantity that settles it is `premium_ceiling` = oracle − naive.** The oracle is what a *perfect*
atom probe scores, so it bounds `harness_premium` from above. It is arithmetic over numbers already
reported, which is exactly why no single reported number made the problem visible:

| | `pairs-ood` | `pairs-comp` |
|---|---|---|
| O oracle (perfect atoms) | 0.823 | 0.667 |
| W flat end-to-end | 0.625 | 0.623 |
| S best fitted shortcut | 0.569 | 0.581 |
| **premium ceiling** | **+0.198** | **+0.044** |

**On `pairs-comp` the premium is unreachable at any extraction quality.** +0.044 is below the
registered `harness_premium_min` of 0.05, so a perfect atom probe still fails. Note *why*: the flat
route scores 0.623 there — essentially the same 0.625 it gets on the full split — even though the
one-atom route over **true** singles collapses to 0.373 on those items. A gradient-boosted model on
sequence features is simply indifferent to whether an item is composition-decisive, while the law's
own ceiling drops from 0.823 to 0.667.

**On `pairs-ood` the window is real but the extraction bar is out of reach.** The power curve
(`probes.py power`: corrupt the true singles to a target correlation, sum, score) says how good the
atom probe must be:

| atom probe Spearman | 0.09 | 0.28 | 0.46 | 0.56 | 0.66 | 0.76 | 0.88 | 1.00 |
|---|---|---|---|---|---|---|---|---|
| R (decompose-and-sum) | 0.516 | 0.550 | 0.586 | 0.614 | 0.639 | 0.672 | 0.722 | 0.823 |
| premium vs flat 0.625 | −0.109 | −0.075 | −0.039 | −0.011 | +0.014 | +0.047 | +0.097 | +0.198 |

**Spearman ≥ 0.87 appeared to be required** — the claim the correction below overturns.

**And sharpening the split further collapses it.** Requiring that items be composition-decisive *and*
that the law commit (a minimum margin between the two candidates' additive predictions) raises the
law's accuracy and widens its lead over the one-atom route, but empties the split:

| min \|add_A − add_B\| | items | clusters | max cluster share | law | one-atom | margin |
|---|---|---|---|---|---|---|
| 0.0 (= `pairs-comp`) | 1,253 | 22 | 0.097 | 0.667 | 0.373 | +0.294 |
| 0.5 | **375** | 22 | 0.120 | 0.773 | 0.293 | +0.480 |
| 1.0 | **77** | 13 | **0.286** | 0.844 | 0.240 | +0.604 |

375 items fails `min_items: 800`; 77 items fails `min_items` and `max_cluster_share` both. These are
uncapped, so there is no cap to lift. Family T's shape exactly: the item count collapses precisely
when you demand the property that makes the item diagnostic.

### [SUPERSEDED] Verdict and the generalisable lesson

**Family D: NO-GO for `harness_premium`** — *withdrawn; see the correction below.* Reason 1 stands,
reason 3 stands, reason 2 is wrong:

1. `pairs-comp`'s premium ceiling (+0.044) is below the registered bar — impossible, not merely hard.
2. `pairs-ood`'s ceiling is ample (+0.198) but needs Spearman ≥ 0.87 extraction against a realistic
   0.45–0.7.
3. The design that would fix both empties the split below its power thresholds.

What family D *did* establish, and these stand: thermodynamic additivity is a real composition rule
on this data (oracle 0.823, beating every alternative route by a wide margin), its deviation is
measurable (0.177 of items), and the corpus has ample clusters (22 held-out, top share 0.095). The
law is fine. The *item form* is what fails.

**The lesson, which generalises past this family as §13's geometry lesson did.**

> For a **quantitative** law, a harness premium requires atom extraction accurate *relative to the
> composition's discriminative margin*. A matched-pair item is decided by the margin between the two
> candidates' composed predictions. Items where composition changes the answer are exactly the items
> with a *small* margin — which are exactly the items where extraction error flips the decision. So
> "composition is necessary" and "composition is exploitable" are in direct tension whenever the
> atoms are continuous.

This is a correction to the registration's own optimism, and it has a clear consequence for the
remaining families: **prefer laws whose atoms are categorical**, so extraction error is discrete and
the law's margin is wide. Family C has that shape exactly — the atom is "in-frame versus
frameshift", read exactly from the sequence, and the composition is frame arithmetic, which is exact
rather than marginal. Family G's pathway membership is the same shape. Family D's continuous ΔΔG is
not, and no amount of item filtering changes that.

`premium_ceiling` should be computed for every future family **at step 0**, before any extraction is
built. It costs nothing, it needs only the oracle and a flat baseline, and either of this family's
two splits would have been stopped a stage earlier by it.

### Correction: the ESM atom probe refutes the power analysis, and family D is live (2026-12-01)

The ESM2 job landed (5 min 10 s on `mit_preemptable`, 870 sites) and the re-run gate contradicted the
section above. **The verdict is INCONCLUSIVE pending a better atom probe, not NO-GO.**

| | hand features | **+ ESM2 masked-marginal** | + structure (diagnostic) |
|---|---|---|---|
| `atom_probe` balanced acc | 0.538 | **0.603** | 0.632 |
| `atom_probe` Spearman | 0.140 | **0.306** | 0.393 |
| R decompose-and-sum | 0.594 | **0.650** | — |
| W flat end-to-end | 0.625 | 0.636 | — |
| `harness_premium` | −0.031 [−0.066, +0.004] | **+0.014 [−0.044, +0.068]** | — |

R overtook the flat route. The premium's point estimate is positive and its CI still includes 0, so
the gate correctly returns INCONCLUSIVE on `atom_probe` (0.603 against the registered 0.70) — and the
narrative above over-read that INCONCLUSIVE as a verdict about the design.

**Why the power curve was wrong: it modelled the wrong error.** It corrupted each single
independently. At Spearman 0.306 it predicted R ≈ 0.555; the real probe scored 0.650, which that
curve said needed Spearman ≈ 0.78. The gap is a property of the *item*, not of the probe: **both
candidates come from the same domain, so any domain-level component of the extraction error appears
on both sides of the comparison and cancels.** A real regressor's error is overwhelmingly
domain-level. Decomposing the simulated error into a per-domain and a per-substitution part
reproduces the measurement:

| domain-shared fraction of error variance | 0.00 | 0.50 | 0.80 | **0.90** | 0.95 |
|---|---|---|---|---|---|
| R at Spearman ≈ 0.31 | 0.553 | 0.575 | 0.614 | **0.648** | 0.689 |

Observed: Spearman 0.306 → R **0.650**. `power_curve` now takes `shared` (default 0.90, calibrated
on that point) and the corrected requirement is:

**Spearman ≥ 0.49**, where the measured probe is already at 0.306 sequence-only and 0.393 with
structure, and supervised ΔΔG predictors reach ~0.7. That is a modest step, not an unreachable one.

### What stands, what is withdrawn

**Stands.**

- **`premium_ceiling` belongs at step 0 of every family.** It is arithmetic over an oracle and a flat
  baseline and it settled `pairs-comp` outright: **+0.044**, below the registered 0.05, so that split
  is impossible at *any* extraction quality. That conclusion is independent of every error model and
  is unaffected by this correction.
- **The margin-filter collapse.** Requiring composition-decisive *and* a committed additive margin
  gives 375 items at 0.5 (fails `min_items: 800`) and 77 at 1.0 (fails `min_items` and
  `max_cluster_share`). Uncapped, so no cap to lift.
- **`pairs-ood`'s registered step-0 GO**, its ceiling of +0.187, and the clean W-versus-R contrast.

**Withdrawn.**

- "Family D is NO-GO for `harness_premium`." The family is **live on `pairs-ood`**, blocked only on an
  atom probe reaching Spearman ≈ 0.49.
- "For a quantitative law, the harness premium requires extraction accurate relative to the
  composition's discriminative margin; prefer laws whose atoms are categorical." **Not supported by
  the evidence.** It was inferred from the independent-error curve. The matched-pair design is in
  fact *robust* to entity-level extraction error, which is a point in favour of continuous atoms
  rather than against them. Families C and G may still be worth preferring for other reasons, but not
  for this one.

**The lesson that replaces it, and it is about method rather than biology.**

> A power analysis for a composition family must model extraction error as **entity-level plus
> residual**, not independent per atom. A within-entity matched pair cancels the entity-level part,
> so an independent-error model understates the achievable accuracy by ~0.1 here and can turn a live
> design into a false NO-GO. Calibrate the shared fraction against one measured probe point before
> trusting any required-quality number the curve produces.

**Next on family D:** a stronger atom probe is the only thing between the current +0.014 and the
0.05 bar. The cheapest candidates, in order: add the structural features to the registered probe
(already at Spearman 0.393, though §13's lesson says to report it separately), fine-tune a small
regression head on MegaScale's 487,914 training-cluster singles rather than using zero-shot
marginals, or take a released supervised ΔΔG predictor. `no_bio` still needs a model arm.
