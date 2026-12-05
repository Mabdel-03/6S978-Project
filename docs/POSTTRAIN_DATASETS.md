# Post-training data for the OOD compositional-reasoning suite

Companion to [`docs/OOD_EVAL_SUITE.md`](OOD_EVAL_SUITE.md). The suite asks whether reasoning over a biological
input generalizes to compositions a model has never seen. This document proposes what to post-train on so
that a model *can* generalize there, without the training data ever containing the evaluation.

## The principle: train the pieces, evaluate the compositions

Every evaluation split is built from **in-distribution pieces** combined in a **held-out way**:

| Family | The pieces (train on these) | The compositions (never train on these) |
|---|---|---|
| B `rulecomp` (proteins) | single protein properties (location, sequence features); boolean operators; one level of composition over *training* property pairs | held-out property pairs; depth-2 rules; rules over two proteins |
| M `mutcomp` (proteins) | single-substitution fitness effects; one level of composition (doubles) | 3-8-substitution variants |
| R `regcomp` (DNA) | single-element activity in a cell type; two-element rules over *training* cell-type pairs | the held-out cell-type pair (K562 x WTC11); three-element (depth-2) rules |

A model that has learned the pieces and *how to compose* can, in principle, answer the held-out compositions.
A model that has only interpolated over the training compositions cannot -- that difference is what the suite
measures, and the post-training mix below is designed so that neither the pieces nor the composition skill
comes from the evaluation.

**Two kinds of training data, deliberately separated.** *Biological* pieces teach what the input means
(extraction). *Compositional* skill is best trained **outside biology entirely**, in text-only logic and
arithmetic, so that success on the held-out bio compositions is evidence of *transfer* of a reasoning skill to
a new domain, not of a bio-specific template. A model trained on both, and evaluated on their unseen
combination, is the experiment the suite is built for.

## What must never enter training

1. Any **evaluation protein, assay or element** -- or anything near one (disjointness criteria below).
2. Any **held-out composition**, on any protein: the held-out (location, feature) pairs under any operator or
   negation (`rulecomp`: listed in `R/bm/rulecomp/v3/splits.json` as `held_out_pairs`); the K562 x WTC11 cell-type
   pair (`regcomp`); variants with >= 3 substitutions (`mutcomp`).
3. Any **depth-2 rule, two-protein rule, or three-element rule**, on any protein or element. These are the
   structural OOD axes; one training example of the structure turns them into interpolation.
4. **BioReason-Pro-style protein-annotation training on the `rulecomp` eval proteins.** The eval proteins were
   chosen to be absent from BioReason-Pro's released post-training set (61% of an earlier, unfiltered eval set
   was in it); a new training mix must not reintroduce them.

## Disjointness criteria, and how to check a new dataset against them

| Family | Unit | Criterion the eval satisfies against every training unit | To screen external data |
|---|---|---|---|
| B | protein | no shared InterPro entry carried by <= 200 pool proteins; no shared exact sequence; absent from BioReason-Pro post-training | drop any protein whose InterPro entries intersect the eval proteins' *specific* entries (`splits.protein_split`), and any exact-sequence match. **Stricter, recommended:** MMseqs2 at 30% identity / 80% coverage against `R/bm/rulecomp/v3/splits.json:eval_proteins` (not run here: installing MMseqs2 was not permitted in the build session) |
| M | assay (wild type) | wild type < 30% local identity (BLOSUM62, alignment z >= 8 vs shuffled nulls) to every training wild type | align the new protein's sequence against `R/bm/mutcomp/v1/split.json:eval_assays` wild types with `build.py groups`' criterion; drop on any significant link |
| R | element | shares no 40-mer (either strand) with any training element | drop any element sharing a 40-mer with `R/bm/regcomp/v1/elements.jsonl` rows whose `side == "eval"` (`build.kmer_hashes`) |

These are the same functions the suite was built with, so a screen is a few lines of code, not a judgment.

## Family B (`rulecomp`, proteins): datasets

### B1. Built here: the in-distribution pieces (Harbor format, registered as `train`)

| Dataset | Items | What it teaches | Construction |
|---|---|---|---|
| `bm-rulecomp-train-atoms` | see `R/bm/rulecomp/v3/train-atoms.meta.json` | the 13 properties as yes/no questions on training proteins | balanced per property, per protein, per (property, covariate stratum) |
| `bm-rulecomp-train-flat` | see `train-flat.meta.json` | depth-1 rules over the *training* (location, feature) pairs | the same four invariants as the eval splits |

Both carry the same instruction format and the same `accept`/`reject` binary reward as the evaluation, so they
are directly usable for SFT (teacher traces) or RL (verifiable reward). `_meta/index.jsonl` stores every item's
`leaf_values` -- the true value of each property the criterion mentions -- which gives **process supervision for
free**: a reward or a filter can check that a chain of thought names the right property values, not only the
right final word.

### B2. General protein-annotation data (extraction, broader than the 13 properties)

| Source | What to take | Why it generalizes |
|---|---|---|
| UniProtKB/Swiss-Prot (reviewed), restricted to training families | subcellular location (all SL terms, not only the seven used here), sequence features (signal peptide, transmembrane, disulfide, glycosylation, modified residues, binding/active sites, domains), EC class -- **experimental evidence only** (`*_exp` fields), with negatives defined as absent at every evidence level, as in the suite | the suite's facts are a subset; training on the full property space teaches extraction without teaching the eval's specific vocabulary |
| DeepLoc 2.0 localization set (Swiss-Prot-derived, homology-partitioned) | multi-label localization on proteins passing the B disjointness screen | an established, curated localization benchmark with its own homology partitioning |
| SignalP 6.0 and DeepTMHMM training sets | signal peptides and transmembrane topology | the two sequence features most readable from sequence, with curated labels |
| GO annotations (EBI GOA), curated codes only (EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC) | GO term prediction and free-text function reasoning | the BioReason-Pro task; teaches function reasoning from the embedding |
| Mol-Instructions (protein-oriented instructions) | protein function and property instructions | instruction-following over protein inputs in natural language |

Screen every protein against the B disjointness criteria and the BioReason-Pro exclusion before use.

### B3. Compositional skill without biology

| Source | What it teaches | Maps onto |
|---|---|---|
| RuleTaker / ProofWriter (synthetic rule reasoning, depth 0-5) | applying stated rules, chaining, closed-world negation | flat and nested criteria |
| SimpleLogic (Zhang et al. 2022, "On the paradox of learning to reason from data") | propositional rule reasoning with controlled distribution shift -- built to show that models learn statistical shortcuts instead of the rules | exactly the shortcut the suite's balancing closes |
| FOLIO, LogicNLI | first-order natural-language logic | nested criteria in prose |
| CLUTRR, bAbI | binding facts to entities, multi-hop relations | the relational (two-protein) split |

Train these **at depth <= 2 and with entity binding**, so the *skill* of nesting and binding exists, but on
non-biological content -- the suite then tests whether that skill transfers to facts read from an embedding.

## Family M (`mutcomp`, mutational composition): datasets

### M1. Built here (registered as `train`)

| Dataset | Pairs | What it teaches |
|---|---|---|
| `bm-mutcomp-train-singles` | 18,156 | which of two single-substitution variants is fitter, on training assays |
| `bm-mutcomp-train-k2` | 15,261 | the same for double mutants, each with its two single-mutant parts as handles |

### M2. General variant-effect data

| Source | What to take | Notes |
|---|---|---|
| ProteinGym v1 single-substitution assays not in the M evaluation groups (148 single-only assays + the training groups' singles) | within-assay pairwise comparisons or z-scored regression | the same scale and conventions as the evaluation; screen wild types by the M criterion |
| Tsuboyama et al. 2023 mega-scale stability (776k curated measurements, 479 domains; HF `RosettaCommons/MegaScale`) | single and double ddG | a different phenotype (stability) and the largest clean single/double resource; drop domains homologous to eval wild types |
| MaveDB score sets | single-variant effect maps across many proteins | breadth across proteins and assay types |
| ClinVar / gnomAD missense (protein-level) | pathogenic vs benign | variant reasoning in a clinical frame; exclude eval proteins' genes |

**Never** include variants with >= 3 substitutions from any source: depth is the held-out axis.

### M3. Compositional skill without biology

Arithmetic aggregation and comparison (GSM8K-style problems; synthetic "sum k signed effects then compare"),
which is the composition the deep split asks for, in a domain where the effects are given rather than read.

## Family R (`regcomp`, regulatory DNA): datasets

### R1. Built here (registered as `train`)

| Dataset | What it teaches |
|---|---|
| `bm-regcomp-train-atoms` | "does element X drive high or low expression in cell type C?" on training elements, balanced per (cell type, GC stratum) |
| `bm-regcomp-train-pairs` | two-element rules over the seven *training* cell-type pairs (never K562 x WTC11 composed together) |

### R2. General regulatory-genomics data

| Source | What to take | Notes |
|---|---|---|
| Agarwal et al. lentiMPRA (the R source), training elements only | per-cell-type activity | already screened |
| Vaishnav et al. 2022 / DREAM 2022 yeast random-promoter expression | expression from random 80-mers | random sequences are novel by construction; a second organism and assay |
| de Boer et al. 2020 GPRA (GEO GSE104878) | expression in several carbon sources on one library | multi-condition facts on the same sequence |
| Nucleotide Transformer downstream tasks (promoter, enhancer, splice-site, histone-mark classification) | sequence-level regulatory facts | ChatNT's own instruction data covers these; screen by the 40-mer criterion |
| JASPAR 2024 motifs over genomic sequences | "does this element contain a motif for TF Y?" | the regulatory grammar that cell-type activity is built from |

### R3. Compositional skill without biology

The same entity-binding and nested-logic data as B3: the R composition splits are all multi-entity.

## A training curriculum that tests transfer, not memorization

1. **Extraction pieces** (B1/B2, M1-singles/M2, R1-atoms/R2), mixed across families.
2. **Text-only composition** (B3, M3), depth <= 2, with entity binding.
3. **One level of in-domain composition** (B1-flat, M1-k2, R1-pairs) -- optional; ablating it measures how much
   in-domain composition data the transfer needs.
4. Evaluate on every split. The diagnostic contrasts:
   - `atoms` vs `flat-id` vs `flat-ood`: does composition over seen facts generalize to unseen pairings?
   - `flat-*` vs `nested` / `deep` / `triads`: does it generalize to unseen depth?
   - `relational` / `pairs-*`: does it bind facts to the right entity?
   - composition consistency (does the model's rule answer equal the rule applied to its OWN atom answers?):
     separates a model that composes correctly over imperfect extraction from one that pattern-matches.

For RL, every item has a verifiable binary reward (`accept`/`reject`, or a candidate code) and `leaf_values`
for process rewards. The `atoms` splits double as the sub-call calibration set for a recursive harness: an RLM
that decomposes a criterion into one child call per property issues exactly an `atoms` question per call.
