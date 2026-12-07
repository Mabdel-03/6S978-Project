# RegMech dataset card (v0.1)

RegMech has two parts:

- **Empirical tracks (A, B, atomic, protocol sanity).** These use measured reporter activity from a published
  massively parallel reporter assay (MPRA) in primary human keratinocytes.
- **Controlled track (C).** This uses synthetic DNA. Its labels are rule executions, not measurements.

This card describes where the data come from, what was measured, how tasks are derived, and what the data cannot
support. Run instructions are in [README.md](README.md); the scoring and analysis protocol is in
[protocol.md](protocol.md).

## 1. Source and provenance

| Item | Value |
|---|---|
| Study | Kim et al. 2021, motif-pair scramble MPRA in differentiating primary human keratinocytes |
| Accession | GEO GSE158477 (series supplement + GSM4801404 sample files) |
| Files used | design table (`mpra.seqs.run-0`), barcode count matrix (`ggr.counts.raw.mat`), plasmid barcode counts, FASTA of inserts; `GSE158477_RAW.tar` holds the same three GSM files |
| Integrity | every file pinned by SHA-256 in `configs/regmech/source_kim2021.yaml`; a mismatch stops the build |
| Retrieval record | `source_manifest.json` (URL, bytes, SHA-256, retrieval time per file) |
| License / redistribution | GEO public deposit with no explicit redistribution license. Raw bytes are mirrored privately; only derived task records are distributed. |
| Motif databases | JASPAR 2024 CORE vertebrates non-redundant (CC BY 4.0) for solver-facing scanner facts and baseline features; HOCOMOCO v11 core HUMAN mono used privately, only to check the source's motif labels (not redistributed) |

The authors' position-weight-matrix (PWM) file (HOCOMOCO v11 plus lab-custom matrices, reclustered) is not public.
Each of the 38 motif names in the source is a cluster-representative PWM. It is not a binding call, and every
prompt says so.

## 2. Assay scope

- **Reporter.** Each library member is a 160 bp genomic insert, with motif windows scrambled or left intact,
  carried in a plasmid reporter with 10 barcodes per construct.
- **Samples.** RNA was sequenced at three timepoints of keratinocyte differentiation (days 0, 3, 6), with four
  biological replicates (b1–b4) each, plus one plasmid DNA library.
- **Design.** For a motif pair (A, B) in a genomic region, four states were synthesised:
  - `00`: wild-type;
  - `10`: A scrambled;
  - `01`: B scrambled;
  - `11`: both scrambled.
- **Inventory**, verified on the pinned bytes (gate G1):

  | Item | Count |
  |---|---|
  | Design rows | 96,080 |
  | Count rows | 95,216 |
  | GGR rows | 77,090 |
  | GGR constructs | 7,709 |
  | Pair families | 1,517 (79 pair labels over 38 motifs; 1,196 parent regions; 1,342 unique WT inserts) |
  | Pair-state sequences | 6,068 |
  | Triple families | 19 |
  | Null mutants | 1,489 |
  | Identity controls | 2 |
  | Overlapping-window families | 5 |

- **State mapping.** The design state is read from the per-motif scramble indices (rules R1–R4), which hold in
  1,517 of 1,517 families. Sorting by position would map the states correctly in only 734 families, so position
  is never used to infer a state.
- **No strict nucleotide-factorial family exists (0 / 1,517; gate G3).** The double scramble shuffles the union of
  both windows jointly, so in 1,469 families bases cross between windows. Every B result is therefore conditional
  on the realised scramble sequences: an interaction contrast is a property of these four actual sequences, not a
  clean A × B interaction. Prompts state that scramble realisations differ and that the actual sequences govern.
- **Motif label check** (private, HOCOMOCO).
  - Hits are found in the intended window for 15% (A) and 22% (B) of families.
  - Among those hits, 84.5% (A) and 91.8% (B) are disrupted by the scramble.
  - This misses the 0.90 target for role A, which limits only the motif-facts profile (decision
    D-MOTIF-VERIFY).

## 3. Sequence extraction

- **Inserts.** Each insert is sliced from the designed oligo at positions [16, 176), and the restriction sites are
  verified.
- **Excluded from the model channel.** Barcodes and adapters never reach a model.
- **Cross-checks.** The FASTA and plasmid tables agree with the design table on every row.
- **Joins.** Count rows are keyed `unique_id|example_id`. Both halves are checked, and 864 design rows with no count
  row are flagged `source_missing_row`.
- **Null mutants.** These are kept separate as measured off-target controls, of which 1,115 are clean. Their
  inherited metadata is never read.
- **Triples.** These stay in the grouping graph but are excluded from the main tracks.
- **Private identifiers.** `unique_id` encodes trajectory and grammar annotations, so it stays private. A string
  scan of every public task file enforces this (gate G4).

## 4. Normalisation (`benchmark_log_ratio_v1`)

For construct s, day t and replicate r, over a fixed barcode set K_s chosen on DNA only:

```
y_s,t,r = log2((R_s,t,r + 0.5) / N_t,r) - log2((D_s + 0.5) / N_D)        y_s,t = mean_r y_s,t,r
```

- **Totals.** Library totals N cover the whole deposited universe, with absent rows counted as 0 and no
  pseudocounts.
- **Pseudocounts.** One pseudocount is added per pooled construct.
- **DNA denominator.** This is the initial plasmid abundance, not integrated reporter DNA.
- **Stored terms.** The RNA and DNA terms are stored separately, so within-family contrasts cancel library
  offsets and cross-day contrasts cancel the DNA term exactly.
- **Not the author pipeline.** This is not the authors' DESeq2 rlog pipeline, which was not reproduced (decision
  D-AUTHOR-REPRO). The two pipelines carry different IDs and are never mixed.

Targets:

- **Interaction contrast:** ε = y11 − y10 − y01 + y00.
- **Hidden primitive in B_missing:** the double-scramble activity y11.
- **Bounded-loss constant:** c = 2.05. It is set as max(P95 of |ε| on train, 0.25), rounded up to 0.05.

## 5. Uncertainty

| Method | Use |
|---|---|
| `rep_cond_plasmid_moderated_v1` | primary: replicate-conditional SE of each contrast, moderated with a prior fit on train endpoints (d0 = 3.89, s0² = 0.368; median moderated SE(ε) on train 0.30) |
| `barcode_joint_boot_v1` | sensitivity: 2,000 joint barcode resamples (seed 1729), one shared DNA draw per resample |
| `unconditional_withinday_v1` | within-day intervals that include plasmid-count uncertainty |
| `crossday_unpaired_v1` | cross-day contrasts (the DNA term cancels exactly) |
| `cov_propagation_v1` | per-family 12 × 12 covariance (4 states × 3 days) for propagated contrasts |

Replicate reproducibility (gate G2):

| Day | Median pairwise Pearson |
|---|---|
| 0 | 0.71 |
| 3 | 0.83 |
| 6 | 0.78 |
| Median over days | 0.78 (pass) |

All four replicates are used on every day. A b1–b3 analysis is a registered sensitivity check, because the
authors dropped b4.

The release is **continuous-only**: `equivalence_margin_log2` is null, so no positive / negative / null class
labels are issued (decision D-CONTINUOUS-ONLY).

## 6. QC and attrition

Thresholds are calibrated without targets and frozen at the end of the pilot:

- barcode DNA ≥ 5;
- ≥ 3 barcodes per construct;
- construct DNA ≥ 100;
- replicate exclusion judged on controls only;
- zero RNA with adequate DNA kept as a valid inactive reporter;
- SE(y) > 1.0 flagged;
- pseudocount-dominated endpoints excluded.

| Step | Families | Components | Train / dev / eval families | Endpoints (family × day) |
|---|---|---|---|---|
| Pair families in source | 1,517 | 1,188 | 1,044 / 158 / 315 | 4,551 |
| − identity controls | 1,515 | 1,186 | 1,042 / 158 / 315 | 4,545 |
| − overlapping windows | 1,510 | 1,183 | 1,037 / 158 / 315 | 4,530 |
| Endpoints passing DNA QC | 1,461 | 1,148 | 1,001 / 152 / 308 | 4,383 |
| Not pseudocount-dominated | 1,461 | 1,148 | 1,001 / 152 / 308 | 4,383 |
| High-precision subset (sensitivity) | 1,153 | 949 | 789 / 114 / 250 | 2,191 |

The 4,383 eligible endpoints split into 3,003 train, 456 dev and 924 eval. Biological counts (families,
components) are always reported apart from task counts: one family yields up to three days and several conditions.

## 7. Split independence (`region_holdout_v1`)

- **Grouping.** Families are grouped into connected components. Two families share an edge if any of these hold:
  - they come from the same parent region;
  - their 1 kb hg19 feature intervals overlap;
  - any of their states match exactly or by reverse complement;
  - they are near-homologous: identity and coverage ≥ 0.90 / 0.90 (k-mer prefilter, local alignment in both
    orientations, cross-checked with MMseqs2), or they share a non-low-complexity exact 40-mer.
- **Assignment.** Components are assigned 70 / 10 / 20 to train / dev / eval (seed 1729), balanced on pair label:

  | Split | Families | Components |
  |---|---|---|
  | Train | 1,057 | 817 |
  | Dev | 160 | 132 |
  | Eval | 319 | 249 |

  These totals include triples.
- **Independence (gate G5).** There are 0 cross-split edges, and the largest component holds 0.65% of families.
  All 79 labels appear in train.
  - 24 families have an 80/80 homology link across splits. This is below the registered 0.90 threshold; they are
    flagged and analysed as a sensitivity subset.
- **Freezing.** The split was frozen and hashed before any outcome was used. Baselines, scale cards, moderation
  priors and the Markov backgrounds of the C track are fit on train only. The eval split is sealed in code until the
  eval release is frozen.
- **Pair holdout.** A secondary `pair_holdout_v1` (15 held-out pair labels, bridge components purged) is used only
  for baselines.

## 8. Selection bias and scope limits

- **Library selection.** The library was designed around motif pairs the authors had prioritised, using their own
  trajectory-specific motif calls in dynamic keratinocyte enhancers. These families are not a random sample of
  regulatory DNA. Results do not transfer to other cell types, other promoters, or genomic context outside the
  160 bp insert.
- **What y11 is.** It is the activity of one specific double-scrambled sequence. Model claims about "cooperation"
  or "binding" are out of scope: the assay measures reporter output, not occupancy.
- **Eligibility.** Eligible endpoints pass the DNA QC above. Endpoints with very low plasmid representation are
  missing by design. That exclusion depends on DNA only, never on RNA or targets.

## 9. The controlled C track (synthetic)

| Item | Value |
|---|---|
| Corpus | `controlled_v1`, generator-versioned, config-hashed; labels are rule executions over synthetic DNA |
| Backgrounds | 160 bp from a 3rd-order Markov model fit on 919 train WT inserts; rejected if any library pattern or one-mismatch neighbour occurs; never shared across splits |
| Patterns | 8 keratinocyte-relevant IUPAC patterns (AP-1, CEBP, KLF, TEAD, p63, GRHL, ETS, NF-κB) plus matched neutral patterns (Hamming ≥ 3 from every real pattern and its reverse complement) |
| Predicates | presence, orientation, order, window, spacing range, count ≥ k, cross-construct edit |
| Graphs | AND / OR / NOT / THRESHOLD / WSUM over 6 leaves, depth 1–4; canonical truth-table classes; held-out classes and held-out (predicate × operator) combinations appear only in eval |
| Matched sets | E0 base; E1 one 1–2 bp edit flips an essential atom; E2 sibling graph flips the output; E3 screened-off edit; E4 irrelevant edit (output unchanged) |
| Size | dev 300 sets (1,500 episodes) + 200 atoms-only; eval 600 sets + 400 atoms-only |

Audits (gate G8) all pass:

| Check | Result | Limit |
|---|---|---|
| Labels balanced in every cell | P(y=1) = 0.5 | ± 0.02 |
| Best shortcut reader | 0.524 | ≤ 0.55 |
| Order / position readers | 0.513 | ≤ 0.53 |
| DNA-only GBT | 0.507 | |
| Graph / context-only GBT | 0.500 | |
| Flat GBT on held-out structures | 0.506 | ≤ 0.70 |
| Composition-decisive eval sets | 53.7% | ≥ 30% |

Every episode is re-extracted from its final DNA by a global rescan, with zero mismatches.

## 10. Distribution and privacy

Each task directory contains only the public files `instruction.md` and `environment/inputs.json`, plus the
verifier, which is uploaded at scoring time. Gold values, hidden targets, source IDs and coordinates live in the
release's private `_meta/` directory:
- it is never mounted into a sandbox or given to a model adapter;
- episode IDs are HMAC-derived;
- the content hash of public files (`public_content_sha256`) is reproducible without the secret.
