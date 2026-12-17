# Where the data comes from, and how it becomes labels

Every measured label in Perturb-Eval is **recomputed by us from raw single-cell counts** of published experiments. We
never copy labels from a paper, with two deliberate exceptions: the legacy PerturbQA and PertReasonQA reference
tracks, which import published labels on purpose, for comparability. Everything is pinned:

- every file by revision, byte size and SHA-256;
- every transform by a config hash;
- every label table by a label-policy hash.

The per-source detail (receipts, inventories, field maps) is in [dataset_cards/](dataset_cards/). This page is the
map.

## 1. Sources

### 1.1 Measured perturbation screens (the prediction tracks)

| ID | Experiment | Locator (pinned) | Perturbation | Contexts | Feeds |
|---|---|---|---|---|---|
| **D02** | Replogle et al. 2022, *Cell*: genome-scale Perturb-seq | figshare 20029387 (author raw h5ad); scPerturb v1.4 copies are lineage-linked | CRISPRi (dCas9-KRAB) | K562 essential (day 6), K562 genome-wide / GWPS (day 8), RPE1 essential (day 7) | P03–P06, I02; joined for P01/P02 `baseline_profile` |
| **D03** | Nadig et al. 2025 (TRADE): essential-gene Perturb-seq | GEO GSE264667 (author raw h5ad) | CRISPRi | HepG2, Jurkat | P03–P06, I02; P01/P02 `baseline_profile` |
| **D04** | Norman et al. 2019, *Science*: combinatorial activation | scPerturb v1.4, Zenodo 13350497, `NormanWeissman2019_filtered.h5ad` | CRISPRa (dCas9-VP64/SunTag) | K562 | P03–P05 (singles), P07, P08 |
| **D05** | Adamson et al. 2016, *Cell*: UPR epistasis | GEO GSE90546, sample GSM2406677 (10X005), author 10x files | CRISPRi, triple-sgRNA vectors | K562 × DMSO / thapsigargin 100 nM 4 h / tunicamycin 4 µg/mL 6 h | P03–P05, M01, M02 |
| **D06** | Srivatsan et al. 2020, *Science*: sci-Plex3 chemical screen | scPerturb v1.4, `SrivatsanTrapnell2020_sciplex3.h5ad`; v1.0 is rejected (gene-annotation error) | 188 compounds × 10 / 100 / 1,000 / 10,000 nM | A549, K562, MCF7 at 24 h; A549 at 72 h | P03–P06, P09 |

Inventory after QC. "Arms" means primary arms passing QC, with at least 50 cells each.

| Store | Cells kept | Mapped genes (HGNC) | Arms | Matched control cells |
|---|---|---|---|---|
| D02 K562 essential | 310,385 | 8,490 | 1,830 | 10,691 |
| D02 K562 GWPS | 1,989,578 | 8,193 | 9,322 | 75,328 |
| D02 RPE1 | 247,914 | 8,720 | 1,604 | 11,485 |
| D03 HepG2 | 145,473 | 9,555 | 1,030 (about half the arms fail the 50-cell rule) | 4,976 |
| D03 Jurkat | 262,956 | 8,819 | 1,813 | 12,013 |
| D04 Norman | 91,168 | 25,765 | 232 (105 singles + 127 of 131 pairs) | 9,702 |
| D05 Adamson | 13,494 | 24,860 | 21 treated (7 genotypes × 3 treatments) | 911 / 1,002 / 1,214 per treatment |
| D06 sci-Plex3 | 762,795 | 42,022 (human only) | 2,423 (21 excluded, mostly cytotoxic at high dose) | 17,578 (plate-matched) |

Two sanity checks are built in:

- **Knockdowns lower their own target.** The CRISPRi target goes down in 98–99% of arms (D02/D03) and in 100% (D05).
- **Activation raises its own target.** Under CRISPRa (D04) the target goes down in only 1.9% of arms.

### 1.2 Derived question sets (reference and legacy tracks)

| ID | Dataset | Locator | Feeds | Caveat |
|---|---|---|---|---|
| **D01** | PerturbQA (Wu et al. 2025): DE / direction tables for K562, RPE1, HepG2, Jurkat and K562-Set, plus gene-set (GSE) annotations | `Genentech/PerturbQA` @ df2fe3a; Zenodo 14915313 | P01, P02, I01 | The labels are derived from D02/D03, so it is *not* an independent study. It is public, the whole legacy test set is `development_exposed`, and it is kept for comparability. |
| **D07** | PertReasonQA (3-way up / down / unchanged, with knowledge-graph paths) | HF `yiminggao618/PertReasonQA` @ 73ee605 | M04 | Its `no_path` prompt context is selected through a graph field (DR-018). It is public, so every item is `exposure_possible`. |

We checked the PerturbQA label encoding against our own measurements (the "B7" check). The legacy direction labels
agree in sign with our recomputed Δ in 99.6–99.98% of training rows. |t| separates DE from non-DE with AUROC
0.987–0.996.

### 1.3 Extended sources (built, not in any v0.1 release)

| ID | Experiment | Status |
|---|---|---|
| D08 | Replogle et al. 2020, *Nat Biotech*: direct-capture combinatorial CRISPRi/a (GEO GSE146194) | Stores, labels and class sufficiency built (GX-b, DR-031). No task release yet. |
| D09 | Jost et al. 2020, *Nat Biotech*: CRISPRi titration with mismatched guides (GEO GSE132080) | Built, with the knockdown-strength rule KD-1 frozen. Intended for P09t (intervention strength). |
| D10 | Parse Biosciences 10M PBMC cytokine screen | **`blocked_license`**: CC BY-NC, and the download sits behind a registration form |
| D11 | Tahoe-100M subset (HF `tahoebio/Tahoe-100M`, CC0) | Subset frozen from design metadata (rule R-D11-1: 183 drugs × 3 doses × 50 cell lines). Built. P10 still needs a ChEMBL audit of single primary targets. |

### 1.4 Reference knowledge (inputs and task construction, never labels)

| Resource | Version | Used for |
|---|---|---|
| HGNC complete set, gene groups, hierarchy | Locked snapshot (`raw/REF_HGNC`) | Gene ID normalization; the symbol tables shown to models; G03 family groups; I02 classes; knowledge-proximal panel genes; kNN / ridge features |
| Reactome pathways GMT | sha256 `6056fcd9…` | 50 hash-chosen leaf pathways for P05; three UPR branch programs for M01/M02; knowledge neighbours |
| MSigDB Hallmark | v2025.1, all 50 sets | P05 programs |
| Curated mechanism references | `configs/mechanism_refs/` with verbatim PubMed abstract quotes; frozen hashes, plus an LLM review overlay (DR-051) | M01 claim adjudication by the judges |
| Synthetic generator | `src/perturb_eval/synthetic/`, salted seeds | S01–S03 (no measured data) |

The locked HGNC table is current. Some symbols are therefore post-2025 renames: NCL appears as `NUCLEOLIN`, and HARS
as `HARS1`. Every gene is shown with its HGNC ID as well, so a model that knows the old symbol can still identify it.

## 2. From raw counts to a label

### 2.1 The estimand

For a condition *p* in context *c* and gene *g*:

```
z_ig   = log(1 + 10^4 · x_ig / library_i)                      per cell
Δ_pcg  = mean_{i in p} z_ig  −  mean_{i in matched control of c} z_ig
```

This is `mean_log1p_tp10k_delta`. It is a difference of mean log-normalized expression, **not** a log2 fold change.
The library size is the source's own count total: `UMI_count` for D02/D03 and `ncounts` for D04/D06; for D05,
the total counts of the GEO cellranger matrix. Each choice is cross-checked against row sums (DR-009).

The matched control is chosen per source:

| Source | Matched control |
|---|---|
| D02, D03 | All non-targeting cells of the same screen file (unstratified; gem-group stratification is a sensitivity analysis, DR-008) |
| D04 | All cells carrying non-targeting guide pairs, pooled |
| D05 | The two triple-non-targeting vectors, separately within each treatment (DMSO / thapsigargin / tunicamycin) |
| D06 | Vehicle cells on the arm's own two plates (plate-matched, DR-014); the context-pooled vehicle is a sensitivity analysis |

The screens are pooled and unreplicated, so every label is `inference_scope: conditional_screen`. Cells, not
independent cultures, are resampled. A label describes this experiment's captured cells. It does not claim
biological replication.

### 2.2 Intervals and four-state labels (policy `conditional_bootstrap_max_t_v1`, sha `3ab092a1…`)

1. Draw 2,000 cell bootstraps per arm (Philox-keyed, seed 20261206). Draw the shared control once per draw and reuse
   it across every contrast that uses it, so shared-control dependence is preserved.
2. Compute the bootstrap standard error per gene, with a floor of 0.005.
3. Take the 95th percentile of the maximum |standardized deviation| across the episode's query panel. This is the
   simultaneous critical value.
4. Form the interval [L, U] = Δ ± critical value × s.e.
5. Assign the state:

| State | Rule (ε = 0.10 primary; 0.05 and 0.20 are sensitivity labels) |
|---|---|
| `up` | L > ε |
| `down` | U < −ε |
| `equivalent_mean` | [L, U] ⊆ [−ε, ε] |
| `unresolved` | anything else: kept, reported, excluded from the score |

A gene is eligible in a context only if its control mean and its control detection rate are both at least 0.10, and
its bootstrap s.e. is not zero. A narrow interval around zero establishes equal **means**. It does not establish
equal distributions.

### 2.3 Family-specific constructions on the same machinery

| Family | Quantity | Construction |
|---|---|---|
| P04 | The whole Δ vector | Gold Δ and s.e. per gene. "Affected" = \|Δ\| − 3·s.e. > ε (pointwise). The target and its readthrough loci are masked. |
| P05 | Program activity | Per cell, the mean over members of (z − μ₀)/σ₀, with μ₀ and σ₀ from *all* control cells of the context. Effect = treated minus matched control. ε_prog = the 95th percentile of a control-only pseudo-arm null (0.018–0.053 by context; DR-055). Max-t is taken over all programs of the store. |
| P06 | Context contrast C = Δ_B − Δ_A | The two contexts are independent experiments, so the bootstraps are independent. ε_C = 0.15. `equivalent_mean` means *invariant*; a non-significant contrast is not invariant. |
| P07 | The double's Δ_AB | A P03-style label for the combination arm |
| P08 | Interaction I = Δ_AB − Δ_A − Δ_B | Joint draws, with the shared control entering once: I* = M*_AB − M*_A − M*_B + M*_0. ε = 0.10. |
| P09 | Per-dose labels; trajectory shape | The shape is a function of the four per-dose labels: `flat`, `monotone_increasing`, `monotone_decreasing` or `nonmonotone`. Any unresolved dose makes the shape unresolved. |
| M01/M02 | Activity of three UPR branch programs | As P05. ε_prog is 0.0350 under thapsigargin and 0.0336 under tunicamycin (DR-055). |
| I02 | HGNC gene-group membership | Curated annotation, not a measurement. The measured signature is an *input*. |
| S01–S03 | Exact values | Computed by the generator. S01 uses two independent exact oracles that must agree. |

### 2.4 Splits, panels and the public/private boundary

1. **Lineage first.** Before any split, we build a provenance graph. It covers reprocessed copies (scPerturb vs author
   files), near-replicate screens (K562 essential vs GWPS), derived QA rows (PerturbQA rows link to D02/D03) and
   combination membership. Hard components always stay together.
2. **Profiles** (`configs/splits/profiles.yaml`). Each profile assigns train, dev and test from metadata only, by
   grouped salted hash (70/15/15) or by explicit leave-group-out. Combination arms follow their targets in G02/G03.
3. **Panels.** For each episode, 48 genes are chosen without outcomes and split into two shards of 24. Of the 48, 16
   come from training responsiveness, 16 from knowledge neighbours of the target and the rest from control-expression
   deciles. The target and its readthrough constituents are excluded.
4. **Public build.** The public build cannot read private files (`forbid_private_reads`). Shuffling the private labels
   must leave every public byte unchanged.
5. **Support export.** Support measurements leave the private side only through `SupportPolicy(profile)`, which
   accepts TRAIN arms only, and are re-audited on disk.

### 2.5 Exposure inventory

- `derived/exposure/conditions.parquet` marks conditions consulted by earlier pilots or prompt iteration, at four
  levels: `condition_exact`, `target_exact`, `target_blanket` and `source_aggregate`.
  - D05 (Adamson) is development-exposed by construction (DR-007).
  - D01 is development-exposed as a whole.
- `configs/exposure/checkpoints.yaml` records, per model checkpoint and source, whether training on it is confirmed,
  possible or audited-not-known. The evidence is model cards, papers and publication dates.

[COMPOSITIONALITY.md](COMPOSITIONALITY.md) explains how both are used.

## 3. Integrity and reproducibility

- **Source lock** (`locks/sources.lock.json`). Each file has its URL or revision, bytes, SHA-256, the publisher MD5
  where one exists and a role: primary, lineage copy, cross-check copy or known-bad negative control. A mismatch is a
  hard stop.
- **Deterministic construction.** Outcomes and labels are BLAS-free, using exact fixed-point bootstrap sums. They were
  rerun byte-identically on Zen3, Zen5 and Sapphire Rapids nodes (DR-017).
- **Content-addressed artifacts.** Releases record Merkle hashes of public episodes, gold and assets. The verifier
  checks the episode hash before it scores.
- **Locked scorer.** Any change to `scoring/`, `schemas/` or `hashing.py` requires a scorer version bump. Gold is then
  regenerated, which proves that only the scorer version changed (`locks/scorer.lock.json`).

## 4. Where things live

The repository holds code, configs, schemas, locks and docs. No large or private data is committed. Runtime data is
under `PERTURB_EVAL_ROOT` (`/orcd/compute/bcs/001/mabdel03/perturb-eval`):

| Path | Contents |
|---|---|
| `raw/` | Pinned source files and reference resources |
| `canonical/` | CSR count stores per source |
| `derived/outcomes/`, `derived/labels/` | Δ / s.e. per condition × gene; private labels |
| `derived/splits/`, `derived/panels/` | Split manifests; label-free query panels |
| `derived/public_assets/v0.1.0/` | Control pseudobulks, program definitions, TRAIN support exports, I02 signatures |
| `derived/tasks/v0.1.0/<F>/` | `public/episodes.jsonl`, `private/gold.jsonl`, `index/meta.jsonl` |
| `releases/`, `harbor/` | Release manifests and rendered Harbor task trees |
| `runs/`, `reports/` | Prediction ledgers, verifier receipts, analysis outputs |

## 5. Licences in brief

| Source | Licence |
|---|---|
| PerturbQA data | CC BY 4.0 (its code is Genentech non-commercial and is not copied) |
| scPerturb copies (D02/D04/D06) | CC BY 4.0 |
| GEO sources (D03, D05, D08, D09) | Public, redistribution unresolved |
| PertReasonQA | MIT per its HF card |
| Tahoe-100M | CC0 |
| Parse | CC BY-NC (blocked) |
| MSigDB Hallmark | CC BY 4.0 |

Generated packages, predictions and private labels are never committed to Git.
