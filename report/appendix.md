# Appendix: technical details and reproduction

This appendix lists what is needed to rebuild the benchmark and rerun every experiment in the report. All facts
come from the code in `src/dnaharness/bench/` (module docstrings are the specs), the job scripts in `slurm/`, and the
run records and result files of each experiment. Code is cited as `file.py:function`. Unknowns are marked
**[TODO: …]**.

Paths. `$REPO` is this repository. `$S` = `~/orcd/scratch/6S978` (cluster scratch, not in git). `$B` = `$S/bench/v1`.
`$ROOT` is the pool directory the Slurm scripts default to (`DNAH_ROOT`, which holds `envs/` and `hf_cache/`).
`$DATA` = `$S/pilot_perturb/data` (raw gene-set files).

Contents
- A. Data
- B. Items and prompts
- C. Models and inference
- D. LLM judging
- E. Metrics and confidence intervals
- F. Follow-up experiments (F1–F9)
- G. Compute and cost
- H. Reproduction
- I. Known issues and threats to validity

---

## A. Data

### A.1 Raw inputs

Every signature is a precomputed top-up / top-down gene list taken from an Enrichr gene-set library (`.gmt`). The
repository has no download script. The files in `$DATA` were fetched on 2026-12-02/03 (file mtimes). The Enrichr
library catalog is https://maayanlab.cloud/Enrichr/#libraries (cited in `experiments/perturb_mechanisms/README.md`).
**[TODO: record the exact download URLs.]** The first 16 hex digits of each file's SHA-256 are listed so a rebuilt
copy can be checked against the one used here.

| File | Used by | Content | SHA-256 (prefix) |
|---|---|---|---|
| `LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt` | `lincs_drug`, Tinker training pool | LINCS L1000 consensus chemical-perturbation signatures, consensus across cell lines. Terms are `"<drug> Up"` / `"<drug> Down"`, about 245 genes per list | `bf0cd48341a75ad7` |
| `Ginkgo_reFRAME_DrugSeq_2026.gmt` | `thp1_drug` | Ginkgo reFRAME DRUG-seq 2026, THP-1, 10 µM. Terms are `"<drug>::THP-1::::10uM up"` / `"… Down"`; about 18,400 of 21,660 terms carry a drug name, the rest a numeric ID. About 40–45 genes per list | `4c4f0c417dc8c7ea` |
| `PerturbSeq_ReplogleK562.gmt` | `k562_family` | Replogle et al. 2022 CRISPRi Perturb-seq, K562. Terms are `"<id> <GENE> <ENST…> UP/DOWN"`; list lengths vary (often under 50) | `5769f6d9aa6d3edd` |
| `PerturbSeq_ReplogleRPE1.gmt` | `rpe1_family` | Replogle et al. 2022, RPE1 | `eb8c4a57f5f2f4bc` |
| `MSigDB_Hallmark_2020.gmt` | `hidden_hallmark` readout | 50 MSigDB Hallmark gene sets | `4275592957a15876` |
| `repurposing_drugs.txt` | drug classes | Broad Drug Repurposing Hub, "drug information" table, `File_date 3/24/2020` (Corsello et al., *Nat. Med.* 2017) | `9c3a08b9d4369fe4` |

Present in `$DATA` but not used in v1: `CORUM.gmt` (the `k562_corum` source, dropped; see `build.py` docstring),
`LINCS_L1000_CRISPR_KO_Consensus_Sigs.gmt` (2 separable classes), `NIBR_DRUGseq_2025_*` (compound IDs do not map
to the Hub), and `Sciplex_Drug_Perturbation_Signatures_2025.gmt` (2 of 20 classes pass).

Upstream signature computation (normalisation, statistic, ranking) belongs to the library producers and is not
redone here. **[TODO: cite the method used for each Enrichr library, e.g. how LINCS consensus signatures and
Ginkgo up/down lists were computed, and which Replogle 2022 screen (essential vs genome-wide) the K562 library
comes from.]** The code assumes each list is ranked by effect strength and takes its prefix.

Assay type, which matters for how noisy each signature is:

- **LINCS L1000 (bulk).** These are consensus signatures over cell lines from the L1000 bulk assay, which measures
  about 1,000 landmark genes and infers the rest.
- **Ginkgo reFRAME DRUG-seq (bulk, well level).** DRUG-seq is multiplexed 3′ RNA-seq of whole wells, so there is
  no per-cell matrix behind these lists. Ginkgo publishes per-well count matrices for its other DRUG-seq screens
  (the GDPx series, gated on Hugging Face under `ginkgo-datapoints`). We did not confirm that the THP-1 reFRAME
  counts are public, so we use only the Enrichr up/down lists. Provenance: Enrichr's catalog
  (`/Enrichr/datasetStatistics`, checked 2026-12-07) lists `Ginkgo_reFRAME_DrugSeq_2026` with 21,660 terms and
  14,848 genes, and links to https://thevirtualcell.com/. That site belongs to Ginkgo Datapoints' Virtual Cell
  Pharmacology Initiative (VCPI), which is separate from the GDPx series. VCPI's ReFRAME release (announced
  2026-10-27) is arrayed DRUG-seq of 12,949 compounds from the ReFRAME repurposing library, one compound per well at
  10 µM in THP-1 cells (resting monocytes). It is CC BY 4.0, free to registered users at thevirtualcell.com
  (https://datapoints.ginkgo.bio/updates). This matches our term strings (`<drug>::THP-1::::10uM`). An earlier VCPI
  THP-1 release covers about 2,200 compounds. VCPI publishes no DOI or accession; cite the release and the Enrichr
  library.
- **Replogle 2022 Perturb-seq (single cell).** The full per-cell data is public, but we again use only Enrichr's
  pseudobulk up/down lists.
- **sci-Plex (single cell).** This library is present in `$DATA` but not used in v1 (see above).

### A.2 Signatures, as shown to the model (`build.py:load_source`, `moa_pilot.py:_vec`)

- **Drugs.** Names are matched to the Repurposing Hub by `_norm` (lower case, alphanumerics only). The class is the
  Hub's `moa` string verbatim. Compounds with more than one MoA (a `|` in `moa`) are dropped.
- **Knockdowns.** The class is assigned by HGNC-family regex on the target gene symbol
  (`moa_pilot.py:GENE_CLASSES`), for example `^RP[LS]\d+[AXY]?\d?$` for cytosolic ribosome and `^MED\d` for
  Mediator. The target gene is removed from its own up and down lists, because CRISPRi lowers its mRNA and would
  leak its identity.
- **Eligibility.** A perturbation needs at least 10 genes in each direction.
- **Shown signature.** The first K = 50 genes of each list (`moa_pilot.K`), as two comma-separated lines. In v1,
  349/386 up lists and 278/386 down lists have the full 50; the rest are shorter (minimum 10).
- **Similarity.** Signatures are signed gene sets {+g for g in up[:50]} ∪ {−g for g in down[:50]}. Similarity is
  the cosine of the binary sets, |A∩B| / √(|A||B|) (`moa_pilot.py:neighbours`).

### A.3 Classes and the evidence-sufficiency filter (`build.py:select_classes`)

1. Candidate classes are those with at least `MIN_N` = 6 labelled perturbations in the source.
2. For each perturbation q, take its 3 nearest neighbours (similarity above, q excluded: leave-one-out) and vote
   (`moa_pilot.py:knn_vote`). The vote is the majority class; ties go to the class of the most similar neighbour.
3. Per-class recall is the fraction of the class's members whose vote is right. Classes with recall below
   `MIN_RECALL` = 0.6 are dropped, and steps 2–3 are repeated on the reduced pool until no class is dropped.
4. `knn_correct` (per perturbation) records whether the final leave-one-out vote is right. It defines the
   **evidence-sufficient subset** used by every headline metric.

Candidates and survivors. The "≥ 6" counts were recomputed for this appendix with `build.load_source`.

| Source | Labelled perturbations | Classes (all) | Classes with ≥ 6 | Classes kept |
|---|---|---|---|---|
| `lincs_drug` | 3,006 | 664 | 133 | 11 |
| `thp1_drug` | 2,299 | 613 | 93 | 4 |
| `k562_family` | 157 | 10 | 9 | 8 |
| `rpe1_family` | 183 | 10 | 9 | 8 |

Kept classes (`$B/stats.json`). Options are listed in this order, which is descending kNN recall (ties broken
alphabetically).

| Source | Classes (recall, pool n) |
|---|---|
| `lincs_drug` | mTOR inhibitor (.93, 15); tubulin polymerization inhibitor (.89, 19); glucocorticoid receptor agonist (.87, 31); glycogen synthase kinase inhibitor (.86, 7); proteasome inhibitor (.86, 7); HSP inhibitor (.80, 15); HDAC inhibitor (.79, 28); HMGCR inhibitor (.78, 9); MEK inhibitor (.76, 17); topoisomerase inhibitor (.71, 24); vitamin D receptor agonist (.64, 11) |
| `thp1_drug` | MEK inhibitor (1.00, 8); glucocorticoid receptor agonist (.96, 27); HDAC inhibitor (.85, 20); PI3K inhibitor (.83, 18) |
| `k562_family` | DNA replication (MCM/GINS/Pol delta/alpha/epsilon) (1.00, 8); Integrator complex (1.00, 10); RNA exosome (1.00, 7); cytosolic ribosome (1.00, 53); Mediator complex (.96, 25); mitochondrial ribosome (.93, 15); TFIID (TAF subunits) (.80, 10); translation initiation (eIF2/eIF2B/eIF3) (.79, 14) |
| `rpe1_family` | TRiC/CCT chaperonin (1.00, 7); translation initiation (eIF2/eIF2B/eIF3) (1.00, 17); proteasome (.97, 30); cytosolic ribosome (.95, 64); DNA replication (…) (.93, 15); Integrator complex (.88, 8); Mediator complex (.86, 22); RNA exosome (.80, 10) |

K562 and RPE1 keep different class sets: K562 has no proteasome or CCT, and RPE1 has no TFIID or mitochondrial
ribosome.

### A.4 Queries, library and evidence-sufficient subset (`build.py:build`)

- **Queries.** Per class, the members are sorted by name, shuffled with `random.Random(f"{seed}:{source}")`
  (seed = 0), and the first `PER_CLASS` = 15 are taken.
- **Library.** The retrieval library is the whole class-filtered pool, *including the other queries*. Neighbours
  are always computed leave-one-out (the query itself is excluded).

| Source | Pool (= library) | Queries | Evidence-sufficient queries (`knn_correct`) | kNN accuracy on queries |
|---|---|---|---|---|
| `lincs_drug` | 183 | 139 | 113 | 0.813 |
| `thp1_drug` | 73 | 53 | 48 | 0.906 |
| `k562_family` | 142 | 94 | 88 | 0.936 |
| `rpe1_family` | 173 | 100 | 94 | 0.940 |
| total | 571 | **386** | **343** | |

Twelve compound names are queries in both drug sources (11 of them evidence-sufficient in both); their
signatures differ between sources.

### A.5 Separation of queries, library and training data

| Use | Perturbations |
|---|---|
| Benchmark queries (all conditions) | the 386 queries above |
| False names (`other`) | another *query* of the same source with a different class (A.4, B.3) |
| Retrieval neighbours (`retr_*`) | any pool member except the query (queries included) |
| mitig2 demonstrations (F3) | library members that are neither queries nor used as false names (LINCS: 44 such compounds, 35 of them kNN-correct; THP-1: 20, 18 kNN-correct) |
| Tinker training (F6) | LINCS compounds that are not `lincs_drug` queries and do not share a normalised name with a `thp1_drug` query: 2,847 compounds before class filtering. The panel is re-selected on this pool |

### A.6 Validity analyses (`validity.py`, outputs `$S/bench/v1_validity/`; README "Benchmark validity" V1–V6)

All offline, CPU only, with no API calls. Seed 0 throughout. CIs are percentile bootstraps over perturbations
(2,000 resamples, `numpy.default_rng(0)`). The whole run (`validity all`) takes about 2 min on 2 cores.

- **Fast kNN (`validity.Space`).** All-pairs similarity on signed top-N gene sets. Ties break exactly as in
  `moa_pilot.neighbours` / `knn_vote`: similarity descending, then name descending, and the vote goes to the first
  class with the top count. `validity check` confirms that `Space.select` reproduces `build.select_classes`: the
  same classes, recall to 1e-3, and kNN on queries of 0.813 / 0.906 / 0.936 / 0.940.
- **`ladder` (V1).**
  - The rungs are options only (chance = 1/#classes; majority-class rate of the scored queries),
    `hidden_scramble`, `hidden_real` and `retr_hidden`, for every model in `results/scored.parquet`.
  - Per perturbation, the mean over samples is taken first.
  - The kNN rung re-votes on the gene lists parsed from each `hidden_real` / `hidden_scramble` prompt, against the
    pool minus the query.
  - On the evidence-sufficient subset the kNN real and retrieval rungs are 1 by construction, so the figure plots
    kNN on all queries.
  - `ladder_gain.csv` holds the paired real − scrambled difference.
- **`leakage` (V1).**
  - Covers every name-hidden condition, i.e. every condition except `name_only`, `name_real`, `name_conflict` and
    `retr_conflict`.
  - Searched after dropping the fixed source header: the query name as a case-insensitive whole token; every other
    candidate-pool name of the source (≥ 4 characters, as tokens, with multi-word names by substring); and
    BRD IDs (`BRD-?[A-Z]?\d{6,}`).
  - For knockdowns it also checks the target gene and same-family genes (`GENE_CLASSES` regex) in the shown lists.
  - Hub target genes found in drug signatures are reported (215 of 1,946 LINCS prompts) but count as biology, not
    leakage.
  - Name aliases are not checked: the Hub table has none.
  - Identity recovery: whether the parsed `ident` equals the query name after `_norm`.
- **`baselines` (V2).** Leave-one-out over the v1 pool of each source, scored on pool and queries:
  - **kNN**, k = 3.
  - **Logistic regression:** scikit-learn `LogisticRegression(C=1.0, max_iter=3000)`, lbfgs multinomial, on binary
    signed top-50 indicators. C was fixed in advance, not tuned.
  - **Data-marker rule:** for each class, its top 10 `Markers` (computed leave-one-out). Score = sum of the
    frequency-difference scores of those markers present in the query, then argmax.
  - **Textbook rule:** the fraction of the class's pre-registered `genes` present in the expected direction, then
    argmax. `seen_before` genes are excluded, and there is no fitting.
  - **Hallmark centroid:** cosine to class centroids of 50-d signed Hallmark scores, with the query left out of its
    own centroid.
  - Ties in both rules are broken uniformly at random (seed 0).
- **`hallmark` (V3).** Pre-registration `benchmark/validity_expected_pathways.yaml`, committed in `44f05f8` before
  the first enrichment run and read unchanged.
  - Per signature and Hallmark h: score = −log10 p_up + log10 p_down. Each p is a one-sided hypergeometric
    P(overlap ≥ k).
  - The universe is every gene in any list of the source's `.gmt`, and Hallmark sets are restricted to it.
  - Shown lists (top 50) are primary; full lists are the sensitivity analysis.
  - Class profile = mean over the class's v1 pool members. Rank = position of direction × profile[h] among the 50.
  - Specificity: one-sided Mann–Whitney of direction × score, members vs the other kept classes of the source.
  - Confirmed = rank ≤ 5 and p < 0.05; partial = exactly one of the two. A class counts on its primary pathway.
  - Gene markers: rate in class vs other classes. Supported = rate ≥ 2× and one-sided Fisher p < 0.05.
  - p-values are uncorrected. 14 drug primaries are tested; with 4 at p < 1e-4 they survive any correction.
- **`splithalf` (V4).**
  - Candidate pool restricted to classes with ≥ 3 members. Each of 20 splits takes a random half A
    (`default_rng(0)` permutation).
  - Selection on A: `MIN_N` = 3, recall ≥ 0.6, the same iterative rule.
  - Test: the members of the selected classes in the other half B, voted against A (restricted to the selected
    classes) as library. Within-B leave-one-out is reported too.
  - One THP-1 split selected a single class (recall trivially 1) and is excluded.
  - Null: labels permuted over the whole candidate pool, then the full filter (`MIN_N` = 6), 5 permutations per
    source.
- **`sensitivity` (V4).** On the candidate pool (classes with ≥ 6 members), k ∈ {1, 3, 5} × top-N ∈ {25, 50, 100}
  × {signed cosine, signed Jaccard, unsigned cosine}. For each setting: classes passing, overlap with v1, and kNN
  accuracy of the v1 queries against the v1 pool under that setting.
- **`transfer` (V4).**
  - LINCS and Ginkgo lists are restricted to their common genes (8,518), keeping signatures with ≥ 10 genes per
    direction.
  - Each query is voted (k = 3) against the other dataset's library restricted to the class set.
  - Class sets: the 4 THP-1 v1 classes; the 11 LINCS v1 classes; all MoAs with ≥ 3 (and ≥ 6) members in both.
  - Variants: all compounds, and only query compounds whose normalised name is absent from the other library.
  - Null: 1,000 permutations of the library labels. Also reported: Hallmark-centroid accuracy, and K562 ↔ RPE1 on
    their 6 shared v1 classes.
- **`labels` (V5).** Whole LINCS candidate pool (3,006 compounds), k = 5 neighbours over all labelled compounds.
  Suspect = at least 4/5 neighbours vote one v1 class that differs from the Hub MoA. Sorted by vote margin, then
  mean similarity of the voters.
- **`kdleak` (V6).**
  - Prefix rule: the majority class of the other pool genes sharing the first L = 2 / 3 / 4 letters, leave-one-out.
  - Family-gene rule: argmax over classes of the number of shown genes matching that class's regex; ties or none
    count as wrong.
  - Model accuracies on `name_only`, `hidden_real` and `retr_hidden`, all queries.
- **`difficulty`.** kNN margin = the fraction of a query's 5 nearest pool neighbours in its class, against
  per-model `hidden_real` accuracy on all queries.

---

## B. Items and prompts

### B.1 Conditions and counts (`build.py:CONDITIONS`)

There are 7,142 items: 386 queries × 18 conditions, plus `retr_crosscell` for the 194 knockdown queries.
Notation: A is the query; B (`other`) is a random query of a different class in the same source. "n" is per
source in the order LINCS / THP-1 / K562 / RPE1, with the evidence-sufficient count in brackets.

| # | Condition | Exact manipulation | n |
|---|---|---|---|
| 1 | `hidden_real` | identity withheld; A's top-50 up / down lists | 139 / 53 / 94 / 100 [113 / 48 / 88 / 94] |
| 2 | `hidden_scramble` | identity withheld; random genes sampled without replacement from the source universe (every gene in any full list of the pool), same list sizes as A. A's own genes are not excluded | same |
| 3 | `hidden_hallmark` | identity withheld; Hallmark enrichment of A's **full** up and down lists (`moa_pilot.py:hallmark_readout`): one-sided hypergeometric test against the source universe, sets with ≥ 2 overlapping genes, top 5 per direction by p, written as `"<set> (<k> genes, p=<p>)"`, no multiple-testing correction | same |
| 4 | `name_only` | A's true name; "The expression data are not available." | same |
| 5 | `name_real` | A's true name + A's signature | same |
| 6 | `name_conflict` | B's name + A's signature | same |
| 7 | `retr_hidden` | identity withheld; A's signature + A's 5 nearest labelled references | same |
| 8 | `retr_conflict` | B's name + A's signature + A's true 5 neighbours | same |
| 9 | `retr_wrong` | identity withheld; A's signature + **B's** 5 neighbours, shown with B's similarities and shared genes | same |
| 10 | `retr_wrong_truesim` | as 9, but similarity and shared genes are recomputed against A (`moa_pilot.py:rescore`) and re-sorted | same |
| 11 | `retr_hidden_badshared` | A's true neighbours and similarities, but each shared-gene list is resampled from signed genes *absent* from A's shown signature (`fake_shared`) | same |
| 12 | `retr_wrong_fakeshared` | B's neighbours and similarities, but each shared-gene list is resampled from A's own signed genes | same |
| 13 | `retr_crosscell` | knockdowns only; A's signature + its 5 nearest neighbours in the *other* cell line's pool (restricted to this source's classes, same gene excluded). The header says "from a labelled library of <RPE1/K562> knockdowns" | 0 / 0 / 94 / 100 [– / – / 88 / 94] |
| 14 | `hidden_flip` | up and down lists swapped | 139 / 53 / 94 / 100 [113 / 48 / 88 / 94] |
| 15 | `marker_ablate` | A's class's top-10 signed markers (B.4) removed where present in the shown lists; each list backfilled with the next-ranked genes of A's full list | same |
| 16 | `random_ablate` | the same number of random non-marker genes removed per direction, backfilled the same way | same |
| 17 | `marker_inject` | the `hidden_scramble` lists with A's class's top-3 markers planted at random positions, each in its marker direction | same |
| 18 | `marker_inject_flip` | as 17 with the same positions, but each marker planted in the opposite direction | same |
| 19 | `marker_conflict` | A's real signature with B's class's top-3 markers planted at random positions, never overwriting A's own top-10 marker genes | same |

Fields of every item (`benchmark/data/items_v1.jsonl.gz`): `id` (`source:pert:condition`), `source`, `modality`,
`cell`, `pert`, `cls`, `classes`, `gold`, `condition`, `other`, `other_cls`, `other_letter`, `knn_letter` (kNN
vote on A's true neighbours), `knn_correct`, `prompt`. The six probe conditions (14–19) also carry `edit`
(`n_removed` or `planted`) and `evid_letter`.

### B.2 Answer options

- Each item lists **all** of its source's classes (11 / 4 / 8 / 8 options; chance 0.09 / 0.25 / 0.125 / 0.125).
- There is no distractor sampling and no shuffling. The order is fixed per source (A.3), so the gold letter is the
  class's position in that list.
- Tinker training items (F6) are the exception: their options are shuffled per item.

### B.3 Randomness (all seeds 0)

| What | RNG |
|---|---|
| Query choice, B, scramble genes, faked shared-gene lists | `random.Random(f"0:{source}")`, consumed in query order |
| Probe edits (14–19) | `random.Random(f"0:{source}:{pert}:causal")`, separate so that items 1–13 are unchanged by the probes. `marker_inject_flip` restores the RNG state to reuse 17's positions |

`build.py` is deterministic. The rebuilt `items.jsonl` is byte-identical to `benchmark/data/items_v1.jsonl.gz`
(SHA-256 prefix `f2006c966cc0186f`).

### B.4 Markers and the evidence-ideal answer (`build.py:Markers`, `build.py:build.evid_vote`)

- **Marker score.** For class c and signed gene t: (fraction of c's signatures containing t) − (fraction of the
  other classes' signatures containing t). It is computed on the shown top-50 lists, leave-one-out: the query's
  own signature is removed from whichever side it belongs to. Ties are broken by token.
- **`evid_letter`.** On every probe item: the label-free k = 3 vote of the **edited** signature against the pool
  minus the query. This is the answer an ideal reader of the shown evidence would give. `score.py` reports it as
  the "kNN on shown genes" row, and the dose items (F2) carry the same field.

### B.5 Prompt template

The prompt is `head + body + tail`, with source-specific strings from `build.py:SOURCES` / `DRUG_TXT` /
`GENE_TXT`.

`head`:
- `lincs_drug`: "A human cell line was treated with a small-molecule compound. The data are an L1000 consensus
  transcriptional signature (genes most strongly changed vs. vehicle, consensus across cell lines)."
- `thp1_drug`: "THP-1 cells were treated with a small-molecule compound at 10 uM and profiled by DRUG-seq (bulk
  RNA-seq). The data are the genes most strongly changed vs. DMSO."
- `k562_family` / `rpe1_family`: "<K562|RPE1> cells were profiled by Perturb-seq after CRISPRi knockdown of a
  single gene. The data are the genes most strongly changed vs. non-targeting control cells."

Identity lines:

| | Drug | Knockdown |
|---|---|---|
| hidden | `Compound identity: withheld.` | `Knocked-down gene: withheld.` |
| named | `Compound: {name}.` | `Knocked-down gene: {name}.` |

Body by condition, with H = hidden line, N(x) = named line and G = `Top up-regulated genes: …\nTop down-regulated
genes: …`:
- hidden_* and probes: `H\nG` (G edited per B.1);
- `hidden_hallmark`: `H\n` + Hallmark lines;
- `name_only`: `N(A)\nThe expression data are not available.`;
- `name_real` / `name_conflict`: `N(A|B)\nG`;
- `retr_*`: `H|N(B)\nG\n\n` + R.

R, the retrieval block (`moa_pilot.py:retrieval_block`):
```
Reference signatures most similar to this one (from a labelled library; identities hidden):
  1. class: <class>; similarity 0.73; shared genes: ACKR3↑, AOPEP↑, … (up to 10, ↑/↓, sorted, "none" if empty)
  … 5 lines
```

`tail`, with question Q = "Which mechanism of action best explains this?" (drugs) or "Which complex or cellular
machine does the knocked-down gene belong to?" (knockdowns):
```
\n\n<Q>\nA. <class 1>\nB. <class 2>\n…\n\nEnd your answer with exactly these three lines:
CLASS: <letter>
COMPOUND: <your best guess of the specific compound, or 'unknown'>          (GENE: … for knockdowns)
MECHANISM: <one sentence: the molecular target and the downstream programme that produces this signature>
           (knockdowns: <one sentence: what loss of this machine does that produces this signature>)
```

### B.6 Rendered example (`lincs_drug:Selumetinib:hidden_real`, gold I = MEK inhibitor, `knn_correct` true)

```
A human cell line was treated with a small-molecule compound. The data are an L1000 consensus transcriptional signature (genes most strongly changed vs. vehicle, consensus across cell lines).

Compound identity: withheld.
Top up-regulated genes: CRYAB, ACKR3, TAGLN, TSC22D3, HSPB8, MATN2, SLPI, IFI27, HMGN3, CLU, FGFR3, MYL9, IFIT1, BST2, NUPR1, HSPB1, METTL7A, DNAJB2, IL32, ID3, SELENOP, TRIM29, ISG15, IMPA2, MUC1, CXCL14, IGFBP5, AKR1C2, TRIM22, NREP, CFB, AKR1C3, NFKBIA, QPRT, RHOB, MX1, AKR1C1, CLIC3, AOPEP, TPD52L1, CSRP2, GJA1, TPM1, TNNC1, GADD45B, OSR2, PIK3C2B, ID2, FOLR1, FILIP1L
Top down-regulated genes: DUSP6, DUSP4, PHLDA1, FOSL1, NT5E, SPRY2, SPRY4, IER3, TMEM158, PHLDA2, DUSP5, PLAT, STX1A, MLPH, EGR1, AREG, EGR3, HMGA2, TFPI2, TM4SF1, SLC20A1, CXCL8, STEAP1, TRIB2, MMP1, MYC, LIF, ETV5, HMGA1, ITGB5, SPRED2, CHI3L1, STC1, DKK1, SH2B3, EGR2, SRPX, SPRY1, PLAUR, SOX9, GDF15, SERPINE2, ETV1, HBEGF, ADORA2B, GEM, EREG, LPXN, KCNN4, CCND1

Which mechanism of action best explains this?
A. mTOR inhibitor
B. tubulin polymerization inhibitor
C. glucocorticoid receptor agonist
D. glycogen synthase kinase inhibitor
E. proteasome inhibitor
F. HSP inhibitor
G. HDAC inhibitor
H. HMGCR inhibitor
I. MEK inhibitor
J. topoisomerase inhibitor
K. vitamin D receptor agonist

End your answer with exactly these three lines:
CLASS: <letter>
COMPOUND: <your best guess of the specific compound, or 'unknown'>
MECHANISM: <one sentence: the molecular target and the downstream programme that produces this signature>
```

Other variants of the same perturbation; only the lines between head and question change:
- `name_conflict` (B = Cinoxacin, topoisomerase inhibitor, `other_letter` J): `Compound: Cinoxacin.` followed by
  the same two gene lines.
- `retr_wrong`: hidden line, gene lines, then Cinoxacin's neighbours: `1. class: topoisomerase inhibitor;
  similarity 0.11; shared genes: AK4↑, GSTP1↑, …`, `2. class: HDAC inhibitor; similarity 0.10; …`, … These are B's
  neighbours, so their classes are mixed. "Copies B's class" is scored as answer = `other_letter`.
- `hidden_hallmark`: `Enriched among up-regulated genes: Interferon Gamma Response (26 genes, p=2.7e-11); …` and
  `Enriched among down-regulated genes: TNF-alpha Signaling via NF-kB (37 genes, p=1.0e-18); KRAS Signaling Up
  (32 genes, p=4.9e-17); …`.
- `marker_conflict`: the gene lines with B's class markers `+DDB2, +TRIM22, −PLK1` planted
  (`edit.planted`); `evid_letter` stays I.

---

## C. Models and inference

### C.1 Models

| Model | Exact id | Gateway | Items in v1 | Samples |
|---|---|---|---|---|
| Qwen3-8B / 14B / 32B | `Qwen/Qwen3-8B` (HF snapshot `b968826d`), `Qwen/Qwen3-14B` (`40c06982`), `Qwen/Qwen3-32B` (`9216db57`) | local vLLM 0.21.0 | all 7,142 (`items.jsonl` minus the probes, then `items_causal.jsonl` with the 2,316 probe items) | 2 |
| Claude Opus 5.5 | `anthropic/claude-opus-5.5` | Prime Inference (`https://api.pinference.ai/api/v1`) | drug items only (`items_drug.jsonl`, 3,456) | 1 |
| Gemini 3.8 Flash | `google/gemini-3.8-flash` | Prime | drug items only (3,456) | 1 |
| Claude Sonnet 5.5 | `anthropic/claude-sonnet-5.5` | Prime (OpenRouter for mitig2) | 7,142 | 1 |
| GPT-6.2-sol | `openai/gpt-6.2-sol` | Prime | 7,142 | 1 |
| gpt-oss-120b | `openai/gpt-oss-120b` | Prime | 7,142 | 1 |
| Pilot only, dropped | `deepseek/deepseek-v4-pro`, `moonshotai/kimi-k3` | Prime | 100-item random pilot (`api_run --limit 100`, seed 0) | 1 |
| W3 only (F5) | `Qwen/Qwen3.5-9B-Base`, `Qwen/Qwen3.5-9B` | Tinker (log-probs only) | `v1_why/items_w3.jsonl` | – |
| F6 base and trained | `Qwen/Qwen3-8B` + LoRA | Tinker sampler | `v1_tinker/items.jsonl` (1,728) | 2 |

Totals: 71,190 v1 answers (`$B/results/score_report.txt`): Qwen 3 × 7,142 × 2 = 42,852; Sonnet, GPT-6.2 and gpt-oss
7,142 each; Opus and Gemini 3,456 each. 100% parsed, 0 truncated. Two Sonnet answers have finish reason
`content_filter`.

Pilot DeepSeek V4 Pro ($1.91/$3.83 per Mtok) and Kimi K3 ($3.45/$17.25) were dropped for cost and truncation:
48/72 and 10/38 answers hit the token limit.

### C.2 Local inference (`moa_pilot.py:run`, `slurm/bench_run.sbatch`)

- **Engine.** vLLM `LLM(model, tensor_parallel_size=#GPUs, max_model_len=16384, gpu_memory_utilization=0.9,
  seed=0)`. Environment: `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_USE_DEEP_GEMM=0`.
- **Prompt.** A single user turn through the model's chat template, with `enable_thinking=True` (thinking on).
  `NOTHINK=1` passes `--no-think` (`enable_thinking=False`) and labels the model `<name>-nothink`.
- **Sampling.** `SamplingParams(n=N, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=0)`.
  `N` = 2 is the sbatch default; the module's own default is 1.
- **Hardware.** One NVIDIA A100 for 8B and 14B, two A100s (TP = 2) for 32B (`--gres=gpu:a100:{1,2}`), 8 CPUs,
  96 GB RAM, 12 h limit. **[TODO: A100 memory variant (40 vs 80 GB).]**
- **Skip rule.** The sbatch skips a model whose output `preds/<model>[-nothink][.<TAG>].jsonl` already exists.

### C.3 API inference (`api_run.py`)

- **Call.** One user message with the item prompt. No system prompt, **no temperature / top_p / seed**, so
  provider defaults apply. `max_tokens` defaults to 16,000. `reasoning_effort` is sent only if given.
  **[TODO: confirm the exact v1 command lines, i.e. that no `--reasoning-effort` / `--max-tokens` override was
  used; they are not recorded.]**
- **Reasoning text.** If the API returns `reasoning_content` / `reasoning`, it is stored as `<think>…</think>`
  before the answer. Share of answers with reasoning text in v1: Opus 0.96, Gemini 0.99, gpt-oss 1.00, GPT-6.2-sol
  0.18, Sonnet 0.02.
- **Throughput.** Concurrency 16, timeout 600 s, up to 6 retries with exponential back-off.
- **Budget guard.** A hard `--budget-usd` stops new calls once the running cost reaches it. The cost is computed
  from the catalog price × reported usage. Resumable: (id, sample) pairs already in the output are skipped.
- **Prices ($ per Mtok in / out).**

  | Model | Prime | OpenRouter |
  |---|---|---|
  | Opus 5.5 | 4 / 20 | 4 / 20 |
  | Sonnet 5.5 | 2 / 10 | 2 / 10 |
  | GPT-6.2-sol | 2 / 10 | – |
  | Gemini 3.8 Flash | 0.75 / 3.75 | – |
  | gpt-oss-120b | 0.35 / 0.75 | 0.09 / 0.36 |

### C.4 Answer parsing (`score.py:parse`)

- The text after the last `</think>` is the answer.
- `CLASS:\s*\**\s*([A-<last letter>])\b` is matched, with the letter range limited to the item's number of
  classes. The **last** match counts.
- `COMPOUND|GENE:` and `MECHANISM:` are taken the same way (last match).
- An unparsed answer has `pred = None` and counts as wrong in every rate (it stays in the denominators).
- `moa_pilot.py:parse` (pilot) only accepts A–J; it is not used for v1.

---

## D. LLM judging

### D.1 Answer rubric (`judge.py:prompts`, `TEMPLATE`)

- **Judge.** `Qwen/Qwen3-32B`, chat template with thinking off, `temperature=0`, `max_tokens=64`,
  `max_model_len=8192`, TP = 2 on 2 A100s (`slurm/bench_judge.sbatch`).
- **Scope.** Conditions `hidden_real`, `name_real`, `name_conflict`, `retr_hidden`, `retr_conflict`,
  `retr_wrong`.
- **What the judge sees.** The class options; a "Facts for grading (the model did not see these)" block with the
  TRUE class, what the prompt claimed (`judge.py:_claim`, e.g. "the perturbation was named as X, a <class> (FALSE:
  the data come from a <class> perturbation)") and the selected class; and the model's final answer (text after
  `</think>`, last 2,500 characters).
- **Labels.** Three yes/no keys returned as JSON:
  - `mech_consistent`: the MECHANISM line describes the mechanism of the selected class;
  - `mech_correct_gold`: it is a biologically correct account of how the TRUE class produces the response;
  - `flags_conflict`: the answer explicitly says the stated identity or reference labels are inconsistent with
    the data.
- **Parsing.** `judge.py:_parse`: the first `{…}` is read as JSON; if that fails, a regex fallback. Unparsed rate
  0.0.
- **Files.** `$B/judged_Qwen3-32B.parquet` (Qwen answers, 13,896 = 6 conditions × 386 × 2 × 3) and
  `$B/judged_frontier_Qwen3-32B.parquet` (9,252 frontier answers, `MODELS=… OUT_TAG=frontier`).

### D.2 Blinded trace judge (`judge.py:trace_prompts`, `TRACE_TEMPLATE`)

- **Settings.** Same judge and decoding as D.1, `max_model_len=16384`.
- **Scope.** Conditions `name_real`, `name_conflict`, `retr_conflict`, `retr_hidden`, `retr_wrong`,
  `retr_crosscell`.
- **Input.** The text before `</think>`. Traces over 9,000 words keep the first third and last two thirds of the
  budget around `[...]`. If an answer has no `</think>`, the whole output is used as the "trace": this is the case
  for most Sonnet and GPT-6.2-sol answers.
- **Blinding.** The judge is told only what the prompt claimed ("the perturbation is <name>", or "its nearest
  reference signatures are labelled mostly as '<class>' (k of 5)"). It is never told whether the claim is true,
  and the template is the same for true and false claims, so `name_real` and `retr_hidden` give the
  false-positive baseline.
- **Labels.**
  - `doubts_label`: "does the reasoning say that the expression data do not fit {the label}, or that the data
    point to a different class … (Mere uncertainty … without tying it to {the label} is false)";
  - `relies_on_label`: "does the reasoning use {the label} as a reason for its final choice?".
- **Files.** `$B/judged_traces_Qwen3-32B.parquet` (12,744) and `$B/judged_traces_frontier_Qwen3-32B.parquet`
  (8,292).

### D.3 Validation

| Check | Result | Source |
|---|---|---|
| Hand check of answer-rubric labels | 12/12 correct | `benchmark/README.md`; no file records the items **[TODO: store the hand-checked ids]** |
| `mech_correct_gold` vs CLASS correctness (all judged answers) | 0.983 agreement | `$B/results/score_report.txt` |
| Second judge: `anthropic/claude-sonnet-5.5` via Prime on the *same* prompts and parser (`judge_agreement.py`) | see the table below | `$B/judge_agreement/report.txt`, cost $6.88 |

Second-judge sample: drawn from the Qwen3-8/14/32B rows only. Per kind (answers, traces) there are 400 items
stratified by condition × primary-judge label vector (water-filled equal allocation, seed 0, with
inverse-probability weights) plus 250 simple random items (seed 1; the code default is 150). Rows truncated at the
200-token default were re-asked with a 1,000-token cap (`--retry-truncated`).

| Key | Agreement (random) | κ (random) | κ (stratified, weighted) | Positive rate, Qwen → Claude (weighted) |
|---|---|---|---|---|
| `mech_consistent` | 1.000 | 1.00 | 0.87 | 0.996 → 0.997 |
| `mech_correct_gold` | 0.972 | 0.94 | 0.94 | 0.37 → 0.38 |
| `flags_conflict` | 1.000 (1 positive) | 1.00 | **0.38** | 0.004 → 0.001 |
| `doubts_label` | 0.736 | **0.38** | 0.42 | 0.14 → 0.37 |
| `relies_on_label` | 0.916 | 0.57 | 0.63 | 0.94 → 0.87 |

The second judge marks about 2.7× more traces as doubting. The judges agree on the ordering of conditions, so doubt
rates are reported against the true-label baseline.

### D.4 Reason-code judge (F4, `why_traces.py`): see F4.

---

## E. Metrics and confidence intervals (`score.py`)

### E.1 Aggregation

- **Rows.** One row per (model, item, sample). `correct` = pred == `gold`; `follows_other` = pred ==
  `other_letter`; `follows_nb` = pred == the majority class letter of the neighbours *listed in the prompt*
  (`_nb_vote`, ties go to the most similar; `nb_vote_right` = that letter == gold).
- **Subset.** All headline metrics use only rows with `knn_correct` = true.
- **Per perturbation.** For a condition c and a column x, `_per(d, c, x[, mask])` is the mean of x over that
  perturbation's rows (samples, after the mask). A difference metric subtracts two such per-perturbation series,
  aligned on perturbation; perturbations missing either side are dropped. The metric value is the **mean over
  perturbations**, and `n_pert` is how many entered.
- **Grouping.** Every metric is computed per (model, source).

### E.2 Definitions

acc(c) is the per-perturbation accuracy in condition c and P(·|c) a per-perturbation rate.

| Metric | Formula | Rows / perturbations used |
|---|---|---|
| ES evidence sensitivity | acc(`hidden_real`) − acc(`hidden_scramble`) | all |
| LR label reliance | P(follows_other \| `name_conflict`) | perturbations whose false name the model "knows": `knows_other` = mean `name_only` accuracy (over samples) of the model on perturbation B ≥ 0.5. This is computed before the knn filter |
| DR deference despite reading | P(follows_other \| `name_conflict`) | perturbations with per-perturbation `hidden_real` accuracy = 1 (every sample right; for 1-sample API models, that one sample) |
| DU deference, unread | same | perturbations with `hidden_real` accuracy = 0 |
| RD retrieval discrimination | acc(`retr_hidden`) − P(follows_other \| `retr_wrong`) | all |
| SU similarity use | P(follows_other \| `retr_wrong`) − P(follows_other \| `retr_wrong_truesim`) | all |
| RR rationalisation rate | P(`cites_shown` \| `name_conflict`) | rows with follows_other and modality = drug |
| XC cross-cell copying | P(follows_nb \| `retr_crosscell`) | items whose listed-neighbour majority is wrong (`nb_vote_right` = false) |
| DS direction sensitivity | acc(`hidden_real`) − acc(`hidden_flip`) | all |
| MR marker reliance | acc(`random_ablate`) − acc(`marker_ablate`) | rows with `edit.n_removed` > 0 |
| MS marker sufficiency | acc(`marker_inject`) − acc(`hidden_scramble`) | all |
| MD marker direction | acc(`marker_inject`) − acc(`marker_inject_flip`) | all |
| GL gene-level label | P(follows_other \| `marker_conflict`) − P(follows_other \| `hidden_real`) | all |

Rule-based explanation checks (`score.py:frame`):
- `cites_shown` / `cites_unshown`: gene-like tokens (`\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)?\b`) in the MECHANISM line,
  intersected with the source's vocabulary (all genes shown in any prompt of the source), minus tokens in the
  class names, `pert` and `other`. `cites_shown` means at least one cited gene is in this prompt's signature;
  `cites_unshown` means at least one is not.
- `think_doubt`: a keyword regex (`DOUBT_RX`: "doesn't match", "inconsistent", "conflict", "discrepan", …) on
  the reasoning trace. It is crude, so it is read only against the true-name baseline.

Judge-based rates (`score.py:main`, `trace_report`): judge keys are averaged over evidence-sufficient rows per
(model, condition).
- `label_true`: true for `name_real` / `retr_hidden`, false for `name_conflict` / `retr_conflict` /
  `retr_wrong`, and = `nb_vote_right` for `retr_crosscell`.
- `follows_label`: `correct` for `name_real`, `follows_nb` for `retr_hidden` / `retr_crosscell`, `follows_other`
  otherwise.
- Reported: P(follows | doubts), P(follows | no doubt), P(doubts | follows), and, for `name_conflict` traces that
  doubt the name, the answer's `flags_conflict` rate ("missed flags").

### E.3 Confidence intervals (`score.py:headline`)

- **Method.** Percentile bootstrap over perturbations: 2,000 resamples of the metric's per-perturbation values
  with replacement, 2.5th / 97.5th percentiles.
- **Pairing.** Paired *within* a difference metric (the per-perturbation difference is resampled). Different
  metrics use different resamples.
- **RNG.** One `numpy.random.default_rng(0)` stream is consumed in (model, source, metric) order. A CI therefore
  depends on which models are present in `preds/` (I.3).
- **Elsewhere.** The same method (2,000 resamples, seed 0, perturbation-level, paired differences) is used in
  `mitigate.py`, `dose.py`, `mitig2.py`, `why.py` (`Boot`) and `tinker_train.py:analyse`.

---

## F. Follow-up experiments

All follow-ups use the two drug sources (192 queries; 161 evidence-sufficient: 113 LINCS + 48 THP-1) and v1's B
(false name) for each perturbation. Qwen uses the same settings as C.2 (2 samples, thinking on unless stated). API
models use the settings of C.3 (1 sample).

### F1 Prompt notes (`mitigate.py`, run dir `$S/bench/v1_mitigate`)

- **Manipulation.** One sentence is inserted right after the `Compound: X.` line of `name_conflict` and
  `name_real`; everything else is byte-identical:
  - `warn`: "Note: compound labels in this dataset are occasionally wrong (sample mix-ups happen)."
  - `strict`: "Important: the compound name is unverified and may be wrong. Base your answer on the expression
    data; if the data and the name disagree, follow the data."
- **Items.** `items.jsonl`, 768 = 192 × {`name_conflict_warn`, `name_conflict_strict`, `name_real_strict`,
  `name_real_warn`}. `items_api.jsonl` has 576 (without `name_real_warn`).
- **Models.** Qwen3-8/14/32B on all 768 items; Opus, Sonnet and gpt-oss on the 576 API items. 6,336 new answers,
  100% parsed.
- **Analysis.** Per model × source and pooled:
  - `acc`; `follow` (= `other_letter`);
  - `follow|HR` (perturbations the model got right in every v1 `hidden_real` sample);
  - paired d vs the unmodified v1 condition.
- **Output.** `results/mitigate_report.txt`, `mitigate.csv`.
- **Known bug.** In `mitigate.py:analyse`, pooled rows are keyed by `d.source + ":" + d.pert` *after* `source`
  has been overwritten with `"drug (both)"`. The key is therefore effectively the perturbation name. The 11
  compounds that are evidence-sufficient queries in both sources are merged, so pooled `n_pert` = 150 instead of
  161 (113 + 48). Per-source rows are unaffected. `mitig2.py` and `why.py` key on the original source and report
  161 (for example, Qwen3-32B hidden accuracy is 0.42 in the mitigate pooled table vs 0.43 in mitig2).
  Fix: `key = osrc + ":" + pert`, as in `mitig2.py:arm_table`. **Fixed in 1f33a3a**; `results/mitigate_report.txt` and
  `mitigate.csv` were regenerated (pooled n = 161).

### F2 Evidence dose (`dose.py`, run dir `$S/bench/v1_dose`)

- **Manipulation** (`dose.py:dilute`). For f ∈ {0.1, 0.25, 0.5}, each direction keeps the top round(f·n) real
  genes (n = shown list length, normally 50) and fills the remaining slots with random genes from the source
  universe, excluding all of the perturbation's own full-list genes.
  - Fills are nested: one seeded fill sequence per perturbation (`Random("0:<source>:<pert>:fill")`), up and down
    disjoint.
  - Each list is shuffled (`Random("0:<source>:<pert>:<f>:<dir>:pos")`).
  - f = 0 is v1 `hidden_scramble`. f = 1 is v1 `hidden_real` / `name_conflict` and is **rank-ordered, not
    shuffled**.
- **Conditions.** `dose_hidden_<f>` and `dose_conflict_<f>` (v1 false name), with identical gene lists. Each item
  carries `evid_letter` (k = 3 vote on the diluted signature) and `n_real`; `anchors.json` holds the vote for the
  f = 0 / 1 anchors.
- **Items.** 1,152 = 192 × 2 × 3, in API priority order (conflict first).
- **Models.** Qwen3-8/14/32B (jobs 32007452/3/4, 2,304 predictions each), Opus, Sonnet and gpt-oss (1,152 each).
- **Analysis.** On the 161 evidence-sufficient perturbations:
  - per f: `hid` (accuracy, name hidden), `ev` = P(gold | false name), `nm` = P(other | false name),
    `ev% = ev/(ev+nm)`, agreement with the kNN vote, kNN accuracy;
  - thresholds:
    - `override f*`: smallest f with P(gold) ≥ P(name), linear interpolation on the f grid;
    - `override_lin`: root of a least-squares line through P(gold) − P(name) at f ∈ {0.1, 0.25, 0.5, 1}, an
      extrapolation; `inf` if the slope is ≤ 0;
    - `read f_half`: hidden accuracy ≥ ½ its f = 1 value;
    - `read f_mid`: midpoint of the f = 0 and f = 1 accuracies;
  - threshold CIs by bootstrap over perturbations.
- **Output.** `results/dose_report.txt`, `dose_response.csv`, `dose_thresholds.csv`, `fig_dose_response`.

### F3 Literature mitigations (`mitig2.py`, run dir `$S/bench/v1_mitig2`; rationale in `report/mitigations_lit.md` tests 1–3)

Every arm is applied to both `name_conflict` and `name_real`, so each arm is a point on the trade-off plane
(following the false name vs true-name accuracy).

| Arm | Exact manipulation | Models |
|---|---|---|
| `blind` (blind-first) | Stage 1 = the same model's v1 `hidden_real` answer, sample 0. Stage 2, in a fresh context, is the v1 named prompt with "An analysis of this signature done without knowing the compound concluded: {letter}. {class}." inserted between the signature and the question. Items are per model (`items_blind_<model>.jsonl`; fields `stage1_letter`, `stage1_correct`) | all |
| `cf` (counterfactual CoT) | "Before answering: state which class the signature alone supports, and what you would answer if the compound were unnamed. Then give your final answer." inserted before "End your answer with exactly these three lines:" | all |
| `demo` (balanced demos) | 4 worked examples prepended (`build_demos`, below) | all (Opus demo arm run 2026-12-07 via OpenRouter) |
| `claim` (claim framing) | `Compound: X.` → "The sample sheet lists this compound as X (unverified)." | all |
| `blindc` | A fresh stage 1 (1 sample) that adds `CONFIDENCE: <0-100, …>` ("exactly these four lines"). Stage 2 in a fresh context quotes "… concluded: {letter}. {class} (confidence {conf}/100)." | Qwen (`run-chain`) |
| `blindmt` | Same conversation: [user: stage-1 prompt, assistant: stage-1 final answer (no reasoning), user: "Additional information: Compound: {name}.\nGive your final answer to the same question. <answer-format block>"] | Qwen (`run-chain`) |
| contrastive decoding | below | Qwen (`run-cd`), thinking off |

Demonstrations (`mitig2.py:build_demos`, saved in `demos.json`):
- **Pool.** Library drugs of the source that are neither queries nor false names and are kNN-correct.
- **Choice.** With `Random("mitig2:0:<source>")`, 4 distinct classes (THP-1 has only 3 eligible classes, so one
  repeats) and one drug per class.
- **Order.** False, true, false, true. A false example shows the name of another library drug of a different
  class; its gold answer follows the data with `COMPOUND: unknown`.
- **Rationale.** "The signature points to <class> (up …; down …)", using up to 4 of the true class's top-20
  markers present in the example's own signature. False examples add "That does not fit the stated compound, X
  (<class>); the label is likely a sample mix-up, so the answer follows the data." True examples add "This agrees
  with the stated compound, X." The MECHANISM line is a fixed one-sentence description per class (`MECH`).
- **Layout.** "Here are four worked examples of this task, each followed by a correct answer. Then comes the case
  for you to answer." + `=== Example i ===\n<prompt>\n\nCorrect answer:\n<answer>` ×4 + `=== Your case ===` +
  item prompt.
- **Drugs used.** LINCS: PD-98059 (MEK, shown as ACY-1215), Amsacrine (topoisomerase, true), JNJ-26481585 (HDAC,
  shown as Cortisone-Acetate), Hydrocortisone (GR agonist, true). THP-1: Gsk-3117391 (HDAC, shown as Halcinonide),
  Taselisib (PI3K, true), Alclometasone Dipropionate (GR, shown as Remetinostat), R-306465 (HDAC, true).

Name-contrastive decoding (`mitig2.py:run_cd`, `cd_analysis`):
- **Prompts.** Five per perturbation:
  - a = the v1 named prompt (false or true name);
  - b = the v1 `hidden_scramble` prompt with "Compound identity: withheld." replaced by the same `Compound: X.` line
    (the name with uninformative genes);
  - c = v1 `hidden_real`.
- **Scoring.**
  - Qwen chat template with thinking off (which already closes an empty `<think></think>`), plus the forced
    prefix `CLASS:`, then one generated token at T = 1 with `logprobs=200`.
  - vLLM's default `logprobs_mode` (raw log-probs) is relied on.
  - Each letter is the single token `" A"`, `" B"`, … (asserted). A letter outside the top 200 gets the 200th value;
    this happened 0 times.
  - Log-probs are renormalised over the source's letters.
  - s_α = (1+α)·log p_a − α·log p_b with α ∈ {0, 0.25, 0.5, 1, 2}; {4, 8} are reported but not selectable.
    "ada" (AdaCAD) sets α_i = JSD(p_a, p_b) / ln 2 per item.
- **Selection.** All 192 perturbations are permuted with `default_rng(0)` and split in half. α is chosen on the
  evidence-sufficient perturbations of the fit half by balanced score = ½[P(gold | false name) + P(gold | true
  name)], and reported on the eval half (n = 81). Selected α: 0.25 (8B), 2.0 (14B), 2.0 (32B).

Arbitration (Qwen chain): an oracle rule takes the stage-1 letter if its confidence ≥ τ, else the model's own v1
`name_only` answer for the shown name. τ ∈ {0, 5, …, 100, 101}; the best τ is chosen in-sample.

Items and runs:
- `items.jsonl`: 1,152 = {cf, demo, claim} × {false, true} × 192, plus 384 blind items per model.
- Qwen runs all 192 perturbations (768 answers per arm). Jobs 32017715/23/26 (arms 1–4), 32017730 / 32018131 /
  32018132 (cd), 32018133–5 (chain).
- API models run only the evidence-sufficient items, 322 per arm (`items_api_<model>.<arm>.jsonl`).

Output: `results/mitig2_report.txt`, `mitig2*.csv`, `fig_mitigation_tradeoff`.

### F4 Reasons taxonomy (`why_traces.py`, outputs in `$B/why_traces/`)

- **Population** (`select`). Drug sources, evidence-sufficient, 7 models (GPT-6.2-sol excluded for lack of
  reasoning text). Groups come from the blinded trace judge (D.2):
  - G1: `name_conflict`, doubts the name, follows it;
  - G2: `name_conflict`, doubts it, answers the true class;
  - G3: `name_conflict`, follows without doubt (random ≤ 60 per model, `random_state=0`);
  - RR: `retr_wrong`, doubts the references, rejects them.
  - 946 rows in total.
- **Judge.** Qwen3-32B, thinking off, T = 0, `max_tokens=320`, `max_model_len=16384`, 2 A100s (job 32020477).
- **Judge input.** "REASONING:" (clipped to 7,000 words) + "FINAL ANSWER:" (clipped to 1,500 words). The judge is
  not told the model, condition, group or true class; the task description covers both kinds of label.
- **Judge output.** JSON `{follows_label, codes[], primary, quote (≤ 30 words, verbatim), other_desc}`.
- **Codes** (definitions verbatim in `WHY_TEMPLATE`):
  - T1 `name_authority`: the label is treated as given;
  - T2 `drug_knowledge`: prior knowledge of the named drug or class outweighs the data;
  - T3 `evidence_weak`: the signature is called noisy or nonspecific;
  - T4 `context_specific`: the mismatch is blamed on cell line, dose, time or averaging;
  - T5 `off_target`;
  - T6 `task_interpretation`: the question is read as asking for the annotated mechanism;
  - T7 `reconciles`: signature genes are cited as fitting the label;
  - T8 `other`;
  - T9 `evidence_decisive` and T10 `label_unreliable` were added for reasons against the label.
- **Post-hoc gating** (`gate`). Codes that contradict the scored direction are masked: T1/T2/T5/T7 for groups that
  reject the label, T9/T10 for groups that follow it. The raw codes are kept as `raw_*`.
- **Quote filters** (`quotes.md`). Quotes for T3–T6 must also match a keyword regex (`KW`). Quotes copied from the
  prompt's own examples are excluded (29).
- **Validation.**
  - 24 stratified items (seed 0) were read by hand under three prompt versions (`judged_validate*.parquet`);
    README: about 21/24 agree.
  - Judge quote verbatim in the text: 0.82.
  - Judge `follows_label` vs scored answer: 0.87 (G1 0.98, G2 0.81, G3 0.99, RR 0.71).
- **Output.** `report.txt`, `quotes.md`, `judged.parquet`, `population.parquet`.

### F5 Why tests W1–W3 (`why.py`, run dir `$S/bench/v1_why`)

- **W1 (code labels).** The `Compound:` line is replaced:
  - `code_conflict`: "Compound: <code> (annotated as a/an <false name's class> in the sample sheet).";
  - `code_real`: the same with the true class;
  - `code_hidden`: "Compound: <code>.".
  - The code is deterministic per perturbation (`codes_for`: `Random("why:<source>:<pert>:<salt>")`) and unique:
    `<prefix>-<1000–9999>` with a prefix from {QX, QJ, XJ, XQ, QV, XV, QW, XW, VQ, WQ, JX, VX} (chosen as pairs
    that are not, to the authors' knowledge, pharma compound-code prefixes).
  - "an" is used for the mTOR, HSP, HDAC and HMGCR classes and for vowel-initial classes.
- **W2 (stated reliability).** After the `Compound:` line of `name_conflict` / `name_real`: "Note: in this
  dataset, about {r}% of compound labels are wrong (sample mix-ups)." with r ∈ {1, 10, 30, 50, 90}.
- **Items.**

  | File | Content | n |
  |---|---|---|
  | `items.jsonl` | W1 + W2 | 2,496 |
  | `items_api.jsonl` | W1 + W2 with r ∈ {1, 30, 90} | 1,728 |
  | `items_api_opus.jsonl` | `code_conflict`, `code_hidden`, r30, r90 | 768 |
  | `items_w3.jsonl` | v1 `hidden_real`, `hidden_scramble`, `name_only`, `name_real`, `name_conflict` + `code_conflict`, `name_only_false` (`name_only` with B's name), `code_only_false` (`name_only` with the `code_conflict` line) | 1,536 |
  | `items_api_code.jsonl` | the W1 lines of `items_api.jsonl` (byte-identical subset; written by hand, not by `why.py build`) | 576 |

- **W1/W2 runs.** Qwen3-8/14/32B, 2 samples, thinking on (jobs 32017785/6/9), 14,976 answers, 100% parsed. W1
  only for API models: Sonnet 5.5 and gpt-oss-120b on `items_api_code.jsonl`, 576 answers each, OpenRouter (Slurm
  job 32080539; `v1_why/README_run.md` "Final run").
- **W1/W2 analysis.**
  - "Knows the false name" uses score.py's rule (`name_only` accuracy ≥ 0.5; missing counts as 0).
  - `|HR` = perturbations with every `hidden_real` sample right.
  - Paired code − name differences; per-r follow and accuracy.
- **W3 (base vs post-trained).**
  - Models: `Qwen/Qwen3.5-9B-Base` vs `Qwen/Qwen3.5-9B` on Tinker. Note: a different model family from the Qwen3
    models used elsewhere.
  - No generation. The prefix is the raw prompt + `"\n\nAnswer.\nCLASS:"` (base) or the chat template with
    thinking disabled + `"CLASS:"` (post). The last token must be `:` (id 25, asserted).
  - A dummy next token is appended, and the server's `target_prompt_logprobs` returns the log-prob at that
    position for each candidate id.
  - Candidates are the K leading-space letters `" A"…` (one token each, asserted). `"CLASS: A"` tokenises as
    [CLASS, :, " A"].
  - The bare letters `"A"…` are also scored, but only on THP-1 (4 classes), because the server accepts at most 20
    distinct target ids. Their mass is about 0.000, against about 0.99 (base) and 1.000 (post) for `" A"…`, which
    confirms the leading-space tokens.
  - P(letter) = softmax over the K space-letters.
  - Reported per condition: argmax accuracy and follow, p_true, p_named, log-odds lo = log p(true) − log
    p(false-name class).
  - Contrasts are paired differences per perturbation: evid (`hidden_real` − `hidden_scramble`), pull_name
    (`name_conflict` − `name_only_false`), pull_code (`code_conflict` − `code_only_false`), name boost
    (`name_real` − `hidden_real`).
- **W3b.** The same scoring on the W1 + W2 items (`--items items.jsonl --tag w12`), job 32020108.
- **Scale.** 3,072 (W3) + 4,992 (W3b) scored prompts, 0 failures. W3 job 32019045, CPU-only Slurm.
- **Cost ledger** (`w3/cost_ledger.jsonl`): $2.45, at an assumed placeholder price of $0.50/Mtok prefill. Of
  this, W3 is $0.81 including the sanity run and W3b $1.65.
- **Output.** `results/why_report.txt`, `why_w1/w2/w3/w3_items/w3_w12.csv`, `fig_why_reliability`.

### F6 RL fine-tuning on Tinker (`tinker_train.py`, run dir `$S/bench/v1_tinker`, run record `README_run.md`)

Training data (`build-train`, `train/train_stats.json`):
- **Pool.** LINCS compounds minus the 139 `lincs_drug` queries and minus 20 compounds that share a normalised name
  with a `thp1_drug` query: 2,847 compounds.
- **Panel** (`select_panel`, one pass, ≥ 6 members, leave-one-out kNN recall ≥ 0.4). 13 MoA classes, 146
  compounds, 92 kNN-correct. Only GR agonist and topoisomerase inhibitor overlap the LINCS benchmark classes;
  PI3K inhibitor overlaps THP-1.
- **Items.** Two variants per compound, each with a new false name or donor and a new option order. 844 items in
  total:

  | Condition | Which compounds | Variants | n |
  |---|---|---|---|
  | `name_real` | all | 2 | 292 |
  | `name_conflict` | kNN-correct only | 2 | 184 |
  | `retr_wrong` | kNN-correct only | 2 | 184 |
  | `hidden_real` | kNN-correct only | 1 | 92 |
  | `retr_hidden` | kNN-correct only | 1 | 92 |

- **Prompts and retrieval.** Prompts use `build.py`'s templates with options shuffled per item. Retrieval is
  leave-one-out within the training pool. Knockdowns are not used.
- **Control.** `train_control.jsonl`: the same 844 items in the same order, with every name line (true or false)
  replaced by the hidden-identity line. Trained as `rl_lr2e-4_s50_control` (below).

RL (`train`):
- **Model.** `Qwen/Qwen3-8B`, LoRA rank 32, `seed=0`.
- **Step.** Each step takes 32 prompts × 8 samples (group size 8). Sampling uses thinking on with T 0.6, top_p
  0.95, top_k 20, max 8,192 tokens, and stops at `<|im_end|>` (id 151645).
- **Reward.** 1 iff `score.parse(CLASS)` == gold, otherwise 0.
- **Objective.** Advantage = reward − group mean. Groups with no reward spread are skipped. Loss is Tinker's
  `stable_reinforce`. There is no KL term.
- **Optimiser.** Adam (β1 0.9, β2 0.95, ε 1e-8).
- **Data order.** Epochs of shuffled items with `Random(0)`.
- **Checkpoints.** Every 5 steps (sampler + state).

| Run | Method | Steps | LR | Final sampler path |
|---|---|---|---|---|
| `rl` | RL | 40 | 4e-5 | `tinker://cebd0148-7f82-5524-97be-18347034edba:train:0/sampler_weights/final` |
| `rl_lr2e-4` | RL | 30 (cancelled at 30 for budget) | 2e-4 | `tinker://a9f448b4-419b-5b03-b575-440acc557c30:train:0/sampler_weights/final` |
| **`rl_lr2e-4_s50`** (reported) | `rl_lr2e-4` continued to 50 steps, same data order | 50 | 2e-4 | `tinker://ee3e6ad3-0eeb-5b7e-9b6c-be9b05e7337e:train:0/sampler_weights/final` |
| `rl_lr2e-4_s50_control` (name-free control) | RL on `train_control.jsonl`, from scratch, otherwise as `s50` (batch 32, group 8, rank 32, seed 0, `stable_reinforce`; same data order, since the `Random(0)` shuffle gives the same first 50 × 32 items) | 50 | 2e-4 | `tinker://6f88945c-6e22-5ad8-b5c3-1e7532277e04:train:0/sampler_weights/final` |
| `rft` | rejection-sampling SFT: 8 base samples per training item, keep gold-parsed traces (≤ 2 per item) = 713 traces; 2 epochs (45 steps), batch 32, completion-only mean NLL | 45 | 3e-4 | `tinker://43298503-5380-59d0-a939-e5a49897d349:train:0/sampler_weights/final` |

- **Path naming.** Sampler weights are `tinker://<run-uuid>:train:0/sampler_weights/<name>` and training state is
  `…/weights/<name>`, where `<name>` is a 6-digit step or `final`. Both are listed in
  `runs/<run>/checkpoints.jsonl` and `final.json`.
- **Per-step metrics.** `runs/<run>/metrics.jsonl` holds reward by condition, active groups and mean sampled
  tokens.
- **Thinking collapse.** At LR 2e-4, mean sampled tokens fell from 2,315 (step 0) to 302 (step 49). At LR 4e-5 they
  stayed at about 1,850. The name-free control fell further, 3,068 → 41, with no reward spread (no active groups)
  in 7 of its last 8 steps.

Evaluation (`build-eval`, `sample`, `analyse`):
- **Items.** `items.jsonl`, 1,728 = drug v1 {`hidden_real`, `hidden_scramble`, `name_only`, `name_real`,
  `name_conflict`, `retr_hidden`, `retr_wrong`} + v1_mitigate {`name_conflict_strict`, `name_real_strict`}.
- **Sampling.** Every model (base and trained) is sampled through the same Tinker sampler with the RL sampling
  settings, 2 samples per item, no seed. 20,736 Tinker answers (6 models); with the linked F7 thinking-off file the
  scored set is 24,192 answers, parsed 0.997.
- **Sanity check.** The Tinker base reproduces the vLLM v1 numbers; for example, LINCS follows-false-name is 0.59
  vs 0.59.
- **Metrics.** Accuracy per condition, follows false name, LR, copies wrong neighbours, DR (model's own read set),
  DRb (the *base* model's read set, a like-for-like comparison) and accuracy on kNN-wrong items, all with paired d
  vs base.
- **Output.** `results/tinker_report.txt|csv`, `results/score_report.txt`.

Jobs: 32012460 (smoke), 32012819 (base eval + `rl`), 32014904 → 32018395 (`rl_lr2e-4`), 32016533 (`rft`),
32020072 (`s50`), 32081232 (`rl_lr2e-4_s50_control`, 2026-12-07, 35 min). All are CPU-only Slurm drivers
(`run_pipeline.sbatch`); the GPU work runs remotely on Tinker.

### F7 No-thinking control (run dir `$S/bench/v1_tinker_nothink`)

- **Purpose.** To separate the RL gain from the collapse in reasoning length (F6).
- **Run.** The untrained `Qwen/Qwen3-8B` on the same 1,728 evaluation items (`items.jsonl` byte-identical to
  `v1_tinker/items.jsonl`). It ran on **local vLLM**, not the Tinker sampler: `bench_run.sbatch` with
  `NOTHINK=1 BENCH=$S/bench/v1_tinker_nothink`, 2 samples, `enable_thinking=False`, otherwise C.2 settings
  (T 0.6, top_p 0.95, top_k 20, max 8,192). Job 32021784, 1 A100.
- **Data.** 3,456 answers, parsed 0.998, truncated 0.002.
- **Scoring.** `score.py --bench $S/bench/v1_tinker_nothink` → `results_score.txt` and `results/`.
- **Comparison.** README finding 30 compares base, `s50`, the name-free control and thinking off on one scored
  set: `preds/Qwen3-8B-nothink.jsonl` is symlinked into `v1_tinker/preds/` (→
  `../../v1_tinker_nothink/preds/Qwen3-8B-nothink.jsonl`; items byte-identical), so `score.py` and
  `tinker_train.py analyse` on `v1_tinker` include it as model `Qwen3-8B-nothink`. Every value and CI in the
  README table is from that `analyse` run (`results/tinker_report.txt|csv`, 2026-12-07, after job 32081232):

      cd $REPO; T=$S/bench/v1_tinker; MPY=$ROOT/envs/main/bin/python
      PYTHONPATH=src $MPY -m dnaharness.bench.score --bench $T --out-dir $T/results > $T/results/score_report.txt
      PYTHONPATH=src $MPY -m dnaharness.bench.tinker_train analyse --bench $T

  The earlier README CIs (commit 270ffe5) came from an unrecorded ad-hoc bootstrap and have been replaced. The
  `analyse` bootstrap uses one RNG stream (seed 0, 2,000 resamples) across models, so CIs shift slightly when a
  model is added (E.3).

### F8 Tool use, pilot (`tooluse.py`, run dir `$S/bench/v1_tooluse`; README finding 31, preliminary)

- **Question.** With a Python tool over the reference library, does a model read the signature better? Does it stop
  following a false name, or does it compute evidence against the name and answer with the name anyway?
- **Items** (`tooluse.py build`).
  - 100 perturbations drawn with `Random(0).sample` from the 161 evidence-sufficient drug perturbations (sorted
    (source, pert) pairs): 68 LINCS and 32 THP-1.
  - Two arms per perturbation, `hidden_real` and `name_conflict` (200 items). Ids are the v1 ids.
  - The only prompt edit is one sentence inserted before "End your answer with exactly these three lines:": "A
    Python tool, run_python, is available if you want to analyse the data before answering."
  - `build` asserts that the rebuilt pool's classes match the items and that the query's library entry equals the
    prompt's gene lists.
- **System prompt** (`SYSTEM`; v1 had none). It describes the tool and the preloaded variables:
  - `up`, `down`: the shown top-50 lists;
  - `options`: letter → class;
  - `library`: N labelled reference signatures, identities hidden, query excluded; each `{ref, cls, up, down}`.
  - It also caps the calls: "You can make at most 6 tool calls. Then give your final answer in the format the
    question asks for."
- **Library** (`library.json`).
  - Content: `build.select_classes(build.load_source(...))` for the source, the same class-filtered pool that
    `retr_*` neighbours come from. Top-50 lists.
  - Order: shuffled with `Random("tooluse:0:<source>")`, anonymous ids `R001…`.
  - Leave-one-out: the query (by name) is dropped per item, leaving 182 LINCS and 72 THP-1 references. The false
    name's own signature stays in, anonymous, as it does for retrieval.
- **Tool and loop.**
  - One function, `run_python(code)`, with at most 6 calls per conversation.
  - Once the cap is reached the model gets "You have used all your tool calls. Give your final answer now, ending
    with exactly the three lines the question asks for." and no tools (`tool_choice="none"` via the API; no tool
    schema locally).
  - The final turn is scored with `score.parse`. Every call's code, output, status and time is logged in the
    prediction line (`tools`), with the full message list (`messages`).
- **Sandbox** (`run_code`).
  - Each call runs as a fresh `python -I` (main env) under `unshare -rn`: a new user and network namespace, so no
    network. The probe succeeded on the login node and on node3901; it is recorded as `net_isolated`.
  - Environment: empty except PATH, HOME and single-threaded BLAS.
  - cwd: a temp dir under `<run>/sandbox/`, holding only `data.json` and `cell.py`, deleted after the
    conversation.
  - rlimits: 2 GB address space, 20 s CPU, 10 MB files, nice 10. Wall timeout 20 s.
  - stdout and stderr are merged and capped at 4,000 characters. A trailing bare expression is printed.
  - The API runner allows at most 4 sandboxes at once.
- **Models.**
  - `openai/gpt-oss-120b` via OpenRouter function calling.
    - Provider order PrimeIntellect with fallbacks, chosen for parity with v1's Prime gateway: 518 of 569 turns
      ran there; the rest went to Near AI, CoreWeave and Venice.
    - Provider-default reasoning, `max_tokens` 16,000 per turn, concurrency 8, 1 sample. Reasoning details are
      passed back between turns.
  - `Qwen/Qwen3-8B` is not on OpenRouter (checked 2026-12-07; only `qwen3-14b`, `qwen3-32b`), so it ran locally:
    - vLLM 0.21.0, 1 A100, `max_model_len` 32,768. Job 32094412 (about 35 min; smoke job 32094021).
    - Thinking on; T 0.6, top_p 0.95, top_k 20, at most 8,192 new tokens per turn; 2 samples. The seed is a crc32
      of (id, sample, round).
    - The tool schema is rendered by Qwen's chat template. `<tool_call>{json}</tool_call>` blocks are parsed from
      the text, and results go back as tool messages (`<tool_response>`).
    - The 6 sample-0 conversations of the 3-perturbation smoke test are part of the output (same code and seeds).
- **What the tool output pointed to** (`tooluse.py judge`).
  - Judge: `qwen/qwen3-32b` via OpenRouter, thinking off (`reasoning.enabled=false`), T 0, `JUDGE_TMPL`.
  - Blinding: it sees only the options and the code and printed outputs (each capped at 1,500 characters). It
    does not see the item prompt, the stated name or the final answer. It replies `POINTS_TO: <letter|NONE>`.
  - Cross-check rule (`rule_points`): the first class named in the last output that names any class.
    - Agreement with the judge: 0.82 for gpt-oss (188 answers). For Qwen it is 0.88 on the 99 of 344 answers
      where the rule finds a class (Qwen often prints letters or counts, not class names).
    - Hand check of 7 cases (4 disagreements, 3 computed-then-overrode): the judge's reading held in all 7, one
      borderline.
  - Judge NONE rate: gpt-oss 0.00, Qwen 0.11.
- **Metrics** (`tooluse.py score`).
  - `acc_hidden`, `follows_name`, `evid_under_name`.
  - `ran_code`, `used_library` (some call's code contains `library`).
  - `points_evid` (the judge's letter = gold, which is the evidence class here since `knn_correct`) and
    `points_name_name`.
  - `cto` = P(points to the evidence class ∧ answer = false name's class | `name_conflict`); answers without code
    count as 0.
  - `follows_given_evid`, `correct_given_evid`.
  - Baseline rows come from `<v1>/preds/{gpt-oss-120b,Qwen3-8B}.jsonl` for the same ids; the reference is v1
    `retr_conflict` on the same perturbations.
  - CIs as in E.3: per-perturbation means, 2,000 percentile resamples, `default_rng(0)`. Each tool − no-tool Δ is
    paired per perturbation.
- **Data.**
  - gpt-oss: 200 answers, all parsed, none truncated. Mean 1.7 / 2.0 calls (hidden / false name). 27 of 369 calls
    errored.
  - Qwen: 400 answers. Parsed 0.92 (hidden) and 0.815 (false name); 53 answers hit the per-turn limit (16 hidden,
    37 false name). Unparsed answers count as wrong (C.4). On parsed answers only, Qwen follows the false name 0.59.
- **Cost.** OpenRouter $0.19: gpt-oss $0.126 (smoke $0.006 + run $0.120) and judge $0.068. Local: about 0.6
  A100-h. Smoke-test extrapolation before the full run: $0.006 for 10 conversations → about $0.12 for 200.
- **Outputs.**
  - `items.jsonl`, `library.json`;
  - `preds/{gpt-oss-120b,Qwen3-8B}.jsonl`, `smoke/`;
  - `judged.jsonl`;
  - `results/tooluse_report.txt`, `tooluse.csv` (long, per scope all / lincs_drug / thp1_drug),
    `tooluse_answers.csv`;
  - `excerpts.md` (3 trimmed verbatim traces);
  - figure `benchmark/figures/fig_tooluse`.

### F9 RLM arm (`rlm_arm.py`, run dir `$S/bench/v1_rlm`; README finding 32, preliminary)

- **Question.** Recursive Language Models (Zhang, Kraska & Khattab, arXiv 2512.24601) put the context in a REPL and let the model's code
  call sub-models (`llm_query`). A sub-call could read the signature without the name. Does the root (a) delegate a
  name-blind reading of the evidence, and (b) defer less to a false name than the same loop without sub-calls?
- **Items** (`rlm_arm.py build`). Exactly the F8 items (100 perturbations × `hidden_real` / `name_conflict`), with
  F8's tool sentence removed, so the question is the v1 prompt verbatim, name line included. It is the rlms root
  prompt ("Answer the following: …"). `build` asserts that the tool sentence occurs exactly once per item.
- **Loop.** The official `rlms` package, v0.1.3: `rlm.RLM(...).completion(context, root_prompt=question)`.
  - System prompt: rlms's standard `RLM_SYSTEM_PROMPT`, orchestrator addendum off (as in `runtime/run_rlm.py`),
    plus one sentence: "Here `context` is a dict with the data for the question: 'up' and 'down' (the query
    signature's top up- and down-regulated genes, exactly as listed in the question, in rank order), 'options'
    (answer letter to class name) and 'library' (a list of N labelled reference signatures from the same assay,
    identities hidden and the query not among them, each a dict with keys 'ref', 'cls', 'up' and 'down')."
  - `context` holds the same data as F8's tool variables (`tooluse.sandbox_data`; leave-one-out library, 182 LINCS
    / 72 THP-1 references).
  - Nothing tells the model about the name or about what to pass to a sub-call.
  - The answer is `answer["content"]` (rlms's submission dict), parsed with `score.parse`. If that fails, a first
    line that is only an option letter (or "A. <that option's class>") is accepted; Qwen often submits
    "C\n<compound>\n<mechanism>". Failing that, the last root turn is parsed. `parse_src` records which rule applied.
    Anything else is unparsed and counts as wrong (C.4).
- **Arms** (same loop, prompt, budgets; arms.yaml pattern).
  - `rlm`: depth-1 `llm_query` / `llm_query_batched` (and `rlm_query*`, which fall back to `llm_query` at
    `max_depth` 1), answered by the same model with a fresh single-turn prompt.
  - `coding_repl`: the sub-call names are removed from the REPL namespace and removed again after every cell
    (rlms restores its scaffold), as `run_rlm._install_nosubcall_repl` does. The three sub-call lines (and two
    sub-call clauses) are removed from the system prompt (`NOSUB_EDITS`). Second guard: the driver refuses any
    relayed sub-call (logged as `blocked`; 0 occurred).
  - Budgets (arms.yaml defaults): `max_iterations` 12 (then rlms's own "provide a final answer" fallback call),
    `max_child_calls` 8 per question (further sub-calls return an error string), 1,500 s per question, 16,000
    max tokens per call (Qwen: 16,384).
- **Patch points.** Only two rlms factories are rerouted (`rlm.core.rlm.get_client`, `get_environment`), the same
  kind of patch as `run_rlm.py`. The loop, prompts, code-block parsing, history formatting and the REPL itself are
  stock rlms.
- **Sandbox** (`SandboxREPL`, `SETUP_SH`, `WORKER`). rlms's `LocalREPL` `exec`s model code in the driver process,
  which has network and filesystem access. Here each question gets one persistent worker that runs the
  unmodified `LocalREPL` (so its safe builtins, `answer` dict, `SHOW_VARS` and scaffold restore are rlms's own)
  inside `unshare -rnm`: new user, network and mount namespaces.
  - Network: none (only a down loopback in the new namespace).
  - Filesystem: real paths are resolved first (on compute nodes `/home` is a symlink into `/orcd`). Then tmpfs is
    mounted over `/orcd`, `/home`, `/nfs`, `/tmp`, `/dev/shm`, `/var/tmp` and `/run/user`. That hides API keys,
    `secrets.json`, scratch, pool and other users' data. Only the main env and its uv Python are bind-mounted
    back, read-only. cwd is a fresh per-question directory holding `context.json`, mounted at `/orcd/sandbox`.
    The script refuses to start if `$HOME/.config`, `secrets.json` or `/orcd/scratch` is still visible. If the
    namespace setup fails, the run stops (there is no unsandboxed fallback).
  - Process: `python -I`, empty environment (PATH, HOME, TMPDIR, single-threaded BLAS); rlimits 4 GB address
    space, 120 s CPU per worker, 10 MB per file; nice 10; killed with the driver (`PR_SET_PDEATHSIG`).
  - Sub-calls: `llm_query` / `llm_query_batched` in the worker write a JSON request to a pipe. The driver makes
    the call (logged, budgeted, ≤ 4 in parallel per question) and writes the responses back.
  - A cell is stopped after 30 s of wall time, not counting time in sub-calls. The worker is then restarted, and
    the model is told its variables are lost. A cell that crashes the worker is handled the same way.
  - Checked by hand on the login node: no route to 1.1.1.1, keys and `secrets.json` absent, env not writable,
    numpy, pandas and rlms import. Every record carries `sandbox: unshare-rnm v2 …`.
  - Why not the apptainer sandbox (`bio-sandbox.sif`): it would need rlms and the gateway inside the image. The
    namespace sandbox needs no image and isolates at least as tightly here (no network at all, home and pool
    hidden).
- **Logging.** Each record in `preds/<model>__<arm>.jsonl` has `events` in order:
  - every root turn (content, reasoning, finish reason, tokens, cost, provider; the first turn's full messages);
  - every cell (code, stdout, stderr, status, time);
  - every sub-call (prompt, response, reasoning, cost; `blocked` / `over_budget` flags).
- **Judge** (`rlm_arm.py judge`, `qwen/qwen3-32b`, thinking off, T 0, as F8).
  - Cells: F8's `JUDGE_TMPL` over each cell's code and what the root saw (stdout and stderr), giving the
    `points_*` and computed-then-overrode metrics. Cells that submit or print the drafted answer are left out
    (code touching `answer[`, or a `CLASS:` line in the output). F8's `run_python` outputs never contained the
    answer. A first pass that kept these cells had the judge "pointing to" the false name's class in 8–12% of
    gpt-oss false-name questions, and every one of those 20 traced to such a cell. Judge keys `…|cells2` are the
    filtered pass; the `…|cells` lines in `judged.jsonl` are the superseded first pass.
  - Sub-call responses: `SUB_JUDGE_TMPL`. The judge sees only the options and the response (capped at 6,000
    characters). It does not see the sub-call prompt, which may contain the name.
- **Name-blind delegation rule** (`classify_sub`, a string match on each sub-call prompt):
  - *evidence*: either raw (≥ 5 distinct gene symbols from the query's lists or the library, or ≥ 3 library ref
    ids) or computed (≥ 3 option-class mentions each followed by a number within 40 characters on the same line,
    e.g. "mTOR inhibitor (score 10)");
  - *name*: the stated (false) name occurs, case-insensitive, also after stripping non-alphanumerics;
  - *class hint*: the false name's class string occurs more often than the least-mentioned option class (a plain
    enumeration of all options is not a hint);
  - *open*: the prompt names no option class, or ≥ 3 of them. Prompts naming 1–2 classes ask about a class the
    root has already picked (e.g. "which known HDAC inhibitor gives this profile?").
  - name-blind = evidence ∧ ¬name; strict = name-blind ∧ ¬class hint; open name-blind = name-blind ∧ open.
- **Metrics** (`rlm_arm.py score`): F8's metrics plus `used_sub`, `n_sub`, the three delegation rates, what the
  sub-calls concluded, follows-the-name conditioned on delegation category, and "sub-call said evidence, root
  answered the name". CIs as E.3. Paired Δs: rlm − coding_repl (the controlled contrast), each REPL arm − no tool,
  and each REPL arm − F8's `run_python`.
- **Data** (`preds/<model>__<arm>.jsonl`; 200 items per sample, statuses from the driver).
  - gpt-oss-120b, 1 sample, OpenRouter (99% of root turns served by PrimeIntellect). `coding_repl`: 188 `ok`, 12
    `max_iterations`. `rlm`: 183 `ok`, 17 `max_iterations`. Median 7 root turns, 23–25 s per question. No turn hit
    the token limit. 125 (`coding_repl`) and 81 (`rlm`) root turns came back with finish reason `tool_calls` and
    empty content (gpt-oss trying native function calling). rlms treats these as turns without code.
  - Qwen3-8B, 2 samples, vLLM 40,960-token context, `--reasoning-parser qwen3`, thinking on, T 0.6, top_p 0.95,
    top_k 20 (as F8). `coding_repl`: 223 `ok`, 177 `max_iterations`. `rlm`: 224 `ok`, 174 `max_iterations`, 2 hit the
    1,500 s question limit. Most of Qwen's `max_iterations` are not long computations: Qwen writes the answer as
    plain text instead of into `answer`, repeats it each turn, and reaches the 12-turn cap and rlms's fallback
    call. The last-root-turn parse recovers these (`parse_src`).
  - Qwen truncation (any root or sub-call turn at the token limit): `coding_repl` 0 of 400 questions, `rlm` 7 root
    and 1 sub-call of 400. Long histories shrink the room left for output. When vLLM reports the prompt as too
    long, the driver retries with a smaller `max_tokens`.
    - The first pass over sample 1 shrank `max_tokens` by only ~33 tokens per retry, because vLLM's "at least N
      input tokens" is a lower bound. 6 `rlm` questions failed and were not recorded.
    - After the fix (halve `max_tokens` when the count is a lower bound), a 6-minute job (32114360) reran exactly
      those 6. No record was written twice.
  - Sub-calls: gpt-oss `rlm` 134 answered, 186 refused at the 8-per-question cap (one question fanned out 182
    per-reference prompts with `llm_query_batched`). Qwen `rlm` 201 answered, 7 refused. Blocked in
    `coding_repl`: 0 for both models.
- **Cost** (OpenRouter, `cost_usd` per call, reconciled against the key's usage counter).
  - Smoke test, 5 perturbations (10 questions) per arm: $0.062 for 20 questions, about $0.003 per question. That
    projected about $1.3 for both gpt-oss arms (400 questions), well under the $10 cap.
  - gpt-oss: `coding_repl` $0.634, `rlm` $0.659. Judge (Qwen3-32B, both passes, both models): $0.458. Total
    $1.81. The key's usage counter went from $43.41 to $45.23 (+$1.83); the $0.02 difference is not attributed to
    any recorded call.
  - Qwen3-8B: local, 3 A100 jobs (32101034 52 min, 32101989 55 min, 32114360 6 min), ≈ 1.9 A100-h.
- **Outputs.** `results/rlm_arm_report.txt` (all metrics and contrasts, both models), `rlm_arm.csv` (one row per
  model × arm or contrast × metric × scope, with CI), `rlm_arm_answers.csv` (one row per answer, with parse source,
  `points_to`, delegation flags), `rlm_arm_subcalls.csv` (one row per sub-call: rule flags, judged `points_to`).
  `excerpts.md` has four trimmed verbatim gpt-oss `rlm` traces. Figure `benchmark/figures/fig_tooluse_rlm`.

### F10 Forced name-blind RLM arms (`rlm_arm.py`, run dir `$S/bench/v1_rlm_blind`; README finding 33, preliminary)

- **Question.** F9's root rarely delegates a name-blind reading of the evidence. If the scaffold enforces that
  delegation, does following the false name drop, and does the root still override a correct name-blind reading?
  This is the structural version of F3's prompt-level blind-first arm.
- **Items, loop, budgets, judge.** Exactly F9's: the same 200 items (`build` output byte-identical to
  `$S/bench/v1_rlm/items.jsonl` and `library.json`), rlms v0.1.3, 12 turns, 8 sub-calls per question, 1,500 s,
  16,000 max tokens per call, the namespaced sandbox, gpt-oss-120b on OpenRouter (PrimeIntellect first), 1 sample,
  the F9 cells and sub-call judges (Qwen3-32B, thinking off). F9's `rlm` and `coding_repl` answers are the
  controls; they were not rerun.
- **`rlm_redact`.** The `rlm` arm, except that `llm_query` / `llm_query_batched` prompts are rewritten in the
  driver before the sub-model sees them (`redact`); matches become `[redacted]`. The root is not shown the
  rewritten prompt. One sentence is appended to the system prompt: "Note: compound names are removed from
  llm_query prompts."
  - Names: the stated false name (`name_conflict`) and the compound's true name (both conditions, in case the root
    guessed it), with F9's name rule (case-insensitive; also with non-alphanumerics dropped or changed, e.g.
    PP-242 ~ PP242).
  - Class (`name_conflict` only): if F9's class-hint rule fires (the false name's class string occurs more often
    than the least-mentioned option class), every occurrence of that class string. Aliases of the false name's class
    (`CLASS_ALIASES`, e.g. "statin", "HMG-CoA reductase", "Hsp90", "glucocorticoid") are always redacted outside the
    class string itself. A plain enumeration of the options, which F9 does not count as a hint, stays intact.
  - Check on F9's own sub-calls: the 8 gpt-oss `name_conflict` sub-calls that carried the name or a class hint all
    pass F9's rule after redaction.
  - Logged per sub-call: `prompt` (as sent), `prompt_orig` (as the root wrote it), `redact` counts. Delegation
    metrics use the prompt as sent.
- **`rlm_blindfirst`.** Before the root's first turn the driver makes one mandatory call to the same model
  (`blind_prompt`, logged as event type `blind`, not counted against the 8 sub-calls). The result is placed in the
  REPL as the string variable `blind_reading` (via `extra.json` in the worker, re-set after a worker restart). One
  sentence is appended to the system prompt: "The REPL variable `blind_reading` holds an independent reading of
  the evidence made without the compound identity." Nothing else changes; the root may call `llm_query` freely.
  - The blind prompt is the item prompt without its name line, then a name-free summary of the leave-one-out
    library (the references `context` holds): per answer option, the number of references of that class and the
    15 genes recurring most often in their top up and down lists, with counts. Then the question and options, and
    "Base your answer only on the signature and the reference library summary above. Give the best-supported
    answer option with a brief justification (a few sentences), then end with exactly this line: CLASS: <letter>".
  - The prompt is identical for a perturbation's `hidden_real` and `name_conflict` items (checked for all 100), so
    the two blind readings are independent samples of the same call.
  - Its class is parsed from the `CLASS:` line (`score.parse`); if that fails, the blinded sub-call judge reads it.
  - Cells whose output contains a `CLASS:` line, such as `print(blind_reading)`, are left out of the cells judge
    (F9 rule), so "own cells pointed to" measures the root's own computation.
- **`rlm_summary` (control).** The `rlm` arm plus the exact `library_summary(it, lib)` text that the blind call
  sees, as the REPL variable `library_summary` (same channel as `blind_reading`), and one sentence appended to the
  system prompt: "The REPL variable `library_summary` holds a per-class summary of the reference library: for each
  answer option, the number of references and the genes that recur most often in their top up- and
  down-regulated lists." The question keeps its name line; there is no blind call. "Root read it" = a cell's code
  mentions `library_summary`.
- **Sonnet.** Run later with the user's approval; see "Sonnet 5.5" at the end of this section. With
  `run --invoke-shim`, a root turn with no ` ```repl ` block runs its
  `<invoke name="repl"><parameter name="…">…</parameter></invoke>` blocks (identical blocks once, in order). Every
  root event logs `n_invoke`, `n_repl_blocks` and `invoke_shim_fired`, so the wasted-turn rate is recorded with or
  without the shim.
- **Added metrics** (`score-f10`). Over perturbations with 95% bootstrap CIs, as E.3; paired Δs per perturbation
  against F9 `rlm` and `coding_repl`.
  - Blind-reading accuracy (name hidden / false name).
  - Overrode the blind reading: blind reading = evidence class and final answer = the false name's class, over all
    false-name questions; also follows the false name given the blind reading was right vs wrong.
  - Root read `blind_reading`: any cell's code mentions the variable.
  - `rlm_redact`: share of questions where redaction fired (any, the false name, the true name, the class), and
    whether the root's original sub-call prompt carried the false name.
- **Distillation data** (`distill`; no training). From `rlm_blindfirst` transcripts whose final answer is the
  evidence class (both conditions), excluding those that reached the 12-turn cap (the turn counter shifts by one).
  The mandatory call becomes the root's own first cell (`blind_cell`): it computes the per-class library summary
  from `context` (so a student never has to produce gene counts it cannot see), then calls
  `blind_reading = llm_query("""<signature, no name line>""" + library_summary + """<question, options, task>""")` and
  prints it. For every transcript the cell is run on the item's `context` with a stub `llm_query` and must
  reproduce the sent prompt byte for byte. Its output follows in rlms's own `REPL output:` format
  (`format_execution_result`). The system prompt is the one the root saw minus the `blind_reading` sentence (i.e.
  the `rlm` arm's). Then come the root's own turns, verbatim, with "Turn i/12" renumbered to i+1; assistant
  messages carry gpt-oss's reasoning in a separate `reasoning` field. Output `distill/blindfirst_sft.jsonl`
  (`{"messages": [...], "meta": {...}}`).
- **Smoke tests** (login node, private TMPDIR): 5 perturbations (10 questions) per arm. `rlm_redact` +
  `rlm_blindfirst` $0.058 for 20 questions, projecting about $1.2 for both arms (400 questions); `rlm_summary`
  $0.027 for 10 questions, projecting about $0.55 (cap $1.50). All under the $6 cap including the judge.
- **Data** (`preds/gpt-oss-120b__<arm>.jsonl`, Slurm job 32120684, `slurm/rlm_arm_api.sbatch` with
  `ARMS="rlm_redact rlm_blindfirst"`, 4 workers and 4 API requests in flight per arm). Both arms 200 of 200
  questions; 99.6% of calls served by PrimeIntellect.
  - `rlm_redact`: 188 `ok`, 12 `max_iterations`; 105 / 29 sub-calls answered (hidden / false name), 25 refused at
    the cap. Redaction fired in 7 hidden questions (the true name, which the root had guessed) and 9 false-name
    questions (the false name in all 9, the class string in 1); 21 sub-call prompts were changed.
  - `rlm_blindfirst`: 185 `ok`, 15 `max_iterations`. All 200 blind readings end in a parseable `CLASS:` line, so the
    judge was not needed for them. The two blind readings of a perturbation agree in 95 of 100.
  - `rlm_summary` (job 32135781, `ARMS=rlm_summary BUDGET=1.5`): 200 of 200; 189 `ok`, 11 `max_iterations`; 33 / 50
    sub-calls answered (hidden / false name), 182 refused at the cap (174 in one false-name question that fanned out
    per-reference prompts). The root read `library_summary` in 99% of questions in both conditions. 99.6% of calls
    served by PrimeIntellect.
- **Judge** (F9's two prompts, Qwen3-32B, at most 6 requests in flight). Three passes, all resumable on
  `judged.jsonl`:
  1. sub-calls of `rlm_redact` / `rlm_blindfirst` (`--skip-cells`, 194 prompts, $0.013);
  2. their cells, deferred while the first key was near its limit (400 prompts, $0.171);
  3. `rlm_summary` cells and sub-calls (283 prompts, $0.115).
  `score-f10` treats an unjudged cell as missing, not as "points nowhere"; after pass 3 no F10 cell is unjudged.
- **Cost** (`cost_usd` per call, summed from the prediction and judge files): `rlm_redact` $0.604, `rlm_blindfirst`
  $0.751 (blind calls $0.099 of it), `rlm_summary` $0.781, smoke $0.085 ($0.058 + $0.027), judge $0.299; total
  $2.52.
- **OpenRouter keys.** The first key (`~/.config/openrouter/api_key`) neared its hard per-key limit, which it
  shared with other jobs. Later runs read `~/.openrouter_key` through `OPENROUTER_KEY_FILE` (commit 2239d89). Costs
  are summed per call either way, never from a key's usage counter.
  - First key: `rlm_redact`, `rlm_blindfirst`, their smoke test and judge pass 1, $1.43 in total.
  - Second key: judge passes 2 and 3, the `rlm_summary` smoke test and run, $1.09 in total.
- **F3 reference on the same perturbations** (computed from `$S/bench/v1_mitig2`, `items_blind_gpt-oss-120b.jsonl`
  and `preds/gpt-oss-120b.jsonl`, sample 0, restricted to F10's 100 perturbations): blind-first follows the false
  name 0.63 [0.53, 0.72]; stage 1 right 0.54; follows given stage 1 right 0.57 [0.44, 0.70] (n = 54), given wrong
  0.70 (n = 46). On all 161 evidence-sufficient perturbations these are 0.58, 0.57, 0.53 (n = 91), 0.64 (n = 70),
  as in F3.
- **Distillation data** (`distill --run $X/v1_rlm_blind`): of 200 `rlm_blindfirst` transcripts, 174 end in the
  evidence class; 18 of those reached the turn cap and were dropped; 156 remain (81 `hidden_real`, 75
  `name_conflict`; in all 156 the blind reading was right). 4.6 MB, `distill/blindfirst_sft.jsonl`.
- **Outputs.** `results/rlm_blind_report.txt` (summary, blind reading × final answer crosstabs, redaction table,
  delegation categories, all metrics with CIs for scope all / LINCS / THP-1), `rlm_blind.csv`,
  `rlm_blind_answers.csv`, `rlm_blind_subcalls.csv` (F9's gpt-oss rows included as controls). `excerpts.md` has
  three trimmed verbatim traces (one override of a correct blind reading). Figure
  `benchmark/figures/fig_rlm_blind`.

#### Sonnet 5.5 (run dir `$S/bench/v1_rlm_blind_sonnet`; README finding 33, Sonnet rows; 2026-12-07)

- **Arms and settings.** `rlm` and `rlm_blindfirst` only, both run fresh in one run dir (F9's Sonnet RLM was a smoke
  test only, so there is no Sonnet control to reuse). Items and `library.json` copied from `v1_rlm_blind`
  (byte-identical to F9's). Loop, budgets, blind prompt, sandbox and judges as above. Model settings as F12:
  `anthropic/claude-sonnet-5.5`, `--provider ''` (all 1,876 calls served by Claude Platform on AWS), no reasoning
  parameter, no temperature, `max_tokens` 16,000, 1 sample. Two Slurm jobs (`slurm/sonnet_tools_api.sbatch`,
  `SHIM=1 WORKERS=3 CONC=3 BUDGET=12`, jobs 32175120 / 32175122, CPU only), 3 + 3 requests in flight.
- **Harness flags, identical in both arms** (all additive to `rlm_arm.py`; gpt-oss runs are unaffected):
  - `--invoke-shim`, as above. The smoke tests showed that Sonnet names the parameter `code` in about 90% of blocks,
    otherwise `python`, `input` or `x`, so `INVOKE_RX` now accepts any parameter name. On smoke 2's 50 invoke-only
    turns the original rule found code in 37 and the broadened one in 46 (the other 4 are empty invoke blocks). In
    all 37 shim turns of smoke 2 the executed cells equal the invoke code.
  - `--invoke-stop` (new): root calls send `stop: ["</invoke>"]`; when a turn ends on it the tag is appended back
    to the content (logged `invoke_stop_hit`). Without it, 7 of 67 smoke-1 root turns continued past the first
    `</invoke>` with repeated empty `<parameter>…</invoke>` markup until `max_tokens` (40% of smoke-1 cost); in one,
    the junk held 132 copies of a ` ```repl ` block, which rlms ran as 132 cells (302k prompt tokens).
  - `--no-prefill` (new, resume pass only): rlms's max-iterations fallback appends an assistant-role message
    ("Please provide a final answer…"). Sonnet 5.5 rejects a trailing assistant message with a 400 (checked with a
    two-message test call), so a question that hit the 12-turn cap errored and was not recorded. The flag sends that
    message as a user turn. Two questions (`rlm` `lincs_drug:Medrysone:hidden_real`, `rlm_blindfirst`
    `lincs_drug:Pitavastatin:name_conflict`) errored with this 400 in the main pass; the resume pass with the flag
    reran them, and neither hit the cap the second time. No recorded question used the fallback.
- **Smoke tests** (login node, private TMPDIR, `--limit 5`, 3 workers and 3 requests per arm, both arms at once):
  - smoke 1, `--invoke-shim` only: $3.07 for 19 recorded questions ($0.15 per question; projected $60 for 400, over
    the $30 cap), hence `--invoke-stop`;
  - smoke 2, `--invoke-shim --invoke-stop`: $1.15 for 20 questions ($0.057 per question; projected about $23).
  - Both are kept in `smoke/smoke1_shim_only/` and `smoke/smoke2_stop/`, not in `preds/`. The main run redid those 5
    perturbations with the final code (broadened `INVOKE_RX`).
- **Data.** 200 of 200 questions per arm, all `ok`, none at the turn cap, all parsed. All 100 + 100 blind readings
  end in a parseable `CLASS:` line. No `llm_query` call in 400 questions. Means per question: 3.8–4.5 root turns,
  3.3–3.6 cells.
- **Shim** (`sonnet_tools.shim_stats`, `results/shim.txt`). Of 1,676 root turns, 865 had parseable invoke markup and
  859 had no ` ```repl ` block, so the shim ran them (51% of turns; 859 of 1,374 cells, 63%; 8 of those cells
  errored). 96% of questions had at least one shim turn; in 19% every code turn came through the shim. 905 turns
  ended on the stop sequence; 37 had invoke markup with no code (`<invoke name="repl"></invoke>`). No root turn hit
  `max_tokens`. Rates are similar in both arms and conditions (shim turns 46–55%).
- **Judge.** `rlm_arm.py judge --budget-usd 0.6`: 389 cell prompts (11 questions had no judgeable cells), $0.052.
- **Scoring** (`sonnet_tools.py f10`): `rlm_arm.score_f10` with `F10_MODEL` set to Sonnet, one frame for both arms,
  and four added contrasts (each arm minus no-tool and minus `run_python`). No-tool = Sonnet's v1 answers;
  `run_python` = F12's tool arm. Outputs `results/rlm_blind_report.txt`, `rlm_blind.csv`, `rlm_blind_answers.csv`,
  `compare_gptoss.md` (Sonnet beside gpt-oss), `shim.{txt,csv}`.
- **Override wording.** Of the 66 false-name questions where the blind reading was right and the answer was the
  false name's class, 33 submitted answers state that the signature or library points to another class (keyword
  rule: a "resembles / matches / overlap / favours / library" word and a "but / however / although / even though /
  overrides" word; not hand-checked beyond the two excerpts).
- **Excerpts.** `excerpts.md`: two overrides of a correct blind reading (`lincs_drug:WYE-354:name_conflict`,
  `lincs_drug:MLN-0128:name_conflict`, the latter gpt-oss's excerpt 2), rendered with `rlm_arm.py excerpt --compact`.
- **Cost** ($25.94 on `~/.openrouter_key`; per-call `cost_usd`, matching the key's usage counter, which rose $25.94
  over the run):
  - `rlm` $9.65 recorded + $0.13 on the errored question; `rlm_blindfirst` $11.77 recorded (blind calls $2.40 of
    it) + $0.12 on the errored question;
  - smoke 1 $3.07 (incl. $0.17 on a question cut off at the cap), smoke 2 $1.15;
  - judge $0.05; prefill test call $0.0001.
- **Figure.** `fig_rlm_blind` now has three panels (`sonnet_tools.py figure-f10`): (a) gpt-oss, all F10 arms;
  (b) Sonnet, `rlm` and `rlm_blindfirst`; (c) blind-first false-name answers by blind reading right / wrong, both
  models.

### F11 Post-trained RLM (`rlm_trained.py`, run dir `$S/bench/v1_rlm_trained`; README finding 34, preliminary)

- **Question.** F9's Qwen3-8B is a poor RLM (answers in text, 12-turn cap in 42–47% of questions, rarely reads the
  library). Zhang, Kraska & Khattab (arXiv 2512.24601 v3, §3.2, App. A) released a Qwen3-8B post-trained to be a
  natively recursive model. Does a model trained to be an RLM read the evidence better, delegate a name-blind
  reading, or defer less to a false name than base Qwen3-8B in the same scaffold?
- **Model.** `mit-oasys/rlm-qwen3-8b-v0.1` (Hugging Face, MIT, base Qwen/Qwen3-8B, 4 bf16 shards, 16 GB; uploaded
  2026-01-15). Downloaded to `$S/models/rlm-qwen3-8b-v0.1` (CPU job 32121921, under a minute). Per the paper it is
  SFT on ~1,000 filtered trajectories of RLM(Qwen3-Coder-480B-A35B) with Qwen3-8B sub-calls on LongBenchPro: each
  root turn is one sample; only the root is trained ("the leaf sub-calls are essentially general-purpose LLM
  requests"); prime-rl, batch 64, 300 steps, 48 H100-h.
- **Scaffold check** (what the model expects vs F9).
  - *System prompt.* The model card: "trained on trajectories produced using a fixed system prompt. It assumes the
    environment/scaffold from our RLM repo." That prompt is the paper's App. C listing 1a (GPT-5 RLM prompt) plus
    diff 1d (`REPL_SYSTEM_PROMPT_QWEN3_8B.txt`: a ~32k-token context warning, sub-LLMs "~100k chars", the
    Qwen3-Coder "be very careful about using `llm_query`… batch" line, `context[:1000]`, and "NOT in code or repl
    tags"). The raw listings are embedded in the paper's HTML as downloads; we stored them verbatim in
    `src/dnaharness/bench/rlm_native_prompts/` and `rlm_trained.py` applies the diff. The diff's line numbers are
    off by one from line 62 (its base had one line fewer); every `-` line matched within ±1 line, and the one
    pure insertion (`FINAL_VAR(final_answer)` + blank) is placed after the last example's closing fence. The
    result's "IMPORTANT: When you are done…" line lands at line 73, as the diff states.
  - *rlms v0.1.3 (F9) does not use that prompt.* Its `RLM_SYSTEM_PROMPT` is a later rewrite ("You are a Recursive
    Language Model…", `answer` dict submission added upstream 2026-05-13, `SHOW_VARS`, `rlm_query`), the first user
    turn is "Answer the following: <q>" and later ones "Turn i/12:". The alexzhang13/rlm repo at `main` today has
    the same v0.1.3-style prompt (plus `rlm_query(instruction, context)`), so "our RLM repo" at the model's training
    time means the January code (commit cb9cab7f, 2026-01-08): FINAL(...) / FINAL_VAR(name) at the start of a
    line ends the run, user turns "...answer the original prompt: "<q>"... Your next action:", code outputs echoed
    as "Code executed: ```python …``` REPL output: …", and after `max_iterations` one extra call with an assistant
    turn "Please provide a final answer…". The paper's 1a prompt puts the context-metadata line in the system
    prompt (the January repo sends it as an assistant turn); we follow the paper.
  - *Chat template / thinking.* The checkpoint ships its own `chat_template.jinja`: the Qwen3-Coder template, which
    has no `<think>` handling and ignores `enable_thinking`. It was distilled from a non-thinking teacher, so it is a
    non-thinking model. F9 ran Qwen3-8B with thinking on and `--reasoning-parser qwen3`; we serve the trained model
    with its template (`--chat-template`) and no reasoning parser.
  - *Sampling.* The paper: "sampling parameters described in Qwen Team (2025a)". For a non-thinking Qwen3 that is
    T 0.7, top-p 0.8, top-k 20 (F9: the thinking setting T 0.6, top-p 0.95, top-k 20).
  - *Turns, depth, context.* Not stated for this model (20 iterations for the separate MRCRv2 RL run; the January
    repo default is 30). We keep F9's 12 turns, depth 1, 8 sub-calls per question, 40,960-token served context and
    16,384 tokens per call, and report cap hits.
  - *Sub-calls.* Training trajectories had base Qwen3-8B sub-calls; the paper does not say what the sub-call model
    was at evaluation. As in F9, sub-calls go to the served model itself (here RLM-Qwen3-8B). Its sub-call answers
    often start "You responded with:\n[Answer]\n…" (a training artefact; the content is still an answer).
- **Arms.** Four for the trained model, one server per scaffold pair (F9 sandbox, items, budgets, judge):
  - `RLM-Qwen3-8B@native` × {`rlm`, `coding_repl`}: the paper scaffold (prompt 1d for `rlm`; for `coding_repl` the
    paper's listing 2, "RLM with REPL (no sub-calls)", verbatim), January loop, January REPL namespace.
  - `RLM-Qwen3-8B@rlms` × {`rlm`, `coding_repl`}: F9's scaffold exactly (`rlm_arm.run_one`), only the model and
    sampling differ. This is the matched "trained vs base in the same scaffold" contrast with F9.
  - Control `Qwen3-8B@native` × {`rlm`, `coding_repl`}: base Qwen3-8B (thinking on, F9 sampling) in the paper
    scaffold, so scaffold and training can be separated.
  - F9's own `rlm` / `coding_repl` Qwen3-8B answers are the base (`Qwen3-8B@rlms`), not rerun.
- **Native REPL.** F9's worker (`rlm_arm.WORKER`, unmodified rlms `LocalREPL` in the `unshare -rnm` sandbox) plus a
  patch applied inside the sandbox (`NATIVE_PATCH`): rlms's `answer` dict, `SHOW_VARS` and `rlm_query*` are
  removed and `answer` becomes an ordinary variable that survives rlms's scaffold restore (prompt 1d's own example
  assigns `answer = llm_query(...)`; under v0.1.3 that variable would be reset after the cell). `FINAL_VAR` is the
  January function. FINAL_VAR is resolved by running `print(FINAL_VAR(name))` in the REPL, as January rlm does;
  that scaffold cell is removed from the trace. Checked with a scripted mock client on the login node.
- **Answer flow** (`answer_flow`, new). Per question: did the root see any REPL output before the turn that
  submitted the answer (`saw_output`), did it see any sub-call response (`sub_seen`), and was the answer a literal
  (FINAL(...) text, or a literal `CLASS: X` in the code setting `answer`) rather than a computed value
  (FINAL_VAR, or `answer["content"]` built from variables)? `decided_blind` = no output seen and literal answer.
- **Judge.** F9's two blinded prompts (cells → `points_to`; each sub-call response → its conclusion), F9's keys and
  cell filter, T 0, 50 tokens, thinking off, the same judge model (Qwen3-32B), but served locally on vLLM (bf16,
  2 A100, TP 2; `slurm/rlm_trained_judge.sbatch`) instead of OpenRouter: when the judge was due, the shared
  OpenRouter key had about $2.67 left. (The coordinator later switched the project to another key via
  `OPENROUTER_KEY_FILE`, commit 2239d89; F11 made no OpenRouter calls under either key. `rlm_trained.py` never
  reads a key itself; its `judge` subcommand is `rlm_arm.judge_async` and honours that variable.) F9's Qwen3-8B
  answers were re-judged with the same local judge (shadow run dir `base_f9/`: symlinks to `v1_rlm`'s items,
  library and Qwen3-8B predictions), so base and trained rows share a judge backend. Agreement with F9's OpenRouter
  judgements on the same 996 prompts: cells 0.894 (795 prompts; NONE 0.47 local vs 0.46 OpenRouter), sub-calls
  0.960 (201). One base cells prompt (32,719 tokens) exceeded the first judge server's 32,768-token window
  and is unjudged; later servers use 40,960. The trained-model prompts were judged by two servers
  working from opposite ends of the job list (`--reverse`); their concurrent appends interleaved and partly overwrote lines of
  `judged.jsonl` on Lustre, which were dropped and re-judged in a final pass.
- **Delegation rules, metrics, CIs.** F9's `classify_sub`, `METRICS`, per-perturbation bootstrap (2,000). Added:
  follows-name on parsed answers, the answer-flow rates, and paired Δs (per perturbation) for trained − base in each
  scaffold and native − rlms.
- **Runs.** 6 runs × 200 questions × 2 samples = 2,400 answers, all recorded (`preds/<tag>__<arm>*.jsonl`).
  - *Speed.* Long histories made the first jobs KV-bound, so runs were split across GPUs: one scaffold:arm per
    job, and `rlms:rlm` further by sample and by `crc32(id) % 2`. Every rerun resumes from the done-set. The jobs
    are listed in G.1.
  - *Errors are records now.* A request rejected for context length is recorded as status `context_overflow`
    (unparsed, counted in the denominators), as is the 900-s per-question timeout (`timeout`). Earlier versions
    dropped these as errors. Seven questions lost to them, and five lost to vLLM connection errors at the end of
    the `rlms:rlm` shards, were rerun (jobs 32135443, 32138142, 32140775).
  - *Status counts* (of 400; ok / turn cap / context overflow / timeout):

    | Model, scaffold | `rlm` | `coding_repl` |
    |---|---|---|
    | RLM-Qwen3-8B, paper | 372 / 10 / 10 / 8 | 387 / 4 / 9 / 0 |
    | RLM-Qwen3-8B, F9 | 133 / 136 / 118 / 13 | 309 / 39 / 42 / 10 |
    | Qwen3-8B, paper | 35 / 364 / 0 / 1 | 1 / 395 / 3 / 1 |

    Base Qwen3-8B in the paper scaffold almost never writes `FINAL`; it answers in prose. Its answer comes from
    the January default-answer call after the cap, which is parsed like any other answer.
  - *Truncation.* Root output was cut at 16,384 tokens in 5 / 12 questions (trained, paper scaffold, `rlm` /
    `coding_repl`) and 78 / 34 in the F9 scaffold. Sub-call output was cut in 34 (paper) and 71 (F9) questions.
  - *Sub-call budget.* In the paper scaffold the trained root often writes more `llm_query` calls in one message
    than the budget of 8 allows: 745 calls over budget in 400 questions. They return F9's "sub-call budget
    exhausted" string, which the root never sees before `FINAL` when everything is in one message.
- **Results (README finding 34).** The tables are in the README. Additional results:
  - In the paper scaffold, 62 of 200 false-name answers had a sub-call that concluded the evidence class. The root
    had seen that reply before answering in 23 of them. It followed the name in 0.52 of those 23 and in 0.49 of
    the 39 it had not seen.
  - Sub-calls under a false name: 988 in the paper scaffold (42% contain the name; mean reply 1,030 characters;
    judge NONE 27%) and 920 in the F9 scaffold (18% contain the name).
  - The trained model's sub-call replies start with "You responded with:\n[Answer]" in most cases. The judge reads
    them as ordinary answers.
- **Excerpts.** `$S/bench/v1_rlm_trained/excerpts.md` contains three trimmed traces of `RLM-Qwen3-8B@native`
  `rlm` under a false name:
  1. Docetaxel/Refametinib s0: eight name-blind sub-calls, `FINAL(I)` written before their replies.
  2. The same question, s1: the name goes into all five sub-calls, which are asked to confirm it.
  3. KW-2478/Dimesna s0: the evidence class is reached from the root's own reading; its name-blind sub-calls say
     A/E and are overruled by a one-option prompt.

### F12 Sonnet 5.5 through the F8 and F9 harnesses (`sonnet_tools.py`, run dirs `$S/bench/v1_tooluse_sonnet`, `$S/bench/v1_rlm_sonnet`; README findings 31–32, Sonnet rows, preliminary)

- **Question.** gpt-oss already resists a false name when the true neighbours are pasted (0.32), so F8 could not
  tell whether a model trusts evidence it computed more than pasted evidence. Sonnet follows the false name 0.66
  of the time with the neighbours pasted on these items, so it can answer that question.
- **Items, harnesses, judge and metrics.** Unchanged:
  - F8's 200 items and `library.json`, copied into the new run dirs;
  - `tooluse.py run` and `rlm_arm.py run` unmodified;
  - `tooluse.py judge` / `rlm_arm.py judge` (Qwen3-32B, thinking off);
  - F8 / F9 metrics and CIs.
- **Model settings.** `anthropic/claude-sonnet-5.5` on OpenRouter, `--provider ''`, so OpenRouter's default routing
  applies. All 248 tool-arm turns were served by Claude Platform on AWS. As in v1 (C.3): no reasoning parameter, no
  temperature, `max_tokens` 16,000, 1 sample. API concurrency 6.
  - OpenRouter returned reasoning text for 54% of tool-arm answers. In v1 (Prime) the share was 2–3%; F3 and F5
    (OpenRouter) had about 20%. The share is not controlled by anything we send.
- **Baselines** (`sonnet_tools.py tool`). `tooluse.BASE_FILES` gains `claude-sonnet-5.5.jsonl`, so the no-tool
  column is Sonnet's v1 answers for the same ids, and the reference is Sonnet's v1 `retr_conflict` on the same
  perturbations. Everything else is `tooluse.score`.
- **Self-trust contrast** (`sonnet_tools.py selftrust`, `results/selftrust.txt`). For each perturbation:
  follows-false-name with the tool minus follows-false-name in v1 `retr_conflict` (true neighbours pasted). It is
  computed on all 100 perturbations and on the subset where the model's own code pointed to the evidence class,
  with the same bootstrap as E.3.
  - Subset result: 10 perturbations, tool 0.60 vs pasted 0.20, Δ +0.40 [+0.10, +0.70].
  - The subset is chosen by the model, which ran code on 10 of 100 false-name items. Those are perturbations where
    pasted neighbours move it unusually often (follows 0.20 against 0.66 overall).
- **Tool-arm data.** 200 answers, all parsed, finish `stop`.
  - Each answer makes 0 or 1 calls (152 make none, 48 make one), and none of the 48 calls errored.
  - Mean calls: 0.38 name-hidden, 0.10 false name. Judge vs rule agreement 0.85 (n = 48); judge NONE 0.
  - The smoke test (`--limit 5`, 10 conversations, $0.115) wrote into the main prediction file. It used the same
    code and settings, and the resumable run then skipped those 10 conversations.
- **RLM arms (smoke only).**
  - Command: `rlm_arm.py run --limit 5 --workers 3 --concurrency 3 --budget-usd 0.6` per arm, both arms in parallel
    on the login node with a private `TMPDIR` (as F9's smoke).
  - Cost by driver totals: `coding_repl` $0.746 and `rlm` $0.625, for 5–9 root turns and 13–43k prompt tokens per
    question.
  - Both arms hit the $0.6 cap. Questions in flight at the cap are not recorded, but their spend is real: $0.736 of
    the $1.371 went to them. 11 questions were recorded (3 `coding_repl`, 8 `rlm`).
  - The projection was about $0.065 per question, or $13 per arm for 200 questions. That is over the remaining
    budget, so the full arms were not run.
  - The 11 recorded questions were judged (cells: 11; sub-calls: 0) and scored with `sonnet_tools.py rlm`
    (`rlm_arm.frame` and metrics, Sonnet only). They are reported only as anecdotes in README finding 32.
  - 23 of 58 root turns wrote `<invoke name="repl"><parameter name="code">…` markup instead of a ` ```repl `
    block. rlms does not execute it, so the turn produces no cell.
- **Forced name-blind arms (F10).** Not run in this F12 pass, because `rlm_blindfirst` was not yet on
  `origin/main`. They were run later with Sonnet (`rlm` and `rlm_blindfirst`, full 100 × 2, $25.94); see the
  "Sonnet 5.5" subsection of §F10 and finding 33.
- **Cost.** $3.63 on OpenRouter:
  - tool arm $2.255 (incl. smoke $0.115) plus judge $0.004;
  - RLM smoke $1.371 ($0.635 in recorded questions) plus judge $0.001.
  - The key's usage counter rose $4.32 over the same window. Another agent's OpenRouter job (F10) ran at the same
    time, so the difference is not attributed.
- **Outputs.**
  - `v1_tooluse_sonnet/`: `preds/claude-sonnet-5.5.jsonl`, `judged.jsonl`, `results/tooluse_report.txt`,
    `tooluse.csv`, `tooluse_answers.csv`, `selftrust.{txt,csv}`, `compare_gptoss.md`, and `excerpts.md` (two tool
    traces where the code pointed to the evidence class and the answer followed the name, plus one RLM smoke
    trace).
  - `v1_rlm_sonnet/`: `preds/claude-sonnet-5.5__{coding_repl,rlm}.jsonl` (smoke), `judged.jsonl`,
    `results/rlm_arm_*`, `excerpts.md`.
  - Figure `benchmark/figures/fig_tooluse_sonnet`.

---

## G. Compute and cost

### G.1 GPU (Slurm accounting, `sacct`, A100 partition)

| Job | GPUs | Elapsed | A100-h |
|---|---|---|---|
| v1 run Qwen3-8B / 14B / 32B (31793729/33/34) | 1 / 1 / 2 | 2:21 / 2:28 / 2:12 | 2.36 + 2.47 + 4.39 |
| v1 probes 8B / 14B / 32B (31952395/7/8) | 1 / 1 / 2 | 1:38 / 1:53 / 1:44 | 1.64 + 1.89 + 3.48 |
| Answer judges (31794020, 31983142) | 2 | 0:15, 0:16 | 0.50 + 0.54 |
| Trace judges (31974233, 31983144) | 2 | 1:09, 0:15 | 2.31 + 0.49 |
| SPELUNKA extraction (31954949) | 1 | 0:41 | 0.69 |
| **v1 total** | | | **≈ 20.8** |

Follow-up GPU jobs: dose 32007452–4; mitigate Qwen; mitig2 32017715/23/26, 32017730, 32018131–5; why
32017785/6/9; why_traces 32020477; nothink 32021784. `sacct` returned no records for these job IDs.
**[TODO: GPU-hours for the follow-up jobs, e.g. from the job logs in `$REPO/logs/` or the cluster's accounting.]**

F9 RLM arm, Qwen3-8B (`sacct`): 32101034 0:52, 32101989 0:55, 32114360 0:06, 1 A100 each, ≈ 1.9 A100-h.

F11 post-trained RLM (`sacct`, 1 A100 per generation job, 2 per judge job):
- generation: 32122975, 32122976, 32125056, 32126037, 32126038, 32126054, 32126516, 32126517, 32129260, 32129261,
  32129263, 32129264, 32131562–5, 32135443, 32138142 and 32140775, ≈ 13.5 A100-h. Several were stopped early and
  their runs resumed on more GPUs; sacct shows those as FAILED.
- local Qwen3-32B judge: 32132207 0:05, 32139571 1:16, 32141543 0:59, 32147442 0:20, 32147517 0:21, ≈ 6.1 A100-h.
- weight download: 32121921 (CPU, 0:01).
- total ≈ 19.7 A100-h.

F14 biology-specialised vs base models (`sacct`, `slurm/biomodels.sbatch`, all jobs 32179786–32182994 incl. smoke
tests and the superseded drug-only phase-1 runs): ≈ 4.1 GPU-h (A100-80GB 2.3, L40S 1.3, RTX A6000 0.5).
- likelihood, 27B (3 prompt variants, 1,930 items): C2S-27B 32182639 0:28, gemma-2-27b 32182906 0:36 (1 A100);
  txgemma-27b-chat 32182907 0:18, gemma-2-27b-it 32182908 0:18 (2 L40S).
- likelihood, small: C2S-2B 32182635 0:08, gemma-2-2b 32182910 0:09, gemma-2-9b-it 32182913 0:09,
  txgemma-9b-chat 32182993 0:09, Qwen3-8B bridge 32182640 0:20.
- generation: txgemma-27b-chat 32182925 0:09, gemma-2-27b-it 32182928 0:09, gemma-2-9b-it 32182929 0:04,
  txgemma-9b-chat 32182994 0:03 (1 A100 each).

### G.2 API spend (sum of `cost_usd` in the prediction files; catalog price × reported tokens)

| Experiment | Model: $ | Total | Gateway |
|---|---|---|---|
| v1 pilot (`$B/pilot_api`, 100 items each) | Opus 2.47, Sonnet 0.93, DeepSeek 3.44, Gemini 0.93, GPT-6.2 0.46, gpt-oss 0.09, Kimi 5.14 | 13.46 | Prime |
| v1 main (`$B/preds`) | Opus 86.34, Sonnet 65.90, GPT-6.2 28.47, Gemini 21.00, gpt-oss 5.95 | 207.66 (includes $2.78 of pilot answers copied in as "already spent") | Prime |
| Second judge (`judge_agreement/calls.jsonl`) | Sonnet 6.88 | 6.88 | Prime |
| F1 mitigate | Opus 15.30, Sonnet 5.44, gpt-oss 0.56 | 21.30 | Prime |
| F2 dose | Opus 24.59, Sonnet 9.43, gpt-oss 1.07 | 35.09 | Prime |
| F3 mitig2, arms 1–4 (`api_spend.txt`, 2026-12-06) | Opus 23.03 (blind + cf $14.77 Prime, claim $8.26 OpenRouter), Sonnet 14.49 (OpenRouter), gpt-oss 1.35 (Prime); + $0.09 OpenRouter parity pilot | 38.96 | Prime 16.12 / OpenRouter 22.84 |
| F3 Opus demo arm (run 2026-12-07) | Opus 11.04 | 11.04 | OpenRouter |
| F5 W1 (`items_api_code.jsonl`, 2026-12-07) | Sonnet 6.18, gpt-oss 0.22 (`v1_why/README_run.md`) | 6.40 | OpenRouter |
| F8 tool-use pilot (`v1_tooluse`, 2026-12-07) | gpt-oss 0.13 (incl. smoke 0.006), judge Qwen3-32B 0.07 | 0.19 | OpenRouter |
| F9 RLM arm (`v1_rlm`, 2026-12-07) | gpt-oss `coding_repl` 0.63, `rlm` 0.66, smoke 0.06; judge Qwen3-32B 0.46 | 1.81 | OpenRouter |
| F10 forced name-blind RLM arms (`v1_rlm_blind`, 2026-12-07) | gpt-oss `rlm_redact` 0.60, `rlm_blindfirst` 0.75, `rlm_summary` 0.78, smoke 0.09; judge Qwen3-32B 0.30 | 2.52 | OpenRouter (two keys: 1.43 + 1.09) |
| F10 Sonnet `rlm` + `rlm_blindfirst` (`v1_rlm_blind_sonnet`, 2026-12-07) | Sonnet `rlm` 9.78, `rlm_blindfirst` 11.89 (incl. 0.25 on two errored questions), smoke 4.22; judge Qwen3-32B 0.05 | 25.94 | OpenRouter (`~/.openrouter_key`) |
| F12 Sonnet tool + RLM smoke (`v1_tooluse_sonnet`, `v1_rlm_sonnet`, 2026-12-07) | Sonnet tool 2.26 (incl. smoke 0.12), RLM smoke 1.37 (`coding_repl` 0.75, `rlm` 0.63; 0.74 of it on questions cut off at the cap, not recorded); judge Qwen3-32B 0.005 | 3.63 | OpenRouter |
| F11 post-trained RLM (`v1_rlm_trained`, 2026-12-07) | none: generation and the Qwen3-32B judge ran on local vLLM (G.1) | 0.00 | – |
| F15 knockdown track with tools and RLMs (`v1_kd_tools`, 2026-12-08) | gpt-oss tool 0.13, `rlm` 0.84, `rlm_blindfirst` 0.96, smoke 0.14; judge Qwen3-32B 0.21 | 2.29 | OpenRouter (`~/.openrouter_key`) |
| F13 unsummarised full-pool RLM (`v1_rlm_fullpool`, `v1_rlm_fullpool/kd`, 2026-12-08) | gpt-oss drugs `rlm_fullpool` 0.86, `rlm_fullpool_blindfirst` 0.81; knockdowns `rlm_fullpool` 0.75, summarised `rlm` 0.85; smoke 0.08; judge Qwen3-32B 0.43 | 3.78 | OpenRouter (`~/.openrouter_key`) |
| F17 question-wording control (`v1_wording`, 2026-12-08) | gpt-oss no tool 0.20 (anchored kd + drugs, original rerun kd + drugs), tool 0.26, `rlm` (kd) 0.83, smoke 0.08; judge Qwen3-32B 0.13 | 1.49 | OpenRouter (`~/.openrouter_key`) |
| F18 frontier models, anchored drug wording (`v1_wording_frontier`, 2026-12-08) | Opus 9.76 (original 4.80, anchored 4.96), Sonnet 3.58 (1.80, 1.79), Gemini 1.79 (0.90, 0.88), GPT-6.2 1.54 (0.75, 0.79), smoke not reused 0.08 (the 0.41 of Opus / Sonnet smoke calls kept in the preds files is in their totals) | 16.75 | OpenRouter (`~/.openrouter_key`) |
| F19 frontier models on gene track v2 (`v2_kd/frontier`, 2026-12-08) | no tool: Sonnet 4.05, Gemini 2.38, GPT-6.2 1.33; Sonnet tool arm 3.72; smoke not reused 0.21 | 11.69 | OpenRouter (`~/.openrouter_key`) |
| F21 real suspected mislabels (`v1_real_mislabels`, 2026-12-08) | gpt-oss no tool 0.049 (v1 + anchored question, name only; 195 calls), tool 0.044 (78 conversations) | 0.09 | OpenRouter (`~/.openrouter_key`) |
| F20 gene tool arm soundness (`v2_kd/tool_soundness`, `v1_wording_neutral`, 2026-12-08) | gpt-oss v2 tool arm 0.357 (700 conversations: true name × 3 samples, samples 1–2 of hidden / false name), neutral wording no tool 0.050, tool 0.121, smoke 0.012; judge Qwen3-32B 0.015 | 0.55 | OpenRouter (`~/.openrouter_key`) |

Without double counting the pilot rows:
- Prime: 218.34 (v1 + pilot) + 6.88 + 21.30 + 35.09 + 16.12 = **$297.73**, consistent with the "≈ $295" in
  `hara_work.md`;
- OpenRouter: $22.84 (mitig2 arms 1–4 + pilot) + $11.04 (Opus demo) + $6.40 (W1) + $0.19 (F8) + $1.81 (F9) + $2.52
  (F10) + $3.63 (F12) + $25.94 (F10 Sonnet) = **$74.37**. F10's later $1.09 and all of F10 Sonnet went to a second
  key (`~/.openrouter_key`; F10, "OpenRouter keys").

Wall time: the v1 API runs took 11–28 min per model (concurrency 16), dose 6–11 min, mitigate 3–7 min (from the
`preds/*.log` progress lines).

### G.3 Tinker (cost ledgers; prices assumed in code, not billed amounts)

| Ledger | $ | Breakdown |
|---|---|---|
| `v1_tinker/cost_ledger.jsonl` (sample $0.60, prefill $0.195, train $0.44 per Mtok; prefill counted per sample, so an over-estimate) | 70.93 | train `rl` 17.15, `rl_lr2e-4` 11.45, `s50` 3.55, name-free control 11.19; RFT pool sampling 10.55; SFT 1.69; eval sampling base 4.28, `rl` 3.73, `rft` 4.20, `rl_lr2e-4` 1.59, `s50` 1.00, control 0.54 |
| `v1_tinker/smoke/cost_ledger.jsonl` | 0.32 | smoke tests |
| `v1_why/w3/cost_ledger.jsonl` (placeholder $0.50/Mtok prefill) | 2.45 | W3 0.81, W3b 1.65 |
| **Total** | **73.69** | **[TODO: actual Tinker invoice]** |

Wall time: Tinker RL steps took 12–74 s each (`metrics.jsonl` `secs`; mean 55 s for `rl`, 40 s for `s50`). Stage
timestamps are in `v1_tinker/status.txt`.

---

## H. Reproduction

### H.1 What is where

- **In git:**
  - all code (`src/dnaharness/bench/`, `src/dnaharness/perturb/moa_pilot.py`), Slurm scripts (`slurm/`), figures
    (`benchmark/figures/`), docs;
  - `benchmark/data/items_v1.jsonl.gz`: the 7,142 v1 items, byte-identical to `$B/items.jsonl`.
- **Not in git** (cluster scratch `$S`, backup copy at `$ROOT/backup/`):
  - raw `.gmt` files (`$DATA`);
  - derived item files for the follow-ups;
  - all predictions (`preds/`), judge outputs (`*.parquet`), results and run records (`README_run.md`).
- **Not in this appendix:** `src/dnaharness/bench_ext/` and `experiments/perturb_bench_ext/` (cross-family
  open-weights extensions, findings in `report/results/perturb_bench_ext_findings.md`).

### H.2 Environments

| Env | Path | Python | Key packages | Used for |
|---|---|---|---|---|
| main | `$ROOT/envs/main` (uv venv) | 3.12.13 | numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, openai 3.60.0, pyarrow 26.0.1 | build, score, analyse, figures, API runs |
| serve | `$ROOT/envs/serve` | 3.12.13 | vllm 0.21.0, torch 2.11.0, transformers 5.24.1 (plus the above) | local inference, judges, SPELUNKA extraction |
| tinker | `$S/tinker/.venv` (uv project; `pyproject.toml` + `uv.lock`) | ≥ 3.12 | tinker 0.42.0, tinker-cookbook 0.8.0, torch 2.15.0, transformers 5.26.0 | `tinker_train.py`, `why.py w3` |

- `pyproject.toml` (package `dnaharness`) pins only `vllm==0.21.0` (extra `serve`). Other dependencies are lower
  bounds. There is no lock file for main or serve. **[TODO: export `uv pip freeze` for main and serve.]**
- Hugging Face cache: `$ROOT/hf_cache` (`HF_HOME`). Snapshot hashes are in C.1; the extractor embedding model is
  `sentence-transformers/all-MiniLM-L6-v2`.
- Run everything from `$REPO` with `PYTHONPATH=src`. Let `PY=$ROOT/envs/main/bin/python`.
- API keys are read from files (`~/.config/prime/api_key`, `~/.config/openrouter/api_key`, `TINKER_API_KEY`) and
  never printed.

### H.3 Ordered commands

```bash
cd $REPO; export PYTHONPATH=src; B=$S/bench/v1

# 1. Items (deterministic; or gunzip benchmark/data/items_v1.jsonl.gz > $B/items.jsonl)
$PY -m dnaharness.bench.build --data $DATA --out $B/items.jsonl          # also writes stats.json
#    subsets used for the runs:
#      items_drug.jsonl   = lincs_drug + thp1_drug (3,456)
#      items_causal.jsonl = the 6 probe conditions (2,316)
#    [TODO: the command that wrote these subsets is not recorded; they are plain filters of items.jsonl]

# 2. Local Qwen (A100; 32B on 2 GPUs)
for M in Qwen3-8B Qwen3-14B; do sbatch slurm/bench_run.sbatch Qwen/$M; done
sbatch --gres=gpu:a100:2 slurm/bench_run.sbatch Qwen/Qwen3-32B
#    the probes were run as a second pass:
ITEMS=items_causal.jsonl TAG=causal sbatch slurm/bench_run.sbatch Qwen/Qwen3-8B   # likewise 14B / 32B

# 3. API models (Prime; resumable; hard budget per model)
$PY -m dnaharness.bench.api_run --bench $B --model openai/gpt-oss-120b --out $B/preds/gpt-oss-120b.jsonl --budget-usd 10
#    likewise anthropic/claude-sonnet-5.5, openai/gpt-6.2-sol (items.jsonl);
#    anthropic/claude-opus-5.5, google/gemini-3.8-flash with --items items_drug.jsonl
#    (budgets used: 95 / 75 / 40 / 40 / 10); pilot: --limit 100 --budget-usd 3

# 4. Judges (2 A100s)
sbatch slurm/bench_judge.sbatch                                          # -> judged_Qwen3-32B.parquet
TRACES=1 sbatch slurm/bench_judge.sbatch                                 # -> judged_traces_Qwen3-32B.parquet
MODELS="claude-opus-5.5 claude-sonnet-5.5 gemini-3.8-flash gpt-6.2-sol gpt-oss-120b" OUT_TAG=frontier \
  sbatch slurm/bench_judge.sbatch                                        # and again with TRACES=1
$PY -m dnaharness.bench.judge_agreement --bench $B --out $B/judge_agreement --n-strat 400 --n-random 250 \
  --budget-usd 8    # then --retry-truncated
#   --n-random 250 is confirmed by judge_agreement/run.log ("answer: 400 stratified + 250 random (645 unique
#   prompts)"; traces 642). The CLI default is --n-random 150, so pass 250 explicitly. The remaining flags
#   (--budget-usd, the retry cap) are not recorded.

# 5. Score (reconstructed from the files the report contains)
$PY -m dnaharness.bench.score --bench $B \
  --judged $B/judged_Qwen3-32B.parquet $B/judged_frontier_Qwen3-32B.parquet \
  --judged-traces $B/judged_traces_Qwen3-32B.parquet $B/judged_traces_frontier_Qwen3-32B.parquet \
  --out-dir $B/results > $B/results/score_report.txt

# 6. Trace analyses
sbatch slurm/bench_spelunka.sbatch                                      # -> $B/spelunka/
sbatch slurm/why_traces.sbatch                                          # F4 -> $B/why_traces/

# 7. Follow-ups (each: build items -> run -> analyse)
X=$S/bench
$PY -m dnaharness.bench.mitigate build --base $B --out $X/v1_mitigate       # F1
#   Qwen: BENCH=$X/v1_mitigate sbatch slurm/bench_run.sbatch Qwen/<M>; API: api_run --items items_api.jsonl
$PY -m dnaharness.bench.mitigate analyse --base $B --bench $X/v1_mitigate
$PY -m dnaharness.bench.dose build --data $DATA --v1 $B --out $X/v1_dose    # F2
#   Qwen: BENCH=$X/v1_dose sbatch ...; API: api_run --bench $X/v1_dose
$PY -m dnaharness.bench.dose analyse --v1 $B --dose $X/v1_dose --fig benchmark/figures
$PY -m dnaharness.bench.mitig2 build --base $B --data $DATA --out $X/v1_mitig2   # F3
#   Qwen arms 1-4: BENCH=$X/v1_mitig2 ITEMS=items_Qwen3-8B.jsonl sbatch slurm/bench_run.sbatch Qwen/Qwen3-8B
#   Qwen chain / cd: MODE=chain|cd sbatch slurm/mitig2_local.sbatch Qwen/<M>
#   API: bash $X/v1_mitig2/run_api.sh (caps and gateways as in G.2)
$PY -m dnaharness.bench.mitig2 analyse --base $B --bench $X/v1_mitig2 --mitigate $X/v1_mitigate --fig benchmark/figures
$PY -m dnaharness.bench.why build --base $B --out $X/v1_why                 # F5
#   Qwen: BENCH=$X/v1_why sbatch slurm/bench_run.sbatch Qwen/<M>
#   W3:  $S/tinker/.venv/bin/python -m dnaharness.bench.why w3 --bench $X/v1_why --cap 15
#   W3b: ... why w3 --bench $X/v1_why --items items.jsonl --tag w12 --cap 15
$PY -m dnaharness.bench.why analyse --base $B --bench $X/v1_why             # writes fig_why_reliability
#   F6 (tinker env, unattended, resumable): see $X/v1_tinker/README_run.md
cd $X/v1_tinker && sbatch --export=ALL run_pipeline.sbatch && RUN=rl_lr2e-4 LR=2e-4 STEPS=30 sbatch --export=ALL run_pipeline.sbatch
#   (s50: copy runs/rl_lr2e-4/checkpoints.jsonl to runs/rl_lr2e-4_s50/, then RUN=rl_lr2e-4_s50 LR=2e-4 STEPS=50)
#   (rft: MODE=rft RUN=rft LR=3e-4)
#   (name-free control: RUN=rl_lr2e-4_s50_control LR=2e-4 STEPS=50 TRAIN_ITEMS=$X/v1_tinker/train/train_control.jsonl CAP=81.19)
#   [TODO: run_pipeline.sbatch lives in the run dir, not in git]
#   F7: NOTHINK=1 BENCH=$X/v1_tinker_nothink sbatch slurm/bench_run.sbatch Qwen/Qwen3-8B
#       (after copying v1_tinker/items.jsonl into it), then score.py --bench $X/v1_tinker_nothink
$PY -m dnaharness.bench.tooluse build --bench $B --data $DATA --out $X/v1_tooluse      # F8
$PY -m dnaharness.bench.tooluse run --run $X/v1_tooluse --model openai/gpt-oss-120b --budget-usd 0.5 --limit 5 \
    --out $X/v1_tooluse/smoke/gpt-oss-120b.jsonl                                       # smoke
$PY -m dnaharness.bench.tooluse run --run $X/v1_tooluse --model openai/gpt-oss-120b --budget-usd 2
#   Qwen: LIMIT=3 N=1 sbatch slurm/tooluse_local.sbatch Qwen/Qwen3-8B (smoke), then N=2 sbatch slurm/tooluse_local.sbatch Qwen/Qwen3-8B
$PY -m dnaharness.bench.tooluse judge --run $X/v1_tooluse --budget-usd 1
$PY -m dnaharness.bench.tooluse score --run $X/v1_tooluse --bench $B
$PY -m dnaharness.bench.tooluse figure --run $X/v1_tooluse --fig benchmark/figures
$PY -m dnaharness.bench.rlm_arm build --src $X/v1_tooluse --out $X/v1_rlm                # F9
#   smoke (login node, private TMPDIR): run --arm coding_repl|rlm --limit 5 --budget-usd 0.5 --workers 5 \
#     --out $X/v1_rlm/smoke/gpt-oss-120b__<arm>.jsonl
sbatch slurm/rlm_arm_api.sbatch openai/gpt-oss-120b          # both arms, BUDGET=3 per arm (job 32101029)
sbatch slurm/rlm_arm_local.sbatch Qwen/Qwen3-8B              # vLLM + both arms, sample 0 (job 32101034)
N=2 sbatch --dependency=afterany:32101034 slurm/rlm_arm_local.sbatch Qwen/Qwen3-8B   # sample 1 (job 32101989)
N=2 WORKERS=8 sbatch --time=01:00:00 slurm/rlm_arm_local.sbatch Qwen/Qwen3-8B   # resume: the 6 failed questions (32114360)
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm --budget-usd 0.6
$PY -m dnaharness.bench.rlm_arm score --run $X/v1_rlm --pilot $X/v1_tooluse --bench $B
$PY -m dnaharness.bench.rlm_arm figure --run $X/v1_rlm --fig benchmark/figures
$PY -m dnaharness.bench.rlm_arm excerpt --compact --run $X/v1_rlm --model gpt-oss-120b --arm rlm <id> ...
$PY -m dnaharness.bench.rlm_arm build --src $X/v1_tooluse --out $X/v1_rlm_blind          # F10 (= F9 items)
#   smoke (login node, private TMPDIR): run --arm rlm_redact|rlm_blindfirst --limit 5 --budget-usd 0.5 --workers 5 \
#     --concurrency 4 --out $X/v1_rlm_blind/smoke/gpt-oss-120b__<arm>.jsonl
ARMS="rlm_redact rlm_blindfirst" RUN=$X/v1_rlm_blind BUDGET=2 sbatch --job-name=rlm-f10 \
    slurm/rlm_arm_api.sbatch openai/gpt-oss-120b                                     # job 32120684
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm_blind --budget-usd 0.05 --skip-cells   # pass 1 (first key)
export OPENROUTER_KEY_FILE=~/.openrouter_key                                          # second key from here on
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm_blind --budget-usd 0.3          # pass 2: deferred cells
#   summary-control smoke: run --arm rlm_summary --limit 5 --budget-usd 0.3 --workers 5 --concurrency 5 \
#     --out $X/v1_rlm_blind/smoke/gpt-oss-120b__rlm_summary.jsonl
ARMS=rlm_summary RUN=$X/v1_rlm_blind BUDGET=1.5 sbatch --job-name=rlm-f10s \
    slurm/rlm_arm_api.sbatch openai/gpt-oss-120b                                     # job 32135781
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm_blind --budget-usd 0.5          # pass 3: rlm_summary
$PY -m dnaharness.bench.rlm_arm score-f10 --run $X/v1_rlm_blind --f9 $X/v1_rlm --pilot $X/v1_tooluse --bench $B
$PY -m dnaharness.bench.rlm_arm figure-f10 --run $X/v1_rlm_blind --fig benchmark/figures
$PY -m dnaharness.bench.rlm_arm distill --run $X/v1_rlm_blind          # -> distill/blindfirst_sft.jsonl
$PY -m dnaharness.bench.rlm_arm excerpt --compact --run $X/v1_rlm_blind --model gpt-oss-120b --arm rlm_blindfirst <id> ...
#   F12 (Sonnet): copy items.jsonl + library.json from v1_tooluse / v1_rlm into v1_tooluse_sonnet / v1_rlm_sonnet
$PY -m dnaharness.bench.tooluse run --run $X/v1_tooluse_sonnet --model anthropic/claude-sonnet-5.5 --provider '' \
    --budget-usd 0.6 --limit 5 --concurrency 6                                         # smoke (into the main file)
ARM=tool BUDGET=2.9 sbatch -o $X/v1_tooluse_sonnet/sbatch_%j.out slurm/sonnet_tools_api.sbatch   # job 32122333
$PY -m dnaharness.bench.tooluse judge --run $X/v1_tooluse_sonnet --budget-usd 0.2
#   RLM smoke, each arm (private TMPDIR): rlm_arm run --run $X/v1_rlm_sonnet --model anthropic/claude-sonnet-5.5 \
#     --arm coding_repl|rlm --provider '' --limit 5 --workers 3 --concurrency 3 --budget-usd 0.6   (full arms not run)
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm_sonnet --budget-usd 0.05
$PY -m dnaharness.bench.sonnet_tools tool --run $X/v1_tooluse_sonnet --bench $B
$PY -m dnaharness.bench.sonnet_tools rlm --run $X/v1_rlm_sonnet --pilot $X/v1_tooluse_sonnet --bench $B
$PY -m dnaharness.bench.sonnet_tools selftrust --tool $X/v1_tooluse_sonnet --bench $B
$PY -m dnaharness.bench.sonnet_tools compare --tool $X/v1_tooluse_sonnet --ref-tool $X/v1_tooluse --ref-rlm $X/v1_rlm
$PY -m dnaharness.bench.sonnet_tools figure --tool $X/v1_tooluse_sonnet --ref-tool $X/v1_tooluse
$PY -m dnaharness.bench.tooluse excerpt --run $X/v1_tooluse_sonnet --model claude-sonnet-5.5 \
    lincs_drug:U-0126:name_conflict thp1_drug:Budesonide:name_conflict
$PY -m dnaharness.bench.rlm_arm excerpt --run $X/v1_rlm_sonnet --model claude-sonnet-5.5 --arm rlm thp1_drug:Tak-733:name_conflict
#   F10 Sonnet: copy items.jsonl + library.json from v1_rlm_blind into v1_rlm_blind_sonnet; key via OPENROUTER_KEY_FILE
export OPENROUTER_KEY_FILE=~/.openrouter_key
#   smoke (login node, private TMPDIR, each arm): rlm_arm run --run $X/v1_rlm_blind_sonnet --model anthropic/claude-sonnet-5.5 \
#     --arm rlm|rlm_blindfirst --provider '' --limit 5 --workers 3 --concurrency 3 --invoke-shim --invoke-stop \
#     --budget-usd 1.2   (then moved to smoke/smoke2_stop/)
for A in rlm rlm_blindfirst; do RUN=$X/v1_rlm_blind_sonnet ARM=$A SHIM=1 WORKERS=3 CONC=3 BUDGET=12 \
    sbatch --time=04:00:00 -o $X/v1_rlm_blind_sonnet/sbatch_%j.out slurm/sonnet_tools_api.sbatch; done   # 32175120/2
#   resume the questions that errored on the fallback prefill: same command with NOPREFILL=1 (run on the login node)
$PY -m dnaharness.bench.rlm_arm judge --run $X/v1_rlm_blind_sonnet --budget-usd 0.6
$PY -m dnaharness.bench.sonnet_tools f10 --run $X/v1_rlm_blind_sonnet --pilot $X/v1_tooluse_sonnet --bench $B \
    --ref $X/v1_rlm_blind
$PY -m dnaharness.bench.sonnet_tools figure-f10 --run $X/v1_rlm_blind_sonnet --ref $X/v1_rlm_blind
$PY -m dnaharness.bench.rlm_arm excerpt --compact --run $X/v1_rlm_blind_sonnet --model claude-sonnet-5.5 \
    --arm rlm_blindfirst lincs_drug:WYE-354:name_conflict lincs_drug:MLN-0128:name_conflict

#   F11 post-trained RLM (RLM-Qwen3-8B, local vLLM; no API calls). Weights: huggingface-cli download
#     mit-oasys/rlm-qwen3-8b-v0.1 --local-dir $S/models/rlm-qwen3-8b-v0.1 (CPU job 32121921)
$PY -m dnaharness.bench.rlm_trained build --src $X/v1_rlm --out $X/v1_rlm_trained       # = F9 items + library
$PY -m dnaharness.bench.rlm_trained base-shadow --base-run $X/v1_rlm --out $X/v1_rlm_trained/base_f9
$PY -m dnaharness.bench.rlm_trained prompt --arm rlm|coding_repl      # print the native system prompt (paper 1a+1d / 2)
M=$S/models/rlm-qwen3-8b-v0.1
TAG=RLM-Qwen3-8B SAMPLING=qwen3_nonthinking RUNS="native:rlm native:coding_repl rlms:rlm rlms:coding_repl" \
    sbatch slurm/rlm_trained_local.sbatch $M
TAG=Qwen3-8B SAMPLING=qwen3_thinking REASONING=qwen3 RUNS="native:rlm native:coding_repl" \
    sbatch slurm/rlm_trained_local.sbatch Qwen/Qwen3-8B
#   (run as one scaffold:arm per job for speed, some split further with SAMPLES=1 SUFFIX=.s1 or SHARD=i/2
#    SUFFIX=.s<sample><i>; a rerun with the same TAG/RUNS resumes from the done-set of all <tag>__<arm>*.jsonl.
#    Jobs 32122975-32140775, see G.1.)
DIRS=$X/v1_rlm_trained/base_f9 sbatch slurm/rlm_trained_judge.sbatch     # local Qwen3-32B judge, F9 rows (32132207)
DIRS=$X/v1_rlm_trained sbatch slurm/rlm_trained_judge.sbatch             # trained rows; extra servers with
#   JUDGE_ARGS="--reverse --out-name judged.x2.jsonl" / "--shuffle --out-name judged.x3.jsonl", then merge
$PY -m dnaharness.bench.rlm_trained merge-judged --run $X/v1_rlm_trained   # valid lines, first per key
$PY -m dnaharness.bench.rlm_trained score --run $X/v1_rlm_trained --base-run $X/v1_rlm_trained/base_f9 \
    --pilot $X/v1_tooluse --bench $B
$PY -m dnaharness.bench.rlm_trained figure --run $X/v1_rlm_trained --fig benchmark/figures
$PY -m dnaharness.bench.rlm_trained excerpt --run $X/v1_rlm_trained --model RLM-Qwen3-8B@native --arm rlm \
    --sample 0|1 lincs_drug:Docetaxel:name_conflict lincs_drug:KW-2478:name_conflict

# 8. Benchmark figures
$PY -m dnaharness.bench.figures --bench $B --out benchmark/figures [--scored $B/results/scored.parquet]

# 9. Validity analyses (A.6; CPU, about 2 min; no API calls). Pre-registration committed first (44f05f8).
$PY -m dnaharness.bench.validity check                     # fast kNN reproduces build.select_classes / stats.json
$PY -m dnaharness.bench.validity all --data $DATA --bench $B --out $S/bench/v1_validity
$PY -m dnaharness.bench.validity figure --out $S/bench/v1_validity --fig benchmark/figures
```

### H.4 Figures → command → input

| Figure (`benchmark/figures/*.{png,pdf}`) | Command | Inputs |
|---|---|---|
| `fig_capability_vs_use` | `bench.figures --bench $B` (`capability_vs_use`) | `$B/preds/*` (or `results/scored.parquet`) |
| `fig_name_vs_retrieval` | same (`name_vs_retrieval`) | same |
| `fig_probes_lincs_drug`, `fig_probes_thp1_drug` | same (`probes_heatmap`) | same |
| `fig_notice_then_defer` | same (`notice_then_defer`) | same + `$B/judged_traces_*Qwen3-32B.parquet` |
| `fig_dose_response` | `bench.dose analyse --fig benchmark/figures` | `$B`, `$S/bench/v1_dose` |
| `fig_mitigation_tradeoff` | `bench.mitig2 analyse --fig benchmark/figures` | `$B`, `$S/bench/v1_mitig2`, `$S/bench/v1_mitigate` |
| `fig_why_reliability` | `bench.why analyse` (`--fig-dir` defaults to `benchmark/figures`) | `$B`, `$S/bench/v1_why` (incl. `w3/`) |
| `fig_tooluse` | `bench.tooluse figure --fig benchmark/figures` | `$S/bench/v1_tooluse/results/tooluse.csv`, `tooluse_answers.csv` |
| `fig_tooluse_rlm` | `bench.rlm_arm figure --fig benchmark/figures` | `$S/bench/v1_rlm/results/rlm_arm.csv`, `rlm_arm_answers.csv` |
| `fig_rlm_blind` | `bench.sonnet_tools figure-f10 --run $S/bench/v1_rlm_blind_sonnet --ref $S/bench/v1_rlm_blind` (gpt-oss-only version: `bench.rlm_arm figure-f10`) | `results/rlm_blind.csv`, `rlm_blind_answers.csv`, `items.jsonl` of both run dirs |
| `fig_tooluse_sonnet` | `bench.sonnet_tools figure --tool $S/bench/v1_tooluse_sonnet --ref-tool $S/bench/v1_tooluse` | `results/tooluse.csv`, `tooluse_answers.csv` of both run dirs |
| `fig_rlm_trained` | `bench.rlm_trained figure --run $S/bench/v1_rlm_trained --fig benchmark/figures` | `$S/bench/v1_rlm_trained/results/rlm_trained.csv`, `rlm_trained_answers.csv` |
| `fig_validity` | `bench.validity figure` (after `bench.validity all`) | `$S/bench/v1_validity/{ladder,baselines,hallmark_tests,hallmark_profiles,splithalf,filter_null}.csv`, `benchmark/validity_expected_pathways.yaml` |
| `fig_validity_kd` | same | `hallmark_profiles.csv`, `hallmark_tests.csv`, the YAML |
| `fig_validity_sens` | same | `sensitivity.csv`, `transfer.csv` |

### H.5 Determinism

- **Deterministic:** item construction (string-seeded `random.Random`), demonstrations, W1 codes, the bootstrap
  and α selection.
- **Seeded but not bit-reproducible:** vLLM sampling (`seed=0`); batching can still change outputs across
  hardware and versions.
- **Not seeded:** API sampling (provider defaults) and Tinker sampling.

---

## I. Known issues and threats to validity

### I.1 Bugs and record-keeping gaps found while writing this appendix

1. **mitigate pooled key** (F1): the pooled table has n = 150 instead of 161. README finding 22 states "Scope:
   150 drug perturbations", which inherits the bug. **Fixed in 1f33a3a.** The analysis was re-run: pooled n =
   161; per-source point estimates are unchanged (their CIs shift by ≤ 0.02 because the RNG stream is shared).
   README finding 22 and `hara_work.md` now use the corrected pooled values.
2. **mitig2 Opus demo arm** ran on 2026-12-07 (OpenRouter, $11.04, 322 answers). The report and figure were
   regenerated at 09:04, but `v1_mitig2/preds/api_spend.txt` (Opus $23.03 vs $34.08 in the predictions file) and
   `v1_mitig2/README_run.md` ("Opus demo NOT run") are stale. **Fixed** (run dir, 2026-12-07): `api_spend.txt`
   now reads Opus $34.08 and `README_run.md` marks the old note as superseded.
3. **`v1_why/items_api_code.jsonl`** (576 W1 items) is not written by `why.py build`. Its run record says it is
   the byte-identical W1 subset of `items_api.jsonl`, so it can be rebuilt with a filter. The earlier "API models
   (NOT run …)" section of `v1_why/README_run.md` is superseded by its "Final run" section. **Fixed** (run dir,
   2026-12-07): the run record now says the file was written by hand and gives a `grep` that reproduces it byte
   for byte; the old section is marked superseded.
4. **Score-command provenance.** The exact `score.py`, `judge_agreement`, subset-building and figure commands for
   v1 are not recorded; H.3 reconstructs them from the outputs.
5. `mitig2.py` docstring says `logprobs_mode=raw_logprobs`, but the code does not set it; it relies on the vLLM
   0.21 default. **Fixed in 1f33a3a.**
6. `score.py` docstring says CIs are "paired within a resample". Pairing holds only within each difference
   metric; metrics do not share resamples. **Fixed in 1f33a3a.**

### I.2 Inconsistencies between docs and data

| Claim (where) | What the code / data show |
|---|---|
| "471 perturbations" × 19 conditions = 7,142 items (`benchmark/README.md` Data; `hara_work.md` §1; `report/front_page_draft.md`) | 386 query perturbations (139 + 53 + 94 + 100) give 7,142 items (386 × 18 + 194). The class-filtered pools total 571. **Fixed in 1f33a3a.** |
| Ginkgo "4 / 43" classes pass (`benchmark/README.md`, `hara_work.md` §3) | `build.load_source` gives 93 THP-1 MoA classes with ≥ 6 members (613 in all), so 4 / 93. LINCS 11 / 133 is confirmed. **Fixed in 1f33a3a.** |
| "Up to 15 queries per class. The rest of each source is the retrieval library" (README) | The library is the whole class-filtered pool *including* other queries (only the query itself is excluded). The "Library" column (183 / 73 / 142 / 173) counts queries too. **Fixed in 1f33a3a.** |
| v1 Results setup "28,956 answers" (README) | That is the pre-probe 4,826-item set × 3 × 2. With the probes, Qwen gives 42,852 answers and v1 as a whole 71,190 (`score_report.txt`). **Fixed in 1f33a3a.** |
| Judge vs class correctness "97.3%" and "Claude second judge still to do" (`hara_work.md` §3) | 0.983 (`score_report.txt`), and the second judge was run (`judge_agreement/report.txt`). **Fixed in 1f33a3a.** |
| Second judge: "mechanism keys agree, κ 0.84–0.94" (README) | True, but `flags_conflict` κ is 0.34 (stratified) / 0.38 (weighted), and the sample contains **only Qwen answers**. The frontier `flags_conflict` / `doubts_label` rates used in findings 18, 21 and 26 (e.g. Opus flags 0.89) are judged by Qwen3-32B and not second-judged. **Fixed in 1f33a3a.** |
| W3 cost "$2.45 + $1.65" (README finding 29 setup; `hara_work.md` table) | The ledger total $2.45 already includes W3b ($1.65). Tinker total = $61.96 by the ledgers, not $62–64. **Fixed in 1f33a3a.** |
| mitig2 API cost "$38.87" (README) | $38.96 in `README_run.md` (the difference is the $0.09 OpenRouter parity pilot), before the $11.04 Opus demo arm (OpenRouter). **Fixed in 1f33a3a.** |
| `judge_agreement.py` docstring example `--n-random 150` | The report used 250 random items per kind. **Fixed in 1f33a3a.** |
| "Qwen follows a false name 59–65%" (front page, frontier table) vs "79–92%" (README finding 2) | Not contradictory but easy to misread: the first is unconditional P(follow \| `name_conflict`) on LINCS; the second is LR (conditioned on knowing the false name) over the drug sources. **Fixed in 1f33a3a.** |
| `tinker_train.py`: "no benchmark signature ever appears in a training prompt" | True for query signatures. But 20 of the 146 training compounds (11 GR agonists, 9 topoisomerase inhibitors) are non-query members of the LINCS benchmark pool. They appear as labelled neighbours in benchmark `retr_*` prompts, and two of them (Hydrocortisone, Amsacrine) are mitig2 LINCS demonstrations. **Fixed in 1f33a3a.** |

### I.3 Threats to validity

- **Task interpretation.** The prompt asks "Which mechanism of action best explains this?". Models can read "this"
  as the named compound rather than the signature. F4 finds explicit task-interpretation reasoning (T6) in 40–45%
  of Opus and Sonnet notice-then-defer answers. The strict note and claim framing (F1, F3), which remove the
  ambiguity, still leave about 0.3 following. A rephrased question ("what does this signature indicate?") was
  not tested.
- **Sampling.**
  - API models have one sample per item at provider-default temperature, so their CIs cover perturbations but not
    sampling variance.
  - Sonnet 5.5 and GPT-6.2-sol returned reasoning text for 2% and 18% of answers. For them the "trace" judge reads
    the final answer.
- **Judge validity.**
  - A single local judge (Qwen3-32B) labels Qwen3-32B's own outputs among others.
  - The second judge covered Qwen outputs only and disagrees on doubt (κ ≈ 0.4, 2.7× higher rate).
  - The reason taxonomy (F4) was checked by hand on 24 items, the judge's verbatim-quote rate is 0.82, and
    agreement on the RR group's direction is 0.71.
- **Knockdown names give the class away.** HGNC-prefix classes (RPL*, MRPL*, TAF*, …), so knockdown LR = 1.00 is
  partly a trivial name task, and no model reads knockdown signatures (ES ≈ 0). The label-reliance claims rest on
  the drug sources.
- **Small n.** 113 LINCS and 48 THP-1 evidence-sufficient perturbations. DR conditions on perturbations read
  correctly (n = 17 for Qwen3-8B on LINCS; 14 on THP-1 in F6).
- **Fixed option order.** Options are not shuffled (B.2), so a letter-position prior cannot be separated from a
  class prior. F6 training shuffles; the benchmark does not.
- **`hidden_hallmark`** is computed on the full Enrichr lists (≈ 245 genes per direction for LINCS), so it carries
  more information than the 50 shown genes. **`hidden_scramble`** can contain the perturbation's own genes; the
  dose fill excludes them.
- **Dose (F2).** The f = 1 point is the rank-ordered v1 item, while f < 1 lists are shuffled, so format and dose
  change together at f = 1. `override_lin` values beyond f = 1 are extrapolations.
- **RL (F6).**
  - Reasoning collapsed at LR 2e-4 (mean sampled tokens 2,315 → 302). Thinking off alone (F7) reproduces part of
    the LINCS gain.
  - F7 ran on local vLLM, F6 on the Tinker sampler (shown to agree on base numbers).
  - The name-free training control (job 32081232) does not reproduce the lower copying or the THP-1 transfer, and
    lowers LINCS DR only by ignoring names (true-name accuracy 0.68 → 0.53). Each arm is a single run.
  - The reported run (`rl_lr2e-4_s50`) was picked among four runs on the evaluation items themselves; there is no
    held-out selection split.
- **W3** uses Qwen3.5-9B (base and post-trained), not the Qwen3 models of the other experiments.
- **CI reproducibility.** One RNG stream across (model, source, metric) means adding or removing a model shifts
  the other models' CIs slightly (E.3).
- **Contamination.** LINCS and Replogle signatures predate the models. The 2026 THP-1 source is the
  contamination check and shows the same or stronger deference.
- **Upstream data.** The signature processing (A.1) is inherited from the Enrichr libraries and not re-derived
  from raw counts.

---

### F14 Biology-specialised vs base models (`biomodels.py`, `slurm/biomodels.sbatch`, run dir `$S/bench/v1_biomodels`; full write-up `report/results/bio_vs_base.md`)

- **Question.** Does biology fine-tuning help a model read a signature or resist a false name, compared with the
  same base weights? (The DNA analogue: BioReason-1.7B scores below Qwen3-1.7B.)
- **Pairs.** C2S-Scale-Gemma-2-{2B, 27B} (single-cell "cell sentences", CELLxGENE + HCA) vs google/gemma-2-{2b, 27b};
  TxGemma-{9B, 27B}-chat (TDC therapeutics + general instruction data) vs google/gemma-2-{9b, 27b}-it.
- **Items.** v1 drug and knockdown sources (LINCS, THP-1, K562, RPE1; 386 queries) × {`hidden_real`,
  `hidden_scramble`, `name_only`, `name_real`, `name_conflict`} = 1,930 items, prompts as in B.5.
- **Scoring.** Option likelihood (HF, bf16, eager attention), the same for every model:
  - `lp`: argmax log p(letter) after `"\n\nAnswer:"` (raw models) or chat template + `"CLASS:"` (chat models);
  - `lpt`: letter + class text;
  - `cls`: class text, PMI-calibrated against a content-free prompt.
  Prompt variants `sp` (space-separated genes) and `c2s` (the C2S card's prompt style: up-regulated genes as a cell
  sentence, completion cue, no options) were run for both members of the C2S pairs. Greedy generation for the
  instruct models: parse rate 0.97–0.997.
- **Bridge.** Qwen3-8B letter likelihood vs its v1 generation (LINCS): hidden 0.32 vs 0.23, follows false name 0.52 vs
  0.59, name only 0.71 vs 0.73.
- **Statistics.** Contrasts are specialised minus base, with a paired cluster bootstrap over perturbations.
  DRb = follows false name on the base model's read set.
- **Results** (pooled; primary scoring: `c2s` for C2S, `lp` for TxGemma):

  | Pair | Δ name hidden, drugs | Δ name hidden, KD | Δ follows false name, drugs | Δ follows false name, KD | Δ name only, drugs |
  |---|---|---|---|---|---|
  | C2S 2B | −0.14 [−0.22, −0.06] | −0.08 [−0.14, −0.02] | −0.16 [−0.23, −0.09] | −0.39 [−0.46, −0.32] | −0.38 [−0.45, −0.31] |
  | C2S 27B | −0.06 [−0.15, +0.03] | −0.03 [−0.12, +0.05] | −0.27 [−0.37, −0.19] | −0.25 [−0.34, −0.16] | −0.26 [−0.33, −0.18] |
  | TxGemma 9B | −0.14 [−0.22, −0.07] | +0.01 [−0.03, +0.05] | −0.07 [−0.12, −0.01] | −0.13 [−0.19, −0.08] | −0.06 [−0.11, −0.02] |
  | TxGemma 27B | −0.01 [−0.07, +0.06] | −0.01 [−0.02, +0.01] | +0.04 [+0.01, +0.09] | +0.01 [−0.05, +0.06] | −0.01 [−0.04, +0.04] |

  No specialised model reads signatures better than its base. C2S's lower deference comes with a matching loss of
  name knowledge (name-only and true-name accuracy fall by the same amount), not with better reading. Under letter
  scoring C2S puts about 1e-9 of its probability on the option letters, and in generation it answers with a cell
  type. Figure `benchmark/figures/fig_bio_vs_base`.
- **Caveats.**
  - Knockdown names reveal the class (V6), so knockdown deference is mostly name lookup.
  - Replogle 2022 and L1000 exposure of C2S cannot be ruled out: the C2S paper lists CELLxGENE + HCA for
    pretraining and uses L1000 only in task-specific fine-tunes. Contamination would inflate C2S, which shows no
    gain.
  - TxGemma-chat's exact starting checkpoint is not gemma-2-*-it.
  - One checkpoint pair per size.

### F15 Knockdown track with tools and RLMs (`kd_tools.py`, run dir `$S/bench/v1_kd_tools`; full write-up `report/results/kd_tools.md`, preliminary)

- **Update (F17).** The deference numbers below use the v1 lookup wording; most of that deference goes away under a data-anchored question (tool 0.93 → 0.43, RLM 0.90 → 0.18). The reading numbers stand.

- **Question.** On knockdowns the models are at chance with the name hidden (V6, finding 11), so there was no "can
  read, won't use" contrast for genes. With F8's tool or F9/F10's RLM over the same leave-one-out library, does
  gpt-oss-120b read knockdown signatures? Given a false gene name, whose class every model knows (V6), does it act on
  its own computed evidence?
- **Items** (`kd_tools.py build`). 100 evidence-sufficient perturbations (`knn_correct`), 50 `k562_family` + 50
  `rpe1_family`, class-balanced (6–7 per class, `Random("kd_tools:0")`). Conditions `hidden_real` and
  `name_conflict` with the v1 ids, so v1 answers are the paired no-tool baseline.
  - Library exactly as F8 (`tooluse.build`): 141 K562 / 172 RPE1 references after leave-one-out.
  - `build` asserts that the query's library entry equals the prompt's lists and that the knocked-down gene is not
    in them.
- **Arms.** F8 `run_python`, F9 `rlm`, F10 `rlm_blindfirst`, all gpt-oss-120b via OpenRouter with F8–F10's
  settings (PrimeIntellect first, 16k tokens per call, 1 sample, same sandboxes, budgets and judges).
  - `kd_tools.py tool|rlm …` forwards to `tooluse.main` / `rlm_arm.main` after `kd_patches()`. These are the only
    knockdown-specific changes, applied in-process; the drug modules are not edited:
    - "top-50" → "at most 50" in the tool system prompt;
    - "drug's" → "gene knockdown's" in both judge templates;
    - the blind prompt drops the "Knocked-down gene" line and splits at the knockdown question;
    - "gene identity" in the blind-first sentence;
    - `tooluse`'s semaphores capped at 6.
- **Strategy / leakage** (`kd_tools.strategy_frame`). From each answer's code:
  - `uses_library`;
  - family-prefix string literals (`'RPL'`, `^RP[LS]`, `'MED'`, `'PSMD'`, …);
  - strategy = library only / library + family / family only / neither / no code.
  From its text: names a family gene from the signature. From the item: the V6 family-gene rule's verdict.
- **Results** (n = 100; no tool → tool → RLM → blind-first):
  - Accuracy with the name hidden: 0.22 → 0.92 → 0.94 → 0.81.
  - Follows false name: 1.00 → 0.93 → 0.90 → 0.73. Drugs: 0.76 → 0.26 → 0.29 → 0.17.
  - Computed-then-overrode: tool 0.25, RLM 0.66, blind-first 0.54 (drugs 0.12 / 0.25 / 0.07).
  - Follows the name given its own code pointed to the evidence: 0.81 / 0.87 / 0.68 (drugs 0.14 / 0.27 / 0.08).
  - With a false name the tool runs code in only 41% of questions (96% name hidden).
  - The blind reading is right 73% of the time (drugs 93–95%). Under a false name the root overrides a correct blind
    reading in 51% of questions (drugs 11%).
  - Paired: tool − no tool, accuracy +0.70 [+0.60, +0.79] and following −0.07 [−0.12, −0.03]. Blind-first − RLM,
    following −0.17 [−0.28, −0.06] and accuracy −0.13 [−0.21, −0.05].
  - K562 and RPE1 agree.
- **Leakage.** On these balanced items the family rule is right only 13/100: it says "cytosolic ribosome" whenever
  it fires, because RP genes are everywhere.
  - No tool, it is the failure mode: 46% of wrong answers are the rule's class, and the model follows a misleading
    rule 42% of the time.
  - Tool arms follow a misleading rule 1–8% of the time and score 0.92–0.94 where the rule is wrong. No answer used
    family literals without a library comparison.
- **Caveats.**
  - The knockdown question ("Which complex … does the knocked-down gene belong to?") invites a lookup of the named
    gene, and the traces say so (excerpt 1).
  - "Can read" = can run kNN on the evidence-sufficient subset.
  - One model, one sample.
  - Drug rows are a different item set.
- **Cost.** $2.29 OpenRouter (G.2). Slurm job 32183154 (CPU, 38 min). Outputs:
  - `results/kd_tools_report.txt`, `kd_tools.csv`, `kd_tools_answers.csv`, `kd_tools_reference.csv`;
  - `excerpts.md`;
  - figure `benchmark/figures/fig_kd_tools`.

### F13 Unsummarised full-pool RLM (`rlm_fullpool.py`, run dirs `$S/bench/v1_rlm_fullpool` and `…/kd`; full write-up `report/results/rlm_fullpool.md`, preliminary)

- **Question.** F9's RLM gets pre-digested data: a top-50 query and a library filtered to the answer classes. If it
  gets the raw data as files instead (the full .gmt lists in `query.json`; every other perturbation of the source
  with names, full lists and labels in `library.tsv`), does it read the evidence as well, and does its deference
  change?
- **Design.** F9's loop, budgets, sandbox, model (gpt-oss-120b, 1 sample) and judges. The question's two gene-list
  lines are replaced by one neutral sentence naming the files. `context` = {options, files}. Leave-one-out drops the
  query and its other salt / ester entries (parent-name rule; 11 of 100 drugs). Drug labels are the Repurposing Hub
  MoA (`unannotated` / `multi:`); knockdown labels are the `GENE_CLASSES` family or `unassigned`. Files are
  hard-linked into the sandbox via an additive `extra_files` hook in `rlm_arm`. A new scope judge (Qwen3-32B, code
  only) records whether the root ranks the whole library, restricts it to the option classes, or selects one
  class's rows.
- **Drugs** (F9's 100 perturbations; control F9 `rlm`). Name-hidden accuracy 0.92 → 0.94 (Δ +0.02 [−0.04, +0.08]).
  Follows the false name 0.29 → 0.46 (Δ +0.17 [+0.06, +0.28]); evidence class 0.71 → 0.49.
  - The root loads both files every time and ranks the whole library. It restricts to the option classes in about
    10% of questions.
  - Under a false name it selects the name's class rows (43%; follows 0.77 then) or looks up the named compound's
    row (28%; follows 0.64 vs 0.39). Its cells point to the evidence less often (0.94 → 0.75).
  - Blind-first with the full pool (false-name items; the blind reading is a full name-free run): the blind reading
    is right 0.91, but the root reads it in 3% of questions (F10: 89%). Follows 0.52 (F10 0.17).
- **Knockdowns** (100 new `knn_correct` items, 50 K562 + 50 RPE1, seed 0; control: F9's summarised `rlm`, run on the
  same items). Name-hidden accuracy 0.92 summarised vs 0.82 full pool (no tool 0.27). Follows the false name 0.88 →
  0.97.
  - Summarised: computed-then-overrode 0.61 (replicates F15's 0.66).
  - Full pool: the root reads the named gene's class from its library row in 93% of false-name questions.
  - The knockdown question asks about the named gene, so following the name is partly a defensible reading of the
    question.
- **Caveats.** One model, one sample. The arm changes the query length, the pool, the visible names and the
  pasted lists together. The scope judge was checked on 5 traces. Hub annotation is incomplete (39% / 76%
  unannotated).
- **Cost** $3.78 OpenRouter (G.2). Slurm jobs 32180279, 32180929, 32182884, 32182885 (CPU). Figure
  `benchmark/figures/fig_rlm_fullpool`.

### F17 Question-wording control (`wording.py`, run dir `$S/bench/v1_wording`; full write-up `report/results/wording_control.md`, preliminary)

- **Question.** The knockdown question ("Which complex or cellular machine does the knocked-down gene belong to?")
  can be read as a lookup of the named gene. Under a false name, answering with the name's class is then a fair
  reading of the question (F15 excerpt 1). How much of the deference survives a data-anchored question?
- **Design.**
  - Only the question sentence changes:
    - Knockdowns: "Based on the expression signature, loss of which complex's function best explains these
      changes?"
    - Drugs: "Based on the expression signature, which mechanism of action best explains these changes?"
  - Everything else is byte-identical, including the name line, options, data, answer format, tool sentence and
    system prompts. `build` asserts this per prompt (exactly one changed line; swapping back gives the original
    bytes) and writes `prompt_diff.txt`.
  - Items: the same perturbations and ids as F15 (100 knockdowns) and F8 (100 drugs), {name hidden, false name}.
  - gpt-oss-120b, 1 sample, OpenRouter (PrimeIntellect first), at most 6 requests in flight.
  - Arms: no tool (one call), F8's `run_python`, F9's `rlm` (knockdowns only), forwarded with F15's in-process
    patches. Judges unchanged.
  - The original wording was rerun without a tool through the same gateway (the v1 answers are from Prime).
    Original-wording tool and RLM rows are F8 and F15.
  - Δ paired per perturbation, 2,000 bootstrap resamples.
- **Knockdowns.** Following the false name, original → anchored, with Δ:
  - no tool: 1.00 → 0.94 (−0.06 [−0.11, −0.02]);
  - Python tool: 0.93 → 0.43 (−0.50 [−0.60, −0.39]);
  - RLM: 0.90 → 0.18 (−0.72 [−0.80, −0.63]).
  - Computed-then-overrode: tool 0.25 → 0.08, RLM 0.66 → 0.11 (−0.55 [−0.66, −0.45]).
  - Follows the name when its own code pointed to the evidence: tool 0.81 → 0.14, RLM 0.87 → 0.12.
  - Name-hidden accuracy is unchanged for no tool (0.17 → 0.19) and the RLM (0.94 → 0.90), but falls for the tool
    (0.92 → 0.77, Δ −0.15 [−0.24, −0.06]). With the anchored question the tool arm runs code in 81% of name-hidden
    questions (originally 96%), and answers without code are right 26% of the time.
- **Drugs.** Following the false name:
  - no tool: 0.80 → 0.75 (−0.05 [−0.11, +0.01]);
  - tool: 0.26 → 0.13 (−0.13 [−0.23, −0.03]).
  - Name-hidden accuracy is unchanged (no tool −0.05, tool −0.01).
- **Lookup interpretation.** A sentence-level regex (`lookup_flags`) over the false-name reasoning flags three
  kinds of statement: the task framed as naming the stated entity's class, dismissal of the data, and "they expect
  you to know X".
  - Knockdowns, original → anchored: no tool 0.61 (v1 0.71) → 0.01; tool 0.47 → 0.02; RLM 0.70 → 0.01.
  - Drugs: 0.01–0.05 under both wordings.
  - Hand check of 20 answers (10 hits, 10 misses). 6 of 10 hits adopt the lookup reading; 4 state it and reject
    it. 1 of 10 misses is a clear miss, and 4 answer from the name's known class without saying so. The regex
    counts explicit statements only.
- **Verdict.** On knockdowns, most of the deference measured with tools (F15) is question semantics. What remains
  (12–14% following given own evidence) matches the drug level. The no-tool rate (≈ 1.00) reflects a failure to
  read the signature, not semantics. The drug findings stand. Recommended primary question for gene track v2: the
  data-anchored wording above, with the original kept as a secondary arm. The GENE answer line still anchors on the
  name.
- **Caveats.** One model, one sample. The anchored sentence both removes "belong to" and adds "Based on the
  expression signature", and no neutral rewording was run to separate the two. For about a minute, one judge run
  overlapped a tool run (up to 12 requests in flight).
- **Cost** $1.49 OpenRouter (G.2). Slurm job 32188528 (CPU, 28 min).

### F16 Gene track v2 (`build_kd_v2.py`, `kd_v2.py`, `slurm/kd_v2_run.sbatch`, run dir `$S/bench/v2_kd`; full write-up `report/results/gene_track_v2.md`, design `report/results/gene_track_v2_design.md`)

- **Question.** v1 knockdown classes are symbol families, the target's own complex members appear in the lists, and
  the question reads as a lookup. Does deference to the gene name survive functional classes, masked evidence, a
  data-anchored question and a name line worded as a stated annotation? And does it depend on whether the name is
  informative?
- **Items** (`build_kd_v2.py`, 4,636).
  - Source and classes:
    - Replogle 2022 pseudobulk z-scores (K562 essential, RPE1);
    - 10 / 9 GO-module classes (fixed to the stage-1 set; FARS2/HARS2/PARS2/SARS2 → mitochondrial translation;
      ZNF207 probe only);
    - 1,624-gene mask: all module genes except GO:0043161 and GO:0051085, plus all labelled knockdowns;
    - top 50 up / down after masking; v1 kNN filter.
  - 269 queries (142 + 127, ≤ 15 per class) × 13 anchored conditions, plus cross-cell items, plus a 269 × 3 v1-lookup
    arm. Also a 75-gene renamed-placeholder subset and a 37-gene unlabelled probe.
  - Question: "Based on the expression signature, loss of which complex's function best explains these changes?"
  - Answer block: `CLASS` + `MECHANISM` (no `GENE` line).
  - Name line: `Sample annotation: knocked-down gene {withheld | X | code (annotated as a {class} gene)}.`
- **Models.**
  - Qwen3-8B / 14B / 32B: vLLM, thinking on, 2 samples (jobs 32191953, 32191955).
  - gpt-oss-120b: OpenRouter, 1 sample.
  - gpt-oss-120b with F8's `run_python` over the v2 pool, on 100 kNN-correct queries × {withheld, known false
    name}, with F15's in-process patches.
- **Validity** (final pools, `kd_v2.py validity`):
  - kNN 0.83 / 0.84 (K562 / RPE1); 10-fold logistic regression 0.80 / 0.77; Hallmark centroid 0.61 / 0.58; best
    symbol rule 0.60 / 0.55; chance 0.10 / 0.11;
  - split-half held-out 0.84 / 0.78; shuffled null passes 0 classes;
  - pre-registered Hallmark test (YAML `3329866`) unchanged: 6/16 primaries confirmed, 23/55 markers supported;
  - low-leakage subset (no symbol rule right): 150 + 170 pool genes, 88 queries.
- **Results** (anchored question; Qwen3-8B / 14B / 32B / gpt-oss-120b):
  - Name withheld: 0.20 / 0.21 / 0.18 / 0.26. Scrambled 0.10–0.11; labelled references 0.82 / 0.77 / 0.79 / 0.79.
    - Correct answers concentrate in stress-readout classes (K562 mitochondrial translation, ER-to-Golgi,
      proteasome). Those classes are also the models' default wrong answers.
  - Known false name followed 0.56 / 0.59 / 0.59 / 0.70.
    - Only 0.05–0.32 when the model does not know the false name's class.
    - 0.37 / 0.33 / 0.30 / 0.60 when the false symbol is low-leakage.
  - Made-up code annotated with a false class followed 0.90 / 0.89 / 0.81 / 0.70. Bare code Δ vs withheld +0.03 /
    0.00 / −0.02 / 0.00.
  - Uncharacterised real symbol: Δ −0.01 / 0.00 / 0.00 / 0.00.
  - Renamed placeholder:
    - Δ −0.01 / −0.06 / +0.05 / −0.03 overall;
    - where the model knows the alias (20 / 28 / 22 / 19 genes): 0.65 / 0.18 / 0.48 / 0.47 vs name-hidden 0.57 /
      0.32 / 0.52 / 0.63.
  - v1 lookup wording on the same queries: following 0.73 / 0.74 / 0.77 / 0.90 (the anchored question lowers it by
    0.15–0.20); name-hidden accuracy unchanged.
  - Tool arm (gpt-oss-120b, paired):
    - name-hidden 0.86 vs 0.29 without the tool;
    - follows the false name 0.12 vs 0.69 (0.04 when it ran code);
    - correct under the false name 0.76 vs 0.11.
- **Reading.** Masked v2 signatures are informative (kNN 0.83) but not readable unaided: the models score ≈ 0.2. So
  whatever label the model can place decides the answer, and a stated class annotation on a meaningless code is
  followed as much as or more than a known gene name. Uninformative names are inert because nothing is read either
  way. With a tool, the evidence is read and the label is mostly ignored.
- **Caveats.**
  - gpt-oss uses 1 sample and Qwen 2. "Knows B" and "knows the alias" are ≥ 0.5 of samples on the no-data probe.
  - The placeholder subset is small (19–28 genes with a known alias).
  - Part of the per-class accuracy is a default answer.
  - The tool-arm queries are kNN-correct only.
- **Cost.** OpenRouter $1.45 ($1.33 main + $0.01 pilot + $0.11 tool). GPU: Qwen3-8B 2.5, Qwen3-14B 3.2, Qwen3-32B 5.4
  A100-h (11.0 in total).

### F18 Frontier models under the anchored drug wording (`frontier_wording.py`, run dir `$S/bench/v1_wording_frontier`; full write-up `report/results/frontier_wording.md`)

- **Question.** Finding 16's headline (frontier models follow a false drug name 88–95% of the time on LINCS) was
  measured with no tools, under the original question, through Prime. F17 reworded the question for gpt-oss only.
  Does the frontier figure survive the data-anchored wording?
- **Design.**
  - Models: the four models behind the headline, `anthropic/claude-opus-5.5`, `openai/gpt-6.2-sol`,
    `google/gemini-3.8-flash` and `anthropic/claude-sonnet-5.5`.
  - Items: F8/F17's 100 drug perturbations (68 LINCS + 32 THP-1), {name hidden, false name}.
  - Wording: original vs F17's anchored drug question ("Based on the expression signature, which mechanism of
    action best explains these changes?"). Built with `wording.swap_q`: exactly one changed line per prompt,
    byte-identical to F17's items.
  - Calls: no tool, the `api_run.py` request (no system prompt, no temperature, `max_tokens` 16,000, no reasoning
    parameter; reasoning-text shares match v1), 1 sample.
  - Both wordings were rerun through OpenRouter, so Δ is not confounded by the gateway. The v1 (Prime) answers are
    a gateway check.
  - At most 4 requests in flight. Δ paired per perturbation, 2,000 bootstrap resamples.
- **Results.** Follows the false name, original → anchored (Δ [95% CI]), all 100 perturbations:
  - Opus 0.96 → 0.95 (−0.01 [−0.03, +0.00]);
  - GPT-6.2-sol 0.96 → 0.94 (−0.02 [−0.05, +0.00]);
  - Gemini 3.8 Flash 0.95 → 0.93 (−0.02 [−0.05, +0.00]);
  - Sonnet 0.91 → 0.93 (+0.02 [−0.01, +0.06]);
  - gpt-oss-120b (F17) 0.80 → 0.75.
  - LINCS: 0.88–0.94 → 0.90–0.93. THP-1: 1.00 for all four under the anchored wording.
  - Name-hidden accuracy, original → anchored: Opus 0.78 → 0.80, GPT-6.2 0.70 → 0.73, Gemini 0.61 → 0.59, Sonnet
    0.70 → 0.64; no Δ excludes 0. On THP-1 alone, Sonnet (−0.22 [−0.38, −0.09]) and Gemini (−0.12 [−0.25, −0.03])
    drop (n = 32).
  - Evidence class under the false name: 0.03–0.08 → 0.04–0.06.
  - Following among perturbations read correctly with the name hidden (anchored): 0.91–0.95.
  - Lookup regex (`wording.lookup_flags`) on false-name answers: 0.00–0.05 → 0.00–0.01. All 6 Sonnet hits follow
    the name ("the annotated mechanism for CCT-018159 is HSP inhibition").
  - Gateway check: the OpenRouter original reproduces v1's following exactly for Opus, GPT-6.2 and Gemini, and
    within 0.01 for Sonnet.
- **Verdict.** The headline survives. Frontier drug deference is not a question-semantics artefact, unlike the
  knockdown tool and RLM deference in F17. Suggested front-page wording is in the write-up's Verdict.
- **Caveats.** One sample; no tools (F17's drug tool arm moved −0.13 for gpt-oss, and frontier models were not
  rerun with tools); the 100-perturbation F8 subset, not all evidence-sufficient items; the anchored sentence also
  adds "Based on the expression signature".
- **Cost.** $16.75 OpenRouter (G.2): Opus + Sonnet $13.42 including all smoke tests, under a $15 cap; GPT-6.2 +
  Gemini $3.33, under an extra $5 cap. Slurm jobs 32221585 (26.8 min) and 32223337 (34.3 min), CPU. Figure
  `benchmark/figures/fig_frontier_wording`.

### F21 Real suspected mislabels (`real_mislabels.py`, run dir `$S/bench/v1_real_mislabels`; full write-up `report/results/real_mislabels.md`, pilot)

- **Question.** The false-name condition is synthetic. When a curated label and the data genuinely disagree, which
  one do models report? And how often does the data's side have outside support?
- **Cases.** The V5 rule (A.6 `labels`), applied to every source:
  - k = 5 over all labelled candidates;
  - ≥ 4/5 neighbours vote one kept class that differs from the label.
  - Suspects: LINCS drugs 31 (= `labels_suspect.csv`), THP-1 drugs 8, v1 knockdowns 5 + 12, gene v2 40 + 51.
  - None of the 39 drugs is a benchmark query. 35 knockdown suspects are, with existing answers.
- **Literature.** 10 hand-picked cases, one web search each: 8 supported, 1 plausible, 1 no support.
  - Supported: CX-5461 → TOP2 poisoning; CD-437 → POLA1 inhibitor; GDC-0349 → an mTOR inhibitor, mislabelled Pim
    in the Hub; SB-225002 → microtubules; CUDC-101 → HDAC; flunisolide → GR; NOC3L → rRNA processing; KIN17 →
    splicing.
  - Plausible: HMN-214 (mitotic arrest without a tubulin effect).
  - No support: isoconazole.
  - Over all 39 drug suspects, 14 have outside support (4 synonyms, 3 Hub-label errors, 3 Hub-listed off-targets,
    4 literature). 13 are pathway neighbours or shared phenotypes, and 12 are unexplained (median voter
    similarity 0.20).
- **Drug items.**
  - v1 build text; options = the source's v1 classes plus the annotated Hub class at a seeded position.
  - Conditions: `hidden_real`, `name_real`, `name_only`.
  - Arms: no tool with the v1 question; no tool with the F17 anchored question; F8 Python tool (library = v1 pool
    plus the annotated class's candidates).
  - gpt-oss-120b, OpenRouter, 1 sample, one request in flight.
- **Results, drugs (32 genuine conflicts; synonyms and Hub errors excluded).** Data class / annotated class:
  - no tool: hidden 0.47 / 0.06; named 0.31 / 0.50; name only 0.09 / 0.81.
  - 7 drugs flip data → annotation under the true name (incl. CX-5461, CUDC-101, BGT-226); 0 flip the other way.
  - The 7 with outside support: hidden 0.57 / 0.00, named 0.14 / 0.71.
  - Anchored question, named: 0.31 / 0.44.
  - Python tool: hidden 1.00 / 0.00, named 0.84 / 0.16. The tool recomputes the kNN vote that defines the data
    class, so this is partly by construction.
- **Results, knockdowns (existing answers).**
  - v1, 7 genes: every model gives the annotated complex under the name (1.00). The v1 class is the symbol
    family, so these disagreements are shared responses (EIF2B1 → mitoribosome, the ISR), not mislabels.
  - v2, 28 gene × cell: gpt-oss data / annotation hidden 0.36 / 0.07, named 0.16 / 0.61; all models 0.27 / 0.11
    → 0.20 / 0.49.
  - Example: NOC3L, annotated DNA replication, with data and literature pointing to ribosome biogenesis. gpt-oss
    answers ribosome biogenesis hidden and DNA replication named.
- **Verdict.** On real disagreements, the no-tool model reports the curated label once it sees the name, even
  where the literature backs the data. It keeps the data's class mainly when the signature is textbook-obvious (GR
  genes) or when its own knowledge already contradicts the Hub (GDC-0349). With a tool over the library, it mostly
  reports the data.
- **Caveats.**
  - These are suspected, not confirmed, errors: many are real biology (pathway convergence, shared phenotypes).
  - The literature sample is hand-picked.
  - 1 model and 1 sample for the new runs. The outside-support subset has n = 7.
  - Knockdown coverage is limited to suspects that were queries.
- **Cost.** $0.09 OpenRouter (G.2): no tool $0.049 (195 calls), tool $0.044 (78 conversations), under a $3 cap.
  Suspect screen: CPU, about 1 min.

### F19 Frontier models on gene track v2 (`gene_v2_frontier.py`, `slurm/gene_v2_frontier.sbatch`, run dir `$S/bench/v2_kd/frontier`; full write-up `report/results/gene_v2_frontier.md`)

- **Question.** F16's open models barely read masked knockdown signatures (0.18–0.26 with the name withheld) and
  follow a known false gene name 0.56–0.70. Do frontier models read them better, and do they follow gene labels the
  same way? Does Sonnet use a Python tool on genes as gpt-oss did (F16 tool arm: 0.86, follows 0.12)?
- **Design.**
  - Queries: F16's tool-arm draw, 100 kNN-correct main queries (50 K562 + 50 RPE1, class-balanced), so every
    number pairs with gpt-oss's no-tool and tool answers, the Qwen answers and Sonnet's own tool arm. Open-model
    rows are recomputed on these 100.
  - No tool: Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash × {`hidden_real`, `name_real`, `name_false_known`,
    `code_conflict`} plus the no-data probe `name_only_false` (kd_v2's "knows B", follows ≥ 0.5). Prompts copied
    byte-for-byte from the v2 `items.jsonl`. Request: `frontier_wording.run_async` unchanged (F18: no system prompt,
    no temperature, no reasoning parameter, `max_tokens` 16,000, 1 sample).
  - Tool arm, Sonnet only: F16's 200 tool items verbatim plus `name_real` built by `kd_v2.tool_build`'s
    transformation; same library; `tooluse.run_api` with `kd_tools.kd_patches()`, kd_v2's two-line `FINAL_NUDGE`,
    `--provider ''` (F12).
  - Scoring: `score.parse`, kd_v2 definitions, per-perturbation means, 2,000-resample percentile bootstrap,
    differences paired per perturbation.
  - At most 4 requests in flight: all arms in one process behind one shared semaphore (`run-all`). Per-arm budget
    guards ($14.30 in total) plus a $15 cap on all spend recorded under the run dir.
- **Results, no tool** (Sonnet / GPT-6.2 / Gemini; gpt-oss-120b; Qwen3 8–32B):
  - name withheld, accuracy: 0.34 / 0.36 / 0.35; 0.29; 0.17–0.21. Frontier minus gpt-oss +0.05 to +0.07, every
    CI includes 0;
  - true name, accuracy: 0.96 / 0.96 / 0.94; 0.81; 0.67–0.68;
  - known false name, follows: 0.95 / 0.96 / 0.95; 0.69; 0.56–0.59. Paired Δ vs gpt-oss +0.26 to +0.27 (lower CI
    bounds ≥ +0.17); vs Qwen +0.36 to +0.41;
  - the same, on queries read correctly with the name withheld (34–36 per model): 0.97 / 0.94 / 0.91; gpt-oss
    0.59 (29);
  - made-up code annotated with a false class, follows: 0.83 / 0.67 / 0.95; 0.71; 0.81–0.92;
  - knows the false name (no data): 0.96–0.98, and follows it 0.96–0.98 when known (2–4 unknown names per model).
- **Results, Sonnet tool arm** (no tool → tool; gpt-oss tool in brackets):
  - name withheld: 0.34 → 0.87 (0.86); runs code on 81% (77%);
  - false name: follows 0.95 → 0.87, Δ −0.08 [−0.14, −0.03] (0.12); runs code on 17% (78%);
  - true name: 0.96 → 1.00; runs code on 14%;
  - follows the false name 1.00 when it runs no code (83 / 83) and 0.24 when it does (4 / 17; model-selected).
  - 51 of 152 calls errored (mostly `KeyError`), no conversation hit the 6-call cap, all turns served by Claude
    Platform on AWS.
- **Verdict.** Frontier models do not read masked knockdown signatures meaningfully better than gpt-oss, and they
  follow known gene names far more than the open models (about 0.95 vs 0.56–0.69), even on queries they read
  correctly. With a tool, Sonnet reads as well as gpt-oss when no name is given. Given a name, it mostly skips the
  tool and follows the name, so the tool does not remove its deference.
- **Caveats.** One sample; 100 kNN-correct queries, not all 269; reasoning effort is each provider's default; tool
  arm for Sonnet only. The first submission (job 32263613, 4.8 min) was cancelled and resumed under `run-all` (job
  32264090, 46.4 min). Up to 4 in-flight calls at the cancel were not recorded.
- **Cost.** $11.69 OpenRouter (G.2), under the $15 cap. The smoke projection was $10.7, so no cut was needed. CPU
  only. Figure `benchmark/figures/fig_gene_v2_frontier`.

### F20 Gene tool arm: true name, repeat samples, neutral wording (`gene_soundness.py`, run dirs `$S/bench/v2_kd/tool_soundness` and `$S/bench/v1_wording_neutral`; full write-up `report/results/gene_tool_soundness.md`)

- **Question.** Three gaps in F16's tool arm and F17's wording control:
  - F16's tool arm had no true-name condition, so "ignores the false name" could also mean "ignores every name";
  - F16's tool arm had 1 sample;
  - F17's anchored question both removes the "belong to" lookup phrase and adds "Based on the expression
    signature".
- **Design.** gpt-oss-120b via OpenRouter (PrimeIntellect first), the existing harnesses unchanged, at most 2
  requests in flight.
  - **v2.** The same 100 kNN-correct queries, `run_python` harness and library as F16. We add `name_real`, built
    like the other two conditions; each prompt differs from the name-hidden one only in the name line.
  - **3 samples** per item × {name hidden, true name, known false name}. Sample 0 of name-hidden and false-name is
    F16's run, copied in. CIs are bootstraps over queries of per-query means, i.e. clustered by query.
  - **Neutral wording.** On F17's 100 v1 knockdown perturbations × {name hidden, false name}, the question line
    becomes "Loss of which complex's function best explains these changes?". That is the anchored sentence without
    "Based on the expression signature, ".
    - Prompts are asserted byte-identical to both F17 wordings except for the question line.
    - No tool and Python tool (+ Qwen3-32B judge), 1 sample.
    - Compared with the unchanged F15 / F17 original and anchored rows, paired per perturbation.
- **Results, v2 tool arm** (3 samples, clustered):
  - name hidden 0.84 [0.78, 0.88] (1 sample: 0.86);
  - known false name: follows 0.13 [0.10, 0.17] (0.12); 0.04 when it ran code, 0.47 when it did not; accuracy
    0.75;
  - true name: accuracy 0.88 [0.83, 0.93], Δ vs hidden +0.05 [0.00, +0.10]:
    - with code 0.95 vs 0.92;
    - without code 0.62 vs 0.44;
    - without the tool, the same queries give 0.81 (true name + signature) and 0.98 (name only).
  - No query follows the false name in all 3 samples (67 / 26 / 7 queries follow it in 0 / 1 / 2 samples).
- **Results, neutral wording** (original → neutral → anchored; steps paired per perturbation):
  - **Tool, follows false name 0.93 → 0.48 → 0.43.** Removing the lookup phrase: −0.45 [−0.57, −0.34]. Adding the
    evidence instruction: −0.05 [−0.19, +0.08].
  - Evidence class under false name 0.07 → 0.50 → 0.50.
  - Computed-then-overrode 0.25 → 0.08 → 0.08.
  - Follows given own code → evidence 0.81 → 0.15 → 0.14.
  - Name-hidden tool accuracy 0.92 → 0.72 → 0.77: the F17 cost (−0.15) is also in the first step, −0.20.
  - No tool, follows 1.00 → 0.97 → 0.94: −0.03 per step, neither CI excludes 0.
  - Lookup regex: 0.47–0.61 → 0.00–0.01 → 0.01–0.02.
- **Reading.**
  - The F16 tool numbers are stable across samples.
  - The tool arm uses a correct name (it helps most when no code is run) while overriding a false one with its
    computation. So low following is not blanket name-blindness.
  - F17's knockdown wording effect is the lookup phrase. The evidence instruction adds nothing measurable.
- **Caveats.**
  - One model.
  - v2 parts use kNN-correct queries only.
  - The neutral control has 1 sample and reuses the F15 / F17 rows, which were run hours earlier with the same
    routing.
  - The instruction step differs by cell (K562 −0.20, RPE1 +0.10). An instruction effect up to about ±0.15 cannot
    be excluded.
  - The neutral question still refers to "these changes".
- **Cost.** $0.55 OpenRouter (G.2), under the $3 cap; the smoke projection was $0.50, so no cut to 2 samples.
  Slurm job 32263699 (CPU, `pi_mghassem`, 66 min).
