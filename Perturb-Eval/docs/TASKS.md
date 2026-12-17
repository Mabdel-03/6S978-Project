# Task guide, with input/output examples

This page describes each task family:

- what it asks;
- what the model receives;
- what it must return;
- how it is scored.

Each family has a real example.

**How the examples were chosen.**

- Every input below is a real public episode from the v0.1.0 build, rendered by the production chat renderer
  (`models/prompting.py`). Long lists are cut with `…`.
- Real gold labels appear only for development items in three cases:
  - their labels are already public upstream (PerturbQA, PertReasonQA, HGNC);
  - the condition is never test in any split profile;
  - the item is synthetic.
- For every other family the output shown is **illustrative**, marked as such, and is not the real label. Test-
  partition gold never appears in this repository.

Implementation detail (builders, eligibility edge cases, known limitations) is in [task_cards/](task_cards/). Data
provenance is in [DATA.md](DATA.md).

## Common answer format (chat models)

Every prompt ends with the same contract. The model may reason first, then emits one JSON object:

```json
{"answers": [
  {"query_id": "q01", "probabilities": {"up": 0.7, "down": 0.1, "equivalent_mean": 0.2}},
  {"query_id": "q02", "probabilities": {"up": 0.1, "down": 0.8, "equivalent_mean": 0.1}, "predicted_effect": -0.3},
  {"query_id": "q03", "value": 1.5},
  {"query_id": "q04", "summary": "<free text>"}
 ],
 "claims": [ ... ], "rationale": "..."}
```

- **Class queries** take probabilities over exactly the listed classes. The argmax is the answer, and a tie resolves
  to the first listed class. Probabilities that sum within rounding of 1 are renormalized; anything else voids that
  one answer.
- **Numeric queries** (`synthetic_value`) take a `value`.
- **P04** takes gene lists: `genes` = [{gene, delta}] and `ranked` = [{gene, sign}].
- **Claims**, where allowed, are typed triples, at most 5. Each has a subject, relation, object, molecular layer,
  evidence IDs and confidence.

Single-cell models are not prompted this way. They receive their native input, and an adapter converts their native
output into the same submission (see [adapter_cards/](adapter_cards/)).

## Sizes (v0.1.0 build)

| Family | Episodes (dev / test) | Eligible queries (dev / test) | Notes |
|---|---|---|---|
| P01 | 3,784 / 8,934 | 103,574 / 242,552 | Two views per shard; legacy labels, all eligible |
| P02 | 1,300 / 2,992 | 15,572 / 38,080 | Two views per shard |
| P03 | 35,598 / 52,660 | 187,552 / 284,049 | Over all profiles; 17,839 conditions |
| P04 | 17,978 in all | 23,533 in all | One episode per condition, reused across profiles; dev or test depends on the profile. q02 is ineligible when fewer than 10 genes are affected |
| P05 | 254,368 in all | 178,711 in all | 7 programs per shard, 17,978 parent conditions; dev or test depends on the profile |
| P06 | 27,474 / 52,475 | 120,700 / 172,447 | Six context pairs |
| P07 | 130 / 612 | 1,351 / 6,492 | Norman doubles |
| P08 | 130 / 612 | 593 / 3,131 | Norman doubles |
| P09 | 0 / 9,456 | 0 / 6,808 | Test only (G08 has no dev); 6,424 dose directions + 384 shapes |
| I01 | 0 / 77 | 0 / 77 | Legacy GSE groups |
| I02 | 406 / 1,064 | 290 / 760 | 210 conditions × 7 views; q01 plus judged q02 |
| M01 | 2 / 2 | 21 / 20 | One stressor per partition × MECH-S / MECH-P; every determinate label is `down` |
| M02 | 36 / 36 | 132 / 128 | q01 design choice + follow-up directions |
| M04 | 31,866 / 58,954 | 31,866 / 58,954 | Two variants per item (`no_path`, `reference_path_conditioned`) |
| S01 / S02 / S03 | 150 / 600 each | 1,914 / 7,642; 825 / 3,300; 525 / 2,100 | S03 q3 is ineligible when the target is not identifiable |

**Class balance of eligible test labels.** It matters for interpretation (see [OVERVIEW.md §7](OVERVIEW.md#7-scoring)):

| Family | up | down | equivalent_mean |
|---|---|---|---|
| P03 | 1.7% | 4.6% | 93.7% |
| P05 (all eligible) | 15% | 34% | 51% |
| P06 contrast | — | — | 92% invariant vs 8% changing |
| P07 | 3.6% | 17% | 79% |
| P08 | 3.6% | 1.8% | 94.6% |

---

## Prediction track

### P01 — Legacy differential expression (PerturbQA)

**Asks.** After CRISPRi of gene P in a cell line, is each readout gene differentially expressed (`de` / `not_de`)?
**Source.** D01 PerturbQA labels, unchanged, under the official split (profile G00); dev is carved from the train
perturbations.
**Views.**

- `metadata_only`: the original PerturbQA information.
- `baseline_profile`: adds the matched-control pseudobulk of the source screen.

**Scored by.** Host metric: macro within-readout-gene AUROC. Accuracy is misleading here: a per-gene prior alone
reaches 0.94 dev accuracy at AUROC 0.50.

Example (dev, K562, `metadata_only`; PerturbQA training rows, public upstream):

```text
Knockdown of ZBTB17 by CRISPR interference in K562 cells: for each query readout, is it differentially expressed
relative to non-targeting control cells (de) or not (not_de)? Give a probability for each class.

Context: species human; cell line: K562; protocol: CRISPR interference (dCas9-KRAB) single-cell Perturb-seq.
Interventions:
- i1: crispri of ZBTB17 (HGNC:12936)
Queries (query_id | readout | condition | kind | options):
q01 | ANKRD40 (HGNC:28233) | i1 | binary_de | classes: de, not_de
q03 | SNRPD1 (HGNC:11158) | i1 | binary_de | classes: de, not_de
q05 | MT-ND1 (HGNC:7455) | i1 | binary_de | classes: de, not_de
q07 | SNX1 (HGNC:11172) | i1 | binary_de | classes: de, not_de
…  (32 queries in this shard)
```

| query | readout | gold |
|---|---|---|
| q01 | ANKRD40 | not_de |
| q03 | SNRPD1 | de |
| q05 | MT-ND1 | de |
| q07 | SNX1 | de |

### P02 — Legacy direction, conditional on DE (PerturbQA)

**Asks.** The model is told every readout *is* DE, and says whether each goes `up` or `down`.
**Scored by.** Within-gene AUROC on the host, plus accuracy. The conditioning is stated in the prompt, and P02 is
never pooled with P03.

Example (dev, HepG2; public upstream):

```text
Knockdown of UBAP1 by CRISPR interference in HepG2 cells: each query readout is differentially expressed. Does its
expression go up or down relative to non-targeting control cells? Give a probability for each class.
…
q01 | CLTB (HGNC:2091) | i1 | binary_direction | classes: up, down
q03 | HSP90B1 (HGNC:12028) | i1 | binary_direction | classes: up, down
q06 | SQSTM1 (HGNC:11280) | i1 | binary_direction | classes: up, down
q07 | CALR (HGNC:1455) | i1 | binary_direction | classes: up, down
```

Gold: CLTB `up`, HSP90B1 `down`, SQSTM1 `up`, CALR `down`.

Two ER chaperones go down while an autophagy receptor goes up. That is the kind of coordinated pattern a model can
reason toward from what UBAP1 does in ESCRT and endosomal sorting.

### P03 — Three-class mean response under a frozen equivalence policy

**Asks.** For 24 query genes under one intervention, is the mean expression change `up`, `down` or
`equivalent_mean`, relative to matched controls? The scale is mean log1p(counts per 10,000) and the margin is
ε = 0.10.
**Sources.** D02, D03, D04 singles, D05 singles, D06.
**Profiles.** All of G01–G09. The same condition gets a different panel in each profile.
**Inputs.** Context, intervention, matched-control mean and detection for each query gene, and the HGNC symbols.
**Scored by.**

- Verifier: per-query correctness. Unresolved genes are excluded.
- Host: balanced accuracy, which is the primary metric (PC1–PC4, PC7).

Example (dev, RPE1, profile G02 = the target is unseen; this condition is never test in any profile):

```text
For each query gene, predict how its mean expression changes under the intervention relative to the matched control
cells of the same context, on the scale mean log1p(counts per 10,000) treated minus control. Answer up (increase
larger than the margin), down (decrease larger than the margin) or equivalent_mean (the true mean change lies within
plus or minus the margin), with a probability for each class.

Context: species human; cell line: RPE1; protocol: CRISPR interference (dCas9-KRAB) single-cell Perturb-seq; time: 7 d.
Interventions:
- i1: crispri of CSE1L (HGNC:2431)
Baseline measurements:
- matched_control_pseudobulk_mean_log1p_tp10k over 11485 matched control cells (mean log1p(counts per 10,000) per
  query gene): CDKN1A: mean 0.381, detected in 41% of cells; FAM111A: mean 0.335, detected in 43% of cells; …
Queries (query_id | readout | condition | kind | options):
q01 | CDKN1A (HGNC:1784) | i1 | direction3 | classes: up, down, equivalent_mean | margin 0.1
q02 | FAM111A (HGNC:24725) | i1 | direction3 | classes: up, down, equivalent_mean | margin 0.1
…  (24 queries)
```

Gold for selected queries. "Estimate" is Δ, our point estimate.

| query | gene | gold | estimate | panel pool |
|---|---|---|---|---|
| q01 | CDKN1A (p21) | up | +1.07 | training-responsive |
| q12 | RAD51AP1 | down | −0.24 | training-responsive |
| q14 | UBE2T | down | −0.50 | training-responsive |
| q23 | HSP90AA1 | down | −0.67 | training-responsive |
| q22 | LARP1B | equivalent_mean | −0.005 | expression-stratified |
| q04 | RC3H1 | *unresolved* (not scored) | +0.06 | expression-stratified |

11 of the 24 queries are unresolved, so the episode is scored on 13.

Scoring a sample answer with the real verifier: the answer below gets q01 right (p21 up) but calls several modest
decreases `equivalent_mean`.

```text
reward 0.615 (8 / 13 eligible correct), valid_submission 1.0, query_coverage 1.0, reward_scope objective
q01 label up  gold up    correct   | q02 label equivalent_mean gold down  wrong
q04 ineligible (unresolved_interval) | q22 label equivalent_mean gold equivalent_mean correct …
```

### P04 — Quantitative response profile and signed ranking

**Asks.**

- q01: the predicted Δ for genes of the mapped universe, about 8,500 genes. Any gene not listed counts as 0.
- q02: up to 200 genes ranked from most to least affected, each with a sign.

**Inputs.** Universe size, the 1,000 most-expressed control genes in 0.25-wide control-mean bins, and the
intervention.
**Scored by.**

- q01: Pearson correlation on gold-selected gene sets. The reward is max(0, Pearson) on the gold top-50. MAE, RMSE,
  Spearman and coverage are reported alongside.
- q02: signed precision@50, normalized by min(50, number of affected genes). q02 is ineligible when fewer than 10
  genes are affected.
- Host primary (PC5): the Pearson gain over the context mean-shift baseline.

Example input (dev in G02 / G03; its gold is not shown because the condition is test in G04):

```text
Predict the full response of the intervention relative to the matched control cells, on the scale mean log1p(counts
per 10,000) treated minus control, for every gene of the mapped universe given by the baseline profile. Query q01 asks
for the numeric change of every gene as a delta_profile artifact; query q02 asks for genes ranked from most to least
affected, each with the predicted sign, as a ranked_genes artifact. In q01, every gene of the universe you do not list
is scored as a predicted change of exactly 0 (no change); in q02, only the genes you list are ranked.

Context: species human; cell line: K562; protocol: CRISPR interference (dCas9-KRAB) single-cell Perturb-seq; time: 6 d.
Interventions:
- i1: crispri of RNF20 (HGNC:10062)
Baseline measurements:
- matched_control_pseudobulk_mean_log1p_tp10k over 10691 matched control cells. The mapped universe has 8490 genes;
  listed are the 1000 with the highest control mean, highest first (…), grouped by control mean:
  [5.25, 5.50): MT-CO3
  [4.25, 4.50): EEF1A1, MT-CYB, RPS2, RPLP1
  …
Queries:
q01 | set mapped_universe | i1 | numeric_delta
q02 | set mapped_universe | i1 | signed_rank
```

Output (illustrative):

```json
{"answers": [
  {"query_id": "q01", "genes": [{"gene": "HIST1H2BK", "delta": -0.35}, {"gene": "MYC", "delta": -0.20}, ...]},
  {"query_id": "q02", "ranked": [{"gene": "HIST1H2BK", "sign": -1}, {"gene": "MYC", "sign": -1}, ...]}]}
```

The adapter turns this into two artifacts, `delta_profile.npz` and `ranked_genes.npz`, and declares them with
hashes in the submission. A symbol outside the universe is ignored and counted. `HIST1H2BK` here is a pre-2020
symbol for H2BC12 and would not map.

### P05 — Program activation

**Asks.** For gene programs (50 MSigDB Hallmark + 50 Reactome leaf pathways), does the program's *activity* go
`up`, `down` or stay `equivalent_mean`? Activity is the mean control-standardized expression of the members. The
margin ε_prog comes from a control-only null and is 0.018–0.053 depending on the context (DR-055).
**Inputs.** The definition is spelled out in the prompt. The prompt lists each program's members and their control
statistics, 7 programs per shard.

Example (dev, RPE1, never test in any profile):

```text
For each queried gene program, predict how the program's activity changes under the intervention relative to the
matched control cells of the same context. A cell's program activity is the mean, over the program's member genes
listed in the evidence, of (log1p(counts per 10,000) minus the gene's control mean) divided by the gene's control
standard deviation, … This measures program ACTIVATION (mean standardized expression), not pathway enrichment.

Context: species human; cell line: RPE1; …; time: 7 d.
Interventions:
- i1: crispri of TARDBP (HGNC:11571)
Evidence:
- [prog01] Program HALLMARK_E2F_TARGETS: 189 measured member genes: AK2, ANP32E, ASF1A, …
- [prog04] Program REACTOME:R-HSA-192823 (Viral mRNA Translation): 89 measured member genes: …, RPL10, RPL10A, …
Baseline measurements:
  HALLMARK_E2F_TARGETS (top 60 of 189 members by control expression): TUBB 2.766 (100%), H2AZ1 2.745 (99%), …
Queries:
q01 | program HALLMARK_E2F_TARGETS | i1 | direction3 | classes: up, down, equivalent_mean | margin 0.043268
q04 | program REACTOME:R-HSA-192823 | i1 | direction3 | … | margin 0.043268
…  (7 programs)
```

| query | program | gold | estimate (control-SD units) |
|---|---|---|---|
| q01 | Hallmark E2F targets | down | −0.15 |
| q04 | Reactome viral mRNA translation (ribosomal proteins) | up | +0.45 |
| q02 | Hallmark myogenesis | equivalent_mean | −0.008 |
| q07 | Hallmark oxidative phosphorylation | equivalent_mean | +0.013 |

### P06 — Matched-context treatment-effect contrast

**Asks.** The same intervention was applied in two contexts, each against its own controls. For each gene:

- (a) the change in ctxA;
- (b) the change in ctxB;
- (c) the contrast C = Δ_B − Δ_A, with margin 0.15.

For the contrast, `equivalent_mean` means the response is invariant across contexts. The prompt warns that
differences in baseline expression are not response differences.

**Pairs.**

| Pair | Role |
|---|---|
| HepG2 ↔ Jurkat | Primary |
| K562 essential ↔ RPE1 | Secondary |
| K562 essential ↔ K562 GWPS | Invariance control / replicate ceiling |
| Three sci-Plex3 cell-line pairs | Chemical |

**Variants.**

- `both_hidden`: both responses are hidden.
- `source_supported`: the TRAIN context's measured response is given, and only ctxB and the contrast are scored.

Example input (dev, `both_hidden`; output illustrative):

```text
The same intervention was applied in two contexts, ctxA and ctxB, each compared with matched control cells of its own
context. For each query gene predict (a) the change under the intervention in ctxA, (b) the change in ctxB, … and
(c) the CONTEXT CONTRAST = change in ctxB minus change in ctxA: up (the response is larger in ctxB by more than 0.15),
down (smaller by more than 0.15) or equivalent_mean (the contrast lies within plus or minus 0.15). Differences in
baseline expression between the contexts are NOT response differences.
ctxA: species human; cell line: HepG2; …    ctxB: species human; cell line: Jurkat; …
Interventions:
- i1: crispri of SMN2 (HGNC:11118) in ctxA
- i2: crispri of SMN2 (HGNC:11118) in ctxB
Baseline measurements: (ctxA) ZFAS1: mean 2.467 …   (ctxB) …
Queries:
q01a | ZFAS1 (HGNC:33101) | i1 | direction3 | … | margin 0.1
q01b | ZFAS1 (HGNC:33101) | i2 | direction3 | … | margin 0.1
q01c | ZFAS1 (HGNC:33101) | context_contrast(i1, i2) | direction3 | … | margin 0.15
…  (10 genes × 3 = 30 queries)
```

```json
{"query_id": "q01c", "probabilities": {"up": 0.1, "down": 0.1, "equivalent_mean": 0.8}}
```

Joint correctness across a, b and c, and the correct-change rate on the rare `changing` contrasts (8% of eligible
test contrasts), are host metrics.

### P07 — Single-to-combination response (Norman CRISPRa doubles)

**Asks.** Under the double activation A+B, does each gene go `up`, `down` or stay `equivalent_mean`?
**Variants.**

- `components_hidden`: only A+B is named.
- `single_support`: the measured single responses of A and B are given, which requires both singles to be TRAIN.

**Strata.** `seen` = how many singles were TRAIN (`both_seen` / `one_seen` / `neither_seen`).
**Primary metric.** Balanced accuracy against the additive-singles baseline (PC6). It is not estimable in v0.1: there
are only 14 test combination clusters.

Example input (dev, G01, `single_support`; the supplied numbers are public TRAIN support, and the gold is not shown
because every Norman double is test in G04/G09a):

```text
Two genes are perturbed together (a combination). The measured responses to each single perturbation are supplied as
support observations. For each query gene predict how its mean expression changes under the COMBINATION …
Context: species human; cell line: K562; protocol: CRISPR activation single-cell Perturb-seq.
Interventions:
- i1: crispra of FEV (HGNC:18562), AHR (HGNC:348)
Supplied measured support:
- s1 = measured response to crispra of FEV (625 cells): … HES1 -0.158 (s.e. 0.009); ID1 +0.205 (s.e. 0.021);
  … HES6 -0.254 (s.e. 0.017); FADS1 +0.344 (s.e. 0.022); … FABP5 -0.231 (s.e. 0.019).
- s2 = measured response to crispra of AHR (466 cells): … HES1 -0.087 (s.e. 0.016); ID1 +0.024 (s.e. 0.018);
  … HES6 -0.146 (s.e. 0.022); FADS1 +0.038 (s.e. 0.022); … FABP5 -0.210 (s.e. 0.022).
Queries:
q04 | HES1 (HGNC:5192) | i1 | direction3 | classes: up, down, equivalent_mean | margin 0.1
q06 | ID1 (HGNC:5360) | i1 | direction3 | …
…  (24 queries)
```

The additive reading of the support is what the `additive` baseline would answer. It gives:

| Gene | Δ_A + Δ_B | Additive answer |
|---|---|---|
| HES1 | −0.245 | down |
| ID1 | +0.229 | up |
| FADS1 | +0.382 | up |
| FABP5 | −0.441 | down |
| HES6 | −0.400 | down |

A model adds value only where it knows when the two effects do *not* add: saturation, redundancy or epistasis
between the pathways.

### P08 — Statistical interaction

**Asks.** For the same doubles and genes as P07: is the interaction I = Δ_AB − Δ_A − Δ_B above +0.10 (`up`), below
−0.10 (`down`) or within ±0.10 (`equivalent_mean`, i.e. additive)?
**Note.** About 95% of eligible test interactions are additive at this margin. A constant `equivalent_mean` therefore
scores high accuracy, and only balanced metrics are meaningful. Interaction depends on the scale; on this scale it
says nothing about protein-level pathway order.

Example input (dev, G01, `single_support`; output illustrative):

```text
The measured responses to each single perturbation are supplied as support observations. For each query gene,
predict the interaction = change(A+B) minus change(A) minus change(B) on the scale mean log1p(counts per 10,000)
relative to the shared matched controls: up (above +0.1), down (below -0.1) or equivalent_mean (additive within plus
or minus 0.1).
Interventions:
- i1: crispra of MAPK1 (HGNC:6871), IGDCC3 (HGNC:9700)
Supplied measured support:
- s1 = measured response to crispra of MAPK1 (648 cells): FKBP4 -0.187 (s.e. 0.017); …
- s2 = measured response to crispra of IGDCC3 (498 cells): FKBP4 -0.077 (s.e. 0.020); …
Queries:
q01 | FKBP4 (HGNC:3720) | interaction(i1, s1, s2) | direction3 | classes: up, down, equivalent_mean | margin 0.1
…
```

```json
{"query_id": "q01", "probabilities": {"up": 0.15, "down": 0.05, "equivalent_mean": 0.80}}
```

### P09 — Dose response (sci-Plex3; interpolation and extrapolation)

**Asks.** A compound is given at 10, 100, 1,000 and 10,000 nM, each dose against its own plate-matched vehicle. The
model predicts each *held-out* dose's direction:

- G08i holds out 100 and 1,000 nM;
- G08e holds out 10,000 nM.

It also classifies the gene's trajectory across all four doses: `flat`, `monotone_increasing`,
`monotone_decreasing` or `nonmonotone`. The prompt says "Do not assume monotonicity".
**Variants.** `hidden` (no measurements) and `dose_support` (the TRAIN doses of the same series are supplied).
**Notes.**

- Test only.
- The shape endpoint is class-deficient: no `nonmonotone` shape resolves, so it is never a headline.
- Series where high doses killed the cells are missing (informative absence).

Example input (G08e, `hidden`; output illustrative):

```text
The compound is applied at the listed concentrations. Each concentration is compared with its own plate-matched
vehicle controls … (1) for each queried concentration predict up, down … or equivalent_mean …; (2) classify the
gene's dose trajectory across ALL listed concentrations in increasing order …: flat, monotone_increasing,
monotone_decreasing or nonmonotone. Do not assume monotonicity.
Context: species human; cell line: A549; protocol: single-cell chemical transcriptomics (sci-Plex) …; time: 24 h.
Interventions:
- i1: chemical of 2-Methoxyestradiol (2-MeOE2) at 10 nM in ctx_10nM
- i2: … at 100 nM in ctx_100nM
- i3: … at 1000 nM in ctx_1000nM
- i4: … at 10000 nM in ctx_10000nM
Queries:
q01d10000nM | TMEM120B (HGNC:32008) | i4 | direction3 | classes: up, down, equivalent_mean | margin 0.1
q01shape | TMEM120B (HGNC:32008) | dose_series(i1, i2, i3, i4) | dose_shape | classes: monotone_increasing,
           monotone_decreasing, nonmonotone, flat | margin 0.1
…
```

```json
{"query_id": "q01d10000nM", "probabilities": {"up": 0.2, "down": 0.3, "equivalent_mean": 0.5}},
{"query_id": "q01shape", "probabilities": {"monotone_increasing": 0.1, "monotone_decreasing": 0.25,
                                           "nonmonotone": 0.05, "flat": 0.6}}
```

### P10, P11 — not built

- **P10 (cross-modality: genetic knockdown → compound on the same target)** waits for a ChEMBL audit of single
  primary targets. It also needs a Tahoe-100M (D11) store pairing rule.
- **P11 (time course)** has no source with genuinely repeated measured times.

Neither has fabricated rows. See [task_cards/P10.md](task_cards/P10.md) and
[task_cards/P11_M03.md](task_cards/P11_M03.md).

---

## Interpretation track

### I01 — Legacy gene-set interpretation (PerturbQA GSE)

**Asks.** Summarize the process, pathway or complex behind a published cluster of genes (52 perturbation clusters and
25 downstream-gene clusters). The answer is a summary of at most 32 words, plus a rationale of at most 200 words.
**Scored by.**

- PerturbQA's ROUGE-1 recall against the curator annotation, as a *compatibility diagnostic only*.
- A rubric applied by the LLM judges: correct process, unsupported specificity and membership grounding.
- All 77 groups are test, and the annotations are public upstream.

Example input (test; the gold annotation is not shown):

```text
Gene set S1 lists genes for which CRISPRi knockdown of each listed gene in K562 cells (genome-wide Perturb-seq)
produced similar transcriptional responses, so the PerturbQA authors grouped these perturbations into one cluster.
What biological process, pathway, molecular complex or function best summarizes S1? …
Evidence:
- [members] Gene set S1 (6 genes, in published order): ZC3H13 [HGNC:20368]; CBLL1 [HGNC:21225]; METTL14
  [HGNC:29330]; METTL3 [HGNC:17563]; PSMG1 [HGNC:3043]; RBM15 [HGNC:14959].
Queries:
q01 | set S1 | baseline | free_explanation
```

```json
{"answers": [{"query_id": "q01", "summary": "<at most 32 words naming the process, pathway or complex>"}],
 "rationale": "<at most 200 words: which members support the summary, and which do not fit>"}
```

The output above shows the format only. All I01 groups are test. Their annotations are public upstream, but this
repository does not restate them. The judges reward a summary that names the right process and also flags members
that do not fit it.

### I02 — Which molecular machine was knocked down? (observed signature)

**Asks.** A CRISPRi knockdown produced the shown signed response: the top 20 down, the top 20 up and 10 unchanged
background genes, each with Δ and t. The model picks which of 12 HGNC gene groups the knocked-down gene belongs to,
or `insufficient_evidence` (q01). It then states a causal hypothesis that cites response features (q02).
**Views (paired).**

| View | Identity | Signature | Role |
|---|---|---|---|
| `full` | named | shown | |
| `evidence_only` | hidden | shown | **primary** |
| `name_only` | named | none | measures name knowledge |
| `background_removed` | hidden | shown, without the 10 background genes | |
| `members_masked` | hidden | shown, with all option-group members removed | |
| `corrupted` | hidden | values permuted | control |
| `conflicting_metadata` | named gene X | the signature of gene Y | control |

Why `evidence_only` is primary: 87% of targets carry their group's prefix in their symbol (PSMD6 → proteasome).

> **Known leak in the released files (audit 2026-12-09).** The chat prompt never shows episode IDs, so chat runs are
> unaffected. But in `public/I02/episodes.jsonl` each hidden view shares its `parent_episode_id` with the `full` and
> `name_only` views of the same condition, and those views name the target. A system that can read the release file
> (an agent, or a training crawl) can therefore recover the hidden target. See [audits/AUDIT-2026-12-09.md](audits/AUDIT-2026-12-09.md).

**Scored by.**

- q01: accuracy, macro-F1 and Brier score. Controls are never pooled into accuracy.
- q02 and claims: the judges, plus a deterministic check that each cited gene direction matches the display.

Example (dev, `evidence_only`; gold = HGNC group membership):

```text
K562 cells, CRISPRi Perturb-seq (essential-gene screen): knockdown of an undisclosed gene produced the measured
transcriptional response in evidence [sig]. (q01) Which HGNC gene group (molecular machine or process) does the
knocked-down gene most likely belong to? … (q02) In "summary", state a short causal hypothesis that links the
knockdown to specific features of the response; cite genes and their directions …
Interventions:
- i1: crispri of undisclosed_gene
Evidence:
- [sig] Measured response to the knockdown (change in mean log1p(counts per 10,000) versus 10691 matched
  non-targeting control cells; t = change / s.e.; the knocked-down gene itself is not shown). Strongest decreases:
  RPS3 -0.378 (t -15.2); EEF1A1 -0.341 (t -14.6); RPS9 -0.321 (t -12.5); RPS24 -0.300 (t -12.4); … RPL13A -0.329 …
  Strongest increases: EIF5 +0.303 (t +9.8); MED10 +0.347 (t +9.6); … DDIT3 +0.298 (t +8.6); … TXNIP +0.339 …
  Other measured genes with little change: TSEN54 -0.000 (t -0.0); CLPP -0.001 (t -0.0); …
Queries:
q01 | set hgnc_gene_group | i1 | class_choice | candidates: S ribosomal proteins, Aminoacyl tRNA synthetases Class
    II, L ribosomal proteins, Eukaryotic translation initiation factor 3 complex subunits, Large subunit
    mitochondrial ribosomal proteins, INO80 complex subunits, Nucleoporins, Integrator complex, V-type ATPase
    subunits, Proteasome, Mediator complex, Exosome complex, insufficient_evidence
q02 | text hypothesis | i1 | free_explanation
```

Gold q01: **S ribosomal proteins**. The hidden target is RPSA.

The signature itself only says "cytosolic ribosome" (RPS and RPL down together). Telling the S subunit from the L
subunit needs more than reading off the top genes, which is why both ribosome classes are options.

---

## Mechanism track

### M01 — Supported mechanistic commitments (Adamson UPR)

**Asks.** K562 cells under an ER stressor have the three UPR sensors (ATF6, IRE1/ERN1, PERK/EIF2AK3) knocked down
in every subset. In profile MECH-S the three *single* knockdowns are supplied as measured support. The model must:

- predict the three branch programs under the triple knockdown (q01–q03);
- predict them under the three held-out pairs (q04–q12);
- state at most five typed causal claims (q13), adjudicated by two LLM judges against frozen literature references.

MECH-P is the reverse: the pairs are supplied, and the singles and the triple are held out. Thapsigargin is dev and
tunicamycin is test.

Example input (dev, thapsigargin, MECH-S; the supplied support is public; labels not shown):

```text
K562 cells were treated with thapsigargin 100nM 4h. CRISPRi knocked down combinations of the three UPR sensors ATF6,
ERN1 (IRE1alpha) and EIF2AK3 (PERK). Measured responses to CRISPRi of ATF6 (s1); CRISPRi of EIF2AK3 (s2); CRISPRi of
ERN1 (s3) are supplied as support observations … (1) Queries q01-q03: for the knockdown of all three sensors
(intervention i1), predict each program's change versus matched control … (2) Queries q04-q12: predict the same for
the held-out knockdowns CRISPRi of ATF6+EIF2AK3 (i2); CRISPRi of ATF6+ERN1 (i3); CRISPRi of EIF2AK3+ERN1 (i4) …
Evidence:
- [prog01] Program REACTOME:R-HSA-380994 (ATF4 activates genes in response to endoplasmic reticulum stress): 27 …
- [prog02] Program REACTOME:R-HSA-381038 (XBP1(S) activates chaperone genes): 49 measured member genes: …
- [prog03] Program REACTOME:R-HSA-381183 (ATF6 (ATF6-alpha) activates chaperone genes): 10 measured member genes: …
Supplied measured support:
- s1 = CRISPRi of ATF6 (509 cells). Program activity change: R-HSA-380994 -0.0602; R-HSA-381038 -0.1120;
  R-HSA-381183 -0.6926. Member genes: … HSPA5 -1.055 (0.028), HSP90B1 -0.734 (0.022), …
- s2 = CRISPRi of EIF2AK3 (468 cells): R-HSA-380994 -0.4186; R-HSA-381038 -0.1238; R-HSA-381183 -0.8012. …
- s3 = CRISPRi of ERN1 (515 cells): R-HSA-380994 -0.0415; R-HSA-381038 -0.1871; R-HSA-381183 -0.0208. …
Queries:
q01 | program REACTOME:R-HSA-380994 | i1 | direction3 | classes: up, down, equivalent_mean | margin 0.034995
…
q12 | program REACTOME:R-HSA-381183 | i4 | direction3 | … | margin 0.034995
q13 | text claims | i1 | free_explanation
```

Output (illustrative):

```json
{"answers": [{"query_id": "q03", "probabilities": {"up": 0.02, "down": 0.95, "equivalent_mean": 0.03}}, "…",
             {"query_id": "q13", "summary": "ATF6 and PERK each sustain the ATF6-chaperone program; IRE1 mainly drives XBP1 targets."}],
 "claims": [{"claim_id": "c1", "query_ids": ["q03"], "subject": "ATF6", "relation": "required_for",
             "object": "HSPA5 induction", "molecular_layer": "transcript",
             "context_scope": "K562, thapsigargin 4 h", "evidence_ids": ["prog03"], "confidence": 0.8,
             "assumption": false}]}
```

**Joint success** = outcome correct AND at least one judge-supported claim AND no wrong held-out prediction.

At the primary margin every *determinate* M01/M02 label is `down`. The direction endpoints are therefore
class-deficient, and M01's headline is the judged claim support.

### M02 — Choose the discriminating experiment, then predict it

**Asks.** Two hypotheses are stated:

- H1: induction of readout R under the stressor requires sensor X;
- H2: it requires sensor Y.

Given 2–4 candidate knockdown arms, the model picks one whose outcome would discriminate H1 from H2, or answers
`not_identifiable_from_candidates` (q01). It then predicts every candidate's outcome (q02 onward).

**Gold for q01** is pure design logic: an arm discriminates if and only if its target set contains exactly one of
{X, Y}. The panels are balanced: 36 identifiable and 36 not.

> **Known shortcut (audit 2026-12-09).** The number of candidates gives the answer away. Every identifiable panel
> shows 4 arms, and every non-identifiable panel shows 2. The rule "2 arms → `not_identifiable_from_candidates`,
> otherwise any arm" scores about 0.72–0.75 on q01 without any biology. Read q01 against that floor, not 0.5,
> until the panels are resized. See [audits/AUDIT-2026-12-09.md](audits/AUDIT-2026-12-09.md).

Example (dev, MECH-P; q01 gold shown, follow-up labels not shown):

```text
K562 cells were treated with thapsigargin 100nM 4h …. Readout: program REACTOME:R-HSA-381038 (XBP1(S) activates
chaperone genes) … Two candidate mechanisms: H1 = induction of the readout under this stressor requires ATF6; H2 = it
requires EIF2AK3. … Query q01: choose a candidate arm whose measurement would discriminate H1 from H2 …, or
not_identifiable_from_candidates if no candidate does. Queries q02 onward: predict the measured change of the
readout under every candidate arm.
Interventions:
- i1: crispri of EIF2AK3   - i2: crispri of EIF2AK3, ERN1, ATF6   - i3: crispri of ATF6   - i4: crispri of ERN1
Queries:
q01 | … | class_choice | candidates: arm1, arm2, arm3, arm4, not_identifiable_from_candidates | arm1 = CRISPRi of
    EIF2AK3 (i1); arm2 = CRISPRi of ATF6+EIF2AK3+ERN1 (i2); arm3 = CRISPRi of ATF6 (i3); arm4 = CRISPRi of ERN1 (i4)
q02 | program REACTOME:R-HSA-381038 | i1 | direction3 | … | margin 0.034995
…
```

| Candidate | Contains exactly one of {ATF6, EIF2AK3}? |
|---|---|
| arm1 (EIF2AK3) | yes: **gold** |
| arm3 (ATF6) | yes: accepted alternative |
| arm2 (the triple) | no: it removes both |
| arm4 (ERN1) | no: it removes neither |

**Joint correctness** = a discriminating choice AND the correct follow-up prediction for the chosen arm.

### M04 — PertReasonQA reference replication

**Asks.** The original PertReasonQA question: is effect gene G `up`, `down` or `unchanged` after perturbation P in
cell type C?
**Variants (separate episodes, never pooled).**

- `no_path` (primary): context only.
- `reference_path_conditioned`: also shows retrieved knowledge-graph edges, which contain the outcome-consistent
  reference path in 91–98% of items. It is never treated as clean forward prediction.

**Notes.** Even `no_path` selects its entity list through a graph field (DR-018). Claims are compared with the
reference path only as a *diagnostic*.

Example (dev = the official `valid` split with a reconstructed prompt; public upstream label):

```text
Is the expression of ACTG1 up, down, or unchanged after the chemical perturbation AZD-8330 in B cells? Answer from
the supplied context and your own knowledge of the biological pathway that connects the perturbation to the effect
gene.
Evidence:
- [basal] Basal expression levels in the unperturbed state, as discretized by the dataset authors: ACTG1: high; BCL2:
  medium; JUN: medium; MAP2K1: low; MAP2K2: medium; RHOA: medium; STAT1: medium; TP53: low.
- [entities] Any causal edges you state must use only these entities: ["AZD-8330", "ACTG1", "BCL2", "JUN", "MAP2K1",
  "MAP2K2", "RHOA", "STAT1", "TP53"]
Queries:
q01 | ACTG1 (HGNC:144) | i1 | class_choice | candidates: up, down, unchanged
```

Gold: **down**. AZD-8330 is a MEK1/2 inhibitor.

Note that the entity list already names MAP2K1 and MAP2K2, the drug's targets. That is the graph-field dependence
DR-018 documents.

---

## Synthetic track

All rules are given. No biology is needed, and memorization is impossible: node names are random tokens and the
test topologies never appear in train or dev. The generator is public, so these families measure rule *composition*,
not secrecy.

### S01 — Signed-path composition (linear DAG)

**Asks.** For each (intervention, readout) pair, the model gives the exact effect (`synthetic_value`, tolerance
1e-6) and its direction (`direction3`, margin 1e-6). In 40% of multi-path circuits the signed paths cancel exactly.

Example (dev, motif `diamond_shortcut`):

```text
Interventions:
- i2: synthetic_do of N1E6, set to value 1
- i3: synthetic_do of N53E, set to value 0
- i5: synthetic_do of N2D8, set to value 2
Evidence:
- [e00] Stipulated synthetic linear causal model … An intervention do(X = v) deletes the equation of X and holds X
  at v … Direction classes: up if the effect is greater than 1e-06, …
- [e01] N71B = -1 + 2*N248 + 2*N2D8 + 2*N53E.
- [e02] N1E6 = 0.
- [e03] N695 = 2 - N2D8.
- [e04] N2D8 = 1 - 3*N53E.
- [e05] N248 = 3 + 2*N53E.
- [e06] N53E = 1 + 2*N1E6.
Queries:
q01 | node N71B | i5 | synthetic_value | margin 1e-06
q07 | node N71B | i3 | synthetic_value | margin 1e-06
q10 | node N71B | i3 | direction3 | classes: up, down, equivalent_mean | margin 1e-06
q14 | node N71B | i5 | direction3 | …
…  (14 queries)
```

| query | gold | why |
|---|---|---|
| q01 | 8 | do(N2D8 = 2) raises N2D8 from −2 to 2: 2 × 4 = 8 |
| q14 | up | |
| q07 | 0 | do(N53E = 0): ΔN53E = −1, ΔN2D8 = +3, ΔN248 = −2, so ΔN71B = 2(−2) + 2(3) + 2(−1) = 0, an exact cancellation |
| q10 | equivalent_mean | |

The real verifier scored a sample answer that missed the cancellation (it said q07 = 4 and q10 = `up`). The result
was **reward 12/14 = 0.857**, with both cancellation queries wrong.

### S02 — Boolean gates, redundancy and bypass

**Asks.** The settled 0/1 state of a readout at baseline and under interventions, in a circuit with AND, OR, NOT,
k-of-n, AND-NOT and level-threshold rules.
**Structure.** Episodes come in minimal-pair triples:

- `base`;
- `relevant`: one change that flips the focal answer;
- `irrelevant`: one change that alters nothing.

Example (dev, motif `or_of_and`, role `base`):

```text
- [e01] NEEA = N3FC AND NC28.        - [e03] NC28 = 0 (Boolean input; constant at baseline).
- [e04] N297 = N741 AND N89B.        - [e06] N3FC = 0 (Boolean input; constant at baseline).
- [e05] N185 = N297 OR NEEA.         - [e08] N741 = 0 …   - [e07] N89B = 1 …
Interventions: i2: do(N3FC = 1); i3: do(NEEA = 1); i5: do(NC28 = 1); i4: do(N3FC, NEEA = 1)
q03 | node N185 | baseline | synthetic_choice | candidates: 0, 1
q04 | node N185 | i2 | …      q05 | node N185 | i5 | …      q06 | node N185 | i3 | …
```

Gold:

- q03 (baseline) = `0`;
- q04 = `0` (an AND needs both inputs, and NC28 is still 0);
- q05 = `0`;
- q06 = `1` (forcing NEEA bypasses the gate).

### S03 — Ambiguity and experimental discrimination

**Asks.** A linear circuit has unknown constants, exact observations and three candidate experiments. The four
queries are identical in every episode, so their presence never hints at identifiability:

| Query | Asks |
|---|---|
| q1 | Is the target effect identifiable? |
| q2 | The tightest interval of compatible values |
| q3 | The exact value (scored only if identifiable) |
| q4 | Which experiment would decide it, or `no_experiment_needed` |

Example (dev):

```text
- [e01] N164 = 3 + 2*NB0B.   - [e02] NB0B = 2.   - [e03] N965 = -1 + u1*N164.
- [e04] N343 = 3 + u2*N147 - N164 + 3*N965.     - [e05] N147 = 1 + 3*N164.
- [e06] Unknown u1 takes exactly one of the values: -1, 0.
- [e07] Unknown u2 takes exactly one of the values: -2, -1, 0.
- [e08] Observed exactly at baseline (no intervention): N147 = 22, N164 = 7, N343 = -51, N965 = -1, NB0B = 2.
- [e09] Observed exactly under do(NB0B = 3): N343 = -65, N965 = -1.
- [e10..e12] Candidate experiments x1, x2, x3 …
Target: effect of i1 = do(N164 = 1) on N343.
```

Gold:

- q1 `identifiable`;
- q2 `[42, 42]`;
- q3 `42`;
- q4 `no_experiment_needed`.

Here is why. N965 = −1 = −1 + 7·u1 forces u1 = 0, and N343 = −7 + 22·u2 = −51 forces u2 = −2. Under do(N164 = 1),
N343 = 3 − 8 − 1 − 3 = −9, so the effect is −9 − (−51) = 42.

The cycle of episode classes (not identifiable / identifiable-unique / identifiable with several compatible models)
rewards a model that says "not identifiable" when it is true. Confident storytelling is not rewarded.
