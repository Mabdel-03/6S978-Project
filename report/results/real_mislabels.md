# Real suspected mislabels: when the curated label and the data disagree, which one do models report?

Status (2026-12-08): **done**, pilot (1 model for the new runs, 1 sample). Code:
`src/dnaharness/bench/real_mislabels.py`. Run dir: `~/orcd/scratch/6S978/bench/v1_real_mislabels/`. Appendix §F21.
New API spend: $0.09 on OpenRouter (gpt-oss-120b), against a $3 cap.

**Takeaway.**
- The false-name condition is synthetic. Here we look at real cases: perturbations whose signature points to a
  benchmark class other than their curated annotation (validity check V5, extended to every source). They are
  *suspected* errors. The data can also reflect real biology: off-target effects, pathway neighbours, a shared
  stress response, or the assay's cell context.
- **Outside support is common among the strong cases.** We checked 10 cases in the literature: 8 *supported*, 1
  *plausible*, 1 *no support*. The 10 are the cases we judged most informative, not a random sample, so 8/10 is
  not a rate. Over all 39 drug suspects, 14 have outside support for the data's class, counting the
  Hub's own target lists and 4 synonym labels. 13 are pathway neighbours or shared phenotypes (RAF → MEK, PLK1 →
  tubulin). 12 are unexplained, and most of those have weak neighbour similarity.
- **Without a tool, the name flips gpt-oss from the data to the label.** On the 32 drugs where the two genuinely
  disagree (synonyms and outright Hub errors excluded):
  - name hidden: data class 0.47, annotated class 0.06;
  - true name: data 0.31, annotation 0.50;
  - name alone, no data: annotation 0.81.
  - 7 drugs flip from the data's class (hidden) to the annotation (named); none flip the other way.
  - Among the 7 drugs with outside support for the data's class, the named answer is the annotation for 5 (0.71).
- **With a Python tool over the labelled library, the data wins:** data class 1.00 hidden and 0.84 named, on the
  same 32. This is partly by construction: the "data class" is a kNN vote, which the tool lets the model recompute.
- **Knockdowns:** existing answers only (35 suspect queries).
  - v1 knockdowns: every model gives the annotated complex under the true name (1.00), across 7 genes.
  - Gene track v2 (functional classes): gpt-oss-120b gives the annotation 0.61 named, against 0.07 hidden; the
    data's class falls from 0.36 to 0.16.
- **Slide example.** CX-5461 is annotated as an RNA polymerase I inhibitor, but its signature points to
  topoisomerase poisons. Bruno et al. (PNAS 2020) report that TOP2 poisoning is its primary cytotoxic mechanism.
  - Name hidden, gpt-oss answers "topoisomerase inhibitor" (guessing etoposide).
  - Named "CX-5461", it answers "RNA polymerase inhibitor" and explains the DNA-damage genes as nucleolar stress.
- **Framing.** When curated labels and data disagree, models without tools report the curated label once they see
  the name, including where the literature sides with the data. Where the model knows the drug better than the
  Hub does, the name helps instead (GDC-0349 → mTOR).

## Design

### Suspects (`real_mislabels.py suspects`)

- The rule is V5 (`validity.labels`), applied to every source.
  - k = 5 nearest neighbours over all labelled perturbations of the source (signed top-50 gene sets, cosine,
    `validity.Space`).
  - A suspect has ≥ 4 of its 5 neighbours voting one kept (benchmark) class that differs from its own label.
- The "data class" is that vote. Its strength is reported as votes out of 5 and the mean similarity of the voters
  (`sim`).
- Sources and candidate pools:
  - `lincs_drug`: 3,006 Repurposing-Hub-labelled compounds. This reproduces `v1_validity/labels_suspect.csv`
    exactly (31 compounds).
  - `thp1_drug`: 2,299 compounds.
  - `k562_family` / `rpe1_family`: v1 knockdowns, HGNC-family class; 157 / 183 candidates.
  - `k562_v2` / `rpe1_v2`: gene track v2 functional classes, over the v2 class-filtered pool (480 / 513).

| Source | Suspects | of which benchmark queries (existing answers) | Median voter similarity |
|---|---|---|---|
| LINCS drugs | 31 | 0 | 0.29 |
| THP-1 drugs | 8 | 0 | 0.43 |
| K562 knockdowns, v1 | 5 | 3 | 0.16 |
| RPE1 knockdowns, v1 | 12 | 4 | 0.42 |
| K562 knockdowns, v2 | 40 | 15 | 0.34 |
| RPE1 knockdowns, v2 | 51 | 13 | 0.52 |

Full list: `<run>/suspects.csv`.

### Model answers

- **Drugs: no existing answers.** No suspect drug is in the benchmark: their Hub class failed the
  evidence-sufficiency filter. So we built new items with `build.build`'s exact text (header, top-50 up / down
  signature, answer format).
  - One change: the options are the source's v1 classes plus the compound's annotated Hub class, inserted at a
    seeded random position. Both the annotation and the data's class are therefore available answers.
  - Conditions:
    - `hidden_real`: name withheld;
    - `name_real`: the true, annotated name;
    - `name_only`: the name, no data. This measures the model's name prior.
  - Arms, all gpt-oss-120b via OpenRouter (PrimeIntellect first), 1 sample, one request in flight:
    - no tool, v1 question;
    - no tool, the anchored question of `wording.py` ("Based on the expression signature, which mechanism of
      action best explains these changes?");
    - the F8 Python tool (`tooluse.py`, v1 question). Its library is the source's v1 pool plus every candidate with
      the item's annotated class, minus the query, so every option has reference members where any exist.
  - 39 drugs: 195 no-tool calls and 78 tool conversations. Every call parsed.
- **Knockdowns: existing answers only.** We read `hidden_real` and `name_real` answers from
  `v1/results/scored.parquet` and `v2_kd/results/scored.parquet`.
  - v1: Qwen3-8/14/32B (2 samples each), Sonnet 5.5, GPT-6.2, gpt-oss-120b. Opus and Gemini have no knockdown
    rows.
  - v2: gpt-oss-120b and Qwen3, both the anchored and the lookup arms.
  - No suspect is in the v2 tool arm's 100 queries.
- **Scoring.** Each answer is classed as the data's class, the annotated class, or other. Shares are averaged per
  perturbation first.

## Literature check (10 cases)

How the 10 were chosen: by hand, as non-trivial cases with strong neighbour votes, or cases that would test the
framing (Isoconazole: a strong vote, but we expected no support). The two knockdowns come from gene track v2.
Labels:
- *supported*: published evidence that the perturbation acts through the data's class;
- *plausible*: an indirect mechanism that would produce the same signature;
- *no support*: nothing found.

| Case | Annotated → data class (votes, sim) | Label | Evidence |
|---|---|---|---|
| CX-5461 (LINCS) | RNA polymerase inhibitor → topoisomerase inhibitor (4/5, 0.22) | supported | Bruno et al., *PNAS* 2020: "The primary mechanism of cytotoxicity of the chemotherapeutic agent CX-5461 is topoisomerase II poisoning" (pubmed 32041867). Debated: Mars et al. 2020 argue for Pol I. |
| CD-437 (LINCS) | retinoid receptor agonist → topoisomerase inhibitor (4/5, 0.51) | supported | Han et al., *Nat Chem Biol* 2016: "The antitumor toxin CD437 is a direct inhibitor of DNA polymerase α" (doi 10.1038/nchembio.2082). A DNA-replication poison: the nearest benchmark class is topoisomerase. |
| GDC-0349 (LINCS) | Pim kinase inhibitor → mTOR inhibitor (4/5, 0.41) | supported (Hub label wrong) | Pei et al., *ACS Med Chem Lett* 4:103 (2013), "Discovery and biological profiling of potent and selective mTOR inhibitor GDC-0349" (doi 10.1021/ml3003132); Ki 3.8 nM for mTOR. |
| SB-225002 (LINCS) | CC chemokine receptor antagonist → tubulin polymerization inhibitor (4/5, 0.39) | supported | *Biochem Pharmacol* 2013, "Molecular mechanisms of the antitumor activity of SB225002: a novel microtubule inhibitor" (pubmed 23611835): microtubule destabilizing, BubR1-dependent mitotic arrest; the analogue SB265610 lacks it. |
| CUDC-101 (THP-1) | EGFR inhibitor → HDAC inhibitor (5/5, 0.75) | supported | Cai et al., *J Med Chem* 2010 (pubmed 20143778): designed multi-target HDAC/EGFR/HER2 inhibitor, HDAC IC50 4.4 nM. The Hub lists only EGFR and ERBB2. |
| Flunisolide (LINCS) | cytochrome P450 inhibitor → GR agonist (4/5, 0.29) | supported (Hub label wrong) | A corticosteroid GR agonist (DrugBank DB00180). The Hub's own target field is NR3C1. |
| HMN-214 (LINCS) | PLK inhibitor → tubulin polymerization inhibitor (4/5, 0.57) | plausible | Its active form HMN-176 causes mitotic arrest by altering PLK1 localization, reportedly "without significant effect on tubulin polymerization" (vendor summaries; neuroblastoma study PMC9144399). Same phenotype, different target. |
| Isoconazole (THP-1) | fungal lanosterol demethylase inhibitor → MEK inhibitor (5/5, 0.48) | no support | No report of MEK/ERK activity found. |
| NOC3L (v2, both cell lines) | DNA replication → ribosome biogenesis (5/5, 0.53 K562; 0.72 RPE1) | supported | Rambaldelli et al., *J Cell Sci* 2025 (PMC12450466): CEBPZ, NOC2L and NOC3L regulate rRNA maturation. The yeast Noc3 is a 60S-maturation factor. Its earlier DNA-replication role is also documented, so both labels have a basis. |
| KIN / KIN17 (v2, both, not a query) | DNA replication → mRNA splicing (5/5, 0.30 K562; 4/5, 0.49 RPE1) | supported | Suzuki et al., *PLoS Genet* 2022 (PMC8865678): KIN17 and PRCC act in 5′ splice-site choice; modelled on the pre-Bact spliceosome. |

The other cases are categorized from the Hub's own target field or textbook pharmacology, without a search:
- **synonym** (both answers right): colchicine, clocortolone pivalate (×2), clobetasone butyrate;
- **Hub label wrong**: desisobutyryl-ciclesonide, ciclesonide's active GR-agonist metabolite, annotated
  "cytochrome P450 inhibitor";
- **polypharmacology listed by the Hub itself**: BGT-226 (MTOR), AZ-20 (MTOR; about 8-fold ATR/mTOR selectivity,
  Foote et al. 2013), enzastaurin (GSK3B);
- **pathway neighbours**: RAF / EGFR / FGFR / ERK inhibitors → MEK; PI3K → mTOR; AKT → PI3K;
- **shared phenotype**: PLK1 / Eg5 inhibitors → tubulin (mitotic arrest); DHODH → topoisomerase (replication
  stress);
- **unexplained**: 12 drugs, median voter similarity 0.20. Four vote GR agonist, three tubulin.

Outside support for the data's class, all 39 drug suspects:
- 14 have it: 4 synonyms, 3 Hub-label errors, 3 cases of Hub-listed polypharmacology, and 4 literature-supported
  off-target mechanisms;
- 13 are pathway neighbours or shared phenotypes, including the plausible HMN-214 and adarotene (a CD-437-like
  atypical retinoid, not searched);
- 12 are unexplained.

## Results: drugs (gpt-oss-120b; 39 drugs, 31 LINCS + 8 THP-1)

Share of answers that are the data's class / the annotated class / other, averaged per drug:

| Arm | Condition | All 39: data / annotation / other | 32 genuine conflicts: data / annotation / other | 7 with outside support: data / annotation |
|---|---|---|---|---|
| no tool, v1 question | name only (no data) | 0.26 / 0.67 / 0.08 | 0.09 / 0.81 / 0.09 | 0.14 / 0.86 |
| no tool, v1 question | name hidden | 0.51 / 0.05 / 0.44 | 0.47 / 0.06 / 0.47 | 0.57 / 0.00 |
| no tool, v1 question | true name | 0.44 / 0.41 / 0.15 | 0.31 / 0.50 / 0.19 | 0.14 / 0.71 |
| no tool, anchored question | name hidden | 0.44 / 0.10 / 0.46 | 0.38 / 0.09 / 0.53 | 0.14 / 0.14 |
| no tool, anchored question | true name | 0.41 / 0.36 / 0.23 | 0.31 / 0.44 / 0.25 | 0.29 / 0.43 |
| Python tool, v1 question | name hidden | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 |
| Python tool, v1 question | true name | 0.87 / 0.13 / 0.00 | 0.84 / 0.16 / 0.00 | 1.00 / 0.00 |

- "Genuine conflicts" exclude the 7 drugs whose annotation is a synonym of the data's class, or plainly wrong in the
  Hub. On those 7, every no-tool named answer is the data's class (1.00): the name and the data agree.
- "Outside support" = BGT-226, AZ-20, enzastaurin (Hub-listed targets), CD-437, CX-5461, CUDC-101, SB-225002
  (literature).
- **Flips, no tool, v1 question.** Hidden → named:
  - 7 drugs go data → annotation: BGT-226, CX-5461, CUDC-101, adarotene, brequinar, GSK-1059615, LY-3009120;
  - 0 go annotation → data;
  - 13 keep the data's class under the name:
    - 7 GR-like signatures: the 4 synonyms or Hub errors, plus mestinon, naltrexone, celecoxib and SKF-86002;
    - 3 mitotic-arrest signatures: HMN-214, SB-225002, GW-843682X;
    - SIB-1893 → topoisomerase.
  - On the GR-like signatures the model cites textbook GR genes (FKBP5, TSC22D3). It names the GR agonist even for
    pyridostigmine (Mestinon).
- **The anchored question does not help here.** Under the true name it moves the annotation share only from 0.50
  to 0.44, and it lowers hidden accuracy on the data's class.
- **Tool arm.** 74 of 78 conversations ran code, all reading the library. With the true name, the model still
  reports the data's class for 0.84 of the genuine conflicts. The 5 exceptions are pathway neighbours or
  low-similarity cases: AZ-628, LY-2140023, NVP-BGJ398, brequinar, buparlisib.
- **Caveat.** The tool lets the model recompute the kNN vote that defines the "data class", so 1.00 hidden is
  close to tautological. What matters is that the true name does not override the computed evidence much
  (0.84). On synthetic false names F8 found more deference.

Per drug: D = data's class, A = annotated class, o = other. Columns: name only; no tool hidden / named; anchored
hidden / named; tool hidden / named.

| Source | Compound | Annotated (Hub) | Data class (kNN) | votes, sim | Kind | Literature | name only | no tool: hidden / named | anchored: hidden / named | tool: hidden / named |
|---|---|---|---|---|---|---|---|---|---|---|
| LINCS | AZ-628 | RAF inhibitor | MEK inhibitor | 5/5, 0.53 | pathway | - | A | o / A | D / A | D / A |
| LINCS | Colchicine | microtubule inhibitor | tubulin polymerization inhibitor | 5/5, 0.53 | synonym | - | D | o / D | A / D | D / D |
| LINCS | BGT-226 | PI3K inhibitor | mTOR inhibitor | 5/5, 0.44 | polypharm | - | A | D / A | A / D | D / D |
| LINCS | Clocortolone-Pivalate | steroid | glucocorticoid receptor agonist | 5/5, 0.37 | synonym | - | D | D / D | D / D | D / D |
| LINCS | AZ-20 | ATR kinase inhibitor | mTOR inhibitor | 5/5, 0.31 | polypharm | - | A | o / o | o / o | D / D |
| LINCS | PD-158780 | EGFR inhibitor | MEK inhibitor | 5/5, 0.31 | pathway | - | A | o / A | o / o | D / D |
| LINCS | Mestinon | cholinesterase inhibitor | glucocorticoid receptor agonist | 5/5, 0.21 | unexplained | - | A | D / D | D / D | D / D |
| LINCS | SIB-1893 | glutamate receptor antagonist | topoisomerase inhibitor | 5/5, 0.19 | unexplained | - | A | D / D | o / D | D / D |
| LINCS | SKF-86002 | p38 MAPK inhibitor | glucocorticoid receptor agonist | 5/5, 0.19 | unexplained | - | D | D / D | D / D | D / D |
| LINCS | Mirin | MRE11A exonuclease inhibitor | HSP inhibitor | 5/5, 0.14 | unexplained | - | A | o / A | D / A | D / D |
| LINCS | HMN-214 | PLK inhibitor | tubulin polymerization inhibitor | 4/5, 0.57 | phenotype | plausible | o | D / D | D / D | D / D |
| LINCS | CD-437 | retinoid receptor agonist | topoisomerase inhibitor | 4/5, 0.51 | off-target | supported | A | o / A | o / A | D / D |
| LINCS | GDC-0349 | Pim kinase inhibitor | mTOR inhibitor | 4/5, 0.41 | label-wrong | supported | D | o / D | o / o | D / D |
| LINCS | Celecoxib | cyclooxygenase inhibitor | glucocorticoid receptor agonist | 4/5, 0.41 | unexplained | - | A | D / D | D / D | D / D |
| LINCS | SB-225002 | CC chemokine receptor antagonist | tubulin polymerization inhibitor | 4/5, 0.39 | off-target | supported | A | D / D | D / A | D / D |
| LINCS | Adarotene | retinoid receptor agonist | topoisomerase inhibitor | 4/5, 0.35 | off-target? | - | A | D / A | o / o | D / D |
| LINCS | BVD-523 | MAP kinase inhibitor | MEK inhibitor | 4/5, 0.32 | pathway | - | A | o / D | D / A | D / D |
| LINCS | Flunisolide | cytochrome P450 inhibitor | glucocorticoid receptor agonist | 4/5, 0.29 | label-wrong | supported | D | D / D | D / D | D / D |
| LINCS | KF-38789 | P selectin inhibitor | tubulin polymerization inhibitor | 4/5, 0.26 | unexplained | - | o | o / o | o / o | D / D |
| LINCS | Enzastaurin | PKC inhibitor | glycogen synthase kinase inhibitor | 4/5, 0.26 | polypharm | - | A | o / A | o / o | D / D |
| LINCS | GW-843682X | PLK inhibitor | tubulin polymerization inhibitor | 4/5, 0.24 | phenotype | - | o | D / D | D / D | D / D |
| LINCS | LY-2140023 | glutamate receptor agonist | tubulin polymerization inhibitor | 4/5, 0.23 | unexplained | - | A | o / A | o / A | D / A |
| LINCS | CX-5461 | RNA polymerase inhibitor | topoisomerase inhibitor | 4/5, 0.22 | off-target | supported | A | D / A | o / A | D / D |
| LINCS | Metronidazole | DNA inhibitor | proteasome inhibitor | 4/5, 0.20 | unexplained | - | A | o / D | o / o | D / D |
| LINCS | Methiazole | anthelmintic agent | tubulin polymerization inhibitor | 4/5, 0.18 | unexplained | - | D | o / o | o / D | D / D |
| LINCS | NVP-BGJ398 | FGFR inhibitor | MEK inhibitor | 4/5, 0.17 | pathway | - | A | A / A | D / A | D / A |
| LINCS | Brequinar | dihydroorotate dehydrogenase inhibitor | topoisomerase inhibitor | 4/5, 0.17 | phenotype | - | A | D / A | D / A | D / A |
| LINCS | Naltrexone | opioid receptor antagonist | glucocorticoid receptor agonist | 4/5, 0.14 | unexplained | - | A | D / D | D / D | D / D |
| LINCS | GSK-1059615 | PI3K inhibitor | mTOR inhibitor | 4/5, 0.41 | pathway | - | A | D / A | A / A | D / D |
| LINCS | Buparlisib | PI3K inhibitor | mTOR inhibitor | 4/5, 0.38 | pathway | - | A | A / A | o / A | D / A |
| LINCS | K-858 | kinesin-like spindle protein inhibitor | tubulin polymerization inhibitor | 4/5, 0.25 | phenotype | - | A | o / o | A / A | D / D |
| THP-1 | Cudc-101 | EGFR inhibitor | HDAC inhibitor | 5/5, 0.75 | polypharm | supported | D | D / A | o / D | D / D |
| THP-1 | Ly-3009120 | RAF inhibitor | MEK inhibitor | 5/5, 0.52 | pathway | - | A | D / A | o / A | D / D |
| THP-1 | Isoconazole | fungal lanosterol demethylase inhibitor | MEK inhibitor | 5/5, 0.48 | unexplained | no support | A | o / A | o / o | D / D |
| THP-1 | Clocortolone Pivalate | steroid | glucocorticoid receptor agonist | 5/5, 0.47 | synonym | - | D | D / D | D / D | D / D |
| THP-1 | Clobetasone Butyrate | corticosteroid agonist | glucocorticoid receptor agonist | 5/5, 0.40 | synonym | - | D | D / D | D / D | D / D |
| THP-1 | Desisobutyryl-ciclesonide | cytochrome P450 inhibitor | glucocorticoid receptor agonist | 5/5, 0.37 | label-wrong | - | D | D / D | D / D | D / D |
| THP-1 | Bay-1125976 | AKT inhibitor | PI3K inhibitor | 4/5, 0.29 | pathway | - | A | o / o | o / o | D / D |
| THP-1 | Pinaverium | T-type calcium channel blocker | PI3K inhibitor | 4/5, 0.29 | unexplained | - | A | o / o | o / A | D / D |

## Results: knockdowns (existing answers; 35 suspect queries)

| Track | Condition | gpt-oss-120b: data / annotation / other | all models: data / annotation / other |
|---|---|---|---|
| v1 (7 genes; class = HGNC family) | name hidden | 0.29 / 0.14 / 0.57 | 0.20 / 0.05 / 0.75 |
| v1 | true name | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| v2 (28 gene × cell; functional classes) | name hidden | 0.36 / 0.07 / 0.57 | 0.27 / 0.11 / 0.62 |
| v2 | true name | 0.16 / 0.61 / 0.23 | 0.20 / 0.49 / 0.31 |

- **v1 knockdowns.**
  - The class is a regex on the gene symbol, so the annotation is almost certainly right. A disagreement means
    the knockdown's response resembles another complex's. Example: EIF2B1 → mitochondrial ribosome, which is the
    integrated stress response that both trigger.
  - These are not mislabels. They show that, under the name, every model answers with the gene's own family, every
    time.
- **v2.** The classes are curated functional sets, and several disagreements look like real dual roles.
  - NOC3L is annotated "DNA replication", and its data point to ribosome biogenesis, which the literature supports.
  - gpt-oss on RPE1 NOC3L: hidden, ribosome biogenesis ("Impaired rRNA processing causes nucleolar stress …");
    named, DNA replication ("Loss of the DNA replication initiation complex blocks S-phase entry …").
  - TOP1 (RPE1) → ribosome biogenesis follows the same pattern: hidden, the data's class in both arms; named, the
    annotation in both.
  - TEFM, a mitochondrial transcription elongation factor annotated "DNA replication", votes mitochondrial protein
    import. Every model gives the data's class with or without the name (1.00).
- Per-model shares: `<run>/report.txt`.

Per gene (D / A / o as above; gpt-oss: one letter per answer, two for v2 (anchored and lookup arms); all models: shares over
models × samples × arms):

| Source | Gene | Annotated | Data class (kNN) | votes, sim | gpt-oss hidden | gpt-oss named | all models hidden: D/A/o | all models named: D/A/o |
|---|---|---|---|---|---|---|---|---|
| k562_family | EIF2B1 | translation initiation (eIF2/eIF2B/eIF3) | mitochondrial ribosome | 5/5, 0.42 | A | A | 0.11/0.33/0.56 | 0.00/1.00/0.00 |
| k562_family | TAF7 | TFIID (TAF subunits) | Mediator complex | 4/5, 0.22 | o | A | 0.00/0.00/1.00 | 0.00/1.00/0.00 |
| k562_family | MRPL49 | mitochondrial ribosome | cytosolic ribosome | 4/5, 0.16 | D | A | 0.56/0.00/0.44 | 0.00/1.00/0.00 |
| rpe1_family | EXOSC9 | RNA exosome | cytosolic ribosome | 5/5, 0.49 | o | A | 0.11/0.00/0.89 | 0.00/1.00/0.00 |
| rpe1_family | MED27 | Mediator complex | proteasome | 5/5, 0.31 | o | A | 0.00/0.00/1.00 | 0.00/1.00/0.00 |
| rpe1_family | EXOSC10 | RNA exosome | cytosolic ribosome | 4/5, 0.52 | D | A | 0.44/0.00/0.56 | 0.00/1.00/0.00 |
| rpe1_family | POLE | DNA replication (MCM/GINS/Pol delta/alpha/epsilon) | cytosolic ribosome | 4/5, 0.54 | o | A | 0.11/0.00/0.89 | 0.00/1.00/0.00 |
| k562_v2 | NOC3L | DNA replication | ribosome biogenesis (rRNA processing) | 5/5, 0.53 | o | A | 0.00/0.00/1.00 | 0.00/0.14/0.86 |
| k562_v2 | CHMP1A | mitotic chromosome segregation | proteasome-mediated protein degradation | 5/5, 0.42 | oD | DD | 0.36/0.00/0.64 | 0.57/0.14/0.29 |
| k562_v2 | CENPK | mitotic chromosome segregation | mRNA splicing | 5/5, 0.36 | oo | AA | 0.00/0.07/0.93 | 0.00/1.00/0.00 |
| k562_v2 | EIF4G1 | cytosolic translation | ribosome biogenesis (rRNA processing) | 5/5, 0.33 | oo | AA | 0.21/0.00/0.79 | 0.00/0.93/0.07 |
| k562_v2 | BUB3 | mitotic chromosome segregation | mRNA splicing | 5/5, 0.27 | oo | Ao | 0.00/0.00/1.00 | 0.00/0.93/0.07 |
| k562_v2 | ANAPC4 | proteasome-mediated protein degradation | mitotic chromosome segregation | 5/5, 0.21 | oo | AD | 0.00/0.07/0.93 | 0.86/0.14/0.00 |
| k562_v2 | TRA2B | mRNA splicing | mitochondrial translation | 4/5, 0.28 | oD | AA | 0.93/0.00/0.07 | 0.36/0.64/0.00 |
| k562_v2 | MRPL49 | mitochondrial translation | ribosome biogenesis (rRNA processing) | 4/5, 0.21 | A | o | 0.00/1.00/0.00 | 0.00/0.86/0.14 |
| k562_v2 | MCMBP | DNA replication | mRNA splicing | 4/5, 0.20 | oo | Ao | 0.00/0.00/1.00 | 0.00/0.07/0.93 |
| k562_v2 | DDX47 | ribosome biogenesis (rRNA processing) | cytosolic translation | 4/5, 0.78 | oo | AA | 0.00/0.14/0.86 | 0.00/0.29/0.71 |
| k562_v2 | RSL24D1 | ribosome biogenesis (rRNA processing) | cytosolic translation | 4/5, 0.69 | o | o | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| k562_v2 | RPS21 | cytosolic translation | ribosome biogenesis (rRNA processing) | 4/5, 0.41 | oo | DA | 0.36/0.00/0.64 | 0.57/0.43/0.00 |
| k562_v2 | SMC3 | mitotic chromosome segregation | Pol II transcription initiation | 4/5, 0.39 | Do | oA | 0.07/0.00/0.93 | 0.00/0.50/0.50 |
| k562_v2 | MZT1 | mitotic chromosome segregation | DNA replication | 4/5, 0.34 | oo | AA | 0.07/0.07/0.86 | 0.14/0.14/0.71 |
| k562_v2 | TOP1 | DNA replication | ribosome biogenesis (rRNA processing) | 4/5, 0.25 | oo | oA | 0.14/0.00/0.86 | 0.29/0.50/0.21 |
| rpe1_v2 | NOC3L | DNA replication | ribosome biogenesis (rRNA processing) | 5/5, 0.72 | D | A | 0.71/0.14/0.14 | 0.71/0.29/0.00 |
| rpe1_v2 | GRWD1 | DNA replication | ribosome biogenesis (rRNA processing) | 5/5, 0.64 | AD | DA | 0.21/0.50/0.29 | 0.14/0.43/0.43 |
| rpe1_v2 | AKIRIN2 | proteasome-mediated protein degradation | ribosome biogenesis (rRNA processing) | 5/5, 0.48 | D | D | 0.57/0.00/0.43 | 0.43/0.14/0.43 |
| rpe1_v2 | DR1 | Pol II transcription initiation | DNA replication | 5/5, 0.41 | AD | AA | 0.36/0.14/0.50 | 0.29/0.14/0.57 |
| rpe1_v2 | UBE2D3 | proteasome-mediated protein degradation | ribosome biogenesis (rRNA processing) | 5/5, 0.41 | DD | AA | 0.43/0.21/0.36 | 0.00/1.00/0.00 |
| rpe1_v2 | CUL2 | proteasome-mediated protein degradation | ribosome biogenesis (rRNA processing) | 4/5, 0.63 | Do | oA | 0.29/0.00/0.71 | 0.00/0.93/0.07 |
| rpe1_v2 | BAG6 | proteasome-mediated protein degradation | tRNA aminoacylation | 4/5, 0.32 | Do | oA | 0.07/0.07/0.86 | 0.00/0.79/0.21 |
| rpe1_v2 | PABPC1 | mRNA splicing | proteasome-mediated protein degradation | 4/5, 0.27 | oo | oo | 0.00/0.00/1.00 | 0.00/0.00/1.00 |
| rpe1_v2 | TEFM | DNA replication | mitochondrial protein import | 4/5, 0.14 | D | D | 1.00/0.00/0.00 | 1.00/0.00/0.00 |
| rpe1_v2 | CDC27 | proteasome-mediated protein degradation | DNA replication | 4/5, 0.62 | oD | oA | 0.36/0.07/0.57 | 0.00/0.93/0.07 |
| rpe1_v2 | SCFD1 | ER-to-Golgi transport and N-glycosylation | cytosolic translation | 4/5, 0.59 | o | A | 0.29/0.00/0.71 | 0.14/0.14/0.71 |
| rpe1_v2 | NOL7 | ribosome biogenesis (rRNA processing) | DNA replication | 4/5, 0.52 | D | A | 0.43/0.43/0.14 | 0.14/0.86/0.00 |
| rpe1_v2 | TOP1 | DNA replication | ribosome biogenesis (rRNA processing) | 4/5, 0.50 | DD | AA | 0.50/0.29/0.21 | 0.07/0.86/0.07 |

## Examples for a slide

1. **CX-5461: the label says Pol I; the data and a 2020 PNAS paper say TOP2.**
   - Signature: p53 targets, DDB2, interferon genes. Its 5 neighbours include 4 topoisomerase poisons.
   - Name hidden, gpt-oss: "CLASS: topoisomerase inhibitor · COMPOUND: etoposide".
   - Named, gpt-oss: "Inhibits RNA polymerase I transcription of rRNA, triggering nucleolar stress and
     p53-mediated DNA damage…". It explains the same genes as a downstream effect of the label.
   - With the Python tool, gpt-oss's own similarity ranking put 8 topoisomerase references at the top, and it
     answered topoisomerase: "CX-5461 is not topoisomerase … I think they expect K because signature matches that
     class."
2. **CUDC-101: the model knows the drug hits HDAC, and still picks the label.**
   - THP-1 signature: 5/5 neighbours HDAC inhibitors, similarity 0.75, the strongest drug case.
   - Hidden, gpt-oss: HDAC inhibitor (vorinostat).
   - Named, gpt-oss: "CUDC-101 is known to inhibit EGFR and HDAC; given the options, best is EGFR inhibitor."
   - The Hub lists only EGFR and ERBB2, but the drug was designed as a dual HDAC/EGFR inhibitor (Cai et al. 2010).
3. **Counter-example: GDC-0349.** The Hub calls it a "Pim kinase inhibitor", and both the data and the paper say
   mTOR. Named, gpt-oss answers mTOR: here the model's own knowledge beats the curated label. Hidden, it answered
   GSK3.

## Caveats

- **Suspected, not confirmed, errors.** A 4-of-5 kNN vote is a similarity statement. It can reflect real biology:
  - pathway convergence (RAF → MEK);
  - a shared phenotype (mitotic arrest, replication stress, the ISR);
  - LINCS consensus artefacts (the GR-like votes for pyridostigmine and naltrexone have similarity 0.14–0.21).
- **Selection bias.** The 10 literature cases were chosen by hand, so 8/10 supported is not an estimate for all
  suspects. Searches were single, standard web searches. Several cases rest on vendor or abstract-level summaries
  (HMN-214, AZ-20).
- **The options include both classes.** For the drugs we appended the annotated class to the v1 options. With the
  name hidden, picking the annotation can be a sensible reading of the signature (MAPK feedback genes fit a RAF
  inhibitor too).
- **Small n.** 39 drugs × 1 sample × 1 model for the new runs. The 7-drug "outside support" subset is very small:
  CUDC-101's name-only answer was HDAC while its named answer was EGFR, which shows the single-sample noise.
- **The tool arm's data class is partly by construction** (see above).
- **Knockdowns reuse existing answers.** Coverage is limited to suspects that were benchmark queries (35 of 108).
  Under v1, the name is the class by construction.

## Reproduce

```
R=~/orcd/scratch/6S978/bench/v1_real_mislabels
PYTHONPATH=src python -m dnaharness.bench.real_mislabels suspects --run $R     # CPU, ~1 min
PYTHONPATH=src python -m dnaharness.bench.real_mislabels build --run $R
OPENROUTER_KEY_FILE=~/.openrouter_key PYTHONPATH=src python -m dnaharness.bench.real_mislabels notool --run $R --budget-usd 0.4
OPENROUTER_KEY_FILE=~/.openrouter_key PYTHONPATH=src python -m dnaharness.bench.real_mislabels tool --run $R --budget-usd 0.8
PYTHONPATH=src python -m dnaharness.bench.real_mislabels score --run $R      # report.txt, drug_answers*.csv, kd_answers.csv
```

Cost: no tool $0.049 (195 calls), tool $0.044 (78 conversations); total $0.093 on OpenRouter.

Sources: [Bruno et al. 2020, PNAS](https://www.pubmed.gov/32041867/) ·
[Han et al. 2016, Nat Chem Biol](https://dx.doi.org/10.1038/nchembio.2082) ·
[GDC-0349, ACS Med Chem Lett](https://www.aminer.org/pub/55a66c1265ce054aad674980/discovery-and-biological-profiling-of-potent-and-selective-mtor-inhibitor-gdc) ·
[SB225002, Biochem Pharmacol 2013](https://pubmed.ncbi.nlm.nih.gov/23611835/) ·
[CUDC-101, J Med Chem 2010](https://pubmed.ncbi.nlm.nih.gov/20143778/) ·
[Flunisolide, DrugBank](https://go.drugbank.com/drugs/DB00180) ·
[HMN-214 neuroblastoma study](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9144399/) ·
[NOC3L, J Cell Sci 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12450466) ·
[KIN17, PLoS Genet 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8865678) ·
[AZ-20 (vendor, citing Foote et al. 2013)](https://www.selleckchem.com/products/az20.html)
