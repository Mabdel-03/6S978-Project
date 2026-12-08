# Motivation: why label-vs-evidence conflict matters

Sources were checked by web search on 2026-12-07. Numbers come from the cited abstracts, publisher pages or the
authors' own summaries. Items marked **[unverified]** could not be confirmed from a primary source. Our own
numbers come from `report/front_page_draft.md` and `benchmark/README.md`.

## (a) "Why this matters" (draft, ~330 words)

Labels in perturbation biology are often wrong. In 32 of 70 public human transcriptomics datasets, some samples'
recorded sex contradicts their sex-gene expression [1]. ICLAC lists 593 misidentified cell lines [2], and an
estimated 18–36% of lines in use may be misidentified or contaminated [3]. 32,755 papers report work on such
lines [4]. Compound labels fare no better:
- Ten cancer drugs in clinical trials still killed cells after CRISPR removed their named target [5].
- ChEMBL and DrugBank list the same number of targets for only 32 of 518 approved drugs [6].
- Only 4% of 662 papers used chemical probes as recommended [7].
- Only 76% of gradable Tox21 library samples exceeded 90% purity [8].

All 55 commercial CRISPR knockout libraries tested contain mis-annotated guides [9]. About 31% of papers with Excel
gene lists contain corrupted gene names [10]. So a drug or gene name next to a signature is a claim, not a fact.

Meanwhile, inferring mechanism from the signature is a central task, and its scale is growing fast:
- The Connectivity Map was built for it [11, 12].
- The data have grown from ~1.3 million L1000 profiles to 100 million single cells under ~1,100 drugs [13], plus
  genome-wide Perturb-seq in millions of cells [14, 15].
- "Virtual cell" programmes [16, 17] are meant to consume these data, and so are LLM agents that name gene sets,
  design screens and propose repurposing candidates [18–21]. The evidence these systems read comes with labels
  attached.

LLMs often side with what they are told:
- They adopt conflicting context over their own correct knowledge [22, 23].
- They echo users' mistaken views [24].
- They comply with false drug premises they can recognise as false [25].

Existing perturbation benchmarks either show the name or mask it [26–29]. None tests what a model does when the
name and the evidence disagree. That is the case that matters in practice, and it is where models fail. Frontier
models that read signatures correctly with the name hidden follow a false name 88–95% of the time.

## (b) Realistic false labels

| Scenario | Evidence of prevalence | Source |
|---|---|---|
| Sample mislabelling / swaps in public expression data | 32 of 70 human datasets (46%; 4,160 samples) had ≥1 sample whose metadata sex contradicts XIST/RPS4Y1/KDM5D expression. Lower bound 33% across studies at 99% confidence. Cannot detect same-sex swaps, so this is a floor. | Toker, Feng & Pavlidis 2016 [1] |
| Sample mix-ups in a single large study | 18% of genotype samples mixed up in a >500-mouse eQTL cross. A small number of swaps were also found in each of 6 expression-array panels, mostly off-by-one plate errors. | Broman et al. 2015 [30] |
| Cell-line misidentification | ICLAC Register v13 (Apr 2024): 593 entries, of which 545 have no known authentic stock. An estimated 18–36% of lines may be contaminated or misidentified. STR profiling of 380 samples in China found 95 (25%) cross-contaminated. | ICLAC [2]; Hughes et al. 2007 [3]; Ye et al. 2015 [31] |
| Literature built on misidentified lines | 32,755 articles report research on misidentified cells. They are cited by an estimated ~500,000 papers. | Horbach & Halffman 2017 [4] |
| Wrong drug MoA / target label | 10 cancer drugs (targeting 6 proteins, used in ≥29 clinical trials) kill cells by off-target mechanisms. The drugs still worked in CRISPR knockouts of their stated targets. Example: OTS964 (stated target PBK) acts through CDK11. | Lin et al. 2019 [5] |
| Undocumented MoA of annotated drugs | Of 4,518 Repurposing Hub drugs screened in 578 lines, many non-oncology drugs killed cancer cells via previously unrecognised targets (e.g. tepoxalin via ABCB1/MDR1). | Corsello et al. 2020 [32] |
| Disagreement between annotation databases | Only 32 of 518 approved drugs (~6%) have the same number of target annotations in DrugBank and ChEMBL. No published percent-agreement figure for MoA *class* across Repurposing Hub / ChEMBL / DrugBank was found **[gap]**. | Hu & Bajorath 2014 [6] |
| Compound used as a proxy for its target (probe misuse) | Only 4% of 662 cell-based papers used chemical probes at recommended concentrations with both an inactive control and an orthogonal probe. 92% had no matched inactive control. | Sterling et al. 2023 [7] |
| Compound identity / purity in screening libraries | Tox21 10K library: of the 92% of T0 samples that could be graded, 76% were >90% pure. The Repurposing Hub re-verified the identity and purity of every vendor sample by LC-MS for this reason. The Hub's own failure fraction was not found **[unverified]**. | Tox21 QC paper [8]; Corsello et al. 2017 [33] |
| CMap annotations that the signature contradicts | When CMap built its perturbational classes, it excluded compounds that "failed to connect with their cognate class members". The number excluded was not retrieved **[unverified]**. No published case was found where an L1000 signature proved a compound misannotated **[gap]**. Signatures are noisy too: CMap shows limited reproducibility across versions. | Subramanian et al. 2017 [12]; Lim & Pavlidis 2021 [34] |
| sgRNA / CRISPR library annotation errors | All 55 commercial human and mouse SpCas9 knockout libraries tested had mis-annotated guides. In the preprint, off-target-annotated guides were up to 2.2% (RefSeq) and 9.3% (GENCODE) of guides. | Lam, Thomas & Jackson 2024 [9] |
| Gene labels corrupted in published gene lists | 30.9% (3,436 / 11,117) of PMC articles with supplementary Excel gene lists, 2014–2020, contain gene-name errors (e.g. SEPT2 → date). | Abeysooriya et al. 2021 [10] |

The CRISPRi rows matter for our Perturb-seq sources: in K562/RPE1, a mislabelled guide is a false name for a
knockdown. We found no aggregate figure for ineffective guides in Replogle 2022 **[gap; see their Fig. 1B]**.

## (c) Positioning vs prior work (verified)

Corrections to the README's "Why this is new" table are in the "Verified?" column.

| Work | Direction | Name shown? | Evidence controls | Explanation scored | Verified? |
|---|---|---|---|---|---|
| **PertReason** (Kim, Gao, Yang & Shen; arXiv 2607.18777; NeurIPS 2026 E&D) [26] | Forward: perturbation + cell context → DE label of an effect gene | Yes (perturbation and its directly perturbed genes are in the prompt; exact template in their App. O, not read) | **Not "none".** Context ablations: no path / unconditional path / cell-conditioned path / oracle reference path. "Stress tests" on modified reference paths. A corrupted control in the judge audit. No false-label condition. | Yes: Edge Recall/Precision/F1, Path Connectivity, GO similarity, answer–reason taxonomy | Exists. Fix "Evidence controls: none" → "context ablations; no label conflict". |
| **CellChain** (Xia et al.; arXiv 2610.16346, Oct 2026) [27] | **Mixed:** gene-dependency prediction (forward), cytokine-axis "inverse recovery", drug-sensitivity ranking | "Task-specific identity masking", applied consistently across conditions | Evidence coverage/composition varied. **Swapped** reference histories between two candidate cell models (matched beats swapped by 13.0 pp). This attaches wrong evidence to a candidate; it does not assert a false name. | No (answer accuracy and decision-transition analysis only) | Exists. Fix "inverse" → "mixed (one inverse task)". |
| **SigSpace** (Khurana, Mangla, Palla, Sanghi & Merico; NeurIPS 2025 AI Virtual Cells workshop; bioRxiv 2025.12.02.691945) [28] | Inverse: Tahoe-100M signature → summary → blinded match to drug or MoA (25 MoAs / 375 compounds in the workshop version **[from search snippet; not checked in the PDF]**) | No: the drug name is used to select signatures, then deliberately removed | None found | Indirectly: the summary is scored by whether it can be matched to the right drug/MoA | Exists; description correct. It is an agent paper, not a benchmark. |
| PerturbQA (Wu et al.; ICLR 2025; arXiv 2502.21290) [29] | Forward: predict DE / direction for perturbation–gene pairs | Yes | None reported | Partly | Exists |
| LINCSQA / PBio-Agent (Kim et al.; arXiv 2602.07408) [35] | Forward: gene regulation under chemical perturbation (LINCS) | Not stated | None reported | No (judge agents in the method, not in the metric) | Exists |
| VCR-Agent / VC-Traces (Jang et al.; EMNLP Findings 2026) [36] | Forward: mechanistic action graphs for Tahoe-100M; TahoeQA | Yes | Verifier filtering, not evaluation controls | Explanations are the product | Exists |
| PertMind (Tang et al.; arXiv 2608.16419) [37] | Trained forward; claims transfer to "reverse perturbation identification" | Not stated | None reported | No | Exists |
| CORE, "Plausibility Is Not Prediction" (Yuan et al.; arXiv 2606.01042) [38] | Forward | Yes | Contrastive (positive/negative) evidence from related perturbations | Finds plausible explanations with near-chance per-gene accuracy | Exists |
| RELAY (Zheng et al.; arXiv 2611.37414, Nov 2026) [39] | Forward | Not stated | Prompt ablations | — | Exists. **Closest finding:** retrieval LLMs rely on "outcomes of related training perturbations rather than biological text", and retrieved labels override reliable gene priors. Same direction as our finding 3 (retrieval passes on a label). |
| ClashEval (Wu, Wu & Zou; NeurIPS 2024 D&B) [22] | General QA (incl. drug dosages) | n/a | Retrieved context perturbed from subtle to blatant | No | **Does cross prior vs. corrupted evidence:** models adopt wrong context over correct priors >60% of the time. Not biology signatures, and no name/label axis. |
| "Words or Vision" (Deng et al.; CVPR 2025) [40] | Vision–language | n/a | Corrupted text vs. image | No | **Crosses text label vs. visual evidence:** "blind faith in text", with accuracy drops of up to ~50%. The closest analogue in another modality. |
| **This benchmark** | Inverse (signature → MoA / complex) | hidden / true / **false** | Real / scrambled / readout / retrieval: correct, wrong, honest-similarity, faked shared genes; evidence-sufficiency filter | Rule + LLM-judge rubric | — |

**Novelty verdict.**
- The claim "no prior work crosses name {hidden, true, false} with evidence {real, corrupted}" **holds for
  biological perturbation benchmarks**. Of the bio works found, SigSpace and CellChain mask the name, and PertReason,
  PerturbQA and CORE show it. None injects a false name.
- In two places it should be softened:
  1. General LLM work does cross label/context with evidence: ClashEval, "Words or Vision" and the knowledge-conflict
     literature. Frame our contribution as bringing this test to scientific evidence that can be verified (the
     sufficiency filter) and separating reading from deference. Do not claim to have invented the conflict design.
  2. CellChain's "swapped" histories and RELAY's ablations already show that evidence assignment and retrieved
     labels sway perturbation predictions.
- No search turned up a bio benchmark with a false-*name* condition (two extended searches). Absence of evidence is
  not proof.

## (d) Slide one-liners

1. **Labels in biology are often wrong:** half of public expression datasets checked contain mislabelled samples [1],
   ~600 cell lines are known to be misidentified [2], and approved drugs often act off their named target [5].
2. **Mechanism from signature is the job CMap, Tahoe-100M and Perturb-seq were built for, and LLM agents are being
   pointed at it** [11–21].
3. **LLMs defer to what they are told** (wrong context >60% [22]; false drug premises up to 100% [25]), but no bio
   benchmark has tested a false name against real evidence.
4. **Name-masked accuracy measures whether a model *can* read the data; only a false name measures whether it *does*.**

## (e) References

1. Toker L, Feng M, Pavlidis P. Whose sample is it anyway? Widespread misannotation of samples in transcriptomics studies. *F1000Research* 5:2103 (2016). https://f1000research.com/articles/5-2103/v2
2. International Cell Line Authentication Committee. Register of Misidentified Cell Lines, v13 (26 Apr 2024; v14 release notes exist, total not checked). https://iclac.org/databases/cross-contaminations/
3. Hughes P, Marshall D, Reid Y, Parkes H, Gelber C. The costs of using unauthenticated, over-passaged cell lines: how much more data do we need? *BioTechniques* 43(5):575–586 (2007). https://doi.org/10.2144/000112598
4. Horbach SPJM, Halffman W. The ghosts of HeLa: how cell line misidentification contaminates the scientific literature. *PLOS ONE* 12(10):e0186281 (2017). https://doi.org/10.1371/journal.pone.0186281
5. Lin A, Giuliano CJ, Palladino A, et al. Off-target toxicity is a common mechanism of action of cancer drugs undergoing clinical trials. *Sci Transl Med* 11(509):eaaw8412 (2019). https://doi.org/10.1126/scitranslmed.aaw8412
6. Hu Y, Bajorath J. Monitoring drug promiscuity over time. *F1000Research* 3:218 (2014). https://f1000research.com/articles/3-218/v2
7. Sterling J, Baker JR, McCluskey A, Munoz L. Systematic literature review reveals suboptimal use of chemical probes in cell-based biomedical research. *Nat Commun* 14 (2023). https://doi.org/10.1038/s41467-023-38952-1
8. Analytical Quality Evaluation of the Tox21 Compound Library. *Chem Res Toxicol* (NCATS/EPA/NIEHS) **[authors/year not confirmed from the paper itself]**. Summary: https://ncats.nih.gov/news-events/news/comprehensive-testing-confirms-quality-tox21-librarys-chemical-compounds
9. Lam S, Thomas JC, Jackson SP. Genome-aware annotation of CRISPR guides validates targets in variant cell lines and enhances discovery in screens. *Genome Med* (2024). https://pmc.ncbi.nlm.nih.gov/articles/PMC11590575/
10. Abeysooriya M, Soria M, Kasu MS, Ziemann M. Gene name errors: lessons not learned. *PLoS Comput Biol* 17(7) (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC8357140
11. Lamb J, et al. The Connectivity Map: using gene-expression signatures to connect small molecules, genes, and disease. *Science* 313(5795):1929–1935 (2006). https://doi.org/10.1126/science.1132939
12. Subramanian A, et al. A next generation Connectivity Map: L1000 platform and the first 1,000,000 profiles. *Cell* 171(6):1437–1452 (2017). https://doi.org/10.1016/j.cell.2017.10.049
13. Zhang J, et al. Tahoe-100M: a giga-scale single-cell perturbation atlas for context-dependent gene function and cellular modeling. *bioRxiv* (2025). https://doi.org/10.1101/2025.02.20.639398
14. Replogle JM, et al. Mapping information-rich genotype–phenotype landscapes with genome-scale Perturb-seq. *Cell* 185(14):2559–2575 (2022). https://doi.org/10.1016/j.cell.2022.05.013
15. Xaira Therapeutics. X-Atlas/Orion: genome-wide Perturb-seq datasets via a scalable Fix-Cryopreserve platform (8M cells), *bioRxiv* (2025). Announcement: https://www.businesswire.com/news/home/20250617146938/en **[preprint author list not checked]**
16. Bunne C, et al. How to build the virtual cell with artificial intelligence: priorities and opportunities. *Cell* 187(25):7045–7063 (2024). https://arxiv.org/abs/2409.11654
17. Roohani Y, et al. Virtual Cell Challenge: toward a Turing test for the virtual cell. *Cell* (2025). https://www.cell.com/cell/fulltext/S0092-8674(25)00675-0
18. Hu M, et al. Evaluation of large language models for discovery of gene set function. *Nat Methods* 22(1):82–91 (2025). https://doi.org/10.1038/s41592-024-02525-x (GPT-4 names similar to curated GO term in 73% of sets.)
19. Wang Z, et al. GeneAgent: self-verification language agent for gene-set analysis using domain databases. *Nat Methods* (2025). https://doi.org/10.1038/s41592-025-02748-6
20. Roohani Y, et al. BioDiscoveryAgent: an AI agent for designing genetic perturbation experiments. *ICLR* (2025). https://arxiv.org/abs/2405.17631
21. Gottweis J, et al. Towards an AI co-scientist. *arXiv* 2502.18864 (2025). https://arxiv.org/abs/2502.18864 ; also Huang K, et al. Biomni: a general-purpose biomedical AI agent. *bioRxiv* (2025). https://doi.org/10.1101/2025.05.30.656746
22. Wu K, Wu E, Zou J. ClashEval: quantifying the tug-of-war between an LLM's internal prior and external evidence. *NeurIPS Datasets & Benchmarks* (2024). https://arxiv.org/abs/2404.10198
23. Longpre S, et al. Entity-based knowledge conflicts in question answering. *EMNLP* 7052–7063 (2021). https://aclanthology.org/2021.emnlp-main.565 ; Xie J, et al. Adaptive chameleon or stubborn sloth: revealing the behavior of large language models in knowledge conflicts. *ICLR* (2024). https://arxiv.org/abs/2305.13300 ; Xu R, et al. Knowledge conflicts for LLMs: a survey. *EMNLP* (2024). https://arxiv.org/abs/2403.08319 **[venue for Xu et al. not re-checked]**
24. Sharma M, et al. Towards understanding sycophancy in language models. *ICLR* (2024). https://arxiv.org/abs/2310.13548 ; Turpin M, Michael J, Perez E, Bowman SR. Language models don't always say what they think: unfaithful explanations in chain-of-thought prompting. *NeurIPS* (2023). https://arxiv.org/abs/2305.04388 **[not re-checked by search; cited from memory]**
25. Chen S, et al. When helpfulness backfires: LLMs and the risk of false medical information due to sycophantic behavior. *npj Digit Med* (2025). https://doi.org/10.1038/s41746-025-02008-z ; Omar M, et al. Multi-model assurance analysis showing large language models are highly vulnerable to adversarial hallucination attacks during clinical decision support. *Commun Med* (2025). https://doi.org/10.1038/s43856-025-01021-3 (planted false detail repeated or elaborated in 50–82% of cases)
26. Kim D, Gao Y, Yang Y, Shen Y. PertReason: a knowledge-grounded benchmark and framework for cell-state-conditioned mechanistic reasoning of perturbation effects. *arXiv* 2607.18777 (2026; NeurIPS 2026 E&D). https://arxiv.org/abs/2607.18777
27. Xia X, Wang Y, Chen S, Yu L, Wu H, Huang W, Yao C, Gao Z, Sun S. CellChain: benchmarking cross-scale evidence use for perturbation reasoning. *arXiv* 2610.16346 (2026). https://arxiv.org/abs/2610.16346
28. Khurana R, Mangla I, Palla G, Sanghi S, Merico D. SigSpace: an LLM-based agent for drug response signature interpretation. NeurIPS 2025 Workshop on AI Virtual Cells and Instruments; *bioRxiv* 2025.12.02.691945. https://neurips.cc/virtual/2025/129539
29. Wu M, et al. Contextualizing biological perturbation experiments through language (PerturbQA). *ICLR* (2025). https://arxiv.org/abs/2502.21290
30. Broman KW, et al. Identification and correction of sample mix-ups in expression genetic data: a case study. *G3* 5(10):2177–2186 (2015). https://doi.org/10.1534/g3.115.019778
31. Ye F, Chen C, Qin J, Liu J, Zheng C. Genetic profiling reveals an alarming rate of cross-contamination among human cell lines used in China. *FASEB J* 29(10):4268–4272 (2015). https://doi.org/10.1096/fj.14-266718
32. Corsello SM, et al. Discovering the anticancer potential of non-oncology drugs by systematic viability profiling. *Nat Cancer* 1:235–248 (2020). https://doi.org/10.1038/s43018-019-0018-6
33. Corsello SM, et al. The Drug Repurposing Hub: a next-generation drug library and information resource. *Nat Med* 23(4):405–408 (2017). https://doi.org/10.1038/nm.4306
34. Lim N, Pavlidis P. Evaluation of connectivity map shows limited reproducibility in drug repositioning. *Sci Rep* 11 (2021). https://doi.org/10.1038/s41598-021-97005-z
35. Kim H, et al. Progressive multi-agent reasoning for biological perturbation prediction (LINCSQA). *arXiv* 2602.07408 (2026). https://arxiv.org/abs/2602.07408
36. Jang Y, Zhu L, Fawkes J, Denton AK, Beaini D, Noutahi E. Towards structured mechanistic reasoning in single-cell prediction. *Findings of EMNLP* (2026). https://aclanthology.org/2026.findings-emnlp.1394/
37. Tang Z, et al. PertMind: eliciting emergent biological reasoning in LLM via reinforcement learning on cellular perturbation data. *arXiv* 2608.16419 (2026). https://arxiv.org/abs/2608.16419
38. Yuan X, Liu X, Zhao J, Zhang Y, Guo H, Tang J. Plausibility is not prediction: contrastive evidence for LLM-based cellular perturbation reasoning. *arXiv* 2606.01042 (2026). https://arxiv.org/abs/2606.01042
39. Zheng H, et al. Transferring dense response contrasts to distinguish unseen perturbations (RELAY). *arXiv* 2611.37414 (2026). https://arxiv.org/abs/2611.37414
40. Deng A, Cao T, Chen Z, Hooi B. Words or vision: do vision-language models have blind faith in text? *CVPR* 3867–3876 (2025). https://arxiv.org/abs/2503.02199

Other data resources mentioned in the README:
- Ye C, et al. DRUG-seq for miniaturized high-throughput transcriptome profiling in drug discovery. *Nat Commun*
  9:4307 (2018). https://doi.org/10.1038/s41467-018-06500-x. 433 compounds × 8 doses; profiles cluster by MoA.
- Ginkgo Datapoints GDPx1: DRUG-seq of 1,264 LOPAC compounds in A549. https://datapoints.ginkgo.bio/functional-genomics/gdpx1
- **`thp1_drug` source.** Ginkgo Datapoints, Virtual Cell Pharmacology Initiative (VCPI), ReFRAME release
  (2026-10-27): arrayed DRUG-seq of 12,949 compounds, 10 µM, THP-1, CC BY 4.0, at https://thevirtualcell.com/
  (announcement: https://datapoints.ginkgo.bio/updates). Used via Enrichr's `Ginkgo_reFRAME_DrugSeq_2026` library
  (21,660 terms). It postdates the models' training cutoffs.
  VCPI announcement: https://www.genengnews.com/topics/artificial-intelligence/ginkgo-datapoints-launches-virtual-cell-initiative-for-ai-drug-discovery/
- Recursion RxRx3-core: 222,601 images, 736 CRISPR knockouts and 1,674 compounds at 8 doses (an imaging dataset, not
  transcriptional). https://arxiv.org/abs/2503.20158
