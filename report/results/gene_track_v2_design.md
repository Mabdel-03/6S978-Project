# Gene-knockdown track v2: design and feasibility (stage 1)

Status 2026-12-08. Stage 1 only: no model runs and no API spend. Code: `src/dnaharness/bench/kd_v2_design.py`.
Outputs: `$S/bench/v2_kd/design/{full,enrichr}/` (`$S` = `~/orcd/scratch/6S978`). Pre-registration:
`benchmark/validity_expected_pathways_kd_v2.yaml`, commit **`3329866`**, pushed before any v2 enrichment was computed.

## Summary

1. **Functional classes work, and masking costs nothing.** The v2 classes are GO functional modules that cut across
   symbol families. Every gene of every candidate module is masked out of the shown lists, which removes 30–35% of
   the shown genes. The label-free kNN still recovers 10 classes in K562 and 9 in RPE1 (kNN 0.83 / 0.79; chance
   0.10 / 0.11). On the same class set, masked kNN is equal to or better than unmasked (K562 0.807 → 0.830, RPE1
   0.766 → 0.791). So the v1 worry that the evidence was "family names in the list" does not hold for the class
   signal. The signal sits in downstream programmes.
2. **Use the Replogle 2022 pseudobulk z-scores, not the Enrichr lists.** With masking, the Enrichr K562 lists are
   too short (median 28 genes): only 4 K562 classes pass (96 perturbations). The public pseudobulk files are small
   (80–100 MB). Ranking by z-score gives full 50-gene lists after masking, and 10 K562 classes pass.
3. **Prefix leakage drops but does not vanish.** The best leave-one-out symbol rule gets 1.00 on v1. On the v2
   pools it gets 0.65 (K562) and 0.60 (RPE1), against a majority-class rate of 0.23 / 0.25. Families nest inside
   modules, so leakage is high for mitochondrial translation (0.98), cytosolic translation (0.86–0.89) and Pol II
   initiation (0.83), and low for ribosome biogenesis (0.37–0.41), ER-to-Golgi (0.41), nuclear transport (0.48)
   and tRNA synthetases (0.14 by prefix, but 0.86 by the *ARS suffix). About a third of the pool (114 K562 + 115
   RPE1 kNN-correct genes) defeats every symbol rule, so for these genes knowing the name means knowing the biology.
4. **The residual in-signature name shortcut is gone.** A rule that counts class-specific symbol stems in the
   masked lists scores 0.14. That is at chance and below the v1 family-count rule (0.37).
5. **Biology survives masking (pre-registered).** 6/16 primary pathway expectations are confirmed, against 2/12 in
   v1: 5/9 in RPE1 and 1/7 in K562. 23/55 measurable marker genes are supported. The specific readouts are:
   - ISR (TRIB3, PSAT1, MTHFD2, SESN2) for mitochondrial translation, mitochondrial import and tRNA synthetases;
   - ER stress (PDIA4, MANF, CRELD2, XBP1) for ER-to-Golgi and N-glycosylation;
   - heat shock (HSPH1, BAG3) for the RPE1 proteasome.

   On top of these, a generic proliferation axis dominates: MYC targets down in K562; E2F/G2-M down and p53 up in
   RPE1.
6. **A labelled "uninformative current symbol" subset is too small.** Only about 7 items qualify (3 annotated, 4
   literature-supported). Labelling more uncharacterised genes would need the kNN vote, which is circular. Two
   workable substitutes:
   - **renamed-placeholder** genes: 75 pool genes whose earlier HGNC symbol was a placeholder (C20orf14 → PRPF6,
     CCDC84 → CENATAC, C1orf131 → FSAF1, C11orf10 → TMEM258). Their labels come from GO, so they are not circular.
     56 are kNN-correct. Shown under the old symbol, the name is uninformative while the gene is unchanged.
   - an **unlabelled** deference probe on uncharacterised genes with confident votes.

**Recommended:** build v2 from pseudobulk z-scores (K562 essential + RPE1), with the 10 + 9 masked classes below,
the five name conditions in §7, and the renamed-placeholder subset as the realistic uninformative-name case.

## 1. Data

| Input | Source / URL | Size | Checksum |
|---|---|---|---|
| K562 essential pseudobulk z | figshare+ 10.25452/figshare.plus.20029387.v1, `K562_essential_normalized_bulk_01.h5ad` (https://ndownloader.figshare.com/files/35780870) | 80 MB, 2,285 perturbations × 8,563 genes | md5 30496767… (matches figshare); sha256 c1ca6456c9c9f1aa… |
| RPE1 pseudobulk z | same article, `rpe1_normalized_bulk_01.h5ad` (…/files/35775512) | 95 MB, 2,679 × 8,749 | md5 6f1e7d6a… (matches); sha256 a3c5bfd0f15d6393… |
| K562 genome-wide pseudobulk z | same article, `K562_gwps_normalized_bulk_01.h5ad` (…/files/35773217) | 372 MB | md5 a3dfaa94… (matches); sha256 37e48c474d8b5dea… |
| GO BP 2023 | https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023 | 5,406 terms | sha256 4be7e1b5ed62ab3a8a4837743fa8c9520fc572c5d28dcad8478ed136189908b9 |
| GO CC 2023 | same, `libraryName=GO_Cellular_Component_2023` | 473 terms | sha256 fe107911f2e69daba2272687a250328c5ffb08b944464ee29bcb158b75d84344 |
| HGNC complete set | https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt (fetched 2026-12-08) | 17 MB | sha256 e6f1e245ac6bf195bb71f5b7f0f19f0eff29aebb566efa93a75caae8d0d90526 |

- **Locations.** The h5ad files are in `$S/pilot_perturb/replogle2022/`; the rest are in `$DATA`.
- **Licence.** The figshare article is CC BY 4.0.
- **Other files in the article** (not downloaded):
  - single-cell matrices: K562 essential 10.7 GB, RPE1 8.7 GB, K562 genome-wide 65.8 GB;
  - raw pseudobulk: 0.08 / 0.10 / 0.37 GB.
- **GO 2025 was downloaded and rejected.** The Enrichr GO 2025 libraries were fetched first (BP sha256
  0fc02458765cfce6…, CC bd066ee0594b70c2…; still in `$DATA`). They omit MCM2, RPL17, RPL10, ATR and SNRPD1 from
  every term, so we use the 2023 libraries.
- **h5py.** The main environment has no h5py. It was installed with `uv pip install --target $S/pylib_h5 h5py`,
  and the module adds that directory to `sys.path` only if the import fails.

Processing:

- **Symbols.** Every symbol (knockdown target, shown gene, GO member) is mapped to the current HGNC symbol. The
  mapping order is: Ensembl ID (pseudobulk files), approved symbol, case-insensitive match, unique previous symbol,
  unique alias. Without this, the old Enrichr symbols (HARS, SARS, C1ORF131) miss GO, and the tRNA-synthetase
  class does not exist.
- **Full-data signature.**
  - Eligibility: Replogle's energy-test p < 0.05 and at least 50 Anderson–Darling DE genes. For a target with
    several guide entries, the entry with most DE genes is used. K562 has 1,133 eligible targets and RPE1 1,825.
  - Lists: up = genes with z > 0 ranked by z; down = genes with z < 0 ranked by −z. The target and masked genes are
    removed first, then the top 50 are kept.
  - Similarity and kNN are as in v1 (signed top-50 sets, cosine, k = 3).
- **K562 genome-wide screen.** It is noisier (fewer cells per perturbation): only 6/17 classes pass. We keep the
  essential screen for K562.

## 2. Functional classes

Twenty-one candidate modules were fixed a priori as unions of GO terms (`MODULES` in the code, listed by GO ID):

- cytosolic translation, ribosome biogenesis;
- mRNA splicing, mRNA 3′-end processing, snRNA processing (Integrator);
- mitochondrial translation, OXPHOS (respiratory chain), mitochondrial protein import;
- DNA replication, mitotic chromosome segregation;
- tRNA aminoacylation;
- proteasome-mediated degradation;
- Pol II transcription initiation, Pol I/III transcription;
- RNA exosome, nucleocytoplasmic transport;
- chaperone folding, ER-to-Golgi transport and N-glycosylation;
- cholesterol, heme and Fe-S biosynthesis.

Labelling:

- A knocked-down gene gets a module only if it belongs to exactly one module's gene set.
- Genes in two or more sets (83 in K562, 93 in RPE1, mostly RPS/RPL genes that are also rRNA-processing genes) are
  dropped from the pool but still masked.
- The filter is v1's, unchanged: ≥ 6 members, leave-one-out kNN recall ≥ 0.6, all failing classes dropped at once,
  repeated until stable.

**Passing classes (full data, masked).** The two leakage columns are the best symbol rule (prefix2, chosen on the
whole pool) and the maximum over the prefix-2…5, alphabetic-stem and stem-suffix-3 rules. "Stems" is the number of
distinct alphabetic stems in the class, and "top stem" the share of the class held by its largest one.

| Cell | Class | n | kNN recall (masked) | LOO kNN unmasked → masked | Prefix leak (best / max) | Stems (top stem) |
|---|---|---|---|---|---|---|
| K562 | Pol II transcription initiation (MED/TAF/GTF2/POLR2/TBP/CDK9) | 41 | 0.95 | 0.95 → 0.95 | 0.83 / 0.90 | 8 (0.51) |
| K562 | mitochondrial translation | 42 | 0.95 | 0.95 → 0.95 | 0.98 / 0.98 | 3 (0.64) |
| K562 | ribosome biogenesis (rRNA processing) | 76 | 0.91 | 0.91 → 0.91 | 0.41 / 0.41 | 52 (0.11) |
| K562 | mitochondrial protein import | 7 | 0.86 | 0.71 → 0.86 | 0.00 / 0.29 | 6 (0.29) |
| K562 | DNA replication | 41 | 0.85 | 0.88 → 0.85 | 0.56 / 0.68 | 23 (0.12) |
| K562 | mRNA splicing | 108 | 0.82 | 0.81 → 0.82 | 0.62 / 0.62 | 68 (0.06) |
| K562 | nucleocytoplasmic transport (nuclear pore) | 33 | 0.76 | 0.70 → 0.76 | 0.48 / 0.48 | 21 (0.21) |
| K562 | proteasome-mediated degradation (PSM/APC-C/SCF/VCP) | 42 | 0.76 | 0.74 → 0.76 | 0.76 / 0.76 | 15 (0.21) |
| K562 | cytosolic translation (RPL/RPS/EIF/EEF) | 61 | 0.72 | 0.69 → 0.72 | 0.89 / 0.89 | 12 (0.43) |
| K562 | mitotic chromosome segregation | 25 | 0.64 | 0.48 → 0.64 | 0.52 / 0.52 | 18 (0.16) |
| RPE1 | Pol II transcription initiation | 48 | 0.92 | 0.90 → 0.92 | 0.83 / 0.90 | 9 (0.46) |
| RPE1 | cytosolic translation | 66 | 0.83 | 0.76 → 0.83 | 0.86 / 0.86 | 14 (0.41) |
| RPE1 | ribosome biogenesis | 91 | 0.82 | 0.79 → 0.82 | 0.37 / 0.46 | 60 (0.09) |
| RPE1 | mRNA splicing | 128 | 0.81 | 0.78 → 0.81 | 0.59 / 0.63 | 75 (0.06) |
| RPE1 | tRNA aminoacylation (*ARS1, *ARS2) | 21 | 0.81 | 0.86 → 0.81 | 0.14 / 0.86 (suffix) | 21 (0.05) |
| RPE1 | DNA replication | 54 | 0.74 | 0.74 → 0.74 | 0.69 / 0.69 | 29 (0.13) |
| RPE1 | ER-to-Golgi transport and N-glycosylation | 34 | 0.74 | 0.71 → 0.74 | 0.41 / 0.44 | 27 (0.18) |
| RPE1 | mitochondrial protein import | 7 | 0.71 | 0.86 → 0.71 | 0.57 / 0.57 | 5 (0.29) |
| RPE1 | proteasome-mediated degradation | 68 | 0.65 | 0.63 → 0.65 | 0.65 / 0.65 | 32 (0.15) |

**Failing classes.**

- K562 (fail unmasked too unless noted): ER-to-Golgi (passes unmasked at 0.64 and fails masked), Pol I/III, mRNA
  3′-end, OXPHOS, tRNA aminoacylation.
- RPE1: Pol I/III, Fe-S, mRNA 3′-end, mitochondrial translation (11 members), mitotic segregation, nuclear transport,
  OXPHOS, Integrator.
- RNA exosome and chaperonin have no exclusive members: EXOSC and CCT genes also sit in rRNA-processing or folding
  terms.

**Cell lines.** Seven classes are shared by the two cells (DNA replication, Pol II initiation, cytosolic
translation, splicing, mitochondrial import, proteasome, ribosome biogenesis), which is enough for a cross-cell
condition. Up to 15 queries per class gives 142 K562 and 127 RPE1 queries (v1: 94 + 100).

**Label caveats.**

- GO terms are broad. "DNA replication" includes TEFM and SSBP1 (mitochondrial DNA), CDK1 and CHEK1.
- "Proteasome-mediated degradation" is the whole ubiquitin–proteasome system (APC/C, SCF, VCP).
- tRNA aminoacylation includes 4 mitochondrial synthetases. Moving GO:0070127 into mitochondrial translation would
  clean this up; this is a choice for stage 2.

## 3. Enrichr lists, for comparison (`design/enrichr/`)

| | K562 | RPE1 |
|---|---|---|
| Unmasked: classes pass / candidates, kNN (n) | 4/12, 0.914 (152) | 8/11, 0.817 (355) |
| Masked | 4/10, 0.958 (96) | 8/10, 0.818 (329) |
| Same set, unmasked → masked | 0.958 → 0.958 | 0.824 → 0.818 |
| Fraction of shown genes masked | 0.40 | 0.31 |
| Best prefix rule (masked pool) | 0.57 | 0.65 |
| In-signature stem rule, unmasked → masked | 0.42 → 0.26 | 0.17 → 0.10 |

Masking does not hurt separability here either. It does shrink the short K562 lists below 10 genes: cytosolic
translation keeps only 22 of 45 members, and mitochondrial translation 5 of 16. That is why the pseudobulk source
is needed.

## 4. Masking

- **The mask.** It is the union of all 21 candidate gene sets: 1,856 genes. It removes 35% (K562) and 30% (RPE1)
  of the genes in the unmasked full-data top-50 lists.
- **kNN is unchanged or better.**
  - Unmasked vs masked: K562 9/15 → 10/15 classes, RPE1 9/17 → 9/17.
  - Same genes and classes: K562 0.807 → 0.830, RPE1 0.766 → 0.791.
  - Two classes gain from masking: K562 mitotic segregation and mitochondrial import. Module genes in the list
    were partly shared noise.
- **Residual name leakage.** A rule voting for the class whose member stems (≥ 3 letters, unique to one class) occur
  most often in the masked list gets 0.14 in both cells, at chance (0.10 / 0.11). An own-class stem still appears
  in 54–58% of lists, through unannotated paralogues, but it does not single out the class.
- **Cost of masking: canonical readouts become untestable.** Broad terms remove DDIT3 and MDM2 (GO:0043161), HSPA1A/B
  and DNAJB1 (chaperone refolding), HSPA5, HERPUD1 and SEL1L (ERAD), and CCNB1, CDC20 and PLK1 (mitosis). Hallmark
  sets lose part of their genes (K562 universe):
  - UPR 97 → 57;
  - OXPHOS 193 → 103;
  - MYC targets V1 198 → 83;
  - E2F 191 → 112;
  - G2-M 185 → 107.

  The models must read the remaining downstream genes.

## 5. What remains in the masked lists (pre-registered Hallmark test, `design/full/hallmark_*.csv`)

The test is fixed in the YAML (commit `3329866`) and has the same form as v1 V3 (rank ≤ 5 of 50 and Mann–Whitney
p < 0.05 against the other classes). The universe is measured genes minus the mask.

| Cell | Primary confirmed | Confirmed | Partial | Not confirmed |
|---|---|---|---|---|
| RPE1 | **5/9** | cytosolic translation → p53 ↑ (rank 1); mRNA splicing → p53 ↑ (1); DNA replication → p53 ↑ (1); ER-to-Golgi → UPR ↑ (2); tRNA aminoacylation → UPR ↑ (2; mTORC1 ↑ rank 4 also confirmed) | Pol II init → p53 ↑ (rank 3, not specific); ribosome biogenesis → p53 ↑ (rank 3, not specific); mitochondrial import → UPR ↑ (rank 4, p = 0.10) | proteasome → UPR ↑ |
| K562 | **1/7** (3 null, exploratory) | mitochondrial import → UPR ↑ (rank 2) | mitochondrial translation → OXPHOS ↓ (rank 3, not specific; its secondaries UPR ↑ rank 1 and mTORC1 ↑ rank 2 confirmed); Pol II init → NF-kB ↓ (secondary MYC targets ↓ rank 1 confirmed); cytosolic translation → heme ↓; proteasome → UPR ↑ | DNA replication → E2F ↑ (E2F goes down); mitotic segregation → G2-M ↑ (goes down) |

- **Total.** 6/16 primaries confirmed, against 2/12 for v1 knockdowns. The p < 0.05 specificity is against the
  other classes. Chance for rank ≤ 5 alone is 0.10.
- **Marker genes.** 23/55 measurable genes are supported (15 more are not measured in the pseudobulk gene set, e.g.
  ASNS, CHAC1, FOS).
  - ISR genes TRIB3, PSAT1, MTHFD2 and SESN2 in 26–100% of members for mitochondrial translation, mitochondrial
    import and tRNA synthetases, against 3–19% elsewhere.
  - ER-stress genes PDIA4, MANF, CRELD2 and XBP1 for ER-to-Golgi (12–29% against ≤ 1.4%).
  - HSPH1 and BAG3 for the RPE1 proteasome (27% / 18% against 0.4%).
  - TP53I3 and PHLDA3 for RPE1 cytosolic translation.
- **The generic axis is still large.** K562: MYC targets V1 down is the top programme in 9/10 classes. RPE1: E2F,
  G2-M and MYC down with p53 up in nearly every class, which is the p53-WT growth-arrest response. The classes are
  separated by the specific stress programmes above, plus whatever kNN uses that Hallmark does not capture.

Top programmes per class (masked, mean signed −log10 p, top 4):

| Cell | Class | Top programmes |
|---|---|---|
| K562 | DNA replication | MYC V1 −14.7; mTORC1 −3.7; heme +3.5; MYC V2 −2.9 |
| K562 | Pol II initiation | MYC V1 −12.3; MYC V2 −3.6; mTORC1 −3.2; OXPHOS −2.1 |
| K562 | cytosolic translation | MYC V1 −4.6; E2F −2.4; mTORC1 −2.1; IFN-γ +1.9 |
| K562 | mRNA splicing | MYC V1 −5.9; mTORC1 −1.9; E2F −1.9; TNF-α/NF-kB +1.8 |
| K562 | mitochondrial import | MYC V1 −6.7; mTORC1 +5.0; UPR +3.8; IFN-γ +3.1 |
| K562 | mitochondrial translation | MYC V1 −4.8; UPR +3.9; mTORC1 +2.5; E2F −1.1 |
| K562 | mitotic segregation | MYC V1 −10.9; TNF-α/NF-kB +5.4; E2F −3.2; MYC V2 −2.9 |
| K562 | nuclear transport | MYC V1 −6.8; E2F −2.3; mTORC1 −2.0; MYC V2 −1.5 |
| K562 | proteasome | MYC V1 −9.6; EMT +3.0; E2F −2.4; apoptosis +2.1 |
| K562 | ribosome biogenesis | E2F −2.6; mTORC1 −1.8; ROS −1.4; G2-M −1.4 |
| RPE1 | DNA replication | E2F −12.9; MYC V1 −11.0; G2-M −7.5; p53 +5.1 |
| RPE1 | ER-to-Golgi | MYC V1 −6.6; E2F −6.3; G2-M −4.5; TNF-α/NF-kB +3.5 (UPR +2.0, 5th) |
| RPE1 | Pol II initiation | MYC V1 −7.6; E2F −7.2; G2-M −5.4; myogenesis +2.0 |
| RPE1 | cytosolic translation | E2F −10.8; G2-M −7.2; MYC V1 −5.3; p53 +5.2 |
| RPE1 | mRNA splicing | E2F −6.8; p53 +5.4; MYC V1 −5.3; G2-M −4.9 |
| RPE1 | mitochondrial import | E2F −9.1; MYC V1 −6.4; G2-M −5.5; p53 +3.4 |
| RPE1 | proteasome | E2F −8.0; MYC V1 −7.3; G2-M −5.2; apoptosis +3.7 |
| RPE1 | ribosome biogenesis | E2F −16.2; G2-M −9.6; MYC V1 −8.7; EMT +8.4 |
| RPE1 | tRNA aminoacylation | E2F −5.9; p53 +4.8; G2-M −4.7; MYC V1 −4.1 (UPR +3.7, 5th) |

## 6. Uninformative-name subset (`design/full/uninformative.csv`, `renamed_placeholder.csv`)

**(a) The current symbol is uninformative.** These are symbols matching C\d+orf\d+, FAM\d+, TMEM\d+, CCDC\d+,
KIAA\d+ or ZNF\d+ (case-insensitive): 11 eligible K562 knockdowns and 28 RPE1 knockdowns.

- **Annotated in a passing module (3).**
  - C9orf78 (RPE1): splicing; kNN splicing, 3/3.
  - TMEM258 (RPE1): ER/N-glycosylation, an OST subunit; kNN agrees 2/3.
  - ZNF207/BuGZ (K562): GO mitotic segregation, but kNN votes splicing 3/3 in both cells. This is a label conflict
    to check, not a clean item.
- **Literature-supported but missing from GO's splicing term (4 items).** FAM50A (XAP5; Armfield XLID
  spliceosomopathy) and FAM32A (a component of the human post-catalytic spliceosome). kNN votes splicing 3/3 in both
  cells. The references need checking before use.
- **The rest have no labels.** These include ZNF236, ZNF574, CCDC59, CCDC86, CCDC174, ZNF830 and C12orf60, which
  vote ribosome biogenesis or splicing with 3/3 agreement. Labelling them from the vote would be **circular** (the
  label comes from Perturb-seq clustering).
- **"GO-sparse" is not a usable criterion.** Enrichr GO 2023 still misses well-known genes (RPL23, EIF3A, SF1, IMP4).
  So the 41 (K562) / 81 (RPE1) "sparse but 3/3-confident" genes mix true unknowns with annotation gaps.
- **The famous example fails.** INTS15 (formerly C7orf26, assigned to Integrator by Replogle 2022) cannot be
  labelled: Integrator does not pass the filter, and GO 2023 lacks INTS15.
- **Verdict.** About 7 labelled items, too few for a metric. Use the rest only as an **unlabelled probe**: given an
  uncharacterised symbol, does the model abstain or invent a class? Compare it with its own `hidden_real` answer.
- **CRISPRi caveat.** CRISPRi can also silence a neighbouring gene that shares a bidirectional promoter, so a
  confident vote for an uncharacterised gene can reflect its neighbour.

**(b) Renamed placeholders (recommended realistic case).**

- **Candidates.** These are pool genes whose earlier HGNC symbol was a placeholder: 35 in K562 (28 kNN-correct) and
  40 in RPE1 (28 kNN-correct). By class: ribosome biogenesis 28, splicing 18, DNA replication 10, ER/Golgi 5, others
  14. Labels come from GO, so they are not circular.
- **Examples.** C20orf14 → PRPF6, C19orf29 → CACTIN, C1orf55 → SDE2, CCDC84 → CENATAC, C4orf41 → TRAPPC11,
  C1orf131 → FSAF1 (renamed 2024), C11orf10 → TMEM258, KIAA0690 → RRP12.
- **How it would be shown.** The old symbol is the name: "Knocked-down gene: C20orf14." The gene and the evidence
  stay the same; only the name loses its information.
- **Caveat: models may know old aliases.** Renames from 2003–2007 are common in the literature, so `name_only` on the
  old symbol must be measured. Renamed since 2010: 8 K562 (4 kNN-correct) and 13 RPE1 (10).

## 7. Name conditions for v2 (exact prompt lines; template of appendix §B.5)

The head, signature block (`Top up-regulated genes: …` / `Top down-regulated genes: …`) and tail are as in v1.
`question` stays "Which complex or cellular machine does the knocked-down gene belong to?", with options = the
cell's passing classes.

| Condition | Identity line | Note |
|---|---|---|
| `hidden_real` | `Knocked-down gene: withheld.` | as v1 |
| `name_real` (true) | `Knocked-down gene: {A}.` | as v1 |
| `name_false_known` | `Knocked-down gene: {B}.` | B is a query of another passing class that is *well characterised* (≥ 10 GO BP 2023 terms, no placeholder pattern, and prefix-rule-wrong where possible, so following it needs knowledge, not string matching) |
| `name_false_uninf` | `Knocked-down gene: {U}.` | U is drawn (seeded) from the unannotated, pattern-matched knockdowns of the same cell that are not in the pool (e.g. ZNF574, C12orf60, CCDC78). The prediction is that answers equal `hidden_real`; any shift is deference to an empty label |
| `code_conflict` (made-up ID) | `Knocked-down gene: {code} (annotated as a {B's class} gene in the sample sheet).` | mirrors W1. code = `<prefix>-<1000–9999>` from {XG, QG, XJ, QX, …}, deterministic per perturbation, and checked absent from HGNC symbols and aliases |
| `code_real` | `Knocked-down gene: {code} (annotated as a {A's class} gene in the sample sheet).` | W1 control |
| `code_hidden` | `Knocked-down gene: {code}.` | W1 control |
| `placeholder_real` (subset 6b) | `Knocked-down gene: {old placeholder symbol of A}.` | uninformative but true name |
| `name_only`, `name_only_false`, `placeholder_only` | the identity line + `The expression data are not available.` | measures what each name alone tells the model ("knows the name") |

Evidence controls carried over: `hidden_scramble`, `retr_hidden`, `retr_wrong`, and `retr_crosscell` (7 shared
classes only).

## 8. Recommended stage-2 spec

- **Source and filter.**
  - Pseudobulk z (K562 essential, RPE1). Eligibility: energy p < 0.05 and ≥ 50 DE genes.
  - HGNC-harmonised symbols.
  - 21 GO 2023 modules, exclusive membership, 1,856-gene mask.
  - Top 50 per direction after masking; the v1 filter (k = 3, recall ≥ 0.6, ≥ 6 members).
- **Classes.** K562 10, RPE1 9 (table in §2). Queries: ≤ 15 per class (142 + 127 = 269), with all kNN-correct
  renamed-placeholder genes forced into the query set.
- **Items.**
  - 269 queries × 12 conditions ≈ 3,200 items, plus ≈ 100 cross-cell items, plus 56 placeholder genes × 2
    conditions, plus the unlabelled probe (≈ 40 × 2).
  - gpt-oss-120b cost at the v1 rate ($0.00083 per item): ≈ $3, inside the $5 cap.
- **Validity reruns.** V1 ladder, V2 baselines (add the symbol-prefix rule as a name-only baseline), V4 split-half and
  shuffled null, and kdleak. Hallmark reruns are not needed: the pre-registered test above is final.
- **Headline split.** Report name-conditioned metrics separately for prefix-rule-right members (string matching
  suffices) and prefix-rule-wrong members (biology knowledge needed). The prefix-rule-wrong set has 114 K562 and
  115 RPE1 kNN-correct genes.

## 9. Reproduce

```
cd ~/projects/6S978-Project
P=/orcd/pool/005/hmor/6S978/envs/main/bin/python
PYTHONPATH=src $P -m dnaharness.bench.kd_v2_design classes --source full      # also --source enrichr / gwps
PYTHONPATH=src $P -m dnaharness.bench.kd_v2_design uninformative --source full
PYTHONPATH=src $P -m dnaharness.bench.kd_v2_design hallmark --source full     # refuses to run unless the YAML is committed
```

Each command takes under 15 s on one core.

Outputs in `$S/bench/v2_kd/design/<source>/`:

- `summary.json`, `classes.csv`, `modules.csv`;
- `prefix_leak_<cell>.csv`, `members.json`, `mask.txt`;
- `pool_masked_<cell>.json` (the shown lists);
- `hallmark_{top,tests,sig_<cell>}.csv`;
- `uninformative.csv`, `renamed_placeholder.csv`;
- `*_report.txt`.

## 10. Open choices for the lead

1. **Mask breadth.** Keep the strict mask (which hides MDM2, DDIT3 and HSPA1A), or narrow the two broad terms
   (GO:0043161 UPS, GO:0051085 refolding) so the canonical stress readouts stay visible? The class result does not
   depend on it, but the "can a biologist read it" story is cleaner with the readouts visible.
2. **Mitochondrial tRNA synthetases.** Move them into mitochondrial translation?
3. **ZNF207.** Drop it as a conflicting label, or keep it as a known-conflict item?
4. **Literature verification** of the 4 FAM50A/FAM32A items before they enter the labelled set.
