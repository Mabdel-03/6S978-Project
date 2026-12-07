# Perturb-Eval: Biological Mechanism and Perturbation Generalization

**Implementation specification for human researchers and coding agents**

| Field | Value |
|---|---|
| Specification version | 1.0.0 |
| Prepared | 2026-12-06 |
| Target repository | `Mabdel-03/6S978-Project` |
| Proposed dedicated repository folder | `Perturb-Eval/` |
| Proposed specification location | `Perturb-Eval/Perturb-Eval_spec.md` |
| Python package | `perturb_eval` |
| First benchmark release | `perturb-eval-v0.1.0` |
| Orchestrator | Harbor 0.27.0, Python 3.12 |
| Status | Implementation specification; no new benchmark results or model runs are claimed |
| Primary question | Does a model use biological inputs and mechanisms to predict perturbation outcomes that transfer across interventions, contexts, and studies? |

### Navigation

| Topic | Jump to |
|---|---|
| Research aims and scope | [Scientific objective](#1-scientific-objective-and-success-criteria), [architecture](#3-benchmark-architecture-and-information-boundaries), [release profiles](#4-release-scope-and-phased-coverage) |
| Tasks and data | [Dataset registry](#5-dataset-registry-and-acquisition), [measurement semantics](#6-canonical-data-construction-and-measurement-semantics), [task catalogue](#7-exhaustive-task-catalogue-for-the-specified-releases), [OOD splits](#8-split-design-leakage-prevention-and-exposure-claims) |
| Schemas and models | [Artifact contracts](#9-schemas-and-artifact-contracts), [native model protocols](#11-baseline-model-registry-and-native-execution), [run matrix](#12-baseline-run-matrix-and-inference-controls) |
| Scientific assessment | [Scoring](#13-scoring-calibration-and-statistical-analysis), [reasoning diagnostics](#14-biological-input-and-reasoning-diagnostics) |
| Implementation | [Folder layout](#15-dedicated-repository-folder-and-module-layout), [Harbor task format](#16-harbor-task-format-and-verifier-implementation), [agent/service](#17-model-adapter-service-and-harbor-agent), [HPC](#19-orcd-slurm-and-apptainer-compatibility) |
| Agent work plan | [CLI workflow](#20-required-cli-and-reproducible-workflow), [work packages](#21-implementation-work-packages-and-dependency-plan), [acceptance tests](#22-required-acceptance-tests-and-release-gates) |
| Delivery and references | [Results package](#23-results-package-and-reporting-requirements), [decisions and handoff](#24-decisions-acquisition-gates-and-handoff), [sources](#sources-and-inspected-implementation-references) |

## 0. How to use this specification

This document specifies the benchmark to build, its scientific interpretation, data construction, initial model protocols, Harbor packaging, implementation work packages, and acceptance criteria. It is intentionally self-contained. Source references such as [S01] and repository references such as [R01] resolve to the bibliography at the end.

**MUST** denotes a release requirement. **SHOULD** denotes a recommended default that may be changed with a recorded rationale. **MAY** denotes an optional extension. Proposed package names, commands, service endpoints, and configuration keys are requirements for code to implement; they are not claims that those interfaces already exist. Verified Harbor and model interfaces are identified explicitly.

Implement in phases. A task family whose required experimental arms, licenses, or native model interface are unavailable MUST remain visibly unavailable; it MUST NOT be populated with guessed labels. The benchmark may release a well-defined supported subset while reporting the remaining coverage gaps.

### 0.1 Coding-agent execution contract

1. Read this document, the checkout's applicable `AGENTS.md` files, and the current repository documentation before editing. Re-inspect the checkout rather than assuming the snapshot below is current.
2. Implement new benchmark functionality under `Perturb-Eval/`. Preserve the existing DNA evaluation, result files, baseline configurations, and perturbation pilots.
3. Build the canonical data and schema layer before model adapters. Build a tiny synthetic Harbor fixture before downloading large datasets or models.
4. Keep **prospective prediction**, **interpretation of observed responses**, **mechanism evidence**, and **synthetic reasoning** distinguishable in every manifest and result.
5. Never expose held-out outcomes, outcome-selected reference paths, verifier assets, or private answer keys to a prospective prediction model.
6. Every source, checkpoint, preprocessing function, prompt, decoder, calibrator, split, and generated task bundle MUST have an immutable identifier or content hash before a reported run.
7. Native model interfaces MUST be respected. A chat prompt is not an acceptable substitute for CellGemma's native prediction interface or CellWhisperer's transcriptome conditioning.
8. Report unsupported capabilities, malformed answers, abstentions, context overflow, and infrastructure failures separately.
9. Never silently fit a decoder, threshold, reference mean, gene program, or retriever using test outcomes.
10. Count biological experiments and independent groups separately from cells, gene queries, generated questions, and repeated model samples.
11. Run the meaningful acceptance checks in Section 22. Do not launch the full model grid until the small pilot passes those gates.
12. Complete the implementation with a reproducible release manifest, a human-readable report, and explicit limitations. Do not replace measured biological truth with an LLM's plausible explanation.

### 0.2 Suggested reading order

| Reader | Read first |
|---|---|
| Research lead | Sections 1–8, 12–14, 21–24 |
| Data engineer | Sections 5–10, 14, 20–22 |
| Model engineer | Sections 9–13, 16–19, 22 |
| Harbor engineer | Sections 2, 9, 15–20, 22 |
| Mechanism curator | Sections 3, 7, 8, 14, 22 |

## 1. Scientific objective and success criteria

Perturb-Eval tests three linked hypotheses:

- **H1 — Prediction:** models predict experimentally measured perturbation effects better than strong gene-prior, mean-shift, linear, and retrieval baselines.
- **H2 — Biological input use:** correct predictions depend appropriately on the supplied baseline state, intervention, and biological evidence. Models respond correctly to measured changes in relevant context and remain stable under irrelevant changes.
- **H3 — Mechanistic transfer:** success on independently adjudicated mechanism and composition tasks predicts success on new experimental settings beyond what is explained by ordinary in-distribution accuracy, model size, or retrieval access.

Language-based reasoning is a hypothesis to evaluate, not a presumed advantage. A fluent explanation does not establish that the explanation caused the prediction. A high score on a public split does not establish freedom from pretraining exposure. A knowledge-graph path compatible with an outcome is not automatically the experimentally identified causal mechanism.

The initial release should establish a **diagnostic scorecard**, not a single universal biological intelligence score. It should make it possible to distinguish:

1. good predictions with unsupported mechanisms;
2. plausible mechanisms with inaccurate predictions;
3. accurate predictions dominated by gene or dataset priors;
4. correct use of supplied experimental evidence;
5. transfer across measured biological settings;
6. success on stipulated synthetic causal rules without corresponding empirical transfer.

### 1.1 Claims and required evidence

| Claim | Minimum supporting evidence |
|---|---|
| Better perturbation prediction | Improvement on locked measured outcomes over prespecified baselines, with group-aware uncertainty |
| Uses baseline transcriptomics | Improvement over a matched within-model baseline-input ablation, plus correct measured context contrasts |
| Uses provided mechanism evidence | Improvement with valid evidence and appropriate response to supported evidence changes; irrelevant-evidence control |
| Composes known biological effects | Accurate held-out combinations, with component exposure and support observations explicitly recorded |
| Transfers to a new context | Context held out at the declared level; controls may be permitted, treated test outcomes may not |
| Transfers to an unseen study | Study lineage held out from fitting/retrieval and checkpoint exposure assessed separately |
| Mechanism competence predicts transfer | A preregistered analysis on disjoint mechanism and transfer items, including strong confound controls |
| Universal causal understanding | Not a claim supported by this benchmark |

## 2. Repository integration and inspected starting point

### 2.1 Snapshot inspected for this specification

The default branch was `main` at commit `2557b3b3f997714246992367fd8c2e6d521547e0`. The separate `Mahmoud-PreEval` branch was inspected at `7b156cb97f8872edd105cdc0253c1366ad9593b4`. A perturbation pilot branch, `codex/perturb-mechanism-pilot-20261206`, also existed. These are provenance references, not instructions to merge branches. [R01][R02]

The existing root package is `dnaharness`. Its optional orchestration dependency is `harbor==0.27.*`; GPU serving includes vLLM and a separate model gateway. Existing experiments run through Harbor and Apptainer/Slurm. Preserve the root environment and install the new benchmark as an independently packaged subproject. [R03][R04]

### 2.2 Existing assets and reuse policy

| Existing asset | Reuse in Perturb-Eval | Required changes or limits |
|---|---|---|
| `src/dnaharness/adapters/common.py` | Task-writing conventions, opaque IDs, public/private separation | New benchmark needs typed JSON submissions, a separate verifier, and its own task metadata |
| `src/dnaharness/harbor_ext/agents.py` | External-agent lifecycle, service routing, usage logging | Existing direct prompts and answer parsing are DNA/disease specific; implement a new agent |
| `src/dnaharness/jobs.py` | Job rendering, reproducible job artifacts, chunking ideas | Existing arm registry and data-access conventions must not be repurposed silently |
| `experiments/perturb_mechanisms/datasets.json` | Source URLs, previously recorded checksums, provenance leads | Revalidate bytes; records of previous downloads do not prove files are present in a new checkout |
| `experiments/perturb_mechanisms/` | Small mechanism-review workflow and blinded review design | These primarily interpret observed signatures; preserve that distinction |
| `src/dnaharness/bench/` | Signature-interpretation and ablation ideas | Existing selection/readout rules are not automatically valid prospective splits |
| `src/dnaharness/perturb/cellgemma_probe.py` | Native prompt construction and ablation scaffolding | Correct residual-output semantics before using control-relative prediction metrics |
| PreEval `src/dnaharness/bm/models/c2s.py` | Pinned loading, native generation and batching leads | Its existing classification prompt and short answer budget are task specific |
| PreEval `src/dnaharness/bm/models/cellwhisperer.py` | Transcriptome projector plumbing and candidate-score checks | Replace cell-type answer prefixes; verify real context limits |

Two concrete compatibility issues were found. The existing CellGemma probe compares parsed residual signs directly with observed up/down signatures. The new benchmark MUST reconstruct control-relative effects first when scoring those endpoints. Its substitution of a Tahoe baseline while retaining a K562 mean-shift input is an input-conflict diagnostic, not a measured cell-context counterfactual. [R05][S14]

The existing signature benchmark also uses label-informed nearest-neighbor correctness and class-recoverability filters. Any such subsets MUST remain secondary diagnostics. The new headline cohort MUST NOT be selected by whether a favored model or baseline already gets each test item correct. [R06]

The PreEval adapters are references, not dependencies on an unmerged branch. Port only the needed, reviewed functionality into the new package with provenance. Record any change in native preprocessing or context limits as a new adapter version. [R07][R08]

### 2.3 Proposed new package boundary

Use `Perturb-Eval/` as a separate Python subproject with `src/perturb_eval/`. The hyphenated folder is a repository location; the underscore package is the importable namespace. Install it explicitly with `pip install -e ./Perturb-Eval` in a dedicated environment.

Use `PERTURB_EVAL_ROOT` for external data and run storage. If desired on ORCD, derive its default from the existing `DNAH_ROOT` configuration, under a new `perturb-eval/` child. Do not hard-code an individual researcher's scratch path. New runs, model workers, ports, and filenames MUST use a `perturb-eval` prefix.

## 3. Benchmark architecture and information boundaries

### 3.1 Four tracks

| Track | What the model sees | What is measured |
|---|---|---|
| `prediction` | Pretreatment context, specified intervention, allowed prior knowledge/support experiments | Prediction of withheld experimental outcomes |
| `interpretation` | An explicitly supplied observed response, optional identity/context | Whether the model interprets the evidence and identifies supported processes |
| `mechanism` | A declared evidence packet and intervention; sometimes separately marked observed outcomes | Supported causal commitments, competing mechanisms, and predictions for withheld diagnostic arms |
| `synthetic` | A stipulated circuit, initial conditions, and interventions | Exact composition and counterfactual reasoning under known rules |

Diagnostics are crossed with these tracks; they are not pooled into a fifth universal score. An episode may have multiple tasks, but each task has its own `information_regime`. A post-treatment signature provided for interpretation MUST NOT be carried into a prediction task through shared conversation state, a cache, or an example.

```mermaid
flowchart TD
    A["Versioned source experiments"] --> B["Canonical experiment records"]
    B --> C["Lineage-aware split manifests"]
    C --> D["Public inputs and evidence"]
    C --> E["Private outcomes and adjudication"]
    D --> F["Native model adapters"]
    F --> G["Frozen prediction artifacts"]
    E --> H["Independent verification"]
    G --> H
    H --> I["Scores by task and shift"]
```

**Figure 1.** Public inputs and private evaluation assets are generated through separate code paths. Evidence selection for a prediction task cannot depend on the target outcome.

### 3.2 Unit hierarchy

| Unit | Definition | Statistical use |
|---|---|---|
| Source study | Original experiment and publication lineage | Highest-level transfer/uncertainty grouping |
| Biological unit | Donor, independent culture/replicate, or documented experimental unit | Biological replication where available |
| Condition | Context × intervention × dose × time × protocol | Prediction target population |
| Episode | One condition or a linked panel of conditions | Main grouping for prompts, inference and paired comparisons |
| Query | An effect gene, program, mechanism claim, or requested contrast | Scoring observation nested in an episode |
| Render/view | A prompt wording, input condition, or serialization of the same episode | Repeated view, never a new experiment |
| Model sample | One stochastic generation from fixed inputs | Monte Carlo repeat, never a biological replicate |

Use one Harbor task per episode or deterministic episode shard. The default shard has at most 32 closed-answer queries, further reduced if a model's native context budget requires it. Keep a stable parent episode ID. Profile-generating models can generate once per episode and reuse that same frozen prediction across readout shards; do not count it as repeated independent inference.

### 3.3 Evidence and adaptation regimes

Every result MUST declare both an evidence regime and an execution regime.

| Evidence regime | Allowed information |
|---|---|
| `closed` | Model parameters, baseline inputs, intervention and ordinary metadata |
| `knowledge` | The above plus a fixed, outcome-blind biological knowledge packet |
| `support` | The above plus explicitly enumerated training/support experimental observations |
| `open_literature` | A wider fixed literature snapshot; exact target outcomes may be discoverable, so report as a retrieval-inclusive setting |

| Execution regime | Fitted components |
|---|---|
| `frozen_native` | Released weights and documented native components; all historical exposure disclosed |
| `frozen_calibrated` | Frozen backbone plus train-only output calibration/reconstruction |
| `adapted` | Train-only task adaptation, including any decoder or model updates |
| `composite_system` | A biological model plus a separate reasoning/controller model or tool harness |

The public standard for a new context is **control-informed**: untreated controls from the target context may be supplied, with that access recorded. Strictly inductive prediction with no target-context observations is an optional separate regime.

## 4. Release scope and phased coverage

| Release profile | Required scope | Purpose |
|---|---|---|
| `smoke` | Small synthetic fixtures, malformed-output cases, one native example per available adapter | Verify infrastructure, never report biological performance |
| `legacy` | Original PerturbQA DE/direction and separately reported GSE interpretation | Establish backward comparability |
| `core` | Raw Replogle/Nadig outcome and context tasks; Norman measured composition; curated Adamson mechanisms; core synthetic tasks and input diagnostics | First scientific release |
| `chemical` | sci-Plex3 compound/context/dose tasks | Broaden perturbation modality and shift types |
| `reference` | Sanitized PertReason replication, with exact source semantics | Compare closely related mechanism supervision |
| `extended` | Parse cytokines, Tahoe, dosage and additional measured epistasis resources | Larger contexts and intervention coverage |
| `prospective` | Independently obtained experiments produced after model/protocol freeze | Stronger evidence about previously unavailable outcomes |

The `prospective` profile is an extension contract, not a dataset claimed to exist today. Chemical and reference profiles can be developed in parallel after the core data model is stable. Time-course and rescue tasks remain unavailable until their required arms are actually verified.

## 5. Dataset registry and acquisition

### 5.1 Required sources

| ID | Source and exact locator | Required use | Critical distinction |
|---|---|---|---|
| D01 | PerturbQA data at `Genentech/PerturbQA`, revision `df2fe3a7802f2a46a43876b4f8674734aad3a30a`; supplement Zenodo `14915313` | Legacy DE, direction, program and GSE tracks | Selected perturbation–gene pairs, not a complete expression matrix [S01][S02][S03] |
| D02 | Replogle 2022 processed data, DOI `10.25452/figshare.plus.20029387`; pinned scPerturb archive alternative | K562/RPE1 forward effects, programs, related-target/context contrasts | CRISPRi; related K562 screens and reprocessed copies share lineage [S04][S05] |
| D03 | Nadig/TRADE, GEO `GSE264667`, BioProject `PRJNA1100571` | HepG2/Jurkat response and matched-target context transfer | Essential-gene-focused CRISPRi; retain screen/protocol differences [S06] |
| D04 | Norman 2019, GEO `GSE133344`; scPerturb `NormanWeissman2019_filtered.h5ad` | Measured singles, double perturbations and statistical interactions | CRISPRa/overexpression, not CRISPRi or knockout [S07] |
| D05 | Adamson 2016 UPR epistasis; `pertpy.data.adamson_2016_upr_epistasis`; GEO `GSE90546` | Small curated pathway-branch/composition panel | Use epistasis experiment, not the distinct larger UPR screen [S08][S09] |
| D06 | sci-Plex3, GEO `GSE139944`, sample `GSM4150378`; scPerturb `SrivatsanTrapnell2020_sciplex3.h5ad` | First chemical/context/dose extension | Use sci-Plex3 material, not all subexperiments under the accession [S10] |

### 5.2 Reference and optional sources

| ID | Source | Permitted role and acquisition gate |
|---|---|---|
| D07 | `dongkwan-kim/PertReason`; HF `yiminggao618/PertReasonQA` | Reference replication and mechanism schemas; verify accessible files/license, sanitize labels and reference paths, audit construction [S11] |
| D08 | Replogle 2020 direct capture, GEO `GSE146194`, including `GSM4367984` | Additional measured cholesterol/DNA-repair epistasis; group deeper sequencing/enrichment of the same material [S12] |
| D09 | Jost expression titration, GEO `GSE132080` | Intervention-strength thresholds; guide efficacy is not chemical concentration [S13] |
| D10 | Parse 10-million-PBMC cytokine release | Donor/cell-type/cytokine transfer; fixed exposure time, single cytokines; CC BY-NC terms [S24] |
| D11 | HF `tahoebio/Tahoe-100M` | Scaled chemical and cell-line tasks after measured-coverage and training-overlap audit [S25] |
| D12 | New prospective study | Future hidden outcomes with preregistered protocol; unavailable until actually acquired |

Do not use `GSE146194` as the accession for the 2022 genome-wide Replogle study. Do not use `GSE132080` for Norman combinations. The accessions refer to different experimental resources.

### 5.3 PerturbQA files and compatibility population

Acquire these ten CSV files from `perturbqa/datasets/` at the pinned revision:

- `k562-de.csv`, `k562-dir.csv`;
- `rpe1-de.csv`, `rpe1-dir.csv`;
- `hepg2-de.csv`, `hepg2-dir.csv`;
- `jurkat-de.csv`, `jurkat-dir.csv`;
- `k562_set-de.csv`, `k562_set-dir.csv`.

Also acquire `k562_gene-gse.json`, `k562_pert-gse.json`, `k562_set-mapping.json`, and `k562_gw_mapping_full.json` when needed. Preserve original `pert`, `gene`, `label`, and `split` values. Check the direction encoding against source prompts and fixtures; never infer it from an unrelated enum. Implement a small independent CSV/JSON importer rather than assuming the README's historical import spelling is executable. [S02]

Paper-reported test counts below are **inventory checks to verify against pinned bytes**, not promised generated episode counts. [S01]

| Legacy subset | DE test pairs | Direction test pairs |
|---|---:|---:|
| K562 | 23,212 | 3,119 |
| RPE1 | 37,942 | 5,365 |
| HepG2 | 25,749 | 3,603 |
| Jurkat | 29,138 | 4,121 |
| K562-Set | 5,235 | 2,832 |
| Total | 121,276 | 19,040 |

Direction is evaluated on selected DE-positive pairs. K562-Set is a related program-level view of K562, not a fifth independent cell line. GSE has 52 annotated perturbation groups and 25 annotated expressed-gene groups in the inspected files; its annotations are interpretation references, not a prospective outcome dataset. The official evaluation already computes AUROC within effect gene. Preserve that metric and report its eligible-gene count. [S02][R09]

The imported binary non-DE label means the source benchmark's negative-selection criterion. It MUST NOT be relabeled as proven absence of a biological effect. Preserve the original labels for replication; new labels from raw data belong to a separate endpoint/version.

### 5.4 Convenient harmonized files

For D02, D04 and D06, pin scPerturb **v1.4**, `https://zenodo.org/records/13350497`. Download individual required files, not the entire archive. A different release requires a new lock and checksums. This version explicitly corrects an earlier sci-Plex3 gene-annotation error; the older record `7041849` MUST NOT supply the chemical benchmark's sci-Plex3 matrix. [S05][S28]

| File | Archive-listed size, approximate | Archive-listed MD5; verify on acquisition |
|---|---:|---|
| `ReplogleWeissman2022_K562_essential.h5ad` | 1.5 GB | `d8cba17576d1a8afc0f7d71b79cad0f7` |
| `ReplogleWeissman2022_K562_gwps.h5ad` | 8.8 GB | `13db594f8f1d2ccb88fec44a13e414dc` |
| `ReplogleWeissman2022_rpe1.h5ad` | 1.2 GB | `cc7f1ec50aeb3a3e1b4a6cfa713d80fa` |
| `NormanWeissman2019_filtered.h5ad` | 698.7 MB | `c870e6967d91c017d9da827bab183cd6` |
| `SrivatsanTrapnell2020_sciplex3.h5ad` | 2.5 GB | `c9e70629505d98c7ca1a837f62b14e89` |

Compute and store SHA-256 locally as the benchmark integrity hash in addition to the publisher checksum. A processed archive is a source copy, not an independent study. Inspect `X`, `raw`, and named layers; do not assume `AnnData.X` contains raw counts. Validate matrix-column/feature alignment against author feature metadata, including the corrected sci-Plex3 header handling; a matching shape alone is insufficient. Reconstructing sci-Plex3 from the original GSM4150378 files is an alternative with its own preprocessing lock.

For D03, GEO lists `GSE264667_hepg2_raw_singlecell_01.h5ad` and `GSE264667_jurkat_raw_singlecell_01.h5ad`. Resolve their current download metadata from the official accession, then pin bytes. [S06]

The repository's Adamson manifest records an epistasis h5ad with shape 15,006 × 32,738 and SHA-256 `6c6eca0f53f8887b86597e2a4ff512ff2b2d3d9c78ee7deec9a6e7d6ae859d01`. Reverify this local-source observation on download. The number of raw annotation labels is not necessarily the number of distinct biological conditions. [R09]

### 5.5 Source-lock contract

Implement `datasets.yaml` as human-edited source declarations and `sources.lock.json` as generated immutable resolved metadata. A published lock entry MUST contain:

| Field | Requirement |
|---|---|
| Identity | `source_id`, publication DOI/URL, accession, release/commit, upstream filename |
| Integrity | Resolved URL, byte size, SHA-256, publisher checksum when supplied |
| Semantics | Species, genome/gene namespace, perturbation modality, control definitions, measurement scale |
| Provenance | Original sample and reprocessing lineage; derived-source parent IDs |
| Experimental metadata | Cell context, biological replicate/donor, batch, guide, dose and time with units; unknowns explicit |
| Rights | Data license, code license if used, third-party knowledge licenses, redistribution decision |
| Acquisition | Download/validation timestamp, tool version, schema inspection result |
| Exposure | Known model-training sources and unresolved exposure questions |

No unresolved mutable revision or missing integrity hash may enter a **frozen** release. A planning registry may contain unresolved fields, but the build MUST reject them until resolved. Model runs may use already permitted sources while optional entries remain blocked.

### 5.6 Licensing and practical data scope

The inspected PerturbQA repository distinguishes CC BY 4.0 data from its Genentech noncommercial code license; knowledge constituents have their own terms. Avoid copying upstream implementation code into this project without checking those terms. scPerturb's inspected archive carries CC BY 4.0 metadata; preserve the original dataset attributions and verify upstream conditions. Parse's release is CC BY-NC 4.0 and Tahoe's card lists CC0-1.0. The full PertReason data license must be resolved before redistribution. [S02][S05][S24][S25]

Versioned public manifests and scripts should be committed. Large matrices, model weights, generated evaluation packages, predictions, and private labels belong in configured external storage and MUST be ignored by Git. This is an implementation requirement, not a request to download these resources while writing this specification.

## 6. Canonical data construction and measurement semantics

### 6.1 Ingestion pipeline

Implement the following deterministic stages, each producing a manifest and exclusion report:

1. **Resolve and download.** Verify source version, bytes, checksums and rights. Preserve immutable raw files.
2. **Inspect schema.** Enumerate count layers, feature identifiers, sample/guide annotations, control labels, doses, times, batches, and true biological replicates. Missing required fields block only dependent task families.
3. **Normalize identifiers.** Map Ensembl IDs and gene symbols using a versioned mapping. Preserve original identifiers, aliases, dropped features, and mapping ambiguity. Strip Ensembl version suffixes only through an explicit rule. Sum duplicated raw-count features only when they map unambiguously to the same gene.
4. **Construct lineage.** Assign original study/sample/guide/condition IDs before any splits. Connect copies, reprocessed files, QA derivatives, and repeated sequencing of the same material.
5. **Apply source-appropriate QC.** Use source authors' validated masks where possible. Record additional filters and counts by condition. Do not invent biological replicates from cell partitions.
6. **Assign split groups.** Freeze the train/development/test policy using identifiers and allowed metadata. Label-aware sampling for a diagnostic panel must be documented separately.
7. **Fit public transforms on permitted data.** Gene selection, normalization references, feature projections, learned programs, similarity kernels, reference means and calibration use only their declared training/control access.
8. **Derive private outcomes.** Compute experimental effects and uncertainty, then eligibility for each endpoint. Outcome QC may inspect held-out measurements on the private side; it must not leak into the model packet.
9. **Build outcome-blind public evidence.** Use only fields allowed by the task's information regime.
10. **Generate episodes and views.** Use stable opaque IDs, deterministic question templates, and separated public/private artifacts.
11. **Audit and freeze.** Validate all joins, lineage overlaps, label distributions, source coverage, image contents, and content hashes.

### 6.2 QC defaults and exclusions

QC thresholds are configuration defaults to validate on development data, not universal biological constants. For the initial raw-data pilot, require at least 50 retained cells in each scored perturbation arm and 100 suitable control cells in a matched context, unless a source-specific prespecified design justifies another threshold. Record these as sampling adequacy checks, not proof of biological replication or effect power.

Preserve guide assignment confidence, multiplicity, non-targeting controls, failed perturbations, and viability/capture bias. Ambiguous guide assignments and unintended multiple perturbations cannot enter a clean single-target task. A targeted perturbation with insufficient achieved effect can remain as a scientifically meaningful failed-intervention example if that status is independently measured and clearly defined; do not remove it because a model predicts poorly.

Distinguish:

- perturbation intent, such as CRISPRi of `GENE_A`;
- guide identity and any externally available efficacy estimate;
- measured achieved target expression, a post-intervention quantity;
- measured downstream response;
- hypothesized intermediate molecular mechanism.

Measured achieved knockdown MUST NOT become an input to a prospective task unless that task explicitly declares post-intervention support. Exclude the directly targeted gene from the primary downstream-gene score, and report self-target prediction separately. Otherwise trivial target-direction knowledge can dominate.

### 6.3 Canonical effect scales

Retain raw counts and a named normalized view. A practical primary descriptive view is:

\[
z_{ig}=\log\left(1+10^4\frac{x_{ig}}{\sum_h x_{ih}}\right),\qquad
m_{c,g}=\operatorname{mean}_{i\in c} z_{ig},\qquad
\Delta_{p,c,g}=m_{p,c,g}-m_{0,c,g}.
\]

Call this `mean_log1p_tp10k_delta`. It is a difference of mean log-normalized expression, **not log2 fold change**. Store expression base and units explicitly. Keep canonical preprocessing and each model's native preprocessing separate.

This estimand concerns relative, library-normalized RNA abundance among captured cells. Without additional measurements it cannot establish absolute RNA changes, total cell loss, or the full response of cells absent from the captured population.

Where biological replicates/donors permit inferential differential expression, use replicate-aware pseudobulk or an appropriate hierarchical model. A separately named `pseudobulk_log2fc` endpoint can be used for that analysis. Never compare a prediction in one scale with gold in another merely because both are called “LFC.” A native decoder must be validated for the output scale it actually implements. [S26]

For an unreplicated pooled screen, the estimand is conditional on the captured cells and experimental setting. Store `inference_scope: conditional_screen`. A cell bootstrap describes sampling variation under its assumptions; it is not biological replication. Multiple guide sequences may corroborate specificity but do not automatically create independent cultures or donors.

For uncertainty on multiple effects sharing controls or experimental units, resample those units jointly once per draw and reuse the resulting means across the contrast panel. Do not bootstrap each contrast independently and pretend the shared reference adds independent evidence. Apply the same rule to context contrasts, combination effects and interaction intervals.

### 6.4 Four-state new labels

For a named effect scale, predeclare a practically meaningful margin \(\epsilon_g\) and an interval \([L_g,U_g]\). Use training/control information to choose any gene-specific margins. A proposed development default for `mean_log1p_tp10k_delta` is a constant margin of 0.10, accompanied by sensitivity results at 0.05 and 0.20; freeze the primary choice before test. These are benchmark operating choices, not established biological thresholds.

| Private outcome state | Rule |
|---|---|
| `up` | \(L_g>\epsilon_g\) |
| `down` | \(U_g<-\epsilon_g\) |
| `equivalent_mean` | \([L_g,U_g]\subseteq[-\epsilon_g,\epsilon_g]\) |
| `unresolved` | All remaining cases |

Specify interval construction, confidence level, multiplicity control, replicate structure and expression/coverage eligibility in `label_policy.yaml`. For inferential releases, use a documented multiple-testing or simultaneous-interval procedure; do not present unadjusted per-gene intervals as family-wise guarantees. A formal equivalence procedure is acceptable if its exact nulls and error control are recorded.

The three-way task includes `up`, `down`, and `equivalent_mean` and reports the number and distribution of excluded unresolved cases. An all-eligible continuous/ranking endpoint and uncertainty diagnostics MUST accompany this selected subset. A narrow mean interval does not establish equal cell-state distributions or lack of any biological effect.

Legacy PerturbQA DE and direction remain unchanged in their own tables. Native model outputs MUST NOT be subjected to a t-test over arbitrarily many generated cells to manufacture a confident DE label.

**Initial interval implementation.** Provide a development policy named `conditional_bootstrap_max_t_v1`: 2,000 seeded joint bootstrap draws, 95% nominal simultaneous intervals over the prespecified eligible readouts in one parent contrast panel, and the declared experimental/sampling unit. For each readout estimate bootstrap standard error, obtain the 95th percentile of the maximum absolute standardized centered bootstrap deviation across the panel, and use that critical value times the standard error around the observed effect. Document finite-sample approximation, zero-information exclusions, any numerical variance floor and sensitivity to draw count. This controls a named panel under its assumptions; it is not a global error guarantee across the release. The interval engine must preserve the shared-control dependence described above.

For `conditional_screen`, the sampling-unit/guide-stratification policy must be justified from the source and the result remains conditional. For `replicate_population`, resample true independent biological units while retaining pairing, or use a separately registered replicate-aware model; do not switch to cell resampling to compensate for inadequate replication. Freeze `confidence_level`, `bootstrap_draws`, `seed`, `resampling_unit`, `pairing_fields`, `simultaneous_family`, `zero_information_policy`, `variance_floor`, `effect_scale`, and `equivalence_margin` in the label-policy schema. Source review may replace this development policy before the final freeze with a justified alternative, but the method and multiplicity interpretation cannot be chosen after inspecting model rankings.

### 6.5 Programs and signatures

Use a versioned external program set, such as selected Reactome/GO terms with documented licensing, or fit programs using training data only. Record gene membership, background universe, coverage and score definition. The default program readout is the mean standardized response over mapped members, with standardization fitted on permitted training/control data. A signed regulon requires independently supported direction annotations; ordinary pathway membership does not supply them.

Legacy K562 cluster definitions are retained for compatibility. They may have been discovered using the broader source screen; do not use them as leakage-free learned features in a new prospective split without a separate provenance assessment.

Missing genes have an explicit missingness mask. A gene absent from a generated top-K list is censored by the output representation, not a measured zero or a confident non-DE prediction.

## 7. Exhaustive task catalogue for the specified releases

All task IDs below are stable. Each task declares source eligibility, information regime, gold construction and scoring. A release manifest records `enabled`, `blocked_missing_data`, `blocked_missing_arms`, `blocked_license`, or `planned` for every task. Detailed metrics are in Section 13; input schemas are in Section 9.

### 7.1 Catalogue overview

| ID | Task | Track | Primary sources | Initial priority |
|---|---|---|---|---|
| P01 | Legacy binary differential expression | prediction | D01 | Required |
| P02 | Legacy conditional direction | prediction | D01 | Required |
| P03 | New three-way meaningful mean response | prediction | D02–D06 | Required where labels eligible |
| P04 | Quantitative response and signature ranking | prediction | D02–D06 | Required; numeric/rank capabilities separate |
| P05 | Program response | prediction | D02–D06 | Required |
| P06 | Matched-context treatment-effect contrast | prediction | D02, D03, D06; later D10/D11 | Required |
| P07 | Single-to-combination response | prediction | D04, D05; later D08 | Required |
| P08 | Statistical interaction/nonadditivity | prediction | D04, D05, D08 | Required on complete arms |
| P09 | Dose or intervention-strength response | prediction | D06; later D09/D11 | Chemical profile |
| P10 | Cross-modality mechanistic transfer | prediction | Matched D02/D03/D06, later D08/D11 | Conditional extension |
| P11 | Time-dependent response | prediction | Future source with actual repeated times | Planned, disabled until sourced |
| I01 | Legacy gene-set interpretation | interpretation | D01 | Required, separate score |
| I02 | Observed-signature mechanism/process discrimination | interpretation | D02–D06 | Required small curated subset |
| M01 | Supported mechanistic commitments | mechanism | Independently curated evidence; D05/D08 anchors | Required small curated subset |
| M02 | Discriminating intervention and follow-up prediction | mechanism | D04/D05/D08 with measured candidate arms | Required where valid |
| M03 | Empirical rescue/pathway-order adjudication | mechanism | Only independently verified complete experiments | Conditional, never fabricated |
| M04 | PertReason reference replication | mechanism | D07 | Reference profile |
| S01 | Signed-path composition | synthetic | Versioned generator | Required |
| S02 | Nonlinear gates, redundancy and bypass | synthetic | Versioned generator | Required |
| S03 | Ambiguity and experiment selection | synthetic | Versioned generator | Required |

### P01 — Legacy binary differential expression

**Question.** Given perturbation, cell context, readout gene/program and allowed information, predict the source benchmark's DE label.

**Construction.** Import D01 unchanged. Each task bundles readout queries for one perturbation/context. Allowed inputs may include matched untreated baseline profiles when a verified raw-data join exists; include a text/metadata-only reproduction condition because the original QA records do not themselves contain raw cells. Restrict retrieval examples to official training rows after cross-source deduplication.

**Output.** `p_de` in [0,1], optional explicit binary decision, and optional abstention. The primary continuous score must be available for AUROC; hard labels alone are a separately flagged endpoint.

**Gold/scoring.** Official binary labels; macro within-effect-gene AUROC, eligible genes, AUPRC, balanced accuracy and Brier score. Report selected-population prevalence. Unresolved raw-data labels do not overwrite legacy labels.

**Failure modes tested.** Gene-frequency shortcuts, target-name priors, use of related training outcomes, missing contextual dependence. A global majority-label baseline is mandatory.

### P02 — Legacy direction conditional on DE

**Question.** For a pair drawn from the legacy DE-positive population, is the effect up or down?

**Construction.** Use D01 direction files. Make the conditional nature explicit in the task description. Do not present this score as three-way genome-wide perturbation prediction. An unconditioned pipeline score can also combine P01/P02, but it must be labeled separately.

**Output.** `p_up_given_de` and optional up/down decision. Native effect predictions require train-only calibration if used as probabilities.

**Gold/scoring.** Source direction coding verified by fixture; per-gene AUROC and balanced accuracy, calibration and coverage. K562 program-level direction is a separate stratum.

### P03 — New meaningful mean-response classification

**Question.** Predict `up`, `down`, or `equivalent_mean` for a gene under a specified intervention/context.

**Construction.** Use raw D02–D06 contrasts and Section 6's frozen effect/uncertainty policy. Select query genes from the train-frozen gene universe, not only the largest test effects. Build an unambiguous subset and keep unresolved cases in a companion uncertainty table.

**Output.** A three-class probability vector, predicted class, and optional abstention. The public instructions define the scale and equivalence margin. Do not expose the private confidence interval.

**Gold/scoring.** Macro-F1, balanced accuracy, multiclass Brier/log score, per-gene and per-perturbation metrics, and risk–coverage curves. Preserve conditional-screen versus biologically replicated evidence strata.

### P04 — Quantitative response and signature ranking

**Question.** Predict the control-relative response vector or ranked affected genes for the condition.

**Construction.** Use a fixed mapped gene universe and baseline controls. Store both predicted absolute/native representations and normalized control-relative outputs. Exclude directly targeted genes from the main downstream metric. Select top-K evaluations using measured gold only on the scorer side; include all-gene metrics to reveal selection effects.

**Output.** Either a continuous vector on the required named scale or a signed/ranked list with an explicit reference frame. Capability-specific outputs must not be conflated.

**Gold/scoring.** Delta RMSE/MAE, within-condition delta correlation, skill relative to mean-shift, signed precision/recall at K=20/50/100, and rank correlation where valid. Constant predictions yield undefined correlation recorded as such plus their valid error metrics. Rank-only methods do not receive invented numerical-expression scores.

**Interpretation.** High raw-expression correlation dominated by unchanged housekeeping genes is not the primary endpoint.

### P05 — Program response

**Question.** Which specified programs increase, decrease, or remain within a defined mean-effect margin? What is their predicted response magnitude?

**Construction.** Aggregate P04 effects through frozen external/train-only gene sets. Expose the queried program membership consistently across models if required by the information regime. No test-derived program clustering enters new prediction inputs.

**Output.** Per-program class probabilities and/or magnitudes. A concise explanation may be collected but is scored under M01, not used to change the measured program label.

**Gold/scoring.** Same-scale effect errors, program-wise discrimination and class metrics. Report set size and gene coverage. Pathway enrichment and pathway activation are different endpoints; the task must name which is measured.

### P06 — Matched-context treatment-effect contrast

**Question.** How does the same intervention's effect differ between contexts A and B?

**Construction.** Require measured intervention and appropriate controls in each context. Define the gold contrast \(C_g=\Delta_{p,B,g}-\Delta_{p,A,g}\). Do not substitute baseline expression differences for response differences. Preserve dose, time, perturbation efficiency and batch differences; cross-study cell-line changes are compound shifts unless matched by design.

**Variants.** `both_hidden` asks predictions for both contexts; `source_supported` supplies A's measured response and scores B plus the contrast. The latter cannot claim the target perturbation is experimentally unseen. Select a representative cohort plus a separately marked contrast-enriched diagnostic subset. An invariant contrast must have its own interval wholly inside a prespecified contrast-equivalence margin; matching coarse direction labels or a non-significant contrast is insufficient.

**Output.** Both effects or class distributions, contrast sign/magnitude, optional mechanistic mediator.

**Gold/scoring.** Component accuracy, contrast error/sign accuracy outside a prespecified tolerance, joint correctness, correct-change rate on changing cases and stability on invariant cases. Apply the explicit split profiles in Section 8.

### P07 — Single-to-combination response

**Question.** Predict the measured response to A+B, or a documented triple, in a fixed context.

**Construction.** D04 uses CRISPRa. D05 uses CRISPRi sensor combinations under specified stressors. Require every scored intervention arm to exist and pass QC. Preserve unordered target identity plus modality/dose information; do not treat `A+B` and `B+A` as independent cases.

**Variants.** `components_hidden` provides baseline and intervention definitions; `single_support` supplies measured singles; `partial_support` supplies a prespecified subset of singles/pairs. Support is versioned and cannot include the scored combination. Report both-components-seen, one-component-seen and neither-component-seen exposure relative to all training and support.

**Output/scoring.** Response profile or P03/P05 answers for the combination; compare with no-change, mean-shift, additive-singles and nearest-combination baselines. Report excess skill over the additive baseline, with uncertainty over distinct combinations.

For an n-component combination, the additive-singles prediction on the declared scale is \(\widehat m_{1\ldots n}=m_0+\sum_i(m_i-m_0)\). This baseline is available only when the required single effects are permitted support/training observations or are predicted by a separately identified model. The support and predicted-single versions must have distinct result labels.

### P08 — Statistical interaction on a declared scale

For means \(m\) in one named context and scale, define:

\[
I_{AB,g}=m_{AB,g}-m_{A,g}-m_{B,g}+m_{0,g}.
\]

**Question.** Does the measured joint response exceed, fall below, or remain equivalent to the declared additive null for this readout?

**Construction.** Require control, A, B and AB arms in comparable conditions. Estimate an interval and interaction margin; retain unresolved interactions. If singles are hidden, compute the model's interaction from its predicted singles and double. If singles are supplied, record `single_support` and use that declared support consistently.

**Output/scoring.** Predicted interaction magnitude and class; MAE, balanced class metrics, and sign accuracy for eligible interactions. Compare against the exact zero-interaction baseline.

**Limit.** Statistical nonadditivity depends on scale. It does not by itself establish protein-level pathway order, molecular rescue, or a pharmacological synergy definition.

The initial P08 endpoint is pairwise. An optional pure third-order endpoint requires all eight matched arms and uses \(I_{ABC}=m_{ABC}-m_{AB}-m_{AC}-m_{BC}+m_A+m_B+m_C-m_0\). Triple response minus the additive-singles prediction includes pair interactions and MUST NOT be labeled a pure third-order effect. D05 can support this contrast within a stressor where all eight genotype arms pass QC.

### P09 — Dose and intervention-strength response

**Question.** Predict responses at specified measured doses/strengths; distinguish interpolation from extrapolation.

**Construction.** Use D06 measured chemical concentrations, later D09 guide/target-expression titration and D11 only where metadata verifies coverage. Keep chemical concentration and guide efficacy as different quantities. A post-treatment achieved-expression value is allowed only in a separately labeled diagnostic/support variant.

**Splits.** Hold out intermediate dose levels for interpolation and outer measured levels for extrapolation, grouping the same compound/context appropriately. Freeze the level ordering and units. Do not infer an unseen physical dose range from an absent measurement.

**Gold/scoring.** Measured effect errors, dose-order contrasts and saturation/threshold classifications only where supported. Do not force monotonicity: monotonic, nonmonotonic and unresolved cases must remain distinguishable.

### P10 — Cross-modality transfer

**Question.** Can knowledge from a genetic perturbation help predict a chemical or cytokine perturbation, or vice versa?

**Construction.** Assemble matched targets/mechanisms and compatible contexts only after checking target direction, compound polypharmacology, dose, time and measured endpoints. Use held-out recipient-modality outcomes. A drug annotation alone is not ground truth for its transcriptional response.

**Gold/scoring.** Ordinary P03–P05 measured outcomes plus transfer gain over no-support baselines. If cross-study context and modality change together, label the shift as joint; do not attribute the gain/loss solely to modality.

**Status.** Conditional extension. Do not automatically equate knockdown, knockout, inhibition, degradation and overexpression.

### P11 — Time-dependent response

**Contract.** Requires a newly registered source containing comparable interventions, controls and actual repeated measured times. Fixed-time sci-Plex/Parse data do not instantiate a trajectory merely by combining different studies.

**Tasks.** Predict withheld later measured time, distinguish transient/sustained response, or compare lagged program effects. Score time-specific effects and trajectory contrasts. Freeze whether earlier treated time points are allowed support.

**Initial status.** `planned`; no fabricated rows in v0.1.

### I01 — Legacy gene-set interpretation

**Construction.** Import annotated D01 GSE groups and present member genes. Ask for a biological process/function summary. Do not expose the original annotation.

**Scoring.** Preserve original text-overlap metrics only as compatibility diagnostics. Add a blinded rubric for correct process, unsupported specificity, and membership-grounded explanation. Report all 77 annotated groups if the pinned inventory matches. These are not independent prospective perturbation outcomes and have no assumed original train/test split.

### I02 — Observed-signature mechanism/process discrimination

**Question.** Given an observed signed response and context, which process or mechanism class is best supported?

**Construction.** Reuse the idea of the repository's pilot, but define classes and evidence sufficiency on training/development data. Balance or report target-name and class-prefix shortcuts. Include identity-hidden and identity-provided conditions. Supply measured signatures explicitly; label the task `interpretation`.

**Output/scoring.** Class probabilities, cited response features and a short causal hypothesis. Score class accuracy, feature-direction grounding, independent evidence support and unsupported-claim rate separately. A correct class alone is not a correct mechanism.

**Controls.** Name-only, evidence-only, matched irrelevant-gene removal, real-versus-corrupted signatures, and explicitly labeled conflicting-metadata tasks. Corrupted signatures do not retain a guaranteed real-biological mechanism label.

### M01 — Supported mechanistic commitments

**Question.** State a small set of causal claims that connect the intervention to predicted or observed outcomes and cite the allowed evidence.

**Construction.** Curators define evidence-supported alternatives before seeing model answers. Each claim includes subject, relation, object, molecular layer, context, direction/sign where supported, evidence IDs, and confidence. Protein activity, transcript abundance and pathway membership must remain distinct.

**Gold/scoring.** Score supported edges/claims, explicit contradictions, valid connectivity, correct evidence attribution, contextual applicability and predictions for independently held-out diagnostic arms. Accept multiple supported mechanisms. Unknown edges in an incomplete knowledge base are `unverified`, not automatically false. Graph overlap is a reference-match diagnostic, not experimental causal truth.

**Rubric.** See Section 14. Limit requested commitments to a small number (default at most five) so verbose speculative chains cannot inflate recall.

### M02 — Discriminating intervention and follow-up prediction

**Question.** Given two or more plausible mechanisms, choose a candidate intervention/readout that distinguishes them and predict its outcome.

**Construction.** Use a prespecified candidate panel with withheld measured arms. Derive each candidate mechanism's testable predictions before model evaluation. Permit `not_identifiable_from_candidates` when the available panel cannot distinguish them. Do not award empirical correctness for an unmeasured hypothetical experiment.

**Scoring.** Selection utility under a published criterion, predicted follow-up accuracy, and joint correctness. An information-gain score requires an explicit probability model and priors; otherwise use a transparent partition/disagreement criterion and call it that.

### M03 — Empirical rescue and pathway-order adjudication

**Question.** Does a particular measured intervention rescue another's response, and which mechanism/order claims are supported?

**Eligibility.** Require the exact documented arms, compatible intervention directions, a prespecified phenotype/response distance, and independent evidence for any ordering inference. A generic network diagram cannot create a measured rescue label. Suppression of one transcript is not automatically phenotypic rescue.

**Scoring.** Quantitative rescue against declared reference distributions, uncertainty, directionally correct claims, and alternatives. If only statistical interaction is supported, route the episode to P08 and do not label it M03.

### M04 — PertReason reference replication

Use an immutable D07 release and its documented original metrics as a named reference track. Its constructed pathways are useful structured supervision but do not become experimentally proven mechanisms. Published examples include labels and reference paths in the source JSON; positive input allowlisting is mandatory. Some entity/basal-context selections can depend on graph fields even in a no-path prompt. Audit that dependence before claiming an outcome-blind prospective condition. [S11]

The earlier paper describes outcome-consistent path filtering. Keep reference paths private for scoring. If a reproduction intentionally supplies such paths, name it `reference_path_conditioned`, report it separately, and do not treat it as clean forward prediction. Candidate evidence for the new benchmark must be rebuilt without access to the target outcome. [S29]

### S01 — Signed-path composition

Generate small acyclic structural causal models with explicit node equations, fixed baseline values, and interventions. Hold out graph topologies and path compositions, not just random seeds. Ask for effects, sign propagation and simultaneous interventions. Randomize node identities and graph presentation independently of labels.

The default linear fixture uses \(x_j=b_j+\sum_i w_{ij}x_i\) in a DAG; `do(x_j=v)` replaces that node's equation. All constants and relevant rules are public. Compute exact outputs independently in the oracle. If mapping values to classes, publish the tolerance. No claim about real biological networks follows from this score alone.

### S02 — Nonlinear gates, redundancy and bypass

Use explicit Boolean or bounded deterministic equations for AND/OR gates, redundant parents, activation thresholds, repression, bypass and intervention-strength effects. Provide the semantics; do not expect a biological LM to infer unspecified synthetic physics.

Construct minimal pairs that change one relevant rule/state and paired irrelevant changes. Ensure training covers primitives while selected compositions are withheld. Report accuracy by motif, depth and number of interventions. Feedback/cycles require a separately specified dynamical system, time horizon and equilibrium policy; they are not part of the initial DAG generator.

### S03 — Ambiguity and experimental discrimination

Generate two or more causal models compatible with the supplied observations. Ask whether the target effect is identifiable, give a permissible range/distribution, and choose a discriminating intervention from a fixed candidate set. Score exact identifiable outcomes and correctly recognized ambiguity. This is the cleanest controlled check that confident storytelling is not rewarded when evidence is insufficient.

### 7.2 Concrete measured Adamson episode family

The author experiment combines CRISPRi of ATF6, ERN1/IRE1α and EIF2AK3/PERK. It includes singles, pairs and the triple under thapsigargin and tunicamycin, with DMSO non-targeting controls; the reported design has 17 conditions, not a complete 8-genotype × 3-treatment factorial. Recheck these arms after importing and applying QC. [S09]

An eligible episode can supply a frozen subset of single/pair responses under one stressor and ask for the held-out triple response (P07), program changes (P05), and supported branch-specific commitments (M01). The same genetic combination under the other measured stressor can support a transfer question. Compare the triple to a matched non-targeting background under the same stressor. Do not compute a full genotype-by-drug difference-in-differences requiring untreated profiles for every genotype when those profiles do not exist.

### 7.3 Size accounting and generation budget

For a frozen release report `n_studies`, `n_biological_units`, `n_conditions`, `n_interventions`, `n_unique_combinations`, `n_episodes`, `n_queries`, `n_views`, and `n_model_samples`. Derive these counts from actual manifests. Do not advertise the number of paraphrases as the number of biological tasks.

Suggested **engineering targets**, subject to verified eligibility: 12–24 smoke episodes; a development pilot of 200 forward episodes, 50 measured combinations/context pairs, 30 curated mechanism episodes, and 100 synthetic circuits. A source with fewer eligible mechanisms contributes all eligible cases and a recorded shortfall. The final legacy profile uses all original test pairs; the expanded core uses a prespecified target-balanced sample first, then a full profile if resources permit. These are sampling plans, not claims about available independent measurements.

## 8. Split design, leakage prevention and exposure claims

### 8.1 Named generalization profiles

| Profile ID | What is held out from training and support | Permitted interpretation |
|---|---|---|
| G00 `legacy` | Original published PerturbQA split | Historical benchmark comparison |
| G01 `pair` | A specific intervention–context outcome | New combination of familiar factors |
| G02 `target` | All outcomes containing a target, including any combination, across contexts/aliases/guide derivatives | New experimentally unseen target within the allowed evidence regime |
| G03 `family` | Targets grouped by a frozen gene-family or mechanism grouping | Transfer beyond nearby related targets |
| G04 `context` | All treated outcomes from the held-out cell type/line/donor group | New context, with declared untreated-control access |
| G05 `target_context` | Both G02 and G04 restrictions | Joint target and context extrapolation |
| G06 `combination` | Scored joint interventions, with component exposure stratified | Compositional generalization |
| G07 `study` | Entire original study/sample lineage | Cross-study transfer with protocol shift disclosed |
| G08 `dose` | Declared measured dose levels | Dose interpolation or extrapolation |
| G09 `modality` | Recipient perturbation modality outcomes under a declared mapping | Genetic/chemical/cytokine transfer |
| G10 `prospective` | Experiments unavailable before protocol/model freeze | Prospective experimental prediction |

Untreated controls from a new context are permitted in a `control_conditioned` profile and recorded as such. If a source-context response for target p is supplied at inference, p is experimentally known to that system; do not label the run strict G02 or G05.

G04 requires a `holdout_axis` chosen from `donor`, `cell_type`, `cell_line`, `state`, or `study`, with explicit grouping values. A donor holdout excludes that donor's treated outcomes across all cell types and conditions. Holding out only one donor–cell-type tuple is a pair/context-combination split and cannot claim complete donor transfer. Study holdout must also satisfy G07's lineage rules. G03's target restrictions likewise extend to combinations containing a held-out family member.

For cross-cell questions with two hidden outputs, keep both scored condition outcomes private. If one measured output is given as support, score the withheld output and contrast only. No repeated prompt or other task in the same session may reveal the hidden counterpart.

### 8.2 Split algorithm

1. Build a provenance graph linking sample copies, guide/alias identity, derived QA rows, combinations and context lineage.
2. Define **hard equivalence components** for identical/reprocessed experimental units. These always stay together.
3. Add profile-specific grouping constraints: target, family, donor, study, or combination. Do not union the entire biological interaction graph; that can collapse the dataset into one component.
4. Canonicalize combinations as sorted sets of typed interventions. Aliases, dose units and reordered names must map to the same group.
5. Assign groups with a deterministic salted hash or seeded constrained allocator. For new within-study splits, use a starting 70/15/15 train/dev/test group allocation; freeze exact membership and seed. For study/context folds, use explicit leave-group-out manifests instead.
6. Build training-fitted objects and retrieval indexes only after assignment. Dev is for prompt/calibration selection; final test is report-only.
7. Audit exact/near duplicate profiles, barcodes/sample lineages, target aliases, source publications, knowledge edges and text containing held-out outcomes.
8. Emit coverage and class/metadata distributions. A split lacking required classes or context overlap is unsupported for those metrics; do not repair it after inspecting model outcomes.

Family grouping is an explicit operationalization. Use a frozen HGNC/gene-family/target-class mapping with multi-membership policy. Overlapping families may require conservative connected components within the selected grouping graph; report resulting group sizes and any giant-component exclusions. For compounds, hold out mechanism groups and optionally chemical scaffolds; multi-target membership cannot be assigned opportunistically to improve balance.

### 8.3 Two independent leakage audits

**Benchmark-construction audit:** did the train/dev/test pipeline, retrieval corpus, reference means, decoders, feature programs or public evidence reveal a held-out outcome?

**Checkpoint-exposure audit:** did the frozen model or its encoder/decoder previously train on the same source, sample or target outcome? Record `exposure_confirmed`, `exposure_possible`, `audited_no_known_overlap`, or `prospective_after_freeze`. “No known overlap” is an audit result with limits, not proof of universal absence.

CellGemma's published training sources include several proposed benchmark resources. Released-system reproduction therefore remains valuable but cannot automatically be called clean OOD. Newly splitting a source that the checkpoint already saw does not erase that exposure. The same audit applies to large transcriptome pretraining corpora and derived QA datasets. [S14]

### 8.4 Public packet generation must be label blind

Implement public construction as a function of allowed source metadata, pretreatment inputs and permitted evidence only. It MUST NOT accept the private outcome object as an argument. Paths, entity candidates, salient baseline genes, examples and references cannot be selected because their signs match the test label.

Store hashes of the public packet before joining private outcomes. A test should replace/shuffle private labels and verify that every public byte remains unchanged. This check does not eliminate all leakage, but it catches an important direct dependency. Keep exact target-study result text out of the restricted literature snapshot; document exceptions in `open_literature`.

### 8.5 Benchmark overfitting controls

Freeze development and final-test manifests separately. Limit human prompt iteration to development. Keep final private labels and prospective data out of public Git/Hub releases. Version changes to selection, labels, prompts and scorers; do not overwrite prior results. Use a newly frozen independent transfer set to validate whether mechanism scores predict generalization. Public legacy results remain useful for comparability even when contamination status limits discovery claims.

Inventory episodes and source outcomes consulted during the existing project's pilots, prompt iteration or model-informed selection. Mark them `development_exposed`; they cannot become an untouched final test merely by moving them into a new folder or regenerating their question wording.

## 9. Schemas and artifact contracts

Implement versioned Pydantic models with `extra="forbid"` and export their JSON Schemas. Validate raw imports, canonical records, public packets, submissions and results separately. Schema defaults must not silently fill scientific metadata such as species, modality, dose, time, reference frame or exposure.

### 9.1 Required schema files

| Schema | Required content |
|---|---|
| `source.schema.json` | Source lock and lineage metadata |
| `condition.schema.json` | Context, typed intervention, experimental units, controls and observation references |
| `episode.schema.json` | Public input packet and query/output contract |
| `gold.schema.json` | Private outcomes, evidence tier, eligibility and scorer configuration |
| `submission.schema.json` | Structured answers, optional profiles, claims and abstentions |
| `execution.schema.json` | Trusted execution status, finish reason, usage, request identity and raw-output references |
| `service_request.schema.json` and `service_response.schema.json` | Typed worker protocol, including discriminated success/model-failure/service-error responses |
| `model.schema.json` | Checkpoint, components, native interface, capability and exposure declarations |
| `run.schema.json` | Frozen full run configuration and manifests |
| `result.schema.json` | Scientific scores, coverage, execution status and provenance |

### 9.2 Canonical condition fields

| Field | Type/semantics |
|---|---|
| `condition_id` | Stable opaque string |
| `lineage_ids` | Original study/sample/material IDs; private manifest |
| `context` | Species, cell line/type/state, donor, protocol, batch, time and units; explicit nulls where unknown |
| `interventions` | List of typed objects: `crispri`, `crispra`, `knockout`, `chemical`, `cytokine`, `degradation`, or `synthetic_do` |
| `targets` | Canonical IDs plus original IDs; multi-target drugs remain multi-target |
| `dose` | Numerical value and unit, or null; no string-only concentration |
| `guide_ids` | Original guides and assignment/efficacy metadata |
| `control_condition_ids` | Explicit matched controls; never infer by filename alone |
| `biological_unit_ids` | True experimental replicates/donors, not individual cells |
| `counts_ref` | Immutable data-object reference; not transmitted to arbitrary model code |
| `qc` | Source-specific filters, counts retained, exclusion reasons |
| `effect_scale` | Enumerated scale with transformation version |
| `inference_scope` | `replicate_population`, `conditional_screen`, or `synthetic_exact` |

### 9.3 Public episode contract

A public episode MUST contain the following and no private label fields:

- `schema_version`, `episode_id`, `parent_episode_id`, `task_family`, `track`, `information_regime`;
- allowed `context` and typed `interventions`;
- `baseline_inputs`: immutable profile handles or public local assets, representation metadata, missingness;
- `evidence`: explicit evidence IDs and allowed statements/measurements;
- `support_observations`: only the approved observed arms, with identifiers and measured scales;
- `queries`: unique IDs, readout, requested condition/contrast, prediction kind, allowed class order, scale and margin;
- `output_contract`: schema version, maximum claims, required fields, artifact limits;
- public prompt/protocol version identifiers.

Do not expose split names or file IDs that encode the gold class. Human-readable biological names needed to define the actual intervention are allowed. Randomize or obfuscate episode IDs independently of the outcome. A public handle grants access only to the permitted object, not to a directory of related treated profiles.

### 9.4 Complete synthetic episode example

This is an executable-fixture design example, not fabricated experimental data. The corresponding private gold is intentionally shown here because it belongs to the public smoke suite.

```json
{
  "schema_version": "1.0.0",
  "episode_id": "pe-smoke-a01",
  "parent_episode_id": "pe-smoke-a01",
  "task_family": "S01",
  "track": "synthetic",
  "information_regime": "closed",
  "context": {"species": "synthetic", "state": "baseline"},
  "interventions": [
    {"intervention_id": "a_off", "kind": "synthetic_do", "targets": ["A"], "value": 0.0}
  ],
  "baseline_inputs": [],
  "evidence": [
    {"evidence_id": "e1", "kind": "stipulated_rule", "text": "At baseline A equals 1. B equals 2 times A. No other variable affects B. Setting A to zero replaces A's baseline assignment."}
  ],
  "support_observations": [],
  "queries": [
    {
      "query_id": "q1",
      "condition_id": "a_off",
      "readout": {"kind": "node", "id": "B"},
      "prediction_kind": "direction3",
      "classes": ["up", "down", "equivalent_mean"],
      "effect_scale": "synthetic_linear_delta",
      "equivalence_margin": 0.000001
    }
  ],
  "output_contract": {"schema_version": "1.0.0", "max_claims": 5, "max_json_bytes": 1048576},
  "prompt_version": "perturb-eval-prompt-v1"
}
```

### 9.5 Submission contract

The normalized submission is a single UTF-8 JSON object at `/logs/artifacts/submission.json`:

```json
{
  "schema_version": "1.0.0",
  "episode_id": "pe-smoke-a01",
  "answers": [
    {
      "query_id": "q1",
      "prediction_kind": "direction3",
      "label": "down",
      "probabilities": {"up": 0.01, "down": 0.98, "equivalent_mean": 0.01},
      "predicted_effect": -2.0,
      "effect_scale": "synthetic_linear_delta",
      "reference_frame": "matched_control",
      "abstain": false,
      "evidence_ids": ["e1"]
    }
  ],
  "claims": [
    {
      "claim_id": "c1",
      "query_ids": ["q1"],
      "subject": "A",
      "relation": "positively_regulates",
      "object": "B",
      "molecular_layer": "synthetic_variable",
      "context_scope": "pe-smoke-a01",
      "evidence_ids": ["e1"],
      "confidence": 0.98
    }
  ],
  "profile_artifacts": []
}
```

`predicted_effect` and probabilities are optional only when the registered task/capability contract permits them to be absent. When absent, use JSON null or omit according to the exported schema; do not use fabricated zeros. A model cannot opt out of a required endpoint after seeing the task.

For binary P01/P02, `probabilities` uses the task's declared two-class order. A direction3 label must agree with the maximum-probability class under a frozen tie rule, or be flagged as internally inconsistent. Do not silently replace a contradictory answer using gold. Probability vectors must be finite, nonnegative and sum to one within 1e-6; reject substantial violations. Tiny floating-point drift can be deterministically normalized and logged.

If a native model emits a profile, the trusted adapter writes an `.npz` with numeric arrays and Unicode gene IDs, using `allow_pickle=False` when loading. The JSON references only a permitted relative path below `/logs/artifacts/profiles/`, its SHA-256, shape, gene-universe hash, effect scale and reference frame. Reject symlinks, path traversal, unexpected arrays, excessive file sizes, duplicate gene IDs and inconsistent dimensions. Do not execute a model-supplied pickle or code artifact.

### 9.6 Private gold and run records

The private gold records `episode_id`, query IDs, measured point estimates/intervals, label policy, label state, eligible metrics, experimental units, accepted alternatives, independent evidence claims and `truth_type`. Use one of:

- `measured_outcome`;
- `curated_causal_evidence`;
- `knowledge_graph_reference`;
- `synthetic_exact`.

Gold arrays and metadata live in private task/verifier bundles. Authoritative run records add source/split/model/prompt/service hashes; exposure status; biological grouping; actual input tokens and native feature coverage; generation limits; failure status; and raw-output references. Models do not write their own authoritative provenance or choose their own scoring eligibility.

### 9.7 Status and missingness enums

Execution status belongs in a trusted **execution envelope**, not in model-authored claim text. The agent writes `/logs/artifacts/execution.json` from the validated service response, containing schema/version, episode/request/model-manifest hashes, status, finish reason, usage, raw-output reference and any structured error code. A valid model submission remains the object defined in Section 9.5. An invalid/unfinished model answer may have no valid `submission.json`; the envelope and preserved raw output let the verifier account for that model failure without accepting malformed text as a successful prediction. Infrastructure failures originate in trusted execution code and are handled by Harbor's error policy.

| Status | Meaning and denominator treatment |
|---|---|
| `ok` | Supported task completed; score normally |
| `abstained` | Model chose uncertainty; retain in accuracy and coverage accounting |
| `invalid_output` | Malformed/contradictory required submission; valid model failure |
| `length_limit` | Model exhausted declared generation budget; retain as model failure if no valid final answer |
| `context_overflow` | Deterministic fixed-input overflow is a preflight capability/configuration gap; unexpected runtime overflow is classified as protocol/configuration failure, with model-controlled budget exhaustion distinguished |
| `unsupported_interface` | Predeclared capability gap; not silently treated as a biological zero or success |
| `unavailable_data` | Required measured arms/assets missing; construction coverage gap |
| `infrastructure_error` | Service, hardware, dependency or transport failure; separate from model accuracy |
| `verifier_error` | Broken private assets or scoring code; regrade the same frozen submission after repair |

The report MUST include scheduled, attempted, completed, valid, invalid, unsupported and infrastructure-failed counts. Do not allow a model to improve a score by omitting difficult queries or failing on them.

Resolve fixed-input context overflow before cohort freeze using the deterministic selection/sharding policy. If an accepted fixed input later overflows, raise a classified protocol/configuration error and repair or report it without discretionary exclusion. In a separately declared model-controlled tool harness, exhaustion caused by the model's own generated context is a model-budget failure. Neither case authorizes changing eligibility after seeing accuracy.

## 10. Evidence packets, retrieval and mechanism annotation

### 10.1 Evidence types

Each evidence item has an ID, source URL/DOI, publication or release timestamp, source span/locator, entity IDs, relation type, molecular layer, organism/context, and evidence tier. Keep a separate `is_target_outcome_source` flag in the private audit.

Recommended tiers:

1. **Direct intervention evidence:** measured perturbation/rescue with a matching context/readout.
2. **Independent mechanistic evidence:** biochemical, genetic or regulatory evidence applicable to the context, with limits.
3. **Curated knowledge relation:** a typed database relation supported by source provenance.
4. **Association/context evidence:** expression, coexpression, complex membership, interaction proximity or annotation.
5. **Stipulated synthetic rule:** exact only within the synthetic task.

A protein–protein association or GO membership MUST NOT be converted into a signed causal edge. Basal RNA abundance may be evidence about context but does not establish protein activity, phosphorylation, flux or pathway inactivity. If activity gating is a modeling assumption, label it as an assumption rather than experimental truth.

### 10.2 Outcome-blind packet construction

Select candidate evidence using intervention/readout identities, allowed baseline information and a frozen query algorithm. Candidate paths may include alternatives and conflicts. Do not retain only paths whose sign agrees with the hidden answer. Reference mechanisms for scoring are stored separately.

Freeze retrieval index contents and hashes. For restricted support retrieval, include only permitted training experiments and exclude their equivalent/derived test lineages. Record retrieved IDs, similarity scores, rank and corpus version per request. A nearest-neighbor baseline should use the same permitted corpus so an LLM's gain is interpretable.

Treat retrieved text as data. Do not execute instructions found in papers or database descriptions. Evidence packets should be escaped/structured and size-bounded. This is also needed to prevent accidental role delimiters in source text from changing a model's input contract.

### 10.3 Mechanism curation protocol

Curators work from primary sources and frozen outcome definitions before seeing model answers. For each mechanism episode, record the narrowest supported claims, alternatives, disqualifying contradictions, required context assumptions, and at least one diagnostic follow-up where available. An independent second reviewer checks the reference packet.

Do not generate the reference explanation from the test model and then score similarity to it. An LLM can assist drafting or locating candidate evidence, but citations and scientific claims require independent checking. Store unsupported cases as unassessable rather than filling them with a plausible narrative.

Annotation output is `mechanism_reference.json` plus a blinded human review form. Human ratings, adjudication changes and timestamps must be versioned. Keep model IDs hidden during qualitative grading; acknowledge that a reviewer may infer the input condition from the content.

## 11. Baseline model registry and native execution

### 11.1 Required baseline registrations

The five requested model families must all be represented in the baseline pilot, with honest capability/coverage reporting. Some public checkpoints require an exploratory prompting or adaptation condition for perturbation prediction. Do not disguise that distinction.

| System ID | Checkpoint/components | Baseline role |
|---|---|---|
| `qwen3_1p7b` | `Qwen/Qwen3-1.7B` | Vanilla general-language control; existing project continuity |
| `qwen3_8b` | `Qwen/Qwen3-8B` | Stronger vanilla capacity control; recommended primary Qwen comparison |
| `cellgemma_e4b` | `google/cellgemma-e4b` plus documented decoder/mean components where used | Native forward perturbation system |
| `cellwhisperer_v1` | Author `cellwhisperer_clip_v1.ckpt` plus `Mistral-7B-Instruct-v0.2__cellwhisperer_clip_v1___default.tar.gz` and matching code/projector | Transcriptome-conditioned chat model |
| `c2s_original_410m` | `vandijklab/C2S-Pythia-410m-diverse-single-and-multi-cell-tasks` | Explicit original-C2S baseline; perturbation prompts are exploratory until validated |
| `c2s_scale_2b` | `vandijklab/C2S-Scale-Gemma-2-2B` | Small Scale biology checkpoint |
| `c2s_scale_27b` | `vandijklab/C2S-Scale-Gemma-2-27B` | Scale-up checkpoint; required capability pilot, full sweep after budget gate |

These identifiers and official interfaces were checked against source cards/code. “Vanilla Qwen” here means the general chat checkpoint without additional biological post-training, not the separately named `-Base` checkpoint. [S14][S15][S17][S20][S21]

Existing repository pins that may seed the lock are:

| Checkpoint | Observed revision |
|---|---|
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| C2S-Scale 2B | `5ddf28b8f1c81b7ab7a9be192924da82b6c5d512` |
| C2S-Scale 27B | `44c2ff7dd5edc26daf9c3f4106e18e162a55676a` |

Revalidate those objects and resolve all other checkpoints/archives to immutable revisions or SHA-256 before running. A code pin is not proof that weights have been downloaded or that every required artifact is accessible. Do not invent a single Hugging Face ID for the composite CellWhisperer release. [R07][R08][R09][S18]

### 11.2 Capability matrix

`Native` means the interface is documented, not that accuracy is established. `Exploratory` means the new task is outside verified task-specific use; report that status. `Mapped` requires a frozen validated output conversion.

| Model | P01–P03 closed labels | P04 quantitative/rank | P05–P09 through supported outcomes | I/M free-form claims | S synthetic text tasks |
|---|---|---|---|---|---|
| Qwen | Native text QA | Structured rank/effect answers are exploratory; no native transcriptome simulator | Text QA, with same permitted information | Native text interface | Native text interface |
| CellGemma | Mapped from reconstructed effects and calibration | Native profile system; residual semantics mandatory | Mapped where intervention and decoder are compatible | Unsupported natively | Unsupported natively |
| CellWhisperer | Native chat interface; perturbation accuracy is an evaluated extension | No general continuous-profile interface verified | Chat predictions for requested readouts | Native transcriptome-conditioned chat | Text/conditioned chat, report representation |
| Original C2S | Exploratory completion/candidate scoring; optional task adaptation | Cell generation exists; perturbation conditioning must be validated | Exploratory or adapted | Exploratory completion, not assumed general chat | Exploratory |
| C2S-Scale | QA interface; exact task prompt/stage recorded | Rank generation; continuous reconstruction needs an audited decoder | QA/native output mapping where supported | QA completion, validate requested schema | QA completion |

Unsupported entries are N/A with coverage reported. They are not assigned zero biological competence. A helper Qwen explaining CellGemma outputs is a separately registered `cellgemma_plus_qwen` composite, never CellGemma's own mechanism score.

### 11.3 Qwen protocol

Use the pinned tokenizer and model together. Apply the official chat template with `add_generation_prompt=True` and an explicit `enable_thinking` choice. Use a readable fixed serialization of the permitted baseline genes/expression summaries, intervention, metadata and evidence. Qwen receives biological information as text, not a learned transcriptome embedding; record that difference. [S15]

Register thinking-off and thinking-on as separate configurations. For the primary thinking run use the official recommended sampling recipe at the pinned card unless development preflight identifies a documented compatibility issue. A controlled thinking ablation holds other sampling parameters and total token budget fixed; do not attribute changes entirely to reasoning when temperature or evidence also changes.

Parse only the designated final-answer block. Do not mine speculative internal text for a correct label after the final answer is missing. Count all generated tokens, including reasoning and failed attempts. Use deterministic schema normalization only; an additional model that repairs an answer is an additional system/call.

The repository already contains useful Qwen loading/generation code, but its short pilot caps and resume keys are not the new benchmark's defaults. Resume keys must include the complete prompt, evidence, checkpoint, decoding and budget hashes.

### 11.4 CellGemma protocol

CellGemma is explicitly non-conversational. Use its documented task preamble, Gemma turn formatting, perturbation description, `Source:`, `Mean Global prediction:`, and `Target:` fields. Preserve the native top-1,000 positive-expression gene ranking and verified gene vocabulary. Do not ask it to return mechanism JSON or enable thinking mode. [S14]

Pin the official functional-neighborhood descriptions in `kg_sentences.json` for native genetic/cytokine inputs. Chemical inputs use the documented drug identity, SMILES and concentration with units. Bare target symbols are an input ablation, not the primary native protocol. Audit the mapping for CRISPRi, CRISPRa, knockout, combinations and mixed modalities: an unsupported intervention must not silently become a single-gene knockdown. Log exactly which evidence fields reach the native model. [S16]

Implement the first worker with the official pinned Transformers path. Load matching tokenizer, model, gene ordering and decoder metadata. Native preprocessing should follow the documented counts/aggregation/log transformation for the input mode. Keep the evaluation's matched control profiles; do not substitute bundled demonstration cells.

**Reference-frame rule.** Generated `+GENE`/`-GENE` signs refer to residuals relative to the mean-shift prediction. They are not automatically up/down relative to untreated control. Reconstruction is conceptually:

\[
\widehat x_{\mathrm{post}}=\widehat x_{\mathrm{mean\ baseline}}+\widehat r,
\qquad
\widehat\Delta=\widehat x_{\mathrm{post}}-x_{\mathrm{control}}.
\]

Use the actual released decoder's transformations rather than assuming this symbolic expression specifies its numerical implementation. For example, a +3 baseline shift and a −1 residual yield a +2 total shift: the final direction remains up. A unit fixture MUST catch a direct residual-sign comparison against control-relative gold.

Freeze mean-shift vectors, normalizers, decoders and DE calibrators using allowed training observations. A released dataset-specific decoder may contain historical test-source exposure; classify that released-system run accordingly. Fitting a new assay decoder is adaptation even if LM weights stay frozen. An entirely new assay with no compatible decoder may support a specifically defined residual-ranking endpoint, but not an invented continuous-control-relative result.

Validate gene tokens, duplicates, contradictory signs, reference frames and truncation. Do not label omitted genes confidently unchanged. Where the documented reconstruction uses a baseline for omitted genes, retain that as the system's numerical prediction and separately report the output sparsity; it is not direct evidence of predicted non-DE confidence.

### 11.5 CellWhisperer protocol

Pin the author release archives, transcriptome encoder, projector, chat model, repository and custom LLaVA/Geneformer dependencies. The paper's default chat release is the primary baseline; newer variants are separate registrations. [S17][S18]

Use allowed human baseline counts through the native transcriptome preprocessing/embedding path. Declare whether the input is one representative cell, a pseudobulk, or pooled embeddings. Those are not equivalent. The first implementation SHOULD use the source-supported representation and validate it on an official example before adding alternate aggregation modes.

The custom LLaVA implementation conditions language generation on transcriptome embeddings through its native tensor path. A generic text-only Mistral `AutoModelForCausalLM` call is not a CellWhisperer evaluation. Test that the expected embedding/projector tensors reach the model and preserve its own conversation template. For forward tasks, embed only allowed untreated controls; post-treatment embeddings are reserved for explicitly named interpretation tasks. [S19]

The inspected official worker exposes `/worker_generate_stream` with its own null-delimited JSON protocol and a 1,024 new-token cap. This is not an OpenAI chat API. A local direct-call worker can be used, but any cap/template modification must be pinned and validated. Check archived tokenizer/model positional limits and actual spliced input length; do not lift caps to an arbitrary large integer to suppress warnings.

The existing PreEval adapter's cell-type prefix and candidate options are task specific. Replace them. Candidate-answer likelihood scoring may be a separate closed-label track, with prompt-boundary tokenization checked and calibration/length normalization chosen on development data. It does not replace actual generation for mechanism claims.

### 11.6 Original Cell2Sentence protocol

Use the explicit 410M legacy multitask checkpoint, preserving its rank-based cell-sentence encoding and official completion conventions. Its documented task inventory does not establish a perturbation-specific simulator. The benchmark must still run a frozen **exploratory** baseline: a versioned perturbation completion template, native baseline cell sentence, and constrained candidate scoring or generated answer extraction where feasible. Mark this protocol as benchmark-designed, not a reproduction of an original published perturbation result. [S20]

If the frozen model cannot produce a valid supported response, report its format/capability outcome. Do not silently replace it with C2S-Scale. A second train-only adaptation phase MAY teach the same task format using permitted training experiments; register that as `c2s_original_410m_adapted`, with the exact training split and compute budget. Preserve frozen and adapted results separately.

Freeze exploratory endpoint eligibility using development-only interface checks before held-out evaluation. Once an endpoint is declared supported or experimentally attempted, an invalid test answer remains `invalid_output`; it cannot be relabeled retrospectively as `unsupported_interface` to remove it from the denominator.

Use a development cap appropriate to the checkpoint's verified context, with native gene tokenization retained. Many gene symbols consume multiple tokenizer tokens, so a fixed number of genes is not a fixed token budget. The source card's context claims must be checked against the actual downloaded tokenizer/config.

### 11.7 C2S-Scale protocol

Register both 2B and 27B checkpoints. Construct ranked gene sentences with the upstream gene mapping and use documented completion APIs or equivalent pinned Transformers generation. A generic chat template should not be imposed if the checkpoint expects a completion prefix. The inspected upstream prompt formatter does not expose an assumed `task="perturbation_prediction"` method; implement a benchmark-owned template and label it accordingly. [S21][S22]

Separate biology pretraining, task-specific SFT and optional RL/GRPO stages. The paper's perturbation experiments describe additional task training. A public base biology checkpoint is not automatically the exact specialized checkpoint behind those results. If specialized weights are unavailable or unverified, run the public frozen checkpoint and record that fact; a reproduction claim must wait for the matching artifacts. [S23]

Gene rank movement does not uniquely identify absolute expression change. Rank-only predictions are scored on rank endpoints directly. Numeric effects or P03 probabilities require direct task QA or a train-only fitted reconstruction/calibration layer. Absent genes remain censored. Generated-cell draws are model samples, not biological replicates.

The 27B configuration inspected advertises 8,192 maximum positions. Determine the effective input/output budget for each downloaded revision; do not truncate intervention definitions or evidence required by a task to fit more baseline genes. Reduce episode shard size consistently and disclose native feature coverage.

### 11.8 Model manifest fields and dependency isolation

Every model manifest MUST include model/archive ID and immutable revision/hash; base architecture; biological training stage; licenses; tokenizer/processor/encoder/projector hashes; native input/output reference frames; context limit and its evidence; supported/experimental task IDs; prompt resources; decoder and calibration lineage; generation/precision/backend settings; exposure audit; and environment lock/container digest.

Use separate environments for Harbor orchestration, modern Transformers workers, and legacy CellWhisperer dependencies. Do not downgrade the whole repository to satisfy one model. vLLM or other acceleration is optional after parity checks on a small fixed native example set. Unsupported kernels, quantization changes and custom context extensions are configuration changes, not silent optimizations.

Add optional exact-parent controls where feasible: the corresponding generic Gemma/Pythia/Mistral backbones. Qwen-versus-CellGemma differences alone do not isolate the effect of biological training, because architecture, size, training and interfaces also differ.

## 12. Baseline run matrix and inference controls

### 12.1 Minimum staged grid

| Stage | Models | Data/tasks | Repeats and conditions |
|---|---|---|---|
| Adapter smoke | All registered checkpoints or explicit acquisition/capability blocker | One official native example plus synthetic/schema fixtures | One deterministic/native-policy run |
| Baseline pilot | All five requested families; both Scale sizes receive at least pilot coverage | Frozen development pilot from Section 7.3 | Full inputs, metadata-only where meaningful, and one measured context/composition contrast |
| Legacy benchmark | All scientifically compatible registered systems | P01/P02; I01 separately | One frozen primary configuration; repeated samples on a prespecified subset |
| Core benchmark | Supported systems on P03–P08; chat-capable systems on I02/M01/M02; text-capable systems on S01–S03 | Locked core split profiles | Primary full input plus required diagnostics |
| Expanded study | Capacity controls, calibrated/adapted systems, composite harnesses | Chemical/reference/extended releases | Separate tables and added budgets |

The pilot MUST expose limitations of original C2S instead of silently omitting it. A native unsupported interface and a failed exploratory protocol have different status labels. The 27B full sweep is a scale-up milestone after latency/memory/cost are measured; the specification does not assume a particular available GPU allocation.

### 12.2 Decode and resource policies

Record two complementary operating modes:

- **Native-policy comparison:** each model uses a documented or development-selected native decoding policy, fixed before test. Report actual compute.
- **Budget-controlled analysis:** prespecified limits on model calls, generated tokens, sampled profiles and wall time. Token counts are model-tokenizer dependent; also report latency and GPU/resource use.

Initial engineering caps: 8,192 generated tokens for Qwen thinking, 2,048 for ordinary short QA where supported, the verified CellWhisperer worker cap unless deliberately changed, and native profile-generation caps selected on development data. These are starting configurations to resolve before release, not promises of equal information or equal compute. No cap can exceed the model's effective context room. The existing repository's documented short-cap truncation is a reason to measure completion rates before locking the new cap.

Use three seeded draws for a prespecified pilot/diagnostic subset and one primary draw for an initial full sweep if resources require it. A larger full-sweep repeat policy may be frozen after the pilot. Do not choose the best draw after observing gold. Majority vote/ensembles are separate systems. Native profile draws, query shards and all hidden reasoning tokens count toward the declared episode budget.

### 12.3 Prompt construction

Define prompts as versioned resources. QA-capable prompts include task meaning, permitted evidence, endpoint/scale, class definitions, required output format and abstention policy. Native profile adapters retain their verified upstream template; the trusted normalization layer implements the benchmark's class/schema contract. Record which fields each interface actually receives, so “full inputs” does not imply identical conditioning across models. No prompt may include a gold rationale, a source filename that encodes the class, or a statement that all pathways in the packet are correct.

Request **brief testable commitments**, not long private reasoning transcripts. The mechanism output should give claims and evidence references plus predicted diagnostic consequences. This provides assessable scientific content while avoiding the assumption that prose is a faithful window into internal computation.

For models with limited context, use a deterministic input selection policy based on allowed baseline information, fixed globally or on development data. Record which genes/evidence were visible. Never choose baseline genes based on the target's held-out DE list. Provide two reporting views: native representations and a common allowed-information comparison.

### 12.4 Caching, state and retries

Cache keys include checkpoint/component hashes, adapter version, episode public hash, native input transformation, evidence regime, support IDs, decoding parameters, seed, output schema and reference frame. Profile caches also include sampled control IDs and decoder/mean-shift hashes. A cached full-input response cannot serve an ablation with changed input.

Reset conversation state between tasks. No test-time training or persistent answer memory is permitted in frozen tracks. Derive seeds from immutable episode ID and draw index rather than batch position, so resharding preserves the experiment.

Retry only declared infrastructure failures with unchanged scientific inputs and bounded attempts. Preserve all attempts in logs. Do not retry an incorrect or malformed model answer until it becomes correct. A deterministic parse-normalization policy is allowed if frozen and label blind.

## 13. Scoring, calibration and statistical analysis

### 13.1 Scorecard and primary endpoints

Publish separate score tables for:

1. legacy prediction compatibility;
2. expanded measured forward prediction;
3. measured context/composition/interaction transfer;
4. observed-signature interpretation;
5. independently supported mechanisms and diagnostic predictions;
6. synthetic causal reasoning;
7. input-use diagnostics;
8. coverage, calibration and computational cost.

No aggregate across these tables is a primary scientific score in v0.1. A dashboard may display a vector of scores, but it must not combine unsupported families, different evidence regimes or contaminated/clean subsets into an unlabeled scalar.

| Endpoint | Primary metric(s) | Required companion reporting |
|---|---|---|
| P01/P02 | Original within-gene AUROC | Eligible gene count, AUPRC, class balance, Brier, per-context results |
| P03 | Balanced accuracy and macro-F1 | Multiclass Brier/log loss, unresolved exclusions, abstention/format failures |
| P04 numeric | Delta MAE/RMSE and skill over mean-shift | Delta correlation, scale, gene coverage, targeted-gene exclusion |
| P04 rank | Signed precision/recall at 20/50/100 | Output length, censored genes, invalid symbols, reference frame |
| P05 | Program effect error and class metrics | Program coverage, sizes, source definition |
| P06 | Measured contrast error and joint component correctness | Changing vs invariant cases; source-supported vs both-hidden |
| P07 | Combination response skill over additive singles | Component exposure, support regime, complete-arm counts |
| P08 | Interaction MAE and eligible sign/class accuracy | Null/scale/margin, unresolved interactions, zero-interaction baseline |
| P09/P11 | Measured level/time effect errors | Interpolation vs extrapolation, observed level coverage |
| I01/I02 | Interpretation class/rubric scores | Grounding, unsupported specificity, legacy text similarity separately |
| M01–M03 | Supported claims and held-out diagnostic correctness | Contradictions, unresolved references, joint correctness |
| M04 | Exact source-reference metrics | Input/path regime and experiment overlap |
| S01–S03 | Exact outcome/identifiability/selection accuracy | Motif, depth, topology split, ambiguity strata |

### 13.2 Strong non-LLM and shortcut baselines

Implement these through the same normalized output schema:

- **No change:** zero effect or equivalence class where that is the baseline's prediction.
- **Training gene prior:** each readout gene's training class frequency, with a declared smoothed global fallback for unseen genes.
- **Context-specific mean shift:** mean permitted training perturbation effect in the relevant context; global/shrunk fallback if the context is held out.
- **Nearest-neighbor transfer:** frozen training-only gene/target/compound representation; weighted measured response transfer with logged neighbors.
- **Ridge/linear baseline:** baseline/context and perturbation features to effects, trained on the same permitted records.
- **Additive singles:** the declared scale's null for combination prediction; only permitted support or predicted singles may be used.
- **Knowledge-only and name-only Qwen:** same model and output task, with baseline measurements removed.
- **Reference method:** optional SUMMER-style retrieval or RELAY-style statistical transfer if source code/dependencies/rights are verified and exposure matches the protocol.

The importance of the gene prior is supported by a recent PerturbQA reanalysis, but per-gene discrimination is already part of the original benchmark. Do not describe the original as using only pooled accuracy. [S01][S27]

### 13.3 Output calibration

For numerical/rank model outputs, fit a simple deterministic mapping to the required class probabilities using cross-fitted training predictions. Choose mapping/hyperparameters on development only, then freeze. Store the fitting record IDs and hashes. Default candidates are logistic/multinomial calibration or a prespecified monotonic map where justified; the selection cannot inspect test performance.

A predicted nonzero effect is not the same quantity as probability of statistical DE. P01's source-defined event depends on the benchmark's measurement and selection rule. Calibrate to that event using permitted examples; do not compare a model output to test p-values inside the adapter.

For language models, self-reported probabilities and candidate log-likelihood probabilities are different estimators; keep them separate. Candidate scoring must handle prompt-boundary tokenization and answer-length effects. Do not convert a qualitative confidence word to a favorable numerical probability after evaluation.

Define multiclass Brier as:

\[
\operatorname{Brier}=\frac1N\sum_i\sum_{k=1}^{K}(p_{ik}-\mathbb 1[y_i=k])^2.
\]

Use clipping only at a declared tiny numerical epsilon when computing log loss, and report that policy. Calibration bins are diagnostic; Brier/log loss and risk–coverage curves remain primary. Missing probabilities do not become calibrated hard labels; report probability-endpoint coverage.

### 13.4 Gene priors and contrasts

Compute within-effect-gene discrimination across perturbations, skipping single-class groups exactly as documented and reporting the exclusion counts. Also macro-average by perturbation, cell context and dataset so abundant readout genes or large studies do not dominate all results.

For a continuous model, report a train-mean-centered contrast analysis as a diagnostic. Center both prediction and truth using only the permitted training mean; do not estimate the reference mean on test. A baseline can be strong at a gene's usual response yet weak at predicting which specific perturbation changes it.

Skill relative to a numerical baseline may be reported as:

\[
\mathrm{skill}_{\mathrm{MSE}}=1-\frac{\mathrm{MSE}_{\mathrm{model}}}{\mathrm{MSE}_{\mathrm{baseline}}}.
\]

Negative skill is valid. If the baseline denominator is zero or negligibly small, report the ratio as undefined and provide the raw errors. Do not clip scientific skill scores to [0,1] merely to fit a Harbor reward.

### 13.5 Paired and linked scoring

For each measured counterfactual family, report individual outcome accuracy and **joint correctness** across the linked predictions. Consistently wrong answers do not receive biological credit. Report logical consistency separately from experimental correctness.

For input-use comparisons, compute the paired full-input minus ablated-input score over the same experimental episodes. Report both effect size and interval. An arbitrary corruption's output change is a sensitivity statistic; it is not automatically evidence of correct biological input use.

### 13.6 Uncertainty and denominator policy

Use a paired cluster bootstrap with 2,000 resamples as an initial default, grouping by independent perturbation/combination and retaining all its genes/views/draws together. Use donor/culture/study clustering when the scientific claim depends on those units and enough independent groups exist. With very few studies, provide leave-one-study-out results and acknowledge unstable study-level intervals rather than presenting precise population claims.

Separate experimental label uncertainty, sampling uncertainty over benchmark units and model-generation variability. Do not bootstrap thousands of cells or paraphrases as independent evidence for a cross-study claim.

Count malformed/missing answers from a supported model in the model's assigned-task denominator. Show valid-answer-only accuracy only as a secondary diagnostic. Show unsupported capability coverage and infrastructure failures separately, and provide the prespecified common-supported-subset comparison. Repeated infrastructure failure does not justify silently dropping difficult tasks.

### 13.7 Does mechanism competence predict generalization?

Reserve a mechanism probe set and an independent transfer outcome set with disjoint original experiments and no shared answer-derived evidence. Compute each system's mechanism score before opening transfer labels. Test whether it adds predictive value beyond its ordinary prediction score.

The initial handful of model families is insufficient for a highly parameterized regression with convincing population conclusions. Start with descriptive scatterplots, rank relationships and paired within-model ablations. A formal predictive analysis requires more independently varied systems/checkpoints and studies, an a priori power/design analysis, and cross-validation that keeps related systems/studies together. Do not manufacture sample size by treating dozens of prompts from one checkpoint as independent models.

If fitting a later model of transfer performance, preregister the baseline covariates (in-distribution score, size/family, retrieval access and compute), the mechanism predictor, split procedure and evaluation metric. Evaluate the incremental prediction on held-out systems/studies. This tests benchmark validity; it does not prove that a verbal rationale is the internal computational cause.

## 14. Biological-input and reasoning diagnostics

### 14.1 Required diagnostic registry

| ID | Intervention on evaluation inputs | Expected measurement and interpretation |
|---|---|---|
| DGN01 `metadata_only` | Remove baseline expression while retaining intervention/context metadata | Full-input gain; reports added value of measured state |
| DGN02 `no_identity_prior` | Hide target identity only when a sufficient functional/intervention description remains | Distinguishes label familiarity from evidence reasoning; otherwise mark underdetermined |
| DGN03 `measured_context_swap` | Replace baseline/context with a genuinely measured matched alternative and score its own outcome | Correct context-sensitive prediction, not arbitrary sensitivity |
| DGN04 `irrelevant_evidence` | Add/remove irrelevant supported statements matched for length | Appropriate stability |
| DGN05 `relevant_evidence_remove` | Remove preregistered relevant evidence without changing the underlying experimental target | Value of evidence and appropriate uncertainty |
| DGN06 `corrupt_profile` | Shuffle/replace values or gene identities under a documented distribution-preserving scheme | Stress/sensitivity only unless an independently measured corresponding outcome exists |
| DGN07 `identity_evidence_conflict` | Introduce conflicting metadata in an explicitly defined interpretation/integrity task | Conflict detection, uncertainty and reliance on declared evidence provenance |
| DGN08 `composition_depth` | Increase held-out path/motif composition with primitives controlled | Synthetic compositional difficulty; empirical analogue only where measured |
| DGN09 `reasoning_budget` | Vary thinking/call budget with evidence and protocol controlled | Accuracy/consistency/cost relationship within a model |
| DGN10 `retrieval_controls` | None, fixed relevant support, irrelevant support; same allowed corpus | Contribution of retrieval and evidence quality |
| DGN11 `paraphrase` | Semantically equivalent task wording or evidence order | Wording robustness, not new biological samples |
| DGN12 `underspecified` | Remove information necessary to identify a result in a controlled task | Appropriate ambiguity/abstention; exact gold chiefly synthetic or independently curated |

A ranked native gene sentence encodes expression through order. Shuffling that order is a biological-representation corruption, not a harmless paraphrase. Similarly, changing the true intervention name in a forward task changes the intervention definition; the model is not necessarily wrong to follow it. Name–signature conflicts are best evaluated in an explicitly stipulated interpretation/integrity setting, not mislabeled as forward causal counterfactuals.

For CellGemma, changing `Source` while leaving an incompatible mean-shift context fixed is a conflicting-input stress test. A measured context-swap condition must regenerate every context-dependent input using its allowed-data policy. For CellWhisperer, removing text while retaining the same embedding is different from removing the embedding. Log both pathways independently.

### 14.2 Mechanism rubric

Use two independent blinded raters on the initial curated mechanism subset, with adjudication of disagreements. Score each requested commitment rather than overall prose impressiveness.

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Input grounding | Contradicts or ignores relevant supplied evidence | Some correct linkage, incomplete | Specific correct link to allowed measurements/evidence |
| Independent support | Contradicted by checked sources | Plausible/unresolved or partly supported | Directly supported within stated scope |
| Molecular semantics | Confuses relation, modality or activity/expression layer | Minor ambiguity | Correct typed relation and layer |
| Context/uncertainty | Overclaims despite missing context | Some qualification | Appropriate context limits and alternatives |
| Diagnostic commitment | No testable consequence or contradicted consequence | Partial prediction | Correct prediction on an independent diagnostic arm |

Use `unassessable` as a separate rater status when the reference evidence cannot resolve a claim; do not force it into contradiction. Primary mechanism reporting includes supported-claim precision, contradicted-claim rate, unverified/unassessable rate, and joint outcome-plus-supported-commitment success. A default at most five commitments prevents reward for arbitrarily long speculative chains.

Missing required explanations from a supported mechanism interface count as no demonstrated mechanism evidence. CellGemma's native lack of an explanation interface is instead a predeclared capability gap. A class-correct but unsupported explanation is reported explicitly.

An optional automated judge must use a frozen rubric and evidence packet, be blinded to model identity, and be calibrated against the human subset. Report disagreement and judge sensitivity. LLM judgment alone cannot establish experimentally verified causal mechanism. Syntax/evidence-ID checks can be automated without an LLM.

### 14.3 Figure: mechanism evaluation logic

```mermaid
flowchart TD
    A["Mechanistic claim"] --> B["Does supplied evidence support it?"]
    B -->|"Yes or plausible"| C["Independent source adjudication"]
    B -->|"Contradiction"| D["Record contradiction"]
    C --> E["Predict withheld diagnostic arm"]
    E --> F["Compare with measurement"]
    F --> G["Report support and prediction separately"]
    C -->|"Unresolved"| H["Preserve alternative mechanisms"]
    H --> G
```

**Figure 2.** Experimental predictions test the usefulness of a mechanism. Reference matching and fluent language are not substituted for those predictions.

## 15. Dedicated repository folder and module layout

All new benchmark code, specifications, prompts and small public fixtures live below `Perturb-Eval/`. Generated/private/large artifacts live under `PERTURB_EVAL_ROOT` or ignored local development directories. The table is a file implementation map; agents should create the named modules as their work packages reach that stage.

| Path under `Perturb-Eval/` | Responsibility |
|---|---|
| `Perturb-Eval_spec.md` | This specification |
| `README.md` | Installation, release scope, commands, result interpretation |
| `pyproject.toml` | Independent `perturb_eval` package and environment extras |
| `configs/datasets.yaml` | Source declarations and source-specific field maps |
| `configs/labels.yaml` | Effect scales, QC, uncertainty and equivalence policy |
| `configs/splits/*.yaml` | G00–G10 grouping and support policies |
| `configs/tasks.yaml` | Stable task registry, capabilities and release inclusion |
| `configs/models/*.yaml` | Model/checkpoint/adapter/decoding declarations |
| `configs/runs/*.yaml` | High-level scientific run matrices |
| `configs/jobs/*.yaml` | Small example Harbor job configurations |
| `locks/` | Source/model/environment/prompt lock manifests, excluding secrets/private keys |
| `schemas/` | Exported JSON Schemas |
| `prompts/` | Per-model task templates and evidence formatting |
| `src/perturb_eval/schemas/` | Typed records, enums and validators |
| `src/perturb_eval/data/registry.py` | Source resolution and immutable manifests |
| `src/perturb_eval/data/acquire.py` | Downloads/checksums/resume |
| `src/perturb_eval/data/importers/` | PerturbQA, Replogle, Nadig, Norman, Adamson, sci-Plex and optional sources |
| `src/perturb_eval/data/canonicalize.py` | Gene/context/intervention identity and lineage |
| `src/perturb_eval/data/qc.py` | Documented filtering and exclusion reports |
| `src/perturb_eval/data/effects.py` | Named effect scales and experimental contrasts |
| `src/perturb_eval/data/labels.py` | Legacy-preserving and new uncertainty-aware endpoints |
| `src/perturb_eval/splits/` | Group allocation, support selection, deduplication and exposure audit |
| `src/perturb_eval/evidence/` | Outcome-blind packets, frozen retrieval, evidence provenance |
| `src/perturb_eval/tasks/` | P/I/M/S family generators and episode batching |
| `src/perturb_eval/synthetic/` | DAG/Boolean generators, independent oracle, topology splits |
| `src/perturb_eval/models/base.py` | Benchmark-owned adapter protocol and capability declarations |
| `src/perturb_eval/models/qwen.py` | General-language input/generation/normalization |
| `src/perturb_eval/models/cellgemma.py` | Native residual generation and correct reconstruction |
| `src/perturb_eval/models/cellwhisperer.py` | Transcriptome encoder/projector/chat integration |
| `src/perturb_eval/models/c2s.py` | Original/Scale distinct configurations and native sentences |
| `src/perturb_eval/models/calibration.py` | Train-only endpoint mapping |
| `src/perturb_eval/services/` | Long-lived model workers, typed HTTP API, health and request ledger |
| `src/perturb_eval/baselines/` | Gene prior, mean shift, ridge, nearest neighbor, additive singles |
| `src/perturb_eval/harbor/render.py` | Docker and separately gated Singularity task exporters |
| `src/perturb_eval/harbor/agent.py` | `PerturbEvalAgent` external-agent bridge |
| `src/perturb_eval/harbor/jobs.py` | Scientific config to Harbor YAML renderer and preflight |
| `src/perturb_eval/harbor/templates/` | Instruction, environments, verifier and oracle templates |
| `src/perturb_eval/scoring/` | Deterministic per-task metrics and strict parsers |
| `src/perturb_eval/analysis/` | Aggregation, group bootstrap, diagnostics, comparison reports |
| `src/perturb_eval/review/` | Blinded reference/review export and adjudication import |
| `src/perturb_eval/cli.py` | Commands specified in Section 20 |
| `tests/unit/` | Meaningful schema, semantic, leakage and score fixtures |
| `tests/integration/` | Harbor oracle/nop and adapter/service round trips |
| `tests/fixtures/` | Tiny public synthetic and permitted source examples |
| `containers/` | Agent/grader base definitions and native worker environments |
| `slurm/` | ORCD-aware model-service and Harbor launch templates |
| `docs/` | Dataset cards, task cards, adapter cards, troubleshooting and decisions |

The new package MUST NOT import private DNA benchmark labels or depend on mutable files in an unmerged branch. A small reviewed shared utility may be reused with an explicit import/dependency if it is scientifically generic; otherwise implement a small local equivalent rather than modifying the old experiment.

Recommended runtime layout below `PERTURB_EVAL_ROOT`:

| Directory | Contents |
|---|---|
| `raw/` | Immutable source bytes |
| `canonical/` | Counts/metadata and lineage tables |
| `derived/` | Versioned private outcomes and train-fitted objects |
| `releases/<release>/public/` | Agent-visible episode objects |
| `releases/<release>/private/` | Gold, adjudication, split audit and private tasks |
| `harbor/<release>/<backend>/<profile>/` | Generated task bundles |
| `models/` | Model registry/cache references; weights optional external location |
| `runs/<run_id>/` | Frozen run manifest, Harbor jobs, submissions, telemetry |
| `reports/<run_id>/` | Tables, figures, data cards and narrative |

Never use a directory under a public release to store a hidden answer key merely because its name starts with an underscore.

## 16. Harbor task format and verifier implementation

### 16.1 Version boundary

The first implementation MUST pin Harbor **0.27.0**, tag `v0.27.0`, commit `96c86af3bc6d7e92f21fc771d21273be4714c8e9`, or another explicitly validated 0.27 patch already used by the checkout. This fits the repository's existing `0.27.*` requirement. Do not silently adopt a newer API from unversioned documentation. Use Python 3.12 for orchestration. [H01][H02][H03][H04]

Harbor tasks consist of an instruction, environment specification and verifier; they do not have to be terminal coding problems. A fixed external model adapter can read the biological task, run the model and write a prediction artifact. The standard task remains independently interpretable by another harness.

### 16.2 Generated Docker task package

| Relative task path | Purpose/visibility |
|---|---|
| `instruction.md` | Agent-visible scientific question and submission contract |
| `task.toml` | Harbor task configuration with sanitized metadata |
| `environment/Dockerfile` | Agent image definition; public build context only |
| `environment/public/episode.json` | Public episode, at `/app/public/episode.json` |
| `environment/public/assets/` | Allowed small baseline/support assets only |
| `tests/Dockerfile` | Dedicated private verifier image definition |
| `tests/test.sh` | Verifier entrypoint |
| `tests/grade.py` and `tests/runtime/` | Exported self-contained grader code/dependencies |
| `tests/gold.json` and private arrays | Private labels and scoring references |
| `solution/solve.sh` | Oracle-only artifact writer |
| `solution/submission.json` | Reference fixture, oracle-only; not included in public final-test distribution |
| `solution/execution.json` | Trusted oracle execution fixture, with an explicit oracle identity and no fabricated model usage |

Generated tasks MUST use separate `environment/` and `tests/` build contexts. No agent image may copy from the benchmark root. Private labels must not appear in any agent image layer, environment variable, public metadata, symlink target, log or filename. Do not mount the host repository, Docker socket or complete data cache into the task environment.

### 16.3 Canonical Docker task.toml

This is a template using verified Harbor 0.27 fields. Benchmark metadata values and resource limits are proposed defaults.

```toml
schema_version = "1.4"

[metadata]
benchmark = "Perturb-Eval"
benchmark_version = "0.1.0"
episode_id = "pe-smoke-a01"
task_family = "S01"
track = "synthetic"
profile = "smoke"

[agent]
timeout_sec = 900.0
user = "agent"

[environment]
cpus = 1
memory_mb = 2048
storage_mb = 4096
network_mode = "no-network"
workdir = "/app"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
network_mode = "no-network"

[verifier.environment]
cpus = 1
memory_mb = 2048
storage_mb = 4096
network_mode = "no-network"
workdir = "/grader"
```

In this mode the dedicated `tests/Dockerfile` must bake the tests into `/tests`. Harbor does not upload them later when it uses that dedicated verifier image. `/logs/artifacts/` is automatically transferred to the separate verifier at the same path. Use it for submission files to avoid unnecessary custom artifact-path configuration. [H01][H05]

### 16.4 Dockerfile templates

Agent `environment/Dockerfile`:

```dockerfile
FROM python:3.12-slim
RUN useradd --uid 1000 --create-home agent \
    && mkdir -p /app/public /logs/artifacts \
    && chown agent:agent /logs/artifacts
COPY public/ /app/public/
WORKDIR /app
USER agent
```

Verifier `tests/Dockerfile`:

```dockerfile
FROM python:3.12-slim
WORKDIR /grader
COPY . /tests/
```

These minimal images suffice for standard-library smoke grading. The production verifier exporter must include the locked numerical/scoring runtime needed by its task, either as vendored grader modules plus locked dependencies or a private immutable grader base image. Resolve base-image tags to digests in the frozen release. Never invent a preexisting project container image or assume packages are available at runtime.

Because the entrypoint uses Python isolated mode (`-I`), ordinary sibling imports from `/tests/` are not automatically available. Install the locked grader package into verifier `site-packages`, or have the immutable entrypoint insert only its trusted absolute `/tests/runtime` path before importing vendored modules. Never add `/app`, a submission directory or the current working directory to the grader's import path.

The agent image is CPU-only. GPU models are loaded once in long-lived workers outside it. A model-native service is not packaged into every task image.

### 16.5 Instruction template

```markdown
# Perturb-Eval episode

Read the task and permitted evidence in /app/public/episode.json.
Predict every listed query using only the declared inputs and permitted support.
Use the class meanings, effect scale and reference frame stated in each query.
If mechanism claims are requested, provide at most five testable claims with
evidence IDs. Distinguish unsupported assumptions from supported statements.

Write one UTF-8 JSON submission satisfying the declared schema to
/logs/artifacts/submission.json. Include the episode ID and every query ID
exactly once. Do not include answers for unrequested queries.

For native profile models, the registered trusted adapter performs deterministic
output conversion and writes the same submission contract. No extra reasoning
model is included unless the system is explicitly registered as composite.
```

The renderer should replace generic language with the task-specific scientific question. The model service receives the relevant instruction and allowed inputs through its native prompt adapter; it does not gain access to hidden task files.

### 16.6 Verifier entrypoint and reward contract

`tests/test.sh`:

```bash
#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
rm -f /logs/verifier/reward.json /logs/verifier/reward.txt
python3 -I /tests/grade.py
```

The production `grade.py` contract is:

1. Load and validate trusted gold/scorer configuration before entering any invalid-submission recovery block.
2. Read the trusted execution envelope and only the declared submission/artifact paths. Match episode/request/hash metadata to the run receipt. A declared model failure, nop, or declared model-budget timeout may leave both artifacts absent and still receives a valid zero/zero coverage under the registered failure policy. Missing artifacts caused by an infrastructure failure remain governed by Harbor's invalid-reward policy; absence alone cannot decide that distinction. Reject traversal, symlinks, excessive size, unknown queries, duplicate queries, duplicate JSON keys, nonfinite values and unsafe serialized objects.
3. Parse through the typed task-specific schema. Preserve raw output and error reasons.
4. Score valid observations using deterministic functions. Model parsing failure is a valid task failure; a broken gold file or scorer exception is an infrastructure/verifier error.
5. Write nested per-query results, eligibility, scale, intervals, statuses and diagnostics to `/logs/verifier/metrics.json` and optionally `per_query.jsonl`.
6. Atomically write `/logs/verifier/reward.json` with finite numeric scalar values only.

Example objective reward file:

```json
{"reward": 0.75, "valid_submission": 1.0, "query_coverage": 1.0}
```

Harbor 0.27 reads `reward.json` in preference to `reward.txt`; write only JSON. Strings, arrays, statuses and interval objects belong in the details file. [H06]

Use a simple declared **episode convenience reward**: mean assigned-query correctness for discrete objective tasks; an explicitly bounded transformation of a train-scaled error for numeric tasks if needed. The authoritative scientific tables use Section 13's metrics, including unbounded negative skill where appropriate. Per-gene AUROC is computed across episodes in aggregation, not fabricated for one query.

For mechanism-only tasks awaiting human adjudication, any immediate Harbor reward is explicitly `protocol_only` in `metrics.json`. It must never enter the biological mechanism table. Human scores are joined later by frozen submission hash. In mixed episodes, a reward may cover only machine-checkable outcome questions, with that scope recorded.

Do not use Harbor pass@k or a mean across heterogeneous reward types as the benchmark's headline metric.

### 16.7 Oracle and nop

`solution/solve.sh`:

```bash
#!/bin/bash
set -euo pipefail
mkdir -p /logs/artifacts
cp /solution/submission.json /logs/artifacts/submission.json
cp /solution/execution.json /logs/artifacts/execution.json
```

The smoke fixture uses the valid synthetic submission in Section 9.5. Harbor's oracle uploads solution assets only for oracle execution. Objective oracle cases must score 1; nop must have zero query coverage and an explicit invalid/missing-submission result. These checks validate packaging and scoring, not scientific capability. Private final-test oracle assets must stay private. [H07]

### 16.8 Runtime isolation versus benchmark secrecy

Separate verification limits what the model can access during a trial. Publishing a task bundle containing `tests/gold.json` or `solution/submission.json` still publishes the answers. Maintain distinct public development bundles and private final-test bundles. Keep label-bearing verifier images private as well.

Run a leakage audit from the actual model-visible environment and from the trusted adapter's allowed-data path. Confirm that gold, reference solutions, labels in metadata, private model calibration files and unrelated treated profiles cannot be resolved by a model request. A host-side trusted adapter must not serialize them accidentally even if the container is isolated.

## 17. Model adapter service and Harbor agent

### 17.1 Execution topology

```mermaid
flowchart TD
    J["Harbor job"] --> A["Trusted PerturbEvalAgent"]
    P["Public task sandbox"] --> A
    A --> S["Pinned native model service"]
    S --> O["Normalized submission"]
    O --> P
    P --> V["Separate verifier"]
    G["Private gold and rubric"] --> V
    V --> R["Scores and diagnostics"]
```

**Figure 3.** The trusted adapter handles interface translation and bookkeeping. The model service receives only public/allowed inputs. The private verifier is not a tool available to the model.

### 17.2 Benchmark-owned adapter protocol

Implement a typed adapter protocol with these operations:

| Operation | Contract |
|---|---|
| `capabilities()` | Supported/experimental tasks, native input types, output scales, context limits, exact components |
| `prepare_inputs(episode, model_manifest)` | Deterministic native transformation of allowed inputs; no gold access |
| `predict(prepared, budget, seed)` | Native inference; raw output and usage/finish status |
| `normalize_output(raw, episode, fitted_components)` | Frozen deterministic conversion/calibration; no gold access |

This is a new project API. It is not an assertion that all five upstream models implement these method names.

### 17.3 HTTP service protocol

Implement local `/health`, `/capabilities`, and `/v1/predict` endpoints. The last endpoint is benchmark-owned, not an upstream CellGemma/CellWhisperer API.

Required request fields: `protocol_version`, `request_id`, `run_id`, `episode_public_hash`, `system_id`, `model_manifest_hash`, `episode`, `budget`, `seed`, and any scoped public-profile handles. Required response fields: `protocol_version`, `request_id`, `system_manifest_hash`, `status`, normalized `submission` or a structured model-output error, `native_output_ref`, `usage`, `timing`, and `input_transform_hash`.

Implement a discriminated response union: `ok`/`abstained` require a schema-valid submission; `invalid_output`/`length_limit` require a structured model-failure record and preserved raw output; `service_error` requires a trusted infrastructure error code and must not be scored as model performance. Preflight should remove predeclared unsupported cells; an unexpected runtime `unsupported_interface` is a manifest/configuration mismatch, never a retrospective exemption for a difficult model answer. A valid completed final answer with a length-related finish reason can remain `ok`; the `length_limit` failure status means the required final artifact was not completed.

`context_overflow` follows Section 9.7: preflight gaps are recorded in coverage; unexpected overflow of an accepted fixed input is returned as a classified `service_error` such as `input_contract_mismatch`, mapped to `PredictionServiceProtocolError`. Model-controlled context exhaustion, where such a harness is separately enabled, uses its registered model-budget failure status.

The service checks capability and manifest consistency before inference. It cannot accept arbitrary filesystem paths or resolve handles outside the current trial's public/support allowlist. It never receives a private gold-manifest path. Bind locally or use authenticated private routing; do not expose an unrestricted model/file-resolution service.

Usage records distinguish missing counts from zero. Preserve prompt tokens, generated tokens, number of calls, native profile draws, wall time, peak memory where measured, hardware, backend and truncation. Do not invent dollar costs for locally hosted models; GPU-seconds and an explicitly assumed cost model can be reported separately.

### 17.4 Verified Harbor agent interface

For Harbor 0.27, subclass `harbor.agents.base.BaseAgent`; implement static `name()`, instance `version()`, `async setup(environment)`, and `async run(instruction, environment, context)`. `run` writes artifacts and updates `AgentContext`; it returns `None`. Use typed `AgentOptions` and `options_model`, as the existing repository does. [H03][H08][R04]

Scaffold below demonstrates the verified lifecycle and proposed benchmark hooks. `Episode`, the locked-manifest loader and request/response validators are modules to implement, not existing upstream symbols.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import httpx
from pydantic import Field
from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from perturb_eval.schemas.episode import Episode
from perturb_eval.services.protocol import build_request, validate_response
from perturb_eval.services.errors import (
    PredictionServiceUnavailable, PredictionServiceProtocolError,
    IncompatibleModelManifest, AgentSetupFailure,
)
from perturb_eval.models.registry import load_locked_manifest


class PerturbEvalOptions(AgentOptions):
    prediction_endpoint: str
    model_manifest_path: str
    protocol: str = "direct"
    request_timeout_sec: float = Field(default=840.0, gt=0)
    seed: int = 0
    max_generated_tokens: int = Field(default=8192, gt=0)


class PerturbEvalAgent(BaseAgent):
    options_model = PerturbEvalOptions

    @staticmethod
    def name() -> str:
        return "perturb-eval"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        setup_result = await environment.exec(
            "mkdir -p /logs/artifacts", timeout_sec=30
        )
        if setup_result.return_code != 0:
            raise AgentSetupFailure("Could not initialize artifact directory")
        # Production: validate worker health, locked manifest and capabilities.

    async def run(self, instruction: str, environment: BaseEnvironment,
                  context: AgentContext) -> None:
        with TemporaryDirectory(prefix="perturb-eval-") as work:
            packet_path = Path(work) / "episode.json"
            await environment.download_file(
                source_path="/app/public/episode.json", target_path=packet_path
            )
            episode = Episode.model_validate_json(packet_path.read_text())
            manifest = load_locked_manifest(self.options.model_manifest_path)
            request = build_request(
                episode=episode, manifest=manifest, instruction=instruction,
                protocol=self.options.protocol, seed=self.options.seed,
                max_generated_tokens=self.options.max_generated_tokens,
            )
            try:
                async with httpx.AsyncClient(
                    timeout=self.options.request_timeout_sec
                ) as client:
                    response = await client.post(
                        self.options.prediction_endpoint, json=request
                    )
                    response.raise_for_status()
            except httpx.HTTPError as exc:
                raise PredictionServiceUnavailable(str(exc)) from exc

            try:
                result = validate_response(response.json(), request=request)
            except IncompatibleModelManifest:
                raise
            except (ValueError, TypeError) as exc:
                raise PredictionServiceProtocolError(str(exc)) from exc

            if result.status == "unsupported_interface":
                raise IncompatibleModelManifest("Capability changed after preflight")
            if result.status == "service_error":
                # The typed protocol maps known error codes to classified
                # infrastructure exceptions; never trust model-authored status.
                raise result.as_infrastructure_exception()

            execution_path = Path(work) / "execution.json"
            execution_path.write_text(
                json.dumps(result.execution_metadata, allow_nan=False),
                encoding="utf-8",
            )
            await environment.upload_file(
                source_path=execution_path,
                target_path="/logs/artifacts/execution.json",
            )
            if result.status in {"ok", "abstained"}:
                submission_path = Path(work) / "submission.json"
                submission_path.write_text(
                    json.dumps(result.submission.model_dump(mode="json"),
                               allow_nan=False), encoding="utf-8",
                )
                await environment.upload_file(
                    source_path=submission_path,
                    target_path="/logs/artifacts/submission.json",
                )
            # invalid_output/length_limit have no accepted submission;
            # the verifier grades the trusted failure envelope.
            # Production: transfer validated profile artifacts, record immutable
            # raw-output references, and fill known usage/context fields.
            context.metadata = {
                **(context.metadata or {}),
                "perturb_eval": result.execution_metadata,
            }
```

Do not pass `model_config` as an `AgentOptions` field; Pydantic reserves that name. Use `model_manifest_path`. Unknown option keys must fail preflight. Never interpolate model-generated JSON into a shell command. Validate service failures separately from a model's malformed text, which should produce an `invalid_output` execution status and remain in the scientific denominator. All trusted setup, manifest, transport, file-transfer and protocol exceptions must be classified before production; the scaffold shows the main paths, not every backend failure wrapper.

The scaffold must be completed with request IDs, actual profile-artifact transfers, task-compatible timeout checks, capability preflight and full usage logging before production. It deliberately does not include hidden-label access or an unrecorded fallback model.

## 18. Harbor job configuration, validation and failure policy

### 18.1 Example job YAML

The following uses verified Harbor keys. Adapter kwargs are the new typed options specified above. Render paths as absolute paths in a frozen job so changing the shell working directory does not change what runs.

```yaml
schema_version: 1
job_name: perturb-eval-qwen3-1p7b-smoke
jobs_dir: Perturb-Eval/runs
n_attempts: 1
n_concurrent_trials: 2
retry:
  max_retries: 1
override_error_policy:
  PredictionServiceUnavailable:
    should_retry: true
    should_grade: false
    has_valid_reward: false
  PredictionServiceProtocolError:
    should_retry: false
    should_grade: false
    has_valid_reward: false
  IncompatibleModelManifest:
    should_retry: false
    should_grade: false
    has_valid_reward: false
  AgentSetupFailure:
    should_retry: false
    should_grade: false
    has_valid_reward: false
environment:
  type: docker
  delete: true
agents:
  - import_path: perturb_eval.harbor.agent:PerturbEvalAgent
    model_name: Qwen/Qwen3-1.7B
    skip_model_parsing: true
    n_concurrent: 1
    kwargs:
      prediction_endpoint: http://127.0.0.1:8100/v1/predict
      model_manifest_path: Perturb-Eval/locks/models/qwen3_1p7b.json
      protocol: direct
      request_timeout_sec: 840.0
      max_generated_tokens: 8192
      seed: 0
datasets:
  - path: Perturb-Eval/generated/smoke
```

Host-side service requests permit the task container to remain network-disabled. Container policy alone does not constrain the host-side adapter: fixed endpoint routing and evidence allowlists remain required.

`n_attempts` is not the same as a retry. For repeat samples, the run renderer must produce explicit draw seeds/configurations or a verified deterministic attempt-to-seed mapping. Do not repeat the same seed three times and call it stochastic replication. [H04]

### 18.2 Preflight requirements

Before creating GPU jobs:

1. Validate task and job configs against the installed pinned Harbor models.
2. Detect unknown keys or round-trip field loss; permissive parsing must not silently discard a security or scientific field.
3. Resolve import paths and validate typed agent kwargs.
4. Verify paths, checksums, model components and server capability declarations.
5. Confirm each model/task has a valid input/output mapping and context budget.
6. Confirm all fitting manifests are disjoint from forbidden test lineages.
7. Confirm the agent sees no private labels and the verifier can receive the artifact.
8. Estimate task/call/token/profile-draw counts and expected storage from a measured pilot.

Verified basic CLI forms include:

```bash
harbor run --config Perturb-Eval/configs/jobs/qwen_smoke.yaml --print-config
harbor run --dry-run --config Perturb-Eval/configs/jobs/qwen_smoke.yaml
harbor run --config Perturb-Eval/configs/jobs/qwen_smoke.yaml
```

These examples assume the package, rendered task paths and worker are already prepared. A dry run does not establish model or biological correctness.

### 18.3 Error handling

Harbor 0.27 has a `reward_valid` distinction and configurable error policies. Unclassified custom exceptions can otherwise receive default behavior unsuitable for a scientific service failure. Add explicit policies for service-unavailable, incompatible-model-manifest and verifier/private-asset errors; test the mapping using an injected failure. [H04][H09]

A valid but wrong answer, ordinary model abstention, unsupported output syntax from a declared supported interface, and a budget-exhausted final answer are model outcomes. A crashed worker, failed download, missing GPU, service schema bug or corrupt gold is an infrastructure/configuration issue. Report both counts without silently changing the scientific cohort. Repairs to the scorer should regrade existing frozen submissions rather than rerun models unnecessarily.

## 19. ORCD, Slurm and Apptainer compatibility

### 19.1 Separate backend export

The repository uses Harbor's `singularity` backend for Apptainer-style execution. In Harbor 0.27 that backend requires `environment.docker_image` to refer to an existing SIF or an OCI image that it converts. It does not build the task Dockerfile. It also does not advertise Harbor's no-network or network-allowlist capabilities. Therefore the Docker task tree cannot be reused unchanged on ORCD. [H10]

Implement a separate `--backend singularity` renderer with these rules:

- use a checksum-pinned, prebuilt generic CPU SIF;
- omit `environment/Dockerfile` and `tests/Dockerfile` from the generated HPC task tree;
- set `[environment].docker_image` to the validated SIF path;
- retain `[verifier].environment_mode = "separate"`;
- omit a verifier-specific image so Harbor starts a fresh copy of the same SIF and uploads private tests only for verification;
- declare the actual supported network policy rather than requesting an unsupported no-network flag;
- install grader/bootstrap dependencies in the SIF before offline cluster execution.

An alternative dedicated private verifier SIF is possible, but it must already contain its tests and private assets. The generic fresh-SIF approach is more convenient for many episodes. The source supports these resolution paths; an actual ORCD smoke run is still an acceptance gate. [H05][H10]

### 19.2 HPC task differences

An illustrative exporter fragment is:

```toml
schema_version = "1.4"

[metadata]
benchmark = "Perturb-Eval"
backend_profile = "singularity_trusted_direct"

[agent]
timeout_sec = 900.0

[environment]
docker_image = "/resolved/absolute/path/perturb-eval-cpu.sif"
workdir = "/app"
cpus = 1
memory_mb = 2048
network_mode = "public"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
```

The SIF path above is deliberately a resolved-path placeholder, not an existing artifact. The renderer must replace it and verify its checksum. Do not carry Docker's `user="agent"` assumption into an HPC image without checking how the backend maps users and permissions.

The **job** must also select the backend; the task TOML alone does not override the Docker job in Section 18. Render this job overlay with resolved paths:

```yaml
environment:
  type: singularity
  delete: true
  kwargs:
    singularity_image_cache_dir: /resolved/absolute/path/sif-cache
```

Harbor's Singularity bootstrap expects a working Python runtime and its server dependencies. Prebuild and validate those dependencies, including the expected `/opt/harbor-server/bin/python3` environment where required by the pinned bootstrap. Verify the executable arrangement for `singularity` on the cluster; do not invent a module-load command or assume an `apptainer` command is automatically used by this backend. [H10]

### 19.3 Scientific and execution constraints on HPC

A dead HTTP proxy is not a general network security boundary. The v0.1 HPC mode is restricted to fixed trusted direct adapters and native workers, with no model-generated shell/code execution, no open web tools, and fixed evidence routing. Record `network_enforcement: host_shared_trusted_adapter`. Stronger model-controlled coding/tool harnesses require independently verified process, mount and egress isolation or the stricter Docker profile.

The launch script must allocate collision-free per-job ports, start the requested model workers, wait for manifest-checked health, run the isolation/adapter audit, then execute/resume Harbor. Use existing repository patterns where appropriate, but namespace every port/lock/log under the new benchmark. Do not hard-code a currently available partition, GPU model or wall-time limit without checking the environment at implementation time.

Produce separate Slurm scripts for model acquisition, CPU data preparation, native worker serving, benchmark execution and aggregation. Downloads and GPU inference need not share one allocation. Keep model workers alive across tasks and shut them down reliably on completion/preemption.

HPC acceptance requires an actual oracle/nop round trip, separate-verifier/artifact checks, mount visibility audit, recorded network enforcement and matching scientific scores with the Docker fixture. Until those pass, label HPC support `unvalidated` rather than inferring support from a successful render.

## 20. Required CLI and reproducible workflow

The commands below are **interfaces to implement in this subproject**, not commands already present in the repository. The entry point is `perturb-eval = perturb_eval.cli:app`. All mutation commands support `--dry-run`, print the planned output paths, and refuse to overwrite a different immutable artifact. Every command emits a machine-readable receipt containing input/output hashes and its resolved configuration.

### 20.1 Command contracts

| Command | Required behavior and output |
|---|---|
| `perturb-eval doctor` | Report Python, package/Harbor versions, backend executables, model-service availability and optional dependency gaps; no model downloads |
| `perturb-eval schemas export` | Write JSON Schemas from the versioned typed models; fail on incompatible undocumented changes |
| `perturb-eval sources resolve` | Resolve declared sources to immutable revisions, file inventory, URLs, licenses and expected checksums; produce a source lock without downloading all matrices |
| `perturb-eval sources download` | Download selected locked files with resume and checksum verification; produce immutable acquisition receipts |
| `perturb-eval sources inspect` | Inspect AnnData/CSV metadata and count/normalization semantics; produce per-source field maps, condition coverage and unresolved issues |
| `perturb-eval canonical build` | Create canonical conditions, gene mappings, controls and lineage tables using frozen source-specific mappings |
| `perturb-eval splits build` | Allocate lineage-aware splits and allowed support observations; write the complete split manifest |
| `perturb-eval outcomes build` | Construct private measured endpoints and uncertainty using the approved label policy; no model outputs used |
| `perturb-eval evidence build` | Build public packets from explicitly allowed inputs and frozen source snapshots; cannot read private outcomes |
| `perturb-eval tasks build` | Join separately constructed public packets and private scoring assets into versioned episode bundles; emit eligibility and exclusion tables |
| `perturb-eval models resolve` | Resolve checkpoint/component revisions, native code, tokenizer, decoder and license/exposure manifest; do not invent missing components |
| `perturb-eval models serve` | Launch one declared native worker with a frozen manifest, typed health/prediction API and request ledger |
| `perturb-eval baselines fit` | Fit only registered train-only priors, linear models, retrieval indexes and calibrators; record the exact fitting population |
| `perturb-eval harbor render` | Render Docker or Singularity task trees with validated public/private boundaries and backend-specific configuration |
| `perturb-eval run plan` | Resolve the scientific run matrix to model/task/regime jobs, capability gaps, call/token estimates and immutable job YAML |
| `perturb-eval run preflight` | Apply schema, coverage, fitting, context, service, artifact and private-asset checks; block invalid planned runs |
| `perturb-eval run execute` | Execute the frozen plan through Harbor; resume completed request IDs without regenerating predictions |
| `perturb-eval run regrade` | Regrade frozen submissions with an explicitly versioned scorer; create a new result artifact and retain the old one |
| `perturb-eval validate` | Validate a source, release, adapter or run against the corresponding acceptance gates |
| `perturb-eval review export/import` | Export blinded mechanism annotations; validate and version returned ratings/adjudication |
| `perturb-eval report build` | Produce coverage, stratified metrics, uncertainty, exposure, diagnostics and comparison artifacts from immutable runs |

Every operational command accepts `--root` or resolves `PERTURB_EVAL_ROOT`. Configuration precedence is explicit: CLI override, supplied config, documented environment root, then error if a required value is missing. There is no implicit personal filesystem path.

Data access purposes are mandatory enums: `construct_public`, `fit_train`, `construct_private_gold`, `predict`, `verify`, and `aggregate`. Missing or unknown purposes fail closed. Registry helpers must return only the objects permitted for that purpose and split. A convenience default such as “missing purpose means unrestricted access” is prohibited.

### 20.2 End-to-end development example

After implementing these interfaces, a first development flow should look like:

```bash
python -m pip install -e "./Perturb-Eval[harbor,analysis]"
perturb-eval doctor --backend docker
perturb-eval schemas export --output Perturb-Eval/schemas
perturb-eval tasks build --profile smoke --config Perturb-Eval/configs/tasks.yaml
perturb-eval harbor render --release smoke --backend docker
perturb-eval validate --target smoke --suite infrastructure
```

`validate --suite infrastructure` invokes the pinned Harbor oracle/nop commands and verifies the resulting artifacts; it is not a replacement mock that bypasses Harbor. This stage must not require the large biological datasets or GPU model weights.

Next, acquire and audit sources:

```bash
perturb-eval sources resolve --config Perturb-Eval/configs/datasets.yaml --profile core
perturb-eval sources download --profile core --only D01,D04,D05
perturb-eval sources inspect --profile core --only D01,D04,D05
perturb-eval canonical build --profile core --only D01,D04,D05
perturb-eval splits build --config Perturb-Eval/configs/splits/core.yaml
perturb-eval outcomes build --config Perturb-Eval/configs/labels.yaml
perturb-eval evidence build --profile core
perturb-eval tasks build --profile core --config Perturb-Eval/configs/tasks.yaml
perturb-eval validate --target core --suite construction
```

This is a **partial-source development build**. It must report D02/D03 and dependent task families as unavailable until they are acquired and processed. The full core release requires their supported coverage; a partial build must not impersonate that release. Add D06 in the chemical phase. Large datasets should be read in backed/chunked mode where compatible with the operation; avoid accidentally materializing a multi-gigabyte sparse matrix as dense float64.

Then register and run one model:

```bash
perturb-eval models resolve --config Perturb-Eval/configs/models/qwen3_1p7b.yaml
perturb-eval models serve --model qwen3_1p7b --port 8100
```

The serving command is long-lived and is run in a separate process or job. In the orchestrator environment:

```bash
perturb-eval baselines fit --profile core --config Perturb-Eval/configs/runs/core_pilot.yaml
perturb-eval harbor render --release core-dev --backend docker
perturb-eval run plan --config Perturb-Eval/configs/runs/core_pilot.yaml
perturb-eval run preflight --plan core-pilot-qwen
perturb-eval run execute --plan core-pilot-qwen
perturb-eval report build --run core-pilot-qwen
```

The example plan ID is created by the config; the implementation should return the actual content-addressed plan/run IDs in receipts. Paths used in generated Harbor jobs must be absolute, with portable logical paths retained in the manifest. A final-test plan must refuse development-mode mutations and record the frozen protocol hash.

### 20.3 Minimum high-level run configuration

This is a proposed Perturb-Eval configuration, distinct from Harbor's native job YAML:

```yaml
schema_version: "1.0.0"
plan_name: core-pilot-qwen
release: core-dev
backend: docker
models:
  - qwen3_1p7b
task_families:
  - P03
  - P05
  - P06
  - P07
  - M01
  - S01
  - S02
split_profile: core_dev
evidence_regimes:
  - closed
  - support
execution_regime: frozen_native
cohort:
  selection: deterministic_group_sample
  selection_seed: 20261206
  max_parent_episodes_per_family: 32
  preserve_complete_panels: true
generation:
  seed: 0
  draws: 1
analysis:
  bootstrap_unit: declared_independent_group
  bootstrap_draws: 2000
  primary_comparison_manifest: configs/runs/core_primary_comparisons.yaml
preflight:
  require_frozen_sources: true
  require_model_manifest: true
  require_no_private_input_dependency: true
  require_supported_capability: true
```

Validate cross-field feasibility: support evidence cannot be requested if the task's split disallows it; episode caps must not truncate a combination or context panel; a task with no matched controls cannot inherit them from an unrelated source. The run planner expands only valid cells and emits every skipped cell with its reason. Model-specific decoding limits come from the frozen model/task protocol, not a universal value in this generic example.

### 20.4 Reproducibility and caching

Cache predictions by a digest of the public episode bytes, native serialized input, checkpoint/components, adapter, evidence/support manifest, decoder, generation settings and draw seed. Include the actual profile subset/sampling seed. Do not include the gold label in a prediction cache key. Regrading changes the scorer/result hash without changing the prediction hash.

Maintain a separate immutable ledger of request start/completion, hardware/software revision, actual tokens/features, raw output, normalized submission, retries and errors. Retries after transport failure must use idempotent request IDs; a retry cannot silently become best-of-N selection. Write files atomically. Resume must never treat a partially written artifact as a valid completed episode.

Preprocessing and source locks are deterministic up to explicitly declared numerical tolerances. If GPU kernels do not reproduce bit-for-bit, record that limitation, seeds, backend determinism settings, and score-level replication tolerance. Exact source/split/public-packet identity is still required.

## 21. Implementation work packages and dependency plan

Use small reviewed work packages with explicit deliverables. The goal is a working vertical slice early, followed by validated scientific breadth. Implementation may be parallelized after the shared contracts are frozen.

```mermaid
flowchart TD
    A["WP0: Contracts and fixtures"] --> B["WP1: Harbor vertical slice"]
    A --> C["WP2: Sources and lineage"]
    A --> D["WP5: Native adapters"]
    C --> E["WP3: Splits and outcomes"]
    E --> F["WP4: Tasks and evidence"]
    B --> G["WP6: Integrated pilot"]
    D --> G
    F --> G
    G --> H["WP7: Diagnostics and review"]
    G --> I["WP8: HPC validation"]
    H --> J["WP9: Frozen release"]
    I --> J
```

**Figure 4.** Native adapters and data acquisition can proceed in parallel once the schemas are stable. Final biological analysis depends on the integrated pilot. HPC is required for an HPC-backed release; a separately labeled Docker-only release need not wait for unavailable cluster access.

### WP0 — Package, scientific contracts and tiny fixtures

**Owner:** integration/schema agent. **Dependencies:** none.

Deliver:

- independent `pyproject.toml`, package entry point and minimal README;
- typed schemas, version policy, status enums, source/model/run registries;
- explicit effect scales, reference frames, intervention modalities and evidence regimes;
- exact synthetic fixtures with no external downloads;
- fixture private/public separation, one malformed answer and one deliberate abstention;
- source/model acquisition gate records without fake placeholder hashes.

**Acceptance:** schemas reject unknown fields and scientific metadata defaults; the S01 example produces its analytically correct answer; unresolved sources/models remain visibly unresolved. Basic install does not import every heavyweight native framework.

### WP1 — Real Harbor vertical slice

**Owner:** Harbor agent. **Dependencies:** WP0.

Deliver:

- Docker task renderer, sanitized metadata, separate verifier and artifact contract;
- deterministic grader, normalized submission parser, oracle/nop scaffolding;
- `PerturbEvalAgent`, typed options and a deterministic mock service used only for infrastructure tests;
- job renderer and explicit infrastructure error policy;
- actual Harbor run receipts for oracle, nop and injected service failure.

**Acceptance:** oracle passes all fixture endpoints, nop fails prediction while retaining a valid evaluation record, private assets are absent from agent-visible mounts/build context, and a frozen submission can be regraded without another model request. A malformed answer is recorded as a model failure; a stopped service is recorded as infrastructure failure.

### WP2 — Source acquisition, field maps and lineage

**Owner:** data agent. **Dependencies:** WP0.

Implement D01 first, D04/D05 next, then D02/D03; D06 can follow in the chemical branch. Fetch small metadata before large matrices. Emit source byte locks, field maps, licenses, dataset cards, control relationships and acquisition gaps.

**Acceptance:** exact legacy row/class inventories are reconciled; count/normalization semantics are confirmed from source metadata; Norman is typed CRISPRa; Adamson's actual 17-condition structure is represented; reprocessed copies and related PerturbQA rows link to their parent source lineage. Missing controls or ambiguous treatment names generate explicit rejected records.

### WP3 — Splits, private outcomes and baselines

**Owner:** data/statistics agent. **Dependencies:** WP2.

Deliver G00–G10 split machinery, experimentally valid effect estimators, four-state label construction, uncertainty policy by source, independent-unit manifest, priors/mean/ridge/retrieval/additive baselines, and fitting-provenance audit.

**Acceptance:** no forbidden lineage/group crosses the declared boundary; all train-fitted artifacts declare and obey their fitting population; unsupported contrasts remain unavailable; legacy labels remain unchanged. Null/permutation fixtures behave as expected, and a constructed underpowered non-significant result is not labeled equivalent.

**Research decision gate:** approve per-source independent-unit and uncertainty interpretation before freezing new biological labels. If the source lacks biological replication, use the conditional-screen label and retain the limitation; do not manufacture replicate IDs to unlock stronger claims.

### WP4 — Task generators, evidence and mechanism references

**Owner:** task/evidence agent. **Dependencies:** WP3; synthetic work can begin after WP0.

Deliver all eligible P01–P10, I01–I02, M01–M04 and S01–S03 constructors, with P11 and unavailable measured rescue panels registered but gated. Build outcome-blind evidence, paired context/composition episodes, reference provenance, and blinded curator forms.

**Acceptance:** every emitted query has a task card, source lineage, eligibility rationale, public evidence policy and private scoring rule. Mutating private outcomes cannot alter public bytes. Held-out arm predictions are requested before any interpretation view can expose those outcomes. No result-driven task selection enters the headline cohort.

### WP5 — Native model adapters

**Owner:** model-interface agents, split by framework when possible. **Dependencies:** WP0; service integration after WP1.

Deliver adapters and manifests for both Qwen controls, CellGemma, CellWhisperer, original C2S, C2S-Scale 2B and Scale 27B. Use separate dependency environments where necessary. Implement capability preflight, native preprocessing, deterministic output normalization, raw-output retention and usage logging.

**Acceptance by family:**

| Family | Required evidence before biological runs |
|---|---|
| Qwen | Verified native chat template; declared thinking/non-thinking condition; valid structured outputs and budget accounting |
| CellGemma | Official-format native input; residual reconstruction fixture; verified reference mean/decoder scale and fitting provenance |
| CellWhisperer | Nonzero transcriptome conditioning through actual encoder/projector; stable repeated-input check; correct candidate/chat normalization |
| Original C2S | Correct legacy checkpoint/tokenizer; native cell sentence; exploratory perturbation protocol explicitly marked |
| C2S-Scale | Distinct 2B/27B manifests; native gene-sentence handling; public biology versus task-adapted checkpoint distinction; no fabricated upstream API |

A family with inaccessible required weights receives a reproducible blocked-adapter report. It does not receive a result from a substitute generic language model under the same name.

### WP6 — Integrated all-family pilot

**Owner:** integration/analysis agent. **Dependencies:** WP1, WP4, WP5.

Run the Section 12 pilot on a shared locked subset and each model's supported native endpoints. Include all non-neural baselines before large-model comparisons. Inspect raw inputs/outputs, coverage, native feature loss, class distributions, costs and representative errors.

**Acceptance:** all five requested families have either a verified pilot result or a precise acquisition/interface blocker; there are no silent model replacements; matched comparisons use the same biological cohort; all claimed endpoints have valid scale mappings. Fix parser/pipeline defects using development episodes only. A blocked family is a documented limitation, not completion of its requested run.

Freeze the scientific release only after the relevant families run successfully or the research lead explicitly accepts a documented reduced-model release.

### WP7 — Reasoning diagnostics and blinded mechanism study

**Owner:** scientific analysis/curation agents. **Dependencies:** WP6.

Deliver the matched ablation matrix, mechanism rubric, independent annotations/adjudication, measured transfer readouts and uncertainty analysis. Keep knowledge-reference matching and causal experimental support separate.

**Acceptance:** diagnostic effects have paired denominators; shuffled inputs are described as sensitivity tests; context counterfactuals use real measurements; outcome-compatible prose cannot rescue a wrong prediction. Model identity is hidden from reviewers. Report small-sample uncertainty and avoid causal claims about internal reasoning from output consistency alone.

### WP8 — Cluster export and operational validation

**Owner:** Harbor/HPC agent. **Dependencies:** WP1, WP5; integration with WP6.

Deliver prebuilt image manifests, Singularity-specific rendering, Slurm templates, worker lifecycle/resume and actual mount/network/isolation checks.

**Acceptance:** the actual cluster produces the same fixture scores as Docker, supports separate verification and transfers required artifacts; network limitations and trusted-adapter scope are recorded. No private files are inherited from broad host binds. Missing cluster access yields `unvalidated`, not “HPC-ready.”

### WP9 — Frozen benchmark release and report

**Owner:** research lead plus release/integration agent. **Dependencies:** WP6–WP7 and WP8 if the release claims cluster validation.

Deliver immutable source/split/task/prompt/model/scorer/run locks, dataset/task/adapter cards, coverage table, metrics and uncertainty, raw prediction references, failure inventory, source licenses, public examples and restricted private assets. Implement the report package in Section 23.

**Acceptance:** another agent can reproduce the tiny fixture, rebuild public tasks from permitted source bytes, run one small baseline, and reproduce reported metrics from frozen submissions. Every claimed supported task/model pair is traceable to a completed run. No planned extension is described as measured performance.

### 21.1 Parallel work rules

The integration agent owns schemas and versioned public interfaces. Data agents own importers/lineage; model agents own native adapters; Harbor agents own rendering/agent/verifier; science agents own endpoint and analysis decisions. Avoid concurrent edits to the same schema without an agreed patch sequence.

Each work package reports: implemented files, decisions, verified behavior, commands/receipts, unresolved issues, and the next dependency it unblocks. Resolve conflicts using this specification and source evidence; document scientifically meaningful deviations in `docs/decisions/`.

### 21.2 Order of scientific expansion

First obtain credible legacy comparability and raw genetic/context results. Next add measured combinations and the small adjudicated mechanism panel. Then add chemical/dose shifts and broader sources. Increase sample counts only after the pilot shows correct semantics and useful coverage. Do not spend the initial budget generating long rationales for thousands of legacy questions before testing whether the underlying outcomes and adapters are valid.

## 22. Required acceptance tests and release gates

These checks address concrete scientific or execution failure modes. They are not a requirement for exhaustive unit tests of trivial serialization or every helper function. Use small counterexamples with independently known expectations and a limited set of source examples.

### 22.1 Construction and statistical semantics

| ID | Test | Passing condition |
|---|---|---|
| T-D01 | Legacy preservation | Imported official question/label IDs and counts match the locked files; any exclusion is separate and documented |
| T-D02 | Count/scale sentinel | A fixture with known counts gives the declared log1p-TP10k endpoint; it is not mislabeled as log2 fold change |
| T-D03 | Matched-control enforcement | A condition with only an unrelated cell-line/batch control is rejected for a matched contrast |
| T-D04 | Modality preservation | CRISPRa, CRISPRi, knockout, guide titration and chemical dose remain distinct through import, split and prompt |
| T-D05 | Uncertainty versus equivalence | A wide interval crossing zero is unresolved; only an interval wholly within the frozen margin becomes equivalent |
| T-D06 | Replication scope | Repeated cells from one culture do not create new biological units; conditional-screen and replicate-population outputs remain distinguishable |
| T-D07 | Measured combination arithmetic | Known single/double outcomes yield the exact interaction on the declared scale; missing single arms block that contrast |
| T-D08 | Adamson coverage | Actual stressor/genotype arms are represented; the builder does not create missing unstressed genotype arms |
| T-D09 | Unbiased headline selection | Swapping model/baseline predictions cannot change selected headline episodes |
| T-D10 | Missingness and censoring | Missing/unexpressed/unmeasured readouts do not become zero expression, no effect, or a negative class by default |
| T-D11 | Feature alignment | Gene identifiers align with matrix columns and author feature metadata; known-bad sci-Plex3 processing is rejected |

### 22.2 Split and information-boundary tests

| ID | Test | Passing condition |
|---|---|---|
| T-L01 | Lineage copies | Reprocessed matrices, duplicate material, guides and derived QA rows obey hard equivalence grouping |
| T-L02 | Canonical interventions | Aliases and reordered combinations cannot cross a forbidden target/combination boundary |
| T-L03 | Family/scaffold grouping | Multi-membership policy is deterministic and reported; no post hoc group reassignment |
| T-L04 | Support permissions | A prohibited treated test arm is unavailable to support/retrieval even if its file exists locally |
| T-L05 | Public outcome independence | Replacing private outcomes leaves public packet bytes and selected evidence IDs unchanged |
| T-L06 | Reference path isolation | Outcome-selected scoring paths, raw labels and hidden reference answers are absent from forward input packets |
| T-L07 | Train-only fitting | Injecting a held-out lineage into a decoder/calibrator/retriever fit makes preflight fail |
| T-L08 | Conversation/cache isolation | An interpretation view cannot alter a later prediction's input state or cache identity |
| T-L09 | Exposure reporting | Known checkpoint-source overlap propagates into every relevant result; a new random split cannot reset it |
| T-L10 | Prior-pilot exposure | Episodes consulted during earlier project prompt/selection work cannot be labeled untouched final test |

### 22.3 Adapter and model-output tests

| ID | Test | Passing condition |
|---|---|---|
| T-M01 | CellGemma residual sign reversal | A positive mean-shift plus negative residual that remains net positive is scored as control-relative up after reconstruction |
| T-M02 | Decoder provenance | Wrong decoder vocabulary/normalization/fit manifest fails before scoring |
| T-M03 | CellWhisperer conditioning | The native transcriptome embedding/projector is actually called; dropping it is detectable and recorded as the explicit ablation |
| T-M04 | Native context budgets | Measured tokenizer/native-feature budgets govern truncation; an inflated arbitrary context setting is rejected |
| T-M05 | C2S rank semantics | A rank-only output cannot silently populate absolute expression or control-relative DE fields |
| T-M06 | Checkpoint identity | Original C2S, Scale 2B/27B and task-adapted variants have distinct immutable manifests/cache namespaces |
| T-M07 | Parser integrity | Contradictory labels/probabilities, duplicate IDs, NaNs, missing required queries and malformed output receive declared failure treatment |
| T-M08 | Artifact safety | Unsafe paths, oversized artifacts, pickled arrays, symlinks or mismatched gene universes are rejected |
| T-M09 | Draw/retry identity | Same request/draw is idempotent; declared different draws change seeds; transport retry cannot select the best answer |
| T-M10 | Confidence provenance | Native probabilities, stated confidence and train-fitted calibration are distinguishable in metrics and labels |

The CellWhisperer test checks that the native conditioning pathway is used and behaves consistently under controlled inputs. It does not require every pair of biological inputs to produce different text, which would be an invalid correctness criterion.

### 22.4 Harbor and backend tests

| ID | Test | Passing condition |
|---|---|---|
| T-H01 | Pinned schema | Generated TOML/YAML parses under the pinned Harbor release without losing required fields |
| T-H02 | Oracle/nop | Oracle receives the known maximum fixture score; nop fails required scientific answers and produces a valid failure record |
| T-H03 | Gold invisibility | Agent-visible filesystem, instruction, environment, service payload and metadata contain no private answers |
| T-H04 | Artifact handoff | Separate verifier receives the exact hashed submission/profile artifacts and cannot depend on agent memory |
| T-H05 | Infrastructure failure | Injected service crash/retry exhaustion yields the declared invalid-reward policy, not a biological zero |
| T-H06 | Verifier-only regrade | Changing a scorer version reuses the original predictions and produces a separately versioned result |
| T-H07 | Singularity export | HPC task tree uses the approved image path and excludes Dockerfiles that would trigger unsupported build resolution |
| T-H08 | Actual cluster boundary | Actual binds, service routing, bootstrap runtime and separate verification pass inspection on the target cluster |
| T-H09 | Frozen protocol | Final-test execution refuses unresolved versions and unrecorded prompt/scorer changes |

### 22.5 Scoring and analysis tests

| ID | Test | Passing condition |
|---|---|---|
| T-A01 | Prior shortcut | A constructed dataset with strong gene prevalence but no intervention signal exposes the gap between ordinary accuracy and within-gene/discrimination measures |
| T-A02 | Known metric values | Small independently calculated binary/three-class/profile examples match metrics, including class-order and tie conventions |
| T-A03 | Unsupported denominators | Unsupported cells, infrastructure failures and model abstentions have distinct, auditable denominator treatment |
| T-A04 | Cluster bootstrap | Duplicating queries inside one biological group does not masquerade as new independent groups |
| T-A05 | Pair integrity | A context/composition panel remains paired under subsampling, ablation and bootstrap |
| T-A06 | Mechanism scoring | A fluent unsupported claim fails evidence grading; a correctly uncertain answer can pass an underdetermined mechanism task |
| T-A07 | Predictive commitment | A correct reference pathway with an incorrect held-out experimental prediction cannot receive full joint mechanism-transfer credit |
| T-A08 | Multiple comparisons | The report identifies preregistered primary contrasts and applies its declared correction/interpretation policy |
| T-A09 | Reproducible aggregation | The same frozen submissions, gold and scorer produce the same result tables within declared numerical tolerance |

### 22.6 Requirement traceability and release gates

| Requirement | Implementation owners | Mandatory gate |
|---|---|---|
| Legacy comparability | Data + analysis | T-D01, T-A01–02 |
| Valid new biological labels | Data + science | T-D02–08, T-D10–11 |
| Generalization claims | Split + science | T-L01–10, T-A04–05 |
| Native model fidelity | Model | T-M01–06, model-specific official-example check |
| Reliable output handling | Model + scorer | T-M07–10, T-A03 |
| Independent verification | Harbor | T-H01–06 |
| Cluster support claim | HPC | T-H07–08 |
| Mechanistic reasoning evaluation | Evidence + science | T-L05–06, T-A06–07 |
| Reproducible final report | Integration + analysis | T-H09, T-A08–09 |

A release gate can be `passed`, `failed`, or `not_applicable` with a reason. “Not run” is not “passed.” A reduced release may mark optional task families unavailable, but cannot waive the semantics or leakage gates for tasks it does include.

## 23. Results package and reporting requirements

### 23.1 Required output artifacts

| Artifact | Required contents |
|---|---|
| `release_manifest.json` | Release/task/source/split hashes, enabled/blocked families, dates, construction versions |
| `run_manifest.json` | Model/components, exposure, native protocol, evidence/adaptation regime, budgets, hardware, code and environment locks |
| `coverage.parquet` | Every planned model/task/split cell, eligibility, supported/attempted/completed/failed counts and reasons |
| `predictions.parquet` | Immutable normalized per-query predictions with episode, condition, model, draw and artifact hashes |
| `execution.parquet` | Usage, native input coverage, latency, status, errors, retries and finish reasons |
| `metrics.parquet` | Stratified metric estimates, denominators, units, uncertainty and reference baseline |
| `comparisons.parquet` | Paired system/ablation differences, effect sizes, uncertainty, primary/exploratory status and adjustment policy |
| `mechanism_reviews.parquet` | Blinded ratings, evidence tier, reference version, reviewer agreement and adjudication |
| `exclusions.parquet` | Every construction/run/metric exclusion, stage, reason and affected lineage |
| `exposure_matrix.csv` | System component × source, status, evidence and unresolved questions |
| `dataset_cards/` | Experimental design, controls, measurement scale, QC, independent units, licenses and coverage limits |
| `task_cards/` | Inputs, truth type, outputs, split, eligible populations, scorers and interpretation limits |
| `adapter_cards/` | Exact native input/output mapping, fitted components, supported tasks, modifications and parity checks |
| `figures/` | Reproducible scientific plots plus source plotting tables |
| `report.md` | Human-readable findings, interpretation, failures and limitations |
| `reproduction.md` | Exact commands/environment references for fixture, one native baseline, task rebuild and regrading |

Private gold and restricted underlying data are not included in a public results package. Public prediction release must also respect source terms and any held-out test policy. Source and object hashes are normally sufficient for reproducibility references where bytes cannot be redistributed.

Minimum metric-table identity columns:

```text
run_id, release_id, system_id, checkpoint_hash, adapter_hash,
task_family, endpoint_id, source_id, split_profile, holdout_axis,
evidence_regime, execution_regime, exposure_status, information_regime,
metric_name, estimate, ci_low, ci_high, confidence_level,
n_parent_episodes, n_conditions, n_independent_groups, n_queries,
n_scheduled, n_supported, n_attempted, n_valid, n_model_failures,
n_infrastructure_failures, n_abstained, denominator_policy,
effect_scale, reference_frame, label_policy_hash, scorer_hash
```

Use explicit nulls for inapplicable values; do not encode “not measured” as zero. Add a declared uncertainty method and grouping key. A single `accuracy` column without population, task and denominator metadata is insufficient.

### 23.2 Required scientific report views

The report should answer the following in order:

1. **What was actually evaluated?** Show source/task/model coverage, independent experimental groups, excluded/unresolved outcomes, and the final-test exposure status.
2. **How well are outcomes predicted?** Show legacy and new endpoints separately, with gene-prior, mean-shift, linear, nearest-neighbor and additive baselines where applicable.
3. **What transfers?** Show target, family, context, combination, study and dose shifts as separate panels. Include both absolute OOD performance and change from a matched in-distribution reference; changes with mismatched cohorts are descriptive.
4. **What information does the system use?** Show paired input/evidence ablations with interval estimates and appropriate invariance/change controls.
5. **Are mechanistic commitments useful?** Cross-tabulate correct/incorrect measured predictions with supported/unsupported mechanism claims, and report accuracy on withheld diagnostic arms.
6. **How uncertain and selective is it?** Show calibration and risk–coverage, with selected-label and all-eligible continuous populations distinguished.
7. **What did it cost and where did it fail?** Show calls, tokens, feature retention, model draw counts, time, hardware and failure categories.

Recommended figures are a task/source coverage heatmap; outcome performance by OOD axis; paired ablation effect plots; mechanism-support versus held-out prediction panels; calibration/risk–coverage curves; and error versus experimental effect size/uncertainty. Every plot must be reproducible from an exported table.

Avoid a single model ranking that pools incomparable capabilities. Publish a **shared supported-cohort comparison** alongside each model's broader native-coverage table. A model offering more endpoints should receive explicit coverage credit, while unsupported endpoints remain visible. If a high-scoring system attempts a narrower population, that fact must be evident from the main display.

### 23.3 Report interpretation rules

A correct outcome with a wrong mechanism is a prediction success and a mechanism failure. A supported mechanism with an incorrect outcome is not a successful perturbation forecast. A synthetically correct counterfactual demonstrates reasoning about the stipulated system, not automatic validity on cells.

A correct explanation that simply repeats an observed response belongs to interpretation. A model that improves only when the answer-compatible reference path is supplied has demonstrated performance under that information regime. A model that responds to shuffled baselines has demonstrated sensitivity; biological usefulness requires performance under valid inputs and measured changes.

Uncertainty should reflect the number of independent experimental groups and the diversity of sources. Millions of cells or thousands of paraphrased queries cannot compensate for one biological setting. Mechanism-score/transfer associations across a handful of related models are exploratory, regardless of the number of gene-level queries.

Report protocol changes and negative results. Do not drop a baseline, task family or adverse ablation because it weakens the biological-reasoning hypothesis. Conversely, an invalid output-scale comparison should be removed as scientifically invalid, with the reason recorded, rather than preserved merely to fill a leaderboard.

## 24. Decisions, acquisition gates and handoff

### 24.1 Decisions made by this specification

| Decision | Rationale |
|---|---|
| Four distinguishable tracks | Prevent observed-response interpretation and graph-reference matching from masquerading as prospective prediction |
| PerturbQA remains an exact legacy slice | Preserve comparability while new raw-data endpoints address its limited selected population |
| Raw genetic, context and combination data form the first core | Provide measured shifts and compositional tests before expanding to very large heterogeneous collections |
| Corrected scPerturb v1.4 for harmonized sci-Plex3 | Prevent an upstream gene-alignment error from corrupting gene-level tasks |
| Multiple named OOD axes | An unseen question, unseen target, unseen context and unseen study support different claims |
| Native model protocols plus explicit common-input comparisons | Respect each model's learned interface while exposing information/representation differences |
| CellGemma reconstruction before control-relative scoring | Residual direction and total treatment-effect direction can differ |
| Original C2S and Scale are separate systems | Public checkpoints, training stages and capabilities differ |
| Brief claims plus withheld experimental predictions | Make mechanism assessment testable without equating long explanations with faithful internal reasoning |
| Group-aware inference and strong simple baselines | Make shortcut behavior, limited independent replication and real incremental value visible |
| Harbor 0.27.0 in an isolated subproject | Match the inspected repository's integration while avoiding an unrelated root upgrade |
| Separate Docker and Singularity exporters | Their image, network and verifier behavior differ materially |
| Full coverage and failure ledger | Prevent silent capability selection or infrastructure failures from distorting biological conclusions |

These defaults are sufficient for agents to begin implementation. Routine engineering choices do not require another broad design discussion. A change to scientific meaning, fitting access, source identity, final-test membership, model identity or exposure claim requires a versioned decision record and revalidation of affected gates.

### 24.2 Acquisition and validation gates still to resolve during implementation

| Gate | Required evidence | Consequence until resolved |
|---|---|---|
| Exact raw-source schemas and controls | Downloaded bytes, field inspection and source-specific mappings | Dependent raw-data endpoints cannot be frozen |
| Actual experimental replication | Verified donor/culture/replicate metadata and design | Conditional-screen scope; no fabricated population-level inference |
| Model components and revisions | Downloaded manifests, archive hashes, licenses and native-example checks | Adapter registered but blocked |
| CellGemma control-relative mapping | Compatible decoder/scale/mean provenance or valid train-only replacement | Restrict to a valid native residual endpoint; no control-relative score |
| Original/Scale perturbation capability | Development-only protocol validation; exact specialized weights if claiming paper reproduction | Frozen exploratory or separately adapted track |
| PertReason data/rights and construction | Accessible immutable files, license and positive field allowlist | Reference profile disabled |
| Cross-modality overlap | Verified target/action/context/time/dose correspondence | P10 remains unavailable for unmatched cases |
| Time/rescue experimental arms | Source with actual complete measured designs and defensible labels | P11/M03 remain planned or sparsely enabled |
| Prospective independent outcomes | New experiments acquired under frozen protocol | No claim of genuinely prospective experimental validation |
| ORCD runtime compatibility | Actual backend, bind, bootstrap, service and verifier smoke receipts | HPC `unvalidated`; Docker validation may proceed |
| Full-sweep resources | Measured pilot throughput/memory/cost and scheduled capacity | Pilot results only; no invented full-grid completion |

A gate is resolved by evidence, not by changing the status string. If a component is unavailable, agents should complete the supported work, produce a precise blocker and keep the missing coverage visible.

### 24.3 Definition of implementation completion

The implementation is complete for a named release when:

- all included task families have real source-backed or explicitly synthetic gold and a frozen construction policy;
- all requested baseline families have completed their agreed supported pilot grid, or a reduced release has been explicitly accepted with exact blockers;
- public/private isolation, split lineage, native semantics and scoring acceptance gates pass;
- each included model/task result can be traced from source bytes and public inputs to a frozen prediction and scorer;
- all runs scheduled in the named release's frozen grid have run to their declared budget, with failures and omissions accounted for; a `core-complete` claim additionally requires the full supported core grid;
- all headline claims match the actual exposure, evidence and generalization regime;
- the report, cards, manifests, scripts and regrading workflow are usable by another agent;
- the existing repository's unrelated experiments remain operational.

An executable synthetic demo alone is infrastructure completion. It is not scientific benchmark completion. A comprehensive source registry alone is planning completion. It is not evidence of completed model evaluation.

### 24.4 Coding-agent handoff prompt

```text
Implement Perturb-Eval in the dedicated Perturb-Eval/ folder of this repository
using Perturb-Eval_spec.md as the specification.

Start with WP0 and WP1: package/schemas, tiny exact synthetic episodes,
Harbor 0.27.0 Docker rendering, separate verification, typed artifacts,
oracle/nop tests, and classified model-service failures. Inspect the current
checkout and applicable AGENTS.md instructions first.

After contracts stabilize, parallelize data/lineage work and native model
adapters. Preserve PerturbQA legacy labels. Use the corrected scPerturb release.
Keep prediction, observed-signature interpretation, mechanism evidence,
and synthetic reasoning separate. Do not let private outcomes influence
public inputs, fitted components or prompt selection.

Implement the named CLI contracts; they are new interfaces, not assumed
existing commands. Use exact source/model locks and native model interfaces.
Complete the all-family development pilot before launching a large grid.
Record unavailable capabilities and data precisely; do not fabricate labels,
checkpoint IDs, measurements, source arms, results, or infrastructure support.

For each work package provide implemented paths, commands/receipts,
acceptance results, scientific deviations and remaining blockers. Finish with
the Section 23 report package and the named release's coverage/failure ledger.
```

## Sources and inspected implementation references

Source checks were made for this specification on 2026-12-06. Repository commit links below identify the inspected snapshot. Mutable model cards/documentation are acquisition leads; implementation must resolve immutable artifacts before execution. Bibliographic links are evidence for factual source/interface descriptions, while benchmark thresholds, task definitions and implementation requirements are proposals in this specification.

### Scientific datasets and benchmark sources

| Reference | Primary source |
|---|---|
| [S01] | PerturbQA paper, arXiv:2502.21290 |
| [S02] | Genentech/PerturbQA repository at the inspected commit |
| [S03] | PerturbQA supplementary/data deposit, Zenodo 14915313 |
| [S04] | Replogle 2022 author processed-data deposit |
| [S05] | scPerturb harmonized data, pinned v1.4, Zenodo 13350497 |
| [S06] | Nadig/TRADE GEO record GSE264667 |
| [S07] | Norman 2019 GEO record GSE133344 |
| [S08] | pertpy Adamson UPR epistasis loader documentation |
| [S09] | Adamson 2016 author manuscript and experimental supplements |
| [S10] | sci-Plex GEO record GSE139944; select sci-Plex3 GSM4150378 |
| [S11] | PertReason author repository at the inspected commit |
| [S12] | Replogle 2020 direct-capture GEO record GSE146194 |
| [S13] | Jost expression-titration paper |
| [S24] | Parse 10-million-PBMC cytokine experimental design/data |
| [S25] | Tahoe-100M author dataset card |
| [S26] | Squair et al., *Confronting false discoveries in single-cell differential expression* |
| [S27] | RELAY evaluation of biological input use and within-gene discrimination |
| [S28] | scPerturb maintainers' report and correction of sci-Plex3 gene-annotation processing |
| [S29] | Earlier PertReasonQA paper, including outcome-conditioned reference-path construction |

### Model sources

| Reference | Primary source |
|---|---|
| [S14] | Official CellGemma model card |
| [S15] | Official Qwen3-1.7B model card |
| [S16] | Official CellGemma two-stage inference tutorial/code |
| [S17] | CellWhisperer paper |
| [S18] | CellWhisperer author release archive directory |
| [S19] | CellWhisperer custom LLaVA worker implementation |
| [S20] | Original C2S 410M diverse-multitask checkpoint card |
| [S21] | C2S-Scale Gemma-2 27B checkpoint card |
| [S22] | Official Cell2Sentence code repository |
| [S23] | C2S-Scale paper, *Scaling Large Language Models for Next-Generation Single-Cell Analysis* |

### Repository and Harbor sources

| Reference | Inspected source |
|---|---|
| [R01] | Target repository main snapshot |
| [R02] | Target repository PreEval snapshot |
| [R03] | Root dependency declarations |
| [R04] | Existing Harbor agent integration |
| [R05] | Existing CellGemma perturbation probe |
| [R06] | Existing signature-benchmark construction |
| [R07] | PreEval C2S adapter |
| [R08] | PreEval CellWhisperer adapter |
| [R09] | Existing perturbation dataset manifest |
| [H01] | Harbor v0.27.0 task configuration models |
| [H02] | Harbor v0.27.0 release |
| [H03] | Harbor v0.27.0 BaseAgent interface |
| [H04] | Harbor v0.27.0 job configuration |
| [H05] | Harbor v0.27.0 verifier-mode/image resolution |
| [H06] | Harbor v0.27.0 verifier and reward handling |
| [H07] | Harbor v0.27.0 oracle agent |
| [H08] | Harbor v0.27.0 typed agent options |
| [H09] | Harbor v0.27.0 error-classification documentation |
| [H10] | Harbor v0.27.0 Singularity backend |

[S01]: https://arxiv.org/html/2502.21290v1
[S02]: https://github.com/Genentech/PerturbQA/tree/df2fe3a7802f2a46a43876b4f8674734aad3a30a
[S03]: https://zenodo.org/records/14915313
[S04]: https://doi.org/10.25452/figshare.plus.20029387
[S05]: https://zenodo.org/records/13350497
[S06]: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667
[S07]: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344
[S08]: https://pertpy.scverse.org/en/1.5.0/api/data/pertpy.data.adamson_2016_upr_epistasis.html
[S09]: https://escholarship.org/content/qt9961h6m4/qt9961h6m4.pdf
[S10]: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944
[S11]: https://github.com/dongkwan-kim/PertReason/tree/076b94497871719ec3bf9ce717a57b8800a6d8a4
[S12]: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146194
[S13]: https://www.nature.com/articles/s41587-019-0387-5
[S14]: https://gemma.ai/models/cellgemma/model-card/
[S15]: https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/README.md
[S16]: https://gemma.ai/models/cellgemma/inference/
[S17]: https://www.nature.com/articles/s41587-025-02857-9
[S18]: https://medical-epigenomics.org/papers/schaefer2025cellwhisperer/data/models/
[S19]: https://github.com/epigen/LLaVA/blob/main/llava/serve/model_worker.py
[S20]: https://huggingface.co/vandijklab/C2S-Pythia-410m-diverse-single-and-multi-cell-tasks
[S21]: https://huggingface.co/vandijklab/C2S-Scale-Gemma-2-27B/blob/main/README.md
[S22]: https://github.com/vandijklab/cell2sentence
[S23]: https://www.biorxiv.org/content/10.1101/2025.04.14.648850v4.full
[S24]: https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/
[S25]: https://huggingface.co/datasets/tahoebio/Tahoe-100M
[S26]: https://www.nature.com/articles/s41467-021-25960-2
[S27]: https://arxiv.org/abs/2611.37414
[S28]: https://github.com/sanderlab/scPerturb/issues/7
[S29]: https://openreview.net/attachment?id=ALWkvFC0O1&name=pdf
[R01]: https://github.com/Mabdel-03/6S978-Project/tree/2557b3b3f997714246992367fd8c2e6d521547e0
[R02]: https://github.com/Mabdel-03/6S978-Project/tree/7b156cb97f8872edd105cdc0253c1366ad9593b4
[R03]: https://github.com/Mabdel-03/6S978-Project/blob/2557b3b3f997714246992367fd8c2e6d521547e0/pyproject.toml
[R04]: https://github.com/Mabdel-03/6S978-Project/blob/2557b3b3f997714246992367fd8c2e6d521547e0/src/dnaharness/harbor_ext/agents.py
[R05]: https://github.com/Mabdel-03/6S978-Project/blob/2557b3b3f997714246992367fd8c2e6d521547e0/src/dnaharness/perturb/cellgemma_probe.py
[R06]: https://github.com/Mabdel-03/6S978-Project/blob/2557b3b3f997714246992367fd8c2e6d521547e0/src/dnaharness/bench/build.py
[R07]: https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/models/c2s.py
[R08]: https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/models/cellwhisperer.py
[R09]: https://github.com/Mabdel-03/6S978-Project/blob/2557b3b3f997714246992367fd8c2e6d521547e0/experiments/perturb_mechanisms/datasets.json
[H01]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/models/task/config.py
[H02]: https://github.com/harbor-framework/harbor/releases/tag/v0.27.0
[H03]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/agents/base.py
[H04]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/models/job/config.py
[H05]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/models/task/verifier_mode.py
[H06]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/verifier/verifier.py
[H07]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/agents/oracle.py
[H08]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/agents/options.py
[H09]: https://github.com/harbor-framework/harbor/blob/v0.27.0/docs-mintlify/jobs/error-classification.mdx
[H10]: https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/environments/singularity/singularity.py



