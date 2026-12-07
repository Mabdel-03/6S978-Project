# RegMech: implementation specification for compositional regulatory-DNA evaluation

**Document:** `spec.md`  
**Specification version:** `0.1.0`  
**Status:** implementation-ready design; empirical benchmark validity remains subject to the gates below  
**Target repository:** `Mabdel-03/6S978-Project`  
**Target branch:** `Mahmoud-PreEval`  
**Repository snapshot inspected:** `7b156cb97f8872edd105cdc0253c1366ad9593b4`  
**Logical benchmark family:** `regmech`  
**Framework:** Harbor, using the repository's `harbor==0.27.*` dependency and existing DNA-serving infrastructure  
**Primary empirical source:** Kim et al., *The dynamic, combinatorial cis-regulatory lexicon of epidermal differentiation*, GEO `GSE158477`  
**Primary scientific goals:** (A) compositional reasoning; (B) compositional reasoning grounded in biological inputs.

## Agent entry point

Read Sections 1–4, 11–13, and 23 before writing code. Then implement the work packages in Section 24 in dependency order. Treat `MUST` as a release requirement, `SHOULD` as a strong default with a recorded reason for deviations, and `MAY` as optional scope. Requirement IDs are stable references for issues, tests, and pull requests.

This document specifies work to be implemented. Paths and commands explicitly marked **existing** were inspected in the pinned repository. All `regmech` modules, schemas, commands, configurations, and tests are **new/proposed**, unless stated otherwise. Do not assume a proposed API already exists. Reconcile branch drift before implementation; do not reset or overwrite unrelated repository changes.

The central design decision is to ship distinct, separately scored tracks. Computing a contrast from four supplied measurements tests composition but does not require DNA. Predicting an unobserved reporter measurement from DNA is an empirical prediction problem and does not, by itself, establish compositional or mechanistic reasoning. The benchmark must make those distinctions visible in its files, experiments, gates, and reports.

### Critical source finding

**None of the 1,517 audited two-motif families has a measured double-disruption sequence equal to the literal combination of its two measured single-disruption edits.** The source independently shuffles the selected positions for each construct; in a double disruption, the shuffle can mix bases across the two selected motif windows. Therefore this source supports measured motif-targeted construct panels and descriptive response contrasts. It does **not** support an unqualified exact-nucleotide factorial epistasis claim. All four actual assayed sequences must be retained. Never synthesize an exact double mutant and give it the measured response of a different assayed sequence. [S2–S5]

This is a hard scientific boundary, not a reason to abandon the useful prediction/composition evaluation. A separate controlled track supplies exact compositional ground truth. Stronger empirical causal claims require a different, verified experimental source.

## Contents

1. [Mission, requirements, and non-goals](#1-mission-requirements-and-non-goals)
2. [Verified repository and source inventory](#2-verified-repository-and-source-inventory)
3. [Scientific claims and task taxonomy](#3-scientific-claims-and-task-taxonomy)
4. [Target definitions and interpretation](#4-target-definitions-and-interpretation)
5. [Data products and trust boundaries](#5-data-products-and-trust-boundaries)
6. [Typed contracts and schemas](#6-typed-contracts-and-schemas)
7. [Source ingestion, normalization, uncertainty, and QC](#7-source-ingestion-normalization-uncertainty-and-qc)
8. [Splits and contamination control](#8-splits-and-contamination-control)
9. [Task construction and evidence closure](#9-task-construction-and-evidence-closure)
10. [Controlled generation and achievable task counts](#10-controlled-generation-and-achievable-task-counts)
11. [Repository implementation layout](#11-repository-implementation-layout)
12. [Harbor integration and execution contracts](#12-harbor-integration-and-execution-contracts)
13. [Model capability registry and adapters](#13-model-capability-registry-and-adapters)
14. [Biological tools and intermediate representations](#14-biological-tools-and-intermediate-representations)
15. [Output parsing, scoring, and failure accounting](#15-output-parsing-scoring-and-failure-accounting)
16. [Required baselines and training regimes](#16-required-baselines-and-training-regimes)
17. [Protocol for probing compositional reasoning: goal A](#17-protocol-for-probing-compositional-reasoning-goal-a)
18. [Protocol for probing grounded composition: goal B](#18-protocol-for-probing-grounded-composition-goal-b)
19. [Statistical analysis and sample-size planning](#19-statistical-analysis-and-sample-size-planning)
20. [Configuration and CLI contract](#20-configuration-and-cli-contract)
21. [Reproducibility, execution, caching, and recovery](#21-reproducibility-execution-caching-and-recovery)
22. [Acceptance and regression tests](#22-acceptance-and-regression-tests)
23. [Release gates and permitted conclusions](#23-release-gates-and-permitted-conclusions)
24. [Coding-agent work packages](#24-coding-agent-work-packages)
25. [Reports and deliverables](#25-reports-and-deliverables)
26. [Extensions and deferred scope](#26-extensions-and-deferred-scope)
27. [Definition of done](#27-definition-of-done)
28. [Sources and pinned implementation references](#28-sources-and-pinned-implementation-references)

---

## 1. Mission, requirements, and non-goals

### 1.1 Product to build

Build a reproducible benchmark package inside the existing repository that:

1. Curates a public regulatory-DNA perturbation dataset with auditable sequence, assay, and intervention provenance.
2. Generates Harbor tasks from complete biological families rather than unrelated multiple-choice questions.
3. Evaluates native DNA reasoning models, general language models, models with biological tools, and supervised sequence/readout baselines under explicit information and compute contracts.
4. Separates input interpretation, composition, empirical prediction, calibration, and evidence grounding.
5. Includes falsification experiments capable of showing that the proposed evaluation is solvable without the intended biological input or without the intended composition.
6. Produces reproducible reports whose conclusions are limited to the evidence actually obtained.

### 1.2 Core requirements

| ID | Requirement |
|---|---|
| REQ-GOV-001 | Preserve existing KEGG, VEP, `rulecomp`, `regcomp`, and other BioMirage results, prompt contracts, scoring rules, and task formats. New behavior is additive and versioned. |
| REQ-GOV-002 | Maintain separate empirical, controlled, oracle-evidence, predicted-evidence, and native-input results. Never silently pool them into one score. |
| REQ-GOV-003 | Every empirical target must trace to an actual assayed construct, context, source file, normalization version, and uncertainty calculation. |
| REQ-GOV-004 | Every task must declare precisely what the solver can see, what is hidden, what tools are permitted, and what claim its score can support. |
| REQ-GOV-005 | Freeze biological splits before generating prompt variants or training task-specific predictors. All related views remain in the same split. |
| REQ-GOV-006 | Run strong partial-information and non-LLM baselines. Baseline failure is not proof that internal reasoning occurred. |
| REQ-GOV-007 | Treat valid abstention, unresolved measurements, unsupported model protocols, malformed outputs, and infrastructure failures as distinct states. |
| REQ-GOV-008 | Make source limitations and failed scientific gates machine-readable and visible in the main report. |
| REQ-GOV-009 | Do not use evaluation labels, published outcome categories, hidden measurement derivatives, or test-trained tools in agent-visible inputs. |
| REQ-GOV-010 | Require both a real Harbor smoke run and host-side independent rescoring. TOML validation alone is insufficient. |

### 1.3 What the initial release does not establish

The initial empirical release does not establish endogenous gene regulation, physical TF–TF binding, a unique molecular mechanism, exact-edit epistasis, transfer to unrelated cell types, or faithful access to a model's internal reasoning. Reporter activity, a sequence motif match, TF expression, occupancy, and causal regulatory action are different quantities.

A model may solve a task using a compact statistical predictor. That is a legitimate result. The evaluation must characterize the behavior and information dependence rather than define successful prediction as reasoning by construction.

Do not require long private reasoning traces. Request concise, typed evidence statements and externally checkable computations. A convincing explanation is not empirical mechanism ground truth.

### 1.4 Scope priorities

- **P0, required:** source audit; measured-panel normalization; grouped splits; A evidence-composition tasks; B held-out-construct tasks; controlled composition diagnostics; Harbor writer, agent, verifier, collector; deterministic and learned baselines; leakage tests; pilot validity report.
- **P1, required before a scientific comparison:** multiple compatible models; native/predicted/oracle ladder; matched ablations; repeated runs where stochastic; calibration; group-level uncertainty; frozen evaluation manifest.
- **P2, optional:** context-transfer variants with additional context measurements; hypothesis discrimination; budgeted measurement selection; additional empirical datasets.
- **Out of scope for v1:** wet-lab construction, new experimental labels, unrestricted web agents, mechanistic labels inferred only from prose, and large unvalidated expansions of the task count.

## 2. Verified repository and source inventory

### 2.1 Existing repository interfaces

The following were inspected at the pinned commit. Coding agents must read the current versions and identify any changes before using these contracts. [R1–R10]

| Existing path | Relevant behavior | Consequence for implementation |
|---|---|---|
| `pyproject.toml` | Core Python is `>=3.11`; Harbor extra pins `harbor==0.27.*`; Harbor orchestration needs Python 3.12. Model environments have separate dependencies. | Keep lightweight dataset/scoring code independent of heavyweight model imports. Pin the resolved Harbor patch version in run manifests. |
| `src/dnaharness/bm/harbor.py` | `TaskWriter` creates Harbor directories, opaque task names, `environment/inputs.json`, hidden gold, and `_meta/{index,payload}.jsonl`. | Reuse naming/path helpers and add a family-specific verifier without changing legacy scorers. |
| `src/dnaharness/adapters/common.py` | Writes task schema `1.4`, `/task` workdir, shared verifier mode, SIF/image path, shell oracle, and verifier files. | Reuse the existing environment convention and test it with the actual Harbor installation. |
| `src/dnaharness/bm/runner.py` | Batch tasks expose inputs and selected payload entries; `AnswerWriter` writes resumable `answers.jsonl`. It does not include `instruction.md` in its `Task` object. | A new runner must explicitly load the full instruction and typed schema; do not silently drop the question. |
| `src/dnaharness/harbor_ext/agents.py` | Existing direct/RLM agents implement the repository's older question/reference/variant payload contract. | Implement dedicated RegMech agents or a verified schema-dispatched adapter. Merely generating Harbor folders is insufficient. |
| `src/dnaharness/jobs.py` | Renders repository job specs to `harbor_config.yaml` and `serve.json`; access checks classify the top-level dataset family. | Register new arms and distinct train/dev/eval dataset roots. Preserve existing job behavior. |
| `src/dnaharness/serving/native.py` | Native DNA insertion uses a handle map; root route resolves handles only in the first user message; maximum four resolved handle occurrences per call. | Render each sequence handle once, count occurrences after rendering, and fail unsupported multi-input protocols before launch. |
| `src/dnaharness/serving/native.py` | `load_handle_map` reads `_meta/handles.json`, not the BioMirage writer's `payload.jsonl`. | Export both registries with consistency checks and precompute the encoder cache. |
| `src/dnaharness/bm/models/chatnt_ood.py` and `ood_prompt.py` | Existing OOD interface is oriented around a single sequence and a binary criterion. | It is not automatically compatible with multi-construct numeric reasoning. Add and validate a new protocol or mark that cell unsupported. |
| `src/dnaharness/bm/collect.py` | Existing collection is centered on batch `answers.jsonl`; it is not a complete new-family Harbor result adapter. | Implement canonical ingestion for both Harbor trials and batch outputs, including shards and failed attempts. |
| `configs/data_access.yaml` | Access classes apply to dataset roots. | A single root containing train and eval children does not, by itself, enforce their separation. |

Do not hardcode a user's cluster path, GPU model, installed checkpoint, or Slurm allocation. Resolve paths through `dnaharness.config` and model/experiment manifests.

### 2.2 Empirical source design

Kim et al. assayed regulatory inserts containing designed motif perturbations in differentiating primary keratinocytes, with reporter measurements at days 0, 3, and 6. The deposited panel includes individual and joint motif disruptions, barcode replication, and four biological RNA replicates per day. The source selected loci using model-derived criteria; it is enriched for candidate interactions and is not an unbiased survey of all motif pairs. [S1–S5]

The source is suitable for an empirical **motif-targeted construct response panel**. Preserve that terminology until a stronger claim passes its specific gate.

### 2.3 Audited inventory, before benchmark QC

These are reproducible counts from the deposited files, not the number of independent validated reasoning tasks. Recompute them in the ingestion audit and fail or require an explicit source-version change if they differ.

| Quantity | Audited value | Interpretation |
|---|---:|---|
| All design rows | 96,080 | Includes other study/control designs. |
| All raw-count rows | 95,216 | Some design barcodes have no count row. |
| `ggr` design rows | 77,090 | Barcoded rows, not independent constructs. |
| `ggr` construct IDs | 7,709 | Includes controls and the separate triple-motif panel. |
| Complete two-motif families | 1,517 | Four canonical states per family. |
| Distinct two-motif labels | 79 | Source label diversity, not 79 independent mechanisms. |
| Pair-family state sequences | 6,068 | Four per family; each has ten barcode designs. |
| Unique pair-family wild-type inserts | 1,342 | Duplicates must stay together in splitting. |
| Unique parent genomic region IDs | 1,196 | More conservative than counting families independently. |
| Components after 1 kb feature-overlap and exact/RC sequence grouping | 1,192 | Preliminary input-only grouping; near-homology checks can merge further. Largest component has ten families. |
| Complete three-motif families | 19 | One motif triple; exploratory only. |
| Strict exact-edit factorial pair families | **0** | No-go for exact-edit interaction claims from this source. |

Each `ggr` `sequence.nn` is a 160 bp A/C/G/T insert. `sequence.mpra` is a 225 bp construct containing adapters/restriction sequences/barcode. `sequence.motif_mut.string` is empty in this deposit. Using the latter as a mutant sequence or treating `sequence.nn` as a 1 kb genomic window would be a data bug. [S2–S5]

### 2.4 Download manifest

Use HTTPS downloads into an immutable source cache. Save source URL, accession, retrieval timestamp, bytes, SHA-256, source license/access terms, and parser version. Never commit large source files to Git unless repository policy explicitly requires it.

| File | SHA-256 |
|---|---|
| `GSE158477_RAW.tar` | `4394b6e1a8745596deb93b57a98e393daba794e6af5fcc38362d41965b012344` |
| `GSE158477_ggr.counts.raw.mat.txt.gz` | `363e322e59561a9fb0abd8ec2df2a5db12fea0f999636429a71632c4387e53e5` |
| `GSM4801404_mpra.seqs.run-0.txt.gz` | `036f3e3f095f02a723226070e4e8f9cbdddce6762531e22ec6c82309ebaac40c` |
| `GSM4801404_sequences.fa.gz` | `530fdaabdb2569d979f9d07e8ff76294bc9893bf2ab988c6f7261d1c1fe438c2` |
| `GSM4801404_plasmid.dedup.counts.txt.gz` | `833f5a71d8accf7ea54e799cb0d84dc5f1f07eb96e17653894853bf8f934a4cd` |

Download locations:

```text
https://ftp.ncbi.nlm.nih.gov/geo/series/GSE158nnn/GSE158477/suppl/GSE158477_RAW.tar
https://ftp.ncbi.nlm.nih.gov/geo/series/GSE158nnn/GSE158477/suppl/GSE158477_ggr.counts.raw.mat.txt.gz
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4801nnn/GSM4801404/suppl/GSM4801404_mpra.seqs.run-0.txt.gz
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4801nnn/GSM4801404/suppl/GSM4801404_sequences.fa.gz
https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4801nnn/GSM4801404/suppl/GSM4801404_plasmid.dedup.counts.txt.gz
```

Use the direct file or the matching tar member; do not treat them as independent data sources. Extract archives safely, rejecting absolute paths and traversal. Checksums are integrity/version checks, not a substitute for scientific validation.

## 3. Scientific claims and task taxonomy

### 3.1 Four different questions

The system must distinguish:

1. **Input interpretation:** Can the model identify a supplied sequence change, motif score, context descriptor, or measured value?
2. **Composition:** Can it combine multiple accessible facts using a stated relationship and update the consequence when premises change?
3. **Empirical prediction:** Can it predict a withheld assay outcome in held-out biological systems?
4. **Mechanistic inference:** Does the evidence discriminate a causal explanation from plausible alternatives?

Success at one does not automatically establish the next. In particular, a task with all four measured outcomes visible has no remaining need for DNA to compute their contrast.

### 3.2 Required tracks

| Track ID | Input | Hidden/scored target | Permitted claim |
|---|---|---|---|
| `atomic` | Actual DNA or supplied evidence, depending on subtask | Edited positions, verified substring, table lookup, reproducible motif score | Input reading and interface competence. |
| `A_observed` | Four measured construct values at one day, or eight at two days; stated definitions | Assay contrast and/or contrast difference | Composition of accessible measured evidence. DNA is unnecessary. |
| `A_predicted` | Frozen, out-of-fold upstream predictions and their provenance | Both the contrast of predictions and agreement with measured contrast, scored separately | Downstream composition versus upstream prediction error. |
| `A_premise` | Explicitly hypothetical numeric premises derived from A-format tasks | Recomputed consequence under those premises | Sensitivity to relevant premises and algebraic composition, not a new experiment. |
| `B_panel` | Actual four inserts, context, approved non-outcome annotations; no outcomes from the family/region | Four responses and derived contrast at a day | Empirical sequence/context response-profile prediction. |
| `B_missing` | Actual four inserts; target context; measured `y00`, `y10`, `y01` at that context | Held-out actual `y11` and derived contrast | Incremental prediction of the designed-double construct beyond accessible measurements. |
| `B_transport` | Actual inserts; complete source-day panel; target-day `y00`, `y10`, `y01`; target context | Target-day `y11` and change in contrast | Conditional prediction across the measured timepoints. |
| `C_grounded` | DNA, explicit synthetic regulatory-rule graph, and declared synthetic context | Deterministic response derived from sequence-extracted predicates | Controlled composition grounded in DNA under a known, artificial mechanism. |

`B_missing` is the primary empirical v1 task. `A_observed` and `C_grounded` are required diagnostic tracks. `B_panel` is required for a measured response-profile check but may use a smaller preregistered subset for expensive models. `B_transport` is a secondary task, not evidence of transfer to an unrelated cell type.

For each track, register a machine-readable `claim_level` and a `target_definition_id`. A leaderboard must never average A, B, and C scores into an unlabeled “biological reasoning” number.

### 3.3 Information profiles

Every task/run must declare one of the following or a separately versioned extension:

- `evidence_only`: permitted measurements and context; no DNA or sequence-derived annotations.
- `dna_context`: actual biological inserts and verified context description.
- `dna_design_context`: above plus intended perturbation labels and source-verified motif identities. These are design annotations, not observed binding loss.
- `dna_features_context`: above plus reproducible, permitted sequence-derived features.
- `dna_external_context`: independently measured context features, with their own provenance and availability contract.
- `predicted_facts`: frozen estimates produced without held-out target labels.
- `oracle_sequence_facts`: exact substring/edit facts and deterministic sequence annotations; no hidden reporter response.
- `oracle_outcomes`: measured values supplied for A composition diagnostics only.

The same model under different profiles is a different experimental condition. Record both the biological information available and how it was represented: raw nucleotides, native encoder input, tool output, or text facts.

The track defines measurement visibility; the profile defines biological representation and additional features. For example, the full `B_missing` condition retains its three authorized observations even when its profile is named `dna_design_context`. A named ablation may remove an information source, but the renderer must not infer removal from a shortened profile name.

### 3.4 Claim labels

Use these report labels:

```text
engineering_validated
controlled_composition_supported
observed_evidence_composition_supported
empirical_prediction_supported
incremental_sequence_value_supported
grounded_compositional_behavior_supported
mechanistic_hypothesis_supported_by_additional_evidence
inconclusive
unsupported_by_source
```

These labels are separate flags, not an automatic ordinal ladder. `mechanistic_hypothesis_supported_by_additional_evidence` requires evidence beyond the basic reporter panel. No flag may be inferred simply because another flag passed. Every flag carries a scope: controlled provided-rule behavior, measured evidence composition, or empirical predictive behavior. Passing A and B separately does not establish that the empirical prediction was internally produced by a compositional mechanism.

## 4. Target definitions and interpretation

### 4.1 Canonical states

For a two-motif family `g`, use canonical states:

- `00`: source native/reference insert.
- `10`: designed disruption of motif A.
- `01`: designed disruption of motif B.
- `11`: designed joint disruption of A and B, using its actual assayed insert.

Verify source combo orientation from the generating code and sequence audit. Persist the mapping from source codes to canonical states. Do not sort strings and assume their biological meaning. “Disruption” describes the intended design; it does not certify elimination of TF binding.

Let `S[g,s]` be the actual insert of state `s`. Let `y[g,s,t]` be normalized reporter activity on the declared scale at timepoint `t`.

### 4.2 Derived quantities

On the primary benchmark log2 RNA/plasmid ratio scale:

```text
contrast_10_vs_00 = y10 - y00
contrast_11_vs_01 = y11 - y01
contrast_01_vs_00 = y01 - y00
contrast_11_vs_10 = y11 - y10
epsilon_t         = y11_t - y10_t - y01_t + y00_t
delta_epsilon_tu  = epsilon_u - epsilon_t
additive_y11_hat  = y10 + y01 - y00
```

Call `epsilon` **assay-scale nonadditivity** or **four-construct contrast**. Zero on this log scale corresponds to a multiplicative null on the untransformed positive ratio scale. Positive/negative values do not automatically mean molecular synergy/antagonism. For two designed losses, a positive residual may represent a smaller loss than the log-additive prediction.

For the current source, the sequence differences between independently scrambled constructs also contribute to this contrast. Do not label it the isolated causal interaction of the two exact single edits.

Use these neutral arm-contrast names for this source. In `11` versus `01`, the B-window scrambled bases are not necessarily held fixed, so “the effect of A conditional on B” would be an unjustified causal description. Conditional-effect names may be used only for a separately validated strict factorial or controlled intervention.

### 4.3 Strict factorial audit

For equal-length substitution-only inserts, compute:

```python
D_A = {i for i in range(len(S00)) if S00[i] != S10[i]}
D_B = {i for i in range(len(S00)) if S00[i] != S01[i]}
strict = (
    bool(D_A) and bool(D_B)
    and not (D_A & D_B)
    and all(S11[i] == S10[i] for i in D_A)
    and all(S11[i] == S01[i] for i in D_B)
    and all(S11[i] == S00[i] for i in set(range(len(S00))) - D_A - D_B)
)
```

Set `factorial_status` to `strict_nucleotide_factorial`, `motif_state_panel_only`, `incomplete`, or `invalid_mapping`; save individual failure reasons. Overlapping edits and indels require a separately validated edit algebra. Observed changed positions are not necessarily the entire intended scramble window, because some bases can remain unchanged after shuffling.

**REQ-SCI-001:** The pinned Kim source must audit to zero strict pair families. If an implementation reports hundreds of strict families, assume a mapping or reconstruction bug until independently resolved.

### 4.4 Continuous targets, classes, and uncertainty

Continuous response/contrast targets are primary. Classification is optional and requires a preregistered practical margin `delta`, confidence convention, and sufficient precision.

Given an interval `[L,U]` for a contrast:

```text
positive             if L > +delta
negative             if U < -delta
equivalent_to_null   if L >= -delta and U <= +delta
unresolved           otherwise
```

Do not treat failure to reject zero as equivalence. `unresolved` describes the measurement's evidential status, not a fourth biological mechanism. Predictive probabilities should ordinarily describe the latent contrast categories `negative`, `practical_null`, and `positive`; the measurement uncertainty must be integrated or reported separately. If a separate task predicts the four-way observed evidence status, label that task accordingly.

Do not force a numerical equivalence margin without assay justification. The default configuration has `equivalence_margin_log2: null`, which disables class-based headline claims until a versioned margin is justified on development/control data. Continuous evaluation remains available.

### 4.5 Identifiability

Three measured responses do not determine a fourth biological response. Multiple mechanisms and sequence-specific effects can agree on the observed singles and disagree on the double. The additive formula is a baseline assumption, not a ground-truth law.

The B tracks ask whether biological input improves forecasting under this uncertainty. They cannot guarantee deductive solvability. If source precision or conditional sequence information is inadequate, retain the tasks as exploratory prediction diagnostics and do not advertise validated sequence-required reasoning.

## 5. Data products and trust boundaries

### 5.1 Build graph

Implement a dependency-tracked pipeline:

```text
source manifest -> immutable downloads -> parsed records -> source audit
-> input-only biological grouping -> train/dev/eval split manifests
-> frozen normalization/QC configuration -> measurement and target tables
-> allowed feature/readout fitting on train, selection on dev
-> episode visibility manifests -> Harbor tasks and private evaluator bundle
-> model runs -> canonical trial records -> independent rescoring -> reports
```

Source-level label-independent parsing may precede splitting. Any learned transformation, threshold selection, prompt selection, feature selection, or assay-based choice must respect the frozen split contract. Technical library-size offsets from the deposited assay are permitted measurement normalization; distinguish them from fitted predictive models and document their dependence on the full library. Never claim complete assay independence across splits when they share an experimental library.

### 5.2 Storage classes

| Class | Examples | Solver access |
|---|---|---|
| Public source cache | Original count/design files, supplementary source code | None during closed-world evaluation. |
| Private curated data | All measurement targets, source IDs, provenance DAG, split groups | Evaluator/build processes only. |
| Training package | Authorized train DNA, labels, context | Only in explicitly trained/retrieval conditions. |
| Agent task package | Whitelisted inputs, instructions, permitted tool definitions | Yes, for the current episode. |
| Gateway biological payload | Allowed DNA strings/embeddings and approved feature models | Gateway only, constrained to episode-allowed handles. |
| Verifier bundle | Gold, scorer, target uncertainty, oracle answer | Available after the solver phase or in a separate evaluator boundary. |
| Run logs | Predictions, calls, token/latency usage, failures | Collector; never a cross-episode memory channel. |

**REQ-SEC-001:** Construct agent-visible records by an allowlist. Do not serialize a source row and remove a few known columns.

**REQ-SEC-002:** `_meta/index.jsonl` contains gold in the existing writer and must never be mounted into the agent environment or handed to a model adapter. The gateway's handle registry must be exported from a label-free projection.

**REQ-SEC-003:** A closed-world run must prevent access to source outcomes through filesystem mounts, external network, retrieval tools, previous trial logs, or cached tool responses. A dead proxy setting alone is not a complete isolation guarantee.

### 5.3 Dataset roots and access policy

Use separate top-level dataset families for access control, while retaining logical family `regmech`:

```text
<datasets>/bm-regmech-train/<release_id>/<condition>/<task_name>/
<datasets>/bm-regmech-dev/<release_id>/<condition>/<task_name>/
<datasets>/bm-regmech/<release_id>/<condition>/<task_name>/
<datasets>/bm-regmech-smoke/<release_id>/<condition>/<task_name>/
```

Add `bm-regmech-train` only to the train class, `bm-regmech-dev` only to dev, and `bm-regmech` only to eval in `configs/data_access.yaml`. Use explicit `out_dir` when wrapping `TaskWriter`; its default family root is insufficient for this separation. Every RegMech job must set `purpose`. Omission of purpose must fail the new RegMech CLI, even though legacy jobs may omit it.

Add `bm-regmech-smoke` to the existing `plumbing` class and use `purpose: plumbing` for synthetic engineering smoke runs. No empirical evaluation labels belong in the smoke root.

The release directory contains its own `_meta` beside condition directories, preserving the batch runner's sibling lookup convention. A release is immutable after freeze. Builds use a staging directory and atomic publish/rename; one writer owns a release at a time.

Pass full condition paths such as `bm-regmech/<release_id>/<condition_id>` to the job renderer, or use a release-specific `dataset_root` with unqualified condition names. Never pass the release root as a dataset of tasks. Resolve collection paths from the release manifest; old default `dataset_root("regmech")`/index loaders do not understand this extra release level.

### 5.4 Provenance and decisions

Persist `source_manifest.json`, `build_manifest.json`, `decision_log.jsonl`, `attrition.parquet`, `schema_versions.json`, and `release_manifest.json`. A decision record includes requirement ID, previous/new value, rationale, source/evidence, responsible implementation commit, whether it touches labels or splits, and whether a new release ID is required.

Source corrections, changed normalization, changed split components, changed target definitions, or changed equivalence margins require a new dataset release. Prompt-only revisions still require a new prompt/condition hash and cannot overwrite earlier scores.

## 6. Typed contracts and schemas

### 6.1 General schema rules

Implement typed Python records and exported JSON Schema documents. The scorer/verifier must remain runnable with the standard library; a host-side schema library may validate builds, but do not introduce an undeclared sandbox dependency. Every serialized record has `schema_version`. Unknown fields fail validation at a trust boundary. All numeric values must be finite; JSON `NaN` and infinities are forbidden. Missing values are `null` with an explicit reason, not zeros.

Use UTF-8, stable key ordering for hashes, and normalized uppercase DNA. Coordinates are **0-based, half-open, relative to the 160 bp insert** unless a field explicitly says otherwise. Source genomic intervals retain their build and source coordinate convention in private records. Do not equate a 1 kb source feature interval with the assayed insert without a verified mapping.

Maintain separate private curation schemas, public episode schemas, output schemas, and run schemas. A single giant dictionary reused across boundaries is prohibited.

### 6.2 Required private records

| Record | Required fields and invariants |
|---|---|
| `SourceFile` | `source_id`, `accession`, `url`, `sha256`, `bytes`, `retrieved_at_utc`, `license_status`, optional archive/member hashes. |
| `Construct` | `construct_id`, `source_example_id`, `source_combo`, `canonical_state`, `insert_dna`, `insert_sha256`, `length`, `assay_orientation`, source row references, barcode IDs, source targeting annotations, verified edit differences. |
| `Family` | `family_id`, ordered intended motif labels, four construct references, source region/feature intervals, genome build, `factorial_status`, audit reasons, identity-control flag, split component ID. |
| `RawObservation` | Construct/barcode/sample IDs, day, experiment-replicate ID, RNA count, shared plasmid count/reference, source missingness status, source row references. |
| `Measurement` | `measurement_id`, construct/context IDs, scale/normalization ID, point estimate, replicate estimates, uncertainty method/version, interval/SE when valid, covariance block reference, QC flags, dependency node IDs. |
| `DerivedTarget` | `target_id`, target definition, primitive measurement IDs, coefficients/operation, point estimate, interval/SE, optional evidence class, equivalence-margin version, factorial status. |
| `Feature` | Feature ID, construct/context ID, value/units, `observed|computed|predicted`, producing tool/model and revision, training split hash, parents, uncertainty, permitted profiles. |
| `SplitAssignment` | Family and component IDs, split, generalization axis, fold, purge reason, grouping algorithm/config hash, input-only clustering evidence. |
| `VisibilityManifest` | Episode/query IDs, allowed primitives/features/constructs/tools, hidden primitives, allowed training/reference set, provenance-closure result, field allowlist hash. |
| `Gold` | Scorer/version, target definitions and measurements, expected A/controlled answers, empirical estimates and uncertainty, scoring tolerances, required evidence checks, split/component IDs, source/build hashes. |
| `ExpectedTrial` | Run fingerprint, task/query/family/component IDs, model/adapter/condition, attempt index/seed, compatibility status, budget, expected result location. |

A barcode is an observation key; it must not become an independent biological family or a model-visible biological feature.

### 6.3 Public episode schema

The public input must contain only episode-authorized fields. The following illustrative JSON shows a `B_missing` task. Values here are synthetic documentation examples, not a released biological example. The four handles below are format examples and must resolve to real authorized inserts in a generated task.

```json
{
  "schema_version": "regmech.input.v1",
  "task_kind": "regmech",
  "episode_id": "ep_opaque_001",
  "track": "B_missing",
  "input_profile": "dna_design_context",
  "target_definition_id": "logratio_four_construct_v1",
  "contexts": [
    {
      "context_id": "ctx_0",
      "evidence_id": "ev_context_0",
      "system": "primary_human_keratinocyte_reporter_assay",
      "differentiation_day": 0,
      "evidence_ids": ["ev_context_0"]
    }
  ],
  "constructs": [
    {"construct_id": "c0", "design_state": "00", "dna_handle": "<DNA:0000000000000001>", "length_bp": 160},
    {"construct_id": "c1", "design_state": "10", "dna_handle": "<DNA:0000000000000002>", "length_bp": 160},
    {"construct_id": "c2", "design_state": "01", "dna_handle": "<DNA:0000000000000003>", "length_bp": 160},
    {"construct_id": "c3", "design_state": "11", "dna_handle": "<DNA:0000000000000004>", "length_bp": 160}
  ],
  "observations": [
    {"evidence_id": "ev_y00", "construct_id": "c0", "context_id": "ctx_0", "value": 2.0, "unit": "log2_rna_plasmid_ratio"},
    {"evidence_id": "ev_y10", "construct_id": "c1", "context_id": "ctx_0", "value": 1.2, "unit": "log2_rna_plasmid_ratio"},
    {"evidence_id": "ev_y01", "construct_id": "c2", "context_id": "ctx_0", "value": 1.6, "unit": "log2_rna_plasmid_ratio"}
  ],
  "targets": [
    {"target_id": "target_y11", "kind": "activity", "construct_id": "c3", "context_id": "ctx_0", "unit": "log2_rna_plasmid_ratio"},
    {"target_id": "target_epsilon", "kind": "four_construct_contrast", "context_id": "ctx_0", "unit": "log2_rna_plasmid_ratio", "formula": "y11-y10-y01+y00"}
  ],
  "allowed_tools": [],
  "response_schema": "regmech.answer.v1",
  "evidence_policy": {
    "max_claims": 6,
    "request_sequence_claim": true,
    "request_context_claim": true,
    "request_computation_claim": true
  }
}
```

The rendering layer chooses **one** biological representation: `dna_handle` resolved through the native path, raw `dna` text, or permitted facts. A task should not accidentally show both raw and native DNA unless its named condition explicitly intends both. In a native prompt, include each handle once; references elsewhere use `construct_id`.

Do not expose stable source identifiers, genomic coordinates, author trajectory labels, hidden target uncertainty, or a full covariance block containing hidden values by default. Public uncertainty for visible observations is allowed only if its computation respects the visibility contract.

### 6.4 Answer schema

Use one structured final answer, not an arbitrary essay. The answer must support prediction scoring even if its evidence statements are absent or incorrect; those failures get separate component scores.

```json
{
  "schema_version": "regmech.answer.v1",
  "episode_id": "ep_opaque_001",
  "predictions": [
    {
      "target_id": "target_y11",
      "point": 0.7,
      "interval": {"level": 0.9, "lower": -0.1, "upper": 1.5},
      "class_probabilities": null,
      "abstain": false
    },
    {
      "target_id": "target_epsilon",
      "point": -0.1,
      "interval": {"level": 0.9, "lower": -0.9, "upper": 0.7},
      "class_probabilities": null,
      "abstain": false
    }
  ],
  "claims": [
    {
      "claim_id": "cl_context",
      "kind": "context_value",
      "evidence_ids": ["ev_context_0"],
      "context_id": "ctx_0",
      "field": "differentiation_day",
      "value": 0,
      "epistemic_status": "observed"
    },
    {
      "claim_id": "cl_calc",
      "kind": "linear_combination",
      "evidence_ids": ["ev_y00", "ev_y10", "ev_y01"],
      "operands": ["prediction:target_y11", "ev_y10", "ev_y01", "ev_y00"],
      "coefficients": [1.0, -1.0, -1.0, 1.0],
      "result": -0.1,
      "epistemic_status": "computed"
    }
  ],
  "limitations": ["The withheld response is predicted, not determined by the three visible measurements."]
}
```

This example intentionally omits a sequence claim; prediction can be schema-valid while sequence-evidence coverage is incomplete. Do not force a model to invent a DNA observation in order to submit a forecast.

Register a discriminated union of claim types:

| Claim kind | Required content | Deterministic verification |
|---|---|---|
| `substring` | Construct ID, start/end, bases | Exact substring of the actual insert. |
| `edit_difference` | Two construct IDs, changed positions/bases or validated span | Exact comparison; distinguish unchanged positions within a scramble window. |
| `motif_score` | Construct ID, PWM ID/revision, position/strand, score, tool evidence ID | Match a permitted scanner result and its units/tolerance. |
| `context_value` | Context ID, field/value, evidence ID | Match supplied context evidence. |
| `measurement_value` | Evidence ID, value/unit | Match visible measurement, never a hidden target. |
| `linear_combination` | Operand IDs, coefficients, result | Recompute from visible facts and declared predictions. |
| `rule_application` | Controlled rule-node ID, operand IDs/values, result | Execute the declared controlled rule. |
| `hypothesis` | Claim text, evidence IDs, alternatives, proposed test | Mark as hypothesis; no automatic molecular-truth credit. |

The score must distinguish a correct sequence claim from one relevant to the prediction. Unrelated true substrings do not count as a task-relevant biological explanation. Define required relevant regions/relations from the task, never from a preferred model's answer.

`point` is a finite number, or `null` only with `abstain: true`. A submitted finite point is scored even if accompanied by an abstention flag; a null point retains the primary failure loss and contributes only to declared selective/uncertainty analyses. Intervals are optional unless the track explicitly requires them. Class-probability keys must exactly match the task's declared class IDs, be nonnegative, and sum to one within the frozen numeric tolerance. Controlled binary targets use numeric points 0 or 1 with declared binary class IDs if probabilities are requested.

### 6.5 Private gold schema

`gold.json` must include `scorer: "regmech_v1"`, `schema_version`, `episode_id`, `target_definition_id`, `track`, `measurement_scale`, expected target records, scoring tolerances, failure-loss constants, valid class IDs if enabled, and evidence validators. The source/group IDs and hidden values stay private.

For empirical targets, gold is a measured estimate with uncertainty. For A targets, gold is the exact operation over the **displayed** evidence, with the declared rounding rule. For controlled targets, gold is the exact generator execution. Never reuse a rounded displayed A table with unrounded hidden gold and a tighter tolerance than the displayed precision permits.

### 6.6 Canonical trial result

Normalize Harbor and batch output into one `regmech.trial.v1` record containing:

```text
run_id, run_fingerprint, task_name, episode_id, query_id, family_id,
component_id, split, track, profile, condition_id, model_id,
model_revision, adapter_id, adapter_revision, prompt_hash,
attempt_index, requested_seed, effective_seed, retry_index,
compatibility_status, execution_status, parse_status,
answer_path, answer_sha256, raw_response_path,
prediction_records, component_scores, reward,
wall_time_sec, input_tokens, output_tokens, encoder_tokens_or_rows,
tool_calls, child_calls, gpu_seconds_if_measured,
exception_category, exception_message_redacted,
source_manifest_hash, split_hash, target_hash, scorer_hash
```

Do not store secrets, credentials, or hidden source labels in model-visible logs. Preserve server-side input hashes and sequence-slot mapping for audits without showing gold to the model.

## 7. Source ingestion, normalization, uncertainty, and QC

### 7.1 Parser and join requirements

**REQ-DATA-001:** Parse the source TSV with a declared schema and explicit missingness handling. Validate uniqueness of `unique_id`; validate count keys against `unique_id + '|' + example_id`. Splitting at `|` is useful, but verify both halves rather than silently ignoring a conflicting example ID.

**REQ-DATA-002:** For each pair family, require exactly one 160 bp insert per canonical state across its ten barcode rows. Preserve absent count rows separately from observed zeros until the author count-assembly semantics confirm that absence means zero. Save both `source_missing` and the numerical value used by the estimator.

**REQ-DATA-003:** Cross-check the FASTA and standalone plasmid count file. At the pinned source version, all 96,080 oligo sequences match metadata and all corresponding plasmid values match the raw matrix. Fail on unexplained disagreements.

**REQ-DATA-004:** Classify `-1` controls and three-bit combinations separately. Do not coerce them into pair states or silently choose four of eight triple states.

### 7.2 Insert extraction assertions

Use `sequence.nn`, and verify against the 225 bp oligo:

```python
assert len(sequence_nn) == 160
assert set(sequence_nn) <= set("ACGT")
assert len(sequence_mpra) == 225
assert sequence_mpra[0:16] == "ACTGGCCGCTTCACTG"
assert sequence_mpra[16:176] == sequence_nn
assert sequence_mpra[176:182] == "CTCGAG"
assert sequence_mpra[182:188] == "GCTAGC"
barcode = sequence_mpra[188:208]
assert sequence_mpra[208:225] == "AGATCGGAAGAGCGTCG"
```

Retain assay orientation. Computational padding required by a model must be logged separately and must not be described as measured genomic context. Do not add reference flanks and imply that the extended sequence was assayed.

The source `edge_indices` are not a complete motif interval/strand annotation. The historical builder clips a larger sequence; reconstruct any intended targeting window only from verified source definitions and offsets. Otherwise publish only directly observed edit positions and independently recomputed motif matches. [S4]

### 7.3 Source reproduction versus benchmark reanalysis

Implement two explicit normalization IDs:

1. **`author_reproduction`**, an optional reproducibility/sensitivity pipeline. The published analysis converts RNA counts to fractions, multiplies by plasmid fractions, renormalizes/scales, and applies DESeq2 regularized log transformation. This multiplication is present in both the paper Methods and audited analysis code. Do not silently replace it with division and call the result a paper replication. Pin the publication code release, R, Bioconductor, DESeq2, parameters, and any barcode aggregation/filtering choices. [S1, S5]
2. **`benchmark_log_ratio_v1`**, the primary proposed benchmark reanalysis. This defines a transparent log2 RNA/plasmid ratio estimator with a separately documented statistical interpretation. Validate and freeze it before evaluating final models. It is not asserted to reproduce the paper's reported values or categories.

Never mix `rlog` values and log-ratio values within a contrast or transfer thresholds between their scales. Source grammar-level interaction categories must not be copied to each locus.

### 7.4 Proposed primary estimator

Let `k` index technical barcodes, `s` a construct, `t` a day, and `r` an experiment replicate. Let `R[k,t,r]` be RNA counts and `D[k]` the single initial plasmid count. Use a **fixed construct-specific barcode set** `K_s`, selected from design validity and DNA coverage without looking at model results or target effects. Keep the same set across days and replicates.

Define aggregate counts and library totals:

```text
R_s,t,r = sum(R_k,t,r for k in K_s)
D_s     = sum(D_k for k in K_s)
N_t,r   = documented RNA library total over the fixed normalization universe
N_D     = documented plasmid library total over that universe
y_s,t,r = log2((R_s,t,r + alpha_R) / N_t,r)
          - log2((D_s + alpha_D) / N_D)
y_s,t   = mean_r(y_s,t,r)
```

The normalization universe should use the complete deposited count matrix with a fixed documented inclusion rule, not a different total for each selected task or split. Record how pseudocount totals affect library normalization; do not accidentally add one pseudocount per barcode in one path and per construct in another.

For the pilot, propose `alpha_R=alpha_D=0.5` on aggregated counts and examine sensitivity at 0 and 1 where defined. These are estimator settings, not biological constants. Freeze the final values using controls, coverage behavior, and development diagnostics. If low counts make the result pseudocount-dominated, flag or exclude the endpoint under a preregistered rule rather than claiming precise biology.

Pool technical barcode counts within each construct and experiment replicate, compute one log RNA/plasmid ratio for that pooled construct, then average those log ratios across experiment replicates. This is neither a mean of barcode-level log ratios nor the log of RNA counts pooled across biological replicates. An alternative estimator must receive a new normalization ID and its own validation. A barcode-level hierarchical count model is a valid later alternative, not a silent implementation substitution.

The denominator is initial plasmid abundance, not matched integrated reporter DNA for every sample. Preserve this limitation in the target metadata and report.

### 7.5 Uncertainty and covariance

Store the four within-day replicate estimates and compute each contrast within matched sample columns before aggregation. This preserves sample-wide covariance among construct measurements. Technical barcodes do not create additional biological replicates.

Implement at least:

- A transparent replicate-based point estimate and standard error/interval for the declared estimand, with small-sample limitations stated.
- A sensitivity analysis that jointly resamples barcode identities within each construct, retaining each selected barcode's DNA count and RNA observations across all relevant samples. Draw the resulting shared DNA **vector across constructs/barcodes once per resample** and reuse it across dependent RNA samples. Biological RNA-sample resampling is a separate level. A declared joint count model may replace this procedure, but independent DNA/RNA barcode shuffling may not.
- A covariance-aware linear propagation implementation for contrast vectors, `Var(c^T y)=c^T Sigma c`, with tested coefficient ordering.
- A cross-day pairing policy that is explicit. The source uses replicate series across days, but independent donor identity and exact culture pairing must not be assumed from `b1...b4`. If pairing cannot be justified, use an unpaired cross-day analysis and report the paired analysis only as sensitivity, or vice versa with source support.

For a contrast difference across days, the shared log-DNA contribution cancels algebraically when the construct barcode sets and denominator definition are identical. Test this identity. Do not independently resample the same plasmid observation for each day and inflate uncertainty, or treat the shared denominator as four independent DNA measurements and shrink it.

For states ordered `00,10,01,11`, let `c=(1,-1,-1,1)`, `a[t,r]=sum_s c[s]*log2(R[s,t,r]+alpha_R)`, and `d=sum_s c[s]*log2(D[s]+alpha_D)`. Library-depth terms cancel because the coefficients sum to zero. Then `epsilon[t]=mean_r(a[t,r])-d`, and `delta_epsilon[t,u]=mean(a[u])-mean(a[t])`. Even an unpaired cross-day RNA analysis must cancel `d`: do not sum two marginal epsilon variances that both contain the same DNA uncertainty. Use the two RNA-term variances for an unpaired analysis or variance of paired RNA differences when pairing is justified.

A replicate-only interval is conditional on the observed plasmid counts; encode this in its uncertainty-method ID. An interval used for unconditional within-day activity/contrast claims must incorporate shared-DNA uncertainty or justify its negligibility under the frozen coverage rule. One observed plasmid count vector does not provide independent DNA experiments; technical resampling/modeling assumptions must be stated. Cross-day contrast differences have the separate cancellation property above.

With four biological experiment replicates, fine-grained interval claims are limited. Distinguish assay uncertainty from uncertainty over benchmark families and from stochastic model variation; each has a different resampling unit.

### 7.6 Preprocessing leakage

Joint denoising, DESeq2 rlog, fitted normalization, or imputation may make a visible source-day estimate depend on the same construct's hidden target-day counts. Deleting target columns after transformation does not remove this dependence.

**REQ-DATA-005:** The primary B evidence pipeline must be prospective/fold-safe with respect to hidden primitives. Log-ratio visible observations use their own RNA counts, the declared shared plasmid counts, and documented library-size offsets; they must not borrow the held-out construct response through a fitted shrinkage model. A model fitted to training constructs may be applied to held-out inputs if the inference contract permits it and it does not consume hidden outcomes.

Author-reproduction transformed values may be used in an A diagnostic or sensitivity analysis, but cannot become B evidence until their dependency graph passes the same visibility audit. Distinguish documented assay-wide nuisance offsets from direct borrowing of the individual hidden response.

### 7.7 QC and attrition

Required hard filters:

1. Valid source join, expected alphabet/length/orientation, unique insert per state, and valid state mapping.
2. Four actual states present for a main pair task.
3. Four distinct inserts for the main two-intervention panel. Keep the two non-distinct families as separately labeled identity controls, not ordinary perturbation evidence.
4. Sufficient DNA representation under the frozen coverage rule.
5. Required RNA coverage/precision for the particular endpoint; never substitute a missing day from another day.
6. No unresolved source corruption, impossible count values, or unsupported normalization.

Coverage/precision thresholds must be calibrated on development/control data and then frozen. Report an attrition waterfall with family, state, day, and independent component counts. Do not select only statistically significant or model-easy examples for the main test set.

As an audit reference, 1,515 pair families have four distinct inserts; 1,515 have positive aggregate counts for every state in each individual RNA replicate; the intersection is 1,513. These are simple sanity checks, **not the preregistered QC policy**. Additional filters can substantially reduce usable counts.

Keep unresolved but otherwise valid continuous outcomes in uncertainty-aware reports. A separate high-precision subset must be defined without looking at model errors, and its selection/prevalence shift must be reported.

Zero detected RNA with adequate DNA representation is a potentially inactive reporter, not automatically a missing observation. Positive RNA in every replicate is an audit check, not an eligibility requirement. Apply precision rules without silently removing inactive constructs.

## 8. Splits and contamination control

### 8.1 Biological grouping before task generation

Build an undirected graph over source families. Add edges for:

- Shared source parent region.
- Overlap of the source 1 kb feature interval on the same genome build/chromosome.
- Any exact insert match across families, including any mutant state.
- Any exact reverse-complement match, for leakage grouping only; this does not assert assay-label invariance.
- Near-homology under a documented alignment/coverage criterion chosen from input-only diagnostics.

Connected components are the default split and bootstrap unit. Preserve all constructs, days, barcodes, target choices, prompt variants, A/B views, and repeated attempts within that unit. Audit the largest components and potential over-merging.

For a starting near-homology audit, examine identity/coverage curves around 90% identity over at least 90% of the shorter insert. This is an input-only proposal, not a universal biological threshold. Freeze the actual threshold and alignment settings before outcomes/model results guide any selection. Do not merge families merely because they share a short motif; do merge long shared backgrounds that could create easy sequence memorization.

### 8.2 Required split manifests

| Manifest | Purpose | Constraints |
|---|---|---|
| `region_holdout` | Main empirical comparison | Approximately 70/10/20 train/dev/eval by component, subject to viable counts; preserve grouping; balance using allowed input metadata only. |
| `pair_holdout` | Compositional generalization across motif labels | Held-out motif pairs absent from train; individual motifs represented in train where feasible; purge connected regions that bridge splits. |
| `temporal_holdout` | Optional extrapolation to an absent day | No target-day training labels for this protocol; separate manifest and trained models; acknowledge only three related days. |
| `controlled_structure_holdout` | Controlled composition test | Hold out rule graph combinations/structures and sequence backgrounds; keep primitive definitions and intended training support explicit. |

A region-holdout evaluation with all days in training does not test unseen-context generalization. A pair-holdout test with new motifs tests a different, harder axis than familiar atoms in new combinations; report those cases separately.

Canonicalize pair keys independently of A/B presentation order and normalize motif aliases/identical PWM definitions. A–B in training and B–A in evaluation is not an unseen pair. If order or orientation is the intended novelty, define a separate grammar-order holdout. Report unseen label pairs separately from unseen motif-family combinations.

For pair holdout, construct the test-pair set first using input-only criteria, then purge any training/dev component that shares a test biological group. If a component contains several pair labels, do not split it to improve balance. Record all purged families. If a feasible split cannot be made without collapsing support, fail that generalization claim rather than quietly weakening its definition.

### 8.3 No cross-protocol contamination

The same public dataset may appear in different split protocols, but a run trained on one protocol must never be scored as clean on another without verifying overlap. Every checkpoint, probe, prompt selection, feature model, and few-shot example set records its exact train/dev IDs and split hash.

A model selected after repeated inspection of a nominal test set has used that set for development. Mark it accordingly and create a fresh final evaluation split/source if needed. Public benchmark data may also have appeared in pretraining; document known exposure and unknown exposure instead of claiming contamination-free evaluation.

### 8.4 Pilot and locked test

Start with approximately 50–100 development biological families spanning multiple pairs, timepoints, coverage levels, and response patterns. This pilot is for protocol, baseline, precision, and information-value decisions, not final model ranking.

Target approximately 200–300 eligible held-out families for an initial main evaluation if grouping/QC allow it. Determine the final count from precision or power on paired group-level effects, not a desired round number. Freeze and hash the complete manifest before running final model comparisons.

## 9. Task construction and evidence closure

### 9.1 Canonical query versus rendered task

Define:

- `family_id`: biological source design, private stable identifier.
- `component_id`: independence/split group.
- `query_id`: a specific biological target, such as the day-3 four-construct contrast.
- `episode_id`: a track/profile view of that query.
- `condition_id`: input representation, model-access intervention, prompt version, and tool policy.
- `task_name`: opaque Harbor directory name.

Paraphrases, A/B views, sequence ablations, and model attempts must not increase the reported number of biological queries or independent groups.

### 9.2 Main query templates

**A observed, one context:** Provide the four measured log activities and their units. Ask for the 10-versus-00 and 11-versus-01 arm contrasts and the four-construct contrast. DNA may be omitted; an optional DNA-present variant tests whether irrelevant biological content distracts the model.

**A observed, two contexts:** Provide both measured panels. Ask for each contrast, their difference, and an uncertainty/evidence-status statement if the necessary covariance information is supplied. Do not ask the model to derive an uncertainty interval from insufficient summary information.

**B missing:** Provide all four actual DNA inserts, a context description, and the measured first three responses. Ask for the designed-double response and the implied contrast. The target construct's sequence is visible; its response is hidden. The target's source ID and all outcome-derived annotations are hidden.

**B transport:** Choose a declared source/target ordering, initially day 0→3, 0→6, and 3→6. Provide the source panel and target-day first three responses. Ask for target `y11` and the contrast change. A no-target-day-outcomes variant is a separately named harder profile, not the same task.

**B panel:** Provide DNA/context only and ask for the four responses plus contrast. Use this to test coherent measured response profiles and compare a predictor-plus-program pipeline with the proposed reasoning system.

### 9.3 Provenance closure

Represent every quantity as a node with:

```text
node_id, source_assay, source_split, source_record_ids,
operation, parent_node_ids, value_type, visibility_class,
producer_revision, fit_data_hash, inference_inputs_hash
```

Let `H` be the hidden primitive measurements for the episode. No visible field may be a direct or indirect derivative of `H`, except the explicitly documented shared assay nuisance offsets described in Section 7.6. In particular, block hidden values, log transforms, ratios, differences, ranks, class labels, significance flags, textual summaries, or model outputs fitted on those hidden values.

For `B_missing`, `H={y11_target}`. For `B_panel`, hide all panel outcomes from the family/connected region in the evaluation protocol. For `B_transport`, hide target `y11` and all quantities that depend on it; if using the harder no-target-outcomes profile, hide the entire target-day panel.

These normalized target names are aliases: the actual hidden primitive set includes the corresponding raw RNA barcode counts across all experiment replicates and all derived response nodes. Trace dependencies back to those counts so a joint transformation cannot evade the audit merely because its parents omit the final normalized `y11` node. Shared plasmid counts and declared assay-wide offsets have separately named, narrowly scoped visibility exceptions.

### 9.4 Affine reconstruction audit

For each visible affine feature over primitive log activities `z`, store coefficients and intercept: `v=c^T z+b`. Stack coefficient rows into `M`; let `a` be the target coefficient vector.

If `a` is in the row span of `M`, the target can be reconstructed from visible evidence. A B build must fail this test. An A evidence-composition task is expected to be reconstructable and must pass the corresponding positive check.

Use exact rational coefficients for simple contrasts where possible; otherwise use a frozen numerical rank tolerance. This test supplements the provenance/allowlist audit. It does not detect every nonlinear, categorical, rounded, retrieval, or pretrained-memory leak.

Example: hiding `y11` while exposing `epsilon` and `y00,y10,y01` still exposes `y11` by inversion. Hiding the numeric value while exposing its sign/class or a learned feature trained on it also violates the B contract even when exact inversion is impossible.

### 9.5 Source-field policy

Default-block all of these from public inputs:

```text
logits.*
synergy.*
TRAJ_LABELS and IDs containing trajectory labels
source grammar / consensus / source example IDs
source file row numbers and accession-linked construct identifiers
author-derived outcome classes and selection scores
raw counts outside the episode's permitted evidence
ATAC_SIGNALS.NORM and H3K27ac_SIGNALS.NORM unless explicitly authorized
contribution-weighted targeting scores unless in an audited predictor profile
```

ATAC or histone measurements can be legitimate independent biological inputs in a named profile; they are not universally forbidden. Their assay, timing, training dependencies, and availability must be audited. Recompute simple GC, Hamming differences, positions, and spacing from permitted inputs rather than copying opaque source summary columns.

### 9.6 Grounded prompt requirements

Every instruction must state the assay, units, intended design states, prediction versus observation distinction, target formula if it is a known-rule task, required output schema, and allowed evidence/tools. Do not cue the answer through adjectives such as “synergistic,” “rescued,” or “disruptive” when those are unmeasured target conclusions.

State that independent scramble realizations may differ and the actual sequences govern the task. Do not imply that `11` is the literal concatenation of the edits in `10` and `01`.

Keep prompts short enough for the smallest compatible model, but never silently truncate a sequence, a context, an observation, or the final output contract. If an adapter cannot accommodate the input, mark the configuration unsupported.

## 10. Controlled generation and achievable task counts

### 10.1 Why include a controlled track

The empirical source cannot provide exact molecular-mechanism ground truth for every family. A controlled diagnostic can make A and B identifiable under an explicit artificial rule while the empirical track tests whether useful behavior transfers to measured biology. Both are needed to avoid overstating either type of evidence.

The controlled generator is a software benchmark, not a new biological experiment. Never describe its labels as measured regulatory responses.

### 10.2 Controlled generator contract

Generate benign noncoding DNA backgrounds with sequence predicates defined by pinned motif matrices or explicit short sequence patterns. A deterministic feature extractor computes atom values such as motif presence above a declared score, orientation, relative order, or spacing within a declared range. Synthetic context variables are supplied explicitly and are named synthetic; they are not asserted to be actual TF activity states in keratinocytes.

Give the solver the complete atom definitions: literal patterns and matching rules, or PWM/background/scoring/strand/threshold conventions, or an approved scanner implementing that public definition. A motif name alone is not a specified detector. The oracle and solver-facing detector must agree.

Compose these atoms through a typed acyclic rule graph. Initial operators may include `and`, `or`, `not`, `threshold`, and a bounded weighted sum. Include only fully specified operators with a reference executor. State the rule graph in the known-mechanism condition. A separate finite-hypothesis inference extension may hide the graph only when observations identify the requested prediction or explicitly support multiple answers.

Required controls:

1. Atomic predicates and answers are balanced within complexity strata where feasible.
2. Rules of depth 1, 2, 3, and 4 are generated with matched atom counts/input lengths where possible. Record actual graph depth and number of relevant leaves; depth alone is not a complete difficulty measure.
3. Training contains the primitives; evaluation holds out specified combinations/graph structures and independent DNA backgrounds.
4. A symbolic-facts view supplies the exact extracted atoms. A DNA view withholds them and requires extraction from DNA or approved tools.
5. Targeted controlled edits are checked for unintended predicate changes by rescanning the entire generated sequence. If another predicate changes, either reject the example or update the declared intervention and recompute the exact label.
6. Perturbing a relevant atom changes the answer when the graph predicts it; perturbing an irrelevant atom leaves it unchanged. Include cases where a locally changed atom is screened off by another gate.
7. Opaque identifier changes, ordering changes, and neutral background variants are balanced so surface cues do not predict the label.
8. Do not create a shortcut where the target can be read directly from a construct name, motif count alone, graph size, sequence length, or class-specific prompt wording.

9. Require paired constructions with the same graph/context and different DNA producing different gold, and the same DNA with different context/rule producing different gold. Hold all nonintervened information fixed. For every target-relevant leaf, verify an assignment under which changing it changes the output; also include screened-off changes that should not affect the answer. Audit graph/context-only and DNA-only baselines.
10. Simplify rule graphs by constant folding and basic logical reduction. Record syntactic depth, essential leaves, simplified graph/function, and semantic-duplicate signatures. Double negation, repeated identical leaves, graph renaming, and associative rewrites must not masquerade as new compositional structures. For small atom counts, canonical truth tables can audit duplicate functions.

A reasonable pilot is 1,000–2,000 controlled episodes across depth/structure/input profiles; generate more only when they add new structures/backgrounds or improve a specified precision target. There is no meaningful biological sample-size gain from generating millions of superficial variants.

### 10.3 Empirical task capacity

Before QC/splitting, the 1,517 pair families yield:

| Unit | Calculation | Maximum candidate count |
|---|---|---:|
| Family×day panel | `1,517 × 3` | 4,551 |
| Family×unordered day-pair contrast | `1,517 × C(3,2)` | 4,551 |
| Canonical within-day plus between-day queries | Previous two rows | 9,102 |
| Construct×day endpoint slots | `1,517 × 4 × 3` | 18,204 |
| Triple-family×day panels | `19 × 3` | 57, exploratory |

Removing the two identity families leaves at most 4,545 within-day and 4,545 between-day queries before coverage/precision QC. A and B renderings of a query, multiple model conditions, paraphrases, and repeated seeds multiply **task executions**, not independent biological questions. The final evaluation count must come from the frozen manifest, not this upper bound.

For example, 250 eligible evaluation families can support roughly 750 within-day plus 750 between-day queries before endpoint-specific exclusions. All those queries remain correlated within family and genomic group. Use the actual independent component count in inference.

### 10.4 Generation limits

Expose CLI limits by `max_components`, `max_families`, and stratified manifest selection, not just the first N opaque task names. A smoke subset, development pilot, and locked final test are different manifests. Preserve deterministic selection and report every excluded/missing endpoint.

## 11. Repository implementation layout

### 11.1 Proposed package layout

Use the existing `dnaharness.bm` namespace. The following are new files/directories; adapt only if repository conventions materially differ at implementation time and record the mapping in the implementation README.

```text
src/dnaharness/bm/regmech/
  __init__.py
  cli.py
  contracts.py                 # typed records and boundary validation
  provenance.py                # dependency DAG and visibility closure
  source_manifest.py
  sources/
    __init__.py
    kim2021.py                 # source-specific parsing; no prompt logic
  normalization.py
  uncertainty.py
  qc.py
  grouping.py
  splits.py
  targets.py                   # canonical formulas and state conventions
  controlled.py                # artificial-rule generator and executor
  features.py
  probes.py                    # learned readouts; train/dev enforcement
  episodes.py                  # track/profile construction
  conditions.py                # explicit ablations and valid transformations
  render.py                    # public inputs + full instruction only
  harbor_export.py             # thin safe writer wrapper
  preflight.py
  batch.py                     # optional native throughput path
  ledger.py                    # expected tasks/attempts and result records
  collect.py                   # Harbor and batch normalization
  scoring.py                   # stdlib-only, self-contained verifier logic
  analysis.py                  # paired/grouped statistics
  gates.py
  report.py
  schemas/
    source.schema.json
    family.schema.json
    measurement.schema.json
    episode.schema.json
    answer.schema.json
    gold.schema.json
    model.schema.json
    trial.schema.json
    release.schema.json
  prompts/
    observed_v1.md
    missing_v1.md
    panel_v1.md
    transport_v1.md
    controlled_v1.md

src/dnaharness/harbor_ext/regmech_agents.py
src/dnaharness/runtime/run_regmech.py              # only if implementing sandbox/tool arms
src/dnaharness/runtime/regmech/                   # lightweight runtime contracts/tools

configs/regmech/
  source_kim2021.yaml
  normalization_logratio_v1.yaml
  qc_pilot.yaml
  splits_region_v1.yaml
  splits_pair_v1.yaml
  task_registry.yaml
  conditions.yaml
  models.yaml
  pilot.yaml
  release.yaml

configs/jobs/regmech_smoke.yaml
configs/jobs/regmech_pilot.yaml
tests/regmech/
  fixtures/
  test_source.py
  test_targets.py
  test_normalization.py
  test_uncertainty.py
  test_visibility.py
  test_splits.py
  test_controlled.py
  test_rendering.py
  test_harbor.py
  test_scoring.py
  test_collection.py
  test_statistics.py
docs/regmech/README.md
docs/regmech/dataset_card.md
docs/regmech/protocol.md
```

Do not create a second unrelated repository or a standalone benchmark harness. Reuse path resolution, checkpoint loading, serving, budget accounting, and Slurm orchestration where their contracts fit. Avoid importing model/GPU libraries in ingestion, schemas, source audit, or scoring modules.

### 11.2 Required existing-file changes

Expected additive edits:

- `configs/data_access.yaml`: explicit new dataset roots.
- `configs/harness/arms.yaml`: new RegMech direct and, when ready, tool/decomposed arms.
- `pyproject.toml`: package the new prompt/schema resources and declare any genuinely needed host-side dependencies. A built wheel must contain them.
- Container/runtime build files only if sandbox code is added; record a new image hash.
- Serving/model registry only for explicitly new capabilities or safe episode-level handle authorization.
- Existing job rendering only where required to support new arm options; preserve existing generated specs and regression tests.

Do not modify frozen legacy prompt text. Do not repurpose old `regcomp` datasets, scorer IDs, or result directories. Do not route new gold through `analysis.collect` or old BM scorers unless a tested explicit dispatcher is added.

The new `configs/regmech/models.yaml` is capability metadata, not the existing serving registry. Map each model to a `served_name` in `configs/models.yaml` or `<ckpts>/registry.yaml`, prepare its checkpoint under the configured checkpoint root, and supply a valid port/`vllm_port_key`. Register any new decoding policy where the gateway actually reads it. Native batch script support does not automatically make a checkpoint servable through Harbor.

### 11.3 Core function contracts

Implement equivalent typed interfaces; names below are proposed API targets:

```python
download_source(manifest, cache_dir) -> SourceManifest
audit_source(source_manifest) -> SourceAudit
parse_families(source_manifest) -> list[Family]
build_components(families, grouping_config) -> GroupManifest
assign_splits(groups, split_config) -> SplitManifest
estimate_measurements(observations, normalization_config) -> MeasurementBundle
derive_targets(measurements, target_config) -> TargetBundle
build_episode(query, track, profile, visibility_policy) -> PublicEpisode
audit_visibility(public_episode, private_provenance) -> VisibilityAudit
render_messages(instruction, public_episode, representation, capabilities) -> RenderedRequest
export_harbor(episodes, gold_bundle, release_config) -> ReleaseManifest
preflight_run(run_config, release_manifest, capabilities) -> PreflightReport
collect_run(expected_ledger, result_locations) -> list[CanonicalTrial]
score_answer(answer_text, gold) -> ScoreResult
analyze_trials(trials, analysis_plan) -> AnalysisBundle
evaluate_gates(artifacts, gate_config) -> GateReport
```

`render_messages` must not accept a `Gold`, full source row, private family record, or full target table. Type signatures and tests should make accidental gold access difficult.

## 12. Harbor integration and execution contracts

### 12.1 Required on-disk task format

The new writer must produce real Harbor tasks using the repository convention:

```text
<dataset_root>/<release_id>/
  release_manifest.json
  _meta/
    index.jsonl                # private task index, may contain gold
    payload.jsonl              # label-free biological payload projection
    handles.json               # native gateway handle -> sequence SHA
    sequences.jsonl            # deduplicated {sha, seq}
    task_manifest.jsonl
    visibility_manifest.jsonl
  <condition_id>/
    bm-regmech-<opaque_hmac>/
      task.toml
      instruction.md
      environment/
        inputs.json
      tests/
        test.sh
        score.py
        regmech_scoring.py
        gold.json
      solution/
        solve.sh               # oracle plumbing only; never agent-visible
```

The source task directory may contain the verifier and solution on the host; the agent execution environment must not see them during its phase. `_meta` is private host/gateway metadata, not a directory to mount wholesale into the sandbox.

### 12.2 Writer implementation

Wrap or extend the existing `TaskWriter("regmech", access=..., out_dir=...)`. Preserve its opaque HMAC naming and biological handle conventions. Supply `gold["scorer"]="regmech_v1"`.

Call `TaskWriter.add(item_id=episode_id, ...)`, where `episode_id` is unique to track/profile/query. Do not use only `family_id` or `query_id`, which could collide across A/B views under the same condition. Store `query_id`, `family_id`, `component_id`, and release/protocol IDs as validated nonreserved private metadata, and assert uniqueness before writing.

Use a custom self-contained verifier bundle: copy `regmech/scoring.py` into `tests/regmech_scoring.py`, write a small `score.py` that imports it, and write a family-specific `test.sh`. Reuse `write_task_toml`, `write_verifier`, and `write_solution` where appropriate. Do not silently rely on the default copied `bm_scoring.py` understanding the new JSON contract.

Required wrapper protections:

1. Reject caller metadata that collides with reserved index keys such as task/family/split/gold/condition.
2. Precompute a content hash over public inputs, instruction, gold, scorer, and task configuration. A repeated identical build is idempotent; a differing build into a frozen release fails.
3. Do not allow the existing writer's “update index then skip existing directory” behavior to create stale inputs with new gold.
4. One writer per release; use staging, locking, deterministic merging, and atomic finalization. Parallel workers may emit isolated records, not concurrently rewrite shared `_meta` files.
5. Maintain stable content/query IDs independently of the local HMAC secret. Do not publish the secret.
6. Store schema/scorer hashes in the release manifest and test that the copied scorer bytes match the approved source.

### 12.3 Task TOML and image

Use the repository helper's task schema, with the resolved Harbor patch version recorded. The following is representative, not a replacement for helper-generated environment variables:

```toml
schema_version = "1.4"

[task]
name = "dnaharness/bm-regmech-<opaque>"
description = "RegMech opaque evaluation episode"

[metadata]
benchmark = "bm-regmech"
access = "eval"
split = "eval"

[agent]
timeout_sec = 1800.0

[verifier]
timeout_sec = 120.0
environment_mode = "shared"

[environment]
docker_image = "<resolved configured SIF path>"
workdir = "/task"
memory_mb = 3072
cpus = 1
network_mode = "public"
```

The existing helper's `network_mode="public"` and proxy variables are historical plumbing, not evidence of closed-world isolation. The RegMech preflight must verify the effective network/mount boundary. If the current executor cannot enforce the declared boundary for a coding agent, that arm is blocked until the environment is corrected; a host-controlled direct agent can still be evaluated under its narrower interface.

The existing sandbox image copies `src/dnaharness/runtime` into `/opt/dnah/dnah_runtime`, not the entire host `dnaharness` package. Therefore sandbox tools cannot assume `import dnaharness.bm.regmech` works. Either ship the necessary lightweight runtime code through the existing runtime image build or explicitly change and version the image contract. The verifier remains self-contained.

### 12.4 New Harbor agent

Implement `RegMechDirectAgent` in `harbor_ext/regmech_agents.py`, conforming to the installed Harbor `BaseAgent` interface. Its core method uses the existing signature:

```python
async def run(self, instruction: str, environment, context) -> None:
    ...
```

Required behavior:

1. Read `/task/inputs.json` through the environment API and validate the public schema.
2. Use the **full passed instruction** and all required public fields. Do not reuse a renderer that expects only `question/reference/variant`.
3. Resolve the configured model capability/profile, check token/slot limits, and render the declared representation.
4. Register the trial budget/session through the existing gateway accounting contract.
5. Call the model with the exact frozen decoding settings and effective seed where supported.
6. Write the final answer to the Harbor agent log path corresponding to `/logs/agent/answer.txt`; also save raw response, execution status, input/render hashes, and usage.
7. Fill Harbor `AgentContext` usage/metadata consistently with existing agents.
8. Never inspect gold or solution files to repair a model answer.

Reuse the existing gateway mixin or factor common code carefully with regression tests. For a new RLM/tool class, explicitly pass iteration/time limits: the current job renderer only auto-injects some options for an import path ending in `:RlmAgent`.

**Existing decoding caveat:** the gateway overwrites request-level seed/temperature/top-p/top-k/max-token settings using its shared policy. Its current effective seed depends on a randomly generated trial token and call index. Passing a seed in a client request therefore does not establish reproducibility. Implement a RegMech-specific deterministic seed policy/registration field independent of the authentication token, preserving legacy defaults, or declare requested-seed control unsupported and log every actual effective call seed. Preflight must compare requested and effective decoding policies. Do not record a requested seed as if it were the applied seed.

### 12.5 Gateway biological payload bridge

The writer's `payload.jsonl` and gateway's `handles.json` must agree exactly. Use entries compatible with existing readers:

```json
{"handle":"<DNA:0123456789abcdef>","kind":"dna","sequence":"ACGT","sha":"<sha256 of actual sequence>"}
```

The short sequence above is illustrative; empirical entries contain the actual 160 bases. `handles.json` maps handle strings to sequence SHA. `sequences.jsonl` contains deduplicated `{ "sha": ..., "seq": ... }` records. Do not place target labels in either payload projection.

Before a native run, verify every required sequence has an encoder cache entry for the correct encoder revision, extraction implementation/mode, layer, dtype, shape, padding policy, and projector compatibility. A sequence SHA alone is not a complete cache identity.

**REQ-HARBOR-001:** Assert the number and order of native slots after final prompt rendering. The current limit is four **occurrences**, including duplicates, not four distinct hashes. Each quartet handle appears once. References in instructions, evidence, claims, or tool descriptions use construct IDs instead.

**REQ-HARBOR-002:** Root-route native DNA must appear in the first user message. Do not let later echoed handles accidentally inject DNA again or silently become neutral text. Capture resolved/neutralized counts in the audit log.

**REQ-HARBOR-003:** Native batch and Harbor modes must use the same declared slot-limit policy. An adapter that bypasses the gateway limit must not silently receive a more capable input protocol.

An eight-state triple panel is unsupported by the unmodified four-slot native route. A decomposed or extended interface is a separately named condition with its own tests and budget.

### 12.6 Verifier contract

The verifier reads only the saved final answer and private gold. It writes:

- `/logs/verifier/reward.json`: finite scalar-valued metrics including a documented primary `reward`, `valid_output`, and `completed`.
- `/logs/verifier/prediction.json`: full parsed answer, component metrics, error categories, and scorer version.

Keep the reward metric stable for a given task version. Do not rely on old `valid_output=int(bool(answer))`; schema validity is stricter than nonempty text. A missing or malformed answer receives zero convenience reward, with an explicit failure status.

For this protocol, `valid_output` aliases validity of the required prediction envelope. Also save `prediction_schema_valid`, `evidence_schema_valid`, and `complete_output_schema_valid` in the detailed score record. Evidence-component errors do not erase valid numeric forecasts; whole-document or prediction-component failures follow Section 15.1.

The authoritative collector recomputes scores on the host from immutable answers and the approved scorer/gold bundle. It must compare sandbox and host outputs and flag disagreement. No evaluator feedback is returned to the agent during a scored attempt.

### 12.7 Canonical collection

Implement collection from both:

- Actual Harbor trial directories, including `result.json`, `agent/answer.txt`, usage, error state, and verifier artifacts.
- Explicit native batch answer files, including declared `answers.jsonl` and sharded files listed in the run manifest.

Start from the **expected task×model×condition×attempt ledger**, then join observed results. Missing supported predictions remain in denominators. Do not let the old collector's answer-first join silently remove timeouts or failures.

Validate one canonical result per expected attempt. Retries are linked records, not extra samples. Use a declared first-successful-infrastructure-retry policy only when the retry reason is independent of answer quality; never retry a valid wrong answer for free. Preserve the original failure and retry cost. Duplicate/conflicting answer files fail collection until resolved deterministically.

Do not call a native batch run a Harbor run. Report `execution_mode: harbor|native_batch`. At least the smoke and a representative model evaluation must run through Harbor proper, satisfying the user's requested framework integration.

### 12.8 Real smoke requirements

With the resolved `harbor==0.27.*` version and actual configured image:

1. Run small synthetic oracle and nop tasks.
2. Confirm `environment/inputs.json` appears at `/task/inputs.json`.
3. Confirm the agent cannot read `/tests/gold.json`, solution files, private `_meta`, source counts, or host dataset paths during its phase.
4. Confirm answer-file transfer, verifier execution, and host/verifier agreement.
5. Confirm oracle reaches its expected score and nop remains an explicit missing/zero result.
6. Run a mock or small real model using the new agent and verify all sequence slots/evidence fields were delivered.

The upstream Harbor v0.27.0 sources support the inspected schema/environment upload behavior, but the installed patch and executor must still pass this smoke. [H1–H4]

## 13. Model capability registry and adapters

### 13.1 Registry fields

Every model configuration must declare:

```text
model_id, model_family, checkpoint_uri, checkpoint_revision,
tokenizer_revision, model_license_reference,
adapter_id, adapter_revision, execution_modes,
input_modalities, native_dna_supported, raw_dna_text_supported,
max_dna_slots, min_dna_length, max_dna_length,
max_context_tokens, output_protocols, supported_tracks,
encoder_id, encoder_revision, encoder_mode, layer, projector_hash,
padding/truncation policy, dtype, quantization,
training_regime, known_benchmark_exposure,
tool_capabilities, seed_support, resource_profile
```

Use explicit capability values and preflight outcomes, not assumptions from a model name. Checkpoint revisions must be immutable hashes where available. If an implementation performs a rope/config repair or other compatibility transformation, record its exact version/hash.

Add `served_name` and shared-registry/checkpoint-preparation status for Harbor models. The inspected checked-in shared registry includes `qwen3-1.7b`, `bioreason-1.7b` (DNA-SFT), and `qwen3-32b`; other checkpoint names used by native batch scripts need explicit serving registration before being listed as Harbor-ready. Recheck current registry contents rather than assuming this snapshot remains exhaustive.

### 13.2 Initial model categories

| Category | Evaluation route | Required caveat/control |
|---|---|---|
| BioReason-compatible DNA reasoning checkpoints available in the repo | Native DNA encoder/projector plus language model | Validate actual multi-sequence slot mapping and prompt format. Loading only the language backbone is not a native DNA evaluation. |
| Related DNA-SFT/DNA-RL and nonnative base/CPT checkpoints | Their verified native or text interface | Give a nonnative raw-DNA baseline real nucleotide text; do not accidentally provide only opaque handles or a legacy text prompt. |
| General language models | Raw DNA text, evidence-only, and approved-tool conditions | Report tokenization and context limits; compare matched information and compute. |
| DNA encoders such as the repo's Evo2 path | Frozen embeddings plus supervised readout and deterministic composition | These are predictive systems without an independent natural-language composition claim. |
| ChatNT through the existing adapter | Atomic/decomposed diagnostic initially | Existing single-sequence binary protocol is not a full multi-construct numeric solver. |
| Other biological models | Capability-based | Protein-only or incompatible output/input protocols are unsupported for that track, not randomly wrong DNA models. |

Do not expand model claims beyond the checkpoints/protocols actually run. The main spec is model-agnostic; BioReason is an important target, not the definition of the benchmark.

### 13.3 Supported execution arms

Implement these as distinct conditions where compatible:

1. `direct_native`: one full-task native biological call.
2. `direct_raw`: one full-task call with actual DNA text.
3. `direct_evidence`: same reasoning interface with permitted nonsequence evidence only.
4. `tools`: a model with deterministic sequence/feature tools and, optionally, frozen biological predictors.
5. `decomposed_model`: model predicts atomic quantities in controlled calls, then a deterministic program composes them.
6. `decomposed_reasoner`: fixed atomic facts/predictions are supplied to a downstream reasoning model.
7. `supervised_predictor`: a trained sequence/feature model plus deterministic arithmetic.

The external composition in arms 5 and 7 must be named in reports. It does not demonstrate that the upstream biological model performed the composition itself.

For `direct_raw`, export authorized raw DNA into that condition's whitelisted `inputs.json`. This is the default raw materialization path. An episode-authorized label-free resolver is an optional alternative. The current native gateway resolves handles to embeddings; it is not a raw-sequence retrieval API.

### 13.4 Adapter correctness before capability claims

Each adapter must pass protocol sanity, exact sequence-slot delivery, full evidence delivery, output parsing, native cache identity, and no-silent-truncation checks. Save a small human-readable rendered example and a machine-readable slot map for review.

ChatNT's existing interface includes a constrained English token window and a fixed resampled DNA slot. A new full-task renderer requires its own validation; do not stretch the old binary question parser into numeric evaluation without checking what the model actually receives. If only atomic binary predictions are supported, evaluate those and a separately labeled external composition pipeline.

Unsupported model×task cells are declared before observing outcomes. They appear in coverage tables with reasons and are excluded only from the applicable-task denominator. A supported cell that times out, returns nonsense, or hits a missing cache is an execution/protocol failure and remains a failure in the intended denominator.

### 13.5 Training and compute fairness

Separate zero-shot, fixed few-shot, supervised readout, task-specific fine-tuning, and tool-augmented results. A trained probe compared with a zero-shot reasoning model is useful context, but not a matched-training comparison.

Log total generated tokens across root/child calls, input text tokens, encoder rows/tokens, number of biological encodings, tool calls, retries, latency, and hardware. Equal text-token budgets do not imply equal biological compute. Report both resource-matched comparisons where feasible and performance–cost curves.

Use the same input eligibility set for a paired comparison. If model limits force a smaller common set, publish both the common-set comparison and each model's coverage. Never compare a model's easy subset against another model's full test score without labeling the difference.

## 14. Biological tools and intermediate representations

### 14.1 Deterministic tools

Provide a minimal approved tool API, with typed input/output, version/hash, and episode-level authorization:

```python
get_sequence(construct_id) -> SequenceEvidence
compare_sequences(left_construct_id, right_construct_id) -> EditEvidence
scan_motifs(construct_id, motif_set_id) -> MotifEvidence
summarize_sequence(construct_id) -> CompositionEvidence
get_context(context_id, allowed_fields) -> ContextEvidence
calculate(expression_ast, evidence_ids) -> CalculationEvidence
```

`get_sequence` is allowed only in raw/tool conditions; a native-only condition must not silently gain a text sequence channel. Calculations use a safe typed AST, never unrestricted `eval`. Tool output includes a stable evidence ID, operation, inputs, units, provenance, and `observed|computed|predicted` status.

Motif scanning must pin matrix source/revision, background frequencies, score/log base, strand handling, threshold, tie policy, and coordinate system. A scanner hit is computational evidence of a motif-like sequence, not experimental TF binding. Recompute all constructs; a targeted scramble may preserve a match or create another motif.

### 14.2 Learned biological tools

Optional APIs:

```python
predict_activity(construct_id, context_id, predictor_id) -> PredictionEvidence
predict_atomic_features(construct_id, context_id, predictor_id) -> PredictionEvidence
```

Each predictor declares train/dev IDs, encoder revision, fitted parameters, calibration, feature inputs, and out-of-distribution limitations. No lookup of evaluation labels by sequence hash is allowed. Caches are keyed by the complete model/input/context version, not just task ID.

If a tool predicts all four responses and a calculator computes the contrast, the full system may perform well. Report that result alongside the tool-plus-program baseline. Do not attribute its performance to the language model without a comparison holding tool outputs fixed.

### 14.3 Context evidence

Initial context is the verified assay description and differentiation day. A richer context card can include independently measured TF RNA or chromatin features only after accession, sample timing, normalization, gene/motif mapping, and prospective availability are audited.

Do not turn a day label into an invented binary TF-availability vector. Do not equate RNA abundance with occupancy or activity. When several TFs share a motif, preserve family-level ambiguity.

### 14.4 Tool isolation and budget

Tools may resolve only the current episode's authorized construct/context IDs and training/reference resources. Unknown IDs, cross-episode handles, arbitrary paths, source-table queries, and grader endpoints must fail without leaking private values in error text.

Record every call and returned evidence hash. Fix a tool budget before evaluation. Repeated identical queries may be cached but still count according to the declared budget policy. The gateway's admin/budget endpoints must not be available as agent tools.

## 15. Output parsing, scoring, and failure accounting

### 15.1 Strict parser

Parse the final answer channel according to `regmech.answer.v1`. The default protocol accepts one JSON object, optionally enclosed in one JSON code fence, with no additional final-answer prose. Native reasoning-channel markers may be separated by the verified adapter; the scorer must not guess an answer from an arbitrary reasoning trace.

Reject whole-document violations such as invalid JSON, duplicate JSON keys, excessive size/depth, or a malformed top-level envelope. Reject affected prediction components for unknown target IDs, duplicated predictions, missing required prediction fields, nonfinite values, invalid intervals, or invalid probability sums. Set a documented maximum answer size, initially 32 KiB, and maximum six evidence claims.

**Default partial-validation policy:** syntactically valid numeric forecasts remain scorable when an evidence claim has an unknown/unsupported citation, invalid claim fields, incorrect bases, or a false statement. Mark the affected claim/evidence component failed and set `parse_status: partial_components` as appropriate. Do not optionally discard the forecast because its explanation is wrong. Only whole-document/security violations or invalid required prediction components invalidate the primary forecast. Store all component validity flags and test this policy explicitly.

Never extract a convenient number from malformed prose and award normal structured-output credit. Do not map an empty prediction to the null class or zero contrast.

### 15.2 Distinct statuses

```text
compatibility: supported | unsupported
execution: completed | timeout | server_error | environment_error | missing
parse: valid | partial_components | invalid | absent
prediction: submitted | abstained | missing
measurement: usable | unresolved_class | insufficient_precision | invalid
```

An abstention may include a calibrated predictive interval/distribution and a point estimate. It does not erase the task from the primary denominator. Selective-risk curves can show performance at different coverage levels; compare systems at matched coverage.

### 15.3 A and controlled scoring

For A, grade the requested arithmetic against the displayed values using a tolerance derived from displayed precision, plus a small floating-point tolerance. Grade each intermediate relation separately. For controlled tasks, grade the exact deterministic target and relevant feature/rule claims.

Report:

- End-target accuracy or numerical error.
- Atomic extraction accuracy.
- Composition accuracy given the common oracle facts.
- Relevant-premise update accuracy.
- Irrelevant-premise invariance.
- Family-level joint success over the preregistered related queries.
- Evidence-claim correctness/support/coverage.

For `A_predicted`, compute two distinct scores: fidelity to the supplied predictor outputs and accuracy relative to measured biology. A correct calculation from a wrong upstream estimate is composition success and empirical prediction failure.

### 15.4 B primary and secondary metrics

The primary biological quantity is the four-construct contrast for `B_missing`; also score the held-out construct activity. These errors are algebraically linked when the three visible values are fixed and the model reports a consistent derived contrast. Do not count them as independent wins.

**Authoritative output rule:** for `B_missing` and the defined `B_transport`, the submitted `target_y11.point` is the sole primitive forecast used for the primary empirical loss. Derive its implied epsilon/delta-epsilon from the visible measurements. The separately submitted contrast is scored for arithmetic consistency and secondary direct-answer accuracy only. If `y11` is missing/invalid, the primary forecast fails even if a contrast was supplied; never choose whichever representation is more correct after seeing gold. For `B_panel`, derive the primary contrast from all four submitted primitive responses; missing required primitives fail that contrast endpoint while valid individual endpoint metrics remain separately reportable. For A, the requested derived result is scored directly against the supplied evidence; for C, the declared rule output is authoritative.

Use a prespecified **group-averaged bounded absolute loss** for the main all-attempt endpoint:

```text
loss = min(abs(predicted_contrast - measured_contrast) / c, 1)
loss = 1 for a missing/invalid/abstained-without-numeric prediction on a supported task
reward = 1 - loss
```

Select `c` from training/development target scale before final evaluation, record its value/rationale, and freeze it. A reproducible default candidate is the training 95th percentile absolute error of the zero-contrast baseline, with a predeclared positive numerical floor; inspect sensitivity rather than treating the floor as biology. The release cannot proceed with an unspecified `c`.

This bounded endpoint prevents dropped failures from improving the headline score. Also report ordinary MAE and RMSE on submitted valid predictions **with coverage and failure rate immediately beside them**; report unclipped error distributions so clipping cannot conceal severe errors. If completion is effectively 100%, conventional group-averaged MAE is a natural co-primary sensitivity result, but do not change the endpoint after seeing rankings.

Interpret the bounded endpoint as a prespecified all-attempt utility criterion. Clipping means it is not a proper scoring rule for a predictive distribution or a guarantee of optimal conditional-mean/median estimation. Retain the unclipped errors and proper interval/probability scores as complementary scientific measurements.

Secondary metrics:

- Error in the named arm contrasts and context contrast changes; causal conditional-effect language is reserved for strict/controlled designs.
- Within-family response-profile correlation/rank agreement where defined; overall correlation alone can be dominated by between-family activity differences.
- Improvement over additive, source-context, and strong learned baselines.
- Interval score and coverage for the declared predictive interval over the withheld assay-level estimate, including assay noise; distinguish this from a confidence interval for a latent biological mean.
- Calibration/Brier or log score for optional class probabilities, with target uncertainty handled explicitly.
- Group-level joint success at a preregistered error tolerance, with sensitivity to tolerance.

An interval score for a central `(1-alpha)` prediction interval `[l,u]` can use:

```text
IS_alpha(l,u,y) = (u-l)
                 + (2/alpha)*(l-y)*I(y<l)
                 + (2/alpha)*(y-u)*I(y>u)
```

The target is a noisy empirical estimate. Provide sensitivity analyses over measurement uncertainty; do not call observed-estimate coverage proof of coverage for the unknown latent mechanism.

### 15.5 Consistency and evidence scores

Recompute the model's implied contrast from its submitted primitive prediction and visible measurements. Report a `composition_consistency` metric separately from outcome accuracy. A correct primitive forecast with an incorrect arithmetic explanation is distinguishable from a coherent but wrong biological forecast.

Use one empirical forecast loss per hidden primitive. In `B_missing`, consistent `y11` and epsilon errors are identical; in the defined `B_transport`, consistent target `y11` and delta-epsilon errors are also identical. Do not sum them into a double-weighted reward or count them as independent biological successes. Their separate outputs support an arithmetic-consistency check and different interpretable summaries of the same forecast.

Grade evidence on separate axes:

1. **Factual correctness:** cited bases, coordinates, values, and computations are correct.
2. **Support:** the cited visible evidence supports the exact claim; invented evidence IDs fail.
3. **Relevance:** the claim concerns the target constructs, changed features, context, or stated composition.
4. **Epistemic accuracy:** predicted/computed facts are not asserted as measured binding or causal mechanism.
5. **Coverage:** requested task-relevant evidence types are present.

Do not reward verbosity. Do not use an LLM judge as the primary molecular-truth grader. Optional qualitative review must be blinded, sampled across successes/failures, and supported by a written rubric and inter-reviewer agreement.

Define optional `joint_grounded_success` as prediction success plus specified factual/support/consistency requirements. This is a behavioral criterion, not proof that the explanation caused the answer internally.

### 15.6 Benchmark validity versus model ranking

Maintain separate dashboards for engineering correctness, assay/data validity, A composition behavior, B conditional information value, and model performance. A dataset may be technically valid but scientifically uninformative for B. A model may perform poorly on a valid benchmark because its interface or extraction stage is weak. Neither conclusion should be hidden by a single reward.

## 16. Required baselines and training regimes

### 16.1 Baseline matrix

| Baseline | Available information | Purpose |
|---|---|---|
| Constant/prior | Train target distribution; permitted context if declared | Prevalence, calibration, and trivial predictability. |
| Additive missing-construct | `y00,y10,y01` only | `y11_hat=y10+y01-y00`, hence `epsilon_hat=0`. |
| Source-context carry-forward | Permitted source panel/context | Whether context-transfer tasks need more than persistence. |
| Metadata-only | Day, design state, intended motif labels where allowed, length and declared metadata | Detect annotation/context shortcuts. |
| Flexible nonsequence model | All permitted nonsequence evidence, including measured singles and context interactions | Strong conditional baseline for DNA value. |
| GC/edit-count/length/motif-count | Simple permitted features | Detect superficial sequence shortcuts; not sufficient as the only sequence baseline. |
| Sequence-only | Actual DNA without context/evidence, under a genuine no-context interface | Quantify sequence information; a day-specific head counts as context access. |
| Motif/k-mer/context model | Recomputed features with regularized linear and nonlinear readouts | Accessible biological/statistical reference. |
| Frozen DNA encoder + readout | Properly extracted embeddings plus permitted context/evidence | Representation usability under supervised adaptation. |
| Full supervised sequence predictor | All permitted training data/information, tuned on dev | Competitive empirical prediction reference. |
| Predictor + exact composer | Frozen atomic predictions, deterministic formulas | Separate biological prediction from arithmetic and language output. |
| Oracle facts + exact composer | Correct allowed evidence in A/controlled tracks | Engineering/solvability reference, not a deployable empirical predictor. |
| Same language model, no DNA | Identical remaining profile and matched budget | Within-model biological-input ablation. |

Use at least one flexible nonsequence baseline that can learn motif-pair×day×visible-response interactions, subject to the split. A deliberately weak linear baseline cannot establish sequence necessity. Conversely, a highly flexible baseline must have a controlled tuning budget and sufficient regularization for the small dataset.

### 16.2 Fitting rules

Fit scalers, dimensionality reductions, feature selection, readouts, calibration, and hyperparameters using train/dev only. Use grouped cross-validation inside training when tuning or generating training-stage predicted intermediates. Save all fold IDs and fitted artifacts.

A frozen foundation encoder may have broad pretraining exposure; record what is known. A readout trained on the current evaluation labels is prohibited, even if the encoder itself is frozen. Author model predictions are not automatically leakage-free: they may have been trained/selected using the same systems and must be separately audited.

### 16.3 What baselines can establish

Strong sequence/context predictors can demonstrate that useful predictive signal is accessible under the chosen split. They are empirical references, not theoretical upper bounds. Failure of a particular probe does not prove the encoder contains no information; success of a linear readout does not prove a language model can access that information through an arbitrary embedding-to-text interface.

A simple predictor solving the empirical task may be a valuable negative result about the benchmark's intended complexity. Retain and report it. Do not discard examples merely because a baseline is successful.

## 17. Protocol for probing compositional reasoning: goal A

### 17.1 Operational definition

For this benchmark, evidence for A means the system correctly combines multiple accessible premises under the declared relation, generalizes to specified unseen combinations, and updates its outputs correctly under relevant premise changes while remaining stable under irrelevant changes. This is an observable behavioral definition. It does not identify an internal algorithm or establish unrestricted biological reasoning.

The empirical four-construct contrast involves a small, fixed composition. It is not a deep multi-step biological reasoning task merely because its inputs are biological. Use the controlled graph track to vary composition structure/depth explicitly.

### 17.2 Required A experiment sequence

Run the following on development first, then freeze the selected protocol for evaluation:

| Probe | Inputs held fixed | Deliberate change | Score and interpretation |
|---|---|---|---|
| Protocol sanity | Simple balanced task semantics | Output labels/order/schema examples | Valid output and balanced response behavior; detects interface collapse. |
| Atomic evidence lookup | Evidence table/sequence | Which atomic fact is requested | Extraction accuracy; separates reading from composition. |
| Oracle composition | Same query and correct supplied facts | Composition operator/target relation | Exact end result and intermediate relation correctness. |
| Relevant-premise update | All other supplied facts | One explicitly hypothetical measurement or controlled atom | Correct recomputed answer, not just a changed answer. |
| Irrelevant-premise update | Target-relevant facts | Irrelevant row/atom/background | Invariance where the declared rule predicts it. |
| Representation invariance | Semantics | Row order, opaque IDs, A/B presentation permutation | Same mapped result; detects position/name shortcuts. |
| Structure holdout | Known primitives and controlled definitions | Unseen rule combination/simplified graph | Generalization beyond practiced templates. |
| Depth/essential-leaf sweep | Matched input length and atom support where feasible | Composition complexity | Accuracy/error curve, not one pooled number. |
| Predicted versus oracle facts | Downstream model/rule | Upstream estimates replaced with true permitted facts | Quantifies upstream versus composition bottleneck. |
| Program versus model composition | Same fixed facts | Exact executor versus model | Measures value/cost of model composition and format handling. |

Do not use a model's own atomic-success subset as the primary comparison against another model's different subset. Primary composition comparisons use the same oracle facts and cases. Conditional-on-own-extraction-success plots are descriptive and must report selection.

### 17.3 Synthetic premise example

This is a unit-test/control example, not a source measurement:

```text
y00=2.0, y10=1.2, y01=1.6, y11=0.5
contrast_10_vs_00 = -0.8
contrast_11_vs_01 = -1.1
epsilon = 0.5-1.2-1.6+2.0 = -0.3
```

If an explicitly hypothetical replacement changes only `y11` to `1.1`, epsilon becomes `+0.3`. The expected update is `+0.6`; an arbitrary answer flip is not success. If a separate irrelevant control measurement changes, epsilon should remain `-0.3`.

Switching labels A and B consistently swaps `10` and `01` and their associated sequence/evidence records; epsilon remains invariant. The named arm contrasts permute. Implement a general remapping test rather than special-casing a preferred answer order.

### 17.4 Composition metrics

At minimum report:

- `atomic_accuracy`: correct accessible premise extraction.
- `oracle_composition_accuracy`: end result given common correct facts.
- `relevant_update_accuracy`: correct consequence after a relevant premise intervention.
- `invariance_error`: deviation under a proven label-preserving transformation.
- `structure_holdout_gap`: held-out structure versus matched familiar-structure performance, with group uncertainty.
- `joint_family_success`: all preregistered linked checks correct, alongside marginal performance.
- `composition_consistency`: submitted intermediate operations agree with the submitted output.

A high end-answer score with low premise-update accuracy suggests a shortcut or unstable strategy. A low end score despite correct atoms suggests a composition/interface bottleneck. A perfect program baseline establishes label/formula solvability; it does not establish that every biological model should solve the task natively.

### 17.5 What qualifies as a challenging A evaluation

The diagnostic should have accurate reference execution, meaningful held-out structures, essential multiple premises, and nontrivial contrast to atomic tasks. It need not make all models fail. If all well-supported models solve a fixed four-number formula perfectly, report that the formula is an easy composition diagnostic and rely on the controlled structure sweep for more demanding A tests.

Do not increase difficulty by hiding necessary definitions, using ambiguous biology, adding unsupported inference steps, or forcing impossible outputs. Complexity must come from the declared combination of accessible facts.

## 18. Protocol for probing grounded composition: goal B

### 18.1 Operational definition and limits

For B, seek evidence that actual biological inputs provide useful conditional information, that the system's predictions respond appropriately to supported biological alternatives, and that its explicit statements accurately refer to those inputs. For controlled tasks, the declared rule can establish composition grounded in sequence predicates. For empirical tasks, the strongest default conclusion is **incremental sequence-dependent prediction with correct evidence-grounded behavior**, with the independent A/C diagnostics characterizing compositional competence.

Passing A and B separately does not prove that the empirical prediction used the model's verbal explanation as its internal causal process. A predictor followed by exact arithmetic can pass both. Report that baseline explicitly.

### 18.2 Required B condition matrix

Run a staged matrix, not every conceivable Cartesian product. Use the same frozen biological queries and compatible models for paired comparisons.

| Condition ID | DNA access | Context access | Permitted measurements/features | Main purpose |
|---|---|---|---|---|
| `full_native` | Actual native encoder input | Full declared context | Track-authorized evidence | Main native system. |
| `full_raw` | Actual DNA text | Same | Same | Raw versus native interface comparison where supported. |
| `no_dna` | None | Same | Same nonsequence evidence; no sequence-derived features | Direct conditional sequence-value ablation. |
| `annotations_only` | None | Same | Intended motif/design annotations and allowed evidence | Detect identity/annotation shortcuts. |
| `dna_only` | Actual input | Context removed under a declared pooled protocol | No family outcomes unless explicitly named | Separate sequence/context dependence. |
| `no_context` | Actual input | Context identifiers/derivatives removed | Same allowed measurements otherwise | Within-model context ablation; note measurements may themselves identify context. |
| `no_observations` | Actual input | Same | No within-family measured responses | Compare B-panel-like prediction difficulty. |
| `oracle_sequence_facts` | Exact permitted sequence-derived facts | Same | Same allowed measured evidence | Extraction/readout bottleneck diagnostic. |
| `predicted_facts` | Frozen predicted biological features/responses | Same | Same authorized evidence | Tool/representation accessibility. |
| `matched_wrong_dna` | Real, matched but incorrectly associated sequences | Same | Declared matching/consistency policy | Statistical dependence/corruption diagnostic only. |
| `format_permuted` | Same actual biology | Same | Same semantics, reordered/renamed | Robustness to superficial presentation. |
| `decomposed_program` | Same accessible biological predictor inputs | Same | Fixed atomic predictions | Strong pipeline baseline. |

Do not call a condition “no DNA” if it retains target-relevant PWM scores, sequence embeddings, exact edit spans, sequence-derived model outputs, or raw sequence in tool logs. Such a condition is `features_without_raw_dna`, a different intervention. Likewise, hiding the printed day while retaining a day-specific head, contextual expression vector, or source-day-coded filename does not remove context.

### 18.3 Stage 1: establish task signal on development

Before spending a large model budget:

1. Fit the required nonsequence, sequence, and full-information supervised baselines on the training partition.
2. Evaluate them on development with group-level uncertainty and the same visibility contract as models.
3. Measure whether sequence adds predictive value conditional on the three visible responses, context, and allowed annotations for `B_missing`.
4. Examine whether observed target variation exceeds technical/biological uncertainty enough to support the intended comparisons.
5. Inspect source selection effects, class/contrast prevalence, duplicate backgrounds, and metadata-only predictability.
6. Freeze a practical effect size, primary contrast, final model matrix, and precision plan before the locked test.

A strong full-information predictor is evidence of accessible signal, not an upper bound. No detectable gain from a particular predictor is inconclusive about all possible predictors. If every reasonable baseline suggests little reliable conditional sequence signal, do not market this task as proven to require DNA; retain it as an exploratory forecast test and prioritize another empirical source or the controlled track.

### 18.4 Stage 2: separate extraction, access, and composition

Run the ladder on a common panel:

```text
protocol sanity
-> atomic sequence/evidence reading
-> oracle sequence facts + supplied-rule composition
-> predicted facts + the same composition
-> native/raw DNA + the same target
-> full empirical forecast under the allowed evidence contract
```

At each step, hold the downstream task and budget as constant as possible. Record the information added/removed. Exact substring/edit facts and deterministic scanner outputs are “oracle sequence facts”; they are not hidden biological response labels. A response oracle belongs only in A or an explicitly oracle diagnostic.

If a native model fails while an aligned readout/tool succeeds, investigate native delivery, representation accessibility, and training mismatch before concluding the model ignores biology. If a model succeeds with facts but fails after irrelevant prompt changes, investigate protocol fragility. If atomic inputs are correct but controlled composition fails on held-out structures, that supports a composition bottleneck.

### 18.5 Stage 3: score appropriate changes, not mere sensitivity

Use four intervention categories with different semantics:

| Category | Example | Gold rule | Interpretation |
|---|---|---|---|
| `measured_alternative` | Actual construct/day alternatives in the source | Use each alternative's own measured outcome | Empirical response-profile/context agreement; retain design confounds. |
| `controlled_intervention` | Verified DNA predicate/context change under a synthetic rule | Recompute the exact controlled label | Direct controlled input-necessity/composition test. |
| `semantic_invariance` | Opaque IDs, evidence order, consistent A/B relabeling | Transform/remap the same target exactly | Robustness to irrelevant format changes. |
| `corruption` | Wrong matched sequence or arbitrary scramble | Keep original task association only for degradation analysis; no new biological truth claim | Input dependence or distribution-shift sensitivity. |

For measured pairs, compute prediction-change error:

```text
abs((prediction_j - prediction_i) - (measurement_j - measurement_i))
```

Also report both-endpoints correctness, sign agreement where the measured difference is resolved under a preregistered margin, and uncertainty/calibration. “The answer changed” is not sufficient; random or directionally wrong changes fail.

For invariances, measure mapped prediction difference and evidence consistency. For controlled changes, require the exact rule-predicted update, including screened-off cases where a changed atom should have no effect.

The current empirical source does not provide a second measured double construct with the same three other constructs but a different exact double sequence. Do not fabricate such a matched empirical counterfactual. Use B-panel response profiles for observed alternatives and C-grounded pairs for exact controlled necessity.

### 18.6 Wrong-input and corruption controls

Prefer real sequence replacements matched on permitted input features, length, broad motif class, GC, context, and visible-response strata where feasible. Match using input/development criteria, never the hidden evaluation target. Save donor/recipient IDs privately and the matching algorithm/seed.

Wrong-input comparisons can introduce inconsistent sequence annotations or measurement associations. State exactly whether annotations are recomputed or retained. Either choice has a different interpretation; neither is a controlled molecular intervention. Report matched corruption separately from valid biological alternatives.

Arbitrary shuffling is a secondary stress test because it can move inputs far off distribution. Reverse complementation is not a generic label-preserving augmentation for this reporter assay. Do not award or penalize an unmeasured edited sequence against an invented empirical outcome.

### 18.7 Explicit biological evidence probing

Require compact, typed statements about the actual inputs, such as:

- Which construct positions differ and what bases are present.
- Which permitted motif score/spacing/order changes are supported by a scanner or exact pattern definition.
- Which context fact was supplied and what it does or does not establish.
- Which observed arm contrasts and predicted primitive values enter the final computation.
- Whether a proposed molecular explanation is a hypothesis rather than a measured conclusion.

For a sample of cases, compare prediction-only and prediction-plus-claims elicitation with the same information and matched budgets. This measures whether a demanding output protocol itself degrades a small model. Preserve the main frozen protocol; do not choose the more favorable answer after seeing gold.

Evidence score must not become a verbosity contest or an LLM preference score. A model that correctly predicts an outcome but invents binding evidence has prediction success and grounding failure. A model that accurately describes DNA but predicts the response poorly has extraction success and empirical forecasting failure.

For explanations that mention an editable feature, test corresponding supported controlled or measured alternatives when available. Where the source lacks the needed intervention, report the explanation as unverified instead of manufacturing a counterfactual label.

### 18.8 Required diagnostic interpretation table

| Observed pattern | Supported interpretation | Next check |
|---|---|---|
| Poor protocol/atomic performance | Interface or input-reading failure may dominate | Inspect actual delivered slots, tokenizer, output budget, and task support. |
| Good atoms, poor oracle composition | Composition or instruction-following bottleneck | Controlled structure/premise tests and deterministic executor comparison. |
| Good oracle facts, poor native DNA | Extraction/access/readout bottleneck | Compare raw DNA, aligned readouts, and deterministic tools. |
| Full and no-DNA both strong | DNA may add little under this evidence profile | Strong metadata/evidence baselines and conditional information analysis. |
| Full beats no-DNA but wrong-DNA still strong | Remaining feature/metadata path or weak ablation | Audit hidden sequence-derived inputs and matching quality. |
| Wrong DNA changes answers but worsens correctness unpredictably | Sensitivity, not demonstrated appropriate biological reasoning | Measured/controlled update tests. |
| Strong supervised sequence baseline, weak reasoning models | Dataset has accessible predictive signal; tested reasoning interfaces may be weak | Training-regime and representation-access comparisons. |
| All full-information systems weak and target noisy | Task may lack predictable/identifiable signal at this scale | Assay precision, source design, and alternative datasets. |
| Accurate predictions, unsupported mechanism narratives | Forecasting success with explanation overclaim | Typed support/epistemic grading and independent mechanism evidence. |
| A and controlled C pass; empirical B remains weak | Controlled competence has not transferred to this empirical task | Avoid a broad mechanistic-ability conclusion. |

### 18.9 Minimum evidence for the desired claim

For **A**, require correct oracle composition, relevant-premise updating, invariance, and an explicitly defined held-out-combination test with uncertainty.

For **controlled B**, require C-grounded performance beyond graph/context-only and DNA-only shortcuts, exact matched input-necessity pairs, correct relevant sequence facts, and correct composition on held-out structures.

For **empirical input-grounded behavior**, require incremental sequence value over strong permitted-evidence baselines, correct predictions on actual held-out constructs/contexts, correct relevant evidence statements, and supported response-change behavior. Report the limits imposed by the non-factorial source, assay noise, and source selection.

Do not combine these into a claim that the experiment has proven an internal biological reasoning algorithm or identified a unique molecular mechanism.

## 19. Statistical analysis and sample-size planning

### 19.1 Freeze an analysis plan

Before final model evaluation, store a machine-readable plan declaring:

```text
primary_track and target
primary_split and eligible population
primary_model/condition contrasts
primary_loss and its frozen constants
aggregation weights and missing-output policy
independence groups and resampling procedure
number of stochastic attempts and seed policy
practical effect size and target precision/power
secondary/exploratory analyses
multiple-comparison policy
measurement-uncertainty sensitivity analyses
```

The benchmark should support exploratory analysis, but conclusions must distinguish preregistered and exploratory findings.

### 19.2 Aggregation hierarchy

For the primary comparison:

1. Resolve infrastructure retries according to the frozen policy.
2. Average stochastic attempts for each query×condition×model using the fixed intended attempt count; retain missing supported attempts with the declared failure loss.
3. Aggregate related query losses within family using preregistered equal query weights or a clearly justified alternative.
4. Aggregate family losses within connected biological component.
5. Average components with equal weight for the main independence-aware estimate.

Also provide task-weighted and family-weighted descriptive results. They answer different population questions; do not quietly switch weights to improve a model's score. Repeating a prompt or duplicating a family must not change the principal estimate or artificially narrow its biological confidence interval.

### 19.3 Paired comparison

For models/conditions `M1` and `M2`, compute the per-component paired loss difference on the common eligible panel. Bootstrap components with replacement, preserving all their queries, conditions, and attempts. A practical default is 10,000 resamples with a fixed analysis seed; use fewer only for an explicitly labeled development preview.

Report the estimated difference, confidence interval, number of components, query count, coverage, and practical effect threshold. A positive lower confidence bound for benefit supports a directional claim; a practical-benefit claim requires the prespecified practical threshold. Do not select the threshold after seeing the interval.

Repeated model seeds are nested within biological cases, not additional biological experiments. Report model-run variability separately. If model APIs do not support reproducible seeds, record effective settings and repeated-run identifiers rather than inventing deterministic seed control.

### 19.4 Motif-pair and assay dependence

Families sharing a motif pair may have correlated errors beyond genomic grouping. For pair-holdout conclusions, report pair-level macro scores and a justified hierarchical or crossed-cluster sensitivity analysis. If too few held-out pair groups remain, emphasize uncertainty and avoid broad claims about all unseen regulatory grammars.

All data come from one study/assay system and shared libraries. A component bootstrap estimates variation across the sampled biological designs under that study; it does not create independent laboratories, donors, or cell types. Preserve this external-validity limitation.

### 19.5 Measurement uncertainty

Provide a sensitivity analysis that propagates measurement/contrast uncertainty while preserving within-family/day/shared-DNA covariance. Avoid independent Gaussian noise for each target when the estimator's covariance says they are related.

Do not use inverse-variance weighting by default if it changes the scientific population toward high-expression/high-coverage constructs. If used, report the corresponding estimand and an unweighted sensitivity. Unresolved class cases remain in continuous/calibration reporting; classification-only subsets must publish their selection rule and counts.

### 19.6 Precision and power

Use the development panel's paired **component-level** loss differences to simulate or approximate the precision achievable with available components. Choose a target confidence-interval width or a practically meaningful benefit before fixing the final sample size. Account for motif-pair clustering when it is part of the claim.

Do not count 9,102 related questions, ten barcodes per construct, or several prompt variants as 9,102 independent biological systems. If the desired effect cannot be resolved with available groups, report that limitation or add an independent source. More model attempts can reduce sampling noise from generation but cannot replace new biological groups.

### 19.7 Multiple comparisons and stratification

Predefine a small primary family of comparisons, such as full native versus no-DNA and versus the strong nonsequence baseline on `B_missing`. Apply a declared multiplicity procedure to confirmatory families of tests; report effect sizes/intervals regardless of significance. Label broad model×condition×subset exploration as exploratory.

Useful stratifications include timepoint, intended motif pair, coverage/precision, number of changed bases, source-selection subgroup, train similarity, response magnitude, and contrast uncertainty. Define strata without using model error; do not present a post hoc “hard” subset as the original benchmark.

## 20. Configuration and CLI contract

### 20.1 Configuration principles

All configuration below is proposed and must be implemented. Validate it before doing expensive work. Expand repository paths through `dnaharness.config`; do not duplicate machine-specific roots in these files. Resolve variables once, store the resolved configuration, and hash it.

Each configuration has `schema_version`. Unknown fields, contradictory profiles, missing purpose, unsupported model capabilities, and undeclared evaluation-label access fail preflight. A `null` scientific parameter is a deliberate unresolved decision, not an instruction for an agent to guess silently.

### 20.2 Source and normalization example

```yaml
schema_version: regmech.source.v1
source_id: kim2021_gse158477
accession: GSE158477
logical_family: regmech
source_adapter: kim2021
sequence_field: sequence.nn
expected_insert_length: 160
expected_pair_families: 1517
expected_strict_factorial_families: 0
source_state_semantics: edited_flags
main_design: two_motif_measured_panel
include_three_motif_in_main: false
normalization_id: benchmark_log_ratio_v1
source_manifest: configs/regmech/source_files_kim2021.json
```

```yaml
schema_version: regmech.normalization.v1
normalization_id: benchmark_log_ratio_v1
status: pilot_unfrozen
pool_barcodes_within_replicate: true
aggregate_replicates: mean_log_ratio
barcode_set_policy: fixed_by_design_and_dna_coverage
library_size_universe: full_deposited_count_matrix
pseudocount_rna_aggregate: 0.5
pseudocount_plasmid_aggregate: 0.5
rna_zero_is_missing: false
shared_plasmid_library: true
cross_day_pairing: unpaired_until_source_justified
uncertainty:
  primary: replicate_interval_conditional_on_observed_plasmid
  joint_barcode_sensitivity: true
  resamples: 2000
  seed: 1729
  unconditional_class_claims_enabled: false
equivalence_margin_log2: null
```

The uncertainty configuration is a transparent pilot default. To enable unconditional class claims, implement the shared-DNA propagation/justification gate and set the corresponding frozen method. A final continuous-only release may retain no class margin, provided its intervals and claims state their conditioning correctly.

### 20.3 Split and condition configuration

```yaml
schema_version: regmech.split.v1
split_id: region_holdout_v1
seed: 1729
group_by:
  - source_parent_region
  - overlapping_source_feature_interval
  - any_insert_exact_or_reverse_complement
near_homology:
  enabled: true
  identity_candidate: 0.90
  coverage_candidate: 0.90
  status: freeze_after_input_only_audit
fractions: {train: 0.70, dev: 0.10, eval: 0.20}
all_family_views_together: true
balance_on: [intended_motif_pair, source_design_type]
balance_on_outcomes: false
```

Condition entries must include track, representation, feature profile, measurement visibility, intervention category, output schema, tool policy, and expected capability requirements. Example:

```yaml
schema_version: regmech.conditions.v1
conditions:
  b_missing_native:
    track: B_missing
    representation: native_dna
    profile: dna_design_context
    visible_states: ["00", "10", "01"]
    hidden_states: ["11"]
    show_actual_target_sequence: true
    intervention_category: none
    tools: []
    max_dna_occurrences: 4
    response_schema: regmech.answer.v1
  b_missing_no_dna:
    track: B_missing
    representation: none
    profile: evidence_only
    visible_states: ["00", "10", "01"]
    hidden_states: ["11"]
    sequence_derived_features: false
    intervention_category: information_ablation
    tools: []
    response_schema: regmech.answer.v1
```

In the condition schema, `visible_states` refers to measured responses, not which actual sequences exist in the public biological panel. The distinction must be explicit in validators and UI/report labels.

### 20.4 Controlled schema extension

`C_grounded` episodes add `synthetic_data: true`, `predicate_definitions`, `rule_graph`, and `synthetic_context` to the public discriminated-union schema. These are not arbitrary extra fields in empirical tasks. A predicate definition specifies detector semantics and a node references only declared constructs, predicates, context variables, or earlier graph nodes.

Example rule data, illustrative rather than a complete episode:

```json
{
  "synthetic_data": true,
  "predicate_definitions": [
    {"predicate_id":"pA","kind":"exact_pattern_present","pattern":"ACGTA","strand_policy":"forward","overlap_policy":"allow"},
    {"predicate_id":"pB","kind":"exact_pattern_present","pattern":"TTCGA","strand_policy":"forward","overlap_policy":"allow"}
  ],
  "synthetic_context": {"gate_1":true},
  "rule_graph": {
    "nodes": [
      {"node_id":"nA","op":"predicate","predicate_id":"pA","construct_id":"c0"},
      {"node_id":"nB","op":"predicate","predicate_id":"pB","construct_id":"c0"},
      {"node_id":"nC","op":"context","field":"gate_1"},
      {"node_id":"nD","op":"and","args":["nA","nB"]},
      {"node_id":"nE","op":"and","args":["nD","nC"]}
    ],
    "output_node":"nE"
  }
}
```

This simple graph is useful for an executor fixture. Its associative redundancy means it is not evidence of a deep held-out compositional structure; the generator must apply the simplification/semantic-duplicate checks in Section 10.

### 20.5 Harbor arm registration

Add new arm entries without changing old defaults. Example:

```yaml
arms:
  regmech_direct:
    import_path: dnaharness.harbor_ext.regmech_agents:RegMechDirectAgent
    kwargs:
      protocol_version: regmech.v1
      representation: from_task
      max_generated_tokens: 8192
      max_child_calls: 0
      agent_timeout_sec: 1700
```

Insert this entry under the existing `arms:` mapping, preserving its other entries and the existing defaults; do not replace the file with this excerpt. These kwargs must be declared by the new agent options model. The 8,192-token value is an initial pilot budget, not a mandatory scientific constant. Freeze the actual budget and effective gateway decoding policy before final comparison. Tool/RLM arms get explicitly declared iteration, child-call, and total-token budgets.

### 20.6 Concrete repository job example

This example uses the existing job renderer's fields after the new arm and dataset have been implemented. It runs the native BioReason-compatible served checkpoint on a development release:

```yaml
schema_version: regmech.job.v1
name: regmech_pilot_native
purpose: dev
dataset_root: bm-regmech-dev
datasets:
  - bm-regmech-dev/pilot_v1/b_missing_native
  - bm-regmech-dev/pilot_v1/b_missing_no_dna
n_attempts: 1
n_concurrent_trials: 8
timeout_multiplier: 1.0
max_retries: 1
serve:
  models: [bioreason-1.7b]
  policy: sampled
  log_messages: true
  gpus: 1
cells:
  - arm: regmech_direct
    model: bioreason-1.7b
    kwargs:
      max_generated_tokens: 8192
      max_child_calls: 0
      agent_timeout_sec: 1700
```

`policy: sampled` refers to an existing shared policy; save its effective parameters and seeds. A deterministic RegMech policy must be explicitly added to the shared gateway configuration before using its name. GPU/concurrency settings are pilot examples and must be adjusted to the actual registered checkpoint and hardware.

For a matrix of models and conditions, the planner must emit compatible job groups. Existing Harbor job specs take a Cartesian product of agents and datasets; they do not automatically skip a model that cannot consume one condition. Do not put incompatible native/text-only cells into a shared job and rely on failure handling to establish compatibility.

Smoke jobs use `purpose: plumbing`, dataset `bm-regmech-smoke/smoke_v1/<condition>`, and existing builtin `oracle`/`nop` arms. Implement an explicit CPU Harbor launch path that bypasses `slurm/serve_and_run.sbatch`: that script requests GPUs and divides a memory fraction by the number of models, so an empty serving list is not supported. The CPU path invokes the rendered Harbor configuration without starting model servers, while retaining the relevant Apptainer bind-variable cleanup and process-reaper setup from repository launch conventions. A rendered `serve.json` may exist as metadata but is not fed to the GPU launcher.

### 20.7 Required proposed CLI

Implement `python -m dnaharness.bm.regmech.cli` with the following command groups. Each command prints a small structured status and artifact paths, writes a detailed machine-readable report, and exits nonzero on a violated required contract.

| Command | Required behavior |
|---|---|
| `doctor` | Check repository commit, dependencies, configured paths, Harbor patch, image, tool availability, and model registry without downloading checkpoints unexpectedly. |
| `source download` | Fetch verified source bytes atomically with retries/checksums. |
| `source audit` | Reproduce sequence/state/count/intervention audits and source inventory. |
| `curate` | Build typed source records with private provenance. |
| `group` | Build input-only biological connected components and similarity report. |
| `split` | Freeze train/dev/eval/purge manifests for a declared protocol. |
| `normalize` | Produce measurement/covariance tables under a named estimator. |
| `qc` | Apply frozen or explicitly pilot QC and emit complete attrition. |
| `targets` | Derive contrasts and uncertainty/evidence statuses. |
| `controlled build` | Generate and verify controlled tasks/structure splits. |
| `baseline fit` | Fit authorized train models/readouts; enforce train/dev lineage. |
| `baseline evaluate` | Evaluate a declared split without refitting. |
| `tasks build` | Generate public episodes, audit visibility, and export a staged Harbor release. |
| `cache export` | Export label-free handle/sequence manifests for native encoding. |
| `cache verify` | Verify exact encoder/cache/projector coverage and provenance. |
| `preflight` | Validate a full run, capabilities, visibility, purpose, budgets, effective decoding, and expected ledger. |
| `jobs render` | Run new validation, then call/reuse the existing job renderer and save the expected trial ledger. |
| `run` | Launch a declared Harbor or native-batch plan through the repository's executor/Slurm route; no implicit execution-mode switch. |
| `collect` | Ingest all expected attempts, failures, shards, retries, and usage. |
| `score` | Independently rescore immutable answers. |
| `analyze` | Execute the frozen statistical plan. |
| `gate` | Emit engineering/scientific gate outcomes with reasons. |
| `report` | Produce dataset/model cards, tables, plots, and final Markdown/HTML report. |
| `freeze` | Create immutable release/run manifests after required artifacts/gates exist. |

Recommended implementation runbook, with paths resolved from configuration:

```bash
python -m dnaharness.bm.regmech.cli doctor --config configs/regmech/pilot.yaml
python -m dnaharness.bm.regmech.cli source download --config configs/regmech/source_kim2021.yaml
python -m dnaharness.bm.regmech.cli source audit --config configs/regmech/source_kim2021.yaml
python -m dnaharness.bm.regmech.cli curate --config configs/regmech/pilot.yaml
python -m dnaharness.bm.regmech.cli group --config configs/regmech/splits_region_v1.yaml
python -m dnaharness.bm.regmech.cli split --config configs/regmech/splits_region_v1.yaml
python -m dnaharness.bm.regmech.cli normalize --config configs/regmech/normalization_logratio_v1.yaml
python -m dnaharness.bm.regmech.cli qc --config configs/regmech/qc_pilot.yaml
python -m dnaharness.bm.regmech.cli targets --config configs/regmech/pilot.yaml
python -m dnaharness.bm.regmech.cli controlled build --config configs/regmech/pilot.yaml
python -m dnaharness.bm.regmech.cli tasks build --config configs/regmech/pilot.yaml --purpose dev
python -m dnaharness.bm.regmech.cli preflight --config configs/jobs/regmech_pilot.yaml
python -m dnaharness.bm.regmech.cli jobs render --config configs/jobs/regmech_pilot.yaml
```

These commands are an implementation target, not commands that exist in the inspected branch. The README must replace any provisional filenames with the implemented ones and demonstrate an end-to-end synthetic smoke. For a rendered real Harbor job, the underlying launch is `harbor run -c <rendered_job_dir>/harbor_config.yaml`, inside the repository's correctly provisioned orchestration/serving environment.

### 20.8 Error and gate exits

Distinguish execution failure from a scientifically inconclusive finding. Suggested exit convention:

- `0`: command completed and all required engineering contracts for that command passed; report may contain scientific `inconclusive`/`unsupported_by_source` flags.
- `2`: invalid configuration/schema/access/capability.
- `3`: source integrity, visibility, split, or scorer consistency failure.
- `4`: required runtime/service/environment failure.

The `freeze` command for a claimed validated release additionally fails when a required scientific gate for that claim has not passed. A separately labeled exploratory release can be frozen with explicit unsupported/inconclusive claim flags; it cannot acquire a stronger claim merely through a successful command exit.

## 21. Reproducibility, execution, caching, and recovery

### 21.1 Run fingerprint

Hash the complete scientific/execution identity:

```text
repository commit and dirty-tree patch hash if permitted
source bytes and parser/audit versions
normalization/QC/target/split/grouping manifests
public episode manifest and visibility policy
prompt/schema/scorer versions
model/checkpoint/tokenizer/encoder/projector revisions
cache extraction implementation, layer, dtype, preprocessing
image/runtime/dependency versions
track/profile/condition/arm/execution mode
requested and effective decoding policy/seed policy
training/readout/calibration lineage
resource/tool/retry budgets
analysis plan and aggregation constants
```

Resume only if the fingerprint matches. An answer file named by task alone is insufficient. Store model randomness separately from HMAC task naming; copying a secret key must not be necessary to reproduce the scientific episode contents.

### 21.2 Determinism levels

Report whether a run is content-reproducible, configuration-reproducible, or bitwise reproducible. GPU kernels, API providers, and serving stacks may prevent bitwise equality despite matched settings. Never claim a seed was applied unless the serving path confirms it.

For a new deterministic gateway policy, derive a call seed from the run's registered seed, stable episode ID, intended attempt index, and call index. Authentication/session tokens remain random and separate. Preserve legacy behavior for old arms. Store the effective seed for each root/child call.

### 21.3 Caching

Separate caches for source bytes, curated data, normalized measurements, deterministic features, native encoder tensors, learned predictions, and final model answers. Each cache key includes the relevant complete upstream hashes. No final-answer cache may cross a change in prompt, condition, evidence visibility, model revision, target definition, or seed policy.

A native biological cache contains sequence/embedding data only. A learned-prediction cache includes training lineage and may not expose test-trained outputs. A response cache from one episode must not make another episode's hidden target visible through a tool or shared conversation memory.

### 21.4 Sharding and retries

Materialize a deterministic expected ledger before submission. Shards must be disjoint and their union must equal the ledger. Prefer sharding by component for analysis convenience, but execution may shard tasks provided all identity/attempt metadata are preserved.

Write results atomically or append with a single writer per shard. Detect partial final JSONL lines, duplicate attempt IDs, conflicting fingerprints, and missing shard files. Keep a failure ledger and expose retry commands that operate on explicit infrastructure-failure statuses. Do not silently skip null answers because the legacy writer marked a task “done.”

**Existing Slurm launcher constraints:** `slurm/serve_and_run.sbatch` loads the first job's `serve.json` for an allocation. A multi-job allocation must therefore use a planner-produced, fingerprinted union of all required model/metadata/cache/placement/score resources, or use separate allocations. Matching model names and decoding policy alone is insufficient when later jobs need different release handle registries. Never assume later `serve.json` files are automatically merged.

The existing filtered `harbor jobs resume -f` path can remove/re-run selected trial directories. Before invoking it, archive the original trial artifacts and immutable failure/usage/cost records, link the new attempt as a retry, and verify the expected ledger still accounts for both. Do not let convenience resume erase failed attempts or their compute cost.

Do not inherit a broad legacy `RuntimeError` retry filter without classifying its cause. Only declared infrastructure failures qualify for an infrastructure retry; malformed/incorrect completed model outputs do not.

### 21.5 Budget planning

Estimate cost from a pilot's measured tokens, native encodings, latency, memory, and tool calls. Plan the full matrix as:

```text
eligible biological queries
× compatible track/profile conditions
× models
× intended stochastic attempts
+ declared decomposition/tool calls and infrastructure retries
```

Report both planned and realized counts/costs. Use adaptive concurrency for hardware capacity only, not adaptive stopping based on whether a model is winning. Any scientific early-stopping rule must be preregistered.

## 22. Acceptance and regression tests

### 22.1 Test philosophy

Tests must protect meaningful scientific and integration contracts. Use small synthetic fixtures for algebra, malformed outputs, permissions, and controlled generators. Use the pinned public source for a separately marked source audit/integration test. Synthetic fixtures must never be presented as empirical benchmark rows.

The full GPU model matrix is not a unit-test prerequisite. Mock rendering/gateway tests should catch slot, schema, and registry failures cheaply; each claimed production adapter still needs a real checkpoint smoke before scientific use.

### 22.2 Source and sequence tests

- **T-DATA-01:** Exact source hashes, bytes, table columns, and cardinalities match the pinned manifest.
- **T-DATA-02:** Compound count/FASTA joins are one-to-one and verify both source-ID components; collisions fail.
- **T-DATA-03:** All expected insert/adapter/barcode slices match; the empty mutant-string field is never used as DNA.
- **T-DATA-04:** All barcode rows of a state resolve to one actual insert; barcode/adapters never enter the model biological channel.
- **T-DATA-05:** Source combo orientation and canonical A/B mapping are correct; `-1` and triples are not coerced into quartets.
- **T-DATA-06:** A hand-made strict sequence quartet passes; a changed double scramble fails; the pinned source yields zero strict families.
- **T-DATA-07:** Identical WT/B-single source inserts are flagged as identity controls, not scored as ordinary perturbation effects.
- **T-DATA-08:** No empirical row can reference an unassayed synthetic DNA sequence with a source response label.
- **T-DATA-09:** Missing source rows, observed zeros, and invalid values remain distinguishable through parsing/QC.

Standalone edit-algebra fixture, separate from the 160 bp source validator:

```text
S00 = AACCGGTT
S10 = ATCCGGTT
S01 = AACCGGAT
S11 = ATCCGGAT      # strict combination: pass
bad = AGCCGGAT      # different A allele in double: fail
```

### 22.3 Measurement and uncertainty tests

- **T-MEAS-01:** Barcode pooling, library totals, pseudocount placement, log base, and replicate averaging match a hand calculation.
- **T-MEAS-02:** Mean of replicate log ratios is not accidentally replaced by mean of barcode logs or log of pooled biological counts.
- **T-MEAS-03:** Author multiplication/rlog and benchmark division/log-ratio pipelines have different IDs and cannot be mixed.
- **T-MEAS-04:** Shared DNA vectors are reused across dependent samples in uncertainty propagation.
- **T-MEAS-05:** Cross-day contrast differences cancel shared DNA under the stated fixed-barcode assumptions, including the unpaired RNA calculation.
- **T-MEAS-06:** Replicate-only intervals are labeled conditional; unconditional class claims fail without the required DNA uncertainty gate.
- **T-MEAS-07:** Zero RNA with adequate DNA is retained as a valid possible inactive outcome under the estimator/QC policy.
- **T-MEAS-08:** Visible source-day estimates do not change when only hidden target-day RNA counts change, except a narrowly documented assay-wide nuisance offset if applicable.
- **T-MEAS-09:** Four-construct and cross-day covariance propagation agrees with direct calculation on a known covariance matrix.
- **T-MEAS-10:** Equivalence, positive, negative, unresolved, and boundary cases obey the declared margin/interval rules.

Numeric fixtures using `y00=2.0,y10=1.2,y01=1.6`:

| `y11` | Expected epsilon | Use |
|---:|---:|---|
| 0.8 | 0.0 | Additive log-scale null. |
| 0.5 | -0.3 | Negative contrast. |
| 1.1 | +0.3 | Positive contrast. |

For `delta=0.2`, interval `[-0.1,0.1]` is equivalent, `[-0.4,0.4]` unresolved, `[0.3,0.8]` positive, and `[-0.8,-0.3]` negative. These margins are test fixtures, not a selected biological release margin.

### 22.4 Visibility and isolation tests

- **T-LEAK-01:** Changing only private gold leaves public inputs/instructions unchanged for a fixed authorized evidence set.
- **T-LEAK-02:** Hidden raw counts and all their response derivatives are absent from public inputs, prompt, tools, logs/errors returned to the model, and caches.
- **T-LEAK-03:** An A-task affine closure succeeds; B direct/invertible target leakage fails, including contrasts, fold changes, ranks, and labels.
- **T-LEAK-04:** An unrecognized new source column is blocked by default.
- **T-LEAK-05:** Source IDs containing trajectory/grammar/outcome hints never appear in the public package.
- **T-LEAK-06:** Native handle export is label-free and authorized per episode; unknown/cross-episode IDs fail without private details.
- **T-LEAK-07:** A real agent-phase filesystem/network probe cannot access tests, solutions, private `_meta`, raw hidden counts, previous answers, or evaluator APIs.
- **T-LEAK-08:** Train/dev/native launchers reject eval-root access and missing purpose; path traversal/symlink resolution cannot bypass the gate.
- **T-LEAK-09:** No-DNA/no-context variants remove all declared derivative channels, or are renamed honestly as feature-only conditions.

### 22.5 Splits and controlled tasks

- **T-SPLIT-01:** All family variants/days/barcodes/views remain in one component and split.
- **T-SPLIT-02:** Exact/RC/overlap/declared near-homology grouping is transitive and reproducible.
- **T-SPLIT-03:** Pair holdout canonicalizes A/B ordering and aliases; bridge components are purged, not split.
- **T-SPLIT-04:** Training/readout/calibration manifests contain no evaluation components or prohibited target-day labels.
- **T-CTRL-01:** Every generated controlled label equals reference execution from actual DNA and public atom definitions.
- **T-CTRL-02:** Targeted edits are globally rescanned; unintended predicate changes are rejected or explicitly incorporated.
- **T-CTRL-03:** Same graph/context with changed DNA and same DNA with changed graph/context produce the intended gold updates.
- **T-CTRL-04:** Screened-off/irrelevant changes preserve the output.
- **T-CTRL-05:** Simplification removes cosmetic depth and semantic duplicate/isomorphic structures from claimed novel holdouts.
- **T-CTRL-06:** All synthetic outcomes have an unmistakable provenance flag and cannot enter empirical measurement tables.

### 22.6 Harbor and model interface tests

- **T-HARBOR-01:** Helper-generated TOML validates against the resolved Harbor patch and the installed wheel includes new schemas/prompts.
- **T-HARBOR-02:** Real CPU oracle/nop smoke verifies input delivery, phase isolation, answer transfer, and expected reward.
- **T-HARBOR-03:** Public rendering uses full instruction and every required construct/context/observation; legacy prompts remain byte-identical.
- **T-HARBOR-04:** Native quartet has exactly four occurrences in the permitted message, with correct slot order/hash; duplicate handle occurrence and missing cache fail preflight.
- **T-HARBOR-05:** Raw mode contains the actual raw inserts; evidence-only mode contains no covert sequence channel.
- **T-HARBOR-06:** The new capability registry maps to a real shared serving entry/checkpoint/port; unsupported configurations fail before submission.
- **T-HARBOR-07:** Requested/effective decoding settings and seeds are reconciled; a new deterministic seed policy is independent of authentication tokens.
- **T-HARBOR-08:** Nested release condition paths resolve the correct `_meta`; task IDs are unique across A/B/profile views.
- **T-HARBOR-09:** Build skip/overwrite cannot create stale task inputs with a new index/gold; reserved metadata cannot overwrite identity fields.
- **T-HARBOR-10:** Actual checkpoint smoke validates native projector/encoder compatibility and no silent truncation for every claimed supported adapter.

### 22.7 Scoring, collection, and statistics tests

- **T-SCORE-01:** Correct, wrong, missing, abstained, partial, malformed, duplicate-key, nonfinite, and contradictory outputs receive distinct expected states.
- **T-SCORE-02:** No default-null prediction gets accidental zero-contrast credit.
- **T-SCORE-03:** A displayed-value arithmetic tolerances agree with rendering precision.
- **T-SCORE-04:** B primitive/contrast forecast errors are not double-counted; arithmetic consistency remains separately scored.
- **T-SCORE-05:** A true substring with an irrelevant location is factually correct but does not satisfy required relevant-evidence coverage.
- **T-SCORE-06:** PWM evidence cannot satisfy a claim of observed binding; invented evidence IDs fail support.
- **T-SCORE-07:** Sandbox and host scorer outputs agree on identical answer/gold bytes.
- **T-COLLECT-01:** Expected-ledger collection retains missing supported attempts and all declared shard files.
- **T-COLLECT-02:** Retries/duplicate outputs do not inflate sample size; conflicting fingerprints fail.
- **T-COLLECT-03:** Multi-job Slurm plans include every release's serving metadata, and filtered Harbor resume preserves original trial/failure/cost records before any directory replacement.
- **T-STATS-01:** Duplicating prompts or attempts does not increase biological group count or spuriously shrink group-level intervals.
- **T-STATS-02:** Paired component bootstrap preserves condition pairing and matches a small hand-understood fixture.
- **T-STATS-03:** Class/continuous metrics, clipping constants, coverage, failure penalties, and weights match the frozen plan.
- **T-REGRESS-01:** Existing Harbor/BM/VEP/KEGG tests and representative old rendered tasks/scores remain unchanged except intentional additive registry entries.

## 23. Release gates and permitted conclusions

### 23.1 Gate records

Every gate emits `gate_id`, `status`, `scope`, evidence artifact hashes, relevant counts, reason, and blocked claims/actions. Status is `pass`, `fail`, `inconclusive`, `not_applicable`, or `unsupported_by_source`. A gate cannot be silently bypassed by renaming a condition.

| Gate | Pass requirement | Failure consequence |
|---|---|---|
| G0 repository compatibility | Additive integration, pinned dependencies, no legacy regression | Stop engineering release until repaired. |
| G1 source integrity | Exact sequence/count/state mapping and reproducible inventory | Stop affected empirical tasks. |
| G2 measurement validity | Frozen estimator, appropriate uncertainty, QC/attrition, scale integrity | Invalid point-estimate/scale construction stops empirical scoring. Valid point estimates with unresolved uncertainty/margins may proceed as explicitly continuous exploratory evaluation; no unsupported class claims. |
| G3 strict factorial | Actual exact-edit union consistency | **Known unsupported for this source: 0/1,517.** Do not block descriptive-panel prediction; block strict-edit epistasis claims. |
| G4 visibility/isolation | Field allowlist, raw-count provenance closure, runtime separation | Stop model scoring until repaired. |
| G5 split independence | No prohibited family/region/duplicate overlap; declared OOD semantics | Rebuild or withdraw the affected generalization claim. |
| G6 Harbor/adapter validity | Real smoke, delivered slots/evidence, effective policy, host/verifier agreement | Block unsupported/broken model×arm cells. |
| G7 A solvability | Exact reference execution, adequate displayed evidence, invariant/update fixtures | Fix labels/protocol before evaluating composition. |
| G8 controlled input necessity | Two-way matched necessity pairs and shortcut audits | Withdraw controlled grounded-composition claim until repaired. |
| G9 empirical signal | Development evidence of reliable predictable variation and characterized conditional input value | If weak/uncertain, retain exploratory prediction diagnostic; do not claim validated DNA necessity. |
| G10 final A behavior | Held-out composition/update/invariance results with uncertainty | Report supported or inconclusive A behavior for each system. |
| G11 final B behavior | Paired empirical/controlled input-value and grounding tests under declared scope | Report supported or inconclusive behavior, not an automatic mechanism claim. |
| G12 molecular mechanism | Independent evidence discriminating the proposed causal explanation | Usually unsupported by the basic panel; retain hypotheses as hypotheses. |

G9 is a benchmark-design gate, not a requirement that a favored model win. G10/G11 are findings, not reasons to delete valid tasks on which models fail. A useful benchmark can reveal a genuine limitation; an unidentifiable or leaked task cannot establish that limitation.

### 23.2 Acceptable result statements

Examples:

- “The model composes the supplied reporter measurements correctly and follows controlled premise changes.”
- “On the controlled provided-rule track, the model uses DNA-derived predicates to generalize to held-out rule combinations.”
- “On this selected keratinocyte reporter panel, actual sequence improves held-out construct prediction over the preregistered nonsequence baselines.”
- “The model's evidence claims correctly identify the supplied sequence changes and context, but the assay does not identify a unique causal mechanism.”
- “The current empirical task does not yet demonstrate incremental sequence value under the tested evidence profile.”
- “The native interface underperforms a trained readout from the same encoder; this is consistent with an access/readout or adaptation mismatch under this protocol. The matched-training and oracle/predicted/native ladder further constrain the explanation.”

Unacceptable unsupported statements:

- “DNA is required” solely because DNA appears in the prompt.
- “The model reasons mechanistically” solely from higher endpoint accuracy or a plausible explanation.
- “Exact nucleotide epistasis” for the audited independently scrambled panel.
- “Cell-type generalization” for the three related differentiation days.
- “No biological information exists in the encoder” from one unsuccessful probe.
- “Independent N=9,102 biological samples” from related query views.
- “Faithful chain of thought” from evidence-statement agreement.

### 23.3 If the source cannot support the intended ambition

Do not repair a failed scientific gate by inventing labels or loosening claims invisibly. Deliver the engineering package and a candid validity report. Then either:

1. Retain the empirical track as a descriptive response-prediction/composition benchmark.
2. Use the controlled track for exact provided-rule grounded composition.
3. Add a new empirical source with measured exact combinations, independently varied contexts, repeated scramble realizations, or orthogonal mechanism assays.

Record the decision as a new source/claim version. This preserves useful work while making the research conclusion trustworthy.

## 24. Coding-agent work packages

### 24.1 Ownership and dependency order

Use isolated branches/worktrees according to repository policy. Assign shared contracts to one owner before parallel implementation. Agents should not independently invent incompatible episode, target, or trial schemas.

| Work package | Suggested owner | Dependencies | Concrete output and acceptance |
|---|---|---|---|
| WP0 repository reconnaissance | Integration lead | None | Current commit/AGENTS/dependency audit; mapping of this spec to branch drift; no unrelated edits. |
| WP1 contracts and reference executor | Core/schema agent | WP0 | Typed schemas, canonical state/target functions, controlled rule executor, small golden fixtures. |
| WP2 source and measurement pipeline | Data/statistics agent | WP1 | Downloader, audit, joins, normalization, covariance/QC, attrition, source card; reproduces source counts and zero strict quartets. |
| WP3 grouping/splits/visibility | Evaluation-design agent | WP1; parsed inputs from WP2 | Frozen group/split manifests, provenance DAG, closure/allowlist tests. |
| WP4 controlled generator | Evaluation-design agent | WP1 | Exact sequence/rule generator, simplification, two-way necessity pairs, structure holdouts. |
| WP5 Harbor export/agents/collector | Integration agent | WP1; small synthetic tasks | Safe writer, real CPU smoke, new direct agent, canonical ledger/collector, private grading boundary. |
| WP6 model registry/native bridge | Model-serving agent | WP5 | Registry mapping, raw/native renderers, cache/slot tests, effective decoding policy, real model smoke. |
| WP7 baselines/features/tools | Modeling agent | WP2–WP3; WP1 | Strong nonsequence/sequence/readout baselines, training lineage, deterministic tools. |
| WP8 pilot validity study | Research/evaluation lead | WP2–WP7 | Development A/B/C results, shortcut/leakage/precision audit, final configuration decisions. |
| WP9 freeze and full evaluation | Integration/evaluation lead | WP8 gates | Immutable release/run manifests, compatible Harbor jobs, complete attempts/failures, no test-guided retuning. |
| WP10 analysis and report | Analysis agent | WP9 | Paired/grouped statistics, evidence metrics, resource tables, calibrated conclusions, reproducible report. |

WP2, WP4, and the synthetic portion of WP5 can proceed in parallel once WP1 is stable. Do not let model experiments outrun label/visibility validation. WP7 can begin with development fixtures but cannot fit on an unreviewed split.

### 24.2 Milestones

**M0 — design and source truth:** source audit, claim boundaries, schemas, and strict-factorial result recorded. No model score is required.

**M1 — executable plumbing:** a synthetic A/C task runs through actual Harbor oracle/nop and the new direct agent; host/scorer agree; gold is inaccessible during the solver phase.

**M2 — empirical pilot:** curated development panel, frozen provisional estimator, complete ablation/baseline pilot, model capability checks, and a scientific gate report.

**M3 — locked comparison:** final split/task/model/analysis manifests frozen; full supported matrix run with expected-ledger completeness and resource accounting.

**M4 — research deliverable:** all result tables reproduce from immutable predictions; claims match gates; source/assay/interface limitations are prominent.

### 24.3 Agent handoff format

Each work package hands off:

```text
implemented requirements and files
public API/schema versions
input/output artifact locations and hashes
commands run and meaningful verification results
remaining blocked assumptions/gates
compatibility or migration notes
next package's exact entry point
```

Pull requests should explain the scientific/engineering problem addressed, behavior added, validation performed, and remaining limitations. Keep source-data changes, interface changes, and scientific interpretation changes distinguishable in review.

### 24.4 Stop conditions for coding agents

Stop the affected stage and emit a concrete report when source checksums differ, joins are ambiguous, hidden targets become visible, split independence fails, a model silently truncates required inputs, a scorer cannot reproduce its own gold, or the effective serving configuration differs from the declared one.

A missing optional feature should not block unrelated authorized work. A source limitation should block the unsupported claim, not silently discard an otherwise useful descriptive track. Do not ask for permission merely to implement the specified reversible plumbing or run local synthetic checks; escalate actual unresolved scientific choices through the decision log with concrete alternatives and evidence.

## 25. Reports and deliverables

### 25.1 Required repository deliverables

1. Implemented package, configurations, schemas, CLI, tests, and new Harbor agents.
2. `docs/regmech/README.md` with a short start path, full runbook, environment setup, and exact supported model matrix.
3. Dataset card with source provenance, assay scope, sequence extraction, normalization, uncertainty, selection bias, source counts, QC attrition, split independence, and license/redistribution status.
4. Protocol/analysis plan explaining A/B/C, allowed evidence, ablations, primary endpoints, and claim gates.
5. Source audit and gate reports in machine-readable form.
6. Frozen release/run/expected-trial manifests and immutable scoreable predictions.
7. Final report plus CSV/Parquet result tables and plotting code.

Do not commit credentials, local HMAC secrets, proprietary checkpoint weights, huge downloaded archives, or private environment paths into public documentation. Follow the repository's existing artifact-storage conventions.

### 25.2 Required report sections

The report must stand alone and contain:

- **What was evaluated:** actual source, constructs, timepoints, estimator, independent groups, task tracks, and model interfaces.
- **What was withheld:** a clear public/private evidence table for every main track.
- **Data validity:** exact versus motif-state status, sequence audit, uncertainty, QC attrition, and preprocessing leakage audit.
- **Engineering validity:** real Harbor smoke, adapter/cache/slot checks, failure/coverage accounting.
- **Goal A results:** atoms, oracle composition, premise updates, invariance, held-out structures, and controlled complexity curves.
- **Goal B results:** full versus no-DNA/annotations/context controls, strong supervised references, measured/controlled response changes, and explicit evidence metrics.
- **Model comparison:** training regime, representation, tools, supported coverage, accuracy/loss/calibration, and resource usage.
- **Statistical support:** group counts, paired effect sizes/intervals, multiplicity policy, and sensitivity analyses.
- **Permitted conclusions:** gate-derived findings and unresolved hypotheses, including the known absence of strict factorial examples.

### 25.3 Required figures/tables

Use standard reproducible plotting tools for exportable figures. Suggested minimum set:

1. Source/QC/split attrition table with biological counts distinct from task execution counts.
2. Track×profile×model capability/coverage matrix.
3. A oracle/atomic/composition and controlled-depth results.
4. Paired full-minus-no-DNA and full-minus-strong-baseline effect plots with group confidence intervals.
5. Native → predicted facts → oracle facts diagnostic comparison, keeping information changes explicit.
6. Measured versus predicted construct/contrast plots, with within-family views and uncertainty.
7. Calibration/interval score and selective-risk plots.
8. Evidence factuality/support/relevance/coverage table, including unsupported causal-claim rate.
9. Performance versus tokens/tool calls/latency or measured compute.

Avoid a single unqualified leaderboard score. Put coverage and uncertainty beside performance, and source limitations beside the corresponding claims.

## 26. Extensions and deferred scope

### 26.1 Exact factorial empirical source

A future source can activate `strict_nucleotide_factorial` only after the edit algebra and assay metadata pass. Prefer measured reference/single/double combinations with identical fixed alleles, repeated independent biological measurements, and enough backgrounds/contexts to support held-out composition. Repeated independent scramble realizations would also help distinguish motif-targeted effects from a particular scramble sequence.

Even a strict phenotype interaction does not identify direct molecular binding/cooperation. Orthogonal occupancy, TF perturbation, rescue, or biochemical evidence is needed for stronger mechanism claims.

### 26.2 Triple-motif panel

The 19 source triple examples may support exploratory three-way descriptive contrasts if every actual state is curated and uncertainty is adequate. They represent one motif triple, so they do not establish broad three-way compositional generalization. Preserve the source's non-factorial scramble caveat and the native four-occurrence limit. Do not silently split eight states into separate calls and call that the same direct protocol.

### 26.3 Mechanism discrimination and experiment selection

Optional controlled extension: define a finite hypothesis class, evidence likelihood, prior if used, query costs, and a reserved target. Score a prediction only when the evidence identifies it or permit a set/distribution over compatible predictions. An “optimal next experiment” requires a declared objective and budget; there is no universal best query.

An empirical active-measurement track must reserve hidden primitives, not merely a derived label. Allowing all four constituent responses trivially reveals the contrast. Query tools must enforce the visibility closure and log costs. A rescue claim requires an actually measured rescue construct/context; do not infer one from a general mechanism story.

### 26.4 Other biological mechanisms

The framework may later support uORF/translation, splice regulation, RNA stability, or additional regulatory systems, but each needs its own source adapter, measurement scale, intervention algebra, supported-model interface, and claim gates. Do not relabel an RNA/protein task as a DNA-native mechanism merely because a nucleotide string can be supplied.

One previously considered extension is May et al.'s uORF/UPF1 study, with matched leader edits and cellular backgrounds. It should remain a separate family/source release until joins, actual assayed sequence boundaries, response measures, and uncertainty are fully specified. Do not combine its sample counts or metrics with RegMech v1 to inflate dataset breadth. [S6]

## 27. Definition of done

### Engineering completion

- [ ] New code is integrated additively in the target repository, with implemented commands and installed package resources.
- [ ] Source ingestion/audit is reproducible from pinned public bytes.
- [ ] Public/private schemas and the provenance/visibility boundary are enforced.
- [ ] Biological grouping, splits, estimator, targets, and QC produce immutable manifests.
- [ ] A, B-missing, B-panel, and controlled tasks export as actual Harbor tasks.
- [ ] New agents consume the full typed task; native/raw/evidence paths are verified.
- [ ] Native handle/sequence/cache registries agree and the effective decoding policy is logged.
- [ ] Real Harbor oracle/nop and representative model smoke runs pass.
- [ ] Both Harbor and declared native batch results normalize to the expected ledger without dropping failures.
- [ ] Strict scorer, host rescoring, baseline fitting, group analysis, and reports are reproducible.
- [ ] Meaningful acceptance/regression tests pass; unsupported capabilities are documented.

### Scientific completion for the initial study

- [ ] Exact-nucleotide factorial claims are disabled for the current source and zero eligibility is reported.
- [ ] Author reproduction and benchmark reanalysis are distinct and correctly labeled.
- [ ] Continuous targets and their uncertainty are validated; classes are enabled only if justified.
- [ ] A tests include atomic, oracle, relevant-update, invariance, and held-out-combination checks.
- [ ] Controlled grounded tasks verify both DNA and rule/context necessity without synthetic/empirical mixing.
- [ ] B includes strong nonsequence/sequence references and matched information ablations.
- [ ] Native/predicted/oracle comparisons diagnose access versus composition without leaking target outcomes.
- [ ] Explicit biological statements receive factual/support/relevance/epistemic scores.
- [ ] Final comparisons use grouped uncertainty, fixed denominators, and a frozen analysis plan.
- [ ] The report states which desired claims are supported, inconclusive, or unsupported by the source.

The project is complete when it can both produce a defensible positive result and reveal that the proposed evaluation does **not** test the intended capability. A successful software run alone is not the scientific finish line.

## 28. Sources and pinned implementation references

### Biological sources

- **[S1]** Kim et al. (2021), *The dynamic, combinatorial cis-regulatory lexicon of epidermal differentiation*. [PubMed](https://pubmed.ncbi.nlm.nih.gov/34650237/), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8763320/), [DOI](https://doi.org/10.1038/s41588-021-00947-3). Supports assay design, selection procedure, published normalization, and biological interpretation limits; source-specific counts in this spec were additionally audited from deposited files.
- **[S2]** [GEO GSE158477](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158477), the MPRA deposit; [GSM4801404](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4801404), design/plasmid sample. Broader study: [GSE181416](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181416). File URLs and checksums are in Section 2.4.
- **[S3]** Source design code at `kundajelab/tronn` commit `59654a958f6debb5be150e383e96997f1982359d`: [MPRA builder](https://github.com/kundajelab/tronn/blob/59654a958f6debb5be150e383e96997f1982359d/scripts/ggr/ggr_build_mpra.py), [mutagenizer](https://github.com/kundajelab/tronn/blob/59654a958f6debb5be150e383e96997f1982359d/tronn/nets/mutate_nets.py).
- **[S4]** [MPRA sequence utilities](https://github.com/kundajelab/tronn/blob/59654a958f6debb5be150e383e96997f1982359d/tronn/util/mpra.py), same pinned design repository. Publication archive: [Zenodo 10.5281/zenodo.5160998](https://doi.org/10.5281/zenodo.5160998).
- **[S5]** Analysis repository `vervacity/ggr-project` commit `7a9155c5fb573f7b877c63390f8052fcda5b6f6e`: [analysis driver](https://github.com/vervacity/ggr-project/blob/7a9155c5fb573f7b877c63390f8052fcda5b6f6e/scripts/analyze.mpra.py), [count/MPRA analysis](https://github.com/vervacity/ggr-project/blob/7a9155c5fb573f7b877c63390f8052fcda5b6f6e/ggr/analyses/mpra.py), [rlog normalization](https://github.com/vervacity/ggr-project/blob/7a9155c5fb573f7b877c63390f8052fcda5b6f6e/R/normalize.rlog.R). Publication archive: [Zenodo 10.5281/zenodo.5161189](https://doi.org/10.5281/zenodo.5161189). Audited commits are not asserted byte-identical to publication archives; a reproduction pipeline must reconcile differences.
- **[S6]** Optional future source: May et al. (2023), uORF/UPF1 study. [PubMed 37227054](https://pubmed.ncbi.nlm.nih.gov/37227054/), [DOI 10.7554/eLife.69611](https://doi.org/10.7554/eLife.69611). Not part of the required RegMech v1 empirical source.

### Repository references

All links below are pinned to the inspected branch snapshot, not moving `main` documentation.

- **[R1]** [Project dependencies](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/pyproject.toml).
- **[R2]** [BioMirage Harbor TaskWriter](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/harbor.py), [shared task helpers](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/adapters/common.py).
- **[R3]** [Native batch runner](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/runner.py), [BM collector](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/collect.py), [legacy scoring](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/bm_scoring.py).
- **[R4]** [Harbor agents](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/harbor_ext/agents.py), [runtime dispatcher](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/runtime/run_rlm.py), [runtime prompts](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/runtime/prompts.py).
- **[R5]** [Native renderer/handle policy](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/serving/native.py), [gateway](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/serving/gateway.py), [model/path configuration](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/config.py), [shared model registry](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/configs/models.yaml).
- **[R6]** [Job rendering](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/jobs.py), [access classes](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/configs/data_access.yaml), [arm registry](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/configs/harness/arms.yaml).
- **[R7]** [DNA checkpoint OOD adapter](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/models/bioposttrain_dna_ood.py), [ChatNT OOD adapter](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/models/chatnt_ood.py), [OOD prompt helper](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/models/ood_prompt.py).
- **[R8]** [Legacy task registry](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/tasks.py), [legacy Harbor collection](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/analysis/collect.py).
- **[R9]** [Sandbox image definition](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/containers/bio-sandbox.def), [Evo2 metadata exporter](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/evo2_meta.py).
- **[R11]** [Slurm serving/run/resume launcher](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/slurm/serve_and_run.sbatch).
- **[R10]** [Existing Harbor compatibility tests](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/tests/test_bm_harbor_compat.py), [reserved-index/pairwise utilities](https://github.com/Mabdel-03/6S978-Project/blob/7b156cb97f8872edd105cdc0253c1366ad9593b4/src/dnaharness/bm/pairwise.py).

### Harbor version references

- **[H1]** [Harbor v0.27.0 dependencies/version](https://github.com/harbor-framework/harbor/blob/v0.27.0/pyproject.toml).
- **[H2]** [Harbor v0.27.0 task/environment/verifier schema](https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/models/task/config.py).
- **[H3]** [Harbor v0.27.0 base environment and prebuilt-image upload](https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/environments/base.py).
- **[H4]** [Harbor v0.27.0 trial phases](https://github.com/harbor-framework/harbor/blob/v0.27.0/src/harbor/trial/trial.py).

### Provenance of this specification

Repository interfaces and source-file facts were inspected directly. Counts, sequence lengths, exact-edit consistency, duplicate grouping, and basic coverage checks were independently audited from the deposited files. Proposed estimators, controlled generators, task schemas, thresholds awaiting calibration, APIs, and implementation paths are design decisions for the coding agents to implement and validate. This document does not assert that the benchmark has already been built, that the proposed reanalysis has passed its scientific gates, or that any model has been evaluated on the new tasks.




