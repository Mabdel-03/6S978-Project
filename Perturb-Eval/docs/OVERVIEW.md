# Perturb-Eval: what it is and how it works

Perturb-Eval v0.1.0 is a benchmark for **language-based biological models**. It covers general chat LLMs, single-cell
language models and composite systems. It asks three questions about them:

- **H1, prediction.** Does the model predict experimentally measured single-cell perturbation outcomes better than
  strong non-LLM baselines?
- **H2, use of biological inputs.** Do its predictions depend on the inputs it is given in the right way: the
  baseline transcriptome, the measured support experiments and the evidence?
- **H3, mechanism.** Does success on mechanism and composition tasks go together with transfer to new experimental
  settings? v0.1 registers H3 as *not tested*. Mechanism scores are reported descriptively only.

The result is a **diagnostic scorecard**, not one number. It separates:

- accurate predictions driven by gene or dataset priors;
- correct use of supplied evidence;
- transfer to new targets, contexts or studies;
- reasoning over stipulated synthetic rules.

A fluent explanation is never counted as evidence that the explanation caused the prediction.

Companion documents:

| Document | Contents |
|---|---|
| [TASKS.md](TASKS.md) | Every task family, with real input/output examples |
| [DATA.md](DATA.md) | Where the data comes from and how raw counts become labels |
| [COMPOSITIONALITY.md](COMPOSITIONALITY.md) | Why held-out *compositions* stay informative for models that have seen the atomic data |
| [task_cards/](task_cards/), [dataset_cards/](dataset_cards/), [adapter_cards/](adapter_cards/) | Implementation-level detail per family, source and model |
| [decisions/](decisions/), [GATES.md](GATES.md) | Decision records (DR-xxx), incidents and the gate log |
| [audits/AUDIT-2026-12-09.md](audits/AUDIT-2026-12-09.md) | Read-only audit of the v0.1.0 build: open findings and recommended fixes |
| [`Perturb-Eval_spec.md`](../Perturb-Eval_spec.md) | The full specification |

---

## 1. Vocabulary

| Term | Meaning |
|---|---|
| **Source** (D01–D11) | One published dataset, for example Replogle 2022 (D02). See [DATA.md](DATA.md). |
| **Context** | The cell line plus state: day, treatment or stressor, plate group. For example `cell_line=RPE1\|day=7\|screen=essential`. |
| **Intervention / arm** | What was done to the cells: CRISPRi (knockdown), CRISPRa (activation) or a compound at a dose. A *combination* arm has two or more targets. |
| **Condition** | Context × intervention × dose × time: one measured treated population. |
| **Matched control** | The untreated reference population for a condition. It is the non-targeting-guide cells of the same screen, or, in sci-Plex3, the vehicle cells on the same plates. |
| **Episode** | One model call: one public JSON packet with one or more queries about one condition, or a linked panel of conditions. It becomes one Harbor task. |
| **Query** | One scored question inside an episode, such as "direction of gene X under intervention i1". |
| **Readout** | What a query is about: a gene, a gene program, a gene set or a synthetic node. |
| **View / variant** | A different rendering of the same episode. A view changes the inputs (for example `metadata_only` vs `baseline_profile`). A variant changes the support regime (for example `components_hidden` vs `single_support`). Views are paired and are never new experiments. |
| **Split profile** (G00–G10, GS, MECH-S/P) | A rule that decides which outcomes are train, dev or test. Each profile holds out something different: a target, a context, a study, a dose and so on. See §5. |
| **Eligible / unresolved** | A query is *eligible* when its measured label is determinate. When the uncertainty interval straddles the equivalence margin, the label is `unresolved`. The query is then kept and reported but excluded from the score. |
| **Support** | Measured TRAIN outcomes supplied inside the prompt, such as the two single perturbations when the combination is asked. |

## 2. Families at a glance

There are four tracks. **Prediction** asks about withheld measured outcomes. **Interpretation** interprets a
*supplied* observed response. **Mechanism** asks for causal commitments plus withheld diagnostic arms.
**Synthetic** asks for exact answers under stipulated rules.

| ID | Track | One-line question | Status |
|---|---|---|---|
| P01 | prediction | Legacy PerturbQA: is gene G differentially expressed after knockdown of P? | built |
| P02 | prediction | Legacy PerturbQA: given that G is DE, does it go up or down? | built |
| P03 | prediction | Up / down / equivalent mean for 24 query genes under one intervention | built |
| P04 | prediction | The whole response vector, and a signed ranking of affected genes | built |
| P05 | prediction | Up / down / equivalent for gene-program activity | built |
| P06 | prediction | The same intervention in two cell contexts: each response and their contrast | built |
| P07 | prediction | The response to a double CRISPRa combination | built |
| P08 | prediction | Statistical interaction: the double versus the sum of its singles | built |
| P09 | prediction | Held-out doses of a compound, and the dose-trajectory shape | built (test only) |
| P10 | prediction | Cross-modality transfer (genetic → chemical) | conditional, not built |
| P11 | prediction | Time course | planned (no repeated-time source) |
| I01 | interpretation | Legacy PerturbQA: summarize an annotated gene cluster | built |
| I02 | interpretation | Which molecular machine was knocked down, from its measured signature? | built |
| M01 | mechanism | UPR sensors: predict pairs and the triple from singles, and state causal claims | built |
| M02 | mechanism | Choose the experiment that discriminates two mechanisms, then predict it | built |
| M03 | mechanism | Empirical rescue / pathway order | blocked (no verified rescue design) |
| M04 | mechanism | PertReasonQA reference replication | built |
| S01 | synthetic | Effects in a stipulated linear causal DAG | built |
| S02 | synthetic | Settled states of a stipulated Boolean circuit | built |
| S03 | synthetic | Identifiability and choosing a discriminating experiment | built |

Built sizes (v0.1.0): about 563,000 episodes in total. P05 (254k) and P03 (88k) dominate. Per-family counts and
examples are in [TASKS.md](TASKS.md).

## 3. How an item is made and scored, end to end

```mermaid
flowchart TD
    A["Raw source files<br/>(checksummed, locked)"] --> B["Canonical count stores<br/>HGNC-mapped, QC'd arms"]
    B --> C["Outcomes: Δ and s.e. per<br/>condition × gene vs matched control"]
    C --> D["Private labels<br/>bootstrap max-t intervals → up/down/equivalent/unresolved"]
    B --> E["Split profiles<br/>(metadata + lineage only)"]
    E --> F["Outcome-blind query panels"]
    F --> G["PUBLIC episode JSON<br/>(built with private reads forbidden)"]
    D --> H["PRIVATE gold JSON"]
    E --> H
    G --> I["Harbor task<br/>(agent sees episode only)"]
    I --> J["Model adapter → submission.json"]
    H --> K["Separate verifier<br/>(locked scorer)"]
    J --> K
    K --> L["reward.json + per-query metrics"]
    L --> M["Host analysis: balanced accuracy, AUROC,<br/>cluster bootstrap, Holm, headline rules"]
```

1. **Acquire and lock.** Every source file is pinned by URL and revision, with byte size and SHA-256, plus the
   publisher's MD5 where one exists (`locks/sources.lock.json`). A mismatch stops the build.
2. **Canonical stores.** Raw counts become compressed sparse row stores. Integrality is proven, genes are mapped to
   HGNC IDs through a locked HGNC table, and guides are resolved to constructs. Arms with fewer than 50 cells fail QC.
3. **Outcomes.** Each condition gets, for every gene, Δ = mean log1p(TP10k) of the treated cells minus the same mean
   over the matched control cells, together with its bootstrap standard error. The arithmetic is exact and BLAS-free,
   so outcomes are byte-identical across CPU families (DR-017).
4. **Labels** (private). Each label comes from a 95% *simultaneous* interval [L, U]: 2,000 joint cell-bootstrap
   draws, with a max-t critical value across the episode's query panel.
   - `up` if L > ε;
   - `down` if U < −ε;
   - `equivalent_mean` if [L, U] ⊆ [−ε, ε];
   - otherwise `unresolved`.

   The primary ε is 0.10. Sensitivity labels are kept privately at 0.05 and 0.20.
5. **Splits.** Each profile assigns train, dev and test from unit metadata and lineage only, never from outcomes.
6. **Panels.** Query genes are chosen without looking at the outcome. There are three pools: genes that respond often
   in *training* arms, knowledge neighbours of the target (shared Reactome leaf pathway or HGNC gene group), and
   control-expression strata. The target itself is never queried.
7. **Public / private split.** Public builders run under `forbid_private_reads` and cannot open label or outcome
   files. Profile, partition and labels live only in the private `index/meta.jsonl` and `gold.jsonl`.
8. **Harbor.** Each episode becomes one Harbor task. The agent container sees the episode and the public assets its
   handles name. The verifier runs separately, holds the gold and refuses to score on any hash mismatch.
9. **Scoring.** The locked scorer (`pe-scorer-1.2.0`) scores each eligible query. The episode reward is the mean
   correctness over its eligible queries.
10. **Analysis.** Host-side aggregation joins verifier rows with the full submitted probabilities and computes the
    pre-registered primary metrics. Information regimes (the variants of M04 and P06–P09) and different kinds of
    question are tabulated separately, and failed answers count as wrong (DR-056). The final report has one table per
    cohort and split profile, and shows tied answers as `<tied>` instead of the first class (DR-057). Uncertainty is
    group-aware: a paired cluster bootstrap, where the cluster is the target or the combination.

## 4. What the model sees, and what it never sees

A **public episode** contains:

- the context;
- the interventions, as HGNC IDs with symbols, or a compound name and dose;
- handles to public assets: the matched-control pseudobulk, program definitions and TRAIN support observations;
- evidence items: the gene-symbol table, pathway membership, stipulated rules or a measured signature;
- the queries, each with its classes and margin;
- an output contract.

Chat models receive a deterministic text rendering of the episode (`models/prompting.py`). Single-cell models
receive their native input (DR-016, DR-020, adapter cards).

The model **never** sees:

- labels or intervals;
- the split profile or partition;
- held-out outcomes of the episode's own profile;
- in identity-hidden views, the identity of a hidden target. The builder hard-stops if the target's HGNC ID or symbol
  leaks into such a view. This guarantee holds for the rendered prompt only. In the released JSON, the hidden views
  share a `parent_episode_id` with the named views, so the target can be recovered by joining episodes (audit
  finding A1).

Further protections:

- Support observations are exported only through a policy check: a non-TRAIN arm raises an error. Every export is
  re-audited on disk.
- A test checks that shuffling private labels leaves every public byte unchanged.
- Test-partition predictions were refused until the final freeze (`perturb-eval run freeze`, DR-044 / DR-054).

One cross-profile caveat is documented and handled per episode. An arm that is TRAIN, and therefore publishable as
support, in one profile can be held out in another profile. Each episode is therefore isolated: a system with
retrieval must not carry information across episodes (T-L08).

The scale of this caveat is large for some profiles. The 2026-12-09 audit counted held-out arms whose full response
is a public support asset of another profile:

| Profile | Held-out arms with a public response elsewhere |
|---|---|
| G08e | 591 / 591 |
| G08i | 1,190 / 1,201 |
| G09c | 2,384 / 2,395 |
| G04 | 1,087 / 12,154 |

Isolation holds for chat runs, where the prompt contains only the episode's own assets. A system that can read the
whole release, or that was trained on it, should not have G08 and G09c reported as out-of-distribution.

## 5. Generalization profiles

| Profile | Held out | Interpretation |
|---|---|---|
| G00 legacy | The original PerturbQA split | Historical comparability only |
| G01 pair | One intervention × context outcome (grouped hash, 70/15/15) | A new pairing of familiar factors |
| G02 target | Every outcome containing a target, across contexts and combinations | An experimentally unseen target |
| G03 family | HGNC leaf gene groups (≤ 50 members); compounds are held out one by one, not by mechanism group (audit A4) | Transfer beyond close relatives |
| G04 context | All K562 treated outcomes, across every source; K562 controls are allowed | A new cell context (control-conditioned) |
| G05 target × context | G02 and G04 crossed | Joint extrapolation |
| G06 combination | Norman doubles and singles, with component exposure stratified | Compositional generalization |
| G07 study | Nadig (HepG2/Jurkat) versus Replogle | Study + context shift (confounded, disclosed) |
| G08i / G08e | sci-Plex3 doses 100 and 1,000 nM / 10,000 nM | Dose interpolation / extrapolation |
| G09a / G09c | All CRISPRa outcomes / all chemical outcomes | Modality transfer |
| GS | Held-out synthetic topologies and compositions | Exact rule composition |
| MECH-S / MECH-P | Adamson: singles public, pairs + triple hidden / pairs public, singles + triple hidden | Mechanism tasks |
| G10 prospective | (not available) | — |

Profiles are leave-group-out, so almost every measured condition is test in *some* profile. Only 780 conditions are
never test anywhere: 763 RPE1 knockdowns and 17 sci-Plex3 arms. Results are always read per profile, never pooled.

## 6. Evidence and execution regimes

| Evidence regime | The model gets |
|---|---|
| `closed` | Its own parameters, the baseline inputs, the intervention and ordinary metadata |
| `knowledge` | The above plus a fixed, outcome-blind knowledge packet (M04 `reference_path_conditioned`) |
| `support` | The above plus enumerated TRAIN measurements (P06 `source_supported`, P07/P08 `single_support`, P09 `dose_support`, M01) |

Execution regimes: `frozen_native` (released weights, native interface); `frozen_calibrated` (a train-only output
calibrator, as for CellGemma and C2S); `adapted` (train-only fine-tunes, such as the adapted C2S systems);
`composite_system` (CellGemma's predicted profile handed to Qwen3-8B as a tool block, with shuffled-tool and
withheld-tool ablations).

## 7. Scoring

**Per query, in the verifier** (`scoring/episode_scorer.py`):

- **Closed-class kinds** (`binary_de`, `binary_direction`, `direction3`, `class_choice`, `dose_shape`,
  `synthetic_choice`). The answer is the stated label, or the argmax of the probabilities; a tie goes to the first
  declared class (DR-049). Correct = 1, otherwise 0. Accepted alternatives also count as correct (M02, S03 q4).
- **`synthetic_value`.** Correct if the answer is within 1e-6 of the exact value.
- **P04 vector queries.** q01 = max(0, Pearson) between the predicted and gold Δ over the gold top-50 genes; an
  unlisted gene counts as a predicted 0. q02 = normalized signed precision@50. MAE, RMSE, Spearman and other gene
  sets are reported alongside.
- **Free text** (I01 summaries, I02 q02, M01 claims). These are never scored by keyword matching as an objective.
  - I01 keeps PerturbQA's ROUGE-1 recall only as a *compatibility diagnostic*.
  - Claims and hypotheses go through deterministic prechecks, then two LLM judges: Claude Fable 5.2 primary and
    Claude Opus 5.5 second, with Fable at higher effort as adjudicator (DR-001, DR-050–052).
- **Failures.** A missing answer, wrong kind or scale, probabilities over the wrong keys, a label that contradicts the
  probabilities, or an abstention scores 0 *and stays in the denominator*. Unparseable output, a length limit or a
  missing submission gives reward 0 with `valid_submission = 0`. An infrastructure failure produces no reward at all.

**Episode reward** = the mean over eligible queries. An episode with no eligible query is `protocol_only` and does
not enter the objective denominator.

**Host analysis, which is what results are reported on.** Per-episode accuracy is *not* the headline.

- **The labels are imbalanced.** Among eligible test labels, `equivalent_mean` is 94% in P03 and 79% in P07. In P08,
  95% of the double-versus-additive labels are `equivalent_mean`. A constant "no change" answer therefore scores high
  accuracy.
- **Primary metrics** are balanced accuracy (P03, P07), Pearson gain over mean-shift (P04) and paired view
  differences (H2). There are eight pre-registered comparisons (`configs/runs/core_primary_comparisons.yaml`).
  - Each system is compared with B*, the best non-LLM baseline on dev for that family × profile.
  - The test is a paired cluster bootstrap with B = 2,000, with Holm correction across the eight comparisons.
- **A cell is headline-eligible** only if every class has at least 30 Kish-effective train/dev clusters (DR-053). The
  share of each class is published as a descriptor.
- **Legacy P01/P02** use within-readout-gene AUROC, because a gene prior alone reaches 0.94 accuracy on P01.

## 8. Baselines

All baselines are fitted on TRAIN only, per profile × context, with a fit manifest
(`baselines/models.py`, `baselines/legacy.py`):

| Baseline | What it encodes |
|---|---|
| `no_change` | Predicts Δ = 0 everywhere |
| `gene_prior` | How the readout gene usually responds, regardless of intervention |
| `mean_shift` | The average training response in the context |
| `knn` | Responses of the k most similar training targets, by Reactome / HGNC knowledge similarity |
| `ridge` | A linear map from knowledge features |
| `additive` | Δ_A + Δ_B from TRAIN singles (combinations) |
| `control_expression` | A perturbation-blind function of control expression |
| `legacy_base_rate`, `perturbqa_within_gene_prior`, `legacy_knn` | The same ideas for P01/P02 |

The baselines are strong. On P03 dev under G02 (unseen target), the better of ridge and kNN reaches balanced accuracy
0.66–0.88 and within-gene AUROC 0.84–0.91 across the five CRISPRi contexts. The gene prior alone reaches 0.40–0.79
balanced accuracy. A model has to beat these to
support H1.

## 9. Systems evaluated

| Class | Systems |
|---|---|
| General chat LLMs | Qwen3-1.7B and Qwen3-8B (thinking / non-thinking), Mistral-7B-Instruct-v0.2, Gemma-4-E4B-it |
| Single-cell LMs | CellGemma-E4B; Cell2Sentence (C2S-Pythia-410M, C2S-Scale-Gemma-2 2B / 27B, plus train-only adapted C2S variants); CellWhisperer v1 (four scoring variants) |
| Parents / base LMs | Pythia-410M; Gemma-2-2B / 27B (gated, unresolved revision) |
| Composite | CellGemma + Qwen3-8B (with tool-shuffled and tool-withheld ablations) |
| Judges (not scored) | Claude Fable 5.2 (primary, adjudicator), Claude Opus 5.5 (second) |

Each system declares, per family, whether it is supported, exploratory or `unsupported_interface`
(`configs/tasks.yaml` capabilities). An unsupported family is a coverage gap. It is never scored as zero.

## 10. Exposure: what each model may already have seen

Two independent audits are recorded and carried into every result:

- **Benchmark-construction exposure.** Episodes whose conditions were consulted in earlier pilots or prompt
  iteration are `development_exposed`, at a level: `condition_exact` > `target_exact` > `target_blanket` >
  `source_aggregate`. They are excluded from the primary cohort and reported as a stratum.
- **Checkpoint exposure.** For each model × source pair: `exposure_confirmed`, `exposure_possible` or
  `audited_no_known_overlap` (`configs/exposure/checkpoints.yaml`). For example, CellGemma is confirmed trained on
  Replogle (D02), Nadig (D03), Norman (D04), sci-Plex3 (D06), Parse and Tahoe. Newly splitting a source the
  checkpoint already saw does not remove that exposure.

[COMPOSITIONALITY.md](COMPOSITIONALITY.md) explains what the benchmark can and cannot conclude for exposed models.

## 11. Status (2026-12-12)

- **Gates passed:** G0–G8 and GX-b (`docs/GATES.md`).
- **Built and released:**
  - the 17 families above;
  - releases `v0.1.0-legacy-r2` (P01, P02, I01), `v0.1.0-reference-r2` (M04), `v0.1.0-core-a-r2` to
    `-core-d-r2` and `v0.1.0-dgn-r2` (rebuilt after the label fixes of DR-055);
  - a unit suite, which passes (632 passed, 1 skipped on 2026-12-12).
- **The dev pilot (G6)** covered 24 systems × 17 families.
- **G9, the frozen final test grid** with cohorts, the B* freeze and GPU staging (DR-054), is running and is not
  yet a pass. Predictions are complete for 17 of 20 systems; the CellGemma + Qwen3-8B composites remain. Nothing has
  been scored on the test partition.
- **The extended sources** D08, D09 and D11 have stores and labels but are not in any release. D10 is
  `blocked_license`.

## 12. Running it

```bash
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval        # PERTURB_EVAL_ROOT
$PE/envs/pe-orch/bin/perturb-eval doctor
$PE/envs/pe-orch/bin/python -m pytest Perturb-Eval/tests -q
# build: sbatch slurm/pe_tasks.sbatch family P03 ; release: perturb-eval tasks build --release NAME --family F ...
# render Harbor tasks: perturb-eval harbor render --release NAME --backend singularity --family F --partition dev
```

The task cards list the exact build commands for each family. GPU and Slurm conventions are in the `slurm/` scripts
and the adapter cards.
