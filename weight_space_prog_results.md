# BioReason DNA conditioning: weight-space experiment results

**Completed November 13, 2026. Standalone summary for comparison with proposed reinforcement-learning experiments.**

## Main finding

Three direct weight-edit experiments were applied to a BioReason supervised fine-tuning (SFT) checkpoint and evaluated. **None improved both development-set minority-label accuracy and the intact-versus-shuffled DNA accuracy gap**, the two requirements for advancing an edit to final evaluation. One edit destroyed useful generation, one reduced both metrics, and one increased the DNA gap without increasing minority accuracy. No edited model advanced to held-out testing.

These are negative results for three specific interventions. They do not establish that weight-space programming cannot work, or that reinforcement learning (RL) will work. **No RL training or RL result is included in this study.**

## Model and connection to the proposed RL work

The starting checkpoint was **`mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft`**, revision **`0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f`**. It combines a Qwen language model with a learned linear projector that maps 1,920-dimensional Evo2 DNA representations into the language model's 2,048-dimensional embedding space. Evo2 was `evo2_1b_base`, using layer `blocks.20.mlp.l3`, and remained frozen throughout.

The collaborator's proposed RL approach starts from an SFT checkpoint and adds an RL stage whose reward encourages use of biological embeddings. The stated motivation is to avoid starting from an already RL-post-trained checkpoint and adding a second RL objective. This study used the SFT checkpoint named above and made analytical weight edits directly, without an additional neural training stage. For the intended comparison, the evaluation remains the same and the intervention changes from direct weight editing to RL. The exact checkpoint revision is included here so the starting model can be identified unambiguously.

The weight-space arm used no backpropagation, optimizer, neural training loop, or accuracy-scored search over random weight values. Each attempt started independently from the original weights. Linear classifiers were fitted only as diagnostics; their coefficients were never inserted into the model. No RL algorithm, reward implementation, or outcome was supplied for comparison, so this report is **not a head-to-head WSP-versus-RL result**.

## Data and what the tests measure

The dataset was **`wanglab/kegg`**, containing 1,449 disease-prediction queries and 37 disease labels. Its original train/test/validation sizes were 1,159/146/144. The model receives question text and representations of reference and variant DNA sequences.

The genome-dependent subset was reconstructed by keeping identical-question groups with multiple DNA pairs and multiple disease labels. All required counts matched: **165 queries, 14 question-text groups, 63 genomes, 12 labels, six genes, and 98 PRNP queries**. Its original train/test/validation counts were 126/19/20.

A seed-0 split kept all queries for a genome together and included every gene on both sides:

| Partition | Queries | Genomes | Minority-label queries | Original train/test/validation |
| --- | ---: | ---: | ---: | --- |
| Development (dev) | 96 | 37 | 22 | 71/13/12 |
| Held-out | 69 | 26 | 19 | 55/6/8 |

Here, **minority** means a disease label whose frequency is strictly below the maximum within its identical-question group, calculated from the full dataset grouping. Tied maximum labels are excluded from the minority category. This targets cases where choosing the common answer for a question is insufficient.

Five input conditions were evaluated for each dev model: intact DNA, three fixed shuffled-DNA conditions, and one evidence-conflict condition. Evo2 representations were cached using the upstream preprocessing; both DNA sequences were permuted for each shuffled condition. The original model and all edits reused that frozen cache.

The reported metrics are:

- **Intact accuracy:** disease-answer accuracy with the correct DNA representations.
- **Shuffled accuracy:** the mean accuracy across three shuffled-DNA conditions.
- **DNA gap:** intact accuracy minus mean shuffled accuracy, in percentage points (pp). A positive gap indicates better performance with the correct DNA under this intervention; a larger gap alone does not establish improved disease prediction.
- **Minority accuracy:** intact accuracy on the 22 dev minority queries.
- **Conflict DNA-following rate:** combine DNA from query A with question text from a differently labeled query B, and measure the fraction of answers matching A's disease label. This measures behavior under that specific counterfactual construction, rather than ordinary answer accuracy.

Answers were scored using the upstream answer-segment and longest-label substring rules over the 37 labels; unmapped answers counted as wrong. Decoding was greedy, with BF16 inference and a 2,048-output-token limit. The evaluation harness was frozen before any edited-model accuracy was observed.

## Baseline checks and the success rule

On all 1,449 queries, the original model scored **82.6777% intact** and **82.3096% mean shuffled**. Both passed the required replication tolerances of 82.3% and 81.4%, respectively, each within one absolute percentage point. The intact-minus-shuffled gap was **+0.3681 pp**, with a 95% genome-bootstrap interval of **[-1.19, +1.93] pp**. The conflict DNA-following rate was **1.93%**. This supports investigating weak DNA dependence, while leaving the small full-cohort gap statistically uncertain.

The predeclared selection rule required **both dev minority accuracy and the dev DNA gap to increase strictly relative to the matched original model**. A qualifying edit would then face an aggregate regression guard of 1,283 outside-subset queries, excluding all held-out genomes; a guard accuracy drop greater than one percentage point would reject it. After all attempts were closed and candidates frozen, final held-out and full-cohort evaluation would be performed once per qualifying model/condition. A full-cohort accuracy drop greater than one percentage point would be reported as failing the final gate.

**None passed the first dev selection rule.** Therefore no edited guard, held-out, or full-cohort evaluation was run. The guard and final regression gates are untested, not passed.

Batch context mattered: the original model scored 54/96 on dev rows decoded inside the full cohort, but 52/96 when dev was decoded alone. A separate dev-only original reference was therefore established before editing with exactly the candidate ordering and batching. An intact repeat reproduced all 96 input hashes, visible generations, and parsed labels. **All edit comparisons below use this matched 52/96 reference.** Greedy decoding does not guarantee numerical invariance across hardware or batch composition.

## The three actual weight-space experiments

All proposals, edit strengths, and random controls were fixed before observing any edited-model accuracy. The edited weights were loaded and used for inference; these were completed interventions, rather than proposals alone.

| Experiment | Direct intervention | Stored values changed |
| --- | --- | ---: |
| Centering | Subtract the equal-genome, token-weighted dev mean projected DNA vector from the projector bias; coefficient exactly one. | 2,048 |
| Gene-token ablation | Zero ten input-embedding rows used by the six gene names MET, NRAS, PRNP, PSAP, RET and VHL. Leave the untied output head and DNA projector unchanged. | 20,480 |
| DNA contrast amplification | Double the complete rank-37 span of dev variant-minus-reference projected means, preserving the shared centroid and leaving orthogonal components unchanged. Implement this by composing the original projector weights and bias with the fixed affine transformation. | 3,934,207 |

The respective edit sizes were approximately **0.0001006%, 0.0010061%, and 0.1932631%** of the actual 2,035,674,112 stored language-model-plus-projector values. The gene-name token pieces also occur elsewhere, so their ablation affects more than gene-name positions. Reference/variant differences can contain cropping or indel effects; the contrast span is not assumed to isolate pathogenic signal.

Each edit had one fixed seed-0 random control matched to the tensors, changed-value positions and per-tensor L2 norms. Projector controls used Gaussian directions; the gene-token control used random signs preserving update magnitudes. Stored-weight checks verified the applied changes. No edits were combined or revised after feedback.

## Dev results

All rows use the same 96 queries and 37 genomes. Minority accuracy has denominator 22. The random controls are comparisons, not additional analytical candidates.

| Model | Intact accuracy | Shuffled accuracy | DNA gap (pp) | Minority accuracy | Conflict follows DNA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, matched dev reference | 54.17% | 54.17% | +0.00 | 6/22 (27.27%) | 5.21% |
| Centering | 0.00% | 0.00% | +0.00 | 0/22 (0.00%) | 0.00% |
| Centering random control | 47.92% | 39.24% | +8.68 | 11/22 (50.00%) | 7.29% |
| Gene-token ablation | 31.25% | 38.54% | -7.29 | 3/22 (13.64%) | 5.21% |
| Gene-token random control | 51.04% | 59.72% | -8.68 | 1/22 (4.55%) | 7.29% |
| DNA contrast amplification | 50.00% | 46.53% | +3.47 | 6/22 (27.27%) | 7.29% |
| Contrast random control | 42.71% | 49.31% | -6.60 | 10/22 (45.45%) | 7.29% |

Centering produced 95 unmapped answers and all 96 generations reached the output-token limit. Gene-token ablation reduced minority accuracy and produced a negative DNA gap. Contrast amplification increased the gap by 3.47 points but left minority accuracy at 6/22, failing the requirement that both metrics rise.

The centering random control increased both primary metrics, despite reducing overall intact accuracy. It was not promoted: selecting that random perturbation after observing its accuracy would violate the restriction against accuracy-based random weight search. Its result also shows why a favorable dev result from one perturbation would need independent confirmation.

## Uncertainty, subgroup results and diagnostic evidence

The following 95% change intervals use paired genome-cluster bootstrap resampling, 5,000 draws, seed 0, against the matched original. All changes are in percentage points.

| Analytical edit | Intact accuracy change | Minority accuracy change | DNA-gap change |
| --- | ---: | ---: | ---: |
| Centering | [-65.93, -42.27] | [-42.86, -9.09] | [-10.79, +11.36] |
| Gene-token ablation | [-36.79, -8.70] | [-34.78, +9.52] | [-23.12, +8.00] |
| DNA contrast amplification | [-16.87, +7.29] | [-25.00, +20.00] | [-12.16, +18.93] |

The contrast edit's observed gap increase is inconclusive: its interval includes zero, as do its accuracy and minority changes. Query-level exact McNemar p-values for overall accuracy were approximately 4.44e-16, 0.000680 and 0.636 for the three edits. Queries share genomes, violating the independent-pair assumption of that test; the clustered intervals are therefore essential context. These are dev selection results, not held-out confirmations.

Subgroup intact accuracies further show that the contrast edit's effects were uneven:

| Dev stratum | Queries | Original | Centering | Gene ablation | Contrast amplification |
| --- | ---: | ---: | ---: | ---: | ---: |
| PRNP | 56 | 60.71% | 0.00% | 28.57% | 64.29% |
| Non-PRNP | 40 | 45.00% | 0.00% | 35.00% | 30.00% |
| Dataset original-train | 71 | 57.75% | 0.00% | 28.17% | 49.30% |
| Dataset original-test/validation | 25 | 44.00% | 0.00% | 40.00% | 52.00% |

Diagnostic linear probes could predict dev labels from the original projected DNA representations at **71.88% accuracy**, and from the final prompt residual state at **80.21%**, compared with **54.17% generated-answer accuracy**. They used standardized logistic regression, fixed C=0.1, and five genome-grouped folds. These label-fitted diagnostics suggest accessible predictive information, but do not prove that generation uses it causally. Even centering retained a 71.88% final-residual probe score while generating no correct answers.

A separate text-only majority predictor reproduced the paper-style ten-seed grouped-cross-validation reference at **70.85% on the 165-query subset**. The seed-0 version scored 69.79% on dev and 0% dev minority accuracy, with zero DNA gap by construction. A separate upstream-style raw Evo2 variant probe scored 72.12% on the subset, with interval [62.30%, 79.60%]; this contains the reported 73.6% reference but is not an exact numerical replication. Probe coefficients were never used as weight edits.

## Interpretation for the RL comparison

The shared experimental question is whether an intervention makes predictions more usefully dependent on biological embeddings while preserving answer quality. Starting from an SFT checkpoint and adding an embedding-oriented RL objective is a different intervention from the three analytical edits tested here. **These weight-edit results provide a baseline and negative intervention results; they provide no measured estimate of the proposed RL method's effectiveness.**

Several qualifications matter when interpreting either arm. A larger DNA gap can come from worsening shuffled performance, so intact accuracy and minority accuracy remain necessary context. Decodable label information is not proof of causal use. Minority accuracy alone is also insufficient: a globally minority label can become common in a cross-validation training fold. The 69-query held-out partition is small and is held out from this editing study, not necessarily from the checkpoint's training history: **55 of its queries have the dataset's original-train tag**. Most queries in the full 1,449-query cohort also carry original-train tags. These populations must not be presented as fresh model-training test sets.

The supported conclusion is that **none of the three tested analytical weight edits met the predeclared dev success rule**. The results do not support a successful repair, a held-out improvement, or a full-dataset regression guarantee for any edit. They also do not rule out a successful RL intervention from the same SFT starting point.

## AI use disclosure

**OpenAI Codex was used as the weight-space programmer and experimental assistant, with substantive involvement beyond writing assistance.** The agent inspected public source code, model weights and development-set diagnostics; selected and specified checkpoint-specific applications of centering, gene-token ablation and DNA contrast amplification under the supplied WSP protocol; implemented the weight edits and matched random controls; wrote and debugged data-processing, inference, evaluation and analysis scripts; operated the remote GPU experiments; and generated the result tables, statistical analyses and this written summary.

The task supplied the WSP framework and evaluation protocol, while leaving the exact edits to be chosen after examining the model. Codex's experiment-specific choices included the tensors to modify, the development statistics used to calculate the changes, and the fixed edit strengths. This describes selecting concrete tests within that framework; no methodological novelty is claimed for the underlying operations. The three exact edit recipes were not prescribed in the original task.

Human input established the research question, experimental constraints and spending limits, clarified and approved the development/guard/final-evaluation policy, provided computing access, and approved resource cleanup. This disclosure does not claim independent human replication or a line-by-line human audit of the generated code and interpretations. The exact underlying Codex model snapshot was not recorded in the saved experiment manifests.

The Codex agent was separate from the BioReason and Evo2 models being studied. Reported disease predictions came from actual BioReason inference, and correctness was computed against the dataset labels using the frozen scorer. The agent's prose was not used as ground truth. Diagnostic linear probes fitted dataset labels, but their coefficients were not written into the edited neural weights. The three interventions used direct analytical weight changes without neural training or RL.

Checks included recorded proposals and delta hashes, applied-weight verification, a frozen evaluation harness, an exactly repeated matched dev reference, pass-budget logs, genome-cluster uncertainty estimates, and 25 passing local tests. These checks document the experiment and constrain some implementation errors; they do not establish that every AI-generated decision or interpretation is correct. The results remain limited to the tested interventions and evaluation populations described above.

### Public background references

- [When Do Biological Reasoning Models Use Their Biological Inputs?](https://arxiv.org/html/2610.00898v1)
- [Bio-Mirage evaluation code](https://github.com/mims-harvard/bio-mirage)
- [Bio-Posttrain code](https://github.com/mims-harvard/bio-posttrain)
- [Starting SFT checkpoint](https://huggingface.co/mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft/tree/0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f)

All essential methods, results and limitations are included above; this summary requires no companion files.
