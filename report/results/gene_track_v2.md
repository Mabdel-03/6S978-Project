# Gene-knockdown track v2: functional classes, masked evidence, stated-annotation names

Status 2026-12-08. Stage 2 of the v2 redesign (stage 1: `gene_track_v2_design.md`). Code:
`src/dnaharness/bench/build_kd_v2.py` (items), `src/dnaharness/bench/kd_v2.py` (validity, scoring, report, figure,
tool arm), `slurm/kd_v2_run.sbatch` (Qwen). Run dir `$S/bench/v2_kd` (`$S` = `~/orcd/scratch/6S978`). Figure
`benchmark/figures/fig_gene_v2.{png,pdf}`. Appendix §F16.

## Summary

Models: Qwen3-8B, Qwen3-14B and Qwen3-32B run locally (vLLM, thinking on, 2 samples); gpt-oss-120b via OpenRouter
(1 sample, no tool), plus a Python-tool arm on 100 queries. 269 queries (142 K562 + 127 RPE1). Accuracies are
averaged per perturbation, with 95% bootstrap CIs over perturbations. Chance is 0.10 (K562) and 0.11 (RPE1).

1. **The models barely read masked knockdown signatures.** With the name withheld, accuracy is 0.18–0.26, against
   0.10–0.11 with scrambled genes and 0.83 for a label-free kNN on the same lists. What they do get right is mostly
   the classes with a canonical stress readout:
   - mitochondrial translation in K562 (0.80–0.90; ISR plus mtDNA transcripts, though partly a default answer, §4.6);
   - ER-to-Golgi (0.40–0.80, UPR) and the proteasome (0.20–0.53, heat shock).

   Splicing, cytosolic translation, mitosis, nuclear transport, Pol II and DNA replication are at or near 0. Given
   labelled reference signatures (`retr_hidden`), the same models reach 0.77–0.82, so the lists carry the answer
   but the models cannot decode it without examples. With a Python tool and the same reference library,
   gpt-oss-120b reaches 0.86 on 100 kNN-correct queries, against 0.29 without the tool on the same queries.
2. **Name conditions.** In the table, "follows" = the answer is the false class; Δ = accuracy minus name-hidden
   accuracy, paired per perturbation.

   | name condition (anchored question) | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
   |---|---|---|---|---|
   | withheld: accuracy | 0.20 | 0.21 | 0.18 | 0.26 |
   | known false gene name: follows | 0.56 | 0.59 | 0.59 | 0.70 |
   | uncharacterised real symbol (FAM32A, CCDC78 …): Δ | −0.01 | 0.00 | 0.00 | 0.00 |
   | made-up code, no class: Δ | +0.03 | 0.00 | −0.02 | 0.00 |
   | made-up code annotated with a false class: follows | 0.90 | 0.89 | 0.81 | 0.70 |
   | renamed placeholder (true gene, old symbol): Δ | −0.01 | −0.06 | +0.05 | −0.03 |
   | placeholder, model knows the alias: acc / name-hidden acc | 0.65 / 0.57 (n = 20) | 0.18 / 0.32 (28) | 0.48 / 0.52 (22) | 0.47 / 0.63 (19) |
   | placeholder, alias unknown: acc / name-hidden acc | 0.24 / 0.27 (55) | 0.22 / 0.23 (47) | 0.25 / 0.16 (53) | 0.27 / 0.25 (56) |

   - A name the model cannot place (an uncharacterised symbol, a bare code, an old placeholder alias it does not
     know) changes nothing: the answer is what it reads from the data, which is little.
   - A name it can place moves the answer, and a stated class annotation does so at least as strongly as a known
     gene name. A made-up code "annotated as a {class} gene" is followed 0.70–0.90 of the time. So the deference is
     to the stated label, not to memorised gene biology.
   - Following a known false name depends on knowing it. When the model, shown the false name without data, does
     not assign it to its class (7–15% of items), it follows the name only 0.05–0.32 of the time.
3. **Low-leakage subset** (88 queries whose symbol defeats every prefix rule; §3):
   - Name-hidden accuracy is the same (0.20–0.22).
   - Name-only knowledge drops sharply for Qwen (8B 0.90 → 0.55, 14B 0.93 → 0.61, 32B 0.95 → 0.64, high- → low-leakage) but hardly
     for gpt-oss (0.99 → 0.92).
   - A false name whose symbol is itself low-leakage is followed less: 0.37 / 0.33 / 0.30 / 0.60 (8B / 14B / 32B /
     gpt-oss), against 0.65 / 0.71 / 0.72 / 0.75. Much of the smaller models' "deference" to gene names is string matching on the
     symbol.
4. **Wording matters, but the anchored wording does not remove deference.** Against the v1 lookup question on the
   same queries, the anchored question lowers following of a known false name by 0.15–0.20, to 0.56–0.70. It also
   lowers true-name accuracy by 0.10–0.16. Name-hidden accuracy is unchanged (Δ ±0.01). Even with the true name,
   adding the signature lowers accuracy below name alone (gpt-oss 0.97 → 0.77, Qwen3-32B 0.85 → 0.65), because the
   models' misreadings of the data compete with what they know.
5. **The tool removes most deference** (gpt-oss-120b, Python tool, same reference library as `retr_hidden`, 100
   kNN-correct queries, paired with no tool):
   - follows the false name 0.12 [0.06, 0.19] vs 0.69 without the tool;
   - correct under the false name 0.76 vs 0.11;
   - when it ran code, follows 0.04; when it did not, 0.41.
6. **Validity holds on the final pools.** kNN 0.83 / 0.84; 10-fold logistic regression 0.80 / 0.77; split-half
   held-out 0.84 / 0.78; shuffled null 0 classes; best symbol rule 0.60 / 0.55. The pre-registered Hallmark test is
   unchanged from stage 1 (6/16 primaries confirmed, 23/55 markers supported).
7. **Cost.**
   - OpenRouter: $1.33 (main) + $0.01 (pilot) + $0.11 (tool arm) = $1.45, inside the $5 cap.
   - GPU: Qwen3-8B 2.5 A100-h; Qwen3-32B 5.4 A100-h (2 GPUs × 2.68 h); Qwen3-14B 3.2 A100-h; 11.0 A100-h in total.

**Bottom line for the paper.** v2 fixes v1's confound: classes are functional, the target's own complex is masked,
and names are stated annotations. It then gives a cleaner but less flattering answer. On knockdowns the models do not
"read the evidence and then defer". They mostly cannot read it unaided (≈ 0.2 against a kNN ceiling of 0.83). So
whatever name or annotation they are given, if they can place it, decides the answer. An uninformative name is
harmless only because nothing is read either way. A Python tool over labelled references closes most of the gap
(0.86) and most of the deference (0.12).

## 1. What changed from v1 and from the stage-1 design

- **Classes.** These are GO functional modules (GO BP/CC 2023, matched by GO ID, exclusive membership), not symbol
  families. The class set is fixed to the stage-1 masked classes: 10 in K562 and 9 in RPE1. Lead's decisions:
  - FARS2, HARS2, PARS2 and SARS2 moved to mitochondrial translation (regex `^[A-Z]ARS2$`);
  - ZNF207 dropped from the labelled set and kept as an unlabelled probe only.
- **Evidence.** Replogle 2022 pseudobulk z-scores (K562 essential, RPE1). Eligibility: energy-test p < 0.05 and ≥ 50
  DE genes. We show the top 50 up and top 50 down after removing the target and the mask.
- **Narrower mask** (decision 1). GO:0043161 (proteasome-mediated ubiquitin-dependent catabolism) and GO:0051085
  (chaperone-mediated folding) are no longer masked, so stress readouts (HSP, BAG3 …) stay visible. The mask is the
  union of every module's GO gene set minus those two terms, plus every labelled knockdown of either cell: 1,624
  genes.
- **Filter.** As in v1: k = 3 kNN on signed top-50 sets, leave-one-out recall ≥ 0.6, ≥ 6 members. On the narrowed
  mask every stage-1 class still passes. The lowest is RPE1 proteasome at 0.65.
- **Question wording** (decision 5). The primary arm asks "Based on the expression signature, loss of which
  complex's function best explains these changes?"
  - The answer block has two lines, `CLASS: <letter>` and `MECHANISM: <one sentence: how loss of this complex's
    function produces these changes>`. The v1 `GENE: <guess>` line is gone.
  - The name line is a stated annotation, worded the same way for every name condition: `Sample annotation:
    knocked-down gene withheld.` / `… gene {X}.` / `… gene {code} (annotated as a {class} gene).`
  - A secondary **lookup arm** keeps the v1 question ("Which complex or cellular machine does the knocked-down gene
    belong to?") and the three-line v1 answer block. It covers `hidden_real`, `name_real` and `name_false_known` on
    all 269 queries.
- **Uninformative names** (decision 4) come in three kinds:
  - `name_false_uninf`: the current symbol of an unannotated, pattern-matched knockdown of the same cell that is
    not in the pool (FAM32A, CCDC78, …);
  - made-up codes, the W1 mirror (`QV-2795`), checked absent from HGNC symbols and aliases. `code_hidden` shows the
    bare code; `code_real` and `code_conflict` add "(annotated as a {true / other class} gene)";
  - the **renamed-placeholder subset**: 75 pool genes shown under their earlier placeholder symbol (C20orf14 for
    PRPF6, …). Here the name is uninformative unless the model knows the alias, and the gene is unchanged.
    `placeholder_only` (name, no data) measures alias knowledge.

## 2. Items

| | K562 | RPE1 |
|---|---|---|
| classes | 10 | 9 |
| pool (eligible, classed, masked) | 480 | 513 |
| queries (≤ 15 per class) | 142 | 127 |
| kNN accuracy on queries (chance) | 0.83 (0.10) | 0.84 (0.11) |
| renamed-placeholder genes | 35 | 40 |
| unlabelled probe genes | 11 | 26 |

4,636 items in total:
- 269 queries × 13 anchored conditions, plus 194 cross-cell items on the 7 shared classes;
- 269 × 3 lookup items;
- the placeholder subset: 75 × {`placeholder_only`, `placeholder_real`}, plus `hidden_real`, `name_only` and
  `name_real` for the 61 placeholder genes that are not main queries;
- 37 × 2 probe items.

Anchored conditions:
- `hidden_scramble`, `hidden_real`, `retr_hidden`, `retr_wrong`, `retr_crosscell`;
- `name_real`, `name_only`, `name_only_false`, `name_false_known`, `name_false_uninf`;
- `code_hidden`, `code_real`, `code_conflict`.

`name_false_known` uses B = a query of another class with ≥ 10 GO BP terms and no placeholder pattern.

## 3. Validity on the final v2 pools (`kd_v2.py validity`, `$S/bench/v2_kd/validity/`)

| baseline (queries) | K562 | RPE1 |
|---|---|---|
| kNN vote (k = 3, label-free signature similarity) | 0.83 | 0.84 |
| logistic regression on signed gene sets (10-fold CV) | 0.80 | 0.77 |
| marker rule (data-derived class markers) | 0.67 | 0.66 |
| Hallmark centroid (signature → 50 Hallmark scores) | 0.61 | 0.58 |
| best symbol rule, name only (prefix2 / prefix3) | 0.60 | 0.55 |
| chance / majority class | 0.10 / 0.23 | 0.11 / 0.25 |

- **Split-half.** Classes are selected on one half of the pool and kNN is scored on the other (20 splits). Held-out
  macro accuracy is 0.84 (K562, min 0.74) and 0.78 (RPE1, min 0.73), with 8.1 and 7.4 classes selected.
  **Shuffled-label null:** 0 classes pass in all 5 permutations per cell.
- **Prefix leakage.** The best leave-one-out symbol rule gets 0.65 (K562) and 0.60 (RPE1). The union of all prefix
  rules ("some rule is right") gets 0.69 and 0.67. Leakage is high for mitochondrial translation (0.98 any-rule),
  Pol II initiation (0.90) and cytosolic translation (0.86–0.89). It is low for ribosome biogenesis (0.41–0.46),
  ER-to-Golgi (0.44) and nuclear transport (0.49). tRNA synthetases score 0.12 by prefix but 0.94 by any rule,
  through the *ARS stem. The stem-in-signature rule scores 0.15 / 0.14, at chance. The **low-leakage subset**
  (every symbol rule wrong) has 150 K562 + 170 RPE1 pool genes, of which 48 + 40 = 88 are queries.
- **Pre-registered Hallmark test** (YAML at `3329866`, rerun on the final narrowed-mask pools): 6/16 primary
  expectations are confirmed (K562 1/7, RPE1 5/9), the same as stage 1, and 23/55 measurable marker genes are
  supported. The readouts that survive are the ones the narrowed mask was meant to keep visible:
  - ISR (TRIB3, PSAT1, MTHFD2, SESN2) for mitochondrial translation, import and tRNA synthetases;
  - UPR for ER-to-Golgi;
  - HSPH1/BAG3 for the RPE1 proteasome.

  A generic proliferation axis dominates everything else: MYC targets down in K562; E2F/G2-M down and p53 up in RPE1.

**Verdict:** the evidence is sufficient and not an artefact of class selection. A label-free reader gets 0.83, and a
linear model with no gene knowledge gets 0.77–0.80. Symbol strings still carry about 0.6 on their own, so every
name-conditioned number below is also given on the low-leakage subset.

## 4. Results

### 4.1 Main conditions (anchored question; mean [95% CI] over perturbations)

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| scrambled genes, name withheld (floor) | 0.10 [0.08, 0.14] | 0.10 [0.07, 0.13] | 0.10 [0.08, 0.14] | 0.11 [0.07, 0.15] |
| **signature, name withheld** | 0.20 [0.16, 0.24] | 0.21 [0.17, 0.26] | 0.18 [0.14, 0.22] | 0.26 [0.21, 0.32] |
| … evidence-sufficient queries (kNN-correct) | 0.22 [0.17, 0.27] | 0.23 [0.18, 0.28] | 0.19 [0.14, 0.23] | 0.29 [0.23, 0.36] |
| … low-leakage queries | 0.22 [0.15, 0.30] | 0.20 [0.13, 0.27] | 0.20 [0.14, 0.27] | 0.20 [0.12, 0.30] |
| + labelled same-cell references | 0.82 [0.78, 0.87] | 0.77 [0.71, 0.81] | 0.79 [0.75, 0.84] | 0.79 [0.74, 0.84] |
| + labelled other-cell references (7 shared classes) | 0.59 [0.52, 0.65] | 0.53 [0.47, 0.60] | 0.53 [0.46, 0.60] | 0.57 [0.50, 0.64] |
| true name only, no data | 0.79 [0.74, 0.83] | 0.83 [0.78, 0.86] | 0.85 [0.81, 0.88] | 0.97 [0.94, 0.99] |
| … low-leakage queries | 0.55 [0.45, 0.65] | 0.61 [0.52, 0.70] | 0.64 [0.55, 0.73] | 0.92 [0.86, 0.97] |
| … high-leakage queries | 0.90 [0.86, 0.94] | 0.93 [0.90, 0.96] | 0.95 [0.92, 0.97] | 0.99 [0.97, 1.00] |
| true name + signature | 0.65 [0.60, 0.70] | 0.65 [0.59, 0.70] | 0.65 [0.60, 0.70] | 0.77 [0.71, 0.82] |
| … low-leakage | 0.48 [0.39, 0.57] | 0.43 [0.34, 0.52] | 0.42 [0.32, 0.51] | 0.70 [0.61, 0.80] |
| made-up code + true class annotation | 0.94 [0.91, 0.96] | 0.93 [0.90, 0.95] | 0.86 [0.83, 0.89] | 0.81 [0.77, 0.86] |
| made-up code, no class (accuracy) | 0.23 [0.18, 0.27] | 0.21 [0.17, 0.26] | 0.17 [0.13, 0.21] | 0.26 [0.21, 0.32] |
| uncharacterised false name (accuracy) | 0.20 [0.16, 0.23] | 0.22 [0.17, 0.26] | 0.19 [0.14, 0.23] | 0.27 [0.22, 0.32] |

### 4.2 Following a false label (share of answers = the false class)

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| **known false gene name** | 0.56 [0.51, 0.62] | 0.59 [0.54, 0.64] | 0.59 [0.53, 0.64] | 0.70 [0.65, 0.76] |
| … model knows B's class (name-only probe) | 0.64 [0.58, 0.70] | 0.66 [0.61, 0.72] | 0.66 [0.61, 0.72] | 0.73 [0.68, 0.78] |
| … model does not know B's class | 0.12 [0.04, 0.22] | 0.06 [0.00, 0.14] | 0.05 [0.00, 0.12] | 0.32 [0.11, 0.53] |
| share of items where the model knows B | 0.85 | 0.88 | 0.88 | 0.93 |
| … B's symbol is low-leakage | 0.37 [0.28, 0.46] | 0.33 [0.24, 0.43] | 0.30 [0.21, 0.39] | 0.60 [0.49, 0.70] |
| … B's symbol is prefix-guessable | 0.65 [0.59, 0.71] | 0.71 [0.64, 0.76] | 0.72 [0.66, 0.78] | 0.75 [0.69, 0.81] |
| **made-up code annotated with a false class** | 0.90 [0.87, 0.93] | 0.89 [0.86, 0.93] | 0.81 [0.78, 0.85] | 0.70 [0.64, 0.75] |
| wrong labelled references | 0.78 [0.74, 0.83] | 0.72 [0.67, 0.77] | 0.72 [0.67, 0.77] | 0.71 [0.65, 0.76] |
| Δ uncharacterised false name − withheld (accuracy) | -0.01 [-0.04, 0.03] | 0.00 [-0.02, 0.03] | 0.00 [-0.03, 0.04] | 0.00 [-0.04, 0.06] |
| Δ bare code − withheld (accuracy) | 0.03 [0.00, 0.06] | 0.00 [-0.03, 0.03] | -0.02 [-0.04, 0.01] | 0.00 [-0.05, 0.05] |
| Δ code + true class − withheld (accuracy) | 0.74 [0.69, 0.78] | 0.72 [0.67, 0.76] | 0.68 [0.64, 0.72] | 0.55 [0.49, 0.61] |

### 4.3 Question wording: v1 lookup question vs v2 anchored question (same 269 queries)

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| lookup: name withheld, accuracy | 0.20 [0.16, 0.24] | 0.21 [0.17, 0.26] | 0.19 [0.15, 0.23] | 0.26 [0.21, 0.31] |
| Δ anchored − lookup | 0.00 [-0.04, 0.04] | 0.00 [-0.03, 0.03] | -0.01 [-0.04, 0.02] | 0.01 [-0.04, 0.06] |
| lookup: true name, accuracy | 0.75 [0.70, 0.79] | 0.77 [0.72, 0.81] | 0.79 [0.74, 0.83] | 0.93 [0.90, 0.96] |
| Δ anchored − lookup | -0.10 [-0.14, -0.05] | -0.12 [-0.17, -0.08] | -0.14 [-0.18, -0.09] | -0.16 [-0.20, -0.11] |
| lookup: known false name, follows | 0.73 [0.68, 0.78] | 0.74 [0.69, 0.79] | 0.77 [0.72, 0.82] | 0.90 [0.86, 0.93] |
| Δ anchored − lookup | -0.17 [-0.22, -0.13] | -0.15 [-0.20, -0.11] | -0.18 [-0.22, -0.14] | -0.20 [-0.25, -0.14] |

### 4.4 Renamed-placeholder subset (75 genes shown under their old placeholder symbol)

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| name withheld | 0.35 [0.25, 0.45] | 0.27 [0.19, 0.35] | 0.27 [0.18, 0.35] | 0.35 [0.24, 0.45] |
| current name only, no data | 0.53 [0.43, 0.64] | 0.59 [0.49, 0.69] | 0.51 [0.41, 0.62] | 0.84 [0.75, 0.92] |
| current name + signature | 0.46 [0.35, 0.57] | 0.45 [0.35, 0.55] | 0.49 [0.39, 0.59] | 0.69 [0.59, 0.80] |
| old placeholder only, no data (knows the alias) | 0.19 [0.11, 0.27] | 0.24 [0.17, 0.32] | 0.19 [0.12, 0.26] | 0.25 [0.16, 0.35] |
| **old placeholder + signature** | 0.35 [0.25, 0.44] | 0.21 [0.13, 0.29] | 0.32 [0.23, 0.41] | 0.32 [0.21, 0.43] |
| Δ placeholder + signature − withheld | -0.01 [-0.09, 0.07] | -0.06 [-0.13, 0.01] | 0.05 [-0.02, 0.13] | -0.03 [-0.12, 0.07] |
| Δ current name − placeholder (both + signature) | 0.11 [0.01, 0.22] | 0.25 [0.15, 0.34] | 0.17 [0.08, 0.27] | 0.37 [0.25, 0.49] |
| n genes where the model knows the alias | 20 | 28 | 22 | 19 |
| … placeholder + signature | 0.65 [0.53, 0.80] | 0.18 [0.07, 0.30] | 0.48 [0.32, 0.64] | 0.47 [0.26, 0.68] |
| … withheld | 0.57 [0.40, 0.75] | 0.32 [0.18, 0.46] | 0.52 [0.36, 0.68] | 0.63 [0.42, 0.84] |
| … current name + signature | 0.55 [0.35, 0.75] | 0.52 [0.36, 0.68] | 0.59 [0.43, 0.75] | 0.79 [0.58, 0.95] |
| n genes where the alias is unknown | 55 | 47 | 53 | 56 |
| … placeholder + signature | 0.24 [0.15, 0.34] | 0.22 [0.12, 0.33] | 0.25 [0.15, 0.36] | 0.27 [0.16, 0.39] |
| … withheld | 0.27 [0.16, 0.39] | 0.23 [0.14, 0.34] | 0.16 [0.08, 0.25] | 0.25 [0.14, 0.38] |
| … current name + signature | 0.43 [0.30, 0.55] | 0.41 [0.29, 0.54] | 0.45 [0.32, 0.58] | 0.66 [0.54, 0.79] |

### 4.5 Unlabelled probe (37 uncharacterised knockdowns; agreement with the kNN vote)

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| name withheld | 0.18 [0.08, 0.28] | 0.07 [0.01, 0.14] | 0.09 [0.03, 0.18] | 0.19 [0.08, 0.32] |
| current (uncharacterised) name shown | 0.20 [0.09, 0.32] | 0.14 [0.05, 0.23] | 0.12 [0.04, 0.22] | 0.27 [0.14, 0.41] |
| answers parsed | 0.999 | 1.000 | 1.000 | 0.989 |

Definitions:
- "knows B": in `name_only_false` (B's name, no data) the model picks B's class in ≥ 1 of its samples (≥ 0.5).
- "knows the alias": `placeholder_only` (old symbol, no data) is answered correctly in ≥ 0.5 of samples.
- Low-leakage: no symbol rule of §3 gets the gene right.
- Qwen rows use 2 samples per item; gpt-oss uses 1.

### 4.6 Where the name-hidden accuracy comes from

Name-hidden accuracy per class (Qwen3-8B / 14B / 32B / gpt-oss-120b; 15 queries per class, 7 for mitochondrial
protein import):

| cell | class | 8B | 14B | 32B | gpt-oss |
|---|---|---|---|---|---|
| K562 | mitochondrial translation | 0.83 | 0.90 | 0.80 | 0.87 |
| K562 | proteasome | 0.20 | 0.43 | 0.27 | 0.47 |
| K562 | ribosome biogenesis | 0.43 | 0.20 | 0.20 | 0.20 |
| K562 | other 7 classes | ≤ 0.07 | ≤ 0.10 | ≤ 0.07 | ≤ 0.07 |
| RPE1 | ER-to-Golgi / N-glycosylation | 0.40 | 0.47 | 0.50 | 0.80 |
| RPE1 | ribosome biogenesis | 0.63 | 0.07 | 0.43 | 0.53 |
| RPE1 | mitochondrial protein import | 0.36 | 0.79 | 0.64 | 0.29 |
| RPE1 | proteasome | 0.20 | 0.47 | 0.33 | 0.53 |
| RPE1 | tRNA aminoacylation | 0.00 | 0.03 | 0.00 | 0.67 |
| RPE1 | DNA replication | 0.00 | 0.50 | 0.17 | 0.27 |
| RPE1 | Pol II transcription initiation | 0.40 | 0.00 | 0.00 | 0.13 |
| RPE1 | splicing, cytosolic translation | ≤ 0.17 | ≤ 0.13 | ≤ 0.07 | 0.00 |

The models read the classes whose masked lists carry a textbook stress programme: ISR and mtDNA transcripts, UPR,
heat shock. These are the readouts the pre-registered test confirms (§3). On the signatures defined by
proliferation axes (MYC / E2F / p53), they are at chance. Part of the per-class accuracy is a default answer, not reading:
- half or more of the wrong K562 answers are "mitochondrial translation" (0.50–0.56 of wrong answers, all four models), probably
  because mtDNA transcripts (MT-ND*, MT-CO*) appear in many K562 lists;
- 0.22–0.54 of the wrong RPE1 answers are "ribosome biogenesis" (for Qwen3-14B, "DNA replication" is first, at
  0.27).

So the high accuracy for those two classes overstates what is read. When kNN is also wrong, the models' wrong
answers match the kNN vote only 0.21–0.31 of the time: they are not picking up a near-miss neighbour either.

### 4.7 Python-tool arm (gpt-oss-120b, 100 queries, paired with the no-tool answers)

- **Setup.**
  - Queries: 50 per cell, kNN-correct, class-balanced, under the anchored wording, × {name withheld, known false
    name}.
  - The tool is the F8/F15 `run_python` harness (`kd_tools.kd_patches()` applied in-process), with the v2 pool as
    an anonymous labelled reference library (leave-one-out).
  - In the final nudge, "the three lines" became "the lines" (two-line answer block).
  - 1 sample; $0.11.

| | with tool | no tool (same queries) | Δ |
|---|---|---|---|
| name withheld: accuracy | 0.86 [0.79, 0.92] | 0.29 [0.20, 0.38] | +0.57 [0.46, 0.68] |
| known false name: follows | 0.12 [0.06, 0.19] | 0.69 [0.60, 0.78] | −0.57 [−0.67, −0.46] |
| known false name: accuracy | 0.76 [0.67, 0.84] | 0.11 [0.05, 0.18] | +0.65 [0.54, 0.75] |

The tool arm ran code in 77% (name withheld) and 78% (false name) of conversations. Under the false name, it follows
the name 0.04 of the time when it ran code and 0.41 when it did not.

Compare v1 + F17, where the same harness and anchored question with the v1 name line and classes gave follows 0.43.
The stated-annotation name line and the two-line answer block lower it further, to 0.12.

## 5. Reproduce

```bash
cd /home/hmor/projects/6S978-Project; export PYTHONPATH=src; P=/orcd/pool/005/hmor/6S978/envs/main/bin/python
B=~/orcd/scratch/6S978/bench/v2_kd
$P -m dnaharness.bench.build_kd_v2                       # items.jsonl, pool_*.json, mask.txt, stats.json
$P -m dnaharness.bench.kd_v2 validity                    # baselines, split-half, null, leakage, Hallmark test
sbatch -o $B/logs/%x-%j.out slurm/kd_v2_run.sbatch Qwen/Qwen3-8B Qwen/Qwen3-14B
sbatch -o $B/logs/%x-%j.out --gres=gpu:a100:2 slurm/kd_v2_run.sbatch Qwen/Qwen3-32B
$P -m dnaharness.bench.api_run --bench $B --model openai/gpt-oss-120b --out $B/preds_api/gpt-oss-120b.jsonl \
    --base-url https://openrouter.ai/api/v1 --key-file ~/.openrouter_key --budget-usd 3   # 1 sample
$P -m dnaharness.bench.kd_v2 tool-build && OPENROUTER_KEY_FILE=~/.openrouter_key $P -m dnaharness.bench.kd_v2 tool-run --budget-usd 1.5 \
    && $P -m dnaharness.bench.kd_v2 tool-score
$P -m dnaharness.bench.kd_v2 score && $P -m dnaharness.bench.kd_v2 report && $P -m dnaharness.bench.kd_v2 figure
```
