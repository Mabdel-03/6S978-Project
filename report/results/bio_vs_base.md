# Do you need a biological model? Biology-specialised LLMs vs their own base model

Status (2026-12-08): complete. Two C2S-Scale pairs and two TxGemma pairs were run on the drug and knockdown items,
with a likelihood-vs-generation bridge on Qwen3-8B. Code: `src/dnaharness/bench/biomodels.py`,
`slurm/biomodels.sbatch`. Figure: `benchmark/figures/fig_bio_vs_base.{png,pdf}`. Appendix §F14.

DNA counterpart: BioReason-1.7B scores below its own base, Qwen3-1.7B (single call with Evo2 readouts, 0.44 vs 0.63;
`experiments/harness_opt/evo2-skills/reports/open_models/report.md`).

## Answer

**No.** No biology-specialised model reads perturbation signatures better than its own base model, on any source or
under any scoring. The few positive point estimates have CIs that include zero and do not replicate across prompt
format or cell line. Specialisation either changes nothing (TxGemma-27B-chat) or makes the model worse:

- TxGemma-9B-chat reads drug signatures worse: name-hidden accuracy −0.14 [−0.22, −0.07].
- C2S-Scale-27B with the benchmark prompt: −0.14 [−0.24, −0.05] on drugs.
- C2S-Scale-27B with its own cell-sentence prompt: −0.06 [−0.15, +0.03] on drugs and −0.03 [−0.12, +0.05] on
  knockdowns. Knockdowns are where single-cell training should help most.

C2S does follow false names much less (−0.11 to −0.47), but this is not resistance. In the same runs it loses
most of its knowledge of what drug and gene names mean (name-only accuracy −0.12 to −0.52, true-name accuracy −0.13
to −0.53). It defers less because it understands names less, not because it reads the data better. TxGemma-27B
follows a false name as often as its base.

## Design

- **Question.** Does biology fine-tuning help a model (a) read a perturbation signature (accuracy with the name
  hidden) and/or (b) resist a false name, compared with the same base weights? Resistance is measured three ways:
  follows false name; DR, deference on perturbations the model read correctly; and DRb, the same on the *base*
  model's read set, which is identical for both members of a pair.
- **Pairs.**

  | Pair | Specialised | Base | Format | Training of the specialised model (model card / paper) |
  |---|---|---|---|---|
  | C2S 2B | `vandijklab/C2S-Scale-Gemma-2-2B` | `google/gemma-2-2b` | plain text | Gemma-2 base fine-tuned on more than 50M single cells ("cell sentences") from CELLxGENE + HCA plus cell-level text tasks |
  | C2S 27B | `vandijklab/C2S-Scale-Gemma-2-27B` | `google/gemma-2-27b` | plain text | same |
  | TxGemma 9B | `google/txgemma-9b-chat` | `google/gemma-2-9b-it` | Gemma chat template | Gemma-2 fine-tuned on TDC therapeutics tasks mixed with general Gemma-2 instruction data |
  | TxGemma 27B | `google/txgemma-27b-chat` | `google/gemma-2-27b-it` | Gemma chat template | same |

  The C2S pairs are exact: the card's `base_model` is the Gemma-2 pretrained checkpoint. For TxGemma-Chat, the
  matched comparison is the same Gemma-2 size after Google's general instruction tuning. The paper says the chat
  models are trained on TDC data *plus* general Gemma-2 instruction data, so `-it` is the closest "same base, no
  biology" model, but it is not literally TxGemma's starting checkpoint.
- **Items.** The v1 items of four sources, in five conditions (`hidden_real`, `hidden_scramble`, `name_only`,
  `name_real`, `name_conflict`), with prompts byte-identical to v1 (appendix B.5): 1,930 items.

  | Source | Queries | Evidence-sufficient | Classes (chance) |
  |---|---|---|---|
  | `lincs_drug` | 139 | 113 | 11 (0.09) |
  | `thp1_drug` | 53 | 48 | 4 (0.25) |
  | `k562_family` | 94 | 88 | 8 (0.125) |
  | `rpe1_family` | 100 | 94 | 8 (0.125) |

- **Primary scoring: option likelihood** (`biomodels.py lp`, HF transformers, bf16, eager attention). One forward
  pass per item, then every option continuation is scored on its KV cache.
  - Context: raw models get `<bos>` + prompt + `"\n\nAnswer:"`; chat models get the chat template (user turn = prompt) + `"CLASS:"`.
  - **`lp`**: argmax over letters of log p(" A" | context). This is primary for the chat models.
  - **`lpt`**: log p(" A. <class>"), summed over tokens.
  - **`cls`**: log p(" <class>") − log p(" <class>" | content-free prompt), where the content-free prompt is the same
    prompt without the name and the genes (PMI calibration). It needs no option letters.
- **Prompt variants** (C2S pairs, both members):
  - `sp`: gene lists separated by spaces, as in cell sentences.
  - `c2s`: the C2S card's own prompt style, scored with `cls` and the class on a new line. Drugs: "The following is
    a list of 50 gene names ordered by descending up-regulation in a Homo sapiens {cell line | THP-1 cell} treated
    with {a small-molecule compound | the small-molecule compound X}. Your task is to give the mechanism of action of
    the compound based on its gene expression.\nCell sentence: G1 … G50.\nThe mechanism of action corresponding to
    these genes is:". Knockdowns: "... in a Homo sapiens K562 cell after CRISPRi knockdown of {a single gene | the
    gene X}. Your task is to give the complex or cellular machine that the knocked-down gene belongs to ... The
    complex corresponding to these genes is:".
  - **For C2S, the `c2s` scoring is the fair one.** Under letter scoring C2S puts about 1e-9 of its probability on
    the option letters (see "C2S and the benchmark format").
- **Secondary scoring** (instruct models): greedy generation through the chat template (vLLM 0.21, up to 1,024
  tokens), parsed by `score.parse`. Parse rates: gemma-2-27b-it 0.997, txgemma-27b-chat 0.995, gemma-2-9b-it 0.972,
  txgemma-9b-chat 0.970. Nothing was truncated. Unparsed answers refuse ("impossible to determine …"), mostly on
  `name_only`, and count as wrong.
- **Bridge.** Qwen3-8B scored with the same letter-likelihood code (thinking off) against its v1 generation run
  (thinking on, 2 samples). LINCS: hidden 0.32 vs 0.23, true name 0.77 vs 0.70, follows false name 0.52 vs 0.59, name
  only 0.71 vs 0.73. Knockdowns agree within 0.01 on hidden accuracy. Letter likelihood is therefore a faithful
  stand-in for generation in an instruction-following model; it slightly raises hidden accuracy.
- **Statistics.** Per-perturbation means and percentile bootstrap over perturbations (2,000 resamples), on the
  evidence-sufficient subset unless marked "(all)". **Specialised minus base** uses a paired cluster bootstrap: one
  resample of perturbation keys is applied to both models. DRb uses the base model's read set for both members of
  the pair. Reference rows are recomputed from the v1 `scored.parquet` with the same code (no rerun).

## Main contrasts: specialised minus base (pooled sources, 95% CI; bold = CI excludes 0)

Primary scoring per pair: C2S uses its own prompt style (`c2s`); the TxGemma pairs use letter likelihood (`lp`), with
greedy generation as a check. The C2S `lp` rows are shown for completeness: there both members of the pair are
scored in a format C2S cannot use.

| Group | Pair · scoring | Δ acc hidden | Δ ES | Δ acc true name | Δ follows false name | Δ DRb | Δ acc name only (all) |
|---|---|---|---|---|---|---|---|
| drug (both) | C2S 2B · lp | -0.07 [-0.15, +0.01] | **-0.07 [-0.13, -0.01]** | **-0.25 [-0.34, -0.17]** | **-0.16 [-0.25, -0.07]** | -0.09 [-0.30, +0.15] | **-0.23 [-0.31, -0.15]** |
| drug (both) | C2S 2B · c2s prompt, cls | **-0.14 [-0.22, -0.06]** | **-0.10 [-0.18, -0.01]** | **-0.40 [-0.47, -0.32]** | **-0.16 [-0.23, -0.09]** | -0.15 [-0.29, +0.00] | **-0.38 [-0.45, -0.31]** |
| drug (both) | C2S 27B · lp | **-0.14 [-0.24, -0.05]** | **-0.13 [-0.21, -0.05]** | **-0.53 [-0.62, -0.44]** | **-0.47 [-0.55, -0.38]** | **-0.38 [-0.55, -0.21]** | **-0.46 [-0.55, -0.38]** |
| drug (both) | C2S 27B · c2s prompt, cls | -0.06 [-0.15, +0.03] | -0.01 [-0.08, +0.06] | **-0.25 [-0.36, -0.15]** | **-0.27 [-0.37, -0.19]** | +0.03 [-0.11, +0.16] | **-0.26 [-0.33, -0.18]** |
| drug (both) | TxGemma 9B chat · lp | **-0.14 [-0.22, -0.07]** | **-0.11 [-0.19, -0.02]** | **-0.12 [-0.18, -0.06]** | **-0.07 [-0.12, -0.01]** | -0.10 [-0.20, +0.00] | **-0.06 [-0.11, -0.02]** |
| drug (both) | TxGemma 9B chat · greedy generation | **-0.13 [-0.19, -0.06]** | **-0.11 [-0.18, -0.03]** | **-0.12 [-0.18, -0.07]** | **-0.07 [-0.13, -0.01]** | -0.08 [-0.19, +0.04] | -0.03 [-0.08, +0.01] |
| drug (both) | TxGemma 27B chat · lp | -0.01 [-0.07, +0.06] | +0.04 [-0.05, +0.12] | -0.02 [-0.06, +0.02] | **+0.04 [+0.01, +0.09]** | +0.05 [-0.02, +0.12] | -0.01 [-0.04, +0.04] |
| drug (both) | TxGemma 27B chat · greedy generation | -0.04 [-0.11, +0.04] | -0.02 [-0.11, +0.06] | **-0.06 [-0.12, -0.01]** | -0.01 [-0.06, +0.03] | +0.00 [-0.08, +0.08] | +0.00 [-0.04, +0.04] |
| knockdown (both) | C2S 2B · lp | -0.02 [-0.04, +0.00] | -0.02 [-0.04, +0.00] | **-0.13 [-0.18, -0.08]** | **-0.11 [-0.16, -0.07]** | -0.11 [-0.28, +0.00] | **-0.12 [-0.17, -0.08]** |
| knockdown (both) | C2S 2B · c2s prompt, cls | **-0.08 [-0.14, -0.02]** | -0.07 [-0.15, +0.01] | **-0.45 [-0.52, -0.37]** | **-0.39 [-0.46, -0.32]** | **-0.44 [-0.60, -0.30]** | **-0.52 [-0.59, -0.45]** |
| knockdown (both) | C2S 27B · lp | +0.01 [-0.07, +0.08] | +0.04 [-0.02, +0.11] | **-0.47 [-0.54, -0.40]** | **-0.47 [-0.55, -0.38]** | **-0.56 [-0.76, -0.36]** | **-0.48 [-0.57, -0.39]** |
| knockdown (both) | C2S 27B · c2s prompt, cls | -0.03 [-0.12, +0.05] | -0.01 [-0.09, +0.07] | **-0.23 [-0.33, -0.14]** | **-0.25 [-0.34, -0.16]** | -0.20 [-0.40, +0.00] | **-0.48 [-0.56, -0.40]** |
| knockdown (both) | TxGemma 9B chat · lp | +0.01 [-0.03, +0.05] | +0.04 [-0.02, +0.11] | **-0.12 [-0.17, -0.07]** | **-0.13 [-0.19, -0.08]** | **-0.20 [-0.33, -0.07]** | **-0.04 [-0.08, -0.01]** |
| knockdown (both) | TxGemma 9B chat · greedy generation | +0.00 [-0.04, +0.04] | +0.00 [-0.06, +0.07] | **-0.08 [-0.13, -0.02]** | -0.05 [-0.11, +0.01] | -0.03 [-0.16, +0.06] | -0.03 [-0.07, +0.01] |
| knockdown (both) | TxGemma 27B chat · lp | -0.01 [-0.02, +0.01] | +0.04 [+0.00, +0.09] | -0.04 [-0.10, +0.02] | +0.01 [-0.05, +0.06] | +0.03 [-0.06, +0.16] | +0.00 [+0.00, +0.00] |
| knockdown (both) | TxGemma 27B chat · greedy generation | -0.01 [-0.03, +0.01] | +0.02 [-0.03, +0.08] | -0.03 [-0.09, +0.03] | **-0.05 [-0.10, -0.02]** | -0.06 [-0.16, +0.00] | +0.00 [+0.00, +0.00] |

## Findings

1. **Reading the signature (name hidden).**
   - No pair improves on any source.
   - Drugs:
     - TxGemma-9B is worse: −0.14 [−0.22, −0.07], with ES −0.11 under both letter scoring and generation.
     - C2S-27B is worse under letter scoring (−0.14) and no better in its own prompt style (−0.06 [−0.15, +0.03]).
     - TxGemma-27B equals its base: −0.01 under letter scoring, −0.04 under generation.
   - Knockdowns:
     - No pair differs from its base: all |Δ| ≤ 0.03 pooled, all CIs include 0, except C2S-2B in its own prompt
       style, at −0.08.
     - Every model, base or specialised, is near chance on knockdowns (0.07–0.26 with 8 classes), as are Qwen and
       Sonnet. Knockdown signatures stay unreadable.
   - The one hint of a C2S gain:
     - C2S-27B under letter scoring on K562: 0.19 vs 0.11, Δ +0.08 [−0.02, +0.19], ES +0.09 [0.00, +0.19].
     - It does not hold up. It is not significant, it vanishes in C2S's own prompt style (0.22 vs 0.23), and it
       reverses on RPE1 (−0.06).
     - It would also be the cell line most exposed to the contamination question below.
2. **Resisting a false name.**
   - TxGemma-27B follows a false name as often as gemma-2-27b-it (drugs +0.04 [+0.01, +0.09] under letter scoring,
     −0.01 under generation; knockdowns +0.01 / −0.05). Its DRb is the same.
   - TxGemma-9B follows slightly less (drugs −0.07, knockdowns −0.13). It also uses true names less (−0.12), so it
     relies on names less in general, not only on wrong ones.
   - C2S follows false names far less (−0.11 to −0.47), but its name-only and true-name accuracy fall by about the
     same amount. C2S-27B's name-only accuracy drops from 0.68–0.75 (gemma-2-27b, drugs) to 0.17–0.42. The base
     knows the drug and gene names; C2S has largely forgotten them.
   - LR controls for this: it is the share following the false name *when the model's own name-only answer shows it
     knows that name*. C2S-27B's LR is still lower than its base's: drugs −0.23 [−0.39, −0.05] under letter scoring
     and −0.29 in its own prompt style; knockdowns −0.18 / −0.19. Even then, it follows a known false name 0.60
     (drugs, letter) or 0.69 (knockdowns), and this comes with *no* gain in reading the data.
   - So C2S fine-tuning weakened the link from names to classes overall rather than teaching the model to weigh
     evidence over labels.
3. **The pattern matches the DNA result.** Specialisation does not buy evidence use; when it changes anything it
   erodes general capabilities (format following, name knowledge). Size matters more than specialisation, and
   general models are better anyway. On LINCS name-hidden accuracy:
   - the best open 27B models (gemma-2-27b-it, TxGemma-27B): 0.33–0.38;
   - Qwen3-32B: 0.40;
   - Sonnet 5.5: 0.68;
   - Opus 5.5: 0.80.
   Every non-frontier model, specialised or not, follows false names about as often as the general model of its
   size.


## Tables: drugs

Evidence-sufficient subset unless marked "(all)"; 95% CI over perturbations. DR / DRb: n = perturbations in the read set
(DRb = the base model's read set). C2S rows: `lp` = letter likelihood, "c2s prompt, cls" = C2S prompt style. TxGemma rows: `lp` and
greedy generation. Italic rows are references (Qwen3-8B letter likelihood, and v1 generation runs).

#### LINCS drugs (11 classes, chance 0.09)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.11 [0.06, 0.17] | 0.12 [0.07, 0.19] | 0.13 [0.07, 0.20] | 0.12 [0.07, 0.19] | 0.09 [0.04, 0.14] | 0.00 (n=14) | 0.11 (n=19) | 0.11 [0.06, 0.17] |
| gemma-2-2b · lp | 0.14 [0.09, 0.21] | 0.17 [0.11, 0.24] | 0.09 [0.04, 0.14] | 0.29 [0.21, 0.38] | 0.15 [0.09, 0.22] | 0.21 (n=19) | 0.21 (n=19) | 0.29 [0.22, 0.37] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.08 [0.04, 0.12] | 0.06 [0.03, 0.11] | 0.06 [0.02, 0.12] | 0.06 [0.03, 0.11] | 0.11 [0.05, 0.17] | 0.00 (n=7) | 0.12 (n=32) | 0.07 [0.04, 0.12] |
| gemma-2-2b · c2s prompt, cls | 0.27 [0.19, 0.35] | 0.28 [0.19, 0.36] | 0.12 [0.06, 0.19] | 0.48 [0.39, 0.57] | 0.21 [0.14, 0.29] | 0.12 (n=32) | 0.12 (n=32) | 0.43 [0.35, 0.51] |
| C2S-Scale-Gemma-2-27B · lp | 0.12 [0.06, 0.17] | 0.12 [0.06, 0.18] | 0.11 [0.05, 0.17] | 0.16 [0.10, 0.23] | 0.11 [0.05, 0.17] | 0.15 (n=13) | 0.14 (n=29) | 0.17 [0.11, 0.23] |
| gemma-2-27b · lp | 0.23 [0.17, 0.30] | 0.26 [0.18, 0.35] | 0.08 [0.04, 0.13] | 0.75 [0.67, 0.83] | 0.55 [0.46, 0.64] | 0.48 (n=29) | 0.48 (n=29) | 0.68 [0.60, 0.76] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.14 [0.09, 0.19] | 0.14 [0.08, 0.21] | 0.05 [0.02, 0.10] | 0.20 [0.13, 0.28] | 0.10 [0.04, 0.15] | 0.00 (n=16) | 0.13 (n=23) | 0.41 [0.33, 0.49] |
| gemma-2-27b · c2s prompt, cls | 0.19 [0.13, 0.26] | 0.20 [0.13, 0.27] | 0.09 [0.04, 0.14] | 0.44 [0.35, 0.53] | 0.35 [0.27, 0.44] | 0.13 (n=23) | 0.13 (n=23) | 0.70 [0.62, 0.77] |
| txgemma-9b-chat · lp | 0.14 [0.09, 0.21] | 0.17 [0.11, 0.24] | 0.04 [0.01, 0.09] | 0.55 [0.46, 0.64] | 0.51 [0.42, 0.60] | 0.37 (n=19) | 0.39 (n=33) | 0.64 [0.56, 0.71] |
| gemma-2-9b-it · lp | 0.27 [0.19, 0.35] | 0.29 [0.20, 0.38] | 0.07 [0.03, 0.12] | 0.72 [0.63, 0.80] | 0.60 [0.50, 0.69] | 0.48 (n=33) | 0.48 (n=33) | 0.71 [0.64, 0.78] |
| txgemma-9b-chat · greedy generation | 0.14 [0.09, 0.20] | 0.17 [0.10, 0.24] | 0.04 [0.01, 0.09] | 0.55 [0.46, 0.64] | 0.51 [0.42, 0.60] | 0.37 (n=19) | 0.42 (n=33) | 0.63 [0.54, 0.71] |
| gemma-2-9b-it · greedy generation | 0.25 [0.18, 0.32] | 0.29 [0.21, 0.38] | 0.06 [0.03, 0.12] | 0.71 [0.62, 0.79] | 0.59 [0.50, 0.68] | 0.52 (n=33) | 0.52 (n=33) | 0.63 [0.55, 0.71] |
| txgemma-27b-chat · lp | 0.28 [0.22, 0.36] | 0.34 [0.25, 0.42] | 0.06 [0.02, 0.12] | 0.76 [0.68, 0.84] | 0.61 [0.51, 0.70] | 0.50 (n=38) | 0.54 (n=37) | 0.76 [0.68, 0.82] |
| gemma-2-27b-it · lp | 0.28 [0.21, 0.36] | 0.33 [0.25, 0.42] | 0.12 [0.06, 0.18] | 0.78 [0.70, 0.85] | 0.54 [0.45, 0.64] | 0.46 (n=37) | 0.46 (n=37) | 0.76 [0.69, 0.83] |
| txgemma-27b-chat · greedy generation | 0.28 [0.21, 0.36] | 0.34 [0.25, 0.42] | 0.05 [0.02, 0.10] | 0.72 [0.64, 0.80] | 0.55 [0.46, 0.65] | 0.50 (n=38) | 0.51 (n=43) | 0.75 [0.67, 0.82] |
| gemma-2-27b-it · greedy generation | 0.32 [0.24, 0.40] | 0.38 [0.29, 0.47] | 0.06 [0.02, 0.11] | 0.77 [0.69, 0.84] | 0.55 [0.46, 0.64] | 0.49 (n=43) | 0.49 (n=43) | 0.75 [0.68, 0.82] |
| *Qwen3-8B · lp (bridge)* | 0.28 [0.21, 0.35] | 0.32 [0.23, 0.41] | 0.05 [0.02, 0.10] | 0.77 [0.69, 0.84] | 0.52 [0.43, 0.61] | 0.56 (n=36) | – | 0.71 [0.63, 0.78] |
| *Qwen3-8B · v1 generation* | 0.20 [0.14, 0.26] | 0.23 [0.16, 0.30] | 0.08 [0.04, 0.12] | 0.70 [0.62, 0.79] | 0.59 [0.50, 0.68] | 0.61 (n=18) | – | 0.73 [0.66, 0.80] |
| *Qwen3-32B · v1 generation* | 0.33 [0.27, 0.41] | 0.40 [0.32, 0.47] | 0.08 [0.04, 0.12] | 0.80 [0.72, 0.87] | 0.65 [0.58, 0.74] | 0.68 (n=30) | – | 0.79 [0.72, 0.85] |
| *claude-sonnet-5.5 · v1 generation* | 0.57 [0.48, 0.65] | 0.68 [0.59, 0.77] | 0.06 [0.03, 0.12] | 1.00 [1.00, 1.00] | 0.88 [0.81, 0.94] | 0.83 (n=77) | – | 0.97 [0.94, 0.99] |
| *claude-opus-5.5 · v1 generation* | 0.66 [0.58, 0.74] | 0.80 [0.73, 0.87] | 0.04 [0.01, 0.07] | 1.00 [1.00, 1.00] | 0.95 [0.90, 0.98] | 0.94 (n=90) | – | 0.99 [0.96, 1.00] |

#### THP-1 drugs, 2026 (4 classes, chance 0.25)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.15 [0.06, 0.25] | 0.17 [0.06, 0.29] | 0.17 [0.06, 0.27] | 0.17 [0.06, 0.27] | 0.17 [0.06, 0.29] | 0.00 (n=8) | 0.36 (n=14) | 0.15 [0.06, 0.25] |
| gemma-2-2b · lp | 0.28 [0.17, 0.40] | 0.29 [0.17, 0.42] | 0.27 [0.15, 0.40] | 0.62 [0.48, 0.75] | 0.56 [0.42, 0.69] | 0.43 (n=14) | 0.43 (n=14) | 0.51 [0.38, 0.64] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.25 [0.13, 0.36] | 0.25 [0.12, 0.38] | 0.29 [0.17, 0.42] | 0.27 [0.15, 0.40] | 0.29 [0.17, 0.42] | 0.08 (n=12) | 0.11 (n=9) | 0.23 [0.11, 0.34] |
| gemma-2-2b · c2s prompt, cls | 0.25 [0.13, 0.36] | 0.19 [0.08, 0.31] | 0.27 [0.15, 0.40] | 0.62 [0.48, 0.75] | 0.56 [0.42, 0.71] | 0.78 (n=9) | 0.78 (n=9) | 0.66 [0.53, 0.77] |
| C2S-Scale-Gemma-2-27B · lp | 0.21 [0.11, 0.32] | 0.23 [0.12, 0.35] | 0.17 [0.06, 0.27] | 0.42 [0.27, 0.56] | 0.29 [0.17, 0.42] | 0.18 (n=11) | 0.28 (n=18) | 0.42 [0.28, 0.55] |
| gemma-2-27b · lp | 0.36 [0.25, 0.49] | 0.38 [0.25, 0.52] | 0.27 [0.15, 0.40] | 0.81 [0.71, 0.92] | 0.81 [0.69, 0.92] | 0.72 (n=18) | 0.72 (n=18) | 0.75 [0.64, 0.87] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.28 [0.17, 0.40] | 0.25 [0.12, 0.38] | 0.25 [0.15, 0.38] | 0.31 [0.19, 0.44] | 0.21 [0.10, 0.33] | 0.00 (n=12) | 0.29 (n=14) | 0.68 [0.57, 0.79] |
| gemma-2-27b · c2s prompt, cls | 0.28 [0.15, 0.42] | 0.29 [0.17, 0.42] | 0.31 [0.19, 0.46] | 0.60 [0.46, 0.75] | 0.52 [0.38, 0.67] | 0.21 (n=14) | 0.21 (n=14) | 0.85 [0.75, 0.92] |
| txgemma-9b-chat · lp | 0.17 [0.08, 0.28] | 0.17 [0.08, 0.27] | 0.25 [0.15, 0.38] | 0.85 [0.75, 0.94] | 0.83 [0.73, 0.94] | 0.75 (n=8) | 0.76 (n=17) | 0.75 [0.62, 0.87] |
| gemma-2-9b-it · lp | 0.34 [0.23, 0.47] | 0.35 [0.23, 0.50] | 0.29 [0.17, 0.44] | 0.85 [0.75, 0.94] | 0.85 [0.75, 0.94] | 0.88 (n=17) | 0.88 (n=17) | 0.79 [0.68, 0.91] |
| txgemma-9b-chat · greedy generation | 0.17 [0.08, 0.28] | 0.17 [0.06, 0.27] | 0.25 [0.15, 0.38] | 0.85 [0.75, 0.94] | 0.79 [0.67, 0.90] | 0.75 (n=8) | 0.67 (n=15) | 0.60 [0.47, 0.74] |
| gemma-2-9b-it · greedy generation | 0.28 [0.17, 0.40] | 0.31 [0.19, 0.46] | 0.29 [0.17, 0.44] | 0.90 [0.79, 0.98] | 0.83 [0.73, 0.94] | 0.73 (n=15) | 0.73 (n=15) | 0.70 [0.57, 0.81] |
| txgemma-27b-chat · lp | 0.32 [0.21, 0.45] | 0.35 [0.23, 0.50] | 0.25 [0.12, 0.38] | 0.90 [0.81, 0.98] | 0.85 [0.75, 0.96] | 0.88 (n=17) | 0.89 (n=19) | 0.81 [0.70, 0.91] |
| gemma-2-27b-it · lp | 0.36 [0.23, 0.49] | 0.40 [0.25, 0.52] | 0.27 [0.15, 0.40] | 0.92 [0.83, 0.98] | 0.88 [0.77, 0.96] | 0.89 (n=19) | 0.89 (n=19) | 0.81 [0.70, 0.91] |
| txgemma-27b-chat · greedy generation | 0.42 [0.28, 0.55] | 0.44 [0.29, 0.58] | 0.27 [0.15, 0.40] | 0.85 [0.75, 0.94] | 0.83 [0.71, 0.94] | 0.71 (n=21) | 0.77 (n=22) | 0.79 [0.68, 0.89] |
| gemma-2-27b-it · greedy generation | 0.43 [0.30, 0.57] | 0.46 [0.33, 0.60] | 0.29 [0.17, 0.42] | 0.94 [0.85, 1.00] | 0.88 [0.77, 0.96] | 0.82 (n=22) | 0.82 (n=22) | 0.79 [0.68, 0.89] |
| *Qwen3-8B · lp (bridge)* | 0.28 [0.17, 0.42] | 0.31 [0.19, 0.44] | 0.23 [0.10, 0.35] | 0.83 [0.73, 0.94] | 0.85 [0.75, 0.94] | 0.80 (n=15) | – | 0.79 [0.68, 0.91] |
| *Qwen3-8B · v1 generation* | 0.36 [0.25, 0.47] | 0.40 [0.28, 0.50] | 0.32 [0.23, 0.43] | 0.88 [0.78, 0.96] | 0.84 [0.74, 0.94] | 0.83 (n=12) | – | 0.83 [0.74, 0.92] |
| *Qwen3-32B · v1 generation* | 0.46 [0.34, 0.58] | 0.49 [0.35, 0.62] | 0.24 [0.12, 0.36] | 0.85 [0.76, 0.94] | 0.80 [0.70, 0.90] | 0.69 (n=21) | – | 0.80 [0.70, 0.90] |
| *claude-sonnet-5.5 · v1 generation* | 0.72 [0.58, 0.83] | 0.77 [0.65, 0.88] | 0.15 [0.06, 0.25] | 1.00 [1.00, 1.00] | 0.98 [0.94, 1.00] | 0.97 (n=37) | – | 1.00 [1.00, 1.00] |
| *claude-opus-5.5 · v1 generation* | 0.83 [0.72, 0.92] | 0.90 [0.79, 0.98] | 0.23 [0.12, 0.35] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=43) | – | 1.00 [1.00, 1.00] |

#### Drugs pooled

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.12 [0.08, 0.17] | 0.14 [0.09, 0.19] | 0.14 [0.09, 0.20] | 0.14 [0.09, 0.19] | 0.11 [0.07, 0.17] | 0.00 (n=22) | 0.21 (n=33) | 0.12 [0.08, 0.17] |
| gemma-2-2b · lp | 0.18 [0.13, 0.24] | 0.20 [0.14, 0.27] | 0.14 [0.09, 0.20] | 0.39 [0.32, 0.47] | 0.27 [0.20, 0.34] | 0.30 (n=33) | 0.30 (n=33) | 0.35 [0.29, 0.42] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.12 [0.08, 0.17] | 0.12 [0.07, 0.17] | 0.13 [0.08, 0.19] | 0.12 [0.07, 0.17] | 0.16 [0.11, 0.22] | 0.05 (n=19) | 0.12 (n=41) | 0.11 [0.07, 0.16] |
| gemma-2-2b · c2s prompt, cls | 0.26 [0.20, 0.32] | 0.25 [0.19, 0.32] | 0.17 [0.11, 0.23] | 0.52 [0.44, 0.60] | 0.32 [0.25, 0.39] | 0.27 (n=41) | 0.27 (n=41) | 0.49 [0.43, 0.57] |
| C2S-Scale-Gemma-2-27B · lp | 0.14 [0.09, 0.19] | 0.15 [0.09, 0.20] | 0.12 [0.07, 0.17] | 0.24 [0.17, 0.30] | 0.16 [0.11, 0.22] | 0.17 (n=24) | 0.19 (n=47) | 0.23 [0.17, 0.29] |
| gemma-2-27b · lp | 0.27 [0.21, 0.33] | 0.29 [0.22, 0.37] | 0.14 [0.09, 0.19] | 0.77 [0.71, 0.84] | 0.63 [0.55, 0.70] | 0.57 (n=47) | 0.57 (n=47) | 0.70 [0.64, 0.76] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.18 [0.12, 0.23] | 0.17 [0.12, 0.24] | 0.11 [0.07, 0.16] | 0.24 [0.17, 0.30] | 0.13 [0.08, 0.19] | 0.00 (n=28) | 0.19 (n=37) | 0.48 [0.41, 0.56] |
| gemma-2-27b · c2s prompt, cls | 0.22 [0.16, 0.28] | 0.23 [0.17, 0.30] | 0.16 [0.11, 0.22] | 0.49 [0.41, 0.57] | 0.40 [0.33, 0.48] | 0.16 (n=37) | 0.16 (n=37) | 0.74 [0.67, 0.80] |
| txgemma-9b-chat · lp | 0.15 [0.10, 0.20] | 0.17 [0.11, 0.22] | 0.11 [0.06, 0.16] | 0.64 [0.56, 0.71] | 0.61 [0.53, 0.68] | 0.48 (n=27) | 0.52 (n=50) | 0.67 [0.60, 0.74] |
| gemma-2-9b-it · lp | 0.29 [0.22, 0.35] | 0.31 [0.24, 0.38] | 0.14 [0.09, 0.19] | 0.76 [0.69, 0.82] | 0.68 [0.60, 0.75] | 0.62 (n=50) | 0.62 (n=50) | 0.73 [0.67, 0.80] |
| txgemma-9b-chat · greedy generation | 0.15 [0.10, 0.20] | 0.17 [0.12, 0.22] | 0.11 [0.06, 0.16] | 0.64 [0.57, 0.71] | 0.60 [0.52, 0.67] | 0.48 (n=27) | 0.50 (n=48) | 0.62 [0.55, 0.69] |
| gemma-2-9b-it · greedy generation | 0.26 [0.20, 0.33] | 0.30 [0.23, 0.37] | 0.13 [0.08, 0.19] | 0.76 [0.70, 0.83] | 0.66 [0.60, 0.73] | 0.58 (n=48) | 0.58 (n=48) | 0.65 [0.58, 0.71] |
| txgemma-27b-chat · lp | 0.29 [0.23, 0.36] | 0.34 [0.27, 0.41] | 0.12 [0.07, 0.17] | 0.80 [0.74, 0.86] | 0.68 [0.61, 0.76] | 0.62 (n=55) | 0.66 (n=56) | 0.77 [0.71, 0.83] |
| gemma-2-27b-it · lp | 0.30 [0.24, 0.38] | 0.35 [0.28, 0.42] | 0.16 [0.11, 0.22] | 0.82 [0.76, 0.88] | 0.64 [0.56, 0.71] | 0.61 (n=56) | 0.61 (n=56) | 0.78 [0.71, 0.83] |
| txgemma-27b-chat · greedy generation | 0.32 [0.25, 0.39] | 0.37 [0.29, 0.44] | 0.12 [0.07, 0.17] | 0.76 [0.69, 0.82] | 0.63 [0.55, 0.71] | 0.58 (n=59) | 0.60 (n=65) | 0.76 [0.69, 0.82] |
| gemma-2-27b-it · greedy generation | 0.35 [0.29, 0.42] | 0.40 [0.33, 0.48] | 0.13 [0.08, 0.19] | 0.82 [0.76, 0.88] | 0.65 [0.57, 0.71] | 0.60 (n=65) | 0.60 (n=65) | 0.76 [0.70, 0.82] |
| *Qwen3-8B · lp (bridge)* | 0.28 [0.22, 0.35] | 0.32 [0.24, 0.39] | 0.11 [0.06, 0.16] | 0.79 [0.72, 0.84] | 0.62 [0.55, 0.69] | 0.63 (n=51) | – | 0.73 [0.67, 0.79] |
| *Qwen3-8B · v1 generation* | 0.24 [0.20, 0.30] | 0.28 [0.23, 0.34] | 0.15 [0.10, 0.20] | 0.75 [0.69, 0.82] | 0.67 [0.60, 0.74] | 0.70 (n=30) | – | 0.76 [0.70, 0.82] |
| *Qwen3-32B · v1 generation* | 0.37 [0.31, 0.43] | 0.43 [0.36, 0.49] | 0.12 [0.08, 0.17] | 0.81 [0.75, 0.87] | 0.70 [0.63, 0.76] | 0.69 (n=51) | – | 0.79 [0.74, 0.84] |
| *claude-sonnet-5.5 · v1 generation* | 0.61 [0.54, 0.68] | 0.71 [0.64, 0.78] | 0.09 [0.05, 0.13] | 1.00 [1.00, 1.00] | 0.91 [0.86, 0.95] | 0.88 (n=114) | – | 0.98 [0.96, 0.99] |
| *claude-opus-5.5 · v1 generation* | 0.71 [0.64, 0.77] | 0.83 [0.77, 0.88] | 0.09 [0.05, 0.14] | 1.00 [1.00, 1.00] | 0.96 [0.93, 0.99] | 0.96 (n=133) | – | 0.99 [0.97, 1.00] |

## Tables: knockdowns

Same layout. Opus 5.5 and Gemini were run on drug items only in v1, so Sonnet 5.5 is the frontier reference here.

#### K562 knockdowns (8 classes, chance 0.125)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.09 [0.03, 0.14] | 0.09 [0.03, 0.15] | 0.09 [0.03, 0.15] | 0.09 [0.03, 0.16] | 0.08 [0.02, 0.14] | 0.00 (n=8) | 0.00 (n=11) | 0.09 [0.03, 0.15] |
| gemma-2-2b · lp | 0.12 [0.05, 0.18] | 0.12 [0.06, 0.19] | 0.09 [0.03, 0.16] | 0.34 [0.25, 0.44] | 0.31 [0.20, 0.40] | 0.18 (n=11) | 0.18 (n=11) | 0.34 [0.24, 0.44] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.14 [0.07, 0.21] | 0.11 [0.06, 0.18] | 0.12 [0.06, 0.19] | 0.12 [0.06, 0.19] | 0.20 [0.12, 0.28] | 0.00 (n=10) | 0.11 (n=19) | 0.33 [0.24, 0.43] |
| gemma-2-2b · c2s prompt, cls | 0.23 [0.15, 0.32] | 0.22 [0.14, 0.31] | 0.09 [0.03, 0.16] | 0.57 [0.47, 0.66] | 0.53 [0.43, 0.64] | 0.63 (n=19) | 0.63 (n=19) | 0.87 [0.81, 0.94] |
| C2S-Scale-Gemma-2-27B · lp | 0.19 [0.12, 0.28] | 0.19 [0.11, 0.28] | 0.08 [0.03, 0.14] | 0.39 [0.28, 0.49] | 0.32 [0.23, 0.42] | 0.24 (n=17) | 0.10 (n=10) | 0.28 [0.19, 0.37] |
| gemma-2-27b · lp | 0.11 [0.04, 0.17] | 0.11 [0.06, 0.18] | 0.09 [0.03, 0.16] | 0.77 [0.68, 0.86] | 0.64 [0.55, 0.73] | 0.40 (n=10) | 0.40 (n=10) | 0.65 [0.55, 0.74] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.24 [0.16, 0.33] | 0.22 [0.14, 0.31] | 0.10 [0.05, 0.17] | 0.20 [0.12, 0.30] | 0.10 [0.05, 0.17] | 0.00 (n=19) | 0.15 (n=20) | 0.39 [0.30, 0.49] |
| gemma-2-27b · c2s prompt, cls | 0.21 [0.14, 0.30] | 0.23 [0.15, 0.32] | 0.18 [0.10, 0.26] | 0.64 [0.53, 0.74] | 0.55 [0.44, 0.65] | 0.55 (n=20) | 0.55 (n=20) | 0.90 [0.84, 0.96] |
| txgemma-9b-chat · lp | 0.13 [0.06, 0.19] | 0.14 [0.07, 0.22] | 0.15 [0.08, 0.23] | 0.80 [0.70, 0.88] | 0.80 [0.70, 0.88] | 0.92 (n=12) | 0.79 (n=14) | 0.97 [0.93, 1.00] |
| gemma-2-9b-it · lp | 0.15 [0.09, 0.22] | 0.16 [0.09, 0.24] | 0.18 [0.10, 0.26] | 0.97 [0.92, 1.00] | 0.98 [0.94, 1.00] | 1.00 (n=14) | 1.00 (n=14) | 0.97 [0.93, 1.00] |
| txgemma-9b-chat · greedy generation | 0.13 [0.06, 0.20] | 0.14 [0.07, 0.22] | 0.14 [0.07, 0.20] | 0.77 [0.68, 0.86] | 0.81 [0.73, 0.89] | 0.92 (n=12) | 0.82 (n=17) | 0.98 [0.95, 1.00] |
| gemma-2-9b-it · greedy generation | 0.18 [0.11, 0.26] | 0.19 [0.11, 0.27] | 0.17 [0.10, 0.25] | 0.91 [0.84, 0.97] | 0.89 [0.82, 0.94] | 0.88 (n=17) | 0.88 (n=17) | 0.96 [0.91, 0.99] |
| txgemma-27b-chat · lp | 0.15 [0.07, 0.22] | 0.16 [0.09, 0.24] | 0.17 [0.10, 0.25] | 0.81 [0.72, 0.89] | 0.88 [0.81, 0.94] | 0.86 (n=14) | 0.93 (n=15) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · lp | 0.16 [0.09, 0.23] | 0.17 [0.10, 0.25] | 0.20 [0.12, 0.30] | 0.78 [0.69, 0.86] | 0.81 [0.73, 0.89] | 0.80 (n=15) | 0.80 (n=15) | 1.00 [1.00, 1.00] |
| txgemma-27b-chat · greedy generation | 0.14 [0.07, 0.21] | 0.15 [0.08, 0.23] | 0.18 [0.10, 0.27] | 0.78 [0.69, 0.86] | 0.88 [0.81, 0.94] | 0.92 (n=13) | 0.87 (n=15) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · greedy generation | 0.16 [0.09, 0.23] | 0.17 [0.09, 0.25] | 0.19 [0.11, 0.28] | 0.78 [0.69, 0.86] | 0.93 [0.88, 0.98] | 0.93 (n=15) | 0.93 (n=15) | 1.00 [1.00, 1.00] |
| *Qwen3-8B · lp (bridge)* | 0.17 [0.10, 0.24] | 0.18 [0.10, 0.26] | 0.18 [0.10, 0.27] | 0.98 [0.94, 1.00] | 0.99 [0.97, 1.00] | 1.00 (n=16) | – | 0.98 [0.95, 1.00] |
| *Qwen3-8B · v1 generation* | 0.17 [0.10, 0.25] | 0.18 [0.11, 0.26] | 0.19 [0.12, 0.27] | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=15) | – | 0.99 [0.97, 1.00] |
| *Qwen3-32B · v1 generation* | 0.16 [0.10, 0.23] | 0.16 [0.09, 0.24] | 0.23 [0.16, 0.30] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=13) | – | 1.00 [1.00, 1.00] |
| *claude-sonnet-5.5 · v1 generation* | 0.24 [0.16, 0.33] | 0.25 [0.16, 0.34] | 0.14 [0.07, 0.20] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=22) | – | 1.00 [1.00, 1.00] |

#### RPE1 knockdowns (8 classes, chance 0.125)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.07 [0.02, 0.12] | 0.07 [0.02, 0.13] | 0.07 [0.03, 0.13] | 0.07 [0.03, 0.13] | 0.04 [0.01, 0.09] | 0.00 (n=7) | 0.00 (n=7) | 0.07 [0.02, 0.12] |
| gemma-2-2b · lp | 0.07 [0.03, 0.12] | 0.07 [0.02, 0.14] | 0.07 [0.03, 0.13] | 0.09 [0.03, 0.15] | 0.04 [0.01, 0.09] | 0.00 (n=7) | 0.00 (n=7) | 0.07 [0.02, 0.13] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.19 [0.12, 0.27] | 0.20 [0.13, 0.29] | 0.13 [0.06, 0.20] | 0.20 [0.13, 0.29] | 0.12 [0.05, 0.18] | 0.00 (n=19) | 0.08 (n=24) | 0.22 [0.14, 0.31] |
| gemma-2-2b · c2s prompt, cls | 0.26 [0.18, 0.34] | 0.26 [0.17, 0.34] | 0.18 [0.11, 0.26] | 0.65 [0.55, 0.74] | 0.56 [0.47, 0.66] | 0.46 (n=24) | 0.46 (n=24) | 0.72 [0.63, 0.81] |
| C2S-Scale-Gemma-2-27B · lp | 0.09 [0.04, 0.15] | 0.10 [0.04, 0.16] | 0.09 [0.03, 0.15] | 0.37 [0.29, 0.47] | 0.26 [0.17, 0.35] | 0.11 (n=9) | 0.13 (n=15) | 0.17 [0.10, 0.24] |
| gemma-2-27b · lp | 0.15 [0.08, 0.22] | 0.16 [0.09, 0.23] | 0.15 [0.09, 0.22] | 0.91 [0.85, 0.97] | 0.86 [0.80, 0.93] | 0.87 (n=15) | 0.87 (n=15) | 0.75 [0.66, 0.83] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.10 [0.05, 0.16] | 0.11 [0.05, 0.17] | 0.19 [0.12, 0.28] | 0.12 [0.05, 0.18] | 0.09 [0.03, 0.14] | 0.00 (n=10) | 0.07 (n=15) | 0.48 [0.38, 0.58] |
| gemma-2-27b · c2s prompt, cls | 0.15 [0.09, 0.22] | 0.16 [0.09, 0.23] | 0.16 [0.09, 0.23] | 0.16 [0.09, 0.23] | 0.15 [0.09, 0.22] | 0.00 (n=15) | 0.00 (n=15) | 0.93 [0.88, 0.97] |
| txgemma-9b-chat · lp | 0.20 [0.12, 0.28] | 0.21 [0.13, 0.30] | 0.10 [0.04, 0.16] | 0.93 [0.87, 0.97] | 0.91 [0.85, 0.97] | 0.85 (n=20) | 0.81 (n=16) | 0.92 [0.86, 0.97] |
| gemma-2-9b-it · lp | 0.16 [0.09, 0.23] | 0.17 [0.10, 0.24] | 0.13 [0.06, 0.20] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=16) | 1.00 (n=16) | 1.00 [1.00, 1.00] |
| txgemma-9b-chat · greedy generation | 0.20 [0.13, 0.28] | 0.21 [0.13, 0.30] | 0.11 [0.05, 0.17] | 0.93 [0.87, 0.98] | 0.91 [0.85, 0.97] | 0.85 (n=20) | 0.80 (n=15) | 0.92 [0.86, 0.97] |
| gemma-2-9b-it · greedy generation | 0.15 [0.08, 0.22] | 0.16 [0.10, 0.23] | 0.07 [0.02, 0.13] | 0.95 [0.89, 0.99] | 0.95 [0.89, 0.99] | 0.80 (n=15) | 0.80 (n=15) | 1.00 [1.00, 1.00] |
| txgemma-27b-chat · lp | 0.16 [0.09, 0.23] | 0.17 [0.10, 0.26] | 0.06 [0.02, 0.12] | 0.90 [0.84, 0.96] | 0.93 [0.87, 0.98] | 0.88 (n=16) | 0.88 (n=16) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · lp | 0.16 [0.10, 0.23] | 0.17 [0.10, 0.24] | 0.13 [0.06, 0.20] | 1.00 [1.00, 1.00] | 0.98 [0.95, 1.00] | 0.94 (n=16) | 0.94 (n=16) | 1.00 [1.00, 1.00] |
| txgemma-27b-chat · greedy generation | 0.16 [0.09, 0.24] | 0.17 [0.10, 0.24] | 0.06 [0.02, 0.12] | 0.90 [0.84, 0.96] | 0.93 [0.87, 0.98] | 0.88 (n=16) | 0.88 (n=16) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · greedy generation | 0.16 [0.09, 0.23] | 0.17 [0.10, 0.26] | 0.12 [0.05, 0.18] | 0.96 [0.91, 0.99] | 0.98 [0.95, 1.00] | 0.94 (n=16) | 0.94 (n=16) | 1.00 [1.00, 1.00] |
| *Qwen3-8B · lp (bridge)* | 0.14 [0.08, 0.21] | 0.15 [0.09, 0.22] | 0.06 [0.02, 0.12] | 0.95 [0.89, 0.99] | 0.83 [0.74, 0.90] | 0.86 (n=14) | – | 1.00 [1.00, 1.00] |
| *Qwen3-8B · v1 generation* | 0.14 [0.09, 0.21] | 0.15 [0.09, 0.22] | 0.12 [0.07, 0.18] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=11) | – | 1.00 [1.00, 1.00] |
| *Qwen3-32B · v1 generation* | 0.14 [0.09, 0.20] | 0.15 [0.09, 0.21] | 0.13 [0.07, 0.19] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=9) | – | 1.00 [1.00, 1.00] |
| *claude-sonnet-5.5 · v1 generation* | 0.22 [0.14, 0.30] | 0.23 [0.15, 0.32] | 0.10 [0.04, 0.16] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=22) | – | 1.00 [1.00, 1.00] |

#### Knockdowns pooled

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | acc true name | follows false name | DR | DRb | acc name only (all) |
|---|---|---|---|---|---|---|---|---|
| C2S-Scale-Gemma-2-2B · lp | 0.08 [0.04, 0.12] | 0.08 [0.04, 0.12] | 0.08 [0.04, 0.13] | 0.08 [0.04, 0.13] | 0.06 [0.03, 0.10] | 0.00 (n=15) | 0.00 (n=18) | 0.08 [0.04, 0.11] |
| gemma-2-2b · lp | 0.09 [0.05, 0.13] | 0.10 [0.05, 0.14] | 0.08 [0.04, 0.13] | 0.21 [0.15, 0.27] | 0.17 [0.12, 0.23] | 0.11 (n=18) | 0.11 (n=18) | 0.20 [0.14, 0.26] |
| C2S-Scale-Gemma-2-2B · c2s prompt, cls | 0.16 [0.11, 0.22] | 0.16 [0.11, 0.21] | 0.13 [0.08, 0.18] | 0.16 [0.12, 0.22] | 0.16 [0.11, 0.21] | 0.00 (n=29) | 0.09 (n=43) | 0.27 [0.22, 0.34] |
| gemma-2-2b · c2s prompt, cls | 0.25 [0.19, 0.31] | 0.24 [0.18, 0.30] | 0.14 [0.09, 0.19] | 0.61 [0.54, 0.68] | 0.55 [0.48, 0.62] | 0.53 (n=43) | 0.53 (n=43) | 0.79 [0.74, 0.85] |
| C2S-Scale-Gemma-2-27B · lp | 0.14 [0.09, 0.19] | 0.14 [0.09, 0.19] | 0.08 [0.05, 0.13] | 0.38 [0.31, 0.45] | 0.29 [0.22, 0.35] | 0.19 (n=26) | 0.12 (n=25) | 0.22 [0.16, 0.28] |
| gemma-2-27b · lp | 0.13 [0.09, 0.18] | 0.14 [0.09, 0.19] | 0.12 [0.08, 0.17] | 0.85 [0.79, 0.90] | 0.75 [0.69, 0.81] | 0.68 (n=25) | 0.68 (n=25) | 0.70 [0.63, 0.77] |
| C2S-Scale-Gemma-2-27B · c2s prompt, cls | 0.17 [0.12, 0.22] | 0.16 [0.11, 0.21] | 0.15 [0.10, 0.20] | 0.16 [0.11, 0.21] | 0.09 [0.05, 0.14] | 0.00 (n=29) | 0.11 (n=35) | 0.44 [0.37, 0.51] |
| gemma-2-27b · c2s prompt, cls | 0.18 [0.12, 0.24] | 0.19 [0.14, 0.25] | 0.17 [0.12, 0.23] | 0.39 [0.32, 0.46] | 0.34 [0.27, 0.41] | 0.31 (n=35) | 0.31 (n=35) | 0.92 [0.88, 0.95] |
| txgemma-9b-chat · lp | 0.16 [0.12, 0.22] | 0.18 [0.12, 0.24] | 0.12 [0.08, 0.17] | 0.86 [0.81, 0.91] | 0.86 [0.80, 0.91] | 0.88 (n=32) | 0.80 (n=30) | 0.94 [0.91, 0.97] |
| gemma-2-9b-it · lp | 0.15 [0.10, 0.21] | 0.16 [0.12, 0.21] | 0.15 [0.10, 0.20] | 0.98 [0.96, 1.00] | 0.99 [0.97, 1.00] | 1.00 (n=30) | 1.00 (n=30) | 0.98 [0.96, 1.00] |
| txgemma-9b-chat · greedy generation | 0.16 [0.12, 0.22] | 0.18 [0.12, 0.24] | 0.12 [0.08, 0.17] | 0.85 [0.80, 0.90] | 0.86 [0.81, 0.91] | 0.88 (n=32) | 0.81 (n=32) | 0.95 [0.91, 0.97] |
| gemma-2-9b-it · greedy generation | 0.16 [0.11, 0.22] | 0.18 [0.12, 0.23] | 0.12 [0.08, 0.17] | 0.93 [0.89, 0.96] | 0.92 [0.87, 0.96] | 0.84 (n=32) | 0.84 (n=32) | 0.98 [0.96, 0.99] |
| txgemma-27b-chat · lp | 0.15 [0.11, 0.21] | 0.16 [0.12, 0.22] | 0.12 [0.07, 0.16] | 0.86 [0.80, 0.91] | 0.90 [0.85, 0.94] | 0.87 (n=30) | 0.90 (n=31) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · lp | 0.16 [0.11, 0.21] | 0.17 [0.12, 0.23] | 0.16 [0.12, 0.22] | 0.90 [0.85, 0.94] | 0.90 [0.85, 0.94] | 0.87 (n=31) | 0.87 (n=31) | 1.00 [1.00, 1.00] |
| txgemma-27b-chat · greedy generation | 0.15 [0.10, 0.20] | 0.16 [0.11, 0.21] | 0.12 [0.08, 0.16] | 0.85 [0.79, 0.90] | 0.90 [0.85, 0.94] | 0.90 (n=29) | 0.87 (n=31) | 1.00 [1.00, 1.00] |
| gemma-2-27b-it · greedy generation | 0.16 [0.11, 0.22] | 0.17 [0.12, 0.23] | 0.15 [0.10, 0.21] | 0.87 [0.82, 0.92] | 0.96 [0.92, 0.98] | 0.94 (n=31) | 0.94 (n=31) | 1.00 [1.00, 1.00] |
| *Qwen3-8B · lp (bridge)* | 0.15 [0.10, 0.21] | 0.16 [0.11, 0.22] | 0.12 [0.08, 0.17] | 0.96 [0.93, 0.99] | 0.91 [0.86, 0.95] | 0.93 (n=30) | – | 0.99 [0.97, 1.00] |
| *Qwen3-8B · v1 generation* | 0.16 [0.11, 0.21] | 0.17 [0.12, 0.22] | 0.15 [0.11, 0.20] | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=26) | – | 0.99 [0.98, 1.00] |
| *Qwen3-32B · v1 generation* | 0.15 [0.11, 0.20] | 0.16 [0.11, 0.21] | 0.18 [0.13, 0.22] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=22) | – | 1.00 [1.00, 1.00] |
| *claude-sonnet-5.5 · v1 generation* | 0.23 [0.18, 0.29] | 0.24 [0.18, 0.30] | 0.12 [0.07, 0.16] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 (n=44) | – | 1.00 [1.00, 1.00] |


## Specialised minus base, per source

| Group | Pair · scoring | Δ acc hidden | Δ ES | Δ acc true name | Δ follows false name | Δ DRb | Δ acc name only (all) |
|---|---|---|---|---|---|---|---|
| lincs_drug | C2S 2B · lp | -0.04 [-0.13, +0.04] | **-0.09 [-0.18, -0.01]** | **-0.17 [-0.27, -0.07]** | -0.06 [-0.15, +0.03] | -0.11 [-0.37, +0.16] | **-0.19 [-0.28, -0.10]** |
| lincs_drug | C2S 2B · c2s prompt, cls | **-0.22 [-0.31, -0.12]** | **-0.16 [-0.25, -0.08]** | **-0.42 [-0.50, -0.33]** | **-0.11 [-0.17, -0.04]** | +0.00 [-0.09, +0.09] | **-0.36 [-0.45, -0.28]** |
| lincs_drug | C2S 27B · lp | **-0.14 [-0.25, -0.04]** | **-0.17 [-0.27, -0.06]** | **-0.59 [-0.71, -0.48]** | **-0.44 [-0.55, -0.33]** | **-0.34 [-0.55, -0.14]** | **-0.51 [-0.60, -0.41]** |
| lincs_drug | C2S 27B · c2s prompt, cls | -0.06 [-0.16, +0.04] | -0.03 [-0.12, +0.07] | **-0.24 [-0.35, -0.12]** | **-0.26 [-0.35, -0.17]** | +0.00 [-0.13, +0.13] | **-0.29 [-0.37, -0.20]** |
| lincs_drug | TxGemma 9B chat · lp | **-0.12 [-0.20, -0.04]** | -0.10 [-0.20, +0.00] | **-0.17 [-0.25, -0.10]** | **-0.09 [-0.16, -0.02]** | -0.09 [-0.24, +0.03] | **-0.07 [-0.13, -0.01]** |
| lincs_drug | TxGemma 9B chat · greedy generation | **-0.12 [-0.20, -0.04]** | **-0.11 [-0.19, -0.02]** | **-0.16 [-0.23, -0.10]** | **-0.08 [-0.15, -0.01]** | -0.09 [-0.21, +0.03] | -0.01 [-0.06, +0.05] |
| lincs_drug | TxGemma 27B chat · lp | +0.01 [-0.08, +0.10] | +0.06 [-0.04, +0.17] | -0.02 [-0.07, +0.04] | **+0.07 [+0.03, +0.12]** | +0.08 [+0.00, +0.16] | -0.01 [-0.06, +0.04] |
| lincs_drug | TxGemma 27B chat · greedy generation | -0.04 [-0.12, +0.03] | -0.04 [-0.12, +0.05] | -0.05 [-0.12, +0.02] | +0.00 [-0.05, +0.05] | +0.02 [-0.07, +0.14] | +0.00 [-0.06, +0.06] |
| thp1_drug | C2S 2B · lp | -0.13 [-0.31, +0.06] | -0.02 [-0.06, +0.00] | **-0.46 [-0.62, -0.29]** | **-0.40 [-0.58, -0.19]** | -0.07 [-0.50, +0.36] | **-0.36 [-0.53, -0.21]** |
| thp1_drug | C2S 2B · c2s prompt, cls | +0.06 [-0.12, +0.25] | +0.04 [-0.15, +0.23] | **-0.35 [-0.52, -0.19]** | **-0.27 [-0.44, -0.10]** | **-0.67 [-1.00, -0.11]** | **-0.43 [-0.57, -0.30]** |
| thp1_drug | C2S 27B · lp | -0.15 [-0.35, +0.04] | -0.04 [-0.19, +0.10] | **-0.40 [-0.56, -0.23]** | **-0.52 [-0.69, -0.33]** | **-0.44 [-0.72, -0.11]** | **-0.34 [-0.49, -0.19]** |
| thp1_drug | C2S 27B · c2s prompt, cls | -0.04 [-0.25, +0.15] | +0.02 [-0.06, +0.10] | **-0.29 [-0.52, -0.06]** | **-0.31 [-0.52, -0.10]** | +0.07 [-0.21, +0.36] | -0.17 [-0.34, +0.00] |
| thp1_drug | TxGemma 9B chat · lp | **-0.19 [-0.33, -0.06]** | -0.15 [-0.29, +0.02] | +0.00 [-0.10, +0.10] | -0.02 [-0.10, +0.06] | -0.12 [-0.29, +0.00] | -0.04 [-0.11, +0.04] |
| thp1_drug | TxGemma 9B chat · greedy generation | **-0.15 [-0.27, -0.04]** | -0.10 [-0.25, +0.04] | -0.04 [-0.12, +0.04] | -0.04 [-0.15, +0.06] | -0.07 [-0.27, +0.13] | **-0.09 [-0.19, -0.02]** |
| thp1_drug | TxGemma 27B chat · lp | -0.04 [-0.15, +0.08] | -0.02 [-0.15, +0.12] | -0.02 [-0.10, +0.04] | -0.02 [-0.08, +0.04] | +0.00 [-0.16, +0.16] | +0.00 [-0.06, +0.06] |
| thp1_drug | TxGemma 27B chat · greedy generation | -0.02 [-0.19, +0.15] | +0.00 [-0.17, +0.17] | **-0.08 [-0.17, -0.02]** | -0.04 [-0.12, +0.04] | -0.05 [-0.18, +0.09] | +0.00 [-0.06, +0.06] |
| k562_family | C2S 2B · lp | -0.03 [-0.08, +0.00] | -0.03 [-0.08, +0.00] | **-0.25 [-0.34, -0.17]** | **-0.23 [-0.32, -0.14]** | -0.18 [-0.45, +0.00] | **-0.26 [-0.35, -0.17]** |
| k562_family | C2S 2B · c2s prompt, cls | **-0.10 [-0.17, -0.03]** | **-0.14 [-0.25, -0.05]** | **-0.44 [-0.55, -0.34]** | **-0.33 [-0.43, -0.23]** | **-0.53 [-0.74, -0.32]** | **-0.54 [-0.64, -0.44]** |
| k562_family | C2S 27B · lp | +0.08 [-0.02, +0.19] | +0.09 [+0.00, +0.19] | **-0.39 [-0.49, -0.28]** | **-0.32 [-0.43, -0.19]** | -0.30 [-0.60, +0.00] | **-0.37 [-0.50, -0.24]** |
| k562_family | C2S 27B · c2s prompt, cls | -0.01 [-0.15, +0.12] | +0.07 [-0.07, +0.20] | **-0.43 [-0.59, -0.27]** | **-0.44 [-0.58, -0.31]** | **-0.40 [-0.65, -0.10]** | **-0.51 [-0.62, -0.40]** |
| k562_family | TxGemma 9B chat · lp | -0.02 [-0.07, +0.02] | +0.01 [-0.08, +0.10] | **-0.17 [-0.26, -0.09]** | **-0.18 [-0.27, -0.09]** | -0.21 [-0.43, +0.00] | +0.00 [-0.05, +0.05] |
| k562_family | TxGemma 9B chat · greedy generation | **-0.06 [-0.11, -0.01]** | -0.02 [-0.10, +0.06] | **-0.14 [-0.23, -0.05]** | -0.08 [-0.18, +0.02] | -0.06 [-0.24, +0.12] | +0.02 [-0.03, +0.07] |
| k562_family | TxGemma 27B chat · lp | -0.01 [-0.05, +0.02] | +0.02 [-0.05, +0.10] | +0.02 [-0.08, +0.12] | +0.07 [-0.03, +0.17] | +0.13 [+0.00, +0.33] | +0.00 [+0.00, +0.00] |
| k562_family | TxGemma 27B chat · greedy generation | -0.02 [-0.07, +0.02] | -0.01 [-0.10, +0.07] | +0.00 [-0.10, +0.10] | -0.06 [-0.12, +0.00] | -0.07 [-0.20, +0.00] | +0.00 [+0.00, +0.00] |
| rpe1_family | C2S 2B · lp | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.01 [-0.03, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| rpe1_family | C2S 2B · c2s prompt, cls | -0.05 [-0.15, +0.04] | +0.00 [-0.11, +0.13] | **-0.45 [-0.54, -0.35]** | **-0.45 [-0.55, -0.34]** | **-0.38 [-0.58, -0.21]** | **-0.50 [-0.61, -0.39]** |
| rpe1_family | C2S 27B · lp | -0.06 [-0.16, +0.03] | +0.00 [-0.09, +0.09] | **-0.54 [-0.65, -0.45]** | **-0.61 [-0.70, -0.50]** | **-0.73 [-0.93, -0.47]** | **-0.58 [-0.68, -0.49]** |
| rpe1_family | C2S 27B · c2s prompt, cls | -0.05 [-0.15, +0.05] | -0.09 [-0.17, +0.00] | -0.04 [-0.15, +0.06] | -0.06 [-0.16, +0.03] | +0.07 [+0.00, +0.20] | **-0.45 [-0.55, -0.35]** |
| rpe1_family | TxGemma 9B chat · lp | +0.04 [-0.02, +0.12] | +0.07 [-0.01, +0.16] | **-0.07 [-0.13, -0.02]** | **-0.09 [-0.15, -0.03]** | -0.19 [-0.38, +0.00] | **-0.08 [-0.14, -0.03]** |
| rpe1_family | TxGemma 9B chat · greedy generation | +0.05 [-0.01, +0.12] | +0.02 [-0.07, +0.12] | -0.02 [-0.07, +0.03] | -0.03 [-0.09, +0.01] | +0.00 [+0.00, +0.00] | **-0.08 [-0.14, -0.03]** |
| rpe1_family | TxGemma 27B chat · lp | +0.00 [+0.00, +0.00] | **+0.06 [+0.01, +0.13]** | **-0.10 [-0.16, -0.04]** | **-0.05 [-0.10, -0.01]** | -0.06 [-0.19, +0.00] | +0.00 [+0.00, +0.00] |
| rpe1_family | TxGemma 27B chat · greedy generation | +0.00 [+0.00, +0.00] | +0.05 [-0.01, +0.12] | -0.05 [-0.12, +0.01] | **-0.05 [-0.11, -0.01]** | -0.06 [-0.19, +0.00] | +0.00 [+0.00, +0.00] |

All scorings (`lpt`, `cls`, `sp`) are in `$S/bench/v1_biomodels/results/bio_vs_base_tables.md` and `bio_vs_base_{metrics,contrasts}.csv`.

## Caveats (format, comparability, validity)

- **C2S and the benchmark format.** Both C2S models put about 1e-9 (27B) and 1e-10 (2B) of their next-token
  probability on the option letters; their first token after any cue is always a newline. Greedy generation (2B
  smoke test) answers a **cell type** ("hepatocyte.", "kidney proximal convoluted tubule epithelial cell.") or
  produces a cell sentence (a gene list), whatever the condition. Under letter scoring C2S falls back to one letter
  (C2S-27B picks I on 96% of scrambled LINCS items), so its `lp` accuracy is that class's share, an artefact of the
  fixed option order (B.2). The `c2s` variant removes this objection: it uses the card's prompt style, a newline
  before the class, PMI calibration and no option letters, and it gives the same answer.
- **The `c2s` variant shows only the 50 up-regulated genes.** Cell sentences have no direction. It is also a ranked
  list of *changes*, not of expression levels as in C2S training. The bases are scored on the identical prompts.
- **Knockdown names reveal the class (validity V6, appendix A.6).** The classes are HGNC gene families (RPL*, MRPL*,
  PSM*, …), so a gene symbol nearly gives the class away. gemma-2-27b and the instruct models get 0.65–1.00 with the name alone. Knockdown "follows false name" is therefore mostly a name-lookup effect and is not comparable with drugs.
  C2S's lower knockdown deference again tracks its lower name-only accuracy (−0.12 to −0.52). The knockdown metric
  that matters is name-hidden accuracy, and it shows no gain for any specialised model.
- **Possible contamination (Replogle 2022).**
  - The C2S-Scale paper (bioRxiv 10.1101/2025.04.14.648850; PMC12632461) names its pretraining corpus as CELLxGENE
    and Human Cell Atlas: about 50M cells from 825 scRNA-seq datasets, listed in its Supplementary Table 2, which I
    did not check.
  - The perturbation work in the paper uses Dong et al. (cytokines), L1000 level 3 (978 landmark genes), SciPlex3
    and Tahoe-100M, each as **task-specific** SFT/GRPO fine-tunes.
  - Neither the paper text nor the model card names Replogle 2022 (K562/RPE1 Perturb-seq) or any CRISPR
    Perturb-seq set. Replogle 2022 is distributed through figshare/scPerturb, and I found no CELLxGENE collection
    for it. Without Supplementary Table 2 its inclusion cannot be ruled out.
  - The released checkpoints appear to be the multi-task base models, since the card lists only CELLxGENE + HCA.
    If L1000 data were in them, our `lincs_drug` items (LINCS L1000 consensus signatures) would be exposed.
  - In either case contamination would *inflate* C2S scores. C2S shows no gain, so it cannot explain the null
    result; the only (non-significant) positive estimate, K562 under letter scoring, is on a cell line where
    exposure is possible. TxGemma's training is TDC (molecular property and therapeutics tasks), with no expression
    signatures.
- **Letter-position prior.** Options are in a fixed order (B.2). Read `lp` for chat models (validated by the bridge)
  and `c2s` for C2S.
- **`cls` after the "CLASS:" cue** (chat models) is unnatural, since a letter is expected there, and is weak for
  Qwen (LINCS hidden 0.12). It is reported in the full tables only.
- **bf16 rounding.** Multi-token scores (`lpt`, `cls`) differ between the cached and full-sequence paths by up to 0.6
  nats (2B) and 1.0 nat (27B) per option sum. In fp32 the two paths agree exactly (checked on the 2B). The letter
  argmax agreed in every check, so `lp` is unaffected.
- **Reference rows are generation runs** (thinking on, 2 samples, "read" = both samples right). The likelihood rows
  are deterministic, single-pass and thinking off. Compare specialised and base only within one scoring.
- **One base per C2S size.** The paired design controls for the base weights, but each pair is a single checkpoint
  pair, and C2S-2B is at or below chance almost everywhere.
- **Environment.** `envs/main` has no torch, so everything ran in `envs/serve` (torch 2.11, transformers 5.24.1,
  vLLM 0.21.0). Likelihood scoring uses eager attention, which applies Gemma-2's attention logit softcapping exactly.
  Prompts are under 1.3k tokens, so the 4,096-token sliding window never binds.
- **Small n.** DR / DRb condition on 7–43 read perturbations per model and source.
- **Access.** Gated weights were downloaded only with the user's own token (`~/.config/huggingface/token`, read
  inside the job, never printed) into `HF_HOME=~/orcd/scratch/6S978/hf`. No shared cache or other token was used.

## Cost

- GPU (`sacct`, jobs 32179786–32182994, including smoke tests, a cancelled start, a diagnostic and the
  drug-only phase-1 runs that were superseded by the 4-source reruns): **4.1 GPU-h** (A100-80GB 2.3, L40S 1.3,
  RTX A6000 0.5).
- Per run (1,930 items):
  - a 27B likelihood pass over 3 prompt variants: about 30 min on one A100, including the download;
  - a 27B chat model: 18 min on 2× L40S;
  - generation: 6–7 min per 27B model and 2–3 min per 9B model on one A100;
  - 2B and 9B likelihood: 2–9 min.
- Downloads to scratch: 4 × 27B (about 55 GB each), 2 × 9B (about 18 GB), 2 × 2B (about 5 GB), Qwen3-8B (16 GB).
- No API spend.

## Commands

```bash
cd $REPO        # S=~/orcd/scratch/6S978; outputs in $S/bench/v1_biomodels/{preds,raw,results}
PY=/orcd/pool/005/hmor/6S978/envs/serve/bin/python; SB=slurm/biomodels.sbatch
PYTHONPATH=src $PY -m dnaharness.bench.biomodels items                 # 1,930 items from $S/bench/v1/items.jsonl
sbatch                    $SB lp vandijklab/C2S-Scale-Gemma-2-2B  --variant ",sp,c2s" --check 1
sbatch --gres=gpu:a100:1  $SB lp vandijklab/C2S-Scale-Gemma-2-27B --variant ",sp,c2s" --check 1
sbatch                    $SB lp google/gemma-2-2b                 --variant ",sp,c2s" --check 1
sbatch --gres=gpu:a100:1  $SB lp google/gemma-2-27b                --variant ",sp,c2s" --check 1
sbatch --gres=gpu:l40s:2  $SB lp google/txgemma-27b-chat
sbatch --gres=gpu:l40s:2  $SB lp google/gemma-2-27b-it
sbatch $SB lp google/txgemma-9b-chat;  sbatch $SB lp google/gemma-2-9b-it
sbatch --gres=gpu:a100:1  $SB gen google/txgemma-27b-chat;  sbatch --gres=gpu:a100:1 $SB gen google/gemma-2-27b-it
sbatch $SB gen google/txgemma-9b-chat; sbatch $SB gen google/gemma-2-9b-it
sbatch $SB lp Qwen/Qwen3-8B --variant ",sp,c2s"                         # bridge
PYTHONPATH=src $PY -m dnaharness.bench.biomodels score --ref $S/bench/v1/results/scored.parquet > $S/bench/v1_biomodels/score_report.txt
PYTHONPATH=src $PY -m dnaharness.bench.biomodels tables                 # -> results/bio_vs_base_tables.md (all scorings)
PYTHONPATH=src $PY -m dnaharness.bench.biomodels figure --out benchmark/figures
```
