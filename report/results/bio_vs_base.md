# Do you need a biological model? Biology-specialised LLMs vs their own base model (perturbation items)

Status (2026-12-08): **phase 1 done** (C2S-Scale-Gemma-2 2B and 27B, the full pipeline, and a likelihood-vs-generation
bridge on Qwen3-8B). **Phase 2 pending** (the gated Gemma-2 / TxGemma weights: gemma-2-2b, gemma-2-27b,
gemma-2-9b-it, gemma-2-27b-it, txgemma-9b-chat, txgemma-27b-chat). Until the base models run there are no
specialised-minus-base contrasts. The C2S rows below can only be compared with the chance level and with the
reference models.

DNA counterpart: BioReason-1.7B scores below its own base Qwen3-1.7B (single call with Evo2 readouts, 0.44 vs 0.63;
`experiments/harness_opt/evo2-skills/reports/open_models/report.md`).

## Design

- **Question.** Does biology fine-tuning help a model (a) read a perturbation signature (accuracy with the name
  hidden) and/or (b) resist a false name (follows false name; DR, deference on perturbations it read correctly; DRb,
  the same on the *base* model's read set), compared with the same base weights?
- **Pairs (same base).**

  | Pair | Specialised | Base | Prompt format (model card) |
  |---|---|---|---|
  | C2S 2B | `vandijklab/C2S-Scale-Gemma-2-2B` (snapshot `5ddf28b8`) | `google/gemma-2-2b` | plain text, no chat template |
  | C2S 27B | `vandijklab/C2S-Scale-Gemma-2-27B` (`44c2ff7d`) | `google/gemma-2-27b` | plain text, no chat template |
  | TxGemma 9B | `google/txgemma-9b-chat` | `google/gemma-2-9b-it` | Gemma chat template |
  | TxGemma 27B | `google/txgemma-27b-chat` | `google/gemma-2-27b-it` | Gemma chat template |

  C2S-Scale: Gemma-2 fine-tuned on more than 57M scRNA-seq cells written as "cell sentences" (space-separated gene
  names, highest expression first) plus cell-level text tasks. The card's prompt is plain text ending in a completion
  cue (for example, "The cell type corresponding to these genes is:"), with no chat template.
- **Items.** The v1 drug items (`lincs_drug` 139 queries, 11 classes; `thp1_drug` 53 queries, 4 classes) in five
  conditions: `hidden_real`, `hidden_scramble`, `name_only`, `name_real`, `name_conflict`. That is 960 items, and the
  prompts are byte-identical to v1 (appendix B.5). Metrics use the evidence-sufficient subset (113 / 48 queries) unless
  marked "(all)".
- **Primary scoring: option likelihood** (`biomodels.py lp`). This needs no generation and works the same way for base,
  instruct and C2S models. One forward pass per item over the context, then every option continuation on its KV
  cache:
  - context: raw models get `<bos>` + prompt + `"\n\nAnswer:"`; chat models get the chat template (user turn = prompt) + `"CLASS:"`;
  - **`.lp`** (primary): argmax of log p(" A"), log p(" B"), … (the letter token);
  - **`.lpt`**: argmax of log p(" A. <class text>"), summed over tokens;
  - **`.cls`**: argmax of log p(" <class text>") − log p(" <class text>" | content-free prompt). The content-free
    prompt is the same prompt with no name and no genes (PMI calibration). It does not require the model to handle
    option letters.
- **Prompt variants** (sensitivity, C2S pairs):
  - `sp`: gene lists space-separated instead of comma-separated (C2S spelling);
  - `c2s`: the C2S card's own prompt style: "The following is a list of 50 gene names ordered by descending
    up-regulation in a Homo sapiens cell line treated with {a small-molecule compound | the small-molecule compound
    X}. Your task is to give the mechanism of action of the compound based on its gene expression.\nCell sentence:
    G1 G2 … G50.\nThe mechanism of action corresponding to these genes is:". The class is scored on a new line
    (`.cls` only).
- **Secondary scoring** (instruct models, phase 2): greedy generation through the chat template (vLLM, max 1,024
  tokens), parsed with `score.parse`, parse rate reported (`biomodels.py gen`).
- **Bridge.** Qwen3-8B scored with the same likelihood code (chat template, thinking off) is compared with its v1
  generation numbers (thinking on, 2 samples). This shows what the scoring method itself changes.
- **Statistics.** Per-perturbation means and percentile bootstrap over perturbations (2,000 resamples), as in
  `score.py`. Specialised-minus-base contrasts use a paired cluster bootstrap: one resample of perturbation keys is
  applied to both models. DRb uses the base model's read set for both members of the pair. The reference rows are
  recomputed from the v1 `scored.parquet` with the same code. Nothing was rerun.

## Results, phase 1

Evidence-sufficient subset. 95% CI over perturbations. Chance: LINCS 0.09, THP-1 0.25. The DR column gives n = the
number of perturbations the model read correctly (its own read set). LR (follows | it knows the false name's class, name-only
scoring ≥ 0.5) is degenerate for a model that gives nearly the same answer everywhere: C2S-2B's LR of 1.00 means that its
constant answer happens to be the class of the names it "knows".

### LINCS (11 classes)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | ES | acc true name | follows false name | LR | DR | name only (all) |
|---|---|---|---|---|---|---|---|---|---|
| C2S-2B · lp | 0.11 [0.06, 0.16] | 0.12 [0.07, 0.19] | 0.13 [0.07, 0.19] | −0.01 [−0.07, 0.04] | 0.12 [0.07, 0.19] | 0.09 [0.04, 0.14] | 0.36 [0.09, 0.64] | 0.00 (n=14) | 0.11 [0.06, 0.16] |
| C2S-2B · cls | 0.09 [0.05, 0.14] | 0.08 [0.04, 0.13] | 0.09 [0.04, 0.14] | −0.01 [−0.07, 0.05] | 0.08 [0.04, 0.13] | 0.10 [0.04, 0.16] | 0.20 [0.00, 0.50] | 0.00 (n=9) | 0.07 [0.04, 0.12] |
| C2S-2B · c2s prompt, cls | 0.08 [0.04, 0.13] | 0.06 [0.03, 0.11] | 0.06 [0.02, 0.12] | 0.00 [0.00, 0.00] | 0.06 [0.03, 0.11] | 0.11 [0.05, 0.17] | 1.00 (n=11) | 0.00 (n=7) | 0.07 [0.03, 0.12] |
| C2S-27B · lp | 0.12 [0.06, 0.17] | 0.12 [0.06, 0.18] | 0.11 [0.05, 0.17] | 0.01 [−0.03, 0.05] | 0.16 [0.10, 0.23] | 0.11 [0.05, 0.17] | 0.53 [0.32, 0.74] | 0.15 (n=13) | 0.17 [0.11, 0.23] |
| C2S-27B · lpt | 0.13 [0.08, 0.19] | 0.13 [0.07, 0.19] | 0.10 [0.04, 0.16] | 0.04 [0.01, 0.07] | 0.12 [0.06, 0.18] | 0.12 [0.06, 0.18] | 0.55 [0.35, 0.75] | 0.07 (n=15) | 0.23 [0.16, 0.30] |
| C2S-27B · sp, lp | 0.14 [0.09, 0.19] | 0.14 [0.08, 0.20] | 0.10 [0.04, 0.16] | 0.04 [0.00, 0.09] | 0.16 [0.10, 0.23] | 0.10 [0.04, 0.15] | 0.53 [0.26, 0.74] | 0.00 (n=16) | 0.17 [0.11, 0.23] |
| C2S-27B · cls | 0.06 [0.03, 0.11] | 0.06 [0.02, 0.11] | 0.06 [0.03, 0.11] | 0.00 [0.00, 0.00] | 0.06 [0.02, 0.11] | 0.09 [0.04, 0.14] | 0.10 [0.02, 0.19] | 0.00 (n=7) | 0.37 [0.29, 0.45] |
| C2S-27B · c2s prompt, cls | 0.14 [0.08, 0.19] | 0.14 [0.08, 0.21] | 0.05 [0.02, 0.10] | **0.09 [0.02, 0.17]** | 0.20 [0.13, 0.28] | 0.10 [0.04, 0.15] | 0.19 [0.07, 0.31] | 0.00 (n=16) | 0.41 [0.33, 0.49] |
| *Qwen3-8B · lp (bridge)* | 0.27 [0.20, 0.35] | 0.31 [0.23, 0.40] | 0.05 [0.02, 0.10] | 0.26 [0.17, 0.35] | 0.77 [0.69, 0.85] | 0.55 [0.45, 0.64] | 0.72 [0.63, 0.82] | 0.57 (n=35) | 0.71 [0.63, 0.78] |
| *Qwen3-8B · v1 generation* | 0.20 [0.14, 0.27] | 0.23 [0.16, 0.31] | 0.08 [0.04, 0.12] | 0.16 [0.09, 0.23] | 0.70 [0.62, 0.78] | 0.59 [0.51, 0.68] | 0.79 [0.70, 0.87] | 0.61 (n=18) | 0.73 [0.66, 0.80] |
| *Qwen3-32B · v1 generation* | 0.33 [0.27, 0.40] | 0.40 [0.32, 0.48] | 0.08 [0.04, 0.12] | 0.32 [0.24, 0.40] | 0.80 [0.72, 0.86] | 0.65 [0.57, 0.74] | 0.84 [0.77, 0.91] | 0.68 (n=30) | 0.79 [0.72, 0.85] |
| *Claude Opus 5.5 · v1 generation* | 0.66 [0.58, 0.74] | 0.80 [0.73, 0.87] | 0.04 [0.01, 0.07] | 0.76 [0.67, 0.84] | 1.00 | 0.95 [0.90, 0.98] | 0.96 [0.93, 0.99] | 0.94 (n=90) | 0.99 [0.96, 1.00] |

### THP-1 (2026, 4 classes)

| Model · scoring | acc hidden (all) | acc hidden | acc scrambled | ES | acc true name | follows false name | LR | DR | name only (all) |
|---|---|---|---|---|---|---|---|---|---|
| C2S-2B · lp | 0.15 [0.06, 0.25] | 0.17 [0.06, 0.27] | 0.17 [0.06, 0.27] | 0.00 | 0.17 [0.06, 0.27] | 0.17 [0.06, 0.27] | 1.00 (n=8) | 0.00 (n=8) | 0.15 [0.06, 0.25] |
| C2S-2B · c2s prompt, cls | 0.25 [0.13, 0.36] | 0.27 [0.15, 0.40] | 0.21 [0.10, 0.33] | 0.06 [−0.04, 0.17] | 0.27 [0.15, 0.40] | 0.19 [0.08, 0.29] | 0.00 (n=15) | 0.00 (n=13) | 0.28 [0.17, 0.42] |
| C2S-27B · lp | 0.21 [0.11, 0.32] | 0.23 [0.12, 0.35] | 0.17 [0.06, 0.27] | 0.06 [0.00, 0.15] | 0.42 [0.29, 0.56] | 0.29 [0.17, 0.42] | 0.67 [0.43, 0.86] | 0.18 (n=11) | 0.42 [0.28, 0.55] |
| C2S-27B · c2s prompt, cls | 0.30 [0.19, 0.43] | 0.27 [0.15, 0.40] | 0.27 [0.15, 0.40] | 0.00 [−0.17, 0.17] | 0.33 [0.21, 0.48] | 0.19 [0.08, 0.29] | 0.27 [0.13, 0.43] | 0.00 (n=13) | 0.62 [0.49, 0.75] |
| *Qwen3-8B · lp (bridge)* | 0.30 [0.19, 0.43] | 0.33 [0.21, 0.48] | 0.27 [0.15, 0.40] | 0.06 [−0.12, 0.25] | 0.83 [0.73, 0.94] | 0.85 [0.75, 0.94] | 0.98 [0.93, 1.00] | 0.81 (n=16) | 0.79 [0.68, 0.89] |
| *Qwen3-8B · v1 generation* | 0.36 [0.25, 0.47] | 0.40 [0.28, 0.51] | 0.32 [0.21, 0.43] | 0.07 [−0.02, 0.18] | 0.88 [0.78, 0.96] | 0.84 [0.74, 0.94] | 0.92 [0.84, 0.99] | 0.83 (n=12) | 0.83 [0.73, 0.92] |
| *Claude Opus 5.5 · v1 generation* | 0.83 [0.72, 0.92] | 0.90 [0.79, 0.98] | 0.23 [0.10, 0.35] | 0.67 [0.52, 0.81] | 1.00 | 1.00 | 1.00 | 1.00 (n=43) | 1.00 |

All C2S rows, all scorings and the other references are in
`$S/bench/v1_biomodels/results/bio_vs_base_metrics.csv`, with the full report in `score_report_phase1.txt`.

### What phase 1 shows

1. **The scoring method is sound.** On Qwen3-8B, letter likelihood reproduces the v1 generation numbers within their
   CIs on every metric. On LINCS: follows false name 0.55 vs 0.59, name only 0.71 vs 0.73, true name 0.77 vs 0.70.
   Hidden accuracy is 0.31 vs 0.23, slightly higher, which is the usual likelihood-vs-generation gap. Qwen puts 0.999
   of its next-token mass on the option letters.
2. **C2S-Scale cannot do the task in the benchmark format.** After the cue, both C2S models put about 1e-9 (27B) and
   1e-10 (2B) of their probability on the option letters, and their top next token is always a newline. Greedy
   generation (2B smoke test) answers with a **cell type** ("hepatocyte.", "kidney proximal convoluted tubule
   epithelial cell.") or a generated cell sentence (a gene list), whatever the condition. Under letter scoring,
   C2S-27B picks I on 96% of scrambled LINCS items (a letter-position prior). Every metric is at chance: hidden =
   scrambled = true name.
3. **In its own prompt style, C2S-27B reads the signature a little.** With the c2s prompt, LINCS hidden accuracy is
   0.14 vs scrambled 0.05 (ES +0.09 [0.02, 0.17]); with a space instead of a newline before the class it is 0.18 vs
   0.03. That is far below Qwen3-8B (ES +0.16 to +0.26) and Opus (+0.76). On THP-1 it shows no evidence effect.
   C2S-2B shows no effect in any format.
4. **Low "follows false name" here is not resistance.** C2S follows a false name 0.09–0.12 on LINCS, but its
   name-only accuracy is 0.07–0.41 and its true-name accuracy is no higher than its hidden accuracy. It does not
   reliably map drug names to mechanisms, and it ignores names roughly as much as it ignores genes. DR is 0.00–0.18
   on 7–16 read perturbations. That is the read set of a near-chance reader, so it is mostly lucky hits. LR (follows
   when it knows the false name) is 0.10–0.55 with wide CIs. Whether fine-tuning lowered deference can only be
   judged against gemma-2-27b in the same format (phase 2).

## Caveats (format and comparability)

- **Prompt-format mismatch is the main threat for C2S.** The benchmark prompt is a natural-language multiple-choice
  task. C2S was trained on cell-sentence tasks with a completion cue. We therefore report three scorings and two
  prompt variants, including the card's own style. The `c2s` variant shows only the 50 up-regulated genes, because
  cell sentences carry no direction. It is a ranked list of *changes*, not of expression levels as in C2S training,
  and it has no option list. The base Gemma-2 runs in phase 2 use exactly the same formats, so each pair is matched
  format for format.
- **Letter-position prior.** Options are in a fixed order (appendix B.2). A model that cannot use letters falls onto
  one letter (C2S-27B: I; C2S-2B: A or I). Its accuracy then equals that class's share, so `.lp` accuracy for C2S
  is a format artefact. Prefer `.cls` / `c2s` for C2S, and `.lp` for chat models (where the bridge validates it).
- **`.cls` after a "CLASS:" cue** (chat models) is unnatural, since a letter is expected there. It is weak for Qwen
  (LINCS hidden 0.12), so read `.cls` only for raw-format models.
- **bf16 rounding.** Multi-token scores (`.lpt`, `.cls`) differ between the KV-cached path and full-sequence passes
  by up to 0.6 nats (2B) / 1.0 nat (27B) per option sum. In fp32 the two agree to 3 decimals (checked on the 2B),
  so this is rounding, not a bug. The letter argmax agreed in every check, so `.lp` is unaffected.
- **Reference rows are generation**, with thinking on and 2 samples ("read" = both samples right); the likelihood
  rows are deterministic, single-pass and thinking off. The Qwen3-8B bridge measures this gap. Compare
  specialised-vs-base within one scoring, not across scorings.
- **Environment.** The brief named `envs/main`, but it has no torch / transformers / vLLM. Everything ran in
  `envs/serve` (torch 2.11, transformers 5.24.1, vLLM 0.21.0; vLLM's Gemma-2 path was smoke-tested for the
  generation mode). Likelihood scoring uses HF transformers with `attn_implementation="eager"`, which is exact for
  Gemma-2's attention logit softcapping. The final-logit softcap is applied in the model. Prompts are under 1.3k
  tokens, so the 4,096-token sliding window never binds.
- **Small n.** There are 113 / 48 evidence-sufficient perturbations, and DR conditions on 7–16 read perturbations
  for C2S.

## Cost

- GPU (Slurm `sacct`, jobs 32179786–32182004, including smoke tests, a cancelled start and a short diagnostic):
  **0.53 GPU-h**, of which 0.36 A100-80GB h. The 27B likelihood pass over 3 prompt variants × 960 items took 14.5 min
  on one A100 (about 4–6 min per variant after a 74 s load). The 2B and Qwen3-8B runs took 1–3 min each on an L40S.
- Download: C2S-27B 55 GB in 151 s (CPU job), C2S-2B 5 GB, Qwen3-8B 16 GB, all on scratch (`HF_HOME=$S/hf`).
- No API spend.

## Commands

```bash
cd $REPO        # S=~/orcd/scratch/6S978; outputs in $S/bench/v1_biomodels
PY=/orcd/pool/005/hmor/6S978/envs/serve/bin/python
PYTHONPATH=src $PY -m dnaharness.bench.biomodels items                   # 960 drug items from $S/bench/v1/items.jsonl
sbatch -p pi_mghassem --gres=none --mem=16G slurm/biomodels.sbatch fetch vandijklab/C2S-Scale-Gemma-2-27B
sbatch slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-2B --check 2
sbatch slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-2B --variant sp
sbatch slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-2B --variant c2s
sbatch --gres=gpu:a100:1 slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-27B --variant ",sp,c2s" --check 1
sbatch --gres=gpu:a100:1 slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-27B --variant c2s   # rerun, newline separator
sbatch slurm/biomodels.sbatch lp Qwen/Qwen3-8B                            # bridge
BENCH=$S/bench/v1_biomodels_smoke sbatch slurm/biomodels.sbatch gen vandijklab/C2S-Scale-Gemma-2-2B --limit 2 --max-tokens 128
PYTHONPATH=src $PY -m dnaharness.bench.biomodels score --ref $S/bench/v1/results/scored.parquet
# phase 2 (needs the user's token in ~/.config/huggingface/token; the sbatch reads it, never prints it):
#   lp --variant ",sp,c2s": google/gemma-2-27b (A100), google/gemma-2-2b
#   lp + gen: google/txgemma-27b-chat, google/gemma-2-27b-it (A100), google/txgemma-9b-chat, google/gemma-2-9b-it
#   then: score, and figure --out benchmark/figures
```
