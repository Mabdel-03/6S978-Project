# BioMirage survey: which task leaves the most exploitable biological signal unused?

Started 2026-11-26. Goal: rebuild every task studied in Fang et al. 2026 (BioMirage, arXiv 2610.00898)
and Fesser et al. 2026 (bio-posttrain, arXiv 2606.16517) as Harbor tasks, run BioMirage's input-use
experiments on the released models, and rank the tasks by:

- **(A) unused input.** How little the model's answer depends on the biological input: wt minus shuffled,
  flip rate, and evidence-conflict preference.
- **(B) exploitable signal.** How much task signal the biological input carries that the text does not
  already give, and that the model does not capture.

The target is a task where a biological reasoning model receives a biological input that clearly carries
task-relevant signal beyond its text, and the model does not use that signal. A method that raises input
utilization then has a measurable gap to close.

## Task inventory

| Family (`bm-<family>`) | Paper | Model(s) | Biological input (encoder) | Text inputs | Task / metric |
|---|---|---|---|---|---|
| `kegg` (existing `kegg-dx`) | both | BioReason SFT/RL (Qwen3-1.7B) | ref+var DNA (Evo2-1B) | chromosome, pathway network, genes | disease (37 labels) / acc |
| `chatnt` | Fang | ChatNT (Vicuna-7B) | DNA (NT-v2 500M, Perceiver 64 tok) | task question only | splice donor / acceptor / TATA, + the other NT tasks / acc, MCC |
| `goprot` | Fang, Fesser | BioReason-Pro RL/SFT (Qwen3-4B); Fesser protein LoRA | protein (ESM3-sm) | organism, InterPro, GO-GPT speculations | GO terms / CAFA F_max; 3 within-family properties / AUROC |
| `prot2text` | Fang | Prot2Text-V2-11B | protein (ESM2-3B) | protein name, taxon | description / BioBERT BERTScore |
| `c2s` | Fang | C2S-Scale Gemma-2 2B / 27B | cell sentence (top-1,000 genes, as text) | atlas label list | cell type / acc |
| `cellwhisperer` | Fang | CellWhisperer (Mistral-7B LLaVA) | transcriptome (Geneformer, CLIP, 8 tok) | top-1,000 gene text (optional) | cell type / perplexity quantile, choice acc |
| `medea` | Fesser | bio-posttrain RNA SFT (Qwen3-1.7B, Gemma4-E2B) | 5 candidate genes (TranscriptFormer, 2,048-d) | disease, cell type, 5 gene names | target gene (1 of 5) / acc; ID vs hepatoblastoma OOD |

## Contract every family follows (code in `src/dnaharness/bm/`)

1. **Source data and manifest.** `R/bm/<family>/` (R = `configs/paths.yaml` root) holds raw downloads, a
   `manifest.parquet` (one row per item: `item_id`, `split`, text fields, biological-input refs, gold,
   `cluster`), and the probe embeddings `emb/<fm>.npz` (`ids`, `X`).
2. **Harbor tasks.** `src/dnaharness/bm/families/<family>.py` writes the tasks with `bm.harbor.TaskWriter`:
   `R/datasets/bm-<family>/<condition>/<task>/`.
   - Agent-visible: `environment/inputs.json` + `instruction.md`.
   - Biological inputs appear as handles. `_meta/payload.jsonl` maps each handle to the sequence, cell or
     embedding row.
   - Gold lives in `tests/gold.json` (scorer from `bm_scoring.py`) and `_meta/index.jsonl`.
   - Conflict tasks also carry `gold_b`, the text source's answer.
3. **Conditions.** Named per BioMirage:
   - `wt`: intact.
   - `shuf_<input>`: the encoder reads a shuffled sequence or gene order. The text is from the intact item.
   - `no_<input>`: that input is removed.
   - `conf_<spec>`: the biological input of item A with the text of item B.
4. **Native arm.** `src/dnaharness/bm/models/<model>.py` runs the released model in its own released prompt
   format. It builds the prompt only from `inputs.json` plus the handles' payload, and writes
   `R/bm_runs/<family>/<model>/<condition>/answers.jsonl` through `bm.runner`. Each model runs in its own
   env, `R/envs/bm-<name>`.
5. **Scoring.** `python -m dnaharness.bm.collect --family F --model M` gives per-condition scores, paired
   deltas vs `wt`, flip rate and conflict preference. Corpus metrics (F_max, BERTScore, MCC) are computed in
   the family's analysis.
6. **Probes.** `bm.probe.residual_signal` fits text, bio and joint probes on the same held-out items
   (grouped split). The residual is joint minus text.
7. **Report.** Results go in `results/bm/<family>/` (`summary.md` plus CSVs) and a row in the ranking table
   below.

## Ranking table (filled as families finish)

Columns:

- `model wt`, `model shuf`: model score on intact vs shuffled biological input.
- `text`: best text-only predictor.
- `bio probe`: probe on the biological representation.
- `joint`: probe on biological representation + text.
- `resid`: joint minus text.
- `gap`: joint minus model wt.

| Family | Metric | model wt | model shuf | text | bio probe | joint | resid | gap | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| kegg | acc (165 genome-dependent) | 0.539 | 0.606 | 0.784 (text + variant class) | 0.735 | 0.787 | +0.00 [−0.04, +0.04] | +0.25 (all trivial rule) | no residual DNA signal |
| medea (Qwen3-1.7B RNA SFT) | acc, ID-test 660 / OOD 180 | 0.741 / 0.583 | 0.752 / 0.606 | 0.880 / 0.744 (gene prior) | 0.30 store, 0.65 recomputed / 0.10, 0.13 | 0.895 / 0.739 | +0.015 [−0.006, 0.035] / −0.006 | +0.14 / +0.17 (all text) | input unused, but no signal beyond gene identity; released store misaligned |
| chatnt, 17 trained tasks | acc | 0.51–0.99 | 0.34–0.75 | 0.48–0.51 | z_nt = wt ±0.05 | = bio | = bio − 0.5 | ≤ +0.05 (enhancer types +0.07) | input used and saturated |
| chatnt, 8 untrained yeast histone-mod tasks | acc | 0.44–0.68 | 0.50–0.57 | 0.50 | z_nt 0.62–0.78 | = bio | +0.12 to +0.28 | +0.12 to +0.32 | unused, but zero-shot (never in training) |
| prot2text-v2 | BioBERT F1 (3,917); 12-way category acc; 16 binary classes bal. acc | 0.872; 0.741; 0.834 | 0.696; 0.233; 0.534 | 0.880 (name-NN retrieval); 0.722; 0.845 | 0.829; 0.641; 0.825 | 0.854; 0.689; 0.852 | +0.006 (same pool); −0.033; +0.007 [+0.002, +0.013] | −0.019; −0.053; +0.018 (model ahead at its own FPR on 15 of 16) | input used (wt − shuf +0.18 F1, 96.6% of conflicts follow sequence); nothing left. The name is the under-used input |
| c2s-27b | acc, 4,815 cells (ontology-aware) | 0.466 (0.564) | 0.389 (0.429) | 0.067 (options) | 0.833 (bag of genes) | 0.833 | +0.77 | +0.38 strict / +0.28 onto / +0.11 lenient | input used; gap partly label vocabulary and granularity |
| cellwhisperer (Z_CW only) | MC acc, 4,815 cells | 0.433 | 0.072 | 0.175 | 0.797 probe; CLIP zero-shot 0.536 | 0.797 | +0.62 | +0.36 (vs CLIP +0.10) | input used but underused (decodes below its own CLIP) |
| goprot, full inputs | within-family AUROC; GO F_max | 0.849; 0.852 | 0.849; 0.852 | 0.851 (GO-GPT rule); 0.847 | 0.809; 0.479 | 0.854 | +0.003 [−0.03, +0.04] | ≈ 0 | ESM3 unused, but redundant with GO-GPT (a sequence model) |
| **goprot, no GO-GPT (InterPro + ESM3)** | **organelle targeting, within-family AUROC, 146 families** | **0.522** | **0.531** | **0.538** (InterPro probe) | **0.904** | **0.917** | **+0.379 [0.330, 0.422]** | **+0.394 [0.348, 0.437]** | **STRONG CANDIDATE** |
| goprot, no GO-GPT | GO 289 terms F_max / AUROC; full CAFA F_max | 0.377 / 0.600; 0.405 | 0.388 / 0.601; 0.413 | 0.361 / 0.724; 0.314 | 0.479 / 0.786; kNN 0.547 | 0.526 / 0.813; 0.573 | +0.165 [0.155, 0.177] / +0.089 | +0.149 / +0.213; +0.17 | candidate (holdout weaker) |

## Result: the strong candidate (2026-11-27)

**The task: BioReason-Pro protein function prediction without the GO-GPT text input.** Inputs are organism, InterPro entries and the ESM3 embedding. The cleanest readout is organelle targeting within an InterPro family; the broader readout is GO prediction.

**The input carries the signal.**
- Within one InterPro family, ESM3, the model's own encoder output, separates proteins with an N-terminal organelle-targeting signal from those without one. Probe AUROC is 0.904 (joint with InterPro 0.917), against 0.538 for InterPro text.
- **Confirmed on a decontaminated set (2026-11-27).** 78.4% of the published property proteins (602/768; organelle 379/474) are in the model's released post-training data, so the readout was rebuilt on 329 organelle pairs over 150 InterPro families and 98 organisms where *neither* member is: ESM3 probe **0.913**, model `no_gogpt` **0.534**, gap **+0.379 [0.333, 0.420]** against +0.380 published. Stable across caps, annotation depth and sequence-duplicate exclusion, and flat across similarity quartiles (+0.34 to +0.41). Contamination could never have inflated the probe side in any case, because ESM3 is frozen and was not trained on that data -- it could only inflate the model and GO-GPT arms, which *shrinks* the gap.
- **One qualification on how to state the signal.** On the clean pairs a trivial length-only probe reaches 0.696 (positives are transit-peptide precursors and run longer, median 430 vs 388 aa). Against a length-aware InterPro baseline the residual is **+0.196 [0.133, 0.260]**, not +0.37. The gap against the *model* is unaffected -- and the model's 0.534 sits below even the length probe.
- **The candidate rests on organelle targeting alone.** Clean `dna_binding` is confounded (a trivial `n_interpro` probe scores 0.808, above the ESM3 probe's 0.772) and should not be used; `pseudoenzyme` is clean but spans only 23 families. Full detail in `results/bm/goprot/summary.md`.
- For GO terms, the residual over InterPro is +0.165 F_max and +0.089 AUROC (289 terms).
- With no training at all, ESM3 nearest-neighbour label transfer gets full-CAFA F_max 0.547, against InterPro2GO 0.314 and naive 0.359.

**The model does not use it.**
- In every condition, recomputing ESM3 from a shuffled sequence leaves accuracy unchanged: Δ −0.007 [−0.024, +0.010] organelle AUROC; +0.007 [−0.002, +0.015] F_max.
- The emitted GO set changes for 87–98% of proteins, so the model reads the vector without extracting function from it.
- Organelle AUROC is 0.522, which is the InterPro level.

**Why the signal is unused.**
- BioReason-Pro was always trained with GO-GPT, a separate ESM2-based sequence→GO predictor whose output enters as text. Learning to follow GO-GPT was sufficient: model − GO-GPT rule = −0.002. With GO-GPT present, ESM3 is genuinely redundant: joint − text = +0.001.
- This is a text-shortcut-induced underuse of a biological input that does carry the signal. The gap to fill is +0.39 within-family AUROC and +0.15 to +0.17 GO F_max.

**Why it is a good testbed.**
- The released checkpoints are small: Qwen3-4B, RL and SFT.
- Data and probes are public, and the Harbor tasks and all conditions are built: `datasets/bm-goprot`, with `no_gogpt` and `no_gogpt_shuf_esm3`.
- The readouts are well-defined: within-family AUROC and CAFA F_max.

**Secondary candidates.**
- **CellWhisperer:** it uses Z_CW but decodes it 0.10 below its own CLIP and 0.36 below a probe.
- **ChatNT on the 8 yeast histone-modification tasks:** its own 64 tokens carry +0.12 to +0.25 accuracy, and the model is at chance. But it was never trained on these tasks, so this is a zero-shot gap.

**Not candidates.**
- KEGG and MEDEA: the input is unused, but it carries nothing beyond text.
- ChatNT on its trained tasks and Prot2Text: the input is used and saturated.
- C2S: the input is used, and much of the gap is label vocabulary.

## Correction and extension (2026-11-27): the family-novelty axis

Full detail in `results/bm/goprot/summary.md` and `results/bm/goprot/oodfam/`.

**Correction — the temporal holdout is contaminated.** BioReason-Pro's post-training protein list is
public (`wanglab/bioreason-pro-{sft,rl}-reasoning-data`: 125,609 accessions over 2,971 organisms),
and **70 of the 325 holdout proteins (21.5%) are in it**, as TrEMBL entries later promoted to
reviewed. The model scores 0.762 F_max on those 70 and **0.536 [0.499, 0.569]** on the clean 255, so
the holdout figure of 0.588 reported in the rows above is inflated. More broadly, 94.2% of the human
proteome pool and 81.5% of the study's eval items are in the post-training set. This also refutes the
assumption that the model was trained on the human proteome: it spans ~3,000 organisms.

**Extension — the residual survives family novelty.** On 637 non-human proteins whose InterPro
families are absent from post-training, against 637 matched in-distribution controls:

- The **ESM3 probe's macro AUROC is identical** on both sets (0.736 vs 0.736) while the InterPro text
  probe falls **0.675 -> 0.522**, almost to chance. The protein representation transfers across
  family novelty; the text does not.
- The F_max residual is the same size on both (+0.088 ood vs +0.089 ctrl); the AUROC residual is
  **2.4x larger** on novel families (+0.195 vs +0.082).
- Adding InterPro text to ESM3 **hurts** on novel families: joint - ESM3 = -0.027 [-0.049, -0.008].
- Shuffling ESM3 still changes nothing (delta +0.001) while changing the emitted GO set for 32-70% of
  proteins.
- Honest negative: the **F_max gap** (joint - model) collapses to ~0 on the OOD set *and* on the
  control, so that is a property of the family-disjoint probe pool, not of out-of-distribution-ness.
  The macro-AUROC gap survives on both (+0.150 / +0.175).

Two limits: the within-family property readouts cannot be measured on this axis at all (0 of 574
pairs sit in a novel family), and family novelty is not absence of homology (max ESM3 cosine to a
post-training protein: ood median 0.726, ctrl 0.813).

## Follow-on study: `docs/OOD_EVAL_SUITE.md`

This survey ranks published tasks by unused biological signal. It cannot answer whether *reasoning*
over a biological input drives OOD generalization, for two reasons visible in its own results:
BioReason-Pro-RL is already an RL and chain-of-thought model and still reads ESM3 not at all, and the
GO-GPT shortcut survives the temporal holdout (0.847 → 0.591, tracking the model's 0.852 → 0.588)
because GO-GPT is itself a sequence model, so going OOD here opens no gap.

`docs/OOD_EVAL_SUITE.md` is the finalized follow-on: three families (`rulecomp` over protein properties,
`mutcomp` over multi-substitution variants, `regcomp` over regulatory DNA), twelve Harbor evaluation splits and
six training splits, built so that the text is uninformative *by construction*, every shortcut a partial reader
could take is held to its arithmetic floor, and the held-out axis is compositional (new combinations, new depth,
new structure). Its design history, including the five-family plan it replaced, is
`docs/OOD_REASONING_TASKS.md`; post-training data proposals are `docs/POSTTRAIN_DATASETS.md`. They are not survey
families and are not listed in the inventory or ranking table above.
