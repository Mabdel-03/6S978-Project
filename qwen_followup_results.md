# Qwen3 and BioReason on the same raw-DNA prompts

**Primary dev result.** Qwen3-1.7B-Base scored 34.38% with intact DNA, 37.50% with shuffled DNA, and 9.38% with the question alone. It answered both sides correctly in 0/79 same-question swaps. These controls give no evidence of an accuracy benefit from the correct sequence on this dev set.

**Primary held-out result.** Qwen3-1.7B-Base scored 33.33% intact and 42.51% shuffled. It got 0/53 held-out swaps right on both sides.

This follow-up tests whether pretrained Qwen can use nucleotide strings to predict disease labels when the question alone is ambiguous. The primary comparison is Qwen3-1.7B-Base, Qwen3-1.7B after general post-training, and the BioReason DNA SFT decoder. Both Qwen3-0.6B-Base and Qwen3-4B-Base are secondary comparisons.

The BioReason model card identifies Qwen3-1.7B as the decoder's starting checkpoint. In this experiment all models received DNA as text through the same completion prompt. Earlier BioReason results used projected Evo2 embeddings and a different prompt. That earlier run reached 54.17% intact accuracy and 6/22 minority accuracy with a zero shuffle gap on matched dev. These are historical reference values. [BioReason model card](https://huggingface.co/mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft) · [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B)

The benchmark is the established human genetic disease subset of `wanglab/kegg`. The 96 dev queries cover 37 genomes and include 22 minority-label queries. The held-out partition has 69 queries, 26 genomes and 19 minority-label queries. A minority label is strictly less frequent than the most frequent label for identical question text. The partitions are genome-disjoint. Of the 69 held-out queries, 55 originated in the released dataset's train split.

Inference used greedy BF16 completion, a 24-token answer cap, and the frozen 37-disease answer mapper. A model received question only, the correct reference and variant windows, three fixed shuffled pairs, or correct DNA with mismatched question text. The same-question swap pairs different real genomes and different disease labels at identical question text. Swap success requires correctness on both the recipient's original prompt and the prompt with donor DNA. A genome bootstrap uses 5,000 draws. Brackets show 95% intervals. Reported gaps are in percentage points.

## Development results

| Model | n | Question only | Intact | Shuffled mean | DNA gap [95% CI] | Minority (n) | Conflict follows DNA | Same-question swap success | Intact answer mapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-1.7B-Base | 96 | 9.38% | 34.38% | 37.50% | -3.12 [-8.20, +2.16] | 0.00% (22) | 6.25% | 0/79 | 52.08% |
| 1.7B-Base gene ablation | 96 | 6.25% | 0.00% | 0.00% | +0.00 [+0.00, +0.00] | 0.00% (22) | 0.00% | 0/79 | 0.00% |
| 1.7B-Base random sign | 96 | 22.92% | 32.29% | 36.46% | -4.17 [-7.86, -0.34] | 0.00% (22) | 4.17% | 0/79 | 44.79% |
| Qwen/Qwen3-1.7B | 96 | 35.42% | 34.38% | 28.47% | +5.90 [+0.00, +11.01] | 45.45% (22) | 7.29% | 3/79 | 60.42% |
| mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft | 96 | 50.00% | 45.83% | 42.71% | +3.12 [-1.53, +9.58] | 0.00% (22) | 7.29% | 0/79 | 80.21% |
| Qwen/Qwen3-0.6B-Base | 96 | 25.00% | 36.46% | 35.76% | +0.69 [-6.02, +5.68] | 4.55% (22) | 6.25% | 1/79 | 56.25% |
| Qwen/Qwen3-4B-Base | 96 | 2.08% | 8.33% | 9.72% | -1.39 [-4.09, +1.35] | 9.09% (22) | 0.00% | 0/79 | 13.54% |

Paired changes against the unedited 1.7B-Base checkpoint, in percentage points.

| Model | Intact accuracy [95% CI] | Minority accuracy [95% CI] | DNA gap [95% CI] | Intact queries gained/lost |
| --- | ---: | ---: | ---: | ---: |
| 1.7B-Base gene ablation | -34.38 [-48.39, -16.67] | +0.00 [+0.00, +0.00] | +3.12 [-2.16, +8.20] | 0/33 |
| 1.7B-Base random sign | -2.08 [-5.26, +0.00] | +0.00 [+0.00, +0.00] | -1.04 [-5.33, +2.75] | 3/5 |
| Qwen/Qwen3-1.7B | +0.00 [-14.61, +15.58] | +45.45 [+0.00, +58.82] | +9.03 [+0.00, +17.03] | 17/17 |
| mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft | +11.46 [+4.10, +19.42] | +0.00 [+0.00, +0.00] | +6.25 [-0.00, +13.25] | 13/2 |
| Qwen/Qwen3-0.6B-Base | +2.08 [-6.00, +9.62] | +4.55 [+0.00, +11.76] | +3.82 [-5.71, +12.32] | 8/6 |
| Qwen/Qwen3-4B-Base | -26.04 [-42.75, -4.23] | +9.09 [+0.00, +23.53] | +1.74 [-3.61, +7.00] | 7/32 |

## Held-out results

| Model | n | Question only | Intact | Shuffled mean | DNA gap [95% CI] | Minority (n) | Conflict follows DNA | Same-question swap success | Intact answer mapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-1.7B-Base | 69 | 17.39% | 33.33% | 42.51% | -9.18 [-15.69, -1.31] | 0.00% (19) | 13.04% | 0/53 | 52.17% |
| Qwen/Qwen3-1.7B | 69 | 44.93% | 33.33% | 26.57% | +6.76 [+0.00, +15.04] | 31.58% (19) | 14.49% | 2/53 | 65.22% |
| mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft | 69 | 50.72% | 46.38% | 46.38% | +0.00 [-3.88, +4.35] | 5.26% (19) | 14.49% | 0/53 | 79.71% |
| Qwen/Qwen3-0.6B-Base | 69 | 24.64% | 33.33% | 39.61% | -6.28 [-14.76, +2.86] | 0.00% (19) | 13.04% | 0/53 | 53.62% |
| Qwen/Qwen3-4B-Base | 69 | 0.00% | 8.70% | 10.14% | -1.45 [-3.42, +0.00] | 0.00% (19) | 5.80% | 0/53 | 14.49% |

Paired changes against the unedited 1.7B-Base checkpoint, in percentage points.

| Model | Intact accuracy [95% CI] | Minority accuracy [95% CI] | DNA gap [95% CI] | Intact queries gained/lost |
| --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-1.7B | +0.00 [-14.04, +15.19] | +31.58 [+0.00, +50.00] | +15.94 [+4.44, +24.52] | 12/12 |
| mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft | +13.04 [+3.57, +21.52] | +5.26 [+0.00, +21.43] | +9.18 [+0.00, +17.59] | 11/2 |
| Qwen/Qwen3-0.6B-Base | +0.00 [-10.91, +11.69] | +0.00 [+0.00, +0.00] | +2.90 [-6.86, +15.45] | 7/7 |
| Qwen/Qwen3-4B-Base | -24.64 [-42.35, +0.00] | +0.00 [+0.00, +0.00] | +7.73 [-0.00, +14.98] | 5/22 |

## Weight-space experiment

The frozen edit zeros 12 gene-name embedding rows, changing 24,576 values in a separate input embedding. One seed-0 random-sign control matches the changed positions and absolute update magnitudes. GPT-6.1 Sol at extra-high reasoning implemented the procedure and prepared the checkpoint-specific deltas. The ordinary and copied input embeddings reproduced all 8 saved benchmark generations used for the equivalence check. The output head passed the storage and weight preservation checks.

Failed the dev rule requiring strict improvement in both minority accuracy and the DNA gap.

## Label-likelihood diagnostic

For checkpoints with at least 25% unmapped intact answers on dev, the diagnostic ranks the 37 disease names by average conditional log likelihood per continuation token. It supplies the candidate names through scoring. The main tables measure free generation.

| Model | Question only | Intact | Change pp [95% CI] | Intact minority (n) |
| --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-1.7B-Base | 31.25% | 18.75% | -12.50 [-19.39, -6.59] | 0.00% (22) |
| Qwen/Qwen3-1.7B | 5.21% | 0.00% | -5.21 [-10.24, +0.00] | 0.00% (22) |
| Qwen/Qwen3-0.6B-Base | 5.21% | 0.00% | -5.21 [-10.24, +0.00] | 0.00% (22) |
| Qwen/Qwen3-4B-Base | 5.21% | 0.00% | -5.21 [-10.24, +0.00] | 0.00% (22) |

## Run provenance

The final registry fixed all five checkpoint revisions and the unedited held-out roster after the weight edit was rejected. The predeclared 4B baseline was still pending at that point. No edited model ran on held-out, guard, or the full dataset.

Transformers enabled checkpoint sampling defaults when Qwen3-1.7B first started. That incomplete run was archived before scoring. Subsequent runs explicitly disabled model defaults and used the predeclared greedy settings.

BioReason uses a CPU input embedding lookup. It reproduced input and output token hashes and visible answers for all 116 overlapping rows with the original GPU embedding lookup. The decoder and output head run on the GPU.

Qwen3-4B-Base runs in BF16 with a 3 GiB GPU weight budget and CPU offload. All 116 overlapping rows reproduced the output token hashes and visible answers from the initial 4 GiB offload configuration.

All five checkpoint tokenizers encoded the 464 distinct dev prompts to identical token IDs.

- Qwen/Qwen3-1.7B-Base. Revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. GPU. NVIDIA GeForce RTX 3060 Laptop GPU.
- 1.7B-Base gene ablation. Revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. GPU with CPU input lookup. NVIDIA GeForce RTX 3060 Laptop GPU.
- 1.7B-Base random sign. Revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. GPU with CPU input lookup. NVIDIA GeForce RTX 3060 Laptop GPU.
- Qwen/Qwen3-1.7B. Revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. GPU. NVIDIA GeForce RTX 3060 Laptop GPU.
- mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft. Revision `0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f`. GPU with CPU input lookup. NVIDIA GeForce RTX 3060 Laptop GPU.
- Qwen/Qwen3-0.6B-Base. Revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. GPU. NVIDIA GeForce RTX 3060 Laptop GPU.
- Qwen/Qwen3-4B-Base. Revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`. GPU plus CPU offload. NVIDIA GeForce RTX 3060 Laptop GPU.

## AI use and verification

Codex implemented the supplied comparison plan, ran inference, analyzed the outputs and wrote this report. The weight edit applied the established gene-token ablation operation to the specific Qwen checkpoint. GPT-6.1 Sol at extra-high reasoning implemented the procedure and prepared the actual delta and matched control. The user set the research question, approved the experimental plan and requested the programmer model.

Disease answers came from the checkpoint runs and the frozen scorer checked them against benchmark labels. The project retains the predictions, run parameters, weight delta and audit records. The generation audit verified coverage, shared inputs and scoring provenance for all 6,102 prediction rows. Genome-grouped uncertainty and limited held-out sample sizes constrain the conclusions.
