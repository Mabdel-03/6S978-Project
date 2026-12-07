# BioReason harness adapter repair

## Paired comparison before editing

The team’s Stage 3 checkpoint and job records returned permission denied on ORCD. The comparison used the existing synthetic LoRA trained on arithmetic and malformed-record parsing. It used the pinned BioReason SFT base and the frozen Evo2 encoder and projector. Repeating the harness evaluation with an explicit attention mask reproduced the earlier scores on the same 128 examples. Native evaluation used 96 development queries, greedy BF16 decoding, batches of four, and a 2,048-token limit. All 96 original-model generations matched the November 29 native reference exactly.

| Model | Correct harness execution | Intact disease prediction | Minority labels | Both sides of same-text swap |
| --- | ---: | ---: | ---: | ---: |
| BioReason original | 0/128 | 50/96 | 7/22 | 13/79 |
| Full synthetic LoRA | 128/128 | 23/96 | 16/22 | 2/79 |

The adapter reduced intact accuracy by 28.13 percentage points (paired 95% genome-bootstrap interval −47.95 to −5.68). It gained 11 answers and lost 38. Correctness on majority or tied labels fell from 43/74 to 7/74 while minority-label correctness rose by nine. Accuracy fell on both PRNP (28/56 to 16/56) and the other genes (22/40 to 7/40). Answer mapping fell from 94/96 to 87/96.

The repair thresholds are **at least 37/96 correct on intact disease inputs** and **at least 103/128 correct harness executions**. These recover at least half of the measured loss and retain at least 80% of the harness gain. Any DNA-use claim also needs the shuffled-DNA and paired-swap checks. [Trade-off figure](wsp_adapter_tradeoff.png) · [Five earlier edits](native_weight_edit_audit.md)

## Activation diagnosis

The diagnostic gave each model the same empty-thinking answer prefix and scored the correct and alternate disease labels by mean conditional log likelihood per token. Across 79 directed pairs, the final score margin averaged +0.00067 for the base and −0.03501 for the adapter. The largest intermediate margin decrease eligible for restoration was at block 24, using zero-based indexing and excluding the final block.

Restoring the base model’s answer-position activations at block 24 moved the adapter’s final margin to −0.00700, recovering about 79% of the mean loss. All three conditions preferred the correct label on both sides of 0/79 pairs. The restoration therefore nominates a location for an edit, with free generation needed to test whether changing stored weights recovers disease accuracy. It used temporary activation hooks during inference. ORCD job `31016107` completed in 5 minutes and 21 seconds. [Diagnostic runner](../../experiments/model_opt/astra_lora_repair/diagnose_tradeoff.py)

## Same-text swaps with free generation

A separate ORCD run explicitly decoded the donor DNA under each recipient’s identical question. The run verified the same text-token, DNA sequence and projected embedding hashes as the donor’s intact prompt for all 79 directed pairs. The full adapter got the donor side right more often (44/79 versus 32/79), but success on both sides fell from 13/79 to 2/79, a paired change of −13.92 percentage points (95% interval −38.95 to +10.00).

Reusing the archived donor completions had given 13/79 for the original and 0/79 for the adapter. The explicit decode regrouped the donor inputs into different batches. Its parsed labels matched the old donor labels in 61/79 original-model and 70/79 adapter cases, despite identical input hashes. ORCD job `31018790` completed in 22 minutes and 34 seconds. [Swap evaluation runner](../../experiments/model_opt/astra_lora_repair/eval_native_swaps.py)

## Astra analytical edit and matched controls

After the user approved the stated aggregate project summary for GPT‑6 Astra at high effort, Astra authored a deterministic, offline CPU script. The prompt contained aggregate development scores, layer-level activation summaries, and checkpoint/adapter identifiers, with no raw DNA sequences or credentials. The script used the existing rank‑64, alpha‑128 synthetic adapter without training or changing the base model.

The frozen target edit attenuated the four leading effective left-singular directions of the block‑24 `o_proj` and `down_proj` updates by 50%. It kept each A factor fixed. A uniform control halved every B factor, while a seeded random control changed the same two B tensors with matched resolvable rank and effective update norm. The recipe was written before any candidate scores. The build verified the source adapter hash, preserved all A and untouched tensor bytes, and matched target/random rank 4 with relative norm differences of 2.61×10⁻¹⁰ and 2.75×10⁻¹⁰ for the two selected tensors. [Astra edit builder](../../experiments/model_opt/astra_lora_repair/build_edit.py) · [Frozen recipe receipt](wsp_adapter_recipe.json)

| Arm | Harness correct | Intact correct | Minority correct | Mapped labels | Both sides of same-text swaps | Recovery fraction; paired accuracy change (95% CI) | Practical gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Original BioReason | 0/128 | 50/96 | 7/22 | 94/96 | 13/79 | — | Baseline |
| Full synthetic LoRA | 128/128 | 23/96 | 16/22 | 87/96 | 2/79 | 0% | Reference |
| Astra target | 128/128 | 23/96 | 18/22 | 86/96 | 3/79 | 0%; 0.00 pp [−5.49, +5.26] | Fail |
| Uniform half-scale | 128/128 | 37/96 | 13/22 | 79/96 | 12/79 | 51.9%; +14.58 pp [0.00, +26.60] | Pass |
| Random control | 128/128 | 22/96 | 18/22 | 86/96 | 1/79 | −3.7%; −1.04 pp [−6.25, +3.67] | Fail |

The frozen thresholds were at least 37/96 intact answers and 103/128 harness answers. The targeted edit and matched random control did not meet the accuracy threshold. Uniform attenuation reached it exactly and retained all measured harness answers, but it lowered minority correctness from 16/22 under the full adapter to 13/22 and left fewer outputs mapped to a disease label. Its 12/79 same-text success count is higher than the full adapter's 2/79, but remains below the original model's 13/79. This is evidence that broad adapter attenuation can recover overall development accuracy, not evidence that the nominated subspace edit works or that the model uses DNA reliably. The genome-paired interval for uniform versus full has a lower bound of zero, so the threshold crossing is an exploratory development result. Candidate swap counts reuse intact generations for identical donor prompts; they are not a separate re-decode. ORCD job `31026851` completed successfully in 27 minutes and 17 seconds. [Candidate evaluator](../../experiments/model_opt/astra_lora_repair/eval_repair_candidates.py) · [Candidate summaries and hashes](wsp_candidate_summaries.json)

## DNA shuffle follow-up

For the two arms relevant to the development gate, each of the same 96 queries was evaluated with three pre-existing DNA shuffles. The full adapter scored 25/96, 24/96, and 26/96 on the shuffles. Uniform half-scale scored 25/96, 32/96, and 31/96.

| Arm | Intact | Mean of three shuffles | Intact minus mean shuffled (95% genome-bootstrap CI) |
| --- | ---: | ---: | ---: |
| Full synthetic LoRA | 23/96 | 25.00/96 | −2.08 pp [−7.45, +2.56] |
| Uniform half-scale | 37/96 | 29.33/96 | +7.99 pp [−1.50, +16.53] |

The paired gap change for uniform versus full was +10.07 points [−1.67, +21.15]. Its interval includes zero. The mean shuffled score also rose by 4.33 answers, while minority accuracy on intact queries fell by three answers. These results suggest a larger DNA-shuffle gap for uniform attenuation in this cohort, but do not establish that the gain is real or improves minority-case DNA use. The three-seed comparison is still development evidence. ORCD job `31036854` completed successfully in 15 minutes and 12 seconds. [Shuffle evaluator](../../experiments/model_opt/astra_lora_repair/eval_candidate_shuffles.py) · [Shuffle summary](wsp_shuffle_summary.json)

## No-sequence-content ablation

The final matched run replaced every projected Evo2 vector with the decoder's learned `<|dna_pad|>` embedding, while preserving the prompt positions and DNA lengths. This removes sequence content but retains length cues; repeated learned pad embeddings are an artificial, out-of-distribution input. On the same 96 development queries, both arms scored 0/96 correct with no labels mapped. The full adapter hit the 2,048-token generation limit on 8/96 examples; uniform half-scale did so on 39/96.

| Arm | Intact correct | No-sequence-content correct / mapped | Intact minus ablated accuracy (95% genome-bootstrap CI) |
| --- | ---: | ---: | ---: |
| Full synthetic LoRA | 23/96 | 0/96 · 0/96 | +23.96 pp [+8.75, +40.00] |
| Uniform half-scale | 37/96 | 0/96 · 0/96 | +38.54 pp [+25.00, +49.02] |

The paired gap change for uniform versus full was +14.58 points [0.00, +26.60]. Since both ablated arms failed to produce a mapped answer on every query, and the ablation is far from a natural DNA representation, this large gap does not establish sequence-specific DNA use. It is a failure-mode check, not a substitute for shuffling or paired DNA swaps. ORCD job `31039528` completed successfully in 44 minutes and 7 seconds. [Ablation evaluator](../../experiments/model_opt/astra_lora_repair/eval_candidate_nodna.py) · [Ablation summary](wsp_nodna_summary.json) · [Run manifest](wsp_nodna_manifest.json)

## Confirmation-set availability

The repository split manifest contains 96 genome-dependent development queries across 37 genomes; these are the cohort used above. Its 69 genome-dependent held-out queries span 26 genomes and are the same cohort previously evaluated in the Qwen follow-up, where 55 rows originated in the released training split. The other 1,280 `background` rows are marked not genome-dependent. The current data package therefore has no untouched, genome-disjoint DNA-sensitive cohort for confirmation. [Split manifest](../../data/split_manifest.json) · [Qwen follow-up](../../qwen_followup_results.md)

## Reproducibility

- Base checkpoint revision `0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f`, decoder SHA-256 `bdfe0e2e558aea2696592149b4bc430967b3cb13a3a6d9f7da44eaecf49f420d`.
- Full synthetic adapter SHA-256 `d724abb343a644ea3eb824bddcc17e22f12c5980adb26e85e2821ab9c408edb4`. It uses rank 64 and alpha 128.
- Evo2 projector SHA-256 `84b45b3d4b47d1f75fd44ce8c6617153a52b706c92028a79676b86d02f33f291`. Genome split SHA-256 `7fdaf4c7b3ca0227edd8fa772e4761bb850538cce8e9f387b3c22e3abe5c1da6`.
- ORCD job `31014272` completed in 33 minutes and 50 seconds on an L40S. The evaluation manifest, summary and paired predictions are in `/orcd/scratch/orcd/013/lesterhg/wsp-adapter-tradeoff-YU4BoEBf/development`. [Evaluation runner](../../experiments/model_opt/astra_lora_repair/eval_tradeoff.py)
- The diagnosis and swap summaries are in `/orcd/scratch/orcd/013/lesterhg/wsp-adapter-followup-iwWqxmek`. Their SHA-256 hashes are `5245c4f82ba7b03d956d014512783d61cd6e556e1cdb3228fe7bd62958c0ffb4` and `f7c2ddd156bc55cefe498b41d06e2127821bb8f1991b768a92eb2929b7eda843`, respectively.
- The Astra CPU build ran as ORCD job `31026204`. Candidate evaluation ran as job `31026851`. The focused full-versus-uniform shuffle run is job `31036854`; it reused the three completed full-adapter shuffle outputs from a prior interrupted run. That run's partial base shuffle was excluded. The matched no-sequence-content evaluation ran as job `31039528` and completed with exit code 0; its summary and manifest are linked above. An earlier broader no-sequence-content job was stopped before completion, and its partial outputs were excluded.

## AI use

Codex implemented the paired comparison, activation diagnosis, and candidate evaluators. With the user's explicit approval, `gpt-6-astra` (GPT‑6 Astra) at high effort authored the one analytical adapter-edit script from aggregate development diagnostics. Codex inspected and ran that script on ORCD, then scored the frozen target and controls. The experiment used existing checkpoints and inference outputs; it did not train or backpropagate through model weights.
