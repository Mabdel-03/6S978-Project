# Five native BioReason weight edits on the development set

All five analytical edits failed their original development gate. The two edits that increased the measured DNA gap also answered fewer same-text DNA pairs correctly than their matched originals. Contrast amplification went from 17 to 11 successful pairs. Gene-head ablation went from 13 to 10. The paired uncertainty intervals are wide.

## Archived predictions

Each row uses 96 development queries, including 22 minority-label queries. The three projector and token edits use the November 13 matched reference. The two attention edits use the November 29 ORCD reference. DNA gap is intact accuracy minus the mean accuracy under three shuffles. Brackets give the 95% paired genome-bootstrap interval for the **change** in gap versus that block's original.

| Model | Intact correct | Minority correct | Unmapped intact | Intact at token limit | DNA gap (pp) | Correct on both sides of swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **November 13 original** | **52/96** | **6/22** | **6** | **14** | **0.00** | **17/79** |
| Centering | 0/96 | 0/22 | 95 | 96 | 0.00 [−10.8, +11.4] | 0/79 |
| Centering control | 46/96 | 11/22 | 0 | 54 | +8.68 [−8.3, +25.8] | 14/79 |
| Gene-token ablation | 30/96 | 3/22 | 22 | 21 | −7.29 [−23.1, +8.0] | 4/79 |
| Gene-token control | 49/96 | 1/22 | 5 | 8 | −8.68 [−22.6, +6.5] | 4/79 |
| Contrast amplification | 48/96 | 6/22 | 1 | 49 | +3.47 [−12.2, +18.9] | 11/79 |
| Contrast control | 41/96 | 10/22 | 1 | 9 | −6.60 [−20.8, +5.2] | 20/79 |
| **November 29 original** | **50/96** | **7/22** | **2** | **5** | **−3.82** | **13/79** |
| DNA-head gain | 45/96 | 6/22 | 5 | 9 | −6.60 [−15.3, +10.4] | 14/79 |
| DNA-head control | 52/96 | 10/22 | 4 | 9 | +3.47 [−12.2, +24.6] | 23/79 |
| Gene-head ablation | 51/96 | 5/22 | 1 | 1 | +3.82 [−10.3, +24.2] | 10/79 |
| Gene-head control | 37/96 | 7/22 | 12 | 14 | +0.35 [−9.4, +17.6] | 12/79 |

The contrast edit reduced intact accuracy from 52/96 to 48/96 and increased token-limit hits from 14 to 49. Correct predictions increased from 34 to 36 among 56 PRNP queries and fell from 18 to 12 among 40 other queries. The gene-head edit improved intact accuracy by one answer. It gained nine answers on PRNP and lost eight among the other genes. Its 7.64-point gain in the gap coincided with a loss of two correct minority answers. The original advancement rule required gains in both minority correctness and the DNA gap. [Initial experiments](../../weight_space_prog_results.md) · [Attention study](../../attempts/astra_attention/evaluation_status.md)

## Same-text swaps

The diagnostic uses 79 directed recipient–donor pairs. Each pair has identical question text, different genomes, different correct labels, and different cached DNA inputs. A pair succeeds when both the recipient answer and the donor-DNA answer score correctly. The native prompt made by swapping the donor's DNA into the recipient's identical question is the donor's intact prompt. The analysis verifies matching text-token hashes and different sequence hashes and reuses the archived donor completion. Counts reflect the archived runs' batch layouts and decoding.

The paired changes in swap success were −7.6 percentage points for contrast amplification (95% interval −37.7 to +21.6) and −3.8 points for gene-head ablation (−35.5 to +19.4). The intervals resample genomes and carry both the recipient and donor weights for each pair. Several pairs share genomes. The directional counts and random controls show how easily a larger shuffle gap can diverge from correct answers on individual counterfactuals. [Scoring and provenance script](../../experiments/model_opt/astra_lora_repair/audit_native_edits.py)
