# Astra attention edits for BioReason

These are two independent, label-free weight edits to the BioReason SFT
checkpoint at revision `0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f`.
GPT-6 Astra constructed them in this chat with the user's selected high
reasoning setting. The weight-editing example in the source paper used max
effort for Experiment 8. These experiments adapt its approach to BioReason.
[Authors' configuration](https://github.com/RikiyaT/lm_understand-logs#how-the-model-was-run)

## Hypotheses and exact operations

The saved development diagnostic measures attention at a reconstructed answer
prefix on 91 queries from 36 genomes. Both choices use equal-genome attention
mass and consider layers 14 through 27. All indices below are zero-based.

| Experiment | Selection | Direct weight operation | Hypothesis |
| --- | --- | --- | --- |
| `dna_head_gain` | Highest DNA attention mass, layer 16 head 6, 0.134507 | Double columns 768 through 895 of `model.layers.16.self_attn.o_proj.weight` | Increasing this head's residual contribution may make existing DNA information more influential during answering. |
| `gene_head_ablation` | Highest gene-name attention mass, layer 20 head 13, 0.095055 | Zero columns 1664 through 1791 of `model.layers.20.self_attn.o_proj.weight` | Removing this head's contribution may reduce reliance on gene-name shortcuts. |

The head outputs are concatenated before multiplication by the output
projection. Scaling its corresponding columns scales that head's contribution.
Each edit changes 262,144 values. Each starts independently from the original
checkpoint. The heads also process other tokens and their edits act at every
position, so attention association alone leaves the causal hypothesis unproven.

Each experiment has one seed-0 random-sign control on exactly the changed
coordinates. Every stored update magnitude matches the corresponding analytical
edit, including after casting to BF16. The intervention sizes and control seed
were fixed before any new edited-model score. No gradients, fitted labels,
optimizers, or accuracy-selected weight searches enter construction.

## Artifacts and use

`proposal.json` records the source checkpoint hash, diagnostic hash, selection
rules and provenance. `diagnostics.json` preserves the aggregate source.
Each experiment's `edit.pt` and `control.pt` contain real
additive weight deltas, with hashes and original-tensor fingerprints in adjacent
JSON files. The tensor artifacts and full checkpoints reside in the local
workspace and are excluded from Git. `verification.json` records the algebra
and precision checks.

The builder uses the existing local Qwen Python environment. From the project
root, the following verifies the saved edits.

```powershell
.\.venv-qwen\Scripts\python.exe -B -c "import sys, runpy; sys.path.insert(0, 'cache/qwen_cuda'); sys.argv = ['scripts/astra_attention_edits.py', 'verify']; runpy.run_path(sys.argv[0], run_name='__main__')"
```

The same entry point accepts `export --experiment dna_head_gain --variant edit
--output checkpoints/astra_attention/dna_head_gain` in its argument list.
Use `gene_head_ablation` for the other edit and `control` for its matched control.
Each export requires a fresh output directory. It writes a complete Transformers
checkpoint and compares every tensor with its expected value. Its
`applied_delta.json` is the completion receipt. Original BioReason weights,
the frozen experiment manifests and previous prediction files retain their
existing provenance.

## Evaluation status and interpretation

The native BioReason development evaluation finished on ORCD. Neither edit
improved both minority accuracy and the gap between intact and shuffled inputs,
so the planned regression guard was not triggered. The scores and run
provenance are in [evaluation_status.md](evaluation_status.md).

For a new evaluation, first establish a matched original baseline with the same
hardware, precision, prompts and batching. Evaluate the fixed edits and controls
on the 96 development queries. Record minority accuracy, intact accuracy and
the intact-minus-three-shuffles gap. Require strict gains in both minority
accuracy and the gap before the original aggregate regression guard. Keep a
separate run log for these follow-ups. Earlier studies already evaluated the
historical held-out partition, so a future confirmation needs an explicit
decision about independent evaluation data.

The historical attention diagnostic reconstructs visible answer prefixes
through a different inference implementation. Its approximation and earlier
development results inform these hypotheses.

## Prime availability check

On November 22, 2026, the account API reported a $325.9064 wallet balance and
zero direct GPU or disk offers. This work incurred no Prime compute charge.
The previous project ledger's $80 cap continues to bound spending for this
study, with $17.89 previously recorded.

Prime shared inference selects existing catalog models. Dedicated catalog
deployments reserve GPUs for those models. The documented custom-weight flow
selects saved Model Factory training checkpoints in a team account. Hosted
evaluation can call an external compatible endpoint, which still requires
hosting the edited model. These documented paths do not establish support for
uploading these local edited files and passing native BioReason embeddings.
[Inference overview](https://docs.primeintellect.ai/inference/overview),
[checkpoint deployments](https://docs.primeintellect.ai/inference/checkpoint-deployments),
[hosted evaluations](https://docs.primeintellect.ai/tutorials-environments/hosted-evaluations)
