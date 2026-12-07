# Astra LoRA repair pilot

The proposed Stage 3 comparison needs an existing Stage 3 adapter and its
matching pilot scores. The documented ORCD storage root returned permission
denied for the `lesterhg` account on November 29, 2026. The original Stage 3
artifacts are a separate input from the control below.

## Training control

The control uses the pinned BioReason 1.7B decoder and the repository's
LoRA trainer. It uses 128 arithmetic tasks and 128 malformed record parsing
tasks from the synthetic `train` generator, paired with reference REPL
completions. Training is limited to 60 optimizer steps with gradient
accumulation 4, the original rank 64, and a 2,048 token cap. It produces an
adapter in the new run directory. Data and package versions are recorded there.

The first setup attempt (`30921556`) failed before training because the
container's `PIP_CONSTRAINT` pinned `pyarrow==19.0.1`, while `datasets==4.6.1`
requires `pyarrow>=21.0.0`; its dependent GPU job (`30921558`) was cancelled
without starting. The retry unsets that constraint for the isolated venv
installation and pins `pyarrow==21.0.0`.

That retry (`30922515`) resolved the package conflict but failed while
downloading because pip used the nearly full home filesystem. The home quota
was 195/200 GiB, with about 5 GiB free. The latest launcher moves pip's cache
and temporary files into the scratch run directory, which had ample free
space. Its dependent GPU job (`30922529`) was cancelled before starting.

The ORCD run is
`/orcd/scratch/orcd/013/lesterhg/astra-lora-control-20261129.sYWYvP`.
The latest retry succeeded: CPU setup job `30927013` completed in 27 seconds,
then GPU job `30927027` completed on one L40S in 1 minute 4 seconds with exit
code 0. The log records all 60/60 optimizer steps. The saved adapter is
`/orcd/scratch/orcd/013/lesterhg/astra-lora-control-20261129.sYWYvP/sft-control-adapter/adapter_model.safetensors`
(267 MiB). This is the synthetic control adapter; it does not replace or
modify the original Stage 3 adapter. To recheck scheduler records:

```bash
squeue -j 30927013,30927027 -o '%i %j %T %M %R'
sacct -j 30927013,30927027 -X --format=JobID,State,ExitCode,Elapsed
```

## Held-out control evaluation

Evaluation job `30929118` completed on one L40S in 7 minutes 32 seconds with
exit code 0. It used 64 fresh generated tasks for each skill (128 total),
scoring both the base model and trained adapter with greedy generation. The
summary and per-example outputs are in
`/orcd/scratch/orcd/013/lesterhg/astra-lora-control-20261129.sYWYvP/eval_summary.json`
and `eval_predictions.jsonl`.

| Skill | Base valid / correct | Adapter valid / correct | Paired outcome |
| --- | ---: | ---: | --- |
| `stop_budget` | 0 / 0 of 64 | 64 / 64 | Adapter only: 64 |
| `tool_recovery` | 0 / 0 of 64 | 64 / 64 | Adapter only: 64 |

All base outputs were invalid under the restricted REPL scorer; the inspected
example answered in prose instead of emitting executable REPL code. The
adapter emitted valid code for every example. This supports a narrow result
that the synthetic adapter learned these two generated task formats. It is a
small synthetic control, not evidence of general model capability or a
replication of the paper's full experiments. The completed remote run emitted
a Transformers warning because it did not pass an explicit attention mask;
the local evaluator has since been updated to pass it. Each example was
generated separately without batch padding, but the large score difference
should be treated as preliminary until repeated with the corrected evaluator.

## Edit comparison and decision

The synthetic adapter was evaluated on the native disease task before editing.
It scored 128/128 on the harness while intact accuracy fell from 50/96 for the
base to 23/96. After the block-24 activation diagnosis, GPT-6 Astra at high
effort authored one offline analytical edit from the user-approved aggregate
diagnostics. The targeted edit and matched random control did not meet the
predeclared accuracy gate. Uniformly halving the adapter met it exactly at
37/96 while retaining 128/128 harness answers, but reduced minority correctness
and mapped-label rate. Its same-text swap and shuffle results do not establish
reliable DNA use.

The no-sequence-content ablation scored 0/96 and mapped no answers for both the
full and half-scale adapters; repeated learned pad embeddings are an artificial
input and frequently led to token-limit failures. This is not evidence of
sequence-specific DNA use. Stop this repair branch at development. A new
intervention should be considered only after a fresh genome-disjoint
confirmation cohort and a frozen evaluation are available. See the [full
paired report](../../../report/results/wsp_adapter_repair.md) and the [updated
project plan](../weight_space_project_plan.md). This control has a different
training distribution and schedule from Stage 3.
