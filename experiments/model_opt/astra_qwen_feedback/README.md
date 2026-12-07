# Astra weight edits with 10 and 25 feedback passes

This pilot uses Qwen3.5-0.8B and GSM8K to reproduce the feedback procedure from
[Sparks of Weight-Space Programming, Experiment 8](https://rikiyat.github.io/blog/weight-space-programming/).
GPT-6.2 Astra at high effort is the editor. The Qwen checkpoint is the target.
The pilot uses a single trajectory with selections at pass 10 and pass 25.
The authors used separate trajectories, max effort, larger batches, and a much
longer output limit.

`study.py` pins the model and dataset revisions before sampling 16 training
questions for development and 40 test questions for final evaluation. The
editor receives the development results and summaries of the model's weights
and activations. Each requested batch of up to four examples costs one pass.
The runner logs requests and restricts edits to the text model's MLP output
projections. It applies the editor's chosen changes directly to stored BF16
weights and restores the original after each development probe.

At each budget, the runner saves the editor's selection and records any changed
weight tensors, recipe, tensor hashes, changed value counts, and update norms.
The final evaluation requires both selections and uses identical test rows,
batch ordering, sampling settings, seeds, and numeric answer parsing across
conditions. The 768-token cap probes this pilot's behavior. The paper's
benchmark used a 32,768-token cap.

After the primary development comparisons, Astra kept the original weights at
both budget checkpoints. Before opening any held-out results, it also fixed a
proposed edit from each budget for a direct comparison on the same 40 questions.
The 10-pass candidate reduces one activation direction in 16 columns at layer
18. The 25-pass candidate halves four columns (11, 9, 29, 137) at layer 23 to
probe whether the model can end its reasoning earlier. The latter recipe was
chosen before the last three development passes. These supplementary edits are
recorded in `proposed_candidates.json` and scored using `compare_candidates.py`.

## ORCD run

The run directory is `/orcd/scratch/orcd/013/lesterhg/astra-qwen-feedback-20261129.eExdeJ`.
The setup job is `30931638`, the development and primary evaluation job is
`30931639`, and the proposed edit evaluation job is `30932768`.

After setup, the GPU process watches `inbox/` for JSON requests and writes
feedback to `outbox/`. The process releases the GPU after twelve minutes
without work. The logs and frozen selections survive a restart. Final batch
predictions and summaries go into `final/` and `proposed_eval/`.

## Development results

Each row compares a fixed recipe with the original on the same development
questions and sampling seeds. All 25 development passes completed, including
the three teacher-forced traces used to guide editing.

| Proposal | Passes | Original correct | Edit correct | Original at limit | Edit at limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 18 projection | 8–10 | 1/12 | 0/12 | 11/12 | 12/12 |
| Layer 16 four-column gain | 11–12 | 1/8 | 0/8 | 7/8 | 8/8 |
| Layer 23 sixteen-column gain | 13–14 | 1/8 | 0/8 | 7/8 | 8/8 |
| Layer 23 stopping-token gain, 64 columns | 15, 17, 19, 21 | 1/16 | 0/16 | 15/16 | 16/16 |
| Layer 23 stopping-token gain, 16 columns | 16, 18, 20, 22 | 1/16 | 0/16 | 15/16 | 16/16 |
| Layer 23 stopping-token gain, four columns | 23–25 | 1/12 | 0/12 | 11/12 | 12/12 |

The original emitted the thinking-stop token on two of the 16 practice
questions. The three edits selected specifically to affect that token did
not emit it on their matched practice questions. The offline projection and
logit analyses nominated interventions without spending inference passes.
They did not measure what the complete model would generate under a patch.

## Held-out results

ORCD setup `30931638` completed in 45 seconds. Development and primary
evaluation `30931639` completed in 14 minutes 54 seconds, and the proposed
edit comparison `30932768` completed in 4 minutes 44 seconds. All three jobs
exited with code 0. The two primary budget selections both used the original
weights and inherit the original score below.

| Model on the same 40 GSM8K test questions | BF16 values changed | Correct | At token limit | Newly correct | Newly wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B original | 0 | 1/40 | 39/40 | 0 | 0 |
| Astra's 10-pass proposal, layer 18 | 16,065 | 0/40 | 40/40 | 0 | 1 |
| Astra's 25-pass proposal, layer 23 | 4,096 | 1/40 | 39/40 | 1 | 1 |

The two concrete proposals changed different layers. The extra feedback led to
a different intervention, which answered one previously missed question and
lost the original's one correct answer. Accuracy and the token-limit count
were unchanged relative to the original at 25 passes. Both paired exact
McNemar p-values were 1.0. These are small-sample results under the pilot's
short generation cap, where almost all responses were truncated.

The aggregate results are in `proposed_eval/summary.json` on ORCD (SHA-256
`012fbb1a70026e8f7b28e7970c04773c837194aa6dcc6ae89cdecb8d73aca88b`).
The per-edit receipts name the tensors, weight hashes, and edit magnitudes.
The 25-pass transcript is recorded in `requests.jsonl` and `outbox/`.

## Exact GPT-6 Astra rerun

The separate rerun uses `gpt-6-astra` at high reasoning effort. It requests
checkpoints at 10, 25, and 50 cumulative development passes. A fresh editor
session gets the new development outputs. ORCD job `30934069` uses the same
pinned Qwen weights, GSM8K samples, decoding settings, and scoring rules as
the earlier run. The run directory is
`/orcd/scratch/orcd/013/lesterhg/gpt6-astra-qwen-20261129.OHKauL`.

At pass 10, Astra's layer-19 projection changed 62,733 stored weights. It
scored 0/16 on practice compared with 1/16 for the original. The editor
kept the original and saved the proposed edit for the independent test
comparison. The worker was requeued at this checkpoint to load the editor's
requested closing-token diagnostic. The same pass ledger and frozen edits
carry across the requeue.

At pass 25, Astra kept the original and saved a separate edit that multiplies
two layer-23 columns by 1.5 (2,048 values). It had estimated their effect on
the end-of-thinking token using an actual forward pass and recomputation of
the final normalization and readout. This edit scored 0/16 on each of two
development seeds. One second-seed response finished and gave a wrong answer.

At pass 50, Astra kept the original and nominated a layer-23 projection that
attenuates the shared direction between two observed restatements. Its
0.25, 0.5, and 1.0 scale recipes each scored 0/16 on the original development
seed. Every response reached the 768-token cap. The tiebreak selected the
smallest scale for the separate test comparison, which changed 31,592 stored
values. `restatement.py` derives the shared contrast from four saved passes.

The runner completed 50 recorded development requests and froze the three
comparison edits before opening the test set. The editor used one cumulative
trajectory. The 40 test problems and one rollout per problem follow the earlier
pilot so the two editor runs share a baseline.

### Exact GPT-6 Astra held-out scores

ORCD job `30934069` completed with exit code 0. The worker's final allocation
ran for 27 minutes 38 seconds. The run has 50 feedback receipts, three frozen
selection receipts, and one final receipt, with zero recorded request errors.

| Model on 40 GSM8K test questions | BF16 values changed | Correct | At token limit | Newly correct | Newly wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 0 | 1/40 | 39/40 | 0 | 0 |
| 10-pass layer-19 projection | 62,733 | 1/40 | 39/40 | 1 | 1 |
| 25-pass layer-23 column gain | 2,048 | 1/40 | 39/40 | 1 | 1 |
| 50-pass layer-23 restatement projection | 31,592 | 0/40 | 40/40 | 0 | 1 |

Both the 10-pass and 25-pass proposals solved test row 655 and lost the
original's correct answer on row 215. The 50-pass proposal emitted no
end-of-thinking token on any test response. The primary selection stayed
with the original at all three budgets.

The final aggregate is in `final/summary.json` on ORCD (SHA-256
`13396cea60f76a75c79a0fa82f607e2e470978135bf1186263dc4031251d9a3e`).
The edited weights and exact tensor fingerprints are in the three
`frozen-*/` directories. The 768-token ceiling dominated this small pilot's
scores. Compare the observed outcomes under that cap with the paper's separate
trajectories, max effort, and much longer generations in mind.
