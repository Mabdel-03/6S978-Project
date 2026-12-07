# Astra attention evaluation status

Checked November 22, 2026, America/New_York, while another training run was active.

| Check | Status | Evidence or dependency |
| --- | --- | --- |
| Prime instance and storage availability | Checked | The account API returned zero single-GPU offers, an empty GPU summary, zero disk offers, and a $325.91 wallet balance. |
| Prime sandbox and dedicated endpoint access | Blocked with the workspace key | Prime returned HTTP 401 and named the missing permissions, `sandbox:read` for sandboxes and `factory:read` for deployments. The existing CLI profile has no saved credential. Prime documents a separate grant for GPU sandboxes. |
| Local weight and control verification | Passed on CPU | Rechecked both changes against the original tensors, the corresponding random controls in FP32 and BF16, and the expected effect on the attention output projection. Both exported checkpoints contain the exact recorded tensor updates. |
| Original projector and decoder input format | Passed on CPU | Restored the original 15.7 MB projector and its configuration at the pinned revision and verified their saved SHA-256 hashes. Two synthetic BF16 vectors of width 1,920 produced finite outputs of width 2,048. Both edited tokenizers map the DNA pad token to ID 151670, and both decoders use the expected hidden width. |
| Frozen scorer and archived original baseline | Passed on CPU | All frozen evaluation hashes matched. Rescoring the 96 saved development predictions reproduced 54.17% intact accuracy, 54.17% mean shuffled accuracy, and 27.27% minority accuracy. |
| Evo2 encoder smoke test and development cache rebuild | Pending | The token-level Evo2 cache and a configured local Evo2 runtime are absent. The stock evaluation uses CUDA. The previous study verified a PyTorch-linear fallback on RTX 6000 Ada. That path remains unverified on this laptop. |
| Native development comparison | Pending | Requires the development Evo2 cache and GPU headroom for matched BioReason inference. Compare the original, both edits and both fixed controls on the same 96 queries and input conditions. Measure intact accuracy, minority accuracy and intact-minus-three-shuffles accuracy. |
| Regression guard and independent confirmation | Pending | Run the existing guard if an edit improves both development metrics. The historical held-out split has already been evaluated in earlier work. An independent confirmation needs fresh evaluation data. |

The laptop check found 4.52 GiB of available system RAM and about 4.69 GiB of free
VRAM on the 6 GiB RTX 3060. The 2.04-billion-parameter decoder and projector
alone account for about 3.8 GiB in BF16, before the input embedding copy,
activations, and generation cache. Available VRAM can change during training.
The completed local checks used CPU and small slices of the stored tensors.
No new model generations or Prime charges were incurred.

Prime shared inference serves existing catalog models. Its documented
custom-weight endpoint serves a ready Model Factory training checkpoint,
and hosted evaluation can call an already-running external model endpoint.
Those paths currently lack a running endpoint for these edited checkpoint
files and the native BioReason input pipeline. [Prime inference overview](https://docs.primeintellect.ai/inference/overview), [checkpoint deployment](https://docs.primeintellect.ai/inference/checkpoint-deployments), [hosted evaluations](https://docs.primeintellect.ai/tutorials-environments/hosted-evaluations), [sandbox access](https://docs.primeintellect.ai/sandboxes/overview)

The two restored files are in `checkpoints/original`. The original decoder
is already available in `checkpoints/qwen_followup/bio17`. The exported
decoders will need the native DNA configuration and tokenizer compatibility
settings from [the prior setup notes](../../setup_notes.md) when used in
the native runner. The archived features contain pooled DNA representations
and residual summaries. Building fresh decoder inputs requires the
token-level encoder cache. [Evo2 runtime requirements](https://github.com/ArcInstitute/evo2#requirements)

## November 27 follow-up

- The laptop generated predictions for the four-query raw-DNA smoke test in
  all five arms. The full run uses the same 96 development queries, all six
  raw-text conditions, and the same batch size and decoding settings across
  arms. This run measures how the decoder responds to DNA supplied as text.
  Native BioReason uses token-level Evo2 embeddings.
- Standard attention exceeded the Windows GPU memory cap on longer prompts,
  including at batch size one. The full raw-DNA retry uses two-query batches
  with attention computed in 128-query-token chunks. Synthetic causal,
  explicit-mask, broadcast-mask, and unmasked checks matched standard SDPA.
  The earlier smoke and partial runs are preserved in `runs/astra_attention/raw_dna`.
- The native decoder is staged in `checkpoints/runtime` using a hard link to
  the existing weights. The native runner passed a CPU prompt-construction
  check using the real tokenizer and a synthetic decoder. The live encoder
  and native generation still require a compatible GPU runtime.
- ORCD accepted the verified host key and refused the laptop's SSH key.
  The project has a staged archive under `runs/astra_attention` and a Slurm
  script that uses one L40S, verifies the pinned inputs, runs a native smoke
  test, then evaluates all five arms. It requires an accessible Evo2 image.
  No files were uploaded and no job was submitted.

## November 28 ORCD submission

Submitted through the authenticated VS Code Remote SSH terminal. The
run directory is `/home/lesterhg/orcd/scratch/astra-native-20261128.kzvj1V`.
The staged inputs passed the frozen checksum check. The original decoder
weights were hard-linked from the existing ORCD project.

| Slurm job | Purpose | State at submission |
| --- | --- | --- |
| `30815190` | Build the Evo2 Apptainer image on the CPU partition | Pending scheduler priority |
| `30815193` | Run the native encoder and decoder smoke tests, build the 96-query cache, then score the original, both edits, and both random controls on one L40S | Pending successful image build |

The queued native job is the development comparison. The guard and independent
confirmation depend on its results.

### ORCD retry

Job `30815190` failed in the `%post` mount hook because the container lacked
the `/nfs` mount point. Slurm cancelled `30815193` before it started. The
staged recipe now creates `/nfs` in `%setup`, and the retry uses the compute
node's `/tmp` for container build files.

| Slurm job | Purpose | Log in the staged run directory |
| --- | --- | --- |
| `30853879` | Rebuild the image on the CPU partition | `evo2-build-30853879.log` |
| `30853880` | Run the native development evaluation on one L40S after job `30853879` succeeds | `astra-native-30853880.log` |

ORCD accounting shows that `30853879` failed with exit code `255:0` after
2 minutes 53 seconds. The retry log confirms that `%setup` created `/nfs`
on node-local storage. The `%post` container then failed to mount `/orcd`
because that destination was also absent. Slurm cancelled `30853880` before
it started. The local recipe now creates both mount points. Another build
is needed to verify the updated recipe on ORCD.

### ORCD resubmission

The corrected `containers/evo2.def` was copied byte-for-byte into the staged
run directory and its `containers` subdirectory. Both remote copies matched
the local SHA-256 `287af72956caff9f63a4e719aab9bdb0872e5fef99e4bbf213c631400acbdd4a`.
The recipe creates both `/nfs` and `/orcd` in `%setup`; the build uses
node-local `/tmp` for Apptainer temporary files.

| Slurm job | Purpose | State checked after submission |
| --- | --- | --- |
| `30869827` | Rebuild the Evo2 image on the CPU partition | `RUNNING` on `node3103` |
| `30869829` | Run the native development evaluation on one L40S after job `30869827` succeeds, using `evo2-30869827.sif` | `PENDING` on dependency |

The dependent evaluation was accepted by Slurm. Its current state is queued;
the evaluation results are not available until the image build succeeds.

### Native evaluation retry

Build `30869827` completed with exit code `0:0` in 6 minutes 19 seconds.
Evaluation `30869829` failed in the decoder smoke test with exit code `1:0`
after 1 minute 19 seconds. Transformers 5 rejected `use_model_defaults`.
The updated runner removes that argument and supplies library generation
defaults on the loaded model to preserve greedy decoding. Its source checksum
was verified against the local copy after applying the change on ORCD.

Retry `30871545` reuses `evo2-30869827.sif` and the staged encoder cache. The
failed smoke test is archived under `runs/astra_attention/native_smoke_failed_30869829`
in the staged run directory. The retry log is `astra-native-30871545.log`.

Retry `30871545` timed out at the GPU partition's 4-hour limit. It completed
the smoke test and saved the original arm's intact and three shuffle
conditions. Its saved per-condition predictions allow the native evaluator to
resume without regenerating those completed conditions. The 8-hour request was
rejected because `mit_normal_gpu` has a 6-hour maximum. Resubmission `30901632`
uses that 6-hour limit and the existing image and caches. At submission it was
pending scheduler priority. Its log is `astra-native-30901632.log`.

### November 29 development results

Slurm job `30901632` completed with exit code `0:0` in 3 hours, 3 minutes
and 11 seconds. All five arms have predictions for the same 96 ordered
development queries in the intact, three shuffle and conflict conditions
(2,400 prediction records). Each arm's metrics file matches its entry in the
summary. These comparisons use the original arm from this run as the baseline.

| Arm | Intact accuracy | Minority accuracy | Intact minus mean shuffle (pp) |
| --- | ---: | ---: | ---: |
| Original | 52.08% | 31.82% | −3.82 |
| DNA head gain edit | 46.88% | 27.27% | −6.60 |
| DNA head gain control | 54.17% | 45.45% | +3.47 |
| Gene head ablation edit | 53.13% | 22.73% | +3.82 |
| Gene head ablation control | 38.54% | 31.82% | +0.35 |

The DNA head gain edit reduced minority accuracy by 4.55 percentage points
and the intact minus shuffle gap by 2.78 points. Its matched control scored
higher on all three reported metrics. The gene head ablation edit increased
the gap by 7.64 points and reduced minority accuracy by 9.09 points. Its
matched control retained the original minority accuracy. The paired 95%
bootstrap intervals, resampled by genome, include zero for both required
metrics for both edits.

Neither edit met the planned requirement to improve both minority accuracy and
the gap. The regression guard was therefore not triggered.

The ORCD summary is at
`/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/runs/astra_attention/native_dev/summary.json`.
Its SHA-256 is `8f728188d005fb2afc6240b16b5830e9c1e143776ba023bd0bd3d793ff0a5607`.
