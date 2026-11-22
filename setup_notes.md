# Setup findings before GPU allocation

## Runtime verified on 2026-11-12

Evo2 is operational on the RTX 6000 Ada using the released fork's PyTorch-linear
fallback. All 9,802 required token-level cache entries are complete. The stored
cache identity records the observed encoder revision, layer and preprocessing
manifest hash. No encoder parameters were trained or edited.

Installed inference packages include Torch 2.8.0+cu128, vLLM 0.11.0,
Transformers 4.57.3, Evo2 0.6.0, Vortex/vtx 1.1.0 and an official FlashAttention
2.8.3 wheel. The analysis environment separately pins the paper's NumPy 2.5.1,
SciPy 1.18.0 and scikit-learn 1.9.0 versions. Full GPU package versions are saved
on the persistent disk in `runs/gpu_requirements.lock`.

Two runtime metadata conversions were needed for the newer checkpoint format:
the equivalent top-level RoPE theta, and moving its list of extra special tokens
to the older additional-special-token field. The original checkpoint files and
tensor values are retained unchanged. The DNA pad ID remains 151670. Prompt and
DNA input IDs were compared directly with the upstream processor on eight dev
queries and matched exactly.

The final inference path uses vLLM with greedy temperature zero, a 2,048-token
limit and the original stop-token conventions. Decode CUDA graphs accelerate
generation; uncompiled prefill has read-only hooks for all 28 block residuals
and the initial embedding. Layer features come from the same model execution
as generation, and are checked by request ID and initial embedding. Earlier
Hugging Face and kernel-throughput checks are retained as setup records, not
mixed into the primary baseline.

## Sources inspected

- [Weight-space programming, Experiments 7 and 8](https://rikiyat.github.io/blog/weight-space-programming/): use activation inspection to connect weights to behavior; reasoned edits and budgeted forward evaluation, without neural-weight training.
- [Bio-Mirage paper](https://arxiv.org/html/2610.00898v1), especially A.2 and B.3.1.
- The pinned local clones of [bio-mirage](https://github.com/mims-harvard/bio-mirage), [bio-posttrain](https://github.com/mims-harvard/bio-posttrain), and [BioReason](https://github.com/bowang-lab/BioReason).
- [Tinker model catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) and [client/input API](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/).
- Prime [API-key setup](https://docs.primeintellect.ai/api-reference/api-keys) and [persistent disks](https://docs.primeintellect.ai/api-reference/managing-disks).

## Model pipeline details established by source inspection

Use `vendor/bio-posttrain/BioReason` as `INPUT_USE_DNA_REPO`. That bundled fork
contains the Evo2 compatibility helpers and FP8 override; the separate
`vendor/BioReason` checkout lacks those helpers. Merely setting the environment
variable while loading the latter checkout would not establish the correct path.

Source `vendor/bio-mirage/setup/dna_runtime_env.sh` in the GPU environment.
It sets `BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1` and `TORCHDYNAMO_DISABLE=1`.
Verify actual encoder construction uses the bundled fork's `load_evo2`.

The downloaded `dna_model_config.json` specifies `evo2_1b_base`,
`blocks.20.mlp.l3`, a 1,920-to-2,048 projection, and a 2,048 DNA token limit.
It declares a 2,048 text limit; the paper runner defaults to 1,280. Preserve the
paper's preprocessing and confirm no question truncation before freezing the
evaluation configuration. The paper preparation script windows around the
first sequence difference with 1,024 bases per side, then tokenizes/truncates.
Never silently switch to the first 2,048 bases of an unwindowed sequence.

The text checkpoint puts `rope_theta=1000000` inside `rope_parameters`.
The paper runner explicitly checks older-loader compatibility. If needed,
adapt a local configuration copy with the equivalent top-level setting,
recording the adaptation and preserving the immutable original files.

The downloaded generation configuration enables sampling. Override it
explicitly with greedy decoding; do not inherit its temperature/top-p defaults.
The upstream runner allows 2,048 generated tokens and stops on `<|im_end|>`.
The scorer prioritizes the `Answer:` segment and falls back to the whole
generation, and applies the original gold-label semicolon convention.

Cache **unprojected token-level** Evo2 embeddings, retaining sequence and
preprocessing hashes, condition seeds, checkpoint revision, dtype and shape.
Project from that cache with the current projector for each candidate; caching
only baseline projected tensors would silently bypass projector edits.
Mean-pooled vectors alone cannot replace the token embeddings used by Qwen.

Do not run `analysis/extract_evo2_raw.py` unmodified: it imports
`input_use.models.bioreason.diagnose_evo2`, absent from this published checkout.
The released runner and bundled BioReason fork provide the required primitives.
The bundled Evo2 install shell script also assumes Harvard cluster modules;
adapt its package requirements to the selected pod image instead of executing
its cluster-specific module commands. The two-hour Evo2 installation limit
was met: an actual encoder forward succeeded within minutes of installation.

## Paid-resource access

Authenticated availability checks selected the cheapest compatible available
offer with persistent storage. The current pod and actual rates are recorded in
`infra/` and the ledger. Disk billing continues separately from pod lifetime;
the watchdog and periodic billing reconciliation remain active.

The current Tinker catalog does not list the requested custom BioReason
checkpoint. The inspected public client API documents hosted model IDs and
token-based inputs, not this custom Evo2 embedding injection path. There is no
documented core-task route in the inspected sources; Tinker stays unused and is
only considered as the optional programmer after Phases 1–5. This is an API
suitability assessment, not a failed paid deployment experiment.
