# RegMech: a Harbor eval of reasoning about regulatory DNA

RegMech tests whether a biological reasoning model **reads the DNA it is given and composes what it reads** into a
correct conclusion. It is built from the Kim et al. 2021 primary-keratinocyte reporter assay (MPRA, GEO
GSE158477) and from a controlled synthetic track. Every task is a Harbor task (schema 1.4, Singularity sandbox),
scored by a stdlib verifier inside the sandbox and re-scored byte-identically on the host.

The design goal is an eval that can return a positive result **and** say when a setup does *not* test the
capability. Earlier evals in this repo could not do the latter: models that emit a constant verdict score the
label rate, and benchmarks without DNA signal reward text priors. RegMech therefore gates every claim:

| Safeguard | What it rules out | Where |
|---|---|---|
| Step-0 signal gate (G9) | claiming DNA use on a target the DNA cannot predict | `bm/regmech/baselines.py`, `results/regmech/step0/` |
| Controlled C track (matched sets of 5) | constant, graph-only and DNA-only answerers | `bm/regmech/controlled.py` |
| Ablation ladder on the same queries | "reads DNA" claims without a wrong-DNA / no-DNA control | `configs/regmech/conditions.yaml` |
| Collapse preconditions | reading a constant answerer as "does not use the input" | `bm/regmech/analysis.py` |
| Typed, verified evidence claims | unsupported or hallucinated rationales | `bm/regmech/scoring.py` |
| Validity matrix (track x model) | reporting a number for a cell the eval cannot measure | `results/regmech/<release>/` |

The full specification is [spec_v0.1.0.md](spec_v0.1.0.md); deviations are in the decision log
(`$R/bm/regmech/decision_log.jsonl`, written by `regmech decisions record`).

## Tracks

| Track | Question | Scored on |
|---|---|---|
| `protocol_sanity` | can the model emit the answer protocol at all | echo of a given value |
| `atomic` | can it read the input (edit counts, positions, substrings, identity) | exact answer |
| `A_observed`, `A_premise` | can it compose *given* measurements (contrasts, interaction, premise updates) | exact contrasts |
| `B_missing` (primary) | predict the hidden double-scramble activity y11 from DNA + the three visible states | bounded loss on y11 |
| `B_panel`, `B_transport` | predict all four states / transport across days (secondary) | bounded loss |
| `C_grounded` | evaluate sequence predicates on synthetic DNA and a rule graph over them | exact 0/1 output |

`B_missing` conditions share their queries, so each contrast is paired: `full` (native handles or raw text) vs
`annotations_only`, `no_dna`, `matched_wrong_dna` (a donor quartet with the same label, other component), and
`oracle_sequence_facts`. `C_grounded` renders the same episode as `c_symbolic` (predicate values given),
`c_raw`, `c_native`, minimal-protocol variants, and `c_atoms_*` (one predicate, no graph).

Two answer protocols are scored and never pooled: strict JSON (`regmech.answer.v1`) and the minimal protocol
(`regmech.answer_min.v1`, last line `Answer: <number>`), which keeps native models measurable when they cannot
produce JSON.

## Layout

```
configs/regmech/            source, splits, conditions, models (capability registry), releases, gates,
                            analysis_plan.yaml, controlled_v1.yaml, plans/*.yaml
src/dnaharness/bm/regmech/  contracts, sources, measure, grouping/splits, motifs, episodes, controlled(+_episodes),
                            render, scoring, harbor_export (writer), planner, batch, collect, retry, agree,
                            baselines (G9), analysis, gates, freeze, evo2_verify, cli
src/dnaharness/harbor_ext/  regmech_agents.py (direct + probe agents), singularity_guard.py
slurm/                      regmech_cpu_harbor.sbatch, regmech_batch.sbatch (+ serve_and_run.sbatch)
tests/regmech/              unit + plumbing tests
$R/bm/regmech/              private data: source, curated, measure, splits, motifs, controlled, step0, gates, freeze
$R/datasets/bm-regmech-*/   releases: <release>/{release_manifest.json, _meta/, <condition>/<task>/}
$R/regmech/runs/<run_id>/   plan, expected ledger, allocations, trials.jsonl (never inside Harbor job dirs)
results/regmech/            small reports (step0, per release)
```

A release's `_meta/` holds the private index (gold), payload, handles and sequences. It is never mounted into a
sandbox or read by a model adapter; the batch runner reads only `instruction.md` and `environment/inputs.json`.

## Supported model matrix

Declared in `configs/regmech/models.yaml` **before any outcome**; the planner writes every unsupported
(model x condition) cell into the expected ledger with its reason, so nothing is dropped silently. Conditions per
track: sanity 2, atomic 3, A 4, B_missing 11, B_panel 2, B_transport 2, C 7 (31 in all; `native` = DNA handles
resolved to Evo2-1B embeddings, `raw` = sequences as text).

| model | role | execution | Evo2 cache | conditions run | not run (reason) |
|---|---|---|---|---|---|
| `bioreason-1.7b-te` | native primary (BioReason-style DNA-LLM, official Evo2 embeddings) | Harbor (gateway) | `evo2_cache_te` | all 31 | - |
| `bioreason-1.7b` | native secondary: the same checkpoint on the as-served (blocked) Evo2 cache | Harbor | `evo2_cache` | `b_missing_native`, `b_missing_wrongdna_native`, `atomic_native` | the rest (secondary cache arm only) |
| `bioposttrain-1.7b-dna-rl` | native secondary (bio-posttrain DNA, RL) | batch (offline vLLM, same renderer) | `evo2_cache_te` | all 31 | - |
| `bioposttrain-1.7b-dna-sft` | native secondary (bio-posttrain DNA, SFT) | batch | `evo2_cache_te` | all 31 | optional cell |
| `bioreason-1.7b-vep-dna-te-v2` | VEP-trained native control | Harbor | `evo2_cache_te` | protocol_sanity, atomic, C_grounded (12) | A, B (`tracks_only`: a variant-effect model, not an activity model) |
| `qwen3-1.7b` | base text model (= the DNA-LLMs' backbone) | Harbor | - | the 21 non-native conditions | native conditions (`no_native_dna_interface`) |
| `qwen3-4b` | base text, 4B | batch | - | 21 non-native | native (`no_native_dna_interface`) |
| `qwen3-32b` | strong text model (TP2 on 2 x A100-80GB) | Harbor | - | 21 non-native | native (`no_native_dna_interface`) |
| `bioposttrain-1.7b-cpt` | bio continued-pretraining, text | batch | - | 21 non-native | native; optional cell |
| `chatnt` | DNA-LLM | none | - | - | all (`interface_cannot_carry_prompt`: one sequence, <= 512 English tokens, Yes/No first token) |
| BioReason-Pro, Evolla | protein models | none | - | - | all (no DNA interface) |
| `control-b4`, `control-dnahash`, `control-b10` | C7 control systems (negative, sensitivity-only, positive) | CPU answerers through the same ledger/collector/scorer | - | B_missing raw + no-DNA conditions (6) | everything else |

Also never run: the minimal protocol on `B_panel` (`min_protocol_single_primitive`: it answers one primitive). The
pilot's G6 result (strict JSON parse >= 0.90 / minimal parse >= 0.95 on the sanity items) and the per-model token
budget are frozen into `configs/regmech/freeze_m2.yaml` by `python -m dnaharness.bm.regmech.m2`.

## Runbook (source to report)

Environments: `$R/envs/main` (Harbor 0.27, pytest; every CLI below), `$R/envs/bm-brp` (scikit-learn; step-0
baselines, controls, controlled-corpus audit via `slurm/bm/bm_cpu_py.sbatch`), `$R/envs/serve` (vLLM; gateway serving
and the batch runner). Before any sandbox: `module load apptainer` and unset the four `*BIND*` variables (the sbatch
scripts do this). Heavy CPU work goes through Slurm, not the login node. `cli` below is
`PYTHONPATH=src $R/envs/main/bin/python -m dnaharness.bm.regmech.cli`.

```
# M0 -- source truth (stop on any checksum / inventory / mapping failure)
cli source download && cli source audit                 # pinned bytes, G1/G3 inventory, R1-R4 state mapping
python -m dnaharness.bm.regmech.motifs fetch            # JASPAR 2024 + HOCOMOCO v11 (pinned)
python -m dnaharness.bm.regmech.motifs verify-source --curated <build>
cli measure                                             # log-ratio estimator, uncertainty, QC, attrition, c
cli group && cli split                                  # components (homology graph), region_holdout_v1 (G5)
python -m dnaharness.bm.regmech.controlled build ... && ... controlled audit --corpus <dir>   # C corpus (G8)

# M1 -- plumbing
cli tasks build --release smoke_v2                      # every oracle reproduces its gold on the host (G7)
cli jobs render --plan configs/regmech/plans/smoke_cpu.yaml && bash $R/regmech/runs/<run>/allocations.sh
cli collect --run <run> && cli smoke-gate --run <run>   # + plans/smoke_mock.yaml (real Gateway, stub backend)

# Step 0 -- signal gate (train/dev only; eval sealed)
cli evo2 export ... ; sbatch slurm/evo2_cache.sbatch ...  # official-path Evo2 caches (L40S/H100), then
python -m dnaharness.bm.regmech.evo2_verify prep|verify --release <rel> ...   # coverage + recompute identity
sbatch --export=ALL,MOD=dnaharness.bm.regmech.baselines,ARGS=all slurm/bm/bm_cpu_py.sbatch   # -> step0/g9.json

# M2 -- dev pilot
cli tasks build --release pilot_v1 && cli tasks build --release agree_v1
cli jobs render --plan configs/regmech/plans/smoke_gpu.yaml      # real checkpoints; cli smoke-gate --real
cli jobs render --plan configs/regmech/plans/agree_{harbor,batch}.yaml ; cli agree --harbor-run A --batch-run B
cli preflight --plan configs/regmech/plans/pilot.yaml && cli jobs render --plan configs/regmech/plans/pilot.yaml
bash $R/regmech/runs/<pilot>/allocations.sh ; cli collect --run <pilot> ; cli retry --run <pilot> --infra-only
cli jobs render --plan configs/regmech/plans/controls_pilot.yaml   # C7 controls (one CPU job)
python -m dnaharness.bm.regmech.analysis --run <pilot> --label pilot
python -m dnaharness.bm.regmech.m2 --analysis results/regmech/pilot_v1/pilot/analysis.json
                                                        # -> configs/regmech/freeze_m2.yaml + pilot_validity.md
# M3 -- locked eval
cli tasks build --release eval_v1                       # pins an immutable SIF copy
cli freeze --release bm-regmech/eval_v1 --freeze-list configs/regmech/freeze_m2.yaml
python -m dnaharness.bm.regmech.baselines eval --release bm-regmech/eval_v1   # H3 baselines (train+dev fit)
cli preflight --plan configs/regmech/plans/eval.yaml && cli jobs render --plan configs/regmech/plans/eval.yaml
bash $R/regmech/runs/<eval>/allocations.sh ; cli collect --run <eval> ; cli retry --run <eval> --infra-only
python -m dnaharness.bm.regmech.analysis --run <eval> --label eval
python -m dnaharness.bm.regmech.gates --release bm-regmech/eval_v1 --analysis results/regmech/eval_v1/eval/analysis.json
python -m dnaharness.bm.regmech.report --release bm-regmech/eval_v1 --label eval   # -> docs/regmech/report.md
```

Stop and report (spec 24.4) on: a checksum or inventory mismatch, an ambiguous join or mapping-rule failure, a
hidden target becoming visible, a split-independence failure, silent truncation, a scorer that cannot reproduce its
own gold, or an effective serving configuration that differs from the declared one. A failed G9 is not a stop: B
continues as exploratory and the grounded-reasoning claim rests on C.

## CLI reference

All commands run from the repo with `PYTHONPATH=src DNAH_ROOT=$R` and `$R/envs/main/bin/python -m
dnaharness.bm.regmech.cli`:

```
tasks build --release <name>                 # configs/regmech/release.yaml -> $R/datasets/bm-regmech-*/<name>
jobs render --plan configs/regmech/plans/X   # -> $R/regmech/runs/<run_id>/{expected_ledger.jsonl, allocations.sh}
bash $R/regmech/runs/<run_id>/allocations.sh # Harbor jobs (serve_and_run / CPU) and batch jobs
collect --run <run_id>                       # ledger-first collection, host re-scoring
smoke-gate --run <run_id> [--real]           # plumbing gate (M1); --real for real checkpoints
retry --run <run_id> --infra-only            # archive + resume infra failures only
agree --harbor-run A --batch-run B           # Harbor-vs-batch render/fingerprint/seed/decoding equality
freeze --release bm-regmech/eval_v1 --freeze-list configs/regmech/freeze_m2.yaml
preflight --plan configs/regmech/plans/eval*.yaml
```

Analysis and gates: `python -m dnaharness.bm.regmech.analysis --run <id> [--run ...] --label <l>` and
`python -m dnaharness.bm.regmech.gates --release <family>/<release> --analysis <analysis.json>`.

## Infrastructure notes

* Harbor 0.27's Singularity environment reserves a port by binding and closing a socket, then starts the server; a
  concurrent trial could grab the same port and run its commands in another trial's container. RegMech's smoke
  caught this; `harbor_ext/singularity_guard.py` (loaded through `slurm/pyhooks/sitecustomize.py` for every Harbor
  process) holds a file-lock lease per port and checks a per-trial nonce through `/staging` before a container is
  used. Opt out with `DNAH_SINGULARITY_GUARD=0`.
* Unset `APPTAINER_BINDPATH` / `APPTAINER_BIND` / `SINGULARITY_BINDPATH` / `SINGULARITY_BIND` before sandboxes (the
  apptainer module exports lab storage).
* Native models read Evo2-1B embeddings from a cache: `evo2_cache_te` (official TE-FP8 path, built on L40S/H100)
  for the primary native cells; `evo2_cache` (the as-served blocked path) only for the `bioreason-1.7b` secondary.
  `evo2_verify.py` checks coverage and recompute identity per release.
