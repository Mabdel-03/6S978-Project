# pythia_410m — Pythia-410M, exact parent of C2S-Pythia-410M (frozen native, C2S profile protocol)

System: `pythia_410m` (`configs/models/systems.yaml`: class `base_lm`, `parent_of: c2s_original_410m`, regime
`frozen_native`, engine `vllm`, `required: false`; opted in 2026-12-06). Decision: DR-027. Spec §11.8.

Code: exactly the C2S profile path (`models/c2s.py`, `services/c2s_engine.py`, `ProfileEngine`). It differs only in
the serving block. See `c2s_original_410m.md` for the template, phrase, parser, rank model, Δ̂ and query readout.

## Release and lock

- Checkpoint `EleutherAI/pythia-410m` @`9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`.
- Lock `locks/models/pythia_410m.json`: `files_digest` `26a86845…`, 6 files, licence `apache-2.0`,
  `GPTNeoXForCausalLM`, `max_position_embeddings` 2,048.
- Upstream weights were committed 2023-04-04, and the repository was updated 2023-07-09 (HF file history).
- Training data, model card quote: "This model was trained on [the Pile](https://pile.eleuther.ai/), a dataset …"
  and "The Pile was **not** deduplicated before being used to train Pythia-410M." The Pile is a fixed 2020 corpus
  (arXiv 2101.00027, 2020-12-31) of academic writing, web, prose, dialogue and code. Exposure goes in
  `exposure_matrix.csv`. DR-027: "none of the measured benchmark sources are `exposure_confirmed` for any parent".
- The pinned revision is `main`, which the card says equals `step143000`. Each model saw 299,892,736,000 tokens.

## Serving, sampling and caps (`serving.yaml` `profile_systems.pythia_410m`)

| Setting | Value | Child (`c2s_original_410m`) |
|---|---|---|
| engine | vLLM 0.21.0 `/v1/completions` | same |
| `max_model_len` | **2,048** (checkpoint positions) | 8,192 |
| decoding | `temperature: 0.0` (greedy); "same greedy decoding as its C2S child (base LM; no vendor sampling)" | same |
| `top_genes` (control sentence) | **200** | 1,000 |
| budget | `min(4 × 200 + 32, 2,048 − prompt tokens)` = 832 when it fits | 4,032 |
| template | `t10` (verbatim tutorial-10 prompt) | same |
| calibrator | `null` | same |

Why 200 genes (DR-027): the tutorial-10 prompt plus the `4 × N + 32` budget must fit 2,048 positions. Measured with
the locked Pythia tokenizer over all 65 control assets of `public_assets/v0.1.0`:
- at 200 genes the worst case is a 732-token prompt plus an 832-token budget, 1,564 of 2,048;
- at 250 genes the worst case is 1,935, which leaves 113 tokens for long compound and dose phrases.

## Native input mapping per view

These are identical to the child, except that the control sentence is the matched-control pseudobulk's top
**200** genes:
- `baseline_profile`: one t10 prompt per (condition, control asset);
- `metadata_only` and views without a profile: `unsupported_interface`;
- intervention kinds other than CRISPRi, CRISPRa and chemical: no profile.

## Output mapping, readout and fitted components

These are identical to the child: first line, the universe parser, a rank model refitted per control asset, Δ̂,
and the `ProfileEngine` query maps. The universe is the control asset's full symbol set, not the 200-gene sentence,
so genes the parent emits outside its prompt still read out. **No calibrator** is fitted.

## Supported and unsupported interfaces

- Supported: P01–P09 profile kinds in `baseline_profile` views, as for the child.
- `unsupported_interface`: I01, I02, M01, M02, M04, S01–S03, `metadata_only`. The shared text protocol is **not**
  run on Pythia, because it is a base LM with no chat template.
- `configs/tasks.yaml` class `base_lm` lists S as `exploratory`, but the engine refuses S (see the G7
  inconsistencies list).

## Parity and smoke (G5)

**Not yet measured.**
- `configs/models/parity.yaml` declares no block for `pythia_410m`. The child's HF↔vLLM criteria (`c2s`) would
  apply if one were run.
- There is no smoke, pilot or predict summary on disk.
- Results would appear under `$PE/runs/<run>/predict/pythia_410m.*.json` and `$PE/reports/pilot_g6/`.

## G6 dev pilot

**Not yet run.** The pilot run `pilot-g6-20261207` has no `pythia_410m` summary.

## What the parent comparison does and does not isolate

- Same template, decoding, readout and engine as the child, but a **200- versus 1,000-gene** control sentence and a
  832- versus 4,032-token budget (DR-027). The child–parent difference is confounded by input length and budget. It
  is reported with that caveat, never as a pure training effect.
- The base LM was never trained on cell sentences. The expected native behaviour is free continuation; the parser
  counts every non-gene word in `n_unknown`. That is a property of the control, not a failure to fix.

## Modifications from upstream

- Pythia has no perturbation protocol of its own. It is given the child's tutorial-10 protocol unchanged except for
  the sentence length (DR-027).
- Served at its native 2,048 positions; no RoPE extension is applied.
