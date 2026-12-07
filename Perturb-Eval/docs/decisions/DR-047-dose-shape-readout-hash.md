# DR-047: system config hashes cover `dose_shape`, not all of `data/dose.py`

Date: 2026-12-07. Status: accepted. Scope: `models/manifest.py` (`system_config`, cellgemma and profile-system
branches).

## Problem
The CellGemma and profile-system configs (C2S, Pythia, Gemma-2) included `_src_sha(data/dose.py)`, the hash of the
whole module. Their engines turn predicted per-dose labels into a `dose_shape` answer and use only
`dose.dose_shape`. The module also holds the P09 label builder and its summary.

Fixing that summary (`shape_distribution`, 2026-12-07) therefore moved the system config hash, and so every request
id, of six served systems, although no served behaviour changed. A request id that moves without a behaviour change
forces regeneration and breaks replay. One that does not move after a real change would replay stale answers.

## Decision
The `dose_shape` entry of `readout_sha256` is now `_dose_shape_sha()`: the sha256 of `dose_shape`'s source and its two
constants (`_SIGN`, `DOSE_ORDER_NM`), which are everything it reads. A test checks both directions:
- changing `DOSE_ORDER_NM` moves the hash;
- replacing the summary helper does not.

## Effect and timing
This is a one-time change of the affected systems' config hashes.

Hashes are per served engine, the `engine` argument `run predict` passes (`vllm-c2s` for every profile system,
`vllm-composite`, the CellGemma engine from `cellgemma.yaml`):

| system | engine | new hash | checked against |
|---|---|---|---|
| `cellgemma_e4b` | `hf-cellgemma` (production, DR-004) | `67db0807…` | `run cellgemma-hf-plan` receipt (tag `pilot2`) |
| `cellgemma_e4b` | `vllm-cellgemma` | `a4a21269…` | — |
| `c2s_original_410m` | `vllm-c2s` | `4c8ca655…` | pilot predict summary, job 32049222 |
| `c2s_scale_2b` | `vllm-c2s` | `1e1a6f65…` | pilot predict summary, job 32049222 |
| `c2s_scale_27b` | `vllm-c2s` | `7c335b0a…` | — |
| `pythia_410m` | `vllm-c2s` | `347cdf09…` | — |
| `cellgemma_plus_qwen3_8b` | `vllm-composite` | `0257726a…` | — |

(The first version of this table computed the C2S, Pythia and composite rows with engine names that no predict path
uses, `vllm-completions` and `composite`. Those values were never served.)

It was made before any of them had a predict summary in the protocol-3 pilot runs:
- the pilot jobs for C2S (32049222), Pythia (32056110) and 27B (32054143), the CellGemma cache predict and the
  composite smokes had not started. Pythia and 27B were later resubmitted on the P05 k7 union (32063964,
  32064095);
- CellGemma production generation (32030371) does not use the config hash, and its profile cache is keyed by the
  exact model input.

Calibration runs (`calib-c2s-20261207`, `calib-cellgemma-20261207`) keep their recorded hashes. Their calibrators are
frozen files, and `calibrator_sha256` already sits inside the config. Chat systems never hashed `data/dose.py`, so
they are unchanged.
