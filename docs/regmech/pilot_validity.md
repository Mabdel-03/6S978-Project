# RegMech M2 dev-pilot validity report and freeze derivation

Pilot: `bm-regmech-dev/pilot_v1`, runs `regmech_pilot-f1d0fef0`, 66680 scored trials (dev split only; the eval split stayed sealed). Derived 2026-12-07T00:49:04; the decisions below are written to `configs/regmech/freeze_m2.yaml`, whose SHA-256 the eval freeze record pins.

## Validity in the pilot

| model | B_missing | C_grounded | A | atomic |
|---|---|---|---|---|
| bioposttrain-1.7b-dna-rl | DOES_NOT_TEST (collapsed) | DOES_NOT_TEST (collapsed) | TESTS | TESTS |
| bioreason-1.7b | TESTS (exploratory) | NOT_RUN | NOT_RUN | TESTS |
| bioreason-1.7b-te | TESTS (exploratory) | DOES_NOT_TEST (collapsed) | TESTS | TESTS |
| bioreason-1.7b-vep-dna-te-v2 | NOT_RUN | TESTS | NOT_RUN | TESTS |
| qwen3-1.7b | TESTS (exploratory) | TESTS | TESTS | TESTS |
| qwen3-32b | DOES_NOT_TEST (collapsed) | TESTS | TESTS | TESTS |
| qwen3-4b | DOES_NOT_TEST (collapsed) | TESTS | TESTS | TESTS |

## Decisions

1. **QC / replicates / high precision**: unchanged from the build (`kim2021_v1_9708bbe971`): {'min_reps': 2, 'q2_min_barcodes': 3, 'q3_min_construct_dna': 100, 'q4_loo_drop': 0.1, 'q4_min_library_frac': 0.25, 'q6_max_se_y': 1.0, 'q7_exclude': 0.25, 'q7_flag': 0.1}; replicates {'0': [1, 2, 3, 4], '3': [1, 2, 3, 4], '6': [1, 2, 3, 4]}.
2. **c** = 2.05 (delta = 0.05 log2 = 0.0244 loss).
3. **Prompts**: `regmech_prompts_v1` (19 files hashed).
4. **Token budget** (truncation rule):

| model | pilot truncation | cut in think | limit | budget | policy |
|---|---|---|---|---|---|
| bioposttrain-1.7b-dna-rl | 0.138 | 0.175 | 0.10 | 16384 | regmech_sampled_16k |
| bioreason-1.7b | 0.029 | 0.258 | 0.10 | 12288 | regmech_sampled |
| bioreason-1.7b-te | 0.171 | 0.324 | 0.10 | 16384 | regmech_sampled_16k |
| bioreason-1.7b-vep-dna-te-v2 | 0.000 | 0.001 | 0.10 | 12288 | regmech_sampled |
| qwen3-1.7b | 0.068 | 0.065 | 0.10 | 12288 | regmech_sampled |
| qwen3-32b | 0.073 | 0.072 | 0.05 | 16384 | regmech_sampled_16k |
| qwen3-4b | 0.039 | 0.039 | 0.10 | 12288 | regmech_sampled |

5. **Model matrix** (G6 on the sanity items):

| model | execution | strict JSON parse | minimal parse | strict supported | minimal supported |
|---|---|---|---|---|---|
| bioposttrain-1.7b-dna-rl | batch | 0.890 | 1.000 | no | yes |
| bioreason-1.7b | harbor | - | - | no | no |
| bioreason-1.7b-te | harbor | 0.980 | 1.000 | yes | yes |
| bioreason-1.7b-vep-dna-te-v2 | harbor | 0.000 | 1.000 | no | yes |
| qwen3-1.7b | harbor | 1.000 | 1.000 | yes | yes |
| qwen3-32b | harbor | 1.000 | 1.000 | yes | yes |
| qwen3-4b | batch | 1.000 | 1.000 | yes | yes |

Declared unsupported before any outcome: {'chatnt': 'interface_cannot_carry_prompt'}.

6. **Native cache**: evo2_cache_te (official Evo2 path); secondary evo2_cache (blocked path, as served; condition full_native@blocked).
7. **Attempts**: bioposttrain-1.7b-dna-rl primary 3 / secondary 3 (max ratio 4.598); bioreason-1.7b primary 3 / secondary 3 (max ratio -); bioreason-1.7b-te primary 3 / secondary 3 (max ratio 5.299); qwen3-1.7b primary 3 / secondary 3 (max ratio 1.300); qwen3-32b primary 3 / secondary 1 (max ratio 0.007); qwen3-4b primary 3 / secondary 3 (max ratio 0.179)
8. **Wrong DNA**: donor quartet with the same canonical label, eval split, different component, matched spacing bin and GC tertile; recipient values and labels kept; eval seed 4242.
9. **C strata**: controlled_v1 (structure hold-out classes, depth, prior-interference strata).
10. **Collapse thresholds**: {'additive_copy_rate_max': 0.8, 'modal_share_max': 0.5, 'cross_condition_identity_max': 0.9, 'c_accept_share': [0.35, 0.65]}.
11. **G9 branch**: `inconclusive:exploratory` -- B runs as planned; a model can still earn the claim via H1+H2.
12. **Eval size** (n_req components for delta at power 0.80):

| model contrast | sigma_d | n_req | eval components | MDE (loss) at available | powered |
|---|---|---|---|---|---|
| bioposttrain-1.7b-dna-rl|H1:native | 0.1097 | 159 | 241 | 0.020 | yes |
| bioposttrain-1.7b-dna-rl|H1:raw | 0.1626 | 349 | 241 | 0.029 | no |
| bioreason-1.7b-te|H1:native | 0.1659 | 363 | 241 | 0.030 | no |
| bioreason-1.7b-te|H1:raw | 0.2017 | 537 | 241 | 0.036 | no |
| qwen3-1.7b|H1:raw | 0.1391 | 255 | 241 | 0.025 | no |
| qwen3-32b|H1:raw | 0.0058 | 1 | 241 | 0.001 | yes |
| qwen3-4b|H1:raw | 0.0566 | 43 | 241 | 0.010 | yes |

13. **Analysis plan** sha256 `a435612a9a46ce274135a6805a2f7cf3c6e38fa40f4f6b6f5bc1b03206fb6e4a`.

