# Results

## Main table (episode-level CIs: hierarchical cluster bootstrap)

| experiment                                      | arm   | model      | interface   | condition   |   accuracy |   accuracy_lo |   accuracy_hi |   group_accuracy |   pair_accuracy |   pair_accuracy_lo |   pair_accuracy_hi |   minority_accuracy |   text_only_delta |   flip_rate_vs_wt |   valid_rate |   unmapped_rate |   budget_exhausted_rate |   attempted_subcall_rate |   mean_completion_tokens |   mean_dna_positions |   n_trials |
|:------------------------------------------------|:------|:-----------|:------------|:------------|-----------:|--------------:|--------------:|-----------------:|----------------:|-------------------:|-------------------:|--------------------:|------------------:|------------------:|-------------:|----------------:|------------------------:|-------------------------:|-------------------------:|---------------------:|-----------:|
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | native_raw  | no_dna      |      0.303 |         0.19  |         0.413 |            0.329 |           0.041 |              0.005 |              0.083 |               0.659 |           nan     |             0.289 |        0.994 |           0.065 |                   0     |                        0 |                  2110.3  |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | native_raw  | scramble    |      0.285 |         0.189 |         0.378 |            0.318 |           0.043 |              0.017 |              0.079 |               0.621 |           nan     |             0.297 |        0.994 |           0.067 |                   0     |                        0 |                  2229.62 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | native_raw  | wt          |      0.291 |         0.198 |         0.378 |            0.307 |           0.06  |              0.013 |              0.109 |               0.629 |            -0.012 |           nan     |        0.998 |           0.061 |                   0     |                        0 |                  2025.43 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills      | no_dna      |      0.321 |         0.231 |         0.419 |            0.337 |           0.077 |              0.034 |              0.136 |               0.545 |           nan     |             0.396 |        0.998 |           0.071 |                   0     |                        0 |                  2286.7  |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills      | scramble    |      0.303 |         0.216 |         0.402 |            0.338 |           0.067 |              0.029 |              0.126 |               0.591 |           nan     |             0.36  |        0.996 |           0.063 |                   0.002 |                        0 |                  2061.26 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills      | wt          |      0.295 |         0.198 |         0.393 |            0.313 |           0.052 |              0.022 |              0.091 |               0.553 |            -0.026 |           nan     |        1     |           0.051 |                   0     |                        0 |                  1959.93 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills_cv   | no_dna      |      0.337 |         0.239 |         0.426 |            0.349 |           0.096 |              0.042 |              0.168 |               0.523 |           nan     |             0.396 |        0.998 |           0.061 |                   0     |                        0 |                  2145.14 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills_cv   | scramble    |      0.281 |         0.189 |         0.364 |            0.302 |           0.055 |              0.02  |              0.101 |               0.538 |           nan     |             0.36  |        0.998 |           0.077 |                   0     |                        0 |                  2384.28 |                    0 |        495 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills_cv   | wt          |      0.299 |         0.207 |         0.398 |            0.323 |           0.066 |              0.025 |              0.119 |               0.561 |            -0.038 |           nan     |        0.998 |           0.065 |                   0     |                        0 |                  2390.23 |                    0 |        495 |


## Stratified by original dataset split (126/165 rows are BioReason SFT-train rows)

| arm   | model      | interface   | condition   | orig_split   |   accuracy |   pair_accuracy |   n_trials |
|:------|:-----------|:------------|:------------|:-------------|-----------:|----------------:|-----------:|
| rlm   | qwen3-1.7b | native_raw  | no_dna      | test         |      0.386 |           0     |         57 |
| rlm   | qwen3-1.7b | native_raw  | no_dna      | train        |      0.299 |           0.012 |        378 |
| rlm   | qwen3-1.7b | native_raw  | no_dna      | val          |      0.25  |         nan     |         60 |
| rlm   | qwen3-1.7b | native_raw  | scramble    | test         |      0.386 |           0     |         57 |
| rlm   | qwen3-1.7b | native_raw  | scramble    | train        |      0.278 |           0.045 |        378 |
| rlm   | qwen3-1.7b | native_raw  | scramble    | val          |      0.233 |         nan     |         60 |
| rlm   | qwen3-1.7b | native_raw  | wt          | test         |      0.351 |           0     |         57 |
| rlm   | qwen3-1.7b | native_raw  | wt          | train        |      0.296 |           0.044 |        378 |
| rlm   | qwen3-1.7b | native_raw  | wt          | val          |      0.2   |         nan     |         60 |
| rlm   | qwen3-1.7b | skills      | no_dna      | test         |      0.386 |           0     |         57 |
| rlm   | qwen3-1.7b | skills      | no_dna      | train        |      0.31  |           0.079 |        378 |
| rlm   | qwen3-1.7b | skills      | no_dna      | val          |      0.333 |         nan     |         60 |
| rlm   | qwen3-1.7b | skills      | scramble    | test         |      0.368 |           0     |         57 |
| rlm   | qwen3-1.7b | skills      | scramble    | train        |      0.296 |           0.081 |        378 |
| rlm   | qwen3-1.7b | skills      | scramble    | val          |      0.283 |         nan     |         60 |
| rlm   | qwen3-1.7b | skills      | wt          | test         |      0.386 |           0.111 |         57 |
| rlm   | qwen3-1.7b | skills      | wt          | train        |      0.28  |           0.049 |        378 |
| rlm   | qwen3-1.7b | skills      | wt          | val          |      0.3   |         nan     |         60 |
| rlm   | qwen3-1.7b | skills_cv   | no_dna      | test         |      0.386 |           0.111 |         57 |
| rlm   | qwen3-1.7b | skills_cv   | no_dna      | train        |      0.331 |           0.102 |        378 |
| rlm   | qwen3-1.7b | skills_cv   | no_dna      | val          |      0.333 |         nan     |         60 |
| rlm   | qwen3-1.7b | skills_cv   | scramble    | test         |      0.333 |           0.111 |         57 |
| rlm   | qwen3-1.7b | skills_cv   | scramble    | train        |      0.283 |           0.056 |        378 |
| rlm   | qwen3-1.7b | skills_cv   | scramble    | val          |      0.217 |         nan     |         60 |
| rlm   | qwen3-1.7b | skills_cv   | wt          | test         |      0.421 |           0     |         57 |
| rlm   | qwen3-1.7b | skills_cv   | wt          | train        |      0.291 |           0.07  |        378 |
| rlm   | qwen3-1.7b | skills_cv   | wt          | val          |      0.233 |         nan     |         60 |


## DNA-input effects within each config (paired; positive = DNA helps)

| experiment                                      | arm   | model      | interface   | effect                        |   diff |     lo |    hi |   n_rows |
|:------------------------------------------------|:------|:-----------|:------------|:------------------------------|-------:|-------:|------:|---------:|
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | native_raw  | wt - no_dna (text-only delta) | -0.012 | -0.074 | 0.04  |      165 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | native_raw  | wt - scramble                 |  0.006 | -0.046 | 0.047 |      165 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills      | wt - no_dna (text-only delta) | -0.026 | -0.084 | 0.035 |      165 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills      | wt - scramble                 | -0.008 | -0.065 | 0.051 |      165 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills_cv   | wt - no_dna (text-only delta) | -0.038 | -0.099 | 0.025 |      165 |
| harness_opt__evo2-skills__rlm__qwen3-1.7b__eval | rlm   | qwen3-1.7b | skills_cv   | wt - scramble                 |  0.018 | -0.048 | 0.086 |      165 |

