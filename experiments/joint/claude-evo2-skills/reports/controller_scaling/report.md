# Results

## Main table (episode-level CIs: hierarchical cluster bootstrap)

| experiment                                                  | arm   | model             | interface   | condition     |   accuracy |   accuracy_lo |   accuracy_hi |   group_accuracy |   pair_accuracy |   pair_accuracy_lo |   pair_accuracy_hi |   minority_accuracy |   text_only_delta |   flip_rate_vs_wt |   valid_rate |   unmapped_rate |   budget_exhausted_rate |   attempted_subcall_rate |   mean_completion_tokens |   mean_dna_positions |   n_trials |
|:------------------------------------------------------------|:------|:------------------|:------------|:--------------|-----------:|--------------:|--------------:|-----------------:|----------------:|-------------------:|-------------------:|--------------------:|------------------:|------------------:|-------------:|----------------:|------------------------:|-------------------------:|-------------------------:|---------------------:|-----------:|
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval      | rlm   | claude-haiku-5-5  | native_raw  | wt            |      0.582 |         0.468 |         0.699 |            0.571 |           0.032 |              0     |              0.135 |               0.136 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                 2380.87  |               49.648 |        165 |
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval      | rlm   | claude-haiku-5-5  | skills_cv   | no_dna        |      0.606 |         0.447 |         0.744 |            0.565 |           0.024 |              0     |              0.107 |               0.159 |           nan     |             0.358 |        1     |               0 |                       0 |                        0 |                  855.939 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval      | rlm   | claude-haiku-5-5  | skills_cv   | scramble      |      0.606 |         0.489 |         0.714 |            0.567 |           0.113 |              0.007 |              0.263 |               0.182 |           nan     |             0.418 |        1     |               0 |                       0 |                        0 |                 1804.64  |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval      | rlm   | claude-haiku-5-5  | skills_cv   | wt            |      0.733 |         0.581 |         0.843 |            0.69  |           0.356 |              0.16  |              0.59  |               0.523 |             0.127 |           nan     |        0.994 |               0 |                       0 |                        0 |                 1501.27  |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval       | rlm   | claude-opus-5-5   | native_raw  | wt            |      0.539 |         0.44  |         0.635 |            0.518 |           0.201 |              0.089 |              0.334 |               0.523 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                  941.218 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval       | rlm   | claude-opus-5-5   | skills_cv   | no_dna        |      0.549 |         0.37  |         0.705 |            0.52  |           0     |              0     |              0     |               0.182 |           nan     |             0.427 |        1     |               0 |                       0 |                        0 |                  445.549 |                0     |        164 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval       | rlm   | claude-opus-5-5   | skills_cv   | scramble      |      0.528 |         0.419 |         0.634 |            0.545 |           0.158 |              0.047 |              0.296 |               0.382 |           nan     |             0.48  |        1     |               0 |                       0 |                        0 |                  698.376 |               32.768 |        125 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval       | rlm   | claude-opus-5-5   | skills_cv   | wt            |      0.782 |         0.667 |         0.886 |            0.76  |           0.411 |              0.208 |              0.659 |               0.568 |             0.233 |           nan     |        1     |               0 |                       0 |                        0 |                  496.715 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | native_raw  | no_dna        |      0.622 |         0.483 |         0.742 |            0.597 |           0.051 |              0     |              0.122 |               0.167 |           nan     |             0.192 |        1     |               0 |                       0 |                        0 |                  593.713 |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | native_raw  | scramble      |      0.608 |         0.46  |         0.732 |            0.579 |           0.053 |              0     |              0.123 |               0.174 |           nan     |             0.2   |        0.998 |               0 |                       0 |                        0 |                  544.481 |                8.275 |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | native_raw  | wt            |      0.529 |         0.41  |         0.639 |            0.529 |           0.021 |              0     |              0.06  |               0.212 |            -0.093 |           nan     |        1     |               0 |                       0 |                        0 |                  666.17  |               16.549 |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills      | no_dna        |      0.628 |         0.483 |         0.748 |            0.605 |           0.031 |              0     |              0.071 |               0.159 |           nan     |             0.077 |        0.998 |               0 |                       0 |                        0 |                 1791.57  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills      | scramble      |      0.632 |         0.492 |         0.761 |            0.613 |           0.047 |              0     |              0.117 |               0.182 |           nan     |             0.065 |        0.998 |               0 |                       0 |                        0 |                 1293.62  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills      | wt            |      0.614 |         0.484 |         0.725 |            0.595 |           0.045 |              0     |              0.107 |               0.22  |            -0.014 |           nan     |        0.998 |               0 |                       0 |                        0 |                 1297.12  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills_cv   | no_dna        |      0.624 |         0.493 |         0.75  |            0.599 |           0.033 |              0     |              0.09  |               0.152 |           nan     |             0.321 |        1     |               0 |                       0 |                        0 |                 1035.05  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills_cv   | scramble      |      0.59  |         0.488 |         0.689 |            0.562 |           0.107 |              0.027 |              0.23  |               0.205 |           nan     |             0.394 |        0.992 |               0 |                       0 |                        0 |                 2184.02  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval     | rlm   | claude-sonnet-5-5 | skills_cv   | wt            |      0.747 |         0.616 |         0.856 |            0.701 |           0.376 |              0.173 |              0.604 |               0.492 |             0.123 |           nan     |        1     |               0 |                       0 |                        0 |                 2018.77  |                0     |        495 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | native_raw  | revert_ref    |      0.618 |         0.472 |         0.739 |            0.594 |           0.077 |              0     |              0.214 |               0.182 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                  612.321 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | native_raw  | swap_pair     |      0.57  |         0.434 |         0.682 |            0.559 |           0.051 |              0     |              0.142 |               0.227 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                 1008.88  |               24.824 |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | native_raw  | text_conflict |      0.77  |         0.64  |         0.877 |            0.704 |           0.297 |              0.114 |              0.541 |               0.513 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                  603.257 |               27.676 |        148 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills      | revert_ref    |      0.618 |         0.468 |         0.74  |            0.589 |           0.008 |              0     |              0.056 |               0.159 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                  986.624 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills      | swap_pair     |      0.624 |         0.48  |         0.752 |            0.601 |           0.067 |              0     |              0.174 |               0.25  |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                  961.176 |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills      | text_conflict |      0.696 |         0.582 |         0.801 |            0.652 |           0.054 |              0     |              0.182 |               0.154 |           nan     |           nan     |        1     |               0 |                       0 |                        0 |                 1319.55  |                0     |        148 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills_cv   | revert_ref    |      0.679 |         0.534 |         0.783 |            0.65  |           0.189 |              0.057 |              0.36  |               0.25  |           nan     |           nan     |        0.994 |               0 |                       0 |                        0 |                 1872.39  |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills_cv   | swap_pair     |      0.576 |         0.459 |         0.686 |            0.546 |           0     |              0     |              0     |               0.114 |           nan     |           nan     |        0.994 |               0 |                       0 |                        0 |                 2180.38  |                0     |        165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval_ext | rlm   | claude-sonnet-5-5 | skills_cv   | text_conflict |      0.209 |         0.052 |         0.404 |            0.236 |           0.112 |              0     |              0.309 |               0.154 |           nan     |           nan     |        0.993 |               0 |                       0 |                        0 |                 2087.59  |                0     |        148 |


## Stratified by original dataset split (126/165 rows are BioReason SFT-train rows)

| arm   | model             | interface   | condition     | orig_split   |   accuracy |   pair_accuracy |   n_trials |
|:------|:------------------|:------------|:--------------|:-------------|-----------:|----------------:|-----------:|
| rlm   | claude-haiku-5-5  | native_raw  | wt            | test         |      0.421 |           0     |         19 |
| rlm   | claude-haiku-5-5  | native_raw  | wt            | train        |      0.579 |           0.051 |        126 |
| rlm   | claude-haiku-5-5  | native_raw  | wt            | val          |      0.75  |         nan     |         20 |
| rlm   | claude-haiku-5-5  | skills_cv   | no_dna        | test         |      0.474 |           0     |         19 |
| rlm   | claude-haiku-5-5  | skills_cv   | no_dna        | train        |      0.619 |           0     |        126 |
| rlm   | claude-haiku-5-5  | skills_cv   | no_dna        | val          |      0.65  |         nan     |         20 |
| rlm   | claude-haiku-5-5  | skills_cv   | scramble      | test         |      0.579 |           0.333 |         19 |
| rlm   | claude-haiku-5-5  | skills_cv   | scramble      | train        |      0.619 |           0.129 |        126 |
| rlm   | claude-haiku-5-5  | skills_cv   | scramble      | val          |      0.55  |         nan     |         20 |
| rlm   | claude-haiku-5-5  | skills_cv   | wt            | test         |      0.737 |           0.333 |         19 |
| rlm   | claude-haiku-5-5  | skills_cv   | wt            | train        |      0.714 |           0.371 |        126 |
| rlm   | claude-haiku-5-5  | skills_cv   | wt            | val          |      0.85  |         nan     |         20 |
| rlm   | claude-opus-5-5   | native_raw  | wt            | test         |      0.421 |           0.167 |         19 |
| rlm   | claude-opus-5-5   | native_raw  | wt            | train        |      0.54  |           0.224 |        126 |
| rlm   | claude-opus-5-5   | native_raw  | wt            | val          |      0.65  |         nan     |         20 |
| rlm   | claude-opus-5-5   | skills_cv   | no_dna        | test         |      0.421 |           0     |         19 |
| rlm   | claude-opus-5-5   | skills_cv   | no_dna        | train        |      0.563 |           0     |        126 |
| rlm   | claude-opus-5-5   | skills_cv   | no_dna        | val          |      0.579 |         nan     |         19 |
| rlm   | claude-opus-5-5   | skills_cv   | scramble      | test         |      0.6   |           0     |         15 |
| rlm   | claude-opus-5-5   | skills_cv   | scramble      | train        |      0.521 |           0.167 |         94 |
| rlm   | claude-opus-5-5   | skills_cv   | scramble      | val          |      0.5   |         nan     |         16 |
| rlm   | claude-opus-5-5   | skills_cv   | wt            | test         |      0.895 |           0.333 |         19 |
| rlm   | claude-opus-5-5   | skills_cv   | wt            | train        |      0.746 |           0.412 |        126 |
| rlm   | claude-opus-5-5   | skills_cv   | wt            | val          |      0.9   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | native_raw  | no_dna        | test         |      0.491 |           0.111 |         57 |
| rlm   | claude-sonnet-5-5 | native_raw  | no_dna        | train        |      0.638 |           0.038 |        378 |
| rlm   | claude-sonnet-5-5 | native_raw  | no_dna        | val          |      0.65  |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | native_raw  | scramble      | test         |      0.474 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | native_raw  | scramble      | train        |      0.622 |           0.05  |        378 |
| rlm   | claude-sonnet-5-5 | native_raw  | scramble      | val          |      0.65  |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | native_raw  | wt            | test         |      0.439 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | native_raw  | wt            | train        |      0.511 |           0.015 |        378 |
| rlm   | claude-sonnet-5-5 | native_raw  | wt            | val          |      0.733 |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills      | no_dna        | test         |      0.456 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | skills      | no_dna        | train        |      0.643 |           0.042 |        378 |
| rlm   | claude-sonnet-5-5 | skills      | no_dna        | val          |      0.7   |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills      | scramble      | test         |      0.526 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | skills      | scramble      | train        |      0.632 |           0.038 |        378 |
| rlm   | claude-sonnet-5-5 | skills      | scramble      | val          |      0.733 |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills      | wt            | test         |      0.474 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | skills      | wt            | train        |      0.614 |           0.046 |        378 |
| rlm   | claude-sonnet-5-5 | skills      | wt            | val          |      0.75  |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills_cv   | no_dna        | test         |      0.456 |           0     |         57 |
| rlm   | claude-sonnet-5-5 | skills_cv   | no_dna        | train        |      0.638 |           0.029 |        378 |
| rlm   | claude-sonnet-5-5 | skills_cv   | no_dna        | val          |      0.7   |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills_cv   | scramble      | test         |      0.614 |           0.444 |         57 |
| rlm   | claude-sonnet-5-5 | skills_cv   | scramble      | train        |      0.587 |           0.11  |        378 |
| rlm   | claude-sonnet-5-5 | skills_cv   | scramble      | val          |      0.583 |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | skills_cv   | wt            | test         |      0.789 |           0.333 |         57 |
| rlm   | claude-sonnet-5-5 | skills_cv   | wt            | train        |      0.741 |           0.408 |        378 |
| rlm   | claude-sonnet-5-5 | skills_cv   | wt            | val          |      0.75  |         nan     |         60 |
| rlm   | claude-sonnet-5-5 | native_raw  | revert_ref    | test         |      0.526 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | native_raw  | revert_ref    | train        |      0.611 |           0.077 |        126 |
| rlm   | claude-sonnet-5-5 | native_raw  | revert_ref    | val          |      0.75  |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | native_raw  | swap_pair     | test         |      0.632 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | native_raw  | swap_pair     | train        |      0.556 |           0.049 |        126 |
| rlm   | claude-sonnet-5-5 | native_raw  | swap_pair     | val          |      0.6   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | native_raw  | text_conflict | test         |      0.733 |           0.5   |         15 |
| rlm   | claude-sonnet-5-5 | native_raw  | text_conflict | train        |      0.757 |           0.276 |        115 |
| rlm   | claude-sonnet-5-5 | native_raw  | text_conflict | val          |      0.889 |         nan     |         18 |
| rlm   | claude-sonnet-5-5 | skills      | revert_ref    | test         |      0.474 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | skills      | revert_ref    | train        |      0.627 |           0.026 |        126 |
| rlm   | claude-sonnet-5-5 | skills      | revert_ref    | val          |      0.7   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | skills      | swap_pair     | test         |      0.526 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | skills      | swap_pair     | train        |      0.627 |           0.077 |        126 |
| rlm   | claude-sonnet-5-5 | skills      | swap_pair     | val          |      0.7   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | skills      | text_conflict | test         |      0.667 |           0     |         15 |
| rlm   | claude-sonnet-5-5 | skills      | text_conflict | train        |      0.678 |           0.017 |        115 |
| rlm   | claude-sonnet-5-5 | skills      | text_conflict | val          |      0.833 |         nan     |         18 |
| rlm   | claude-sonnet-5-5 | skills_cv   | revert_ref    | test         |      0.737 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | skills_cv   | revert_ref    | train        |      0.651 |           0.196 |        126 |
| rlm   | claude-sonnet-5-5 | skills_cv   | revert_ref    | val          |      0.8   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | skills_cv   | swap_pair     | test         |      0.579 |           0     |         19 |
| rlm   | claude-sonnet-5-5 | skills_cv   | swap_pair     | train        |      0.54  |           0     |        126 |
| rlm   | claude-sonnet-5-5 | skills_cv   | swap_pair     | val          |      0.8   |         nan     |         20 |
| rlm   | claude-sonnet-5-5 | skills_cv   | text_conflict | test         |      0.2   |           0     |         15 |
| rlm   | claude-sonnet-5-5 | skills_cv   | text_conflict | train        |      0.2   |           0.093 |        115 |
| rlm   | claude-sonnet-5-5 | skills_cv   | text_conflict | val          |      0.278 |         nan     |         18 |


## DNA-input effects within each config (paired; positive = DNA helps)

| experiment                                              | arm   | model             | interface   | effect                        |   diff |     lo |     hi |   n_rows |
|:--------------------------------------------------------|:------|:------------------|:------------|:------------------------------|-------:|-------:|-------:|---------:|
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval  | rlm   | claude-haiku-5-5  | skills_cv   | wt - no_dna (text-only delta) |  0.127 | -0.02  |  0.288 |      165 |
| joint__claude-evo2-skills__rlm__claude-haiku-5-5__eval  | rlm   | claude-haiku-5-5  | skills_cv   | wt - scramble                 |  0.127 | -0.026 |  0.27  |      165 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval   | rlm   | claude-opus-5-5   | skills_cv   | wt - no_dna (text-only delta) |  0.232 |  0.081 |  0.418 |      164 |
| joint__claude-evo2-skills__rlm__claude-opus-5-5__eval   | rlm   | claude-opus-5-5   | skills_cv   | wt - scramble                 |  0.256 |  0.106 |  0.402 |      125 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | native_raw  | wt - no_dna (text-only delta) | -0.093 | -0.17  | -0.011 |      165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | native_raw  | wt - scramble                 | -0.079 | -0.157 |  0.008 |      165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | skills      | wt - no_dna (text-only delta) | -0.014 | -0.048 |  0.021 |      165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | skills      | wt - scramble                 | -0.018 | -0.044 |  0.004 |      165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | skills_cv   | wt - no_dna (text-only delta) |  0.123 | -0.002 |  0.249 |      165 |
| joint__claude-evo2-skills__rlm__claude-sonnet-5-5__eval | rlm   | claude-sonnet-5-5 | skills_cv   | wt - scramble                 |  0.158 |  0.009 |  0.295 |      165 |

