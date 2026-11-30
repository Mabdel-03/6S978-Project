# Results

## Main table (episode-level CIs: hierarchical cluster bootstrap)

| experiment                                            | arm           | model          | interface   | condition   |   accuracy |   accuracy_lo |   accuracy_hi |   group_accuracy |   pair_accuracy |   pair_accuracy_lo |   pair_accuracy_hi |   minority_accuracy |   text_only_delta |   flip_rate_vs_wt |   valid_rate |   unmapped_rate |   budget_exhausted_rate |   attempted_subcall_rate |   mean_completion_tokens |   mean_dna_positions |   n_trials |
|:------------------------------------------------------|:--------------|:---------------|:------------|:------------|-----------:|--------------:|--------------:|-----------------:|----------------:|-------------------:|-------------------:|--------------------:|------------------:|------------------:|-------------:|----------------:|------------------------:|-------------------------:|-------------------------:|---------------------:|-----------:|
| harness_opt__evo2-skills__direct_raw__qwen3-14b__eval | direct_skills | qwen3-14b      | native_raw  | wt          |      0.382 |         0.266 |         0.509 |            0.384 |           0.104 |              0.041 |              0.196 |               0.614 |           nan     |           nan     |        0.994 |           0     |                       0 |                        0 |                 2150.75  |                    0 |        165 |
| harness_opt__evo2-skills__direct_raw__qwen3-32b__eval | direct_skills | qwen3-32b      | native_raw  | wt          |      0.448 |         0.34  |         0.561 |            0.442 |           0.199 |              0.081 |              0.342 |               0.523 |           nan     |           nan     |        0.982 |           0     |                       0 |                        0 |                 2092.73  |                    0 |        165 |
| harness_opt__evo2-skills__direct_raw__qwen3-8b__eval  | direct_skills | qwen3-8b       | native_raw  | wt          |      0.515 |         0.357 |         0.669 |            0.508 |           0.095 |              0.018 |              0.213 |               0.273 |           nan     |           nan     |        0.988 |           0     |                       0 |                        0 |                  998.77  |                    0 |        165 |
| harness_opt__evo2-skills__direct_raw__small__eval     | direct_skills | bioreason-1.7b | native_raw  | wt          |      0.358 |         0.202 |         0.492 |            0.308 |           0.085 |              0.016 |              0.189 |               0.432 |           nan     |           nan     |        0.988 |           0     |                       0 |                        0 |                  761.479 |                    0 |        165 |
| harness_opt__evo2-skills__direct_raw__small__eval     | direct_skills | qwen3-1.7b     | native_raw  | wt          |      0.485 |         0.324 |         0.622 |            0.447 |           0.073 |              0.009 |              0.173 |               0.136 |           nan     |           nan     |        0.952 |           0.012 |                       0 |                        0 |                 3916.58  |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | bioreason-1.7b | skills_cv   | no_dna      |      0.442 |         0.245 |         0.607 |            0.372 |           0.159 |              0.024 |              0.342 |               0.318 |           nan     |             0.479 |        0.994 |           0.006 |                       0 |                        0 |                  538.903 |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | bioreason-1.7b | skills_cv   | scramble    |      0.509 |         0.368 |         0.633 |            0.467 |           0.088 |              0.021 |              0.201 |               0.227 |           nan     |             0.479 |        0.982 |           0     |                       0 |                        0 |                  899.121 |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | bioreason-1.7b | skills_cv   | wt          |      0.436 |         0.305 |         0.573 |            0.462 |           0.153 |              0.029 |              0.295 |               0.318 |            -0.006 |           nan     |        0.994 |           0     |                       0 |                        0 |                  593.297 |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | qwen3-1.7b     | skills_cv   | no_dna      |      0.552 |         0.36  |         0.693 |            0.522 |           0.032 |              0     |              0.119 |               0.045 |           nan     |             0.388 |        1     |           0.024 |                       0 |                        0 |                  685.964 |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | qwen3-1.7b     | skills_cv   | scramble    |      0.485 |         0.344 |         0.609 |            0.457 |           0.097 |              0.019 |              0.211 |               0.205 |           nan     |             0.436 |        0.97  |           0     |                       0 |                        0 |                 1900.38  |                    0 |        165 |
| harness_opt__evo2-skills__direct_skills__small__eval  | direct_skills | qwen3-1.7b     | skills_cv   | wt          |      0.63  |         0.5   |         0.739 |            0.595 |           0.145 |              0.042 |              0.292 |               0.25  |             0.079 |           nan     |        0.994 |           0     |                       0 |                        0 |                 1130.48  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | direct_skills | qwen3-14b      | skills_cv   | no_dna      |      0.382 |         0.268 |         0.496 |            0.406 |           0.104 |              0.032 |              0.206 |               0.636 |           nan     |             0.642 |        1     |           0     |                       0 |                        0 |                  651.424 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | direct_skills | qwen3-14b      | skills_cv   | scramble    |      0.424 |         0.32  |         0.525 |            0.381 |           0.113 |              0.036 |              0.226 |               0.273 |           nan     |             0.515 |        1     |           0     |                       0 |                        0 |                 1031.92  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | direct_skills | qwen3-14b      | skills_cv   | wt          |      0.697 |         0.555 |         0.817 |            0.672 |           0.413 |              0.21  |              0.645 |               0.591 |             0.315 |           nan     |        1     |           0     |                       0 |                        0 |                  880.691 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | rlm           | qwen3-14b      | native_raw  | wt          |      0.479 |         0.35  |         0.597 |            0.467 |           0.219 |              0.098 |              0.357 |               0.545 |           nan     |           nan     |        1     |           0.006 |                       0 |                        0 |                 3066.2   |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | rlm           | qwen3-14b      | skills_cv   | no_dna      |      0.382 |         0.27  |         0.506 |            0.396 |           0.131 |              0.048 |              0.239 |               0.614 |           nan     |             0.582 |        1     |           0     |                       0 |                        0 |                 2078.74  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | rlm           | qwen3-14b      | skills_cv   | scramble    |      0.436 |         0.316 |         0.562 |            0.395 |           0.13  |              0.044 |              0.256 |               0.295 |           nan     |             0.539 |        1     |           0     |                       0 |                        0 |                 2329.58  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval       | rlm           | qwen3-14b      | skills_cv   | wt          |      0.618 |         0.483 |         0.747 |            0.584 |           0.31  |              0.151 |              0.496 |               0.477 |             0.236 |           nan     |        1     |           0     |                       0 |                        0 |                 1982.64  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | direct_skills | qwen3-32b      | skills_cv   | no_dna      |      0.394 |         0.273 |         0.514 |            0.381 |           0.143 |              0.053 |              0.271 |               0.545 |           nan     |             0.552 |        1     |           0     |                       0 |                        0 |                  544.8   |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | direct_skills | qwen3-32b      | skills_cv   | scramble    |      0.485 |         0.366 |         0.6   |            0.438 |           0.131 |              0.03  |              0.286 |               0.25  |           nan     |             0.539 |        1     |           0     |                       0 |                        0 |                  959.727 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | direct_skills | qwen3-32b      | skills_cv   | wt          |      0.727 |         0.582 |         0.833 |            0.69  |           0.419 |              0.22  |              0.639 |               0.591 |             0.333 |           nan     |        1     |           0     |                       0 |                        0 |                  673.552 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | rlm           | qwen3-32b      | native_raw  | wt          |      0.491 |         0.365 |         0.608 |            0.463 |           0.23  |              0.106 |              0.386 |               0.545 |           nan     |           nan     |        1     |           0     |                       0 |                        0 |                 3507.09  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | rlm           | qwen3-32b      | skills_cv   | no_dna      |      0.473 |         0.335 |         0.602 |            0.446 |           0.145 |              0.038 |              0.281 |               0.295 |           nan     |             0.545 |        1     |           0     |                       0 |                        0 |                 1630.57  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | rlm           | qwen3-32b      | skills_cv   | scramble    |      0.491 |         0.365 |         0.596 |            0.455 |           0.17  |              0.066 |              0.308 |               0.386 |           nan     |             0.6   |        1     |           0.006 |                       0 |                        0 |                 2246.96  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval       | rlm           | qwen3-32b      | skills_cv   | wt          |      0.582 |         0.437 |         0.697 |            0.529 |           0.238 |              0.085 |              0.396 |               0.364 |             0.109 |           nan     |        1     |           0     |                       0 |                        0 |                 2039.24  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | direct_skills | qwen3-8b       | skills_cv   | no_dna      |      0.509 |         0.356 |         0.639 |            0.503 |           0.121 |              0.034 |              0.242 |               0.386 |           nan     |             0.521 |        1     |           0     |                       0 |                        0 |                  671.861 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | direct_skills | qwen3-8b       | skills_cv   | scramble    |      0.521 |         0.422 |         0.614 |            0.469 |           0.077 |              0     |              0.198 |               0.159 |           nan     |             0.467 |        1     |           0     |                       0 |                        0 |                  929.182 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | direct_skills | qwen3-8b       | skills_cv   | wt          |      0.709 |         0.567 |         0.833 |            0.669 |           0.279 |              0.097 |              0.499 |               0.364 |             0.2   |           nan     |        1     |           0     |                       0 |                        0 |                  748.291 |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | rlm           | qwen3-8b       | native_raw  | wt          |      0.394 |         0.264 |         0.533 |            0.398 |           0.119 |              0.038 |              0.219 |               0.455 |           nan     |           nan     |        1     |           0     |                       0 |                        0 |                 3029.07  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | rlm           | qwen3-8b       | skills_cv   | no_dna      |      0.418 |         0.3   |         0.537 |            0.452 |           0.175 |              0.072 |              0.294 |               0.523 |           nan     |             0.558 |        1     |           0.006 |                       0 |                        0 |                 2485.58  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | rlm           | qwen3-8b       | skills_cv   | scramble    |      0.503 |         0.373 |         0.628 |            0.474 |           0.163 |              0.059 |              0.304 |               0.409 |           nan     |             0.491 |        1     |           0     |                       0 |                        0 |                 3204.44  |                    0 |        165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval        | rlm           | qwen3-8b       | skills_cv   | wt          |      0.576 |         0.462 |         0.682 |            0.583 |           0.194 |              0.082 |              0.343 |               0.409 |             0.158 |           nan     |        1     |           0     |                       0 |                        0 |                 3335.36  |                    0 |        165 |


## Stratified by original dataset split (126/165 rows are BioReason SFT-train rows)

| arm           | model          | interface   | condition   | orig_split   |   accuracy |   pair_accuracy |   n_trials |
|:--------------|:---------------|:------------|:------------|:-------------|-----------:|----------------:|-----------:|
| direct_skills | qwen3-14b      | native_raw  | wt          | test         |      0.368 |           0     |         19 |
| direct_skills | qwen3-14b      | native_raw  | wt          | train        |      0.373 |           0.128 |        126 |
| direct_skills | qwen3-14b      | native_raw  | wt          | val          |      0.45  |         nan     |         20 |
| direct_skills | qwen3-32b      | native_raw  | wt          | test         |      0.421 |           0.5   |         19 |
| direct_skills | qwen3-32b      | native_raw  | wt          | train        |      0.476 |           0.196 |        126 |
| direct_skills | qwen3-32b      | native_raw  | wt          | val          |      0.3   |         nan     |         20 |
| direct_skills | qwen3-8b       | native_raw  | wt          | test         |      0.368 |           0     |         19 |
| direct_skills | qwen3-8b       | native_raw  | wt          | train        |      0.516 |           0.097 |        126 |
| direct_skills | qwen3-8b       | native_raw  | wt          | val          |      0.65  |         nan     |         20 |
| direct_skills | bioreason-1.7b | native_raw  | wt          | test         |      0.263 |           0     |         19 |
| direct_skills | bioreason-1.7b | native_raw  | wt          | train        |      0.373 |           0.101 |        126 |
| direct_skills | bioreason-1.7b | native_raw  | wt          | val          |      0.35  |         nan     |         20 |
| direct_skills | qwen3-1.7b     | native_raw  | wt          | test         |      0.526 |           0.167 |         19 |
| direct_skills | qwen3-1.7b     | native_raw  | wt          | train        |      0.46  |           0.108 |        126 |
| direct_skills | qwen3-1.7b     | native_raw  | wt          | val          |      0.6   |         nan     |         20 |
| direct_skills | bioreason-1.7b | skills_cv   | no_dna      | test         |      0.526 |           0.333 |         19 |
| direct_skills | bioreason-1.7b | skills_cv   | no_dna      | train        |      0.429 |           0.158 |        126 |
| direct_skills | bioreason-1.7b | skills_cv   | no_dna      | val          |      0.45  |         nan     |         20 |
| direct_skills | bioreason-1.7b | skills_cv   | scramble    | test         |      0.579 |           0     |         19 |
| direct_skills | bioreason-1.7b | skills_cv   | scramble    | train        |      0.492 |           0.068 |        126 |
| direct_skills | bioreason-1.7b | skills_cv   | scramble    | val          |      0.55  |         nan     |         20 |
| direct_skills | bioreason-1.7b | skills_cv   | wt          | test         |      0.474 |           0     |         19 |
| direct_skills | bioreason-1.7b | skills_cv   | wt          | train        |      0.413 |           0.152 |        126 |
| direct_skills | bioreason-1.7b | skills_cv   | wt          | val          |      0.55  |         nan     |         20 |
| direct_skills | qwen3-1.7b     | skills_cv   | no_dna      | test         |      0.526 |           0     |         19 |
| direct_skills | qwen3-1.7b     | skills_cv   | no_dna      | train        |      0.54  |           0.051 |        126 |
| direct_skills | qwen3-1.7b     | skills_cv   | no_dna      | val          |      0.65  |         nan     |         20 |
| direct_skills | qwen3-1.7b     | skills_cv   | scramble    | test         |      0.632 |           0     |         19 |
| direct_skills | qwen3-1.7b     | skills_cv   | scramble    | train        |      0.444 |           0.088 |        126 |
| direct_skills | qwen3-1.7b     | skills_cv   | scramble    | val          |      0.6   |         nan     |         20 |
| direct_skills | qwen3-1.7b     | skills_cv   | wt          | test         |      0.632 |           0     |         19 |
| direct_skills | qwen3-1.7b     | skills_cv   | wt          | train        |      0.611 |           0.155 |        126 |
| direct_skills | qwen3-1.7b     | skills_cv   | wt          | val          |      0.75  |         nan     |         20 |
| direct_skills | qwen3-14b      | skills_cv   | no_dna      | test         |      0.316 |           0     |         19 |
| direct_skills | qwen3-14b      | skills_cv   | no_dna      | train        |      0.397 |           0.091 |        126 |
| direct_skills | qwen3-14b      | skills_cv   | no_dna      | val          |      0.35  |         nan     |         20 |
| direct_skills | qwen3-14b      | skills_cv   | scramble    | test         |      0.526 |           0     |         19 |
| direct_skills | qwen3-14b      | skills_cv   | scramble    | train        |      0.405 |           0.087 |        126 |
| direct_skills | qwen3-14b      | skills_cv   | scramble    | val          |      0.45  |         nan     |         20 |
| direct_skills | qwen3-14b      | skills_cv   | wt          | test         |      0.842 |           0.333 |         19 |
| direct_skills | qwen3-14b      | skills_cv   | wt          | train        |      0.683 |           0.425 |        126 |
| direct_skills | qwen3-14b      | skills_cv   | wt          | val          |      0.65  |         nan     |         20 |
| rlm           | qwen3-14b      | native_raw  | wt          | test         |      0.421 |           0.333 |         19 |
| rlm           | qwen3-14b      | native_raw  | wt          | train        |      0.492 |           0.229 |        126 |
| rlm           | qwen3-14b      | native_raw  | wt          | val          |      0.45  |         nan     |         20 |
| rlm           | qwen3-14b      | skills_cv   | no_dna      | test         |      0.368 |           0     |         19 |
| rlm           | qwen3-14b      | skills_cv   | no_dna      | train        |      0.397 |           0.14  |        126 |
| rlm           | qwen3-14b      | skills_cv   | no_dna      | val          |      0.3   |         nan     |         20 |
| rlm           | qwen3-14b      | skills_cv   | scramble    | test         |      0.474 |           0.333 |         19 |
| rlm           | qwen3-14b      | skills_cv   | scramble    | train        |      0.429 |           0.117 |        126 |
| rlm           | qwen3-14b      | skills_cv   | scramble    | val          |      0.45  |         nan     |         20 |
| rlm           | qwen3-14b      | skills_cv   | wt          | test         |      0.632 |           0.333 |         19 |
| rlm           | qwen3-14b      | skills_cv   | wt          | train        |      0.603 |           0.311 |        126 |
| rlm           | qwen3-14b      | skills_cv   | wt          | val          |      0.7   |         nan     |         20 |
| direct_skills | qwen3-32b      | skills_cv   | no_dna      | test         |      0.316 |           0.333 |         19 |
| direct_skills | qwen3-32b      | skills_cv   | no_dna      | train        |      0.437 |           0.162 |        126 |
| direct_skills | qwen3-32b      | skills_cv   | no_dna      | val          |      0.2   |         nan     |         20 |
| direct_skills | qwen3-32b      | skills_cv   | scramble    | test         |      0.526 |           0.333 |         19 |
| direct_skills | qwen3-32b      | skills_cv   | scramble    | train        |      0.484 |           0.117 |        126 |
| direct_skills | qwen3-32b      | skills_cv   | scramble    | val          |      0.45  |         nan     |         20 |
| direct_skills | qwen3-32b      | skills_cv   | wt          | test         |      0.789 |           0.333 |         19 |
| direct_skills | qwen3-32b      | skills_cv   | wt          | train        |      0.722 |           0.457 |        126 |
| direct_skills | qwen3-32b      | skills_cv   | wt          | val          |      0.7   |         nan     |         20 |
| rlm           | qwen3-32b      | native_raw  | wt          | test         |      0.316 |           0     |         19 |
| rlm           | qwen3-32b      | native_raw  | wt          | train        |      0.508 |           0.236 |        126 |
| rlm           | qwen3-32b      | native_raw  | wt          | val          |      0.55  |         nan     |         20 |
| rlm           | qwen3-32b      | skills_cv   | no_dna      | test         |      0.316 |           0     |         19 |
| rlm           | qwen3-32b      | skills_cv   | no_dna      | train        |      0.476 |           0.146 |        126 |
| rlm           | qwen3-32b      | skills_cv   | no_dna      | val          |      0.6   |         nan     |         20 |
| rlm           | qwen3-32b      | skills_cv   | scramble    | test         |      0.526 |           0.333 |         19 |
| rlm           | qwen3-32b      | skills_cv   | scramble    | train        |      0.508 |           0.197 |        126 |
| rlm           | qwen3-32b      | skills_cv   | scramble    | val          |      0.35  |         nan     |         20 |
| rlm           | qwen3-32b      | skills_cv   | wt          | test         |      0.421 |           0     |         19 |
| rlm           | qwen3-32b      | skills_cv   | wt          | train        |      0.579 |           0.246 |        126 |
| rlm           | qwen3-32b      | skills_cv   | wt          | val          |      0.75  |         nan     |         20 |
| direct_skills | qwen3-8b       | skills_cv   | no_dna      | test         |      0.474 |           0.333 |         19 |
| direct_skills | qwen3-8b       | skills_cv   | no_dna      | train        |      0.508 |           0.12  |        126 |
| direct_skills | qwen3-8b       | skills_cv   | no_dna      | val          |      0.55  |         nan     |         20 |
| direct_skills | qwen3-8b       | skills_cv   | scramble    | test         |      0.632 |           0     |         19 |
| direct_skills | qwen3-8b       | skills_cv   | scramble    | train        |      0.508 |           0.082 |        126 |
| direct_skills | qwen3-8b       | skills_cv   | scramble    | val          |      0.5   |         nan     |         20 |
| direct_skills | qwen3-8b       | skills_cv   | wt          | test         |      0.789 |           0     |         19 |
| direct_skills | qwen3-8b       | skills_cv   | wt          | train        |      0.69  |           0.297 |        126 |
| direct_skills | qwen3-8b       | skills_cv   | wt          | val          |      0.75  |         nan     |         20 |
| rlm           | qwen3-8b       | native_raw  | wt          | test         |      0.421 |           0.333 |         19 |
| rlm           | qwen3-8b       | native_raw  | wt          | train        |      0.397 |           0.12  |        126 |
| rlm           | qwen3-8b       | native_raw  | wt          | val          |      0.35  |         nan     |         20 |
| rlm           | qwen3-8b       | skills_cv   | no_dna      | test         |      0.421 |           0     |         19 |
| rlm           | qwen3-8b       | skills_cv   | no_dna      | train        |      0.397 |           0.135 |        126 |
| rlm           | qwen3-8b       | skills_cv   | no_dna      | val          |      0.55  |         nan     |         20 |
| rlm           | qwen3-8b       | skills_cv   | scramble    | test         |      0.421 |           0     |         19 |
| rlm           | qwen3-8b       | skills_cv   | scramble    | train        |      0.532 |           0.196 |        126 |
| rlm           | qwen3-8b       | skills_cv   | scramble    | val          |      0.4   |         nan     |         20 |
| rlm           | qwen3-8b       | skills_cv   | wt          | test         |      0.789 |           0.333 |         19 |
| rlm           | qwen3-8b       | skills_cv   | wt          | train        |      0.54  |           0.199 |        126 |
| rlm           | qwen3-8b       | skills_cv   | wt          | val          |      0.6   |         nan     |         20 |


## DNA-input effects within each config (paired; positive = DNA helps)

| experiment                                           | arm           | model          | interface   | effect                        |   diff |     lo |    hi |   n_rows |
|:-----------------------------------------------------|:--------------|:---------------|:------------|:------------------------------|-------:|-------:|------:|---------:|
| harness_opt__evo2-skills__direct_skills__small__eval | direct_skills | bioreason-1.7b | skills_cv   | wt - no_dna (text-only delta) | -0.006 | -0.127 | 0.147 |      165 |
| harness_opt__evo2-skills__direct_skills__small__eval | direct_skills | bioreason-1.7b | skills_cv   | wt - scramble                 | -0.073 | -0.21  | 0.074 |      165 |
| harness_opt__evo2-skills__direct_skills__small__eval | direct_skills | qwen3-1.7b     | skills_cv   | wt - no_dna (text-only delta) |  0.079 | -0.038 | 0.198 |      165 |
| harness_opt__evo2-skills__direct_skills__small__eval | direct_skills | qwen3-1.7b     | skills_cv   | wt - scramble                 |  0.145 |  0.031 | 0.265 |      165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval      | direct_skills | qwen3-14b      | skills_cv   | wt - no_dna (text-only delta) |  0.315 |  0.142 | 0.48  |      165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval      | direct_skills | qwen3-14b      | skills_cv   | wt - scramble                 |  0.273 |  0.107 | 0.427 |      165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval      | rlm           | qwen3-14b      | skills_cv   | wt - no_dna (text-only delta) |  0.236 |  0.086 | 0.384 |      165 |
| harness_opt__evo2-skills__open__qwen3-14b__eval      | rlm           | qwen3-14b      | skills_cv   | wt - scramble                 |  0.182 |  0.022 | 0.331 |      165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval      | direct_skills | qwen3-32b      | skills_cv   | wt - no_dna (text-only delta) |  0.333 |  0.202 | 0.461 |      165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval      | direct_skills | qwen3-32b      | skills_cv   | wt - scramble                 |  0.242 |  0.083 | 0.401 |      165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval      | rlm           | qwen3-32b      | skills_cv   | wt - no_dna (text-only delta) |  0.109 | -0.02  | 0.227 |      165 |
| harness_opt__evo2-skills__open__qwen3-32b__eval      | rlm           | qwen3-32b      | skills_cv   | wt - scramble                 |  0.091 | -0.069 | 0.255 |      165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval       | direct_skills | qwen3-8b       | skills_cv   | wt - no_dna (text-only delta) |  0.2   |  0.047 | 0.339 |      165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval       | direct_skills | qwen3-8b       | skills_cv   | wt - scramble                 |  0.188 |  0.04  | 0.326 |      165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval       | rlm           | qwen3-8b       | skills_cv   | wt - no_dna (text-only delta) |  0.158 |  0.022 | 0.291 |      165 |
| harness_opt__evo2-skills__open__qwen3-8b__eval       | rlm           | qwen3-8b       | skills_cv   | wt - scramble                 |  0.073 | -0.047 | 0.199 |      165 |

