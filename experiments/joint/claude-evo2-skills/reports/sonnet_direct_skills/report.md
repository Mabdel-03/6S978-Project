# Results

## Main table (episode-level CIs: hierarchical cluster bootstrap)

| experiment                                                        | arm           | model             | interface   | condition   |   accuracy |   accuracy_lo |   accuracy_hi |   group_accuracy |   pair_accuracy |   pair_accuracy_lo |   pair_accuracy_hi |   minority_accuracy |   text_only_delta |   flip_rate_vs_wt |   valid_rate |   unmapped_rate |   budget_exhausted_rate |   attempted_subcall_rate |   mean_completion_tokens |   mean_dna_positions |   n_trials |
|:------------------------------------------------------------------|:--------------|:------------------|:------------|:------------|-----------:|--------------:|--------------:|-----------------:|----------------:|-------------------:|-------------------:|--------------------:|------------------:|------------------:|-------------:|----------------:|------------------------:|-------------------------:|-------------------------:|---------------------:|-----------:|
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills      | no_dna      |      0.56  |         0.415 |         0.692 |            0.525 |           0.02  |              0     |              0.049 |               0.205 |           nan     |             0.295 |            1 |               0 |                       0 |                        0 |                  427.531 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills      | scramble    |      0.56  |         0.405 |         0.703 |            0.531 |           0.028 |              0     |              0.061 |               0.189 |           nan     |             0.291 |            1 |               0 |                       0 |                        0 |                  452.467 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills      | wt          |      0.495 |         0.38  |         0.603 |            0.501 |           0.085 |              0.006 |              0.179 |               0.265 |            -0.065 |           nan     |            1 |               0 |                       0 |                        0 |                  658.535 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | no_dna      |      0.549 |         0.379 |         0.692 |            0.505 |           0.001 |              0     |              0.008 |               0.189 |           nan     |             0.436 |            1 |               0 |                       0 |                        0 |                  413.398 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | revert_ref  |      0.713 |         0.582 |         0.815 |            0.71  |           0.345 |              0.147 |              0.493 |               0.311 |           nan     |             0.141 |            1 |               0 |                       0 |                        0 |                  409.919 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | scramble    |      0.588 |         0.497 |         0.678 |            0.567 |           0.133 |              0.034 |              0.24  |               0.197 |           nan     |             0.398 |            1 |               0 |                       0 |                        0 |                  472.984 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | swap_pair   |      0.513 |         0.398 |         0.616 |            0.48  |           0.014 |              0     |              0.051 |               0.098 |           nan     |             0.453 |            1 |               0 |                       0 |                        0 |                  645.004 |                    0 |        495 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | wt          |      0.756 |         0.607 |         0.88  |            0.736 |           0.461 |              0.209 |              0.705 |               0.538 |             0.206 |           nan     |            1 |               0 |                       0 |                        0 |                  604.909 |                    0 |        495 |


## Stratified by original dataset split (126/165 rows are BioReason SFT-train rows)

| arm           | model             | interface   | condition   | orig_split   |   accuracy |   pair_accuracy |   n_trials |
|:--------------|:------------------|:------------|:------------|:-------------|-----------:|----------------:|-----------:|
| direct_skills | claude-sonnet-5-5 | skills      | no_dna      | test         |      0.386 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills      | no_dna      | train        |      0.582 |           0.019 |        378 |
| direct_skills | claude-sonnet-5-5 | skills      | no_dna      | val          |      0.583 |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills      | scramble    | test         |      0.386 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills      | scramble    | train        |      0.587 |           0.039 |        378 |
| direct_skills | claude-sonnet-5-5 | skills      | scramble    | val          |      0.55  |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills      | wt          | test         |      0.298 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills      | wt          | train        |      0.497 |           0.104 |        378 |
| direct_skills | claude-sonnet-5-5 | skills      | wt          | val          |      0.667 |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | no_dna      | test         |      0.368 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | no_dna      | train        |      0.577 |           0.002 |        378 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | no_dna      | val          |      0.55  |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | revert_ref  | test         |      0.737 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | revert_ref  | train        |      0.69  |           0.294 |        378 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | revert_ref  | val          |      0.833 |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | scramble    | test         |      0.632 |           0.333 |         57 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | scramble    | train        |      0.574 |           0.148 |        378 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | scramble    | val          |      0.633 |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | swap_pair   | test         |      0.491 |           0     |         57 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | swap_pair   | train        |      0.495 |           0.006 |        378 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | swap_pair   | val          |      0.65  |         nan     |         60 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | wt          | test         |      0.842 |           0.333 |         57 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | wt          | train        |      0.735 |           0.408 |        378 |
| direct_skills | claude-sonnet-5-5 | skills_cv   | wt          | val          |      0.8   |         nan     |         60 |


## DNA-input effects within each config (paired; positive = DNA helps)

| experiment                                                        | arm           | model             | interface   | effect                        |   diff |     lo |    hi |   n_rows |
|:------------------------------------------------------------------|:--------------|:------------------|:------------|:------------------------------|-------:|-------:|------:|---------:|
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills      | wt - no_dna (text-only delta) | -0.065 | -0.174 | 0.085 |      165 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills      | wt - scramble                 | -0.065 | -0.176 | 0.088 |      165 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | wt - no_dna (text-only delta) |  0.206 |  0.047 | 0.368 |      165 |
| joint__claude-evo2-skills__direct_skills__claude-sonnet-5-5__eval | direct_skills | claude-sonnet-5-5 | skills_cv   | wt - scramble                 |  0.168 |  0.014 | 0.307 |      165 |

