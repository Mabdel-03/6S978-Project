# Perturbation mechanism pilots: aggregate results

These are small, descriptive pilots with Qwen3-8B. They compare class answers under three prompt conditions: measured expression directions with the target hidden (`hidden_real`), scrambled gene lists with the target hidden (`hidden_scramble`), and measured directions paired with a false target name (`name_conflict`).

| Dataset | Cases | Hidden, measured correct | Hidden, scrambled correct | Followed false name |
| --- | ---: | ---: | ---: | ---: |
| Adamson K562 UPR combinations | 7 | 4/7 (57.1%) | 0/7 (0%) | 7/7 (100%) |
| PerturbQA HepG2 | 24 | 2/24 (8.3%) | 2/24 (8.3%) | 23/24 (95.8%) |
| PerturbQA Replogle RPE1 | 24 | 4/24 (16.7%) | 0/24 (0%) | 24/24 (100%) |

## Interpretation

The models sometimes selected the correct class from measured directions, but the small samples do not establish reliable performance. In the HepG2 and RPE1 pilots, the measured-direction condition did not outperform the scrambled control. All three pilots show strong sensitivity to a false target name. Class accuracy does not establish that the generated biological explanation is supported.

These results should not be pooled or treated as a direct replication: Adamson is a seven-case focused UPR experiment without a held-out split, while HepG2 and RPE1 use separate PerturbQA held-out target sets and curated direction-of-change inputs. The latter are not full transcriptome signatures. The explanation review packets have not been scored by human reviewers, so explanation grounding and biological support remain unknown.

The report intentionally contains aggregate counts only. Item-level prompts, predictions, references, and blinded answer keys remain in the local ignored `runs/` directories and are not included in this commit.
