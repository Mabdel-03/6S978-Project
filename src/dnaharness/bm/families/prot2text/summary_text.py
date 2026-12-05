"""Narrative of results/bm/prot2text/summary.md (numbers measured in this run; tables that depend on the
full-pool probe refit and the ranking rows are filled in by report.py from the CSVs)."""

TEMPLATE = r"""# bm-prot2text: protein function description (Prot2Text-V2, ESM2-3B + Llama-3.1-8B)

BioMirage (Fang et al. 2026) runs Prot2Text-V2-11B-Instruct on the Prot2Text-Data test split. The model gets a
system message, the text "Protein name: {name} ; Taxon: {taxon}", and the ESM2-3B token embeddings of the
sequence (through a modality adapter). It is scored with BioBERT-large BERTScore F1 against the UniProt
function text. This family rebuilds that study as Harbor tasks, reruns it on the released model, and adds the
probe study of the survey contract (text / bio / joint on the same held-out proteins).

## What was built

| Piece | Path |
|---|---|
| Family code | `src/dnaharness/bm/families/prot2text/` (`build.py` manifest and tasks, `targets.py` probe targets, `embed.py`, `probes.py`, `protocol.py`, `retrieval.py`, `export.py`, `bmscore.py`, `analysis.py`, `report.py`) |
| Native runner | `src/dnaharness/bm/models/prot2text_v2.py`. It imports BioMirage's `prot2text_driver/common.py` and `generate.py` unmodified. |
| Slurm | `slurm/bm/prot2text_{smoke,gen,probes,retrieval,score_cpu,final}.sbatch` |
| Environment | `R/envs/bm-prot2text`: torch 2.6.0+cu124, transformers 4.50.3 (the checkpoint's version), bert_score 0.3.13, scikit-learn 1.6.1. Activate with `source R/bm/prot2text/env.sh`. |
| BioMirage results tree | `R/bm/prot2text/biomirage/protein/prot2text_v2/{data,runs,results,repo}`. `repo` is ColinFX/Prot2Text-V2 at commit 0d75d46, kept for the driver's prompt check. |
| Manifest | `R/bm/prot2text/manifest.parquet`: 4,203 eval proteins (test split; 3,917 are <= 1,021 aa) plus a seeded 60,000-protein train pool, with the probe targets. |
| Embeddings | `R/bm/prot2text/emb/p2t_{esm,adapter}_mean{,_shuf0,_trainfull}.npz` |
| Harbor tasks | `R/datasets/bm-prot2text/<condition>/` (33,022 tasks; counts below) |
| Answers | `R/bm_runs/prot2text/prot2text-v2/<condition>/answers.jsonl`; scored table in `results/bm/prot2text/prot2text-v2.parquet` (bm.collect) |
| Ids and revisions | `results/bm/prot2text/sources.json` |

**Tasks.** Each task's `inputs.json` holds `protein_name` and `taxon` (the strings the released loader would put
in the prompt; `unknown` when removed) and an opaque `<PROT:...>` handle. `_meta/payload.jsonl` maps the handle
to the amino-acid string the ESM2 encoder reads, so the label never appears in agent-visible inputs. Gold is the
sequence-source protein's UniProt function text (scorer `text`). Conflict tasks also carry `gold_b`, the
name-source protein's function text.

Every condition comes from BioMirage's own request files (`build_examples.py`, `pairs.py`).

| Condition | BioMirage name | Tasks | Generated |
|---|---|---|---|
| `wt` | native_full | 4,203 (all test proteins; > 1,021 aa truncated as released) | all |
| `no_name_taxon` | seq_only_intact | 3,917 | all |
| `shuf_seq` | native_shuffle, seed 0 | 3,917 | all |
| `no_name_taxon+shuf_seq` | seq_only_shuffle, seed 0 | 3,917 | all |
| `shuf_seq.s1`, `.s2` and `no_name_taxon+shuf_seq.s1`, `.s2` | seeds 1 and 2 | 3,917 each | not run (see deviations) |
| `conf_seqA_nameB` | Aseq_Bname + Bseq_Aname, 700 same-taxon pairs | 1,400 | all |

**Generation.** All 17,354 generations used the released settings: beam 4, up to 1,024 new tokens, batches of
up to 12 prompts and 14,000 prompt tokens. They ran on two A100 workers that shared the work list, about 3.4
s per generation, 16.4 GPU-hours in total.

QC:
- Generations that hit the 1,024-token cap: wt 0, no_name_taxon 5, shuf_seq 12, no_name_taxon+shuf_seq 12,
  conf 6.
- Mean new tokens: 64 (wt), 84 (shuf_seq).
- Runner cross-check: 11 of 12 overlapping requests give identical text to BioMirage's `generate.py` run
  directly. The exception is one shuffled-sequence request, a batch-composition effect under beam search.

## 1. Reproduction and input use (BioBERT BERTScore F1, 3,917 proteins <= 1,021 aa)

| Condition | This run [95% CI] | Paper (Fig. 2d) |
|---|---|---|
| wt (name + taxon + ESM2) | 0.872 [0.868, 0.877] | 0.872 |
| shuf_seq (name + taxon + shuffled ESM2) | 0.696 [0.694, 0.697] | 0.695 (mean of 3 seeds) |
| no_name_taxon (ESM2 only) | 0.866 [0.862, 0.870] | 0.866 |
| no_name_taxon+shuf_seq | 0.689 [0.687, 0.690] | 0.689 (3 seeds) |
| full test split, wt (4,203) | BioBERT 0.8705, RoBERTa 0.9198 | authors' report: 0.8681 / 0.9195 |

Paired contrasts on the same proteins:

| Contrast | Delta [95% CI] | Share of proteins with a > b |
|---|---|---|
| wt - shuf_seq | **+0.177 [+0.172, +0.181]** | 0.893 |
| no_name_taxon - no_name_taxon+shuf_seq | +0.178 [+0.173, +0.182] | 0.901 |
| wt - no_name_taxon (name + taxon effect) | +0.006 [+0.004, +0.008] | 0.137 |

How often the description text changes:
- wt vs shuf_seq: 99.1% of descriptions differ.
- wt vs no_name_taxon: 22.6% differ.

The task brief says that removing name and taxon costs 0.177. That figure is actually the shuffle effect with
name and taxon removed (paper Fig. 2d: 0.866 -> 0.689). The name and taxon effect itself is 0.006, in the paper
and here.

**Evidence conflicts** (ESM2 of A with B's name, same taxon, BioMirage `pairs.py` + `score_B.py`, eps = 0.005):

| Pair gate | Pairs (conflicts) | Follows sequence (A) | Follows name (B) | Neither |
|---|---|---|---|---|
| aligned (paper B.2) | 631 (1,262) | **0.966 [0.956, 0.975]** | 0.022 [0.013, 0.031] | 0.012 |
| sequence-only gate | 619 (1,238) | 0.973 [0.964, 0.982] | 0.015 [0.009, 0.023] | 0.011 |
| all proposed | 700 (1,400) | 0.924 [0.911, 0.937] | 0.054 [0.043, 0.066] | 0.022 |

The paper reports 632 pairs (1,264 conflicts) and 97.0 / 2.0 / 1.0%.

On the probe targets the conflict descriptions follow the sequence too. Among conflicts where A's and B's
reference category differ (1,210), the description's category matches A in 71.1% and B in 4.8%.

## 2. Probe study: is there task signal in ESM2 beyond the name that the descriptions miss?

**Targets** (`targets.py`). BERTScore is not a probe target, so the targets are classes that the reference
function text asserts:
- a 12-way primary functional category: ribosome/translation, transcription regulation, kinase, phosphatase,
  protease, transport, receptor/signalling, oxidoreductase, other enzyme, nucleic-acid binding,
  cytoskeleton/motor, other;
- 16 binary classes with prevalence of at least about 4%: kinase, transport, membrane, metal, catalysis, and
  others.

The same keyword rules parse the UniProt reference (gold) and Prot2Text-V2's generated description (the model's
prediction), so a description equal to the reference scores 1.0. Metrics are accuracy for the category and
balanced accuracy for the binaries; `macro_bin` is their mean.

**Predictors.** All are fit on Prot2Text-Data train proteins and evaluated on the 3,917 eval proteins. C is
chosen on a fixed grouped holdout (by name hash), with C from 1e-4 to 30.
- **text**: TF-IDF (word + char n-grams) of the protein name, taxon one-hot and name-rule indicators. Two
  versions: `text` is fit on the 60k pool, `text_full` on all 248k train proteins. There is also a
  `ret_text_full` baseline: copy the function of the train protein whose name is most similar.
- **bio**: mean-pooled last-layer ESM2-3B output from Prot2Text-V2's own encoder weights (2,560-d). `bio_adapter`
  uses the mean of the adapter output that is spliced into the Llama prompt (4,096-d).
- **joint**:
  - `joint`: concatenation of bio and dense text features.
  - `joint_stack`: a stacker on text-pool and bio log-probabilities.
  - `joint_full`: a stacker on text_full and bio log-probabilities; the strongest joint.
- **model_<cond>**: the description parsed with the same rules.

Main numbers (n = 3,917; item bootstrap, 2,000 resamples):

| Predictor | Category acc | macro bal_acc (16 binary) |
|---|---|---|
| name rules only | 0.494 | 0.615 |
| text probe (60k) / text_full probe (248k) | 0.642 / 0.685 | 0.818 / 0.840 |
| name-NN retrieval (248k), best text | **0.722** | 0.831 |
| bio probe (ESM2 mean) / bio_adapter | 0.609 / 0.617 | 0.804 / 0.816 |
| bio probe on shuffled-sequence embeddings | 0.311 | 0.572 |
| joint (concat) / joint_stack (60k) | 0.655 / 0.652 | 0.827 / 0.830 |
| joint_full (text_full + ESM2) / joint_full_adapter | 0.681 / 0.673 | 0.842 / **0.848** |
| **Prot2Text-V2 wt** | **0.741** | 0.834 |
| Prot2Text-V2 no_name_taxon | 0.732 | 0.824 |
| Prot2Text-V2 shuf_seq | 0.233 | 0.534 |
| Prot2Text-V2 no_name_taxon+shuf_seq | 0.210 | 0.520 |

Paired contrasts:

| Contrast | Category Delta [95% CI] | macro_bin Delta [95% CI] |
|---|---|---|
| joint_full - text_full (ESM2 signal beyond the best text probe) | -0.005 [-0.016, +0.008] | +0.002 [-0.003, +0.007] |
| joint_full_adapter - text_full | -0.013 [-0.025, +0.000] | +0.008 [+0.003, +0.014] |
| joint_full - best text (name-NN retrieval for category) | -0.041 [-0.057, -0.024] | +0.002 [-0.003, +0.007] |
| joint_stack - text (same 60k pool; the bio contribution at equal data) | +0.010 [-0.003, +0.023] | +0.012 [+0.007, +0.018] |
| joint_full - model wt (gap) | **-0.060 [-0.076, -0.044]** | +0.009 [+0.001, +0.017] |
| model wt - model shuf_seq | +0.508 [+0.489, +0.527] | +0.300 [+0.290, +0.310] |
| model wt - model no_name_taxon | +0.009 [+0.001, +0.018] | +0.010 [+0.005, +0.015] |
| bio probe - model no_name_taxon | -0.123 [-0.140, -0.106] | -0.020 [-0.028, -0.012] |

Operating-point-free check: at the model's own false-positive rate, the model beats every probe on 15 of 16
binary targets.

| Predictor | Mean TPR at the model's FPR (16 binary targets; mean FPR 0.025) |
|---|---|
| Prot2Text-V2 wt | 0.692 |
| joint_full | 0.602 |
| text_full | 0.567 |
| bio | 0.429 |

The one exception is toxin/virulence/defence, where joint_full reaches 0.521 against the model's 0.511.

**Subsets.**
- **Names never seen in training** (n = 2,201): the joint is a little ahead on the binaries, mostly through text.

  | Comparison | Category | macro_bin |
  |---|---|---|
  | joint_full vs model wt | 0.606 vs 0.623 | 0.790 vs 0.762 |
  | joint_full - model wt (gap) | n/a | +0.029 [+0.016, +0.041] |
  | text_full - model wt | n/a | +0.017 [+0.004, +0.030] |
  | joint_full - text_full (ESM2 residual) | n/a | +0.011 [+0.003, +0.020] |
  | joint_full_adapter - text_full | n/a | +0.019 [+0.010, +0.028] |

  At matched FPR the model still leads: mean TPR 0.561 against 0.527 for joint_full. Joint_full beats the
  model's TPR only on transcription regulation, cell cycle, DNA repair and toxin/defence.
- **Uninformative names** ("Uncharacterized...", "Protein XYZ", UPF/DUF; n = 162): joint_full 0.778 and model
  0.791 macro bal_acc. The confidence intervals are about +/-0.05.

**Protocol cross-check** (`bm.probe.residual_signal`, category, 30k pool, dense text features): text 0.573,
bio 0.589, joint 0.641, residual +0.068 [+0.054, +0.081]. This is the KEGG lesson again. Against a weak text
predictor the ESM2 "residual" looks large; against the best text predictor (text_full probe 0.685, name-NN
retrieval 0.722) it is about 0.

**Generation metric itself, with retrieval baselines** (BioBERT F1; copy the nearest train protein's function):

| Baseline | BioBERT F1 | vs model, paired |
|---|---|---|
| name-NN retrieval (248k) | 0.880 [0.876, 0.884] | **+0.008 [+0.004, +0.011] vs wt** |
| name-NN retrieval (60k) | 0.848 | |
| ESM2-NN retrieval (60k) | 0.829 | -0.037 [-0.041, -0.034] vs no_name_taxon |
| name + ESM2 retrieval (60k, weight tuned on holdout) | 0.854 | -0.019 [-0.022, -0.016] vs wt |

A text-only lookup beats Prot2Text-V2's description on the paper's own metric. The model under-uses its text
input, not its sequence input.

FULL_POOL_PLACEHOLDER

## Verdict

- **(A) How unused is the biological input? Not unused. It is the input Prot2Text-V2 relies on.**
  - Shuffling the sequence costs 0.177 BERTScore.
  - It changes 99% of descriptions.
  - It drops category accuracy from 0.741 to 0.233, below the 0.36 majority rate.
  - Conflicts follow the sequence 96.6% of the time.
  - The model also gets more out of ESM2 than a linear probe on mean-pooled ESM2: no_name_taxon category
    accuracy is 0.732 against 0.609 for the bio probe.
  - What the model under-uses is the **text**. Removing name and taxon costs only 0.006 BERTScore and 0.009
    category accuracy. A name-only lookup beats the model's BERTScore, and on unseen names a name-only probe
    beats its binary-class balanced accuracy (+0.017).
- **(B) Exploitable signal beyond text: small, and the model already captures it.**
  - With bio and joint probes refit on the full 248k train split, ESM2 adds about nothing over the best text
    probe on the 12-way category (joint_stack_fp - text_fp = +0.003 [-0.009, +0.015]). Against the
    name-NN-retrieval text predictor it is lower (-0.033).
  - It adds +0.007 [+0.002, +0.013] balanced accuracy on the binary classes (+0.018 [+0.008, +0.027] on
    unseen names).
  - The model's descriptions beat the best joint probe on category (-0.053 [-0.068, -0.037]).
  - At the probes' class-balanced operating point the model is 0.016-0.018 below the joint on macro balanced
    accuracy. At the model's own false-positive rate, though, the model has the higher TPR: 0.692 against
    0.631 for the best joint, ahead on 15 of 16 targets. On unseen names the two are about level (0.561 vs
    0.553; the joint leads on 6 of 16 targets).
- **Not a candidate** for "bio input carries signal beyond text that the model does not use". This family is
  the mirror case: the sequence is used, and the protein name is the under-used input.

## Ranking-table rows (docs/BM_SURVEY.md format; shared file not edited)

RANKING_PLACEHOLDER

## Deviations from the paper and caveats

- **One shuffle seed** (seed 0) instead of the mean of 3. Seeds 1 and 2 are built as Harbor tasks but not
  generated, which saves about 13 GPU-hours. The seed-0 values match the paper's 3-seed means to within 0.001.
- **BioMirage's `analyze.py`** ran unmodified.
  - Its perturbation block (experiment A) averages over 3 seeds, so here it returns NaN. The perturbation
    numbers above come from `analysis.py`, which reads the driver's own `score_A.py` output.
  - Its conflict block (experiment B) reproduces the conflict table exactly. Its primary gate is the
    sequence-only gate (619 pairs, sequence followed in 0.973).
  - The paper's Appendix B.2 text describes the aligned gate (here 631 pairs, 0.966; paper 632 pairs).
- `facebook/esm2_t36_3B_UR50D` moved to `biohub/esm2_t36_3B_UR50D`. Only the tokenizer is loaded from it, at the
  same pinned revision 476b6399. The ESM2 weights come from the Prot2Text-V2 checkpoint itself.
- **Runner batching.** Batches are built per worker from a seeded random protein order: all conditions of 50
  proteins together, longest-first inside each chunk. The batch limits are the paper's (<= 12 prompts, 14,000
  tokens), but batch composition differs from BioMirage's runs, so a few beam-search outputs differ (11 of 12
  identical in the cross-check). 95 tasks were generated twice by the two workers; merging keeps the first copy.
- **BERTScore.** `score_A.py` and `score_B.py` ran on CPU via `bmscore.py`, which only swaps the device the
  driver hard-codes to "cuda".
- `score_A.py`'s `n_hit_max_new_tokens` field reads negative here. It applies `~` to an object-dtype column
  that holds missing seeds. The correct counts are given in the QC paragraph above.
- **Probes are not BioMirage's.** BioMirage has no Prot2Text-V2 probe. The targets here are description-derived
  keyword classes, not GO or EC annotations; UniProt REST annotations were not fetched. Keyword noise hits gold
  and model alike, but a description can be correct in substance and still miss a keyword.
- **Probe train pool.** The main probe table uses the 60k train pool for bio, joint and stacks, and 248k for
  `text_full`. The full-pool refit (`_fp`: all 248k with ESM2 embeddings) removes that imbalance and changes
  the conclusions by at most +0.02. The full-pool C grids are narrower: dense 3e-4..3e-2, sparse 0.1..30.
  There is no concatenation joint for the full pool, only the stacks.
- **ESM2 embedding drift.** The full-pool embeddings were computed on an L40S and the 60k ones on an A100. For
  the same proteins the cosine is at least 0.9997 (bf16 and batching noise).
"""
