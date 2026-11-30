# Evo2 skills + LLM controller: results so far (2026-11-30)

Cohort: `kegg-dx` (165 rows). Accuracy uses the episode-level hierarchical cluster bootstrap. The full tables live in `reports/` (and in `../../harness_opt/evo2-skills/reports/` for the open models). The raw trial parquets stay in `$DNAH_ROOT/results/`, which only `hmor` can read.

## Arms

- **skills**: Evo2 embedding readouts with no labels (nearest neighbours / similarity, no in-cohort labels).
- **skills_cv**: an in-cohort probe plus labelled neighbours. The queried row and its donor pair are held out. The probe is transductive: under question-group hold-out the gold label is in the training set for only 8.5% of rows.
- **native_raw**: the raw DNA sequence in the prompt.
- Conditions: `wt` (intact), `scramble`, `no_dna`. Extended conditions: `swap_pair` (another gene's variant), `text_conflict` (a same-gene donor), `revert_ref`.

## Headline (wt unless noted)

| Setting | Acc. |
|---|---|
| Sonnet rlm, skills_cv, wt / scramble / no_dna (3 seeds) | **0.747** / 0.590 / 0.624 |
| Sonnet rlm, skills_cv minority-label rows, wt vs. no_dna | 0.49 vs. 0.15 |
| Sonnet rlm, label-free skills (any condition) | 0.61–0.63 (no effect) |
| Sonnet rlm, native_raw wt (raw DNA) | 0.529 (below no_dna 0.622) |
| Sonnet, single call with the readouts as text (`direct_skills`) | 0.756 (the RLM loop isn't needed) |
| Controller scaling, skills_cv wt: Haiku / Sonnet / Opus (1 seed) | 0.733 / 0.764 / 0.782 |
| Qwen3 single call with readouts, 1.7B / 8B / 14B / 32B | 0.63 / 0.71 / 0.70 / 0.73 |
| Qwen3 rlm loop, 1.7B / 8B / 14B / 32B | 0.30 / 0.58 / 0.62 / 0.58 |
| BioReason-1.7B single call with readouts | 0.44 (below its base Qwen3-1.7B, 0.63) |
| Raw DNA single call, Qwen3 1.7B / 8B / 14B / 32B / BioReason | 0.49 / 0.52 / 0.38 / 0.45 / 0.36 (≈ no-DNA) |

Non-LLM baselines (computed ad hoc on 2026-11-29, not yet a script): text majority 0.733; Evo2 probe alone 0.739; the rule "probe if p ≥ τ else text majority" (τ by leave-one-question-out CV) 0.764. At τ = 0.6 the rule collapses under scramble (0.14 vs. Claude 0.59) and under swap_pair (0.36 vs. 0.58).

## Reading

1. Only the labelled-readout skills (`skills_cv`) move accuracy. Raw sequence and label-free embedding readouts add nothing, for both frontier and open models.
2. On clean evidence the LLM matches a thresholded probe rule. Its value is **robustness to corrupted evidence**: Claude follows the probe 87.5% of the time (91% when p ≥ 0.5) but discounts it under scramble, and it follows a same-gene donor 78% of the time against a different-gene donor 4%. This is the planned paper framing.
3. Open models can use the readouts in one call, but the agent loop hurts them. BioReason's DNA SFT makes it *worse* at reading textual readouts than its base model.

## Caveats and pending reruns

- On 2026-11-29 the Anthropic credits ran out. **41 Opus trials** (40 scramble, 1 no_dna) failed and are dropped from `reports/controller_scaling` (Opus scramble n = 125, not 165). Before they were dropped, the report showed Opus scramble at 0.40, an artifact.
- The **ablation job** (`eval_ablate`, 2,970 trials) failed for the same reason and has to be rerun.
- In `harness_opt/evo2-skills/reports/open_models`, the pre-fix `direct_skills` native_raw rows (all wrong; bug fixed in b7f6fbc) are excluded. The raw-DNA numbers come from the rerun (`open_raw`).
- The Evo2 variant_effect readout is weak: under BioReason's Transformer-Engine-blocked setting, Evo2 log-likelihoods are near-uniform.
- The group hold-out (`cv_group`) is degenerate (probe top-1 = 0), so it is kept only as a "confidently wrong probe" stress test.
