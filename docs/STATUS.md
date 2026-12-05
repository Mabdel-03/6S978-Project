# Status log moved from the README.

## Harbor incident notes

**Two Harbor 0.27 workarounds** (found mid-sweep on 2026-11-21):
- **Sandbox leak.** Harbor's Singularity `stop()` leaves every finished sandbox's process tree running (`starter`, the FUSE mounts, `fakeroot`, Python). Within about 3.5 h this drove two shared 8-GPU nodes to a load of about 8,600 with 2 GB free. New sandboxes then failed to start: about 450 trials failed with `EnvironmentStartTimeoutError`.
  - `harbor_ext/sandbox_reaper.py` is loaded into every `harbor` process through `slurm/pyhooks/sitecustomize.py`. It kills each sandbox's tree as soon as its server exits.
  - Each allocation also reaps its own orphans on that node at start and end.
- **Resume refused.** Harbor scrubs the agent's env values from saved trial files, so a dummy `api_key` copied into mini-swe's config was stored as `[REDACTED]`, and `harbor jobs resume` then refused the job.
  - New renders leave the key out of the config.
  - `harbor_ext/resume_repair.py` restores the field in older jobs before each resume.
- **What was re-run.** Infrastructure failures (`EnvironmentStartTimeoutError`, `RuntimeError`, `AddTestsDirError`) are re-run, via `DNAH_RESUME_FILTER`.
- **What was kept.** Agent timeouts and verifier timeouts are kept. Agent timeouts are model outcomes, and answers are rescored on the host anyway.

**The degraded window.** Before the fix, nodes slowed sharply from 23:30 UTC until the cancellation at about 00:21 UTC:

| | Before 23:30 UTC | 23:30 to 00:21 UTC |
|---|---|---|
| Trials finished per half-hour | ~3,000 | ~450 |
| Agent-timeout rate | 0.1% | 4–13% |

Every trial that finished in that window was discarded and re-run, whatever its outcome (`harbor_ext/archive_window.py`; selected by finish time only, so failed trials don't get a second chance). The originals are kept under `jobs/_archive/degraded-20261121/`, with a manifest.

`bash scripts/sweep_status.sh` lists every submitted allocation (from `logs/sweep_jobs.tsv`) with its finished/total trials.

## Verification status

Done (`pytest`: 86 + 22 tests across the main and serve envs):
- **Cohort**: counts reproduce the paper (165/63/14/12/6, split 126/19/20, 98 PRNP, 37 labels).
- **Perturbations**: byte-identical to bio-mirage.
- **Scoring**: the in-sandbox scorer agrees with bio-mirage's metric.
- **Generated tasks**: inputs are whitelisted, no label appears in anything the agent can see, and every task and job config validates against Harbor's schemas.
- **Gateway**: budget limits return 429, coding-arm child calls return 403, sampling is enforced, seeds are unique, and the mini-swe session route works.
- **Driver, end to end** (real `rlms` loop and real gateway): `llm_query` works in the rlm arm and is undefined in the coding arm, with zero child calls.
- **Native `prompt_embeds`**, on the real checkpoint: bit-identical to the BioReason/bio-mirage construction, and changing the variant changes only the variant span.
- **SFT template**: BioReason's template renders text-only conversations identically to Qwen3's official one, which is what SFT training uses.
- **SFT CPU smoke test**: LoRA training and merging, with the embeddings-unchanged check.

Done on the cluster (2026-11-21):
- **Containers**: `bio-sandbox.sif` and `evo2.sif` both build, and the sandbox invariants hold.
- **Plumbing**: real Apptainer sandboxes on CPU give oracle 5/5 correct and nop 0/5 valid.
- **Isolation audit**: passes on a GPU node, all 10 required checks:
  - no `/orcd`, `/nfs`, host home, HF cache or host `/tmp`, and no `/tests` during the agent phase
  - proxied HTTP is blocked
  - vLLM rejects requests without the key, and so does the gateway admin API
  - the gateway is reachable

  Raw-socket egress also failed from inside the sandbox.
- **Evo2 cache**: 679 windows in 53 GPU-seconds on an L40S, with Transformer Engine blocked.
- **Smoke, all 6 arms**: runs end to end through the gateway, and the leak scan is clean.
  - **mini-swe-agent**: sends `X-Session-ID`, the gateway enforces the sampling policy and gives each call a unique seed, and host-side collection joins the session usage.

- **Paper reproduction** (greedy native BioReason, A100, 330 trials, Evo2 cache from an L40S): accuracy matches the paper,
  and DNA input still doesn't help.
  - Intact DNA: **0.539** [0.420, 0.659]; paper ≈0.54.
  - Scrambled DNA: **0.606** [0.494, 0.713]; paper ≈0.62.
  - Scrambled minus intact: +0.067 [−0.050, +0.182].
  - Pair accuracy: 0.14 intact, 0.18 scrambled.
  - Flip rate under scrambling: 0.42.
  - Answers were valid 98–99% of the time, and every call carried 4,096 DNA positions.
  - The intervals are the 14-cluster bootstrap.
- **Bootstrap speed**: `metrics.bootstrap` uses an exact closed form, about 100× faster. It is checked draw for draw against
  explicit resampling (`tests/test_bootstrap_fast.py`).

- **Evo2 linear-probe check** (`results/evo2_probe/summary.md`), within the cohort using bio-mirage's protocol:
  - A probe on the mean-pooled Evo2 embedding scores 0.73 [0.65, 0.81]. On minority-label rows it scores 0.53, against 0.30 for BioReason, which scores 0.54 overall.
  - The text-majority baseline scores 0.69, and the label-permutation null 0.58.
  - The projection preserves the signal (0.74), so the bottleneck is how BioReason's language model uses the embedding.
    The projection is effectively untrained (see the checkpoint note under Known limitations); a random full-rank linear map preserves linear information.
  - A probe trained outside the cohort is impossible here: only 2–10% of cohort rows have a label that appears anywhere else in KEGG.

Fixes found by running it (all in the code now):
- **vLLM sampler**: vLLM's FlashInfer sampler needs `nvcc`, so the launcher sets `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **Evo2 image**:
  - The NGC image's CUDA forward-compat `libcuda` (575) shadows the newer host driver (590) and causes CUDA error 803, so it is removed.
  - Triton then needs `TRITON_LIBCUDA_PATH`.
  - vortex can't be imported at build time, because its Triton autotuners need a GPU.
- **mini-swe endpoint**: with `litellm_textbased`, Harbor refuses an agent-level `base_url`. The endpoint goes in `model.model_kwargs.api_base`.
- **Prompt v2**: prompt v1 showed REPL code without fences, and Qwen3-1.7B copied it verbatim. In smoke-v1, 0 of 10 rlm and coding trials executed a single fenced `repl` block, and every answer came from rlms' out-of-turns fallback call. v2 uses fenced examples. The driver now reports that fallback as `max_iterations` with `fallback_answer=true`, where it used to report `ok`.
- **Direct-arm token cap**: in smoke-v1, 4 of 5 direct raw-DNA answers were cut off mid-thinking at 4,096 tokens. The per-call cap is now 16,384, and the gateway clamps each call to the room left in the context window. The per-trial budget is unchanged.

- **Smoke v2** (prompt v2, 16,384-token cap; 5 Qwen tasks per arm):

  | Arm | Correct | Fallback rate (v1 → v2) |
  |---|---|---|
  | rlm | 0.8 | 1.0 → 0 |
  | coding_repl | 0.6 | 1.0 → 0.2 |
  | direct | 0.6 | — (truncation 0.8 → 0) |
  | mini_swe | 0.0 | — |

- **Harness-competence pilot** (864 trials; `results/pilot_table.csv`). Scored only on task types that apply to each arm:

  | Checkpoint | Arm | Correct | In-protocol | Valid |
  |---|---|---|---|---|
  | Qwen3-1.7B | coding_repl | 0.33 | 0.33 | 0.88 |
  | Qwen3-1.7B | rlm | 0.46 | 0.28 | 0.87 |
  | Qwen3-1.7B | mini_swe | 0.04 | 0.01 | 0.59 |
  | BioReason | coding_repl | 0.07 | 0.06 | 0.16 |
  | BioReason | rlm | 0.03 | 0.00 | 0.19 |
  | BioReason | mini_swe | 0.00 | 0.00 | 0.05 |

  - **Qwen3-1.7B** can operate both REPL harnesses, and the rlm arm makes sub-calls when a task needs one (1.25 per trial).
  - **BioReason fails the competence gate.** It ignores the REPL format and answers "Answer: <variant statement>" every turn: 243 of 254 turns had no fence, and 93% of rlm answers are rlms fallbacks. 41–43% of its turns run away in thinking, and calls past the 900 s client timeout cause 39–52% errors.
  - **mini-swe-agent** never submits within 12 steps, for either checkpoint.
- **Dev set** (20 rows held out from the cohort; 1 seed):
  - BioReason direct: 0.70 native, 0.80 raw.
  - BioReason REPL arms: 0.30–0.50, all from fallback answers.
  - Qwen: only 20–25% of its free-text answers map to one of the 37 labels, which caps its accuracy at 0.10–0.40.

**Experiment A: done** (10,395 trials; report in `results/report_exp_a/`). Raw DNA strings with deterministic tools, prompt v3, sampled decoding, 3 seeds × 165 rows. Accuracy on intact DNA:

| | Direct | Coding REPL | RLM | mini-swe |
|---|---|---|---|---|
| Qwen | 0.42 | 0.28 | 0.27 | 0.03 |
| BioReason | 0.41 | 0.10 | 0.09 | — |

- **No recursion effect:** RLM minus coding REPL is −0.01 [−0.09, 0.04] for Qwen and −0.01 [−0.06, 0.04] for BioReason.
- **The harnesses cost accuracy** compared with one direct call: RLM minus direct is −0.16 for Qwen and −0.32 for BioReason.
- **No configuration shows significant DNA use.** Raw DNA *hurts* Qwen: intact minus text-only is −0.12 [−0.20, −0.03] for direct and −0.07 for the coding REPL. BioReason direct shows +0.05 [−0.01, +0.11].
- **Pair accuracy is at most 0.13 everywhere.**

**Experiment B: done** (11,880 trials; report in `results/report_exp_b/`). BioReason reading native Evo2 embeddings, sampled decoding. Accuracy on intact DNA:

| Arm | Accuracy | 95% CI |
|---|---|---|
| direct (training format) | 0.55 | [0.45, 0.65] |
| vote@21 | 0.64 | [0.54, 0.74] |
| direct_harness | 0.31 | |
| coding_repl | 0.14 | |
| coding_repl + BioReason tool | 0.11 | |
| rlm | 0.13 | |

- **No recursion effect:** RLM minus coding REPL is −0.01 [−0.06, 0.03], and RLM minus coding+tool is +0.02 [−0.02, 0.07].
- **The harness prompt alone costs accuracy:** direct_harness minus direct is −0.24 [−0.36, −0.14].
- **DNA presence helps, DNA content doesn't:**
  - Embeddings versus no DNA: +0.17 [+0.07, +0.29] for direct and +0.30 for vote@21.
  - Intact versus scrambled is about 0 in every arm.
  - This matches the paper: an in-format prompt helps, but the sequence content is not used.
- **Native + raw:** only RLM shows intact minus scrambled +0.04 [+0.00, +0.07]. That is 1 of 16 tests, so it is consistent with chance.
- **Fix:** the coding_repl_tool × no_dna cell was invalid, because the driver refused the tool without DNA. It was fixed 2026-11-22 and is being re-run. The 495 original trials are in `jobs/_archive/tool-nodna-20261122/`.

**Stage 3** (2026-11-22):
- **Teachers:** Qwen3-32B, about 16.8k trials. The coding teacher solves 86% of training tasks; the RLM teacher, with BioReason as its sub-model, solves 75%.
- **SFT data:** each harness uses its own successes, matched on completion tokens (user decision):

  | Set | Samples | Completion tokens | Notes |
  |---|---|---|---|
  | Coding | 4,575 | 4.22M | |
  | RLM | 4,835 | 4.14M | 392 sub-call samples |
  | Task-answer | 1,950 | | |
- **Training:** three LoRAs, trained and merged; final losses 0.44 (coding), 0.43 (RLM), 0.26 (answer).
- **Evaluation:** trimmed, 23,859 trials (user decision). Specs: `configs/jobs/sft_eval_{pilot,kegg,direct}.yaml`. The untrained baselines are reused from Experiments A and B.

- **SFT damaged BioReason's biological skill.** Native-direct check, canonical format, 3 seeds × 165 rows (`results/sft_eval_direct_trials.parquet`):

  | Model | Intact DNA | No DNA | Scrambled | Intact − base (paired 95% CI) |
  |---|---|---|---|---|
  | BioReason base (Exp B) | 0.55 | 0.38 | 0.57 | |
  | Coding SFT | 0.33 | 0.34 | 0.36 | −0.22 [−0.33, −0.10] |
  | RLM SFT | 0.32 | 0.33 | 0.32 | −0.23 [−0.34, −0.12] |
  | Answer SFT | 0.30 | 0.46 | 0.29 | −0.25 [−0.38, −0.12] |

  - **Format survives:** 97–100% of answers stay valid.
  - **The DNA-presence benefit is erased:** base gains +0.17 from intact DNA over no DNA; after SFT, intact ≈ no DNA.
  - **Likely cause:** 300 steps (about 4 epochs) of LoRA (r=64, all attention and MLP layers) on purely non-biological harness tasks, with no biological replay.

- **Stage 3 KEGG evaluation: done** (17,820 trials, no errors; `results/report_stage3/`, `python -m dnaharness.analysis.stage3`). BioReason, intact DNA, 3 seeds × 165 rows; the instructions-only cells are the Exp A/B baselines.

  | Adaptation | raw, coding | raw, RLM | native, coding | native, RLM | valid | fallback |
  |---|---|---|---|---|---|---|
  | instructions (base) | 0.10 | 0.09 | 0.14 | 0.13 | 0.40–0.61 | 1.00 |
  | k=3 demos | 0.16 | 0.15 | 0.13 | 0.11 | 0.37–0.66 | 1.00 |
  | coding-trajectory SFT | 0.27 | 0.29 | 0.29 | 0.27 | 0.97–0.99 | ≤0.05 |
  | RLM-trajectory SFT | 0.25 | 0.25 | 0.28 | 0.31 | ≥0.99 | ≤0.03 |
  | RLM SFT, original child | — | 0.28 | — | 0.28 | ≥0.99 | ≤0.02 |
  | task-answer SFT | 0.04 | 0.04 | 0.06 | 0.08 | 0.41–0.84 | ~1.00 |

  - **Trajectory SFT teaches the harness.** Every trajectory-SFT cell beats instructions-only by +0.14 to +0.20 (all paired CIs > 0). Validity rises from about 0.5 to about 1.0, and fallback answers fall from 100% to 0–5%.
  - **The trajectories are what matter, not task exposure.** The task-answer control is *below* baseline (−0.04 to −0.08). RLM-trajectory minus answer SFT is +0.21 [+0.12, +0.30] on raw and +0.23 [+0.14, +0.33] on native.
  - **Demos barely help:** +0.06 on raw, about 0 on native.
  - **No RLM-specific effect.** RLM SFT minus coding SFT under the RLM harness is −0.04 [−0.10, +0.01] on raw and +0.05 [−0.03, +0.12] on native. RLM minus coding harness for the RLM SFT model is about 0. SFT models make only 0.01–0.2 sub-calls per trial, and using the original child changes nothing.
  - **No adaptation induces DNA use.** Intact minus no DNA is ≤ about 0 everywhere, and significantly negative for some cells (coding SFT on raw RLM: −0.08).
  - **Net:** SFT'd BioReason in a harness (0.25–0.31) matches Qwen's harness arms (0.27). It stays below BioReason's own single canonical call (0.55), and that call itself degrades after SFT (0.32).

- **Stage 3 competence pilot: done** (2026-11-22).
  - Run: 1,584 trials on the 48 non-biological pilot tasks × 3 seeds, audit passed.
  - Outputs: `results/sft_eval_pilot_trials.parquet` and `results/report_stage3/pilot.md` (`python -m dnaharness.analysis.stage3 --pilot ...`).
  - CIs are task-clustered bootstraps.

  | Adaptation | coding harness [95% CI] | RLM harness [95% CI] | valid | timeouts |
  |---|---|---|---|---|
  | instructions (base) | 0.14 [0.08, 0.22] | 0.03 [0.01, 0.06] | 0.15–0.18 | 70–72% |
  | k=3 demos | 0.01 | 0.01 | 0.10–0.26 | 62–73% |
  | coding-trajectory SFT | 0.81 [0.71, 0.89] | 0.83 [0.74, 0.90] | 0.92–0.97 | 1–5% |
  | RLM-trajectory SFT | 0.85 [0.76, 0.92] | **0.93 [0.89, 0.97]** | 0.94–0.97 | 1–4% |
  | RLM SFT, original child | — | 0.91 [0.86, 0.95] | 0.98 | 2% |
  | task-answer SFT | 0.25 | 0.23 | 0.62–0.64 | 0% |

  - **Trajectory SFT makes BioReason competent in both harnesses.** Coding SFT minus instructions in the coding harness is +0.67 [+0.51, +0.80]. RLM SFT minus answer SFT in the RLM harness is +0.70 [+0.58, +0.82]. Finished SFT trials take about 3 iterations, against about 12 (the budget) for base.
  - **A real RLM-specific effect, but only where delegation is needed.**
    - RLM SFT minus coding SFT under the RLM harness: +0.10 [+0.04, +0.17] overall, all of it from the 8 `child_call` tasks: 0.79 vs 0.33, +0.46 [+0.29, +0.62].
    - Both models call the helper in 100% of those trials, but only the RLM-trained one uses the result correctly.
    - Under the coding harness the same contrast is +0.04 [−0.03, +0.12].
    - The RLM SFT model also scores higher in the RLM harness than in the coding harness: +0.08 [+0.01, +0.16].
    - KEGG shows none of this because KEGG never needs a sub-call.
  - **Pairing the RLM-SFT root with the original BioReason child changes nothing:** −0.02 [−0.06, +0.02].
  - **Demos hurt:** −0.13 [−0.21, −0.06] in the coding harness. When demo trials finish, they still end in fallback answers about 100% of the time.
  - **Caveat: base-condition timeouts.**
    - Base BioReason writes about 2,000 tokens per call; the top 10% hit the 16,384 cap, and 20% of calls are cut off mid-thinking.
    - Here it decoded at about 15 tok/s per request, with 4 models sharing one GPU. In Exp A it ran at 24–29 tok/s.
    - Pilot tasks cap wall-clock time at 1,200 s, KEGG tasks at 1,800 s. So 70% of base trials hit the wall-clock cap before the token budget.
    - The base conclusion still holds: the original pilot (14% timeouts) gave the same base competence, 0.13 coding and 0.01 RLM.
    - Accuracy among finished base trials (0.50 coding) is selection-biased: the easy `child_call` / `stop_budget` tasks are the ones that finish.
  - **Stage 3 summary:** harness SFT turns BioReason from unable to run the protocol into a competent REPL agent (pilot 0.81–0.93). RLM trajectories specifically teach how to use sub-call results. None of this transfers to DNA use on KEGG (0.25–0.31, no intact-vs-no-DNA gain), and SFT damages the native DNA pathway (0.55 → 0.32).

- **The RLM arm almost never recurses on the KEGG task.** So every RLM-vs-coding null result means recursion was *not exercised*, not that it doesn't help.

  | Cell (RLM harness) | Trials with ≥1 `llm_query` |
  |---|---|
  | Qwen, Exp A raw | 0.5% |
  | BioReason, Exp A / B native / native+raw | 0% |
  | RLM-SFT BioReason, raw / native | 1% / 9% |
  | Coding-SFT BioReason, raw / native | 2% / 9% |

  - **When it does delegate, the DNA doesn't go along.** The fine-tuned models ask the helper about "the variant DNA sequence" in words, without putting the DNA handle in the prompt. Only 2–3.5% of native trials ever pass DNA to a sub-call.
  - **It recurses only when a task says to.** On pilot `child_call` tasks: Qwen 96%, BioReason 46%; the 32B teacher 100%.
  - **Delegating to a weak child hurts.** When the 32B teacher delegated `delegate_batch` to the BioReason child (about 10 calls), it solved 2% of trials, against 44% when it worked in the REPL itself.
  - **Why it doesn't recurse:** the whole input (question plus two 2 kb windows) fits in the root's context, so nothing needs decomposing. The one unique thing a sub-call offers, BioReason reading native DNA, is never used.

- **What "genome-dependent" means in this cohort** (2026-11-22). Within each gene, the competing labels are mostly granularity pairs, not different mechanisms:

  | Gene | Competing labels |
  |---|---|
  | PRNP | Creutzfeldt-Jakob vs prion disease |
  | MET | papillary RCC vs RCC |
  | PSAP | Gaucher vs sphingolipidoses |
  | RET | papillary thyroid carcinoma vs thyroid cancer |
  | VHL | VHL syndrome vs (clear-cell) RCC |
  | NRAS (3 rows) | colorectal vs melanoma: the only distinct diseases |

  - **A trivial rule matches the Evo2 probe.** Under the same leave-DNA-pair-out folds:

    | Predictor | Accuracy | Minority-label rows |
    |---|---|---|
    | question text + variant type (SNV vs multi-nucleotide) | 0.744 | 0.40 |
    | Evo2 probe | 0.733 | 0.53 |
    | text alone | 0.690 | 0.02 |
  - **In PRNP (98 rows), variant type nearly decides the label:** multi-nucleotide changes → CJD in 24 of 35 rows; SNVs → prion disease in 60 of 63.
  - **Interpretation:** most of the cohort's DNA dependence is consistent with how labels and variant encodings came out of the source databases (ClinVar/dbSNP/OMIM/COSMIC), rather than variant biology that would transfer to new data. Testing generalization needs independently sourced variants, with the source recorded per row.

- **Cell `harness_opt/bio-child`** (Qwen3-1.7B RLM root, BioReason-1.7B as the `llm_query` child, native interface; the root cannot read the embeddings). Eval: 1,485 trials, no errors (`results/bio_child_eval.parquet`).

  | Condition | Accuracy [95% CI] | Trials with a sub-call | Trials sending DNA to a sub-call |
  |---|---|---|---|
  | intact | 0.295 [0.19, 0.40] | 0.8% | 0 |
  | no DNA | 0.299 | 0.2% | 0 |
  | scrambled | 0.291 | 0.8% | 0 |

  - **No DNA use at all.** Intact minus no DNA is −0.00 [−0.06, +0.05]. Intact minus scrambled is +0.00 [−0.04, +0.04].
  - **Comparisons (intact):**
    - vs Qwen's own RLM on raw DNA (Exp A): +0.03 [−0.02, +0.09].
    - vs BioReason's RLM on native DNA (Exp B): +0.17 [+0.11, +0.24]. Qwen drives the REPL better.
    - vs BioReason direct: 0.55.
  - **Conclusion:** even when an `llm_query` carrying a DNA handle is the only route to the DNA, the root never takes it. It answers from the question text. A forced-sub-call arm would be needed to measure what recursion is worth.

- **What the Evo2 probe signal is** (2026-11-22; `src/dnaharness/analysis/evo2_signal.py`, `results/evo2_signal/`).
  - **Protocol:** regime-A probes (leave-DNA-pair-out, 5 folds × 10 seeds), with the same folds for every predictor so contrasts are paired. 95% CIs are DNA-pair cluster bootstraps.
  - **TV** = majority label of the row's (question text, variant class) cell in the training fold, with variant class one of SNV, MNV, insertion or deletion. This 4-class version replaces the SNV-vs-other rule above, which scored 0.744.
  - **"X | TV"** = probe X restricted to the labels seen in that cell. A cell with a single training label is answered by TV, so any gain has to come from the 79 rows in mixed cells.

  | Predictor | Accuracy [95% CI] | minus TV [95% CI] | Mixed-cell rows (79) | Minority rows (41) |
  |---|---|---|---|---|
  | text alone | 0.690 | −0.094 | 0.63 | 0.02 |
  | **TV (text + variant class, no embedding)** | **0.784 [0.71, 0.84]** | — | 0.58 | 0.44 |
  | Evo2 probe, variant window (regime A) | 0.735 | −0.048 [−0.12, +0.01] | 0.57 | 0.53 |
  | Evo2 probe \| TV | 0.764 | −0.019 [−0.07, +0.02] | 0.55 | 0.54 |
  | after BioReason projection \| TV | 0.765 | −0.019 [−0.08, +0.03] | 0.55 | 0.55 |
  | variant-site embedding \| TV (best) | 0.787 | +0.004 [−0.04, +0.04] | 0.60 | 0.56 |
  | **scrambled-window embedding \| TV** | 0.785 | +0.001 [−0.05, +0.04] | 0.59 | 0.57 |
  | reference window only (no variant at all) | 0.718 | −0.065 | 0.50 | 0.54 |
  | site / downstream ref→var difference \| TV | 0.72–0.74 | −0.04 to −0.07 | 0.47–0.51 | 0.55 |
  | simple sequence features (class, bases, ±10 bp, position) \| TV | 0.770 | −0.014 [−0.06, +0.03] | 0.56 | 0.56 |
  | BioReason greedy native direct | 0.539 | −0.244 [−0.33, −0.15] | 0.56 | 0.27 |

  - **No residual.** Once question text and variant class are known, no embedding adds accuracy. That covers raw, projected, site, downstream, distal and scrambled embeddings, and the sequence-feature baselines too. Within-cell label-permutation nulls show no significant gain either.
  - **Where the probe's accuracy comes from:**
    - **Locus identity.** A reference window with no variant at all scores 0.72. That is redundant with the question text.
    - **Variant class.** Indel vs SNV is decisive in PRNP: insertions → CJD, SNVs → prion disease.
  - **The minority-row "signal" is a trade-off, not extra information.** The unrestricted probe gets more minority rows right (0.53 vs TV's 0.44) by predicting minority labels more often, and loses more majority rows.
  - **Scrambled embeddings do as well as intact ones under TV.** This matches BioReason itself: scrambled 0.61 vs intact 0.54.
  - **Labels cap any DNA reader.** Of the 32 variants that appear under several pathway texts, 14 change label between texts; for example, PRNP's 48-bp deletion is labelled CJD under 4 texts and prion disease under 3. A perfect text-blind DNA reader would score at most 0.90.
  - **Gene by gene:** probes beat TV only in PRNP (0.87–0.89 vs 0.85, i.e. 2–4 of 98 rows) and in RET, which has 12 rows and is noisy. They are worse in MET, PSAP and VHL.
  - **BioReason's deficit is the trivial rule.** It is 0.24 below TV, and in PRNP it scores 0.55 against 0.85.
  - **Implication:** on this cohort, the exploitable DNA information is variant class, which a deterministic tool provides. Probe-as-tool or embedding-decomposition tools have nothing left to capture. Studying real embedding use needs data where the label depends on the variant beyond its class, consistently across contexts (for example, ClinVar pathogenic vs benign SNVs within a gene).

- **Checks against the BioMirage paper** (arXiv 2610.00898, read 2026-11-22; split files in `third_party/bio-mirage/data/kegg_network_split/`).
  - **Their Evo2-probe control is for text only.** They compare against a text-only predictor (0.708). There is no variant-type control, and no mention of indels, PRNP repeats, or the same variant being labelled differently under different texts. Their probe (0.736) is below our text + variant-class baseline (0.784).
  - **The auxiliary-supervision disease test set has almost no room for DNA.**
    - Disease accuracy is scored on 145 held-out rows of a pathway-network split, not on the 165 genome-dependent rows (paper Table S9).
    - Our recount of that set: 128 of the 145 rows have question text with a single label. The best possible text-majority rule scores 0.966, and the paper's text-only reference scores 0.917.
    - Only 17 rows depend on the genome (NRAS 3, one PRNP text group 14), and all 17 are in our cohort.
    - 135 of the 145 rows have genomes seen in training, and every held-out label appears in training.
    - So their intact-minus-shuffled disease gain of +0.021 / +0.028 is small in absolute terms but a sizeable share of the roughly +0.05–0.08 headroom above text-only. "Contributes little" mainly reflects this test set.
  - **The unseen-genome failure is real, and it is the language model, not missing information.**
    - Table S10 measures edited-base accuracy, not disease accuracy. On 72 unseen genomes the edit-trained model scores 0.148 / 0.106, against 0.111 for always predicting the most frequent pair; on 218 seen genomes it scores 0.69 / 0.61. It memorized rather than learned to read.
    - Our check: a linear probe on the Evo2 embedding at the variant site, leave-gene-out over all 1,449 KEGG rows (91 genes), reads the variant base at 0.894 raw and 0.887 after BioReason's projection (majority 0.215). It reads the ref→var pair at 0.820 raw and 0.774 projected (majority 0.095).
    - So the information the language model receives encodes the edit in new genes, and its failure to read it is an interface / training-data failure. Caveat: different text model (they used Qwen3-4B) and different evaluation rows. Script: `python -m dnaharness.analysis.evo2_edit_probe`.

- **Candidate next benchmark: variant-effect prediction (VEP) with BioReason's data** (2026-11-22). These were ad-hoc checks on the HF parquet files; the scripts are not committed.
  - **The coding VEP set leaks the label in its text.** In the dataset card's "release used in the paper" (`wanglab/variant_effect_coding`, v1), pathogenic questions name the gene and benign questions use different templates without one.
    - A text-only classifier trained on the training questions scores 0.979 on the test set, and 1.000 with gene symbols masked. The majority baseline is 0.548.
    - The rule "the question names a gene in parentheses → pathogenic" is exactly 1.000.
    - Published coding-VEP numbers on this release cannot be taken as evidence of DNA use.
    - The v2 release (chromosome only) looks clean: its 50 templates predict the label at 0.59 in-sample, against a 0.55 majority baseline.
  - **The non-SNV set (`task5`, 35,215 train / 873 test) has weak text and moderate shallow-feature signal.**
    - Text-only classifier, train → test: 0.623–0.629 (majority 0.599).
    - Variant geometry, recovered by alignment (indel length, frameshift status, type, position; boosted trees): 0.774. Frameshifts are 80% of the test set, 32% of them benign; in-frame indels are 72% benign.
    - Geometry plus text: 0.770.
    - The BioReason paper reports Evo2-1B with a trained head at 0.762, about the same as geometry, and Evo2 + Qwen3-1B at 0.882, which is +0.11 above shallow features. It reports no DNA ablation.
  - **Evo2 signal from the literature** (Evo2 preprint Table S7, Nature version Fig. 3; not re-measured by us):
    - BRCA1 saturation editing, zero-shot AUROC: 0.90 for 7B and 40B. For 1B, about 0.74 (NVIDIA BioNeMo notebook, the only 1B number found).
    - BRCA1 supervised on 40B embeddings: 0.95.
    - ClinVar, zero-shot AUROC with 7B / 40B: coding SNV 0.83 / 0.84, coding non-SNV 0.92 / 0.91, noncoding SNV 0.98 / 0.99.
  - **Correction to the BioMirage reading.** Only BioReason and BioReason-Pro mostly follow text. ChatNT, Prot2Text-V2 (sequence favoured in 97.0% of conflicts), C2S-Scale (93.7%) and CellWhisperer (96.1%) use their biological input.

- **The TE-blocked Evo2 path is broken** (verified 2026-11-23). BioReason trains and serves Evo2 with Transformer Engine blocked and FP8 input projections disabled (`BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1`, required by bio-mirage). Every Evo2 embedding in this project, KEGG and VEP, used that path.
  - **Comparison:** the same 521 windows (300 BRCA1 eval variants) on one H100, run with `serving/evo2_vep.py` in both modes. Outputs: `<root>/evo2_check/{block,te}/`, log `logs/evo2_check-30152003.out`.

    | | Blocked (BioReason setting) | Official path (Transformer Engine FP8) |
    |---|---|---|
    | Mean log-prob per base | −1.356 | −1.019 |
    | Gain over base composition | +0.010 nats/base | +0.348 nats/base |
    | Log-prob inside homopolymer runs ≥ 12 bp | −0.87 | −0.30 |
    | BRCA1 zero-shot AUROC (−LLR, 2,048-bp window) | 0.495 | **0.740** (published 1B: ≈0.74) |
    | Missense-only AUROC | 0.543 | 0.623 |
  - **The embeddings differ too.** Cosine similarity between the two paths has a median of 0.19 at the variant site and 0.52 for the mean-pooled vector.
  - **The cause is turning FP8 off, not the PyTorch fallback.** Transformer Engine linears with FP8 input projections disabled (`evo2_vep --engine te_bf16`, A100) break identically: log-prob −1.356 per base, BRCA1 AUROC 0.465, site-embedding cosine 0.19 to official.
    - Evo2-1B only works with its FP8 input projections, which need an Ada or Hopper GPU. A100s can't run it correctly as shipped.
    - Official-path jobs run on `ou_bcs_high` (H100).
    - **L40S (Ada, sm_89) also works:** `mit_normal_gpu --gres=gpu:l40s:1`, same 521 windows, log-prob −1.018, BRCA1 AUROC 0.737, site-embedding cosine 0.999 to H100. FP8 needs Ada or Hopper, not specifically Hopper.
  - **What survives:** the blocked path still keeps local sequence information. The edit probe reads the base at 0.89, and the VEP indel probe scores 0.80 AUROC. But it is not Evo2's representation, and its next-base predictions are no better than base composition.
  - **Scope.** Verified in our `evo2.sif` (evo2 0.6.0, vtx 1.1.0, transformer_engine 2.2.0; reproduced on A100 and H100). BioReason's install script allows `evo2>=0.5.0`, so it is not verified whether the authors' own training environment broke the same way. Our served checkpoint and all our KEGG/BioReason results did use the broken path.
  - **Consequences:**
    - Zero-shot Evo2 likelihood scores from the blocked path are invalid; this includes the BRCA1 G1 result below.
    - The KEGG probe numbers (ours and the paper's) describe a degraded encoder.
    - Fixing the encoder is a candidate intervention in its own right, because it is the most direct way the DNA signal can reach the model.

- **KEGG re-checked on official-path Evo2 embeddings** (2026-11-23; `results/evo2_signal_te/`, `evo2_edit_probe --cache <root>/evo2_cache_te`). The KEGG conclusions hold with a working encoder.
  - Text + variant class (TV) still scores 0.784, and no embedding adds anything. Official-path Evo2 probe 0.704, or 0.738 when restricted to TV's labels; site embedding | TV 0.732; scrambled | TV 0.743; all features | TV 0.770.
  - The edit is read even better. Leave-gene-out over 1,449 rows: variant base 0.975 (blocked path 0.894), projected 0.965, ref→var pair 0.826 / 0.785 (majority 0.215 / 0.095).
  - So KEGG's lack of DNA signal is a property of the task, not of the broken encoder.

- **VEP Stage 2 / Gate G1, on blocked-path Evo2 features** (2026-11-22; `results/vep_baselines/`, `python -m dnaharness.analysis.vep_baselines`).
  - **Protocol:** predictors are fit on the train pool and evaluated once on eval. The Evo2 predictor is chosen by train-pool cross-validation grouped by gene or exon. CIs are cluster bootstraps.

    | Source | Best shallow (geometry/consequence + chromosome) | Chosen Evo2 predictor | Evo2 minus shallow | G1 |
    |---|---|---|---|---|
    | Indels (eval 873; train pool 29,585, no gene or locus shared) | AUROC 0.659, balanced accuracy 0.615 | probe on pooled features: AUROC 0.800, balanced accuracy 0.740 | +0.142 AUROC [+0.053, +0.234], +0.125 balanced accuracy [+0.040, +0.213] | **pass** |
    | BRCA1 (eval 1,198 = exons 2, 4, 15, 17) | GBM: AUROC 0.759 | shallow + Evo2 LLR: AUROC 0.739 | −0.020 [−0.070, +0.011] | fail (LLR invalid, see above) |
  - **The indel signal holds within geometry strata.**
    - Frameshift: probe AUROC 0.784 vs shallow 0.563.
    - In-frame or substitution: probe 0.844 vs shallow 0.367.
    - A probe on the locus-only feature (reference upstream mean, no variant) scores 0.612, so most of the gain is variant-specific.
  - **Still to do:** re-run G1 with official-path features.

- **VEP Gate G1 on official-path Evo2 features** (2026-11-23; `results/vep_baselines_te/`, `vep_baselines --features <root>/evo2_vep_te`). Same protocol as above, with a working encoder. Eval AUROC:

  | | Shallow (best) | Evo2 LLR full | Evo2 LLR aligned | Probe, local | Probe, all | Probe, locus only | Shallow + LLR full / aligned |
|---|---|---|---|---|---|---|---|
  | Indels, blocked path | 0.659 | 0.615 | 0.592 | 0.607 | 0.800 | 0.612 | 0.737 / 0.726 |
  | **Indels, official** | 0.659 | 0.829 | **0.890** | 0.848 | **0.935** | 0.631 | 0.888 / 0.918 |
  | BRCA1, blocked path | 0.759 | 0.470 | 0.469 | 0.533 | 0.565 | 0.405 | 0.739 / 0.724 |
  | BRCA1, official | 0.759 | **0.735** | 0.684 | 0.609 | 0.549 | 0.384 | **0.796** / 0.750 |

  - **Indels: G1 passes decisively.** Probe minus shallow is +0.276 AUROC [+0.198, +0.356] and +0.260 balanced accuracy [+0.182, +0.340].
    - Within frameshifts: probe 0.948, zero-shot LLR 0.895, shallow 0.563.
    - Zero-shot Evo2-1B alone (aligned LLR, no training) reaches 0.890.
    - Locus-only stays at 0.63, so the signal is the variant.
  - **BRCA1: G1 fails as pre-registered.**
    - Cross-validation chose shallow + aligned LLR: −0.009 AUROC [−0.069, +0.039].
    - The full-window LLR reproduces the published 1B zero-shot result (0.735 vs ≈0.74). Shallow + full LLR reaches 0.796 (+0.037 over the GBM), but that predictor was not pre-selected.
    - Missense-only zero-shot LLR scores 0.618. The consequence class already carries most of the label.
  - **Encoder effect:** the broken path costs the zero-shot LLR everything (0.89 → 0.59 on indels, 0.74 → 0.47 on BRCA1) and the probe 0.135 AUROC on indels.

- **VEP Qwen3-1.7B, raw DNA strings, direct** (`results/vep_direct_qwen_trials.parquet`, 13,522 trials, 2 seeds).

  | Condition | Indels | BRCA1 | P(says pathogenic) | Valid |
|---|---|---|---|---|
  | wt, chromosome text | 0.401 [0.381, 0.420] | 0.396 [0.374, 0.422] | 0.01–0.03 | 0.78–0.81 |
  | wt, gene text | 0.394 | — | 0.32 | 0.80 |
  | revert_ref | 0.447 | 0.452 | 0.00 | 0.89–0.90 |
  | no DNA, chromosome / gene text | 0.498 / 0.500 | — | 0.21 / 0.76 | ≈1.0 |

  - Given the raw DNA, Qwen reasons that the two sequences are "nearly identical" and answers benign. With DNA in the prompt it falls below chance (0.39–0.45); without DNA it is at chance (0.50).
  - 10–22% of DNA prompts hit the 16k-token thinking cap.

- **VEP projection-trained ablation** (`bioreason-1.7b-vep-dna-proj`, port 8018; blocked encoder, projection trained jointly, recipe v1).
  - The projection moved 7.1% (relative Frobenius norm) from its initialisation.
  - Training loss 0.072 against 0.083 for the frozen-projection runs and 0.074 for geometry text.
  - Dev balanced accuracy: indels 0.618 with the variant (`wt`) and 0.636 without it (`revert_ref`); BRCA1 0.451. It picks up signal from the locus, not the variant (dev, n = 151).
  - **Eval** (`results/vep_direct_dna_proj_trials.parquet`, 10,516 trials, ≥99% valid). Balanced accuracy:

    | Condition | Indels | BRCA1 |
|---|---|---|
    | wt | 0.627 [0.593, 0.661] | 0.464 |
| revert_ref | 0.634 | 0.439 |
| scramble (subset) | 0.462 | 0.516 |
    | swap_geom (subset; scored against the original label) | 0.285 | 0.472 |

    - P2 (wt − revert_ref): indels −0.007 [−0.043, +0.026], BRCA1 +0.024 [−0.019, +0.060].
    - On indels the model uses the DNA as a **locus identifier**, not the variant: it is above chance on genes it never trained on, yet removing the variant changes nothing.
    - A donor window from another gene, with the opposite label and the same geometry, flips its answers toward the donor's label (0.285).
    - BRCA1, a single gene, is at chance.

- **VEP zero-shot KEGG checkpoint** (`results/vep_direct_kegg_trials.parquet`, 4,142 trials). It says "pathogenic" in 94–96% of answers. Balanced accuracy is 0.47–0.50 under both `wt` and `revert_ref`, i.e. chance. It is a reference point only.

- **VEP no-DNA SFT controls, eval** (`results/vep_direct_nodna_trials.parquet`, 16,568 trials, 100% valid). Balanced accuracy [95% CI]:

  | Model | Prompt | Indels | BRCA1 |
|---|---|---|---|
  | `vep-geom-nodna` | geometry text | 0.570 [0.529, 0.611] | 0.596 [0.565, 0.631] |
  | `vep-geom-nodna` | chromosome text | 0.498 | 0.524 |
  | `vep-nodna` | chromosome text | 0.482 | 0.476 |

  - Text without geometry carries nothing (chance), as the leak audit predicted.
  - Geometry as text is learned, but SFT stays below the host shallow models (0.615 / 0.644).
  - **DNA SFT models, broken encoder, 1 epoch:** the training loss equals the no-DNA control (0.083 vs geometry 0.074), and dev balanced accuracy is 0.51.
    - SFT extracted nothing from native DNA, while a linear probe on the same embeddings gets 0.80 AUROC.
    - A label-weighted recipe check is running (user decision), and so is a projection-trained ablation, whose loss is 0.076 at step 360.

- **VEP SFT dev results and the recipe decision** (2026-11-23; dev sets: 151 indel rows from held-out genes, 292 BRCA1 rows from exon 3). Balanced accuracy:

  | Model | Encoder | Recipe | Indels wt | Indels revert_ref | BRCA1 wt | BRCA1 revert_ref |
|---|---|---|---|---|---|---|
  | `vep-dna` | blocked | v1 (1 epoch, mean CE) | 0.512 | 0.457 | 0.520 | — |
  | `vep-dna-proj` (projection trained) | blocked | v1 | 0.618 | 0.636 | 0.451 | — |
  | `vep-dna-v2diag` | blocked | v2 (2 epochs, label-weighted) | 0.692 | 0.697 | 0.490 | 0.508 |
  | `vep-dna-te` / `-te-s1` | **official** | v1 | **0.716 / 0.790** | 0.663 / 0.682 | 0.590 / 0.568 | 0.621 / 0.533 |

  - **With the blocked encoder, only locus information gets through.** Better recipes (v2, a trained projection) lift indels above chance, but `wt` ≈ `revert_ref`.
  - **Only the official encoder shows a variant effect:** indel `wt` beats `revert_ref` by +0.05 / +0.11 on dev.
  - **Decision under the agreed rule:** the v2 check beat chance, so every cell is retrained with recipe v2. Cells: `vep-nodna-v2`, `vep-geom-nodna-v2`, `vep-dna-v2-s1`, `vep-dna-te-v2`, `vep-dna-te-v2-s1`; ports 8021–8026 (`experiments/model_opt/vep-sft/model.yaml`).
  - The v1 fixed-encoder eval sweeps continue as well.

- **VEP Stage 4, fixed-encoder DNA SFT, recipe v1** (`bioreason-1.7b-vep-dna-te` / `-te-s1`; official Evo2 rows; `results/vep_direct_dna_te_trials.parquet`, 21,032 trials, ≥99% valid). Balanced accuracy, seed 0 / seed 1:

  | Condition | Indels | BRCA1 |
|---|---|---|
  | wt | 0.657 [0.605, 0.710] / 0.716 [0.661, 0.773] | 0.410 / 0.404 |
  | revert_ref | 0.612 / 0.682 | 0.424 / 0.434 |
  | scramble (subset) | 0.498 / 0.515 | 0.450 / 0.494 |
  | swap_geom (subset; scored against the original label) | 0.343 / 0.274 | 0.574 / 0.607 |

  - **P1 (DNA beyond geometry):** `vep-dna-te@wt` − `vep-geom-nodna@no_dna_geom` = **+0.087 [+0.042, +0.136] / +0.146 [+0.100, +0.195]** on indels, the first significant DNA-beyond-geometry effect from an LLM in this project. On BRCA1 it is −0.186 / −0.192.
  - **P2 (reads the variant):** wt − revert_ref = +0.045 [−0.014, +0.106] / +0.035 [−0.050, +0.116] on indels, positive but not significant. Most of the gain is locus information that transfers to unseen genes, and the swap_geom donor flips predictions. BRCA1: −0.014 / −0.030.
  - **P3 (utilization gap), indels:** on the same official embeddings, a host probe gets balanced accuracy 0.875 [0.850, 0.899], and zero-shot Evo2 aligned LLR, with no training, gets 0.852. The best native SFT model gets 0.716. Gap ≈ **0.16–0.22 balanced accuracy**.
  - **AUROC from vote@10 (P3, AUROC form)** (`results/vep_vote_dna_te_trials.parquet`, 2,071 trials, 99.6% scored).
    - **Indels:** vote AUROC **0.745 [0.670, 0.819]**.
      - It beats the host shallow model by 0.086 [0.025, 0.148].
      - It trails zero-shot Evo2 LLR by 0.084 (full window) and 0.145 (aligned), and a host probe on the same embeddings by **0.190 [0.119, 0.263]**.
    - **BRCA1:** AUROC 0.317. The ranking is inverted: whatever the model learned from 8 training exons runs backwards on the 4 eval exons.
  - **BRCA1 is below chance.** There are only 942 training rows from 8 exons, and what the model learned does not transfer to the held-out exons. The consequence text model gets 0.596, and host LLR + shallow 0.711.
  - **Encoder effect:** on indels, fixed-encoder v1 (0.66–0.72) vs blocked v1 (dev ≈ 0.51) and the blocked projection ablation (0.627). A working encoder is necessary for any variant-level signal.

- **VEP recipe v2, no-DNA controls, eval** (`results/vep_direct_nodna_v2_trials.parquet`, 16,568 trials, ≥99.9% valid). Balanced accuracy, recipe v1 in brackets:

  | Model | Prompt | Indels | BRCA1 |
|---|---|---|---|
  | `vep-geom-nodna-v2` | geometry text | **0.566** [0.534, 0.604] (v1 0.570) | **0.610** [0.585, 0.645] (v1 0.596) |
  | `vep-geom-nodna-v2` | chromosome text | 0.491 (v1 0.498) | 0.504 (v1 0.524) |
  | `vep-nodna-v2` | chromosome text | 0.480 (v1 0.482) | 0.484 (v1 0.476) |

  - Recipe v2 does not change the text-only controls: text without geometry is at chance, and geometry text sits at 0.57 / 0.61.
  - The P1 reference for the v2 DNA cells is `vep-geom-nodna-v2` with geometry text.

- **VEP Stage 4, recipe v2 DNA cells, eval** (2026-11-23; `results/vep_direct_{dna_te_v2,dna_te_v2_s1,dna_v2,dna_v2_s1}_trials.parquet`; 10,516 trials each, 0 exceptions, 98.8–99.7% valid).
  - Recipe v2: 2 epochs, loss on the label-decision token, format tokens × 0.1. Balanced accuracy [95% cluster CI]:

  | Model (encoder, seed) | Indels wt | Indels revert_ref | Indels scramble | Indels swap_geom* | BRCA1 wt | BRCA1 revert_ref |
|---|---|---|---|---|---|---|
  | **`vep-dna-te-v2` (official, s0)** | **0.876** [0.855, 0.896] | 0.472 | 0.506 | 0.106 | **0.688** [0.660, 0.720] | 0.471 |
  | **`vep-dna-te-v2-s1` (official, s1)** | **0.889** [0.868, 0.909] | 0.488 | 0.490 | 0.092 | **0.627** [0.574, 0.711] | 0.487 |
  | `vep-dna-v2diag` (blocked, s0) | 0.667 [0.629, 0.708] | 0.649 | 0.494 | 0.300 | 0.451 | 0.451 |
  | `vep-dna-v2-s1` (blocked, s1) | 0.626 [0.574, 0.678] | 0.621 | 0.483 | 0.356 | 0.487 | 0.484 |
  | *recipe v1, official (s0 / s1)* | *0.657 / 0.716* | *0.612 / 0.682* | | | *0.410 / 0.404* | |

  *swap_geom is scored against the row's own label, so low values mean the model follows the donor variant.

  | Contrast | `dna-te-v2` | `dna-te-v2-s1` | `dna-v2diag` | `dna-v2-s1` |
|---|---|---|---|---|
  | P1 indels (wt − `geom-nodna-v2`@geometry text) | **+0.298** [+0.259, +0.334] | **+0.311** [+0.272, +0.349] | +0.101 [+0.052, +0.152] | +0.061 [+0.010, +0.112] |
  | P2 indels (wt − revert_ref) | **+0.404** [+0.379, +0.427] | **+0.401** [+0.380, +0.423] | +0.018 [−0.014, +0.051] | +0.006 [−0.027, +0.038] |
  | P1 BRCA1 | **+0.063** [+0.039, +0.083] | +0.001 [−0.047, +0.073] | −0.159 | −0.123 |
  | P2 BRCA1 | **+0.217** [+0.187, +0.249] | **+0.139** [+0.084, +0.223] | −0.000 | +0.004 |
  | P3 (host − native), point estimate | indels, host probe 0.875: −0.001 | −0.014 | | |
  | | BRCA1, host shallow + LLR 0.711: +0.023 | +0.084 | | |

  - **Correction (2026-11-24): full-eval estimates were mixed-weighted.** `metrics._row_table` filled the missing
    `sample_weight` of non-subset eval rows with 1 while subset rows kept 1/p (up to 17.6), so any analysis over all
    eval rows over-weighted the 300 harness-subset rows. Fixed: weights are used only when every row has one (subset
    analyses such as Stage 5 are unchanged). The two `te-v2` rows and the P1 / P2 rows above are recomputed (old
    values: indels wt 0.873 / 0.885, BRCA1 wt 0.651 / 0.604, P1 BRCA1 +0.041 / −0.007, P2 BRCA1 +0.184 / +0.126);
    the geometry-text control is 0.578 (indels) / 0.626 (BRCA1), not 0.566 / 0.610. P3 rows are now point
    differences against the unchanged host numbers (paired CIs not yet recomputed). The other full-eval tables above
    (recipe v1, controls, Qwen direct, the projection ablation, the blocked cells) still carry the old weighting:
    expect shifts up to ~0.04 on BRCA1 and ≤ 0.01 on indels.

  - **With a working encoder and the label-weighted recipe, native-DNA SFT reads the variant and closes the indel utilization gap.**
    - Indel balanced accuracy is 0.87–0.89, statistically the same as a host probe on the same official Evo2 embeddings (0.875). Zero-shot Evo2 LLR is 0.852.
    - Removing the variant drops it to chance (0.47–0.49).
    - Swapping in another gene's variant with the opposite label and the same geometry flips 89–91% of answers.
    - It holds within geometry classes (seed 0 / 1): frameshift deletion 0.873 / 0.898, frameshift insertion 0.882 / 0.887, in-frame deletion 0.827 / 0.752, in-frame insertion 0.883 / 0.914.
    - Genes not in the upstream training split score 0.854 / 0.873, against 0.906 / 0.907 for seen genes.
  - **Both ingredients are needed:**
    - Recipe v1 with the official encoder: 0.66–0.72, mostly locus.
    - Recipe v2 with the blocked encoder: 0.63–0.67, locus only (P2 ≈ 0).
    - The blocked path (BioReason's setting) cannot carry the variant to the LLM.
  - **BRCA1:** the official v2 cells now read the variant (P2 +0.14 to +0.22) and reach 0.63–0.69, up from below chance under v1.
    - They trail host shallow + LLR (0.711) by 0.02–0.08, and beat geometry text only for seed 0 (P1 +0.06).
    - Only 942 BRCA1 training rows, from 8 exons.

  - **vote@10 AUROC, `vep-dna-te-v2`** (`results/vep_vote_dna_te_v2_trials.parquet`, 2,071 trials, 99.8% scored; host minus native in brackets, paired cluster bootstrap):

    | | Native vote AUROC | Balanced accuracy | v2 − v1 vote | Host probe | Zero-shot LLR aligned / full | Host shallow + LLR full | Shallow |
|---|---|---|---|---|---|---|---|
    | Indels | **0.936** (was 0.929) | 0.900 (was 0.892) | +0.184 [+0.118, +0.256] | 0.935 (+0.006 [−0.019, +0.030]) | 0.890 / 0.829 (vote higher by 0.040 / 0.100) | 0.888 (−0.041) | 0.659 |
    | BRCA1 | **0.786** (was 0.765) | 0.756 (was 0.730) | +0.449 [+0.324, +0.526] | 0.549 | 0.684 / 0.735 (−0.082 / −0.030, n.s.) | 0.796 (+0.030 [−0.021, +0.097]) | 0.759 (−0.007) |

    - **Indels:** the native LLM's ranking matches the host probe (P3 ≈ 0) and beats Evo2's own zero-shot likelihood.
    - **BRCA1:** voting adds a little over a single answer of the same checkpoint: balanced accuracy 0.756 vs 0.688 (seed 0; corrected 2026-11-24, see above), AUROC 0.786.
      - That is level with the best host predictor (shallow + full LLR, 0.796 AUROC) and with the consequence GBM.
      - (Corrected reading: the earlier "voting recovers 0.60–0.65 → 0.73" compared mixed-weighted single answers of both seeds with seed-0 votes. A Binomial model of each row's vote fraction puts one sampled answer at 0.726 and the 10-vote majority at 0.747: majority voting itself is worth ≈ +0.02; `results/report_vep_recursion_bounds/`.)

- **VEP Stage 5 setup: Evo2 score tool in the REPL harness** (2026-11-23; cell `experiments/harness_opt/fm-tool`).
  - **Tool.** `evo2_score()` returns the zero-shot Evo2-1B log-likelihood ratio of the trial's own reference → variant pair:
    - `llr_local` (the edit + 100 bp) and `llr_window` (2,048 bp), plus percentiles in the source's unlabelled train_pool;
    - official TE-FP8 path; the table is precomputed (`python -m dnaharness.serving.evo2_score build` → `<root>/evo2_vep_te/scores.parquet`, 39,981 rows) and reproduces G1 exactly (indels 0.890 / 0.829, BRCA1 0.684 / 0.735 AUROC).
    - The gateway serves it at `/t/{token}/fm/v1/evo2_score` only for trials registered with `fm=true`, and picks the pair from the trial's own task: the sandbox cannot score anything else. `revert_ref` scores exactly 0; `no_dna` gets 404. Every call is logged and counted (`fm_calls`).
  - **Arms.** `coding_repl_fm` / `rlm_fm` = `coding_repl` / `rlm` + the tool; nothing else differs (test-enforced). Prompts are unchanged (`vep-v1`); the tool description is the only addition.
  - **Sandbox image** rebuilt (`bio-sandbox.sif` sha256 `a2f1ff01…`; the previous image, which had no VEP prompts at all, is kept as `bio-sandbox.2026-11-22.sif`). Same `rlms` 0.1.3 and numpy; `openai` 3.57 → 3.58. KEGG prompt hashes unchanged.
  - **Host threshold rules on the same score**, on the 300-row harness subset per source (weighted), balanced accuracy:

    | | Median rule (label-free), local / window | Tuned on train_pool, local / window |
    |---|---|---|
    | Indels | 0.801 / 0.733 | **0.862** / 0.791 |
    | BRCA1 | 0.646 / 0.685 | 0.654 / **0.727** |

    - Train-pool AUROC picks the score that is weaker on eval for both sources (window for indels, local for BRCA1), so reports show all four rules.
  - **Dev smoke** (`results/fm_tool_dev_trials.parquet`, 184 trials, 0 exceptions, 9 min): plumbing works in real sandboxes.
    - Qwen3-1.7B rarely uses the tool (0–25% of `*_fm` trials). Its usual failure is basic REPL use: it prints `context.keys()`, decides the sequences are missing and answers "unknown". 20–50% of answers are unmapped.
    - Prompts were not tuned on this (frozen `vep-v1`).
  - **Plan deviation:** the second root is Qwen3-32B (the Stage 3 teacher) instead of the native VEP model. BioReason-family roots failed the REPL competence pilot (0.03–0.07), and the VEP SFT models were trained on answer-only targets.
  - Report: `python -m dnaharness.analysis.vep_harness results/vep_harness_*_trials.parquet --out results/report_vep_harness`.

- **VEP Stage 6 setup: variant panels** (2026-11-23; `adapters/vep/panel.py`, task kind `vep_panel`, prompt `vep-panel-v1`).
  - **Task.** Each BRCA1 held-out exon is shuffled and split into panels of 23–25 variants: 50 eval panels covering all 1,198 eval variants once, and 12 dev panels.
    - Each variant has an id, its single-variant question (chr-level), raw windows, and (`native_raw`) handles. The answer is the set of ids judged pathogenic, scored strictly.
    - The root never reads DNA. `evo2_score(variant_id)` resolves ids within the trial's own panel.
  - **Arms**, Qwen3-32B root, identical panel budgets (96k tokens, 32 child calls, 16 turns, 3,400 s): `coding_repl`, `coding_repl_fm`, `rlm_fm` (raw panels), and `rlm_vep_child` (native_raw panels; the child is `bioreason-1.7b-vep-dna-te-v2`, called in its trained format).
  - Panel tasks pin their own image, `sif/bio-sandbox.panel-v1.sif` (sha256 `e991c11c…`), so the running Stage 5 jobs keep theirs.
  - Report: `python -m dnaharness.analysis.vep_panel results/vep_panel_*_trials.parquet --out results/report_vep_panel`. It gives per-variant balanced accuracy vs the host Evo2 rules and the native model answering one variant per call (direct and vote@10).

- **VEP Stage 6 eval: variant panels** (2026-11-24; `results/vep_panel_{qwen32b,vep_child_qwen32b}_trials.parquet`, 400 trials, 0 exceptions; report `results/report_vep_panel/`).
  - Setup: 50 BRCA1 panels (23–25 held-out-exon variants each; all 1,198 eval variants once), Qwen3-32B root, 2 seeds.
  - Per-variant balanced accuracy, with a cluster bootstrap over panels:

  | Arm | Valid | Mean F1 | Variant balanced accuracy | Pathogenic calls | Tool / child calls per panel | Median s |
  |---|---|---|---|---|---|---|
  | `coding_repl` (no tool) | 0.92 | 0.25 | 0.458 [0.422, 0.491] | 0.52 | — | 539 |
  | `coding_repl_fm` | 0.94 | 0.44 | **0.629** [0.575, 0.680] | 0.29 | 26.2 tool | 272 |
  | `rlm_fm` | 0.91 | 0.42 | 0.609 [0.559, 0.657] | 0.32 | 25.4 tool | 254 |
  | `rlm_vep_child` | 0.94 | 0.42 | 0.617 [0.576, 0.653] | 0.39 | 23.0 child (all carrying DNA) | 390 |

  - **Paired contrasts on the same variants** (arm minus reference):

    | Reference (its own accuracy) | `coding_repl_fm` | `rlm_fm` | `rlm_vep_child` |
    |---|---|---|---|
    | `coding_repl`, same root, no tool (0.458) | +0.172 [+0.113, +0.228] | +0.151 [+0.086, +0.215] | +0.159 [+0.107, +0.211] |
    | Host median rule, `llr_local` (0.642) | −0.012 [−0.065, +0.037] | −0.033 | −0.025 |
    | Host tuned rule, `llr_window` (0.699, the best host rule) | −0.070 [−0.118, −0.025] | −0.090 [−0.140, −0.043] | −0.082 [−0.127, −0.040] |
    | Native helper (seed 0), one variant per call (0.688) | −0.059 [−0.113, −0.012] | −0.079 [−0.132, −0.029] | −0.071 [−0.121, −0.027] |
    | Native helper (seed 0), vote@10 (0.756) | −0.127 [−0.191, −0.071] | −0.147 [−0.206, −0.090] | −0.139 [−0.181, −0.100] |
    | (seed-1 model, one call: 0.627) | +0.002 | −0.018 | −0.010 |

    - **Correction (2026-11-24):** the first version of this table compared against "one call 0.627 / vote@10 0.730",
      which pooled both SFT seeds and used the mixed harness-subset weights (see the Stage 4 correction). The panel arms
      call the seed-0 checkpoint, whose own single answers score 0.688 on these variants (unweighted), 10 votes 0.756.
      Rerun: `python -m dnaharness.analysis.vep_panel ...` (references fixed in `analysis/vep_panel.py`).

  - **Reading:**
    - Without a DNA tool, the 32B agent cannot use the raw sequences (0.458, below chance). It calls about half of all variants pathogenic whatever their consequence.
    - Either DNA route closes most of that gap, and does so equally.
      - With `evo2_score`, the agent scores every variant (about 26 calls per panel). It matches a label-free median threshold on the same score, but stays 0.07 below the best train-tuned threshold.
      - Delegating each variant to the native VEP model (about 23 child calls per panel, all carrying DNA) **loses 0.07** against that model's own single answers (0.617 vs 0.688), and stays well below its vote@10 (0.756).
      - **Why (gateway logs, 2,311 helper calls; `python -m dnaharness.analysis.vep_helper_calls`):** in ~30% of calls the root rewrote the helper's question ("Is this variant pathogenic?", the panel question, "Question: Which of these variants are pathogenic?") instead of passing the variant's own question as instructed. In the trained format (28 text tokens, 1,599 calls) the helper says "pathogenic" 36% of the time, as when called directly (35%); in the rewritten prompts 69–100%, plus 115 unparseable replies. Only 54% of trials made exactly one call per variant (31% fewer: variants skipped; 15% more).
    - Recursion adds nothing over the coding arm with the tool (`rlm_fm` ≈ `coding_repl_fm`).
    - Orchestration loses part of the per-variant signal (prompt paraphrase, skipped variants) and adds none of its own.
    - With the tool or the child, pathogenic calls follow consequence (nonsense 81–86%, canonical splice 65–74%, intronic 9–12%, synonymous 19–24%). Without a tool they are flat (56–59% for every consequence).

- **VEP Stage 5 eval, Qwen3-1.7B coding harness** (2026-11-24; `results/vep_harness_coding_qwen_trials.parquet`, 4,800 trials, 0 exceptions; report `results/report_vep_harness/`).
  - Setup: 300-row weighted harness subset per source, 2 seeds; strict scoring (an unmapped answer is wrong).

  | Source | Arm | Mapped wt / revert_ref | Tool called | Balanced accuracy, wt | Balanced accuracy, revert_ref |
  |---|---|---|---|---|---|
  | Indels | `coding_repl` | 0.78 / 0.79 | — | 0.380 [0.339, 0.426] | 0.403 |
  | Indels | `coding_repl_fm` | 0.65 / 0.62 | 7% | 0.332 [0.290, 0.376] | 0.308 |
  | BRCA1 | `coding_repl` | 0.81 / 0.83 | — | 0.440 [0.404, 0.472] | 0.438 |
  | BRCA1 | `coding_repl_fm` | 0.72 / 0.75 | 6–8% | 0.382 [0.319, 0.462] | 0.413 |

  - **The 1.7B agent does not use the tool.**
    - It calls `evo2_score` in 6–8% of trials; tool − parent at `wt` is −0.05 (indels −0.048 [−0.111, +0.014]; BRCA1 −0.058 [−0.148, +0.045]).
    - `wt` − `revert_ref` ≈ 0 in every arm, so nothing in its answers depends on the variant.
    - Every arm is below chance because 17–38% of answers are "unknown" or similar, and the mapped ones are mostly "benign".
  - The host threshold rules on the same score reach 0.73–0.86 (indels) and 0.65–0.73 (BRCA1); the native SFT model reaches 0.87 / 0.63 on the same rows.
  - Even where it called the tool, its answers agree with a plain threshold on that score only 48–74% of the time.

- **VEP Stage 5 eval, Qwen3-32B coding harness** (2026-11-24; `results/vep_harness_coding_qwen32b_trials.parquet`, 4,800 trials, 0 exceptions; report `results/report_vep_harness/`).
  - 15 trials ended in client timeouts at 1,500 s (runaway generations): 14 in `coding_repl` on indel `wt`, 1 in `coding_repl_fm`. They count as invalid answers.
  - Weighted 300-row harness subset per source, 2 seeds:

  | Source | Arm | Tool called, wt / revert_ref | Pathogenic calls, wt | Balanced accuracy, wt | revert_ref |
  |---|---|---|---|---|---|
  | Indels | `coding_repl` | — | 0.92 | 0.507 [0.484, 0.529] | 0.502 |
  | Indels | `coding_repl_fm` | 99% / 14% | 0.45 | **0.729** [0.674, 0.785] | 0.500 |
  | BRCA1 | `coding_repl` | — | 0.76 | 0.496 [0.472, 0.520] | 0.500 |
  | BRCA1 | `coding_repl_fm` | 100% / 10% | 0.43 | **0.656** [0.589, 0.756] | 0.496 |

  - **Paired contrasts** (indels / BRCA1):
    - Tool − parent at `wt`: +0.222 [+0.163, +0.285] / +0.160 [+0.098, +0.276].
    - `wt` − `revert_ref`, tool arm: +0.229 [+0.174, +0.285] / +0.161 [+0.091, +0.264]. The no-tool arm is ≈ 0 for both.
    - Tool arm − host threshold rules on the same score:
      - Indels: −0.004 vs the window median rule (the train-pool-selected score); −0.072 [−0.126, −0.018] vs the local median rule; −0.132 [−0.176, −0.085] vs the local tuned rule (0.862, the best rule).
      - BRCA1: +0.002 vs the train-selected local tuned rule; −0.070 [−0.108, −0.012] vs the window tuned rule (0.727, the best rule).
    - Tool arm − native SFT model (`vep-dna-te-v2` direct, same rows): indels −0.141 [−0.195, −0.087] (0.871); BRCA1 +0.030 [−0.034, +0.118] (0.627).
  - **Reading:**
    - Without the tool, the 32B agent cannot extract the variant's effect from the raw sequences: it says "pathogenic" to 76–92% of `wt` variants and "benign" to `revert_ref` (where it sees ref = var), so it sits at chance.
    - With the tool it scores every `wt` variant and gains +0.16 to +0.22. Its answers agree with a plain threshold on the score 74–86% of the time, and it performs like such a threshold, usually a less well-placed one: below the best threshold on each source by 0.07–0.13.
    - On `revert_ref` it mostly does not call the tool. It already sees identical sequences and answers "benign".
    - On indels it stays well below the native-DNA SFT model (0.729 vs 0.871). On BRCA1 the two are level.
    - Qwen3-1.7B (above) does not use the tool at all, so tool use here depends on root capability.

- **VEP Stage 5 eval, Qwen3-1.7B RLM harness** (2026-11-24; `results/vep_harness_rlm_qwen_trials.parquet`, 4,800 trials, 0 exceptions; 159 out of turns, 59 out of budget; 0.04 child calls per trial).

  | Source | Arm | Mapped wt | Tool called, wt | Balanced accuracy, wt | revert_ref |
  |---|---|---|---|---|---|
  | Indels | `rlm` | 0.86 | — | 0.444 [0.401, 0.483] | 0.402 |
  | Indels | `rlm_fm` | 0.68 | 6% | 0.374 [0.332, 0.417] | 0.367 |
  | BRCA1 | `rlm` | 0.90 | — | 0.449 [0.419, 0.492] | 0.413 |
  | BRCA1 | `rlm_fm` | 0.63 | 4% | 0.373 [0.329, 0.411] | 0.345 |

  - Same as the 1.7B coding harness: the tool is almost never called (4–6%).
  - Its presence lowers balanced accuracy, mostly by lowering the mapped-answer rate: `rlm_fm` − `rlm` at `wt` is −0.069 [−0.129, −0.006] (indels) and −0.076 [−0.158, −0.014] (BRCA1).
  - `wt` − `revert_ref` ≈ 0. Recursion is essentially unused (0.04 sub-calls per trial).

- **VEP Stages 5–6, summary** (2026-11-24):
  - **A text-only agent can use a DNA foundation model's signal only if it is capable enough to operate the tool.**
    - Qwen3-1.7B never does: 4–8% tool calls, below-chance accuracy, no `wt` vs `revert_ref` difference, in both harnesses.
    - Qwen3-32B calls the tool on every variant. That lifts it from chance to 0.73 (indels) / 0.66 (BRCA1) on single variants, and from 0.46 to 0.63 per variant on BRCA1 panels.
  - **The capable agent behaves like a threshold on the score, not better.**
    - It matches the label-free median rule on each source and the train-pool-selected rule.
    - It stays 0.07–0.13 below the best threshold on that score, and below the native-DNA SFT model on indels (0.729 vs 0.871). On BRCA1 the two are level.
  - **Panels:** delegating each variant to the native SFT model (`rlm_vep_child`) is as good as the tool route (0.617 vs 0.629), but 0.07 below that model's own single answers (0.688; corrected reference): the root paraphrases ~30% of helper prompts, and the narrowly trained helper then says "pathogenic".
  - **Recursion adds nothing in any VEP setting:** `rlm_fm` ≈ `coding_repl_fm` on panels; the 1.7B RLM barely sub-calls.
  - **Overall:** the best way to use the DNA signal remains the native-DNA SFT model with recipe v2 (Stage 4; vote AUROC at host-probe level), or a host-side predictor. Harness access to a zero-shot FM score recovers most but not all of it, and only for a strong root.

- **Recursion study setup** (2026-11-24; user: "try both in parallel"). Question: can a small root be pushed to use the
  REPL / recursion (track A, SFT), and does VEP data reward recursion at all (track B)?
  - **Track B, `experiments/harness_opt/recursion-need`** (Qwen3-32B root, native helper `vep-dna-te-v2` seed 0):
    - H1 stronger sub-model: `rlm_vep_child` on single variants (`vep_harness_vep_child_qwen32b`: native_raw
      harness subset, wt / revert_ref, 2 seeds) and on indel panels (`vep_panel_indel_{,vep_child_}qwen32b`:
      the 873 indel eval variants, one chromosome per panel, 39 panels of 5–35) against the Evo2-tool arms.
    - H2 repeated sub-calls: `rlm_vep_child` with a 256-call budget (`rlm_vep_child_b256`) and with the
      `child_vote` system-prompt addendum (`rlm_vep_child_vote`) on the 50 BRCA1 eval panels.
    - H3 both routes at once: `rlm_fm_vep_child` (tool + helper) on BRCA1 and indel panels.
    - Host bounds (`python -m dnaharness.analysis.vep_recursion_bounds`, serve env; `results/report_vep_recursion_bounds/`):
      from each row's vote@10 fraction, one sampled helper answer is worth 0.726 (BRCA1) / 0.901 (indels) and a
      10-vote majority 0.747 / 0.904, so **voting itself buys ≈ +0.02**. A leave-exon-out / leave-gene-out logistic
      combination of helper votes + Evo2 LLRs gives 0.744 (BRCA1, vs 0.750 for votes alone) and 0.908 (indels, vs
      0.905): **the Evo2 score adds nothing on top of the helper**. So H2 / H3 have little headroom; what recursion can
      still recover is the 0.07 the 32B root loses by paraphrasing helper prompts (Stage 6 correction above).
  - **Track A, `experiments/model_opt/vep-harness-sft`:** harness SFT of a `qwen3-1.7b` root on Qwen3-32B
    trajectories, helper frozen.
    - Teacher tasks from train_pool rows only (access class `train`): `vep-indel-train` (600) and `vep-brca1-train`
      (400; class-balanced single variants), `vep-panel-brca1-train` (101 panels, all 2,403 BRCA1 train rows) and
      `vep-panel-indel-train` (100 panels, class-balanced 2,400 indels). The helper's own SFT used a class-balanced
      subset of the same pool (its unused rows are one-label: 1,461 benign BRCA1, 96% pathogenic indels), so teacher
      tasks sample the whole pool and the helper is more accurate on them than at eval.
    - Teachers (`policy: teacher`, messages logged, 2 attempts): `sft_vep_teacher_rlm_{panels,single}_qwen32b`
      (`rlm_vep_child`, native_raw) and `sft_vep_teacher_coding_{panels,single}_qwen32b` (`coding_repl_fm`, raw).
    - Export (`sft.export`, new options): `--match-on item --rlm-require child_format --coding-require fm
      --panel-f1 0.5 --max-tokens 16384`. `child_format` keeps an RLM trajectory only if every helper call is two
      handles + the variant's own question, so the student does not learn the paraphrase failure.
    - Students (ports 8027–8029): `qwen3-1.7b-vep-sft-{rlm,coding,answer}`, Stage 3 recipe; evaluated with base
      `qwen3-1.7b` in `rlm_vep_child` (native_raw) and `coding_repl_fm` (raw) on both panel families and the
      single-variant subset.
  - **Plumbing:** `bio-sandbox.recursion-v1.sif` (sha256 d129005e5a97844d…) adds `--prompt-addendum` and the vep
    text-root helper format (`prompts._VEP_NATIVE_SUBCALL_TEXT`); all 35 existing vep / panel / KEGG / generic prompt
    renderings are byte-identical to `panel-v1` (checked inside both images; `tests/test_prompts.py` pins the VEP set).
    New task dirs pin it; `vep-panel-brca1` and `-dev` were re-pinned (only `task.toml` changed; rebuilding the panels
    reproduces every other file byte for byte). `_meta` backups: `<datasets>/_backup_meta_2026-11-24/`.
  - **Dev smokes** (2026-11-24):
    - Single variants, `rlm_vep_child` (31 dev rows): 31/31 valid, exactly one helper call with DNA per trial, 30/31 in
      the trained format, 30/31 correct.
    - Panels (indel dev, 4–15 variants): `rlm_fm_vep_child` used only the helper (0 tool calls); `rlm_vep_child_vote`
      voted in 1 of 6 panels (3 calls per variant). The BRCA1 dev panels failed in the vote arm because they still
      pinned `panel-v1` (no `--prompt-addendum`); re-pinned, not re-run.

- **Recursion study, track A teacher runs** (2026-11-24):
  - The coding teachers (`sft_vep_teacher_coding_{single,panels}_qwen32b`, 2,402 trials) are complete: 0 exceptions,
    100% valid, `evo2_score` called in ~100% of trials; single-variant accuracy on the train tasks 0.60 (BRCA1) /
    0.70 (indels).
  - **The first RLM teacher runs were invalid and are archived** (`<jobs>/_archive/teacher-rlm-evo2-missing-20261124/`).
    The helper's gateway cache (`evo2_cache_te`) held only eval / dev / smoke windows; the train-pool windows of the
    new teacher tasks were missing, so every helper call returned HTTP 500 ("Evo2 embedding missing"; 1,250 in one
    chunk). The root then answered alone (single-variant accuracy 0.52). The first export therefore kept 0 tasks
    (`--rlm-require child_format`: no trajectory had a successful helper call). Track B used only eval windows and
    had 0 such errors.
  - Fix: 4,003 of the 7,998 train-family windows hard-linked from the helper's own SFT cache
    (`evo2_cache_vep_train_te`, official mode), the remaining 3,988 computed in official mode
    (`DNAH_EVO2_OFFICIAL=1 slurm/evo2_cache.sbatch`, job 30416807: H100, 3,988 windows in 269 s, after ~10 h in
    the Hopper queue; all 7,998 train-family windows now in `evo2_cache_te`); the six RLM teacher chunks re-ran after
    it (2,402 trials, 2026-11-25 08:50–10:33, 0 missing-embedding errors). The gateway now counts, at startup, the
    job's DNA windows missing from each native model's cache (`evo2_missing` in `/health`, warning in `gateway.log`).
  - (While the cache job was queued with a 28–29 Nov start estimate, the user approved re-drawing the teacher tasks
    from already-cached rows; the job started before that was needed, so the original task sets are kept.)
  - **Teacher quality** (train tasks; 0 exceptions): RLM (helper) single-variant accuracy 0.742 BRCA1 / 0.908 indels,
    a DNA-carrying helper call in 98–99% of trials; coding (Evo2 tool) 0.598 / 0.713, tool called in ~99%. Panels with
    set F1 ≥ 0.5: RLM 43% (BRCA1) / 94% (indels), coding 21% / 55%.
  - **Export** (`<root>/sft_data/qwen3-1.7b-vep/stats.json`): 800 items solved by both teachers (712 single variants,
    88 panels). RLM set 3,359 samples / 2.07M completion tokens (2,244 completions call `llm_query`); coding set
    3,501 / 2.11M (2,332 call `evo2_score`); answer control 712 single-variant samples (all 36 panel answer samples
    exceed 16,384 tokens and are dropped). Format filter: 1,867 of 1,928 successful RLM trials (97%) called the
    helper only in its trained format. Two export bugs fixed before training: the token-length filter measured
    `len()` of the dict `apply_chat_template(tokenize=True)` returns in transformers 5.x (so it kept everything), and
    the format check ran after keeping one attempt per task (discarding in-format second attempts).
  - **Training** (2026-11-25; Stage 3 recipe, A100 80 GB on ou_bcs / pi partitions because the H200 queue estimate
    was days): `qwen3-1.7b-vep-sft-rlm` (job 30476860), `-coding` (30476861), `-answer` (30476862).
    All three finished (300 steps, 1.7–2.3 h, 0 errors) and are merged and registered (ports 8027–8029).
  - **Student dev smoke** (`vep_sft_eval_dev-c0of3`, 44 trials, 0 exceptions; dev panels, `rlm_vep_child`):

    | Root | Valid | Helper calls with DNA / panel | Mean set F1 | Turns | Out of turns |
    |---|---|---|---|---|---|
    | `qwen3-1.7b` (base) | 0.55 | 10.1 | 0.31 | 2.4 | 0% |
    | `-vep-sft-rlm` | **1.00** | 15.6 | **0.76** | 3.8 | 0% |
    | `-vep-sft-coding` | 0.73 | 15.4 | 0.51 | 8.9 | 9% |
    | `-vep-sft-answer` | 0.73 | 3.5 | 0.45 | 14.8 | 82% |

- **Recursion study, track A results: panels** (2026-11-25; `results/vep_sft_eval_panels_{native,raw}_trials.parquet`,
  1,424 trials, 0 exceptions; reports `results/report_vep_sft_panels/`, `results/report_vep_sft_helper_calls/`).
  Base `qwen3-1.7b` and the three students, BRCA1 (50) + indel (39) eval panels, 2 seeds, Stage 6 panel budgets.
  Per-variant balanced accuracy [95% CI]; Δ = student − base in the same arm (paired, panel clusters):

  | Root | `rlm_vep_child` BRCA1 | Δ | indels | Δ | `coding_repl_fm` BRCA1 | Δ | indels | Δ |
  |---|---|---|---|---|---|---|---|---|
  | `qwen3-1.7b` (base) | 0.495 | | 0.489 | | 0.430 | | 0.460 | |
  | `-vep-sft-rlm` | **0.572** [0.523, 0.620] | **+0.078** [+0.012, +0.147] | **0.720** [0.644, 0.791] | **+0.231** [+0.115, +0.340] | 0.492 | +0.062 [+0.004, +0.124] | 0.469 | +0.009 |
  | `-vep-sft-coding` | 0.447 | −0.048 | 0.519 | +0.030 | **0.582** [0.528, 0.633] | **+0.152** [+0.084, +0.219] | **0.607** [0.549, 0.663] | **+0.148** [+0.075, +0.217] |
  | `-vep-sft-answer` | 0.304 | −0.190 | 0.236 | −0.253 | 0.050 | −0.380 | 0.144 | −0.316 |

  References: Qwen3-32B `rlm_vep_child` 0.617 / 0.791, `coding_repl_fm` 0.629 / 0.614; helper alone 0.688 / 0.876.

  Behaviour (per panel; in-format = helper calls with exactly two handles + the variant's own question):

  | Root, arm | Valid | Helper calls / variant | Helper calls in format | `evo2_score` calls / panel | Tokens / panel |
  |---|---|---|---|---|---|
  | base, `rlm_vep_child` | 0.73–0.78 | 0.67–0.74 | 47–48% | — | ~4k |
  | sft-rlm, `rlm_vep_child` | 0.90 | 0.96 | **85–92%** (32B teacher at eval: 69–75%) | — | ~11.6k |
  | sft-coding, `rlm_vep_child` | 0.69–0.75 | 1.07–1.12 | 50–55% | — | ~16–20k |
  | sft-answer, `rlm_vep_child` | 0.50–0.62 | 0.03–0.14 | 13–15% | — | <2k |
  | base, `coding_repl_fm` | 0.87–0.89 | — | — | 1–5 | ~7k |
  | sft-coding, `coding_repl_fm` | 0.89–0.91 | — | — | **28–30** | ~7–8.5k |
  | sft-rlm, `coding_repl_fm` | 0.74–0.86 | — | — | 18–21 | ~11–13k |
  | sft-answer, `coding_repl_fm` | 0.11–0.27 | — | — | 0 | <0.3k |

  - **SFT pushes the route it demonstrates, and the gain is harness-specific.** Trajectory SFT makes the 1.7B root do,
    per variant, what the teacher did: the RLM student calls the helper for ~every variant and almost always in the
    trained format (85–92%, above the 32B teacher's own 69–75%: the `child_format` export filter taught fidelity),
    the coding student calls `evo2_score` for every variant. Accuracy rises in the trained harness (+0.08 / +0.23 and
    +0.15 / +0.15) and not in the other one (the RLM student's per-variant habit carries over to the tool, 18–21
    calls, but gains little; the coding student gains nothing with the helper).
  - **Task-answer SFT backfires:** the answer-only student answers without working, stops using either route and
    falls below chance (−0.19 to −0.38), as on KEGG in Stage 3.
  - **Ceiling:** the RLM student closes most of the gap to the 32B teacher (0.572 vs 0.617; 0.720 vs 0.791) but stays
    0.12–0.16 below the helper's own single answers, the same conduit ceiling as track B.

- **Recursion study, track A results: single variants** (2026-11-26; `results/vep_sft_eval_single_{native,raw}_trials.parquet`,
  19,200 trials, 0 exceptions; 13 base trials timed out (runaway generations, counted invalid); report
  `results/report_vep_sft_single/`). Weighted 300-row harness subset per source, 2 seeds, wt and revert_ref.
  Balanced accuracy at wt; Δ = student − base, same arm (paired by row):

  | Root | `rlm_vep_child` BRCA1 | indels | Δ | wt − revert_ref | `coding_repl_fm` BRCA1 | indels | Δ | wt − revert_ref |
  |---|---|---|---|---|---|---|---|---|
  | base `qwen3-1.7b` | 0.677 | 0.839 | | +0.195 / +0.347 | 0.375 | 0.343 | | +0.012 / +0.009 |
  | `-vep-sft-rlm` | **0.717** | **0.883** | +0.040 [−0.035, +0.104] / **+0.044** [+0.017, +0.071] | +0.212 / +0.374 | 0.528 | 0.575 | +0.152 / +0.231 | +0.026 / +0.073 |
  | `-vep-sft-coding` | 0.595 | 0.603 | −0.081 / −0.236 | +0.092 / +0.099 | **0.664** | **0.766** | **+0.289** [+0.239, +0.357] / **+0.422** [+0.359, +0.481] | +0.169 / +0.268 |
  | `-vep-sft-answer` | 0.458 | 0.646 | −0.219 / −0.193 | −0.035 / +0.145 | 0.488 | 0.501 | +0.112 / +0.158 | −0.003 / +0.032 |
  | *Qwen3-32B (track B / Stage 5)* | *0.682* | *0.888* | | | *0.656* | *0.729* | | |

  Route use at wt (trials): base calls the helper with DNA in 95–96% (in format 93%) but `evo2_score` in only 7–8%;
  the RLM student calls the helper in 99.5% (in format ~100%); the coding student calls `evo2_score` in 100% and
  the helper in only 50–61% (in format 37–42%); the RLM student also calls the tool in 77–83% of coding trials.
  The answer-only student runs out of turns in 67% of coding trials and answers without either route.

- **Recursion study, track A readout** (`experiments/model_opt/vep-harness-sft/approach.yaml`):
  - **Does SFT push a small root to use the REPL / recursion more? Yes, for the route it demonstrates.** Trained on
    Qwen3-32B trajectories, `qwen3-1.7b` goes from 7–8% to 100% `evo2_score` use (coding SFT) and to helper calls on
    every variant in the trained format (RLM SFT: 85–92% of panel calls in format vs 47–48% for base and 69–75% for the
    32B teacher itself). Unlike Stage 3 (KEGG: 1–9% sub-calls after SFT), the teacher data here recursed on every item.
  - **Accuracy follows the route:** coding SFT +0.29 / +0.42 (single) and +0.15 / +0.15 (panels) in the tool harness,
    surpassing Qwen3-32B with the same tool on single variants (0.664 / 0.766 vs 0.656 / 0.729); RLM SFT +0.08 / +0.23
    on panels and +0.04 / +0.04 on single variants in the helper harness, matching the 32B on single variants
    (0.717 / 0.883 vs 0.682 / 0.888) and approaching it on panels (0.572 / 0.720 vs 0.617 / 0.791).
  - **Recursion needed little teaching on single variants:** with a strong helper and its exact call format in the
    prompt, base 1.7B already delegates 95% of the time (0.677 / 0.839, already at the helper's level). In Stage 5,
    with a same-model child and no format, it sub-called in ~1%. The setup, not SFT, made recursion happen there; SFT
    mattered on panels (many items, many turns).
  - **Transfer is asymmetric:** the RLM student also uses the tool in the coding harness (+0.15 / +0.23), but the coding
    student is worse than base with the helper (−0.08 / −0.24: it delegates in only half the trials, mostly off format).
  - **The variant is read** wherever a trained route is used (wt − revert_ref +0.17 to +0.37); base in the tool
    harness shows none (+0.01).
  - **Task-answer SFT backfires again** (as on KEGG): the student answers without working, ignores both routes and
    sits at or below chance.
  - **Ceiling unchanged:** no student or harness exceeds the helper's own single answers on panels (0.688 / 0.876);
    on single variants the RLM student is level with them. SFT teaches the root to use a better model, not to add to it.

- **Recursion study, track B results** (2026-11-24; Qwen3-32B root, helper `vep-dna-te-v2` seed 0; 3,012 trials, 0
  exceptions; `results/vep_harness_vep_child_qwen32b_trials.parquet`, `results/vep_panel_{routes,indel,indel_vep_child}_qwen32b_trials.parquet`;
  reports `results/report_vep_recursion_single/`, `results/report_vep_panel/`, `results/report_vep_helper_calls/`).
  - **Single variants** (weighted 300-row harness subset per source, 2 seeds; `coding_repl_fm` from Stage 5, same rows):

    | Source | `coding_repl_fm` (tool) | `rlm_vep_child` (helper) | helper − tool | helper alone, seed 0, same rows | `rlm_vep_child` − helper alone | wt − revert_ref |
    |---|---|---|---|---|---|---|
    | Indels | 0.729 | **0.888** [0.847, 0.924] | **+0.158** [+0.102, +0.214] | 0.866 | +0.022 [−0.001, +0.045] | +0.387 [+0.345, +0.426] |
    | BRCA1 | 0.656 | 0.682 [0.653, 0.705] | +0.026 [−0.083, +0.108] | 0.644 | +0.038 [−0.020, +0.087] | +0.181 [+0.150, +0.205] |

    The root calls the helper in 99.5% of `wt` trials (exactly once, 99–100% in the trained format) and in 64% of
    `revert_ref` trials (it sees ref = var and answers benign). Delegation is lossless here.
  - **Panels** (per-variant balanced accuracy; cluster bootstrap over panels):

    | Source | Arm | Accuracy | vs helper alone (seed 0) | vs `coding_repl_fm` | Helper calls / variant | Helper calls in format | Tool calls / panel |
    |---|---|---|---|---|---|---|---|
    | Indels (39 panels) | `coding_repl` | 0.350 | | | — | — | — |
    | Indels | `coding_repl_fm` | 0.614 [0.561, 0.668] | −0.262 | | — | — | 24.0 |
    | Indels | `rlm_vep_child` | **0.791** [0.753, 0.826] | −0.085 [−0.127, −0.048] | **+0.177** [+0.097, +0.251] | 1.00 | 74% | — |
    | Indels | `rlm_fm_vep_child` | 0.755 [0.706, 0.799] | −0.121 | +0.141 [+0.066, +0.211] | 0.59 | 75% | 10.6 |
    | BRCA1 (50 panels) | `rlm_vep_child` (Stage 6) | 0.617 | −0.071 | −0.012 | 0.96 | 69% (proxy) | — |
    | BRCA1 | `rlm_vep_child_b256` | 0.633 [0.604, 0.660] | −0.055 [−0.085, −0.028] | +0.004 | 0.95 | 74% | — |
    | BRCA1 | `rlm_vep_child_vote` | 0.630 [0.584, 0.672] | −0.058 [−0.102, −0.019] | +0.001 | 1.25 | 93% | — |
    | BRCA1 | `rlm_fm_vep_child` | 0.637 [0.591, 0.682] | −0.051 [−0.099, −0.005] | +0.008 | 0.53 | 73% | 14.2 |

    Helper alone: indels 0.876 (vote@10 0.900), BRCA1 0.688 (vote@10 0.756). Off-format helper calls are answered
    "pathogenic" 78–88% of the time against 35–59% in format; invalid panel answers cost 0–6% of variants.
  - **Readout** (`experiments/harness_opt/recursion-need/approach.yaml`):
    - **H1, a stronger sub-model: supported.** Where the helper beats what the root does with the Evo2 tool (indels),
      delegating wins: +0.16 on single variants, +0.18 on panels. On BRCA1, where the two are close, it is level.
    - **But delegation is a conduit, not a gain:** at best it reproduces the helper's own single-call accuracy (single
      variants), and over a panel the root's prompt paraphrasing (25–30% of calls) and invalid answers cost 0.05–0.09.
    - **H2, repeated sub-calls: not supported.** With 256 calls available the root still asks once per variant (0.95);
      told that replies are sampled, 1.25 per variant. No accuracy gain (+0.01–0.02, n.s.); the host bound puts voting
      at only +0.02 anyway. The hint did raise in-format calls to 93%.
    - **H3, two routes: not supported.** Given the tool and the helper, the root splits the variants between them
      (BRCA1: 14 tool + 13 helper calls per panel; only 60% of trials use the helper at all) instead of combining
      them per variant: BRCA1 +0.020 n.s. over helper-only, indels −0.036 n.s.
    - **Net:** on this data sub-calling pays only as access to a better model than the root can otherwise use, and only
      up to that model's own accuracy. Nothing here needs recursion as such; a typed helper tool (e.g.
      `ask_helper(variant_id)` sending the trained format) would likely remove the paraphrase loss (not run).

## Running now (2026-11-26, 01:10)

- Nothing. Recursion study complete: track B (3,012 trials) and track A (teachers 4,804; students 20,624) collected
  and recorded above. Reports: `results/report_vep_recursion_single/`, `results/report_vep_panel/`,
  `results/report_vep_helper_calls/`, `results/report_vep_recursion_bounds/`, `results/report_vep_sft_panels/`,
  `results/report_vep_sft_single/`, `results/report_vep_sft_helper_calls/`.
- Not run: a `direct_fm` control; a typed helper tool (`ask_helper(variant_id)`) that would test whether the panel
  paraphrase loss disappears when the call format is fixed; a literature / evidence-bundle task family where
  sub-calls read documents (discussed 2026-11-25, not designed).

## Known limitations

- **Sandbox network.** Sandboxes share the host network, because Harbor's singularity backend requires it.
  - A dead proxy blocks ordinary HTTP clients.
  - Code that deliberately opens raw sockets can still reach the internet. `leak_scan.py` flags this, and the audit reports it.
  - Other sandboxes' exec servers are also reachable over that network. This is mitigated by host-side re-scoring and the vLLM API key, but not eliminated.
- **Harness prompts are out of distribution for BioReason**, which was trained only on `[ref][var][question]`. The `direct_harness` control measures how much this matters.
- **No generalization track yet.** It is deferred until the checkpoint's training provenance has been audited. The manifest already reserves the fields for grouping by biological identity.
- **Evo2 settings.** Evo2 runs with Transformer Engine blocked, because that is how BioReason's projection was trained. Do not "fix" this by enabling FP8.
- **BioReason's DNA projection is effectively at its random initialisation** (verified 2026-11-22). The weights of `ckpts/bioreason-1.7b/dna_projection.pt` follow PyTorch's default U(±1/√1920): std 0.01318, equal to theory, and kurtosis 1.80 (uniform). Only 0.6% of weights exceed the init bound, and by at most 0.001. The SFT derivatives carry the same file.
  - The upstream trainer marks the projection trainable (`third_party/bio-posttrain/BioReason/train_dna_qwen.py:197-199`), but training barely moved it.
  - So the checkpoint reads Evo2 through a random full-rank map (condition number about 60, output norm close to the text embeddings'). Every learned DNA behaviour lives in the LoRA weights.
  - Probe results "after the projection" therefore show that the information survives a random linear map. They say nothing about what the projection learned.
