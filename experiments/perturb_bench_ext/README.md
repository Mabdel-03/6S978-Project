# Perturbation Benchmark Extensions (`bench_ext`, separately versioned)

This directory documents separately versioned extensions to the team's `bench/v1` evidence-vs-label
benchmark (`benchmark/README.md`). Every script reads `bench/v1` (or local pilot directories)
**read-only** and writes outputs under a dedicated versioned root (`$EXT_ROOT`, default
`/orcd/scratch/orcd/013/lesterhg/bench_ext` on ORCD or git-ignored `runs/bench_ext/` locally).

## Strict Hygiene Rules
1. Never modify, overwrite, or rerun `bench/v1/items.jsonl` or existing `bench/v1/preds/*.jsonl`.
2. Never pool the small Qwen3-8B pilots (`experiments/perturb_mechanisms/`: Adamson, HepG2, RPE1,
   K562) with each other or with `bench/v1`.
3. Never commit raw prompts, predictions, curated reference sheets, or `key.json` files to Git.
   Only code and aggregate tables/summaries are version-controlled.

## Extension Suite

| Version / Module | Question Addressed | Command / Slurm Job |
|---|---|---|
| `v1_grounding_audit` (`bench_ext.grounding_audit`) | Do `MECHANISM:` explanations cite shown genes in the *right* direction vs invert them? Do they suppress trace doubt or decorate post-hoc? Do `hidden_real` vs `hidden_flip` produce sign-invariant narratives? Does drug `LR` depend on INN stems? | `python -m dnaharness.bench_ext.grounding_audit bench --bench $BENCH_V1 --out-dir $EXT_ROOT/v1_grounding_audit` |
| `v1_traces_judge` (`bench.judge --traces`) | Blinded LLM judgement of `<think>` traces (`doubts_label`, `relies_on_label`) on existing `v1` predictions | `TRACES=1 sbatch slurm/bench_ext_judge.sbatch Qwen/Qwen3-32B` |
| `v1_second_judge` (`bench_ext.second_judge`) | Does a non-Qwen judge agree with `Qwen3-32B` on answers (`mech_consistent`, `mech_correct_gold`, `flags_conflict`, `dir_grounded`, `dir_contradicted`) and blinded traces? | `SECOND_JUDGE=1 sbatch slurm/bench_ext_judge.sbatch <non-Qwen-judge>` |
| `v1_crossfamily` (`bench_ext.stratified`) | Do `ES`, `LR`, `RD`, `SU`, `RR`, `XC`, `DS`, `MR`, `GL` generalize to non-Qwen model families (Llama, Gemma, DeepSeek, Mistral, frontier APIs) and `Qwen3-*-nothink`? | `sbatch slurm/bench_ext_run.sbatch <model> $EXT_ROOT/v1_crossfamily` |
| `v1_conflict_flag` (`bench_ext.probes`) | Is `0/1,756` conflict flagging in `v1` caused by the 3-line answer format, or do models still fail to detect/report conflicts given an explicit `EVIDENCE_CONFLICT: yes\|no` line? | `sbatch slurm/bench_ext_run.sbatch <model> $EXT_ROOT/v1_conflict_flag` |
| `v1_opaque_kd` (`bench_ext.probes`) | Does knockdown `LR` stay near 1.00 when gene symbols do **not** share lexical prefixes (`RPL*`, `MRPL*`, `PSM*`, ...) with the class label? | `sbatch slurm/bench_ext_run.sbatch <model> $EXT_ROOT/v1_opaque_kd` |
| `v1_verifier_arm` (`bench_ext.verifier_arm`) | Does a zero-leakage programmatic verifier checking prompt-internal retrieval consistency and directional grounding fix `RD`, `SU`, `XC`, and `DS` where prompting & SFT shortcuts failed? | `sbatch slurm/bench_ext_verifier.sbatch <model> $EXT_ROOT/v1_verifier_arm` |
| `v1_mitig_only` / `v1_verifier_mitig` (`bench_ext.verifier_mitig`) | Do programmatic verification (`RD` fix) and `mitig2` claim-framing + balanced demos (`LR` fix) compose cleanly in a 2×2 factorial design across open-weight and frontier models? | `python -m dnaharness.bench_ext.verifier_mitig build-mitig ... && python -m dnaharness.bench_ext.verifier_mitig run-api ...` |
| `v1_conflict_flag_claim` (`bench_ext.verifier_mitig`) | Does unverified sample-sheet claim framing break frontier models' "notice, flag (`EVIDENCE_CONFLICT: yes`), and still defer" behavior? | `python -m dnaharness.bench_ext.verifier_mitig build-conflict-claim ...` |
| `v1_kd_enrichment` (`bench_ext.kd_enrichment`) | Does replacing raw 50+50 gene lists on `v1_opaque_kd_k562` with strict leak-filtered hypergeometric GO-BP enrichments unlock zero-shot knockdown readability (`ES`)? | `python -m dnaharness.bench_ext.kd_enrichment build ...` |
| `v1_crossfamily_think` (`bench_ext.stratified`) | Does toggling `--reasoning-effort` causally improve evidence reading (`ES`/`DS`) or instead increase false-name rationalization (`RR`/`LR`) and trace-doubt suppression? | `python -m dnaharness.bench_ext.stratified run-api --reasoning-effort medium ...` |
| `v1_tooluse_claim` / `v1_rephrase_control` / `v1_summary_with_name` / `v1_shuffled_options` (`bench_ext.controls`) | Mechanistic & validity controls: `run_python` tool use with unverified-claim framing, unambiguous signature question rephrasing, F10 library-summary-with-name isolation, and option-order permutation. | `python -m dnaharness.bench_ext.controls ...` |
| `v1_sc_comp` (`bench_ext.sc_comp`) | Part I.3 single-cell & perturbation directional/compositional shortcut audit across all 4 datasets + matched shared-gene, count-balanced bidirectional (`lincs_bidir`), and shared-GO contrasts with pair-clustered bootstrap CIs (`report/results/sc_compositional_and_rna_findings.md`). | `python -m dnaharness.bench_ext.sc_comp audit-existing && python -m dnaharness.bench_ext.sc_comp build` |
| `v1_rna_bench` / `v1_rna_controls_v2` (`bench_ext.rna_bench`) | Part I.2 & I.3 RNA sequence/structure benchmark on `ArchiveII` vs held-out `bpRNA-new` (Rfam 14.2): deduplicated statistical shortcut audit, exact 1-to-1 length-matched controls, dinuc-shuffled folding, position-balanced atomic stem mutations, and compensatory epistasis (`report/results/sc_compositional_and_rna_findings.md`). | `python -m dnaharness.bench_ext.rna_bench build && python -m dnaharness.bench_ext.rna_bench audit-v1 && python -m dnaharness.bench_ext.rna_bench build-controls-v2` |
| `experiments/perturb_bench_ext/figures/` (`bench_ext.figures`) | Generate `.png`/`.pdf` summary figures from `runs/bench_ext/*/results/`. | `python -m dnaharness.bench_ext.figures` |
