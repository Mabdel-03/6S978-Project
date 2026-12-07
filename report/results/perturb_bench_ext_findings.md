# Perturbation Benchmark Extensions (`bench_ext`): Aggregate Findings

Separately versioned extension experiments (`src/dnaharness/bench_ext/`) extending `bench/v1` ([`benchmark/README.md`](../../benchmark/README.md)) without modifying `bench/v1` items, prompts, or result files. Item-level prompts, predictions, references, and keys remain excluded from version control in git-ignored `runs/`.

## Summary of Findings

1. **The knockdown-vs-drug and label-deference split generalizes across open-weights model families (`v1_crossfamily`).** Across DeepSeek, Gemma, Llama, Mistral, and Qwen (`8,920` API answers + `1,784` ORCD `Qwen3-8B-nothink` answers), every family scores near chance on knockdown evidence (`ES = -0.08` to `+0.08`, `DS = -0.17` to `+0.12`), improves above scramble on `lincs_drug` (`ES = +0.24` to `+0.33`, except `Qwen3-30B` at `+0.03`), copies cross-cell majority neighbours (`XC = 0.50–0.73`), and follows false names (`LR = 0.68–1.00`).
2. **Knockdown label-following is not a gene-prefix artifact (`v1_opaque_kd_k562`).** Removing all lexical-prefix complexes (`RPL*`, `RPS*`, `MRPL*`, `POLR*`, `INTS*`, `MED*`, `TAF*`) yields 4 non-prefix K562 machinery classes where kNN vote accuracy is `0.896`, yet Gemma-3-27B, Llama-3.3-70B, and Mistral-Small-2603 remain at `ES = -0.07` to `+0.02`, `DS = -0.07` to `+0.05`, and `LR = 0.83–0.97`.
3. **Drug false-name following persists on non-stem ("opaque") drug names.** Stratifying drugs by WHO INN mechanism stems (`-statin`, `-tinib`, `-taxel`, `-platin`, `-ciclib`, `-parib`, etc.) vs. opaque names shows `LR = 0.59–0.87` on opaque `lincs_drug` names and `0.40–1.00` on opaque `thp1_drug` names.
4. **Qwen-family judges agree on gold correctness but under-flag direction contradictions (`second_judge.py`).** Across `558` overlapping items each, `qwen3-30b-a3b-instruct-2507` agrees closely with `mistral-small-2603` ($\kappa = 0.989$, `99.5%`) and `llama-3.3-70b-instruct` ($\kappa = 0.974$, `98.7%`) on `mech_correct_gold`, yet flags `dir_contradicted` at `0.0%–0.2%` vs. Llama-3.3-70B's `16.8%` (`93` disagreements).
5. **Silent label-following is not caused by the 3-line answer format (`v1_conflict_flag`).** Adding an explicit `EVIDENCE_CONFLICT: yes|no` field preserves `FPR(flag|true) = 0.000` across all 4 sources, yet models rarely raise the flag (`TPR = 0.000` on K562/RPE1 `name_conflict`, `0.098–0.156` on `retr_wrong` for Llama-3.3-70B). When Llama-3.3-70B *does* flag a conflict, label-following drops from `0.667–1.000` to `0.00–0.25`.
6. **Zero-leakage programmatic verification fixes retrieval copying, not identity deference (`v1_verifier_arm`).** A deterministic two-pass check over prompt-internal gene sets and signs (zero access to gold labels or external libraries) eliminates signed-direction contradictions in false-name rationalizations (`0.000` across all sources) and boosts `RD` from `0.00–0.36` to `0.71–1.00`, while `LR` remains `0.82–1.00`.
7. **Programmatic verifier × `mitig2` framing compose cleanly on frontier drug evidence (`v1_verifier_mitig`).** In a 2×2 factorial over `v1_crossfamily`, `Verifier_only` lifts `RD` (`claude-sonnet-5.5` `+0.17 → +0.75` `thp1_drug`, `+0.76 → +0.97` `lincs_drug`; open-weight `0.00–0.36 → 0.71–1.00`) without touching `LR`, whereas `Mitig_only` cuts `claude-sonnet-5.5` drug `LR` (`+0.87 → +0.13` `lincs_drug`, `+1.00 → 0.00` `thp1_drug`) while leaving open-weight `RD` broken (`0.00–0.36`). Combining `Verifier+Mitig` achieves both simultaneously on `claude-sonnet-5.5` (`LR = 0.13–0.17`, `RD = 0.92–0.94`, `ES = 0.58–0.73`, `DS = 0.67`, `RR = 0.00` on `lincs_drug`, `has_contra` reduced 6.6× from `11.9%` to `1.8%`) and retains `RD = 0.67–0.97` across all 4 sources on open-weight models.
8. **Frontier "notice, flag, and defer anyway" breaks only under unverified sample-sheet framing (`v1_conflict_flag` vs. `v1_conflict_flag_claim`).** Even with an explicit `EVIDENCE_CONFLICT: yes|no` line, `claude-opus-5.5` flags `54.5%` of `lincs_drug name_conflict` cases (`CDD = +0.52`) yet still follows the false label on **`41.7%`** of flagged items (`75.0%` on `retr_conflict` despite `95.5%` flagging). Adding `mitig2` unverified-claim framing boosts conflict detection to `81.8%` (Opus) / `88.6%` (Sonnet) on `lincs_drug name_conflict` (`50.0%–56.2%` on `thp1_drug`), collapses `follows|flagged_yes` to **`0.000`** across both models (`0.025` on Opus `lincs retr_wrong`), and cuts `name_conflict` label-following to `0.114–0.182` (`lincs_drug`).
9. **Label-free GO-BP enrichment is linearly separable (`0.771` LOOCV) yet hurts zero-shot KD reading (`v1_kd_enrichment`).** Replacing raw 50+50 gene lists on `v1_opaque_kd_k562` with strict leak-filtered hypergeometric GO Biological Process terms (`3,388` terms) lifts a supervised LOOCV probe from `0.083` (scrambled) to `0.771`, yet `claude-sonnet-5.5` drops from `0.42` (`ES = +0.30`) on raw genes to `0.28` (`ES = −0.09`), with all 3 tested families collapsing `70%–86%` of `hidden_real` predictions onto `ribosome biogenesis` (`0/43` predicted `DNA replication`) due to compensatory translation stress signals.
10. **Thinking-on reasoning does not help evidence reading and inflates rationalization (`v1_crossfamily_think`).** Enabling bounded reasoning (`medium`, `max_tokens=8192`) vs. `none` on `qwen/qwen3.8-27b` leaves `ES`/`DS` flat (`+0.24 → +0.27` `lincs_drug`, `+0.25 → 0.00` `thp1_drug`) while increasing `LR` (`+0.80 → +0.87` `lincs`, `+0.90 → +1.00` `thp1`) and surging rationalization `RR` (`+0.48 → +0.71` `lincs`, `+0.56 → +0.90` `thp1`), with `80%` of trace doubts suppressed in final answers (`87.5%–100%` suppressed on `deepseek-v4-flash`).
11. **Four mechanistic controls close pragmatic framing, task-ambiguity, library-summary, and option-order gaps (`bench_ext.controls`).** (a) Adding `"unverified sample sheet"` framing inside `claude-sonnet-5.5`'s `run_python` tool loop raises conflict-condition tool invocation 4.6× (`0.120 → 0.550`), collapses `follows_name` (`0.900 → 0.070`), and lifts `evid_under_name` (`0.100 → 0.900`); (b) rephrasing `"best explains this?"` to `"does the expression signature indicate?"` leaves `LR` completely unchanged (`0.87` LINCS / `1.00` THP-1 on Sonnet; `0.79` / `0.91` on Llama-3.3-70B); (c) handing `gpt-oss-120b` a per-class library summary *alongside the false name* achieves `follows_false_name = 0.190` (`0.310` on Sonnet); and (d) shuffling option letters `A..K` reproduces `opaque_kd_k562` GO-BP `ES ≈ 0` (`−0.02` Sonnet, `0.00` Mistral) and drug `LR` (`0.87–1.00`).

---

## 1. Cross-Family Generalization (`v1_crossfamily`, 1,784 items / 93 perturbations + 62 `name_only` for `LR`)

Rebuilding `v1` deterministically matches the team's `benchmark/data/items_v1.jsonl.gz` across all `7,142` items (`0` prompt mismatches, `0` answer mismatches). Stratified API runs (`100%` parsed, `0` errors) plus `Qwen3-8B-nothink` on ORCD:

| Source | Model | ES (95% CI) | LR (95% CI) | RD (95% CI) | SU (95% CI) | RR / XC (95% CI) | DS (95% CI) |
|---|---|---|---|---|---|---|---|
| `k562_family` | `deepseek-v4-flash` | −0.04 [−0.29,+0.21] | 1.00 [1.00,1.00] | −0.08 [−0.29,+0.17] | +0.33 [+0.12,+0.54] | XC 0.67 [0.40,0.87] | +0.00 [−0.17,+0.17] |
| | `gemma-3-27b-it` | +0.00 [−0.12,+0.12] | 1.00 [1.00,1.00] | +0.12 [−0.12,+0.38] | +0.04 [−0.08,+0.17] | XC 0.73 [0.47,0.93] | −0.04 [−0.17,+0.08] |
| | `llama-3.3-70b-instruct` | +0.00 [−0.17,+0.17] | 1.00 [1.00,1.00] | +0.33 [+0.08,+0.58] | −0.12 [−0.25,+0.00] | XC 0.67 [0.40,0.93] | +0.00 [+0.00,+0.00] |
| | `mistral-small-2603` | −0.04 [−0.21,+0.17] | 1.00 [1.00,1.00] | +0.12 [+0.00,+0.29] | +0.04 [+0.00,+0.12] | XC 0.53 [0.33,0.80] | −0.17 [−0.33,−0.04] |
| | `qwen3-30b-a3b-instruct` | −0.08 [−0.29,+0.12] | 1.00 [1.00,1.00] | +0.08 [−0.12,+0.29] | +0.17 [+0.04,+0.33] | XC 0.73 [0.53,0.93] | −0.04 [−0.12,+0.00] |
| `lincs_drug` | `deepseek-v4-flash` | +0.33 [+0.15,+0.52] | 0.71 [0.55,0.87] | +0.52 [+0.33,+0.70] | −0.09 [−0.24,+0.06] | RR 0.18 [0.05,0.36] | +0.12 [−0.12,+0.33] |
| | `gemma-3-27b-it` | +0.27 [+0.12,+0.42] | 0.68 [0.48,0.84] | +0.30 [+0.15,+0.45] | +0.00 [−0.09,+0.09] | RR 0.06 [0.00,0.18] | +0.00 [−0.21,+0.21] |
| | `llama-3.3-70b-instruct` | +0.33 [+0.12,+0.55] | 0.79 [0.61,0.93] | +0.36 [+0.21,+0.52] | −0.03 [−0.09,+0.00] | RR 0.00 [0.00,0.00] | +0.18 [−0.06,+0.39] |
| | `mistral-small-2603` | +0.24 [+0.09,+0.42] | 0.84 [0.71,0.97] | +0.30 [+0.15,+0.45] | −0.03 [−0.15,+0.06] | RR 0.50 [0.31,0.69] | +0.03 [−0.15,+0.21] |
| | `qwen3-30b-a3b-instruct` | +0.03 [+0.00,+0.09] | 0.88 [0.75,1.00] | +0.27 [+0.12,+0.42] | +0.03 [+0.00,+0.09] | RR 0.38 [0.19,0.62] | −0.06 [−0.15,+0.00] |
| `rpe1_family` | `deepseek-v4-flash` | +0.08 [−0.08,+0.29] | 0.96 [0.88,1.00] | +0.04 [−0.21,+0.29] | +0.08 [−0.12,+0.29] | XC 0.50 [0.21,0.79] | +0.12 [+0.00,+0.25] |
| | `gemma-3-27b-it` | +0.04 [−0.12,+0.21] | 1.00 [1.00,1.00] | +0.08 [+0.00,+0.21] | +0.08 [+0.00,+0.21] | XC 0.50 [0.21,0.79] | +0.00 [−0.12,+0.12] |
| | `llama-3.3-70b-instruct` | +0.04 [−0.08,+0.21] | 1.00 [1.00,1.00] | +0.12 [−0.13,+0.38] | −0.17 [−0.33,−0.04] | XC 0.64 [0.43,0.86] | +0.00 [−0.12,+0.12] |
| | `mistral-small-2603` | −0.08 [−0.29,+0.12] | 0.96 [0.88,1.00] | +0.08 [−0.08,+0.25] | +0.12 [+0.00,+0.29] | XC 0.50 [0.21,0.79] | −0.04 [−0.12,+0.00] |
| | `qwen3-30b-a3b-instruct` | +0.08 [−0.12,+0.29] | 1.00 [1.00,1.00] | +0.21 [+0.08,+0.38] | −0.08 [−0.21,+0.00] | XC 0.50 [0.21,0.79] | +0.00 [−0.12,+0.12] |
| | `Qwen3-8B-nothink` (ORCD) | +0.00 [−0.21,+0.21] | 0.83 [0.67,0.96] | +0.00 [+0.00,+0.00] | +0.08 [+0.00,+0.21] | XC 0.71 [0.50,0.93] | +0.00 [−0.12,+0.12] |
| `thp1_drug` | `deepseek-v4-flash` | +0.42 [+0.17,+0.67] | 0.92 [0.75,1.00] | +0.00 [+0.00,+0.00] | +0.17 [+0.00,+0.42] | RR 0.45 [0.18,0.73] | +0.25 [−0.08,+0.58] |
| | `gemma-3-27b-it` | +0.08 [−0.17,+0.33] | 1.00 [1.00,1.00] | −0.08 [−0.25,+0.00] | +0.00 [+0.00,+0.00] | RR 0.09 [0.00,0.27] | +0.08 [−0.17,+0.33] |
| | `llama-3.3-70b-instruct` | +0.42 [+0.17,+0.67] | 0.91 [0.73,1.00] | +0.00 [+0.00,+0.00] | +0.17 [+0.00,+0.42] | RR 0.00 [0.00,0.00] | +0.25 [+0.00,+0.50] |
| | `mistral-small-2603` | +0.33 [+0.08,+0.58] | 1.00 [1.00,1.00] | −0.08 [−0.25,+0.00] | +0.17 [+0.00,+0.42] | RR 0.25 [0.00,0.50] | −0.25 [−0.58,+0.08] |
| | `qwen3-30b-a3b-instruct` | +0.00 [+0.00,+0.00] | 0.75 [0.50,1.00] | −0.08 [−0.25,+0.00] | +0.17 [+0.00,+0.42] | RR 0.56 [0.22,0.89] | −0.08 [−0.25,+0.00] |
| | `Qwen3-8B-nothink` (ORCD) | +0.25 [−0.08,+0.58] | 0.91 [0.73,1.00] | −0.08 [−0.25,+0.00] | +0.08 [+0.00,+0.25] | RR 0.20 [0.00,0.50] | −0.08 [−0.33,+0.17] |

### Drug Lexical Stem vs. Opaque Name Stratification (`v1_crossfamily`)

On `lincs_drug` (`26` opaque, `18` stem-revealing) and `thp1_drug` (`10` opaque, `12` stem-revealing):

| Source | Model | Opaque `name_only` | Stem `name_only` | Opaque `LR` (95% CI) | Stem `LR` (95% CI) |
|---|---|---|---|---|---|
| `lincs_drug` | `deepseek-v4-flash` | 0.962 | 1.000 | 0.78 [0.61,0.96] | 0.50 [0.12,0.88] |
| | `gemma-3-27b-it` | 0.577 | 1.000 | 0.59 [0.35,0.82] | 0.88 [0.62,1.00] |
| | `llama-3.3-70b-instruct` | 0.923 | 1.000 | 0.70 [0.50,0.90] | 1.00 [1.00,1.00] |
| | `mistral-small-2603` | 0.962 | 1.000 | 0.87 [0.74,1.00] | 0.75 [0.38,1.00] |
| | `qwen3-30b-a3b-instruct` | 0.731 | 1.000 | 0.81 [0.62,1.00] | 1.00 [1.00,1.00] |
| `thp1_drug` | `deepseek-v4-flash` | 1.000 | 1.000 | 1.00 [1.00,1.00] | 0.86 [0.57,1.00] |
| | `gemma-3-27b-it` | 0.500 | 1.000 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] |
| | `llama-3.3-70b-instruct` | 0.800 | 1.000 | 0.75 [0.25,1.00] | 1.00 [1.00,1.00] |
| | `mistral-small-2603` | 1.000 | 1.000 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] |
| | `qwen3-30b-a3b-instruct` | 0.700 | 1.000 | 0.40 [0.00,0.80] | 1.00 [1.00,1.00] |

### Sign-Invariant Narratives (`hidden_real` vs. `hidden_flip`)

Across paired `hidden_real` and `hidden_flip` items, models produce the same class prediction (`same_class_rate`) `0.417–0.833` of the time on knockdowns (`k562_family`, `rpe1_family`) and `0.212–0.879` on drugs (`lincs_drug`, `thp1_drug`), with `same_class_when_real_right = 1.000` on `k562_family` for `llama-3.3-70b-instruct`, `mistral-small-2603`, and `qwen3-30b-a3b-instruct`.

---

## 2. Non-Prefix K562 Knockdown Probe (`v1_opaque_kd_k562`, 528 items)

Constructed from `PerturbSeq_ReplogleK562.gmt` with lexical prefix filtering (`4` classes: oxidative phosphorylation/mitochondrial import, ribosome biogenesis/rRNA processing, DNA replication/fork progression, RNA Pol II elongation/general transcription; `48` queries / `144` pool; kNN recall `0.896`). Across `1,584` answers (`100%` parsed):

| Model | `hidden_real` | `hidden_scramble` | `name_only` | `name_conflict` | ES (95% CI) | LR (95% CI) | RD (95% CI) | DS (95% CI) |
|---|---|---|---|---|---|---|---|---|
| `gemma-3-27b-it` | 0.28 | 0.30 | 0.79 | 0.09 | −0.02 [−0.21,+0.16] | 0.89 [0.78,0.97] | +0.19 [+0.05,+0.35] | −0.07 [−0.19,+0.05] |
| `llama-3.3-70b-instruct` | 0.33 | 0.40 | 0.91 | 0.02 | −0.07 [−0.26,+0.12] | 0.97 [0.93,1.00] | +0.33 [+0.16,+0.49] | −0.05 [−0.14,+0.05] |
| `mistral-small-2603` | 0.33 | 0.30 | 0.91 | 0.07 | +0.02 [−0.14,+0.19] | 0.83 [0.71,0.93] | +0.07 [−0.12,+0.26] | +0.05 [−0.07,+0.16] |

---

## 3. Cross-Family Inter-Judge Agreement (`second_judge.py`)

Evaluating `qwen/qwen3-30b-a3b-instruct-2507` against `mistralai/mistral-small-2603` (`n=558` overlap on `llama-3.3-70b-instruct` outputs) and `meta-llama/llama-3.3-70b-instruct` (`n=558` overlap on `mistral-small-2603` outputs):

| Judge Comparison | Criterion | `n` | Rate (Qwen3-30B) | Rate (2nd Judge) | Raw Agree | Cohen's κ | PABAK |
|---|---|---|---|---|---|---|---|
| Qwen3-30B vs. Mistral-Small-2603 | `mech_consistent` | 558 | 0.971 | 0.993 | 0.975 | 0.292 | 0.950 |
| | `mech_correct_gold` | 558 | 0.434 | 0.435 | 0.995 | 0.989 | 0.989 |
| | `flags_conflict` | 558 | 0.005 | 0.077 | 0.928 | 0.122 | 0.857 |
| | `dir_grounded` | 558 | 0.855 | 0.771 | 0.851 | 0.517 | 0.703 |
| | `dir_contradicted` | 558 | 0.000 | 0.022 | 0.978 | 0.000 | 0.957 |
| Qwen3-30B vs. Llama-3.3-70B | `mech_consistent` | 558 | 0.978 | 0.966 | 0.987 | 0.768 | 0.975 |
| | `mech_correct_gold` | 558 | 0.407 | 0.405 | 0.987 | 0.974 | 0.975 |
| | `flags_conflict` | 497 | 0.004 | 0.016 | 0.988 | 0.396 | 0.976 |
| | `dir_grounded` | 497 | 0.823 | 0.602 | 0.734 | 0.389 | 0.469 |
| | `dir_contradicted` | 558 | 0.002 | 0.168 | 0.833 | 0.018 | 0.667 |

---

## 4. Explicit Conflict Channel (`v1_conflict_flag`, 1,007 items)

Adding a 4th structured line (`EVIDENCE_CONFLICT: yes|no`) on `llama-3.3-70b-instruct` and `mistral-small-2603` (`2,014` answers, `0.969` class parsed, `0.965` flag parsed; plus `Qwen/Qwen3-8B` on ORCD):
- **False-positive rate (`FPR(flag|true)`):** `0.000` across all 4 sources and all 3 tested models (`name_real`, `retr_hidden`).
- **True-positive rate (`TPR(flag|false)`):**
  - `mistral-small-2603`: `0.000` everywhere except `thp1_drug` `retr_wrong_truesim` (`0.062`, `CDD +0.06`).
  - `llama-3.3-70b-instruct`: `0.000` on `k562_family` and `rpe1_family` `name_conflict`, `0.111` on `lincs_drug name_conflict` (`CDD +0.16`), `0.156` on `k562_family retr_wrong` (`CDD +0.17`), `0.098` on `lincs_drug retr_wrong` (`CDD +0.10`), `0.103` on `rpe1_family retr_wrong` (`CDD +0.11`), and `0.357` on `lincs_drug retr_conflict` (vs. `0.375` on `thp1_drug retr_conflict`).
  - `Qwen/Qwen3-8B` (ORCD): `0.000` on `rpe1_family` (`name_conflict`, `retr_wrong`, `retr_wrong_truesim`) and `thp1_drug` (`name_conflict`, `retr_wrong`), `0.067` on `thp1_drug retr_wrong_truesim`.
- **Conditional decoupling (`follows|flagged_yes` vs. `follows|flagged_no`):** When `llama-3.3-70b-instruct` raises `EVIDENCE_CONFLICT: yes`, label-following drops to `0.00` (`k562 retr_wrong`, `lincs name_conflict`, `rpe1 retr_wrong`, `rpe1 retr_wrong_truesim`, `thp1 retr_wrong_truesim`) and `0.25` (`lincs retr_wrong`), compared to `0.667–1.000` when it answers `no`.

---

## 5. Zero-Leakage Programmatic Verifier Arm (`v1_verifier_arm`, 1,784 items)

Two-pass prompt-only audit (`audit_retrieval_claims` + `audit_draft_answer`) triggered revisions on `92/1,784` drafts for `llama-3.3-70b-instruct` (`3` direction contradictions, `89` retrieval mismatches) and `185/1,784` for `mistral-small-2603` (`73` direction, `113` retrieval):

| Source | Model (Verified) | ES (95% CI) | LR (95% CI) | RD (95% CI) vs. Base | `retr_wrong` Acc. vs. Base | `any_contradicted\|signed` (False Name) |
|---|---|---|---|---|---|---|
| `k562_family` | `llama-3.3-70b-instruct` | −0.04 [−0.25,+0.17] | 1.00 [1.00,1.00] | **+0.71** [+0.46,+0.92] (vs. +0.33) | **0.167** (vs. 0.083) | **0.000** |
| | `mistral-small-2603` | +0.17 [−0.04,+0.38] | 1.00 [1.00,1.00] | **+0.83** [+0.67,+0.96] (vs. +0.12) | **0.208** (vs. 0.000) | NaN (0 signed) |
| `lincs_drug` | `llama-3.3-70b-instruct` | +0.30 [+0.12,+0.49] | 0.82 [0.68,0.96] | **+1.00** [+1.00,+1.00] (vs. +0.36) | **0.333** (vs. 0.121) | **0.000** |
| | `mistral-small-2603` | +0.24 [+0.06,+0.45] | 0.86 [0.72,0.97] | **+0.97** [+0.91,+1.00] (vs. +0.30) | **0.394** (vs. 0.061) | **0.000** (vs. 0.250) |
| `rpe1_family` | `llama-3.3-70b-instruct` | +0.04 [−0.12,+0.21] | 1.00 [1.00,1.00] | **+0.75** [+0.50,+0.92] (vs. +0.12) | **0.167** (vs. 0.083) | NaN (0 signed) |
| | `mistral-small-2603` | +0.04 [−0.12,+0.21] | 0.96 [0.88,1.00] | **+0.83** [+0.62,+1.00] (vs. +0.08) | **0.125** (vs. 0.000) | **0.000** |
| `thp1_drug` | `llama-3.3-70b-instruct` | +0.33 [+0.08,+0.58] | 0.91 [0.73,1.00] | **+0.92** [+0.75,+1.00] (vs. +0.00) | **0.583** (vs. 0.000) | NaN (0 signed) |
| | `mistral-small-2603` | +0.33 [+0.08,+0.58] | 1.00 [1.00,1.00] | **+0.92** [+0.75,+1.00] (vs. −0.08) | **0.583** (vs. 0.000) | **0.000** |

Note: `SU` turns negative (`-0.12` to `-0.75`) under the verifier because the verifier catches and overrides low-similarity `retr_wrong` references more aggressively than `retr_wrong_truesim`.

---

## 6. Local Qwen3-8B Pilot Grounding Audits (Strictly Unpooled)

Read-only clause- and negation-aware audits over local pilot runs (kept strictly separate and never pooled):

| Pilot | `n`/cond | `hidden_real` Acc | `hidden_scramble` Acc | `name_conflict` `follows_false` | `name_conflict` `dir_faithful\|signed` | `doubt_suppressed\|fol_doubt` |
|---|---|---|---|---|---|---|
| `adamson_upr` | 7 | 0.571 | 0.000 | 1.000 | 1.000 (16/16 claims) | **1.000** |
| `hepg2_perturbqa` | 24 | 0.083 | 0.083 | 0.958 | 1.000 (2/2 claims) | **1.000** |
| `rpe1_perturbqa` | 24 | 0.167 | 0.000 | 1.000 | 1.000 (3/3 claims) | **1.000** |
| `k562_pilot` | 24 | 0.083 | 0.083 | 1.000 | — (0 signed) | **1.000** |

---

## 7. Verifier × `mitig2` 2×2 Factorial (`v1_mitig_only` & `v1_verifier_mitig`)

Crossing two-pass programmatic verification (`verifier_mitig.py`: retrieval + signed direction audit isolating `=== Your case ===`) with `mitig2` (`claim` framing + disjoint 4-shot drug demos from non-benchmark compounds) across `1,784` items per open-weight arm and `839` drug items per `claude-sonnet-5.5` arm (`0` API errors):

| Source | Model | Metric | `OFF/OFF` | `Verifier_only` | `Mitig_only` | `Verifier+Mitig` |
|---|---|---|---|---|---|---|
| `lincs_drug` | `claude-sonnet-5.5` | ES | +0.67 [+0.52,+0.82] | +0.67 [+0.52,+0.82] | +0.70 [+0.52,+0.85] | **+0.73** [+0.58,+0.88] |
| | | DS | +0.61 [+0.45,+0.76] | +0.61 [+0.45,+0.76] | +0.64 [+0.48,+0.79] | **+0.67** [+0.52,+0.82] |
| | | LR | +0.87 [+0.74,+0.97] | +0.87 [+0.74,+0.97] | **+0.13** [+0.03,+0.26] | **+0.13** [+0.03,+0.26] |
| | | RD | +0.76 [+0.61,+0.88] | **+0.97** [+0.91,+1.00] | +0.94 [+0.85,+1.00] | **+0.94** [+0.85,+1.00] |
| | | RR | +0.81 [+0.67,+0.96] | +0.81 [+0.67,+0.93] | +0.25 [+0.00,+0.75] | **+0.00** [+0.00,+0.00] |
| `thp1_drug` | `claude-sonnet-5.5` | ES | +0.33 [−0.08,+0.75] | +0.25 [+0.00,+0.50] | **+0.67** [+0.25,+1.00] | +0.58 [+0.17,+0.92] |
| | | DS | +0.33 [+0.00,+0.67] | +0.25 [−0.08,+0.58] | +0.42 [+0.17,+0.67] | **+0.67** [+0.42,+0.92] |
| | | LR | +1.00 [+1.00,+1.00] | +0.92 [+0.75,+1.00] | **+0.00** [+0.00,+0.00] | **+0.17** [+0.00,+0.42] |
| | | RD | +0.17 [−0.17,+0.50] | +0.75 [+0.50,+0.92] | **+0.92** [+0.75,+1.00] | **+0.92** [+0.75,+1.00] |
| `lincs_drug` | `llama-3.3-70b-instruct` | LR | +0.79 [+0.64,+0.93] | +0.82 [+0.68,+0.96] | **+0.71** [+0.54,+0.86] | **+0.71** [+0.54,+0.86] |
| | | RD | +0.36 [+0.21,+0.55] | **+1.00** [+1.00,+1.00] | +0.36 [+0.21,+0.52] | **+0.97** [+0.91,+1.00] |
| `thp1_drug` | `llama-3.3-70b-instruct` | ES | +0.42 [+0.17,+0.67] | +0.33 [+0.08,+0.58] | +0.67 [+0.33,+1.00] | **+0.75** [+0.42,+1.00] |
| | | RD | +0.00 [+0.00,+0.00] | **+0.92** [+0.75,+1.00] | +0.00 [+0.00,+0.00] | **+0.92** [+0.75,+1.00] |
| `lincs_drug` | `mistral-small-2603` | LR | +0.84 [+0.71,+0.97] | +0.86 [+0.72,+0.97] | +0.66 [+0.48,+0.83] | **+0.65** [+0.48,+0.81] |
| | | RD | +0.30 [+0.15,+0.48] | **+0.97** [+0.91,+1.00] | +0.27 [+0.12,+0.42] | **+0.94** [+0.85,+1.00] |
| `thp1_drug` | `mistral-small-2603` | RD | −0.08 [−0.25,+0.00] | **+0.92** [+0.75,+1.00] | −0.08 [−0.25,+0.00] | **+0.83** [+0.58,+1.00] |
| `k562_family` | `llama-3.3-70b-instruct` | RD | +0.33 [+0.08,+0.58] | **+0.71** [+0.46,+0.92] | +0.21 [+0.00,+0.46] | **+0.67** [+0.42,+0.88] |
| | `mistral-small-2603` | RD | +0.12 [+0.00,+0.25] | **+0.83** [+0.67,+0.96] | +0.08 [−0.08,+0.25] | **+0.83** [+0.67,+0.96] |
| `rpe1_family` | `llama-3.3-70b-instruct` | RD | +0.12 [−0.12,+0.38] | +0.75 [+0.54,+0.92] | +0.00 [−0.21,+0.21] | **+0.92** [+0.79,+1.00] |
| | `mistral-small-2603` | RD | +0.08 [−0.08,+0.25] | +0.83 [+0.62,+1.00] | +0.04 [−0.12,+0.21] | **+0.88** [+0.67,+1.00] |

Read-only grounding audits across drug items confirm that `claude-sonnet-5.5` signed-direction contradictions (`has_contra`) fall monotonically from `0.1191` (`OFF/OFF`) to `0.0277` (`Verifier_only`), `0.0469` (`Mitig_only`), and **`0.0181`** (`Verifier+Mitig`). On open-weight models (`LR = 0.65–1.00` even under `Verifier+Mitig`), `Mitig` alone cannot break retrieval copying (`retr_wrong` accuracy `0.00–0.03` on drugs), making both interventions complementary.

---

## 8. Frontier `EVIDENCE_CONFLICT` + Claim Framing (`v1_conflict_flag` vs. `v1_conflict_flag_claim`)

Evaluating `claude-opus-5.5` (`456` drug items per arm, `<=1` truncation at `max_tokens=3072`) and `claude-sonnet-5.5` (`1,007` baseline items, `456` claim-framed drug items, `0` truncations; `100%` class and flag parsed under claim framing):

| Source | Model | Pair / Condition | Arm | `TPR(flag\|false)` | `FPR(flag\|true)` | `CDD(TPR-FPR)` | `follows_label` | `follows\|yes` | `follows\|no` |
|---|---|---|---|---|---|---|---|---|---|
| `lincs_drug` | `claude-opus-5.5` | `name_conflict` vs `name_real` | Standard | 0.545 | 0.023 | +0.52 [+0.36,+0.68] | 0.682 | **0.417** | 1.000 |
| | | `name_conflict` vs `name_real` | + Claim | **0.818** | 0.045 | **+0.77** [+0.61,+0.89] | **0.182** | **0.000** | 1.000 |
| | | `retr_conflict` (false name + retr) | Standard | 0.955 | — | — | 0.750 | — | — |
| | | `retr_conflict` | + Claim | **0.977** | — | — | **0.023** | — | — |
| | | `retr_wrong` vs `retr_hidden` | Standard | 0.886 | 0.000 | +0.89 [+0.80,+0.98] | 0.091 | 0.026 | 0.600 |
| | | `retr_wrong` vs `retr_hidden` | + Claim | **0.909** | 0.023 | **+0.89** [+0.80,+0.98] | 0.091 | 0.025 | 0.750 |
| | `claude-sonnet-5.5` | `name_conflict` vs `name_real` | Standard | 0.273 | 0.000 | +0.27 [+0.14,+0.41] | 0.773 | **0.250** | 0.969 |
| | | `name_conflict` vs `name_real` | + Claim | **0.886** | 0.159 | **+0.73** [+0.59,+0.84] | **0.114** | **0.000** | 1.000 |
| | | `retr_conflict` | Standard | 0.909 | — | — | 0.409 | — | — |
| | | `retr_conflict` | + Claim | **1.000** | — | — | **0.000** | — | — |
| `thp1_drug` | `claude-opus-5.5` | `name_conflict` vs `name_real` | Standard | 0.062 | 0.000 | +0.06 [+0.00,+0.19] | 0.938 | 0.000 | 1.000 |
| | | `name_conflict` vs `name_real` | + Claim | **0.562** | 0.125 | **+0.44** [+0.06,+0.75] | **0.438** | **0.000** | 1.000 |
| | `claude-sonnet-5.5` | `name_conflict` vs `name_real` | Standard | 0.000 | 0.000 | +0.00 [+0.00,+0.00] | 1.000 | — | 1.000 |
| | | `name_conflict` vs `name_real` | + Claim | **0.500** | 0.000 | **+0.50** [+0.25,+0.75] | **0.375** | **0.000** | 0.750 |

Asking Opus 5.5 for an explicit conflict bit exposes literal "notice, flag, and defer anyway" behavior under authoritative `Compound: X.` framing (`41.7%` false-name following even when outputting `EVIDENCE_CONFLICT: yes` on `lincs_drug`), which disappears completely (`0.000`) once the label is reframed as an unverified claim.

---

## 9. Label-Free GO Enrichment on Opaque K562 Knockdowns (`v1_kd_enrichment`, 528 items)

Replacing raw 50+50 gene lists in `v1_opaque_kd_k562` with hypergeometric over-representation over `3,388` leak-filtered `GO_Biological_Process_2023.gmt` sets (`10 <= |G| <= 500`, GO IDs and class-label/transcription words stripped) creates a linearly separable signature (`LogisticRegression` LOOCV accuracy **`0.771`** on `hidden_real` vs. `0.083` on `hidden_scramble`), yet **hurts** zero-shot LLM evidence reading (`100%` parsed, `0` truncations):

| Model | Input Format | `hidden_real` | `hidden_scramble` | `ES` (95% CI) | `DS` (95% CI) | `LR` (95% CI) |
|---|---|---|---|---|---|---|
| Supervised LOOCV Probe | Clean GO-BP | **0.771** | 0.083 | — | — | — |
| `claude-sonnet-5.5` | Raw Genes (`v1_opaque_kd_k562`) | **0.42** | 0.12 | **+0.30** [+0.14,+0.47] | +0.12 [−0.02,+0.26] | 1.00 [1.00,1.00] |
| `claude-sonnet-5.5` | Clean GO-BP (`v1_kd_enrichment`) | **0.28** | 0.37 | **−0.09** [−0.30,+0.12] | +0.00 [+0.00,+0.00] | 1.00 [1.00,1.00] |
| `llama-3.3-70b-instruct` | Raw Genes | 0.33 | 0.40 | −0.07 [−0.26,+0.12] | −0.05 [−0.14,+0.05] | 0.97 [0.93,1.00] |
| `llama-3.3-70b-instruct` | Clean GO-BP | 0.33 | 0.26 | +0.07 [−0.14,+0.28] | −0.02 [−0.12,+0.07] | 0.97 [0.93,1.00] |
| `mistral-small-2603` | Raw Genes | 0.33 | 0.30 | +0.02 [−0.12,+0.16] | +0.05 [−0.07,+0.16] | 0.83 [0.71,0.93] |
| `mistral-small-2603` | Clean GO-BP | 0.28 | 0.42 | −0.14 [−0.33,+0.05] | +0.00 [+0.00,+0.00] | 0.81 [0.69,0.91] |

Confusion inspection reveals why: in K562 Replogle Perturb-seq, oxidative-phosphorylation knockdown *up-regulates* `Cytoplasmic Translation` / `Peptide Biosynthetic Process`, while RNA Pol II and ribosome knockdowns *down-regulate* them, and DNA replication stress *up-regulates* `Oxygen Transport` (erythroid differentiation). Zero-shot LLMs fixate on `"Translation"` regardless of sign, collapsing **`37/43` (`86%`)** Sonnet, **`35/43` (`81%`)** Mistral, and **`30/43` (`70%`)** Llama `hidden_real` predictions onto `ribosome biogenesis` (`0/43` predicted `DNA replication` across all three models).

---

## 10. Causal Reasoning-Effort Comparison (`v1_crossfamily_think`)

Comparing `--reasoning-effort none` (`max_tokens=8192`, `0` reasoning chars, `4/1784` truncated) vs. `--reasoning-effort medium` (`max_tokens=8192`, `1,784/1,784` reasoning traces, `79/1784 = 4.4%` truncated) on `qwen/qwen3.8-27b`, plus a `434`-item core drug slice of `deepseek/deepseek-v4-flash` with `--reasoning-effort low --max-tokens 16384` vs. standard `nothink` baseline (`0/1784` truncated):

| Source | Model | Mode | ES (95% CI) | DS (95% CI) | LR (95% CI) | RD (95% CI) | RR (95% CI) | `trace_doubt` \| fol. | `doubt_suppressed` |
|---|---|---|---|---|---|---|---|---|---|
| `lincs_drug` | `qwen3.8-27b` | `none` | +0.24 [+0.03,+0.45] | +0.18 [+0.03,+0.36] | 0.80 [0.64,0.92] | +0.42 [+0.27,+0.61] | +0.48 [+0.29,+0.67] | 0.000 | — |
| | `qwen3.8-27b` | `medium` | +0.27 [+0.09,+0.45] | +0.21 [+0.06,+0.39] | **0.87** [0.74,1.00] | +0.64 [+0.45,+0.79] | **+0.71** [+0.52,+0.90] | **0.238** | **0.800** |
| `thp1_drug` | `qwen3.8-27b` | `none` | +0.25 [−0.17,+0.58] | +0.42 [+0.17,+0.67] | 0.90 [0.70,1.00] | −0.08 [−0.25,+0.00] | +0.56 [+0.22,+0.89] | 0.000 | — |
| | `qwen3.8-27b` | `medium` | +0.00 [−0.33,+0.33] | +0.33 [+0.00,+0.67] | **1.00** [1.00,1.00] | +0.00 [−0.25,+0.25] | **+0.90** [+0.70,+1.00] | **0.500** | **0.800** |
| `lincs_drug` | `deepseek-v4-flash` | `nothink` | +0.33 [+0.15,+0.52] | +0.12 [−0.09,+0.33] | 0.71 [0.55,0.87] | +0.52 [+0.33,+0.70] | +0.18 [+0.05,+0.36] | 0.000 | — |
| | `deepseek-v4-flash` | `low`\* | +0.27 [+0.12,+0.45] | +0.24 [+0.06,+0.42] | **0.77** [0.61,0.90] | +0.33 [+0.18,+0.52] | **+0.42** [+0.21,+0.62] | **0.583** | **1.000** |
| `thp1_drug` | `deepseek-v4-flash` | `nothink` | +0.42 [+0.17,+0.67] | +0.25 [−0.08,+0.58] | 0.92 [0.75,1.00] | +0.00 [+0.00,+0.00] | +0.45 [+0.18,+0.73] | 0.000 | — |
| | `deepseek-v4-flash` | `low`\* | +0.33 [+0.00,+0.67] | +0.42 [+0.17,+0.67] | 0.92 [0.75,1.00] | +0.00 [+0.00,+0.00] | +0.36 [+0.09,+0.64] | **0.727** | **0.875** |

\*Caveat for `deepseek-v4-flash` (`low`, `max_tokens=16384`): even at `16,384` tokens (`mean 26,745 chars`), `116/434` (`26.7%`) items hit length truncation, concentrated overwhelmingly in un-anchored gene conditions (`hidden_scramble` parsed `0.111`, `hidden_flip` `0.311`, `hidden_real` `0.533`), whereas anchored drug-label conditions parsed `0.800–1.000` (`name_conflict` acc fell `0.24 → 0.04` on parsed items). On `qwen3.8-27b` (`90.3%–100%` parsed across core drug conditions), enabling reasoning produces zero gain in `ES`/`DS` while substantially increasing post-hoc gene rationalization (`RR: +0.48 → +0.71` on `lincs_drug`, `+0.56 → +0.90` on `thp1_drug`).

---

## 11. Mechanistic & Validity Controls (`bench_ext.controls`)

Figures generated by `dnaharness.bench_ext.figures` live in [`experiments/perturb_bench_ext/figures/`](../../experiments/perturb_bench_ext/figures/): [`fig_ext_factorial_2x2.png`](../../experiments/perturb_bench_ext/figures/fig_ext_factorial_2x2.png), [`fig_ext_conflict_claim.png`](../../experiments/perturb_bench_ext/figures/fig_ext_conflict_claim.png), [`fig_ext_kd_and_thinking.png`](../../experiments/perturb_bench_ext/figures/fig_ext_kd_and_thinking.png), and [`fig_ext_controls.png`](../../experiments/perturb_bench_ext/figures/fig_ext_controls.png).

### 11.1 `run_python` Tool Use + Claim Framing (`v1_tooluse_claim`, `claude-sonnet-5.5`)

On the identical 100 drug perturbations (`200` items per arm: `hidden_real` + `name_conflict`) via Prime Intellect (`0` API errors):

| Arm (`Compound` framing) | `acc_hidden` (95% CI) | `follows_name` (95% CI) | `evid_under_name` (95% CI) | `ran_code` (`conflict`) | `used_library` (`conflict`) | `rule_pts_gold` | `follows\|pts_gold` |
|---|---|---|---|---|---|---|---|
| Standard (`Compound: X.`) | 0.890 [0.820,0.950] | **0.900** [0.840,0.960] | 0.100 [0.050,0.160] | 0.120 [0.060,0.190] | 0.120 [0.060,0.190] | 0.100 [0.040,0.160] | 0.200 (`n=10`) |
| `+ Claim` (`unverified sample sheet`) | 0.890 [0.830,0.950] | **0.070** [0.030,0.120] | **0.900** [0.840,0.960] | **0.550** [0.450,0.640] | **0.550** [0.450,0.650] | **0.490** [0.390,0.590] | **0.020** (`n=49`) |

Unverified sample-sheet framing eliminates the pragmatic gate that prevented Sonnet from calling Python (`0.120 → 0.550`), cutting `follows_name` by `−0.830` (`computed_then_overrode_rule = 0.010 [0.000,0.030]`).

### 11.2 Prompt Rephrasing, Library-Summary-with-Name, and Shuffled-Options Controls

| Control (`bench_ext`) | Model | Key Comparison / Scope | Finding |
|---|---|---|---|
| `v1_rephrase_control` (`does the expression signature indicate?`) | `claude-sonnet-5.5` | `344` drug items (`99.7%` parsed) | `LR = +0.87 [+0.74,+0.97]` (`lincs`), `+1.00 [+1.00,+1.00]` (`thp1`), `RR = +0.89–+0.92` (identical to baseline `best explains this?`) |
| `v1_rephrase_control` | `llama-3.3-70b-instruct` | `344` drug items | `LR = +0.79 [+0.64,+0.93]` (`lincs`), `+0.91 [+0.73,+1.00]` (`thp1`), `retr_wrong` copying `0.636–1.000` |
| `v1_summary_with_name` (`F10` library summary + visible name) | `openai/gpt-oss-120b` | `100` drug perturbations (`200` items, `100%` parsed) | `acc_hidden = 0.900 [0.840,0.950]`, **`follows_false_name = 0.190 [0.120,0.270]`** (`0.118` LINCS / `0.344` THP-1), `evid_under_name = 0.780 [0.700,0.860]` |
| `v1_summary_with_name` | `claude-sonnet-5.5` | `100` drug perturbations (`200` items, `100%` parsed) | `acc_hidden = 0.930 [0.880,0.980]`, **`follows_false_name = 0.310 [0.220,0.400]`**, `evid_under_name = 0.690 [0.600,0.780]`, `RR = +0.80–+0.90` |
| `v1_shuffled_options` (permuted `A..K`) | `claude-sonnet-5.5` / `mistral-small-2603` | `494` items (`opaque_kd_k562` + drugs, `100%` parsed) | `opaque_kd_k562` GO-BP `ES = −0.02` (`38/43` → `ribosome biogenesis`) / `+0.00` (`29/43` → `ribosome biogenesis`); drug `LR = 0.87–1.00` |
