# DR-048: G6 closure scope (optional 2B fine-tunes deferred, composite ablations piloted, scoped plan per family)

Date: 2026-12-07. Status: accepted. Scope: `configs/models/systems.yaml` (`blocked` on `c2s_2b_adapted_{legacy,g02}`),
`analysis/g6_matrix.py` (`scoped_plan`), the G6 pilot runs `pilot-g6-20261207` and `pilot-g6-think16k-20261207`.

## 1. The 2B adapted fine-tunes are an exact blocker at G6

`c2s_2b_adapted_legacy` and `c2s_2b_adapted_g02` are optional systems (`required: false`).
- Their train-only fine-tunes (jobs 32024799 and 32026582, about 15 GPU-h each, resume-safe) have been queued since
  2026-12-06.
- They have never started. The per-user GPU QOS on `ou_bcs_normal` (8 A100 / 8 H100) and `mit_preemptable` (4) is
  shared with the user's other projects, and the scheduler's estimate is 2026-12-13.
- Without a checkpoint there is no lock, no dev sanity and nothing to pilot.

The registry entries now carry
`blocked: "blocked_pending_compute: … job <id> … G6 addendum after training, lock and dev sanity (DR-048)"`, and the
G6 matrix reports these two rows as `blocked` with that reason. Before either system enters the final grid, all of the
following must happen, in a G6 addendum row:
1. training finishes;
2. `final/` is exported and locked;
3. the declared `sanity` block passes;
4. `blocked` is removed;
5. the system is piloted on the same `all15` plan scoped to its profile, and packaged.

Removing `blocked` restores the system's previous config hash, because the hash covers only the system's own registry
entry. No other system's hash changes: `c2s_original_410m` 4c8ca655, `c2s_scale_2b` 1e1a6f65, `c2s_scale_27b` 05a11c7f,
`pythia_410m` 347cdf09 and `qwen3_8b_nothink` ad97ffe5 were recomputed after the edit and match DR-047 and the
pilot receipts.

The training jobs stay queued and are not cancelled. `models resolve` skips adapted systems (no `repo`), and the trainer
writes its lock directly, so `blocked` does not stop the training.

## 2. The composite ablations are piloted in G6, not deferred to G7

`cellgemma_plus_qwen3_8b_shuffledtool` and `_withheldtool` (DR-026) are registry systems, so the G6 matrix expects
them like any other system. They passed the composite smoke (14/14 × 3 configs). They are piloted on the same `all15`
plan in `pilot-g6-think16k-20261207`, reading the same CellGemma tool cache (`--tool-run-id pilot-g6-20261207`). The
jobs are 32088404 and 32088406, gated on both CellGemma cache predicts. Their paired comparison with the unablated
composite is a G7 diagnostic (DR-040). G6 only measures that they run and what they answer.

## 3. Split-profile expected counts come from the plan's own family files

`scoped_plan` (adapted systems, DR-024) built the expected counts from the `all14.ids` union. That union predates the
P05 k7 rebuild (DR-045) and P06 (core-d), so the scoped plan silently expected no P05 or P06 cell. It now reads each
family's `<F>.ids` / `<F>.multi.ids`. These are the files `run pilot-plan` writes with `summary.json`, and together
they equal `all15` (1,884 draw-0 and 375 multi-draw episodes). A missing family file is an error.

Effect:
- G00 is unchanged (P01 120/22, P02 60/10).
- G02 gains P06: 10 episodes, 5 multi-draw. `c2s_410m_adapted_g02` was piloted on them in job 32088202 and packaged on
  `v0.1.0-core-d`.
- Test: `tests/unit/test_g6_matrix.py::test_scoped_plan_reads_each_family_file_of_the_plan`.

## 4. CellWhisperer generate-with-Z is a measured format failure, not a harness fault

On the `all14k7` union, the `cellwhisperer_v1` generate track again answers almost nothing: 196 of 202 ledgered
requests are `invalid_output` / `no_valid_answers`, with every dropped query `label_not_in_options`. The raw outputs
show the protocol-3 pattern already documented in `docs/adapter_cards/cellwhisperer_v1.md` and `_variants.md`:
- the model restates the query as a sentence, with the label in parentheses ("<GENE> (HGNC:…) is differentially
  expressed relative to non-targeting control cells (de) in …");
- it never writes the bare label after the prefilled `qNN:`.

The strict DR-020 parser does not extract labels from prose, by design (no guessing). The cell is therefore complete,
with an `ok` rate near zero, and is reported as format failure. It is not a measured inability to discriminate.

## Outcome at G6 close (2026-12-07)
- **The composite ablations ran on the full `all15` plan.** `cellgemma_plus_qwen3_8b_shuffledtool` was job 32088404
  and `_withheldtool` job 32088406, each 2,634 requests with 0 infra errors. Both were packaged on all six pilot
  releases. A first diagnostic signal is in DR-049: without the tool block, Qwen3-8B ties on 97% of P01 answers.
- **`c2s_410m_adapted_g02`'s P06 cell is measured** (10/5/5 of 10/5/5, `ok` 1.00).
- **The G6 matrix has 0 open cells** (`$PE/reports/g6/20261207T224755Z`). The two 2B adapted systems are the only
  `blocked_pending_compute` rows. Their training jobs are still queued, not cancelled.
- **The budget scopes adapted systems to their own profile** (`analysis/budget.py`, `split_profile`), the same rule
  `scoped_plan` applies to the matrix.
