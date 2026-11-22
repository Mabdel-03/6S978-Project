# BioReason weight-space programming

Work follows [task.md](task.md) with the user-approved
[protocol amendment](protocol_amendment.md). Current progress and limitations
are in [report.md](report.md); paid-resource accounting is in [ledger.md](ledger.md).

## Reproduce the completed data checks

The three upstream repositories are cloned in `vendor/`. Their exact commits
are recorded in `data/audit.json`. Hugging Face revisions and downloaded-file
SHA-256 hashes are recorded in `data/raw/sources.json`.

From this directory, using Python 3.13 and the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-preflight.txt
.\.venv\Scripts\python.exe scripts/fetch_public.py
.\.venv\Scripts\python.exe scripts/audit_data.py
.\.venv\Scripts\python.exe -m unittest discover -s wsp_tests -v
```

`fetch_public.py` only downloads public data and small configuration files. A
repeat run verifies saved hashes and performs no downloads. `audit_data.py`
stops if the mandatory counts or text-majority reference fail, then builds
genome-disjoint partitions and the approved guard set. It uses the upstream
`build_strata` function and the upstream genome identifier convention.

The audit emits aggregate counts, never held-out question text, labels, or DNA.
`data/split_manifest.json` contains identifiers and membership metadata.
`data/private/rows.json` is for the eventual runner; do not inspect its held-out
examples during development. Raw sources and row payloads are excluded by
`.gitignore`. Source-level vocabulary and grouping metadata are used only for
the requested split and baseline replication.

## Completed study

All three independent analytical edits and their fixed random controls are
complete. **None passed the dev retention rule.** The final candidate registry
is empty; no edited model was evaluated on held-out or full-cohort queries.
Both unedited replication gates passed: 0.8267771 intact and 0.8230964 shuffled.
All 9,802 frozen Evo2 cache entries were reused through the recovery runs.

[report.md](report.md) contains the final negative results, diagnosis, controls,
uncertainty and limitations. [The expanded table](report/results/table.md)
and [CSV](report/results/metrics.csv) include the required reporting strata.
Each `attempts/attempt{1,2,3}/` directory contains metadata and the original
proposal. The original workspace also retains the analytical and random-control
delta files. With those files, `apply_delta.py` recreates an edit against the
exact public original checkpoint without altering the original or Evo2.

The original workspace retains the checksum-verified complete result snapshot at
`infra/primary_study_results.tar.gz`, with extraction and feature-integrity
receipt `infra/recovery_primary_study_receipt.json`. Earlier interrupted outputs
remain separate. See [ledger.md](ledger.md) for final resource state and charges.
Tinker and Colab were not used; optional Phase 6 was not undertaken.
The GPU is terminated and the raw-cache disk was deleted with explicit user
approval. Active pod/disk lists are empty: $17.89 posted total, $0/hour ongoing.
The raw Evo2 tensors are no longer retained; reproducing them requires encoding
the public inputs again. Results, analysis features, deltas and provenance remain.

To rebuild the aggregate report and figures from the downloaded artifacts:

```powershell
python report/build_result_tables.py --root . --output-dir report/results
python report/plot_dev_results.py
python report/build_final_report.py
```

The frozen harness and forward budgets were verified, and 25 local tests passed.
See [setup_notes.md](setup_notes.md) for compatibility conversions and
[ssh_setup.md](ssh_setup.md) for the resolved Windows agent issue. Original
model generations depend on hardware and batch context; the dev comparisons
use a separate, exactly repeated original reference with matching batching.

## Proposed GPT-6 Astra follow-up

Use GPT-6 Astra as the programmer and the original BioReason SFT checkpoint as
the model it edits. A first pilot could use `high` effort and allow up to 10
logged dev forward passes. The closest weight-editing example in
*Sparks of Weight-Space Programming* is Experiment 8, which used `max` effort
with budgets of 10, 25, and 50 forward passes. Record the effort and forward-pass
budget with each attempt. [Authors' run configuration](https://github.com/RikiyaT/lm_understand-logs#how-the-model-was-run)

Have Astra commit to one analytical edit before scoring it. Compare it with the
matched original and a norm-matched random control, using the same inputs,
batching, and decoding. Require gains in both dev minority accuracy and the
intact-minus-shuffled gap before applying the regression guard. A new BioReason
pass requires rebuilding the frozen embedding cache.
