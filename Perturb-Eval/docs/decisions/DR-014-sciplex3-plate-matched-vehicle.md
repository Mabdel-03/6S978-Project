# DR-014: sci-Plex3 uses plate-matched vehicle controls, conditional-screen scope, and alignment checks beyond shape

Date: 2026-12-06 · Status: accepted · Gate evidence: G2 T-D11 (`$PE/derived/g2/*/g2.json`), G3 outcomes reports

## Context

D06 is scPerturb v1.4 `SrivatsanTrapnell2020_sciplex3.h5ad`, with publisher MD5 `c9e70629…`. Its layout, inspected on
2026-12-06:
- 799,317 cells × 110,983 features (a combined human + mouse reference).
- 188 compounds × 4 doses in A549, K562 and MCF7 at 24 h, plus an A549 72 h subset.
- Each compound × dose arm occupies 2 wells on 2 different plates (rep1 and rep2).
- Every plate carries 2 vehicle wells.
- 36,522 cells are hash-unassigned and have no cell line.

## Decisions

1. **Matched control = plate-matched vehicle.**
   - An arm's control pool is the vehicle cells of the same (cell line, time) context **on the arm's own plates**,
     about 676 cells.
   - Arms on the same plate pair share one control bootstrap, keyed by
     `context|control_group=<plates>`.
   - The context-pooled vehicle mean is kept for gene eligibility and panel selection. The Δ̂ against it is stored as
     `delta_pooled_control`, a sensitivity estimate.
   - A plate without vehicle cells excludes the arm (`plate_without_vehicle`). Controls are never borrowed from
     another plate.
   - Rationale: plate-level culture effects are a plausible confounder in arrayed chemical screens. A unit test with a
     planted plate effect shows the pooled control biased and the matched control null.
2. **Inference scope is `conditional_screen`.**
   - Two wells per arm cannot support replicate-population inference.
   - The cell bootstrap is unstratified, as in DR-008.
   - rep1/rep2 agreement of Δ̂ is reported as the reproducibility ceiling for P04/P09. It is not used to label.
3. **Arm identity is compound (source name, whitespace-normalized) × dose (nM) within (cell line, time).**
   Intervention keys look like `chemical:compound:<name>@<dose>nM`. A pinned compound registry (PubChem/ChEMBL) is
   still unresolved. It is needed only for cross-source identity (Tahoe) and for the P10 single-primary-target audit.
4. **Only human (ENSG) features enter the mapped universe** (`var_species`). Mouse features are recorded as
   `non_target_species`.
5. **T-D11 alignment evidence beyond shape**, all from `data/alignment.py`:
   - **Author annotation.** The matrix's Ensembl IDs must equal GSM4150378 `gene.annotations` in order, after
     stripping versions.
   - **Y-gene sex contrast.** RPS4Y1, DDX3Y, KDM5D, EIF1AY and UTY must be expressed in male A549 at ≥10× the level of
     female MCF7 and K562. The same statistic on the annotation shifted by one column must fail.
   - **Known-bad rejection.** The superseded scPerturb v1.0 file (record 7041849, MD5 `d1f51b9f…`) is acquired only
     as a negative-control input (role `known_bad_negative_control`). It must be rejected by these same checks, and it
     never supplies benchmark data. The integrality-only check is retired: the CPA chunks are integral, so integrality
     does not identify the documented error.
