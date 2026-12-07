# DR-007 — Adamson 2016 is development-exposed and descriptive for P07

Date: 2026-12-06 · Status: accepted · Gate evidence: G3 exposure inventory (T-L10), G2 T-D08

Earlier pilots on `origin/main` and `origin/codex/perturb-mechanism-pilot-20261206` used the Adamson UPR
epistasis experiment while iterating prompts and selection. Every Adamson condition is therefore
`development_exposed` and is also an `is_target_outcome_source` for M01/M02 mechanism references. It cannot be
presented as an untouched final test. Adamson results are reported in their own stratum.

**Correction (2026-12-06, see DR-013).** An earlier draft of this record, and spec §5.3, said the design is "17
measured conditions" and not a complete factorial. That number is the count of GEO samples in GSE90546, not
the arm count of the UPR epistasis experiment. GSM2406677 (10X005) is a complete factorial:
- 8 genotypes: non-targeting plus every subset of {ATF6, EIF2AK3/PERK, ERN1/IRE1α}, as triple-sgRNA vectors;
- 3 treatments: tunicamycin, thapsigargin and DMSO, encoded by gem group per the paper's methods.

That gives 24 arms, and every arm is measured, with 393–613 QC-passing cells each.

The builder still never synthesizes an arm (T-D08). The T-D08 check counts the measured arms directly from the store.
P07/P08 on Adamson stays **descriptive only**, for three reasons:
- the source is development-exposed;
- the three genes form a single pathway trio;
- one experiment cannot separate interaction from treatment-specific batch effects.
