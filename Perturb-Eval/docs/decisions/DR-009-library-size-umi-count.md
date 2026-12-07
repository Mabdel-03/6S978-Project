# DR-009 — Library size from the author `UMI_count`, cross-checked against stored-feature row sums

Date: 2026-12-06 · Status: accepted · Gate evidence: G2 (`library_crosscheck:*` checks)

The Replogle 2022 and Nadig 2025 author files store a feature subset (genes expressed above an author
threshold), while `obs.UMI_count` is the cell's total UMI count over all genes. The canonical scale
`log1p(1e4 · x / L)` uses `L = obs.UMI_count` (`library_size_source: obs.UMI_count`), so normalization does not
depend on which features the authors kept. Invariant checked on every cell: the stored-feature row sum can never
exceed `UMI_count` (G2 fails otherwise). Observed on K562 essential: 0 violations in 310,385 cells; the stored
features capture a median 98.6% (1st percentile 96.7%) of UMIs; Pearson r = 0.99994.

Not used: author `core_adjusted_UMI_count`, `core_scale_factor`, `z_gemgroup_UMI` and var `mean/std/cv/fano/
in_matrix`. These are computed over every cell of the screen (all lineages, including any later test
condition) and are dropped at store-build time (`all_lineage_derived`, enforced in `access.py`).

For sources whose library column is the stored-matrix total (scPerturb `ncounts`), the cross-check is equality
within rounding, recorded per source in the field map.
