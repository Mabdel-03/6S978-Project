# DR-013 — Adamson 2016: GEO 10X005 is the primary source, gem group is the treatment, 24 measured arms

Date: 2026-12-06 · Status: accepted · Gate evidence: G2 T-D08, T-D11 (`$PE/derived/g2/*/g2.json`)

## Context

Spec §5.3 lists D05 as "Adamson 2016 UPR, 17 measured conditions; pertpy URL, cross-checked against GEO
GSE90546". There are two problems with that:
- the pertpy h5ad has no treatment annotation;
- "17" is the number of GEO samples in the series, not the arm count of any one experiment.

## Decision

1. **The primary source is GEO GSM2406677** (`GSM2406677_10X005_{matrix.mtx,barcodes,genes,cell_identities}`),
   locked by acquisition receipts. A private importer (`data/importers/geo10x.py`) converts these files into an
   anndata-encoded h5. The importer pins its input sha256s in `<out>.import.json`.
   The pertpy h5ad is acquired as a lineage copy. The cross-check found it count-identical: 15,006 × 32,738,
   with 0 differing entries.
2. **Treatment is the gem group**, as declared in the field map and cited from the paper's methods (PMC5315571):
   "the tunicamycin-treated cells have gemgroup 1 …, the thapsigargin-treated cells have gemgroup 2, and the
   DMSO-treated cells have gemgroup 3".
   - Doses: tunicamycin 4 µg/mL for 6 h; thapsigargin 100 nM for 4 h; DMSO for 6 h.
   - The barcode suffixes give 5,629 / 4,853 / 4,524 cells per gem group.
   - Treatment is never inferred from expression.
3. **Genotypes come from a hand-reviewed map** of the 9 triple-sgRNA vectors: 2 non-targeting vectors plus the 7
   non-empty subsets of {ATF6, EIF2AK3, ERN1}.
   - Cells are kept only if they have good guide coverage and exactly one identity.
   - Each treatment is its own context, with its own non-targeting control pool and its own outcomes file.
4. **There are 24 measured arms.** The T-D08 check asserts all of the following:
   - the 8 × 3 arms equal the measured groups;
   - no arm is synthesized;
   - every arm has cells.

## Consequences

- Each Adamson context is a single-file, single-gem-group context. The gem-group-stratified sensitivity analysis
  therefore reduces to the primary analysis for this source.
- The treatment contrasts (Tm or Tg vs DMSO, at a fixed genotype) are measured. They can serve as P06-style
  context contrasts, reported descriptively under DR-007.
- The spec text "17 measured conditions" is superseded for this benchmark. The DR is cited in the dataset card.
