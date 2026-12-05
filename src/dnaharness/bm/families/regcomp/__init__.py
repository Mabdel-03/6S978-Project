"""bm family `regcomp`: compositional reasoning over regulatory DNA (lentiMPRA, Agarwal et al. 2025, via
autosome-ru/human_legnet). docs/OOD_REASONING_TASKS.md, "Family R".

The facts are measured: "element X drives high (top-quartile) / low (bottom-quartile) expression in cell
type C", for C in HepG2 (liver), K562 (erythroleukemia), WTC11 (stem cells). An item composes such facts across
two or three DIFFERENT elements with a boolean rule. Elements are opaque DNA handles; ChatNT's encoder reads
the 230-bp sequence.

Why every rule spans distinct elements: activity of ONE element is highly correlated across the three cell
types (r = 0.84-0.88), so cell-type-specific configurations of a single element -- high in one, low in
another -- are rare (32-318 per cell-type pair at tercile thresholds; 4-50 for three-way discordance). A
configuration-balanced corpus of within-element cross-cell-type rules would be far below the gate's item
floor and its labels would sit at the noise level of the assay. That design was measured and dropped; the
numbers are in results/bm/regcomp/summary.md. Facts about different elements are independent, so every
configuration of a cross-element rule is plentiful.

  common.py  paths, seeds, cell types, thresholds, phrasing
  build.py   pool, three-valued activity facts, the element split (40-mer overlap purge), the corpora
  tasks.py   Harbor tasks R/datasets/bm-regcomp-<split>/<condition>/<task>/
  probes.py  per-cell-type activity probes on ChatNT's encoder, ceilings, interpolation baseline, gate inputs
"""
