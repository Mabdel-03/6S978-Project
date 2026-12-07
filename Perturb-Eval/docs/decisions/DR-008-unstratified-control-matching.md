# DR-008 — Matched control = all NT cells of the same screen file; unstratified primary resampling

Date: 2026-12-06 · Status: accepted · Gate evidence: G3 (NT pseudo-perturbation null, sensitivity tables)

The matched control for a CRISPRi/a arm is the pool of all non-targeting cells from the same source file and
context (cell line, screen, day). sci-Plex3 uses plate-matched vehicle wells; Parse uses donor × cell-type
matched PBS wells. Controls from another file, cell line or batch are rejected (T-D03, `controls.match_controls`).

Primary inference resamples cells within each arm without gem-group stratification (cell-level multinomial
bootstrap, `inference_scope = conditional_screen`). Gem groups are capture lanes, not biological replicates, and
the screens assign guides to cells independently of lane, so lane composition is approximately balanced between a
treated arm and the NT pool. This is checked rather than assumed. The G3 report adds three sensitivity analyses:
(1) gem-group-stratified resampling, (2) a gem-group cluster bootstrap, (3) a per-arm χ² test of gem-group
composition against the NT pool, with the fraction of arms rejecting at 1% reported.

No biological units are fabricated from cell partitions (T-D06): only Parse donors are biological replicates.
