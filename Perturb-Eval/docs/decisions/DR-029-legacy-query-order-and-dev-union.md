# DR-029 — Legacy (G00) salted query order and dev-carve union for fits

Status: accepted (2026-12-07, before any legacy prediction exists) · Code: `tasks/legacy.py` (`query_order`,
`dev_union_by_cell`, `legacy_fit_rows`), `tasks/build.py` (`_public_legacy`) · Tests: `tests/unit/test_g4_legacy.py`

## Context
The P01/P02 task cards found two legacy-profile problems.

1. **Position carries label signal.** Shards kept upstream PerturbQA row order. On test, DE prevalence is 0.184 in the
   first 8 positions of a shard, 0.144 in the middle and 0.152 in the last 8. The last shard of a perturbation is
   0.126 DE, against 0.143 for the other shards. A chat model's position bias would read on the label, and the
   within-gene AUROC would credit or penalize it for that. The order inside a shard is our construction: PerturbQA
   scores each (perturbation, gene) pair independently. `tasks/common.py` already states a salted order for every
   other family.
2. **Dev carves are per file.** `dev_perts` ranks one file's training perturbations (B3), so the P01 (de) and P02
   (dir) dev sets differ. K562 and K562-Set differ too. Eight perturbations (k562 2, rpe1 3, hepg2 3) are P01-dev but
   P02-train; their 107 training direction rows mark DE-positive genes of P01 dev items. The reverse case
   (jurkat 3, k562_set 5) reveals no direction.

## Decision
- **Order.** Inside each (subset, kind, perturbation), rows are ordered by sha256(salt ‖ legacy row ID) before
  sharding, for test and dev alike. The legacy row ID is subset, kind and source line. The order is outcome-blind: a
  test flips every label and checks that no row moves. Shard counts per perturbation are unchanged (T-D01: 4,467 DE +
  1,496 direction test shards), and so are episode IDs (subset, kind, perturbation, partition, view, shard index), so
  the frozen G6 pilot ID lists stay valid. Shard contents change. P01 and P02 are rebuilt (public and private) after
  the 1.2.0 regold.
- **Dev union for fits.** Episodes keep their per-file carve. Every legacy fit, retrieval index or calibration uses
  `legacy_fit_rows`: train-split rows minus the union of every dev carve of the same cell line, across both kinds
  and, for K562, both subsets. The adapted-C2S G00 selection (`training.select.legacy_partitions`) already applies
  this union.

## Verification (2026-12-07, rebuild jobs 32024408/32024409)
- Episode IDs are identical to the pre-change build: 12,718 P01 and 4,292 P02 episodes, with the same partition and
  view counts. Public and gold hashes changed, as expected.
- DE prevalence by quarter of position, test partition, full 32-query shards (46,896 queries per quarter):
  - source order: 0.157, 0.133, 0.126, 0.162;
  - salted order: 0.140, 0.141, 0.144, 0.140.

## Consequences
- Shard-position effects can no longer act as a label cue. Host analysis still reports per-position accuracy, as a
  bias diagnostic of the model and not of the data.
- No legacy prediction, release trial or pilot answer existed under the old order. The `v0.1.0-legacy` release
  (scorer 1.1.0, old order) is superseded by a new release name.
