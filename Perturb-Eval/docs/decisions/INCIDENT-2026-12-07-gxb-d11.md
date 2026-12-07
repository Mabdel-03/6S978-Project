# INCIDENT 2026-12-07: GX-b D11 bucket stop on explicit stored zeros (closed: not a hard stop)

Status: **closed** (2026-12-07). The trigger was a check stricter than the spec, not a hard-stop condition.

## What happened
- Job 32023895: 34 of 40 `gx tahoe-bucket` parts ran before cancellation. Parts 2, 18, 26, 28, 31 and 33 stopped with
  "non-integer or non-positive count". The importer's first version required every expression value after the CLS
  marker to be **> 0**.
- Inspection of the first stop:
  - Shard `data/train-00771-of-03388.parquet`, row group 11, row 947 (plate7).
  - The value is an **explicit stored 0.0** for token 62712 (TMEM276, a regular `gene_metadata` entry).
  - The row has one CLS marker (token 1, value −2), and every other value is a positive integer.
- An explicit zero is an integer count. The spec's hard stop is for non-integer counts where integers are required.
  The canonical store builder (`data/csr_store._file_order_csr`) already drops explicit stored zeros in every core
  source.

## Resolution
- `data/importers/tahoe.parse_row_group` now:
  - requires every value to be a **non-negative integer**; a fractional or negative value is still a hard stop;
  - drops explicit zeros and counts them per shard and per part (`explicit_zeros_dropped` in the part manifests).
- Unit test: `tests/unit/test_gxb_tahoe.py::test_parse_row_group_rules`. An explicit zero is dropped and counted. A
  negative value, a fractional value, a missing CLS marker, an unknown token or a duplicated token still stops.
- The partial bucket output was deleted and all 40 parts were re-run. That re-run is the full-pass integrality proof:
  any fractional or negative value would stop it again.
- No count was altered. Dropping a stored zero does not change any row sum, and `tscp_count == row sum` is re-checked
  per cell.
- Re-run outcome (job 32024736, 40/40 parts; parts 30/31 requeued off a slow node): 36,459,149 rows kept (= the
  R-D11-1 inventory), 35,168 rows of unchosen plates dropped from boundary shards, **11** explicit zeros dropped,
  maximum count 4,797, no fractional or negative value.
