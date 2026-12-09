"""GX-b class sufficiency reads train/dev label rows only; a context with no series (zero-row, column-less parquet,
e.g. a D11 cell line without one complete QC-passing dose series) is skipped and reported, not a schema error."""

from __future__ import annotations

import pandas as pd

from perturb_eval.gx_cli import contrast_primary_column, read_label_partitions

COLS = ["profile", "partition", "eligible", "label_e010"]


def test_empty_label_files_are_skipped_and_named_and_test_rows_never_read(tmp_path):
    full = tmp_path / "a.parquet"
    pd.DataFrame({"profile": ["G08i"] * 4, "partition": ["train", "dev", "test", "train"],
                  "eligible": [True] * 4, "label_e010": ["up", "down", "up", "equivalent_mean"]}).to_parquet(full)
    empty = tmp_path / "b.parquet"
    pd.DataFrame([]).to_parquet(empty)  # what a builder writes for a context with no series
    df, skipped = read_label_partitions([full, empty], COLS, ["train", "dev"])
    assert skipped == ["b.parquet"]
    assert sorted(df.partition) == ["dev", "train", "train"]
    assert sorted(df.label_e010) == ["down", "equivalent_mean", "up"]
    df, skipped = read_label_partitions([empty], COLS, ["train", "dev"])
    assert skipped == ["b.parquet"] and df.empty and list(df.columns) == COLS


def test_p06_sufficiency_is_judged_at_the_frozen_primary_contrast_margin():
    # configs/contrasts.yaml primary_contrast_margin 0.15 (core, DR-031 §6); 0.10 / 0.20 are sensitivity only
    assert contrast_primary_column() == "label_c015"
