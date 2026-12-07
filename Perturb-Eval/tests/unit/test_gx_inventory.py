"""GX inventory helpers: outcome-blind Tahoe subset rule R-D11-1 (deterministic, design-only), footer-only plate
mapping incl. boundary files, GEO MatrixMarket integrality / library sizes, and the D08 combination-arm audit."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from perturb_eval.data import extended_inventory as X


def test_parse_dose_and_targets():
    assert X.parse_drugname_drugconc("[('Erdafitinib ', 0.05, 'uM')]") == [("Erdafitinib ", 0.05, "uM")]
    assert X.parse_drugname_drugconc("[('DMSO_TF', 0.0, 'uM')]") == [("DMSO_TF", 0.0, "uM")]
    assert X.parse_targets("PSMB1, PSMB2, PSMB5") == ["PSMB1", "PSMB2", "PSMB5"]
    assert X.parse_targets("PSMB5") == ["PSMB5"]
    assert X.parse_targets(None) == [] and X.parse_targets(float("nan")) == [] and X.parse_targets("") == []
    assert X.parse_targets(np.array(["KRAS", "KRAS"])) == ["KRAS"]


def _design():
    """Two dose-series blocks of 3 plates (one drug per dose per plate) + a vehicle-less plate."""
    rows, i = [], 0

    def add(plate, drug, dose):
        nonlocal i
        rows.append({"sample": f"s{i}", "plate": plate, "drug": drug,
                     "drugname_drugconc": f"[('{drug}', {dose}, 'uM')]"})
        i += 1

    blocks = {("p1", "p2", "p3"): [f"a{k}" for k in range(60)], ("p4", "p5", "p6"): [f"b{k}" for k in range(60)]}
    for plates, drugs in blocks.items():
        for p, dose in zip(plates, (0.05, 0.5, 5.0)):
            add(p, "DMSO_TF", 0.0)
            for d in drugs:
                add(p, d, dose)
    for d in ("c0", "c1"):  # complete series on a plate without vehicle wells -> never usable
        for dose in (0.05, 0.5, 5.0):
            add("p9", d, dose)
    sm = pd.DataFrame(rows)
    obs = pd.DataFrame({"sample": sm["sample"], "cell_line_id": "CVCL_X", "n_cells": 100})
    return X.tahoe_arms(sm, obs)


def test_blocks_and_selection_rule_is_deterministic_and_design_only():
    sm, arms = _design()
    blocks = X.tahoe_blocks(sm)
    assert blocks == {"p1+p2+p3": ["p1", "p2", "p3"], "p4+p5+p6": ["p4", "p5", "p6"]}
    # block b has more P10-eligible drugs -> ranked first; HGNC ids stand in for D02 targets
    targets = {**{f"a{k}": ["T1"] for k in range(5)}, **{f"b{k}": [f"T{k}"] for k in range(12)},
               "a10": ["T1", "T2"], "c0": ["T3"]}
    resolve = {f"T{k}": f"HGNC:{k}" for k in range(20)}.get
    d02 = {f"HGNC:{k}" for k in range(20)}
    r = X.tahoe_select(sm, arms, targets, d02, resolve, min_p10_drugs=10, max_blocks=2)
    assert r["ranking"] == ["p4+p5+p6", "p1+p2+p3"] and r["chosen_blocks"] == ["p4+p5+p6"]
    assert "a10" not in r["p10_eligible_drugs"]  # two listed targets -> not single-target
    assert "c0" in r["p10_eligible_drugs"] and "c0" not in r["p10_drugs_selected"]  # no vehicle on p9
    r2 = X.tahoe_select(sm, arms, targets, d02, resolve, min_p10_drugs=15, max_blocks=2)
    assert r2["chosen_blocks"] == ["p4+p5+p6", "p1+p2+p3"] and r2["p10_distinct_targets_selected"] == 12
    # identical inputs in a different row order -> identical choice (no dependence on file order)
    sm_shuf, arms_shuf = sm.sample(frac=1, random_state=1), arms.sample(frac=1, random_state=2)
    r3 = X.tahoe_select(sm_shuf, arms_shuf, targets, d02, resolve, min_p10_drugs=15, max_blocks=2)
    assert {k: r3[k] for k in ("chosen_blocks", "plates", "p10_drugs_selected")} == \
           {k: r2[k] for k in ("chosen_blocks", "plates", "p10_drugs_selected")}
    # cell counts never change the choice (they are only reported)
    arms_low = arms.assign(n_cells=1)
    r4 = X.tahoe_select(sm, arms_low, targets, d02, resolve, min_p10_drugs=15, max_blocks=2)
    assert r4["plates"] == r2["plates"] and r4["arms_ge_min_cells"] == 0


def test_trailing_space_drug_names_are_normalized():
    sm = pd.DataFrame({"sample": ["s0", "s1"], "plate": ["p1", "p1"], "drug": ["Selinexor ", "DMSO_TF"],
                       "drugname_drugconc": ["[('Selinexor ', 0.5, 'uM')]", "[('DMSO_TF', 0.0, 'uM')]"]})
    out, _ = X.tahoe_arms(sm, pd.DataFrame({"sample": ["s0"], "cell_line_id": ["c"], "n_cells": [3]}))
    assert list(out["drug"]) == ["Selinexor", "DMSO_TF"] and list(out["is_vehicle"]) == [False, True]


def test_footer_design_and_boundary_file_selection(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"plate": ["plate4"] * 5 + ["plate4", "plate5"] + ["plate5"] * 3,
                             "x": list(range(10))}), p, row_group_size=5)
    d = X.footer_design(pq.ParquetFile(p).metadata, ("plate",))
    assert d["plate"] == {"plate4": 5, "plate4..plate5": 5} and d["plate_mixed_row_groups"] == 1
    fz = {"files": {"a": {"plate": {"plate4": 10}, "n_rows": 10, "bytes": 1},
                    "b": {"plate": {"plate4": 5, "plate4..plate5": 5}, "n_rows": 10, "bytes": 1},
                    "c": {"plate": {"plate5": 10}, "n_rows": 10, "bytes": 1}}}
    files, rs, ro = X.select_files(fz, ["plate5"])
    assert files == ["b", "c"] and rs == 10 and ro == 10  # boundary file kept whole; its rows counted apart
    assert X.file_plate_summary(fz)["boundary_files"] == 1


def _mtx(tmp_path, entries, n_feat, n_cell, field="integer"):
    p = tmp_path / "m.mtx.gz"
    with gzip.open(p, "wt") as f:
        f.write(f"%%MatrixMarket matrix coordinate {field} general\n%\n{n_feat} {n_cell} {len(entries)}\n")
        for r, c, v in entries:
            f.write(f"{r} {c} {v}\n")
    return p


def test_mtx_scan_integrality_and_gex_library(tmp_path):
    p = _mtx(tmp_path, [(1, 1, 3), (2, 1, 4), (3, 1, 7), (1, 2, 1), (3, 2, 2)], 3, 2)
    h = X.mtx_header(p)
    assert h == {"banner": "%%MatrixMarket matrix coordinate integer general", "field": "integer", "n_features": 3,
                 "n_cells": 2, "nnz": 5, "header_lines": 3}
    s = X.mtx_scan(p, h, row_is_gex=[True, True, False], chunksize=2)
    assert s["integral"] and s["non_negative"] and s["nnz_checked"] == 5
    assert list(s["umi_gex_per_cell"]) == [7, 1] and list(s["umi_other_per_cell"]) == [7, 2]
    assert list(s["detected_gex_per_cell"]) == [2, 1]
    p2 = _mtx(tmp_path, [(1, 1, 1.5), (2, 2, 1)], 2, 2, field="real")
    assert not X.mtx_scan(p2, X.mtx_header(p2))["integral"]
    p3 = _mtx(tmp_path, [(1, 1, 1)], 2, 2)
    with gzip.open(p3, "wt") as f:
        f.write("%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 1\n")
    with pytest.raises(ValueError, match="nnz"):
        X.mtx_scan(p3, X.mtx_header(p3))


def test_pair_arm_audit_requires_A_B_and_AB_at_min_cells():
    def cells(a, b, n):
        return [{"A": f"sg{a}a", "B": f"sg{b}b", "gene_A": a, "gene_B": b,
                 "target_A": "Non-Targeting" if a.startswith("NegCtrl") else "ENSG",
                 "target_B": "Non-Targeting" if b.startswith("NegCtrl") else "ENSG"}] * n

    ids = pd.DataFrame(cells("HMGCR", "NegCtrl1", 60) + cells("NegCtrl2", "FDPS", 55) + cells("HMGCR", "FDPS", 50)
                       + cells("FDPS_2", "NegCtrl3", 10) + cells("HUS1", "NegCtrl1", 49) + cells("HUS1", "FDPS", 80)
                       + cells("NegCtrl1", "NegCtrl2", 70) + cells("HMGCR", "HMGCR", 51))
    r = X._pair_arms(ids, 50)
    assert r["n_control_cells"] == 70
    assert r["single_gene_arms"] == {"FDPS": 65, "HMGCR": 60, "HUS1": 49}  # FDPS_2 merges into FDPS
    assert r["same_gene_dual_guide_arms"] == {"HMGCR": 51}
    audit = {(c["A"], c["B"]): c["complete_ge_min"] for c in r["combination_audit"]}
    assert audit == {("FDPS", "HMGCR"): True, ("FDPS", "HUS1"): False}  # HUS1 alone has 49 cells
    assert r["n_complete_combinations"] == 1


def test_multiplex_single_gene_arms_split_single_and_dual_guides():
    rows = ([{"gene": "DBR1", "type": "control_2"}] * 60 + [{"gene": "DBR1", "type": "1_2"}] * 55
            + [{"gene": "JUN", "type": "1_control"}] * 70 + [{"gene": "JUN", "type": "1_3"}] * 20
            + [{"gene": "Non-Targeting", "type": "control_posA"}] * 40)
    r = X._multiplex_arms(pd.DataFrame(rows), 50)
    assert r["n_control_cells"] == 40 and r["n_genes"] == 2 and r["gene_arms_ge_min"] == 2
    assert r["single_guide_gene_arms_ge_min"] == 2 and r["dual_guide_gene_arms_ge_min"] == 1
    assert r["genes_with_single_and_dual_ge_min"] == 1 and r["construct_arms_ge_min"] == 3


def test_identity_numeric_columns_normalized():
    s = pd.Series(["1", "1.0", "2", "0", None, "x"])
    assert list(X._num_str(s).fillna("NA")) == ["1", "1", "2", "0", "NA", "x"]


def test_tahoe_counts_check_detects_cls_marker_and_non_integers(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ok = tmp_path / "ok.parquet"
    pq.write_table(pa.table({"genes": [[0, 5, 7], [0, 5]], "expressions": [[-2.0, 3.0, 1.0], [-2.0, 9.0]],
                             "plate": ["plate1", "plate1"]}), ok)
    r = X.tahoe_counts_check([ok], {5, 7})
    assert r["integral"] and r["positive"] and r["cls_marker_rows"] == 2 and r["unknown_tokens"] == 0
    assert r["values_checked"] == 3 and r["plates"] == {"plate1": 2}
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"genes": [[0, 5, 9]], "expressions": [[-2.0, 0.5, 2.0]], "plate": ["plate1"]}), bad)
    r = X.tahoe_counts_check([bad], {5, 7})
    assert not r["integral"] and r["unknown_tokens"] == 1
