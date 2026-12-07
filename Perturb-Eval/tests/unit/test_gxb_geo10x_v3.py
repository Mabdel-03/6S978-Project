"""GX-b: cellranger-3 GEO importer (D08/D09) on tiny fixtures -> canonical store -> construct table.

Checks: guide-capture rows leave the matrix and the library size; integrality is enforced; duplicated coordinates
are refused; the three identity designs produce the declared perturbation/construct/strength columns; the canonical
store + construct table partition the kept cells; D09 strength makes one condition per guide; D08 exp6 pairs are
order-free with paired Ensembl IDs.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from perturb_eval.data.build import construct_table, library_crosscheck, map_features
from perturb_eval.data.csr_store import CSRStore, build_store
from perturb_eval.data.hgnc import HGNC
from perturb_eval.data.importers.geo10x_v3 import (gene_pair_columns, import_geo10x_v3, multiplex_columns,
                                                   single_guide_columns)

FIX = Path(__file__).resolve().parents[1] / "fixtures"
GENES = [("ENSG00000118217", "ATF6"), ("ENSG00000178607", "ERN1"), ("ENSG00000172071", "EIF2AK3"),
         ("ENSG00000100219", "XBP1"), ("ENSG00000105879", "CBLL1")]


def _gz(path: Path, text: str) -> Path:
    with gzip.open(path, "wt") as f:
        f.write(text)
    return path


def write_geo(tmp: Path, identities: list[dict], *, guide_rows=("sgATF6a", "sgNegCtrl1"), seed=0, values=None,
              n_extra_barcodes=3, dup=False, header_field="integer"):
    """features = GENES (+ guide-capture rows); cells = identity rows + barcodes without identity."""
    rng = np.random.default_rng(seed)
    feats = [f"{e}\t{s}\tGene Expression" for e, s in GENES] + [f"{g}\t{g}\tCRISPR Guide Capture" for g in guide_rows]
    bcs = [r["cell_barcode"] for r in identities] + [f"EXTRA{i}-1" for i in range(n_extra_barcodes)]
    m, n = len(feats), len(bcs)
    X = rng.poisson(2.0, size=(m, n)) if values is None else np.asarray(values)
    ent = [(i + 1, j + 1, int(X[i, j])) for j in range(n) for i in range(m) if X[i, j]]
    if dup:
        ent.append(ent[0])
    body = "".join(f"{a} {b} {c}\n" for a, b, c in ent)
    _gz(tmp / "matrix.mtx.gz", f"%%MatrixMarket matrix coordinate {header_field} general\n%meta\n{m} {n} {len(ent)}\n"
        + body)
    _gz(tmp / "features.tsv.gz", "\n".join(feats) + "\n")
    _gz(tmp / "barcodes.tsv.gz", "\n".join(bcs) + "\n")
    cols = sorted({k for r in identities for k in r})
    lines = [",".join(cols)] + [",".join(str(r.get(c, "")) for c in cols) for r in identities]
    _gz(tmp / "ident.csv.gz", "\n".join(lines) + "\n")
    return X, bcs


def _single_ids(n_per=60, gem=(1, 2)):
    ids = []
    k = 0
    for g in gem:
        for guide, n in (("sgATF6", n_per), ("sgERN1", n_per), ("sgNegCtrl1", 120), ("sgNegCtrl2", 30)):
            for _ in range(n):
                ids.append({"cell_barcode": f"C{k:05d}-{g}", "guide_identity": guide, "good_coverage": "True",
                            "number_of_cells": "1.0" if k % 2 else "1", "UMI_count": 40, "gemgroup": g})
                k += 1
    ids[0]["number_of_cells"] = "2"  # ambiguous: filtered
    ids[1]["good_coverage"] = "False"
    return ids


def test_design_column_parsers():
    assert single_guide_columns("sgATP5B", strength_from=None)["perturbation"] == "ATP5B"
    assert single_guide_columns("sgNegCtrl3", strength_from=None)["perturbation"] == "control"
    d = single_guide_columns("ALDOA_ALDOA_+_30077139.23-P1P2_06", strength_from="jost_sgrna")
    assert d["perturbation"] == "ALDOA" and d["strength"] == "ALDOA_p_30077139.23-P1P2_06" and "+" not in d["construct"]
    assert single_guide_columns("neg_ctrl_non-targeting_00028", strength_from="jost_sgrna")["perturbation"] == "control"
    p = gene_pair_columns({"A": "sgNegCtrl02093a", "B": "sgFDPSb", "gene_A": "NegCtrl02093", "gene_B": "FDPS",
                           "target_A": "Non-Targeting", "target_B": "ENSG00000160752"})
    assert p["perturbation"] == "FDPS" and p["perturbation_ensembl"] == "ENSG00000160752"
    ab = gene_pair_columns({"A": "sgHMGCRa", "B": "sgFDPSb", "gene_A": "HMGCR", "gene_B": "FDPS",
                            "target_A": "ENSG00000113161", "target_B": "ENSG00000160752"})
    ba = gene_pair_columns({"A": "sgFDPSb", "B": "sgHMGCRa", "gene_A": "FDPS", "gene_B": "HMGCR",
                            "target_A": "ENSG00000160752", "target_B": "ENSG00000113161"})
    assert ab == ba and ab["perturbation"] == "FDPS+HMGCR"
    assert ab["perturbation_ensembl"] == "ENSG00000160752+ENSG00000113161"
    assert gene_pair_columns({"A": "a", "B": "b", "gene_A": "NegCtrl1", "gene_B": "NegCtrl3", "target_A": "Non-Targeting",
                              "target_B": "Non-Targeting"})["perturbation"] == "control"
    assert gene_pair_columns({"A": "sgFDPS_2b", "B": "sgx", "gene_A": "FDPS_2", "gene_B": "NegCtrl1",
                              "target_A": "ENSG00000160752", "target_B": "Non-Targeting"})["perturbation"] == "FDPS"
    mx = multiplex_columns({"gene": "DBR1", "type": "control_2", "target": "ENSG00000138231",
                            "sgID_A": "NegCtrl4_posA", "sgID_B": "DBR1_+_1.23-P1P2_posB"})
    assert mx["construct"] == "DBR1|control_2" and mx["vector_kind"] == "single_guide"
    assert multiplex_columns({"gene": "DBR1", "type": "1_2", "target": "E"})["vector_kind"] == "dual_guide"
    assert multiplex_columns({"gene": "Non-Targeting", "type": "control_posA", "target": "Non-Targeting"})["perturbation"] == "control"


def test_import_drops_guide_rows_and_proves_integers(tmp_path):
    ids = _single_ids()
    X, bcs = write_geo(tmp_path, ids)
    rep = import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                           tmp_path / "ident.csv.gz", tmp_path / "imp.h5", design="single_guide",
                           gemgroup_map={1: "p1", 2: "p2"}, gemgroup_column="platform")
    assert rep["shape"] == [len(bcs), len(GENES)] and rep["n_non_gex_features_dropped"] == 2
    assert rep["non_gex_umi_total"] == int(X[len(GENES):].sum())
    import h5py

    from perturb_eval.data.csr_store import read_frame

    with h5py.File(tmp_path / "imp.h5") as f:
        obs, _ = read_frame(f["obs"])
        tot = obs["total_counts"]
        assert np.array_equal(tot, X[:len(GENES)].sum(0))  # library = Gene Expression rows only
        assert list(obs["platform"][:3]) == ["p1"] * 3
        assert obs["number_of_cells"][1] == 1 and obs["number_of_cells"][0] == 2  # '1.0' and '1' both -> 1
        assert not obs["has_identity"][-1]


def test_import_refuses_non_integer_and_duplicates(tmp_path):
    ids = _single_ids(n_per=2)
    write_geo(tmp_path, ids, header_field="real")
    with pytest.raises(ValueError, match="coordinate integer"):
        import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                         tmp_path / "ident.csv.gz", tmp_path / "x.h5", design="single_guide")
    write_geo(tmp_path, ids, dup=True)
    with pytest.raises(ValueError, match="duplicated"):
        import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                         tmp_path / "ident.csv.gz", tmp_path / "x.h5", design="single_guide")


def _fmt_single(**kw):
    base = {"x": {"location": "X"}, "library_size": {"column": "total_counts"}, "construct": "construct",
            "target_symbol": "perturbation", "guide": "guide_identity", "batch": "gemgroup",
            "control": {"column": "perturbation", "equals": "control"}, "var_id": "_index",
            "var_symbol": "gene_symbol", "sort_cols": ["platform", "construct"], "context_columns": ["platform"],
            "intervention_kind": "crispri",
            "cell_filters": [{"column": "has_identity", "op": "equals", "value": True},
                             {"column": "good_coverage", "op": "equals", "value": True},
                             {"column": "number_of_cells", "op": "equals", "value": 1}]}
    base.update(kw)
    return base


def test_store_and_constructs_partition_platform_contexts(tmp_path):
    ids = _single_ids()
    write_geo(tmp_path, ids)
    import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                     tmp_path / "ident.csv.gz", tmp_path / "imp.h5", design="single_guide",
                     gemgroup_map={1: "p1", 2: "p2"}, gemgroup_column="platform")
    fmt = _fmt_single()
    man = build_store(tmp_path / "imp.h5", tmp_path / "store", source_id="DX", source_sha256="x",
                      sort_cols=fmt["sort_cols"], cell_filters=fmt["cell_filters"], scratch_root=tmp_path)
    assert man["n_cells"] == len(ids) - 2 and man["integral_nonnegative_proven"]
    st = CSRStore(tmp_path / "store")
    hg = HGNC(FIX / "hgnc_mini.tsv")
    feats = map_features(st.var, fmt, hg, st.manifest["var_index"])
    c = construct_table(st, fmt, {"cell_line": "K562", "screen": "x"}, "DX", "f", hg, feats)
    assert int(c.n_cells.sum()) == man["n_cells"]
    assert c.context_key.nunique() == 2  # one context per platform: platform-matched controls
    tr = c[~c.is_control]
    assert set(tr.intervention_key) == {"crispri:HGNC:1", "crispri:HGNC:2"}
    assert (tr.matched_control_cells >= 100).all() and tr.qc_pass.all()
    assert library_crosscheck(st, fmt)["passes"]


def test_titration_strength_makes_one_condition_per_guide(tmp_path):
    ids, k = [], 0
    for guide, n in (("ATF6_ATF6_+_1.23-P1P2_00", 60), ("ATF6_ATF6_+_1.23-P1P2_05", 55),
                     ("ERN1_ERN1_-_2.23-P1_00", 52), ("neg_ctrl_non-targeting_00001", 150)):
        for _ in range(n):
            ids.append({"cell_barcode": f"C{k:05d}-1", "guide_identity": guide, "good_coverage": "True",
                        "number_of_cells": "1"})
            k += 1
    write_geo(tmp_path, ids, guide_rows=())
    import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                     tmp_path / "ident.csv.gz", tmp_path / "imp.h5", design="single_guide",
                     strength_from="jost_sgrna")
    fmt = _fmt_single(strength="strength", sort_cols=["construct"], context_columns=[])
    build_store(tmp_path / "imp.h5", tmp_path / "store", source_id="DX", source_sha256="x",
                sort_cols=fmt["sort_cols"], cell_filters=fmt["cell_filters"], scratch_root=tmp_path)
    st = CSRStore(tmp_path / "store")
    hg = HGNC(FIX / "hgnc_mini.tsv")
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "f", hg,
                        map_features(st.var, fmt, hg, st.manifest["var_index"]))
    tr = c[~c.is_control]
    assert sorted(tr.intervention_key) == ["crispri:HGNC:1#ATF6_p_1.23-P1P2_00", "crispri:HGNC:1#ATF6_p_1.23-P1P2_05",
                                           "crispri:HGNC:2#ERN1_-_2.23-P1_00"]
    assert tr.primary_construct.all() and (tr.hgnc_id.isin(["HGNC:1", "HGNC:2"])).all()
    assert not any("+" in k.split("#")[1] for k in tr.intervention_key)


def test_gene_pairs_are_order_free_with_ensembl(tmp_path):
    ids, k = [], 0
    arms = [(("sgATF6a", "ATF6", "ENSG00000118217"), ("sgNegCtrl1a", "NegCtrl1", "Non-Targeting"), 60),
            (("sgNegCtrl1a", "NegCtrl1", "Non-Targeting"), ("sgERN1b", "ERN1", "ENSG00000178607"), 55),
            (("sgATF6a", "ATF6", "ENSG00000118217"), ("sgERN1b", "ERN1", "ENSG00000178607"), 30),
            (("sgERN1b", "ERN1", "ENSG00000178607"), ("sgATF6a", "ATF6", "ENSG00000118217"), 30),
            (("sgNegCtrl1a", "NegCtrl1", "Non-Targeting"), ("sgNegCtrl2b", "NegCtrl2", "Non-Targeting"), 120)]
    for (ga, sa, ea), (gb, sb, eb), n in arms:
        for _ in range(n):
            ids.append({"cell_barcode": f"C{k:05d}-1", "guide_identity": f"x|y", "A": ga, "B": gb, "gene_A": sa,
                        "gene_B": sb, "target_A": ea, "target_B": eb, "good_coverage": "True",
                        "number_of_cells": "1"})
            k += 1
    write_geo(tmp_path, ids)
    import_geo10x_v3(tmp_path / "matrix.mtx.gz", tmp_path / "barcodes.tsv.gz", tmp_path / "features.tsv.gz",
                     tmp_path / "ident.csv.gz", tmp_path / "imp.h5", design="gene_pair")
    fmt = _fmt_single(target_combination={"column": "perturbation", "sep": "+",
                                          "ensembl_column": "perturbation_ensembl"},
                      guide="guide_pair", sort_cols=["construct", "guide_pair"], context_columns=[])
    del fmt["target_symbol"]
    build_store(tmp_path / "imp.h5", tmp_path / "store", source_id="DX", source_sha256="x",
                sort_cols=fmt["sort_cols"], cell_filters=fmt["cell_filters"], scratch_root=tmp_path)
    st = CSRStore(tmp_path / "store")
    hg = HGNC(FIX / "hgnc_mini.tsv")
    c = construct_table(st, fmt, {"cell_line": "K562"}, "DX", "f", hg,
                        map_features(st.var, fmt, hg, st.manifest["var_index"]))
    pair = c[c.intervention_key == "crispri:HGNC:1+crispri:HGNC:2"]
    assert len(pair) == 1 and int(pair.n_cells.iloc[0]) == 60 and pair.qc_pass.iloc[0]  # both orientations merged
    assert set(c.loc[~c.is_control, "how"]) == {"ensembl"}
