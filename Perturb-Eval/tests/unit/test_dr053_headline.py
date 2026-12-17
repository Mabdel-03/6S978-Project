"""DR-053 headline eligibility: the Kish formula; the verdicts of DR-053 §5 reproduce from the recorded train/dev
counts; test rows are never read; the cluster rule equals the task builders' gold cluster_id; the rules are frozen
with the final freeze and share the registry's estimability minimum."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from perturb_eval.analysis import headline as H

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "dr053_class_counts.json"
RULES = H.load_rules()


# --------------------------------------------------------------------------------------------------- the formula
def test_kish_effective_clusters():
    assert H.kish_effective([5, 5, 5, 5]) == pytest.approx(4.0)  # equal clusters: K_eff = K
    assert H.kish_effective([12]) == pytest.approx(1.0)
    assert H.kish_effective([3, 1]) == pytest.approx(16 / 10)
    assert H.kish_effective([0, 0, 4, 4]) == pytest.approx(2.0)  # empty clusters do not count
    assert H.kish_effective([]) == 0.0
    # one dominant cluster pulls K_eff far below the distinct count
    assert H.kish_effective([100] + [1] * 49) < 3 < 50


def test_class_cluster_stats_counts_determinate_labels_only():
    labels = ["up", "up", "down", "unresolved", "equivalent_mean", "ineligible", "up"]
    clusters = ["a", "b", "a", "c", "c", "d", "a"]
    st = H.class_cluster_stats(labels, clusters)
    assert st["n_rows"] == 7 and st["n_determinate"] == 5
    up = st["classes"]["up"]
    assert up["n"] == 3 and up["clusters"] == 2 and up["kish_eff_clusters"] == pytest.approx(9 / 5)
    assert up["top_cluster_share"] == pytest.approx(2 / 3) and up["share"] == pytest.approx(3 / 5)
    assert st["n_clusters_any"] == 3  # d carries only a non-determinate label


# -------------------------------------------------------------------------------------- DR-053 §5 reproduction
# (share verdict, Kish verdict, distinct-cluster verdict, readout headline) as tabulated in DR-053 §5
S5 = {"P03/D02": (False, True, True, True), "P03/D03": (False, True, True, True),
      "P03/D04": (False, True, True, True), "P03/D05": (False, False, False, False),
      "P03/D06": (True, False, True, False), "P03/D08": (False, False, True, False),
      "P03/D09": (False, False, False, False), "P07/D08": (False, False, False, False),
      "P08/D08": (False, False, False, False), "P06/D11/label_c015": (False, False, True, False),
      "P09/D11": (True, True, True, True), "P09t/D09": (False, False, False, False)}


@pytest.mark.parametrize("cell", sorted(S5))
def test_s5_verdicts_reproduce_from_recorded_counts(cell):
    rec = json.loads(FIX.read_text())[cell]
    v = H.verdict(rec, RULES)
    share, kish, distinct, readout = S5[cell]
    assert v["class_balance"]["balanced"] is share
    assert v["count"]["count_sufficient"] is kish
    assert v["count"]["distinct_sufficient_descriptor"] is distinct
    assert v["direction_readout_headline"] is readout


def test_s5_headline_set_under_option_a():
    d = json.loads(FIX.read_text())
    got = sorted(c for c in S5 if H.verdict(d[c], RULES)["count"]["count_sufficient"])
    assert got == ["P03/D02", "P03/D03", "P03/D04", "P09/D11"]
    # D06 is the cell the share rule admitted and the count rule does not: its binding class is down (K_eff 25.5)
    v = H.verdict(d["P03/D06"], RULES)["count"]
    assert v["binding_class"] == "down" and v["min_kish_eff_clusters"] == pytest.approx(25.5, abs=0.05)


# ------------------------------------------------------------------------------------------- end-to-end build
def _root(tmp_path: Path, test_rows: bool) -> Path:
    tabs = tmp_path / "canonical" / "D02" / "_tables"
    tabs.mkdir(parents=True)
    n = 40
    cons = pd.DataFrame({"condition_id": [f"c{i}" for i in range(n)] + ["ctl", "cab"],
                         "intervention_key": [f"crispri:HGNC:{i + 1}" for i in range(n)]
                         + ["control:NT", "crispri:HGNC:1+crispri:HGNC:2"],
                         "hgnc_id": [f"HGNC:{i + 1}" for i in range(n)] + [None, "HGNC:2+HGNC:1"],
                         "is_control": [False] * n + [True, False]})
    cons.to_parquet(tabs / "store.constructs.parquet")
    rows = []
    for i in range(n):  # 40 targets, each with one up, one down, one equivalent train label: K_eff 40 per class
        for k, lab in enumerate(("up", "down", "equivalent_mean")):
            rows.append({"profile": "G01", "partition": "train" if i % 2 else "dev", "condition_id": f"c{i}",
                         "gene": f"g{k}", "eligible": True, "label_e010": lab})
    rows.append({"profile": "G01", "partition": "train", "condition_id": "cab", "gene": "g0", "eligible": True,
                 "label_e010": "up"})  # a combination arm: P03 does not build it
    rows.append({"profile": "G02", "partition": "train", "condition_id": "c0", "gene": "g9", "eligible": True,
                 "label_e010": "down"})  # another profile
    if test_rows:  # test rows that would flip the verdict if they were read: 600 'up' labels in ONE cluster
        rows += [{"profile": "G01", "partition": "test", "condition_id": "c0", "gene": f"t{j}", "eligible": True,
                  "label_e010": "up"} for j in range(600)]
    lab = tmp_path / "derived" / "labels" / "v0.1.0" / "D02"
    lab.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(lab / "store.parquet")
    pd.DataFrame({"partition": ["test"], "x": [1]}).to_parquet(lab / "store.programs.parquet")  # excluded suffix
    return tmp_path


def _rules_one_cell():
    return {**RULES, "cells": {"P03/D02": RULES["cells"]["P03/D02"]}}


def test_build_never_reads_test_rows(tmp_path, monkeypatch):
    seen = []
    orig = pd.read_parquet

    def spy(path, *a, **kw):
        if "derived" in str(path):
            seen.append(kw.get("filters"))
        return orig(path, *a, **kw)
    monkeypatch.setattr(pd, "read_parquet", spy)
    with_test = H.build(_root(tmp_path / "a", True), _rules_one_cell(), rules_path=H.RULES)
    without = H.build(_root(tmp_path / "b", False), _rules_one_cell(), rules_path=H.RULES)
    assert seen and all(f == [("partition", "in", ["train", "dev"])] for f in seen)
    assert with_test["cells"] == without["cells"]
    c = with_test["cells"]["P03/D02"]
    assert c["n_determinate"] == 120 and c["status"] == "assessed"  # the combination arm and G02 row are not counted
    assert {k: round(v["kish_eff_clusters"], 6) for k, v in c["classes"].items()} == \
        {"up": 40.0, "down": 40.0, "equivalent_mean": 40.0}
    assert c["headline_eligible"] and c["direction_readout_headline"]
    assert c["class_balance"]["balanced"]


def test_unmapped_condition_makes_the_cell_not_assessable(tmp_path):
    root = _root(tmp_path, False)
    p = root / "derived" / "labels" / "v0.1.0" / "D02" / "store.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "condition_id"] = "no_such_condition"
    df.to_parquet(p)
    c = H.build(root, _rules_one_cell(), rules_path=H.RULES)["cells"]["P03/D02"]
    assert c["status"] == "not_assessable" and c["unmapped_rows"] == 1 and not c["headline_eligible"]


def test_build_is_byte_identical(tmp_path):
    root = _root(tmp_path, True)
    a = H.write(H.build(root, _rules_one_cell(), rules_path=H.RULES), tmp_path / "a.json")
    b = H.write(H.build(root, _rules_one_cell(), rules_path=H.RULES), tmp_path / "b.json")
    assert a == b and (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


# --------------------------------------------------------------------------- cluster rule == builder cluster_id
def test_cluster_rule_equals_p03_builder_genetic_and_chemical():
    from test_g4_p03 import _inputs

    from perturb_eval.tasks.measured import public_p03

    cons, panels, asset = _inputs()
    recs = public_p03("D02", "K562_gwps", panels, cons, lambda c, g: asset, lambda h: None)
    row = next(cons.itertuples(index=False))
    assert {r.meta["cluster_id"] for r in recs} == {H.condition_cluster(row)} == {"HGNC:791"}

    chem = cons.assign(condition_id="D06:x:chem", intervention_key="chemical:compound:dex",
                       hgnc_id=None, compound_id="compound:dex", dose_value=100.0)
    recs = public_p03("D06", "sciplex", panels.assign(condition_id="D06:x:chem"), chem, lambda c, g: asset,
                      lambda h: None)
    assert {r.meta["cluster_id"] for r in recs} == {H.condition_cluster(next(chem.itertuples(index=False)))} \
        == {"dex"}


@pytest.mark.parametrize("fam", ["P07", "P08"])
def test_cluster_rule_equals_combination_builder(fam):
    from test_g4_p07_p08 import CONS, _build

    recs, _ = _build(fam)
    assert {r.meta["cluster_id"] for r in recs} == {H.condition_cluster(CONS["ab"])} == {"HGNC:1+HGNC:2"}


def test_cluster_rule_is_order_free_for_combination_rows():
    class R:
        intervention_key, hgnc_id = "crispra:HGNC:2+crispra:HGNC:1", "HGNC:2+HGNC:1"
    assert H.condition_cluster(R()) == "HGNC:1+HGNC:2"


def test_cluster_rule_equals_p06_builder_scored_arm():
    from test_g4_p06 import _Row, _build

    recs, _ = _build("both_hidden")
    assert {r.meta["cluster_id"] for r in recs} == {H.condition_cluster(_Row())} == {"HGNC:791"}


def test_p09_cluster_is_the_compound_id_column_as_the_builder_uses_it():
    import hashlib

    from perturb_eval.tasks.dose_tasks import public_p09

    genes = [f"HGNC:{i}" for i in range(300, 348)]
    parts = {10.0: "train", 100.0: "test", 1000.0: "test", 10000.0: "train"}
    doses = json.dumps({str(d): {"condition_id": f"c{int(d)}", "node": f"n{int(d)}", "partition": p}
                        for d, p in parts.items()}, sort_keys=True)
    pan = pd.DataFrame({"profile": "G08i", "partition": "test", "compound_id": "CHEM:dex",
                        "context_key": "cell_line=A549|screen=sciplex3|species=human|time=24.0", "source_id": "D06",
                        "store": "s", "series_complete": True, "doses": doses, "gene": genes,
                        "pool": "expression_stratified", "rank": range(48)})

    class _R:
        def __init__(self, c):
            self.control_group = f"plate{c}+plate9"

    def asset_of(c, g):
        return {"handle": "ctrl-" + hashlib.sha256(g.encode()).hexdigest()[:12], "gene_universe_sha256": "a" * 64,
                "sha256": hashlib.sha256(g.encode()).hexdigest(), "n_cells": 50}
    recs, _ = public_p09(pan, lambda c: _R(c), asset_of,
                         lambda p, c: {"handle": "sup-" + hashlib.sha256(c.encode()).hexdigest()[:12],
                                       "sha256": "c" * 64, "n_cells": 60}, symbol_of=lambda h: "SYM" + h[5:])
    assert {r.meta["cluster_id"] for r in recs} == {"CHEM:dex"}
    assert RULES["cells"]["P09/D11"]["cluster"] == {"column": "compound_id"}
    assert RULES["cells"]["P09/D06"]["cluster"] == {"column": "compound_id"}


# --------------------------------------------------------------------------------------------- frozen rules
def test_rules_threshold_is_the_registry_minimum_and_rules_are_frozen():
    from perturb_eval.analysis.primary import MIN_CLUSTERS
    from perturb_eval.runs.freeze import GLOBAL_CONFIGS, config_hashes

    assert RULES["count_criterion"]["min_effective_clusters"] == MIN_CLUSTERS == 30
    assert RULES["scope"] == "all_sources" and RULES["partitions_read"] == ["train", "dev"]
    assert "runs/headline_rules.yaml" in GLOBAL_CONFIGS and config_hashes()["runs/headline_rules.yaml"]
    for cid, spec in RULES["cells"].items():
        assert cid == f"{spec['family']}/{spec['source']}"
        assert spec["family"] == "P03" or spec.get("combinations") != "exclude"
        if spec["family"] == "P03":
            assert spec["combinations"] == "exclude"  # P03 never builds combination arms (DR-015)
        if spec["family"] == "P07":
            assert spec["combinations"] == "only"
