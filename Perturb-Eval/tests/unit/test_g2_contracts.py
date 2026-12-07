"""G2 construction contracts on tiny fixtures: T-D02, T-D03, T-D04, T-L01, T-L02, PerturbQA importer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from perturb_eval.data.controls import Arm, UnmatchedControl, match_controls
from perturb_eval.data.hgnc import HGNC, strip_ensembl_version
from perturb_eval.data.interventions import UnresolvedTarget, chemical, genetic, split_combo
from perturb_eval.data.lineage import LineageGraph, check_split_respects_lineage
from perturb_eval.data.normalize import delta, log1p_tp10k, mean_log1p_tp10k
from perturb_eval.schemas.enums import EffectScale

FIX = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture(scope="module")
def hgnc():
    return HGNC(FIX / "hgnc_mini.tsv")


# ---------------------------------------------------------------- T-D02 count/scale sentinel
def test_TD02_log1p_tp10k_known_counts_and_not_log2fc():
    ctrl = np.array([[0, 10, 90], [10, 10, 80]], dtype=float)  # libs 100, 100
    pert = np.array([[0, 30, 70], [0, 50, 50]], dtype=float)
    lib_c, lib_p = ctrl.sum(1), pert.sum(1)
    z = log1p_tp10k(ctrl, lib_c)
    assert z[0, 1] == pytest.approx(math.log(1 + 1e4 * 10 / 100))
    m_c = mean_log1p_tp10k(ctrl, lib_c)
    m_p = mean_log1p_tp10k(pert, lib_p)
    d, scale = delta(m_p, m_c)
    assert scale is EffectScale.mean_log1p_tp10k_delta
    exp_g1 = (math.log1p(3000) + math.log1p(5000)) / 2 - (math.log1p(1000) + math.log1p(1000)) / 2
    assert d[1] == pytest.approx(exp_g1)
    log2fc = math.log2(((30 + 50) / 2) / ((10 + 10) / 2))
    assert abs(d[1] - log2fc) > 0.1  # the declared endpoint is not a log2 fold change
    with pytest.raises(ValueError):
        log1p_tp10k(ctrl, np.array([100.0, 0.0]))


# ---------------------------------------------------------------- T-D03 matched-control enforcement
def test_TD03_unrelated_control_rejected():
    t = Arm("t", "f1", {"cell_line": "K562", "protocol": "crispri", "species": "human"}, False, 120)
    unrelated_line = Arm("c1", "f1", {"cell_line": "RPE1", "protocol": "crispri", "species": "human"}, True, 5000)
    other_file = Arm("c2", "f2", {"cell_line": "K562", "protocol": "crispri", "species": "human"}, True, 5000)
    with pytest.raises(UnmatchedControl):
        match_controls(t, [unrelated_line, other_file])
    good = Arm("c3", "f1", {"cell_line": "K562", "protocol": "crispri", "species": "human"}, True, 5000)
    assert [a.arm_id for a in match_controls(t, [unrelated_line, other_file, good])] == ["c3"]
    # sci-Plex3: plate is a matching key
    tp = Arm("tp", "s", {"cell_line": "A549", "protocol": "chem", "species": "human"}, False, 80, {"plate": "P1"})
    cp = Arm("cp", "s", {"cell_line": "A549", "protocol": "chem", "species": "human"}, True, 400, {"plate": "P2"})
    with pytest.raises(UnmatchedControl):
        match_controls(tp, [cp], match_keys=("plate",))
    small = Arm("cs", "f1", {"cell_line": "K562", "protocol": "crispri", "species": "human"}, True, 40)
    with pytest.raises(UnmatchedControl, match="< 100"):
        match_controls(t, [small])


# ---------------------------------------------------------------- T-D04 modality preservation
def test_TD04_modalities_stay_distinct(hgnc):
    keys = {genetic("crispri", ["ATF6"], hgnc).key(), genetic("crispra", ["ATF6"], hgnc).key(),
            genetic("knockout", ["ATF6"], hgnc).key(), genetic("crispri", ["ATF6"], hgnc, strength="g2").key(),
            chemical("tunicamycin", 1.0, "uM").key(), chemical("tunicamycin", 10.0, "uM").key()}
    assert len(keys) == 6
    with pytest.raises(ValueError):
        genetic("chemical", ["ATF6"], hgnc)
    with pytest.raises(ValueError):
        chemical("tunicamycin", None, None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- T-L02 canonical interventions
def test_TL02_aliases_and_reordered_combinations_collapse(hgnc):
    a = genetic("crispra", split_combo("ERN1_EIF2AK3"), hgnc)
    b = genetic("crispra", split_combo("PERK+IRE1"), hgnc)  # aliases, reversed order
    assert a.key() == b.key() and a.order == 2
    assert genetic("crispri", ["XBP2"], hgnc).key() == genetic("crispri", ["XBP1"], hgnc).key()  # previous symbol
    assert genetic("crispri", ["ENSG00000118217.15"], hgnc).key() == genetic("crispri", ["ATF6"], hgnc).key()
    assert strip_ensembl_version("ENSG00000118217.15") == "ENSG00000118217"
    with pytest.raises(UnresolvedTarget, match="ambiguous"):
        genetic("crispri", ["SHARED"], hgnc)  # alias shared by two approved genes: never silently resolved
    with pytest.raises(UnresolvedTarget):
        genetic("crispri", ["OLDSYM"], hgnc)  # withdrawn
    assert genetic("crispri", ["non-targeting"], hgnc).is_control


# ---------------------------------------------------------------- T-L01 lineage copies
def test_TL01_copies_derived_rows_and_readthrough_share_a_group(hgnc):
    g = LineageGraph()
    atf6 = genetic("crispri", ["ATF6"], hgnc).key()
    g.add(f"D02:K562_gwps:{atf6}")
    g.link(f"D02:K562_gwps:{atf6}", f"D02s:scperturb_gwps:{atf6}", "hard", "reprocessed copy")
    g.link(f"D02:K562_gwps:{atf6}", "D01:k562:pert:ATF6", "hard", "derived QA rows")
    g.link(f"D02:K562_gwps:{atf6}", f"D02:K562_essential:{atf6}", "soft", "near-replicate screen")
    rt = hgnc.approved["ATF6-ERN1"]
    assert hgnc.readthrough_constituents(rt) == ["ATF6", "ERN1"]
    ern1 = genetic("crispri", ["ERN1"], hgnc).key()
    g.link("D01:k562:pert:ATF6-ERN1", "D01:k562:pert:ATF6", "hard", "readthrough constituent")
    g.link("D01:k562:pert:ATF6-ERN1", f"D02:K562_gwps:{ern1}", "hard", "readthrough constituent")
    groups = g.groups()
    big = max(groups.values(), key=len)
    assert "D01:k562:pert:ATF6" in big and f"D02s:scperturb_gwps:{atf6}" in big and f"D02:K562_gwps:{ern1}" in big
    assert f"D02:K562_essential:{atf6}" not in big  # soft link is not merged unless hardened
    assert f"D02:K562_essential:{atf6}" in max(g.groups(harden_soft=True).values(), key=len)
    bad = {f"D02:K562_gwps:{atf6}": "train", "D01:k562:pert:ATF6": "test"}
    assert check_split_respects_lineage(bad, g)
    good = {f"D02:K562_gwps:{atf6}": "test", "D01:k562:pert:ATF6": "test"}
    assert not check_split_respects_lineage(good, g)
    assert g.digest() == g.digest()


# ---------------------------------------------------------------- T-D01 importer logic on a synthetic subset
def test_TD01_importer_preserves_rows_and_shards(tmp_path):
    from perturb_eval.data.importers import perturbqa as pq

    lines = ["pert,gene,label,split"] + [f"P{i // 40},G{i},{i % 2},{'test' if i < 70 else 'train'}"
                                         for i in range(100)]
    (tmp_path / "k562-de.csv").write_text("\n".join(lines) + "\n")
    rows = pq.read_rows(tmp_path, "k562", "de")
    assert len(rows) == 100 and rows[0].legacy_id == "k562-de:1" and rows[0].label == "0"
    sh = pq.shard_plan(rows)
    # P0 has 40 test rows -> 2 shards; P1 has 30 test rows -> 1 shard
    assert [(s["pert"], s["shard_index"], len(s["legacy_ids"])) for s in sh] == [("P0", 0, 32), ("P0", 1, 8),
                                                                                 ("P1", 0, 30)]
    (tmp_path / "bad-de.csv").write_text("pert,gene,label,split\nA,B,2,test\n")
    with pytest.raises(pq.InventoryMismatch):
        pq.read_rows(tmp_path, "bad", "de")


def test_receipt_merge_keeps_first_acquisition_and_refuses_new_content(tmp_path):
    from perturb_eval.data.sources import SourceHardStop, _merge_receipt

    p = tmp_path / "R__x.json"
    first = _merge_receipt(p, {"sha256": "a" * 64, "acquired_utc": "2026-12-06T00:00:00Z", "checks": {"bytes": True}})
    again = _merge_receipt(p, {"sha256": "a" * 64, "reverified_utc": "2026-12-07T00:00:00Z", "checks": {"bytes": True}})
    assert again["acquired_utc"] == first["acquired_utc"] and len(again["reverifications"]) == 1
    with pytest.raises(SourceHardStop):
        _merge_receipt(p, {"sha256": "b" * 64, "acquired_utc": "2026-12-08T00:00:00Z"})
