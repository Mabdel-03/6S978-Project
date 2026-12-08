"""G7 DGN matrix (DR-040): view pairing with unpaired counts, think/nothink pairing, strata, abstention."""

from __future__ import annotations

import pytest

from perturb_eval.analysis import dgn_matrix as D
from perturb_eval.analysis.aggregate import QRow


def _r(system, fam, view, ep, gold, label, *, parent, cluster, kind="class_choice", strata=None, classes=None,
       draw=0, q="q01"):
    return QRow(system=system, draw=draw, family=fam, view=view, partition="dev", episode_id=ep, query_id=q,
                kind=kind, readout="r", cluster=cluster, strata=strata or {}, eligible=True, qstatus="scored",
                estatus="ok", correct=float(label == gold), label=label, gold=gold, probs=None,
                classes=classes or ["A", "B", "insufficient_evidence"], parent=parent)


def test_view_pairs_report_unpaired_and_flag_incomplete():
    full = [_r("s", "I02", "full", f"f{i}", "A", "A", parent=f"p{i}", cluster=f"c{i}") for i in range(10)]
    ev = [_r("s", "I02", "evidence_only", f"e{i}", "A", "A" if i < 5 else "B", parent=f"p{i}", cluster=f"c{i}")
          for i in range(9)]  # p9 has no evidence_only row
    out = D.system_dgn(full + ev, 0, 200, 1)
    c = out["DGN02"]["I02:full-evidence_only"]
    assert c["n_pairs"] == 9 and c["unpaired"] == {"only_first": 1, "only_second": 0} and c["incomplete_pairs"]
    assert c["estimate"] == pytest.approx(1.0 - 5 / 9) and c["flip_rate"] == pytest.approx(4 / 9)
    assert c["predicted_second"] == {"A": 5, "B": 4}


def test_think_pairs_match_on_episode_and_query():
    th = [_r("qwen3_8b_think", "S02", "none", f"e{i}", "A", "A", parent=f"e{i}", cluster=f"c{i}",
             kind="synthetic_choice") for i in range(6)]
    nt = [_r("qwen3_8b_nothink", "S02", "none", f"e{i}", "A", "B" if i % 2 else "A", parent=f"e{i}",
             cluster=f"c{i}", kind="synthetic_choice") for i in range(6)]
    rows = {"qwen3_8b_think": th, "qwen3_8b_nothink": nt}
    orig = D.rows_from_receipt
    try:
        D.rows_from_receipt = lambda rd, root, cache: (rows[str(rd)], {})
        mx = D.build({"systems": {s: {"receipts_used": [s]} for s in rows}}, root=None, b=200, seed=1)
    finally:
        D.rows_from_receipt = orig
    c = mx["DGN09"]["qwen3_8b_think-qwen3_8b_nothink"]["all"]
    assert c["n_pairs"] == 6 and c["estimate"] == pytest.approx(0.5)
    assert set(mx["DGN09"]["qwen3_8b_think-qwen3_8b_nothink"]["by_family"]) == {"S02"}


def test_strata_and_abstention():
    rows = []
    for i in range(8):
        ident = "not_identifiable" if i < 4 else "identifiable_unique"
        gold = "not_identifiable" if i < 4 else "identifiable"
        lab = gold if i in (0, 1, 4) else ("not_identifiable" if i >= 4 else "identifiable")
        rows.append(_r("s", "S03", "none", f"e{i}", gold, lab, parent=f"e{i}", cluster=f"t{i}",
                       kind="synthetic_choice", strata={"identifiability": ident},
                       classes=["identifiable", "not_identifiable"]))
    out = D.system_dgn(rows, 0, 200, 1)["DGN12"]["S03"]
    assert out["identifiability"]["not_identifiable"]["accuracy"] == 0.5
    assert out["abstention"] == {"n_underdetermined": 4, "appropriate_abstention": 0.5,
                                 "n_identifiable_with_abstain_option": 4, "false_abstention": 0.75}


def test_dgn01_legacy_views_pair_on_the_perturbqa_row_not_the_view_specific_parent():
    """P01 parents are per (legacy shard, view): DGN01 pairs one PerturbQA row under both views (pilot 2026-12-07
    paired 0 of 1,715 rows before P01/P02 joined the unit-keyed families)."""
    from perturb_eval.analysis.aggregate import pair_key_of

    g = {"provenance": {"split_profile": "G00"}}
    rows = []
    for i in range(6):
        gq = {"experimental_units": [f"hepg2-de:{1000 + i}"], "strata": {}}
        for view, parent, lab in (("baseline_profile", "pB", "de"), ("metadata_only", "pM", "de" if i < 3 else "not_de")):
            ep = {"task_family": "P01", "episode_id": f"e{view}", "parent_episode_id": parent}
            r = _r("s", "P01", view, f"e{view}", "de", lab, parent=parent, cluster="hepg2:ACTR8",
                   q=f"q{i + 1:02d}", classes=["de", "not_de"])
            r.pair_key = pair_key_of(ep, g, gq)
            rows.append(r)
    assert rows[0].pair_key == "P01|G00|hepg2-de:1000" and rows[0].parent != rows[1].parent
    c = D.system_dgn(rows, 0, 200, 1)["DGN01"]["P01:baseline_profile-metadata_only"]
    assert c["n_pairs"] == 6 and c["unpaired"] == {"only_first": 0, "only_second": 0}
    assert c["flip_rate"] == pytest.approx(0.5)


def test_a_view_with_no_rows_is_absent_not_zero_pairs():
    c = D.contrast([], {"only_first": 12, "only_second": 0}, "accuracy", 10, 1)
    assert c["status"] == "view_absent:second" and not c["incomplete_pairs"] and "estimate" not in c
    assert D.contrast([], {"only_first": 0, "only_second": 3}, "accuracy", 10, 1)["status"] == "view_absent:first"
    assert D.contrast([], {"only_first": 0, "only_second": 0}, "accuracy", 10, 1)["status"] == "no_pairs"
