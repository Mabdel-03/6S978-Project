"""Split builder on synthetic construct tables spanning every source kind (genetic singles/combos, multi-context,
chemical doses): units, all profiles, audits clean, G04/G05/G06/G08 semantics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from perturb_eval.data.hgnc import HGNC
from perturb_eval.data.lineage_build import build_material_lineage, build_target_identity
from perturb_eval.splits.build import build_all, load_profiles, units_from_tables

FIX = Path(__file__).resolve().parents[1] / "fixtures"
COLS = ["construct", "intervention_key", "hgnc_id", "target_symbol_src", "is_control", "context_key", "qc_pass",
        "compound_id", "dose_value", "dose_unit"]


def _t(rows):
    return pd.DataFrame([dict(zip(COLS, r)) for r in rows])


def _g(i, ctx, kind="crispri"):
    return (f"g{i}", f"{kind}:HGNC:{i}", f"HGNC:{i}", f"G{i}", False, ctx, True, None, None, None)


@pytest.fixture()
def world():
    k, g, r, h = ("cell_line=K562|screen=essential", "cell_line=K562|screen=gwps", "cell_line=RPE1|screen=e",
                  "cell_line=HepG2|screen=e")
    tables = {
        ("D02", "ess"): _t([_g(i, k) for i in range(1, 7)] + [("nt", "control", None, "nt", True, k, False,
                                                                  None, None, None)]),
        ("D02", "gw"): _t([_g(i, g) for i in range(1, 8)]),
        ("D02", "rpe"): _t([_g(i, r) for i in range(2, 8)]),
        ("D03", "hep"): _t([_g(i, h) for i in range(3, 8)]),
        ("D04", "norman"): _t([_g(i, "cell_line=K562|screen=n", "crispra") for i in (1, 2, 3, 4)] + [
            ("g1_g2", "crispra:HGNC:1+crispra:HGNC:2", "HGNC:1+HGNC:2", "G1_G2", False, "cell_line=K562|screen=n",
             True, None, None, None),
            ("g3_g4", "crispra:HGNC:3+crispra:HGNC:4", "HGNC:3+HGNC:4", "G3_G4", False, "cell_line=K562|screen=n",
             True, None, None, None)]),
        ("D05", "adamson"): _t([_g(1, f"cell_line=K562|treatment={t}") for t in ("Tm", "Tg", "DMSO")]),
        ("D06", "sciplex"): _t([(f"d{c}|{d}", f"chemical:compound:d{c}@{d:g}nM", None, f"d{c}", False,
                                 f"cell_line={cl}|time=24.0", True, f"compound:d{c}", d, "nM")
                                for c in range(3) for d in (10.0, 100.0, 1000.0, 10000.0) for cl in ("A549", "K562")]),
    }
    hgnc = HGNC(FIX / "hgnc_mini.tsv")
    mat, _ = build_material_lineage(tables, None, hgnc)
    tid, _ = build_target_identity({f"HGNC:{i}" for i in range(1, 8)}, hgnc)
    units = units_from_tables(tables, load_profiles()["study_of"])
    return units, mat, tid


def test_units_are_context_aware_and_typed(world):
    units, *_ = world
    by = {u.node: u for u in units}
    ad = [u for u in units if u.source_id == "D05"]
    assert len(ad) == 3 and len({u.node for u in ad}) == 3  # one unit per treatment context
    chem = [u for u in units if u.modality == "chemical"]
    assert len(chem) == 24 and {u.dose for u in chem} == {"10nM", "100nM", "1000nM", "10000nM"}
    assert {u.cell_line for u in chem} == {"A549", "K562"} and chem[0].targets[0].startswith("compound:")
    combos = [u for u in units if u.order == 2]
    assert len(combos) == 2 and all(u.modality == "crispra" for u in combos)
    assert all(u.study for u in by.values())


def test_all_profiles_build_and_pass_audits(world):
    units, mat, tid = world
    out = build_all(units, mat, tid, family_of={})
    assert out["G10"]["status"] == "unavailable"
    for pid, rec in out.items():
        if rec["status"] == "built":
            assert rec["passes_audits"], (pid, rec["audits"])
    by = {u.node: u for u in units}
    g04 = out["G04"]["assignment"]
    assert all((p == "test") == (by[n].cell_line == "K562") for n, p in g04.items())
    g05 = out["G05"]["assignment"]
    assert set(g05.values()) <= {"train", "dev", "test", "excluded_crossed"}
    assert all(by[n].cell_line == "K562" for n, p in g05.items() if p == "test")
    g08 = out["G08e"]["assignment"]
    assert all((p == "test") == (by[n].dose == "10000nM") for n, p in g08.items())
    assert set(out["G06"]["meta"]["test_combination_strata"]) <= {"all_seen", "partially_seen", "neither_seen"}
    g09 = out["G09c"]["assignment"]
    assert all((p == "test") == (by[n].modality == "chemical") for n, p in g09.items())


def test_g02_holds_a_target_out_across_files_contexts_and_combinations(world):
    units, mat, tid = world
    out = build_all(units, mat, tid, family_of={})
    a = out["G02"]["assignment"]
    side: dict[str, set] = {}
    for u in units:
        for t in u.targets:
            side.setdefault(t, set()).add("test" if a[u.node] == "test" else "fit")
    assert all(len(s) == 1 for s in side.values())
