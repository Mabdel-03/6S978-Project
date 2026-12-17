"""Registry ``system_exposure: report`` (T-L09): the readable report shows what a system's training may have held."""
from test_dr056_analysis_fixes import row
from test_dr057_final_report import FROZEN, _ev, _pc_world

from perturb_eval.analysis import final_report as F


def _src(rows, system, *sources):
    for r in rows:
        r.system, r.sources = system, sources
    return rows


def test_labels_show_one_status_plainly_and_counts_when_they_differ():
    assert F._exposed({"exposure_confirmed": 9}) == "confirmed"
    assert F._exposed({"not_applicable": 9}) == "train split only"
    assert F._exposed({"exposure_confirmed": 2, "exposure_possible": 7}) == "confirmed 2, possible 7"
    assert F._exposed({}) == F._exposed(None) == "—"


def test_every_table_row_ends_with_the_exposure():
    rows = _src([row(0, "P03", "direction3", "up", "up", ep="e1", view="baseline_profile")], "cellgemma_e4b", "D04")
    (key, cell), = F.cells_of(rows).items()
    (line,) = F._cell_lines("cellgemma_e4b", key, cell)
    assert line.endswith("| confirmed |") and line.count("|") == 14


def test_registered_comparisons_carry_the_exposure_of_the_system_rows_only():
    plan, rows, base, comps, reg = _pc_world()
    _src(rows, "cellgemma_e4b", "D03")
    _src(base, "gene_prior", "D03")
    rows[0].eligible = False  # an unscored query is not counted
    one = {**reg, "comparisons": [{**comps["PC2"], "system": "cellgemma_e4b"}]}
    res = F.run_primary(one, plan, {"cellgemma_e4b": _ev(rows)}, lambda *k: base, FROZEN)
    assert res["comparisons"]["PC2"]["checkpoint_exposure"] == {"exposure_confirmed": 35}
    head, line = [x for x in F._primary_md({"status": "run", **res}) if x.startswith(("| id", "| PC2"))]
    assert line.endswith("| confirmed |") and line.count("|") == head.count("|") == 14


def test_a_comparison_without_rows_shows_a_dash():
    r = {"claim": "c", "estimable": False, "reason": "no rows", "p_holm": 1.0, "checkpoint_exposure": {}}
    assert F._primary_md({"status": "run", "comparisons": {"PC6": r}})[-1].endswith("| no | — | — |")
