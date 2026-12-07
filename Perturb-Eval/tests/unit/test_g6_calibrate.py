"""Plan B5 calibrators: the calibration perturbations are train in EVERY file of their cell line and outside the dev
union; folds group by perturbation; the fitted map beats the fixed uncalibrated map out of fold on data with a real
feature-label relation; small kinds are not fitted; train-only private reads are allowed for fit_train only inside the
calibration store; the frozen file is write-once."""

from __future__ import annotations

import numpy as np
import pytest

from perturb_eval.access import check_path
from perturb_eval.data.importers.perturbqa import Row
from perturb_eval.models import calibrate as C
from perturb_eval.tasks.legacy import CELL_LINE, calib_perts, dev_union_by_cell


def _rows():
    out = {}
    n = 0
    for sub, kind in (("k562", "de"), ("k562_set" if "k562_set" in CELL_LINE else "k562", "dir"), ("rpe1", "de")):
        rs = []
        for i in range(120):
            split = "test" if i % 7 == 0 else "train"
            if sub != "k562" and i in (1, 2, 3):  # train here, test in the other K562-line file below
                split = "train"
            for g in ("G1", "G2"):
                n += 1
                rs.append(Row(sub, kind, f"P{i}", g, "?", split, n))
        out[(sub, kind)] = rs
    # P1..P3 are TEST in a second file of the K562 line
    out[("k562", "dir")] = [Row("k562", "dir", f"P{i}", "G1", "?", "test", 10_000 + i) for i in (1, 2, 3)]
    return out


def test_calib_perts_are_train_everywhere_and_outside_dev():
    rows = _rows()
    ch = calib_perts(rows, n=30)
    dev = dev_union_by_cell(rows)
    test_any: dict[str, set] = {}
    for (s, _), rs in rows.items():
        test_any.setdefault(CELL_LINE[s], set()).update(r.pert for r in rs if r.split == "test")
    for cell, ps in ch.items():
        assert ps and len(ps) <= 30
        assert not (ps & dev.get(cell, set())) and not (ps & test_any.get(cell, set()))
    assert calib_perts(rows, n=30) == ch  # deterministic


def test_fit_beats_uncalibrated_out_of_fold_and_groups_by_cluster():
    rng = np.random.default_rng(0)
    n = 3000
    clusters = [f"K562:P{i // 30}" for i in range(n)]
    v = rng.normal(0, 0.3, n)
    listed = (rng.random(n) < 0.3).astype(float)
    logit = 4.0 * np.abs(v) + 1.5 * listed - 2.0
    y = (rng.random(n) >= 1 / (1 + np.exp(-logit))).astype(int)  # class 0 = de
    X = np.stack([np.abs(v), listed], 1)
    m, rep = C.fit_kind("binary_de", X, y, clusters)
    assert rep["status"] == "fitted" and m is not None
    assert rep["cv_fitted"]["log_loss"] < rep["cv_uncalibrated"]["log_loss"]
    assert rep["cv_fitted"]["log_loss"] <= rep["cv_base_rate"]["log_loss"]
    assert rep["cv_fitted"]["auroc"] > 0.6
    folds = {}
    for c in clusters:
        folds.setdefault(c, set()).add(C.fold_of(c))
    assert all(len(f) == 1 for f in folds.values())  # a perturbation never straddles folds
    m2, rep2 = C.fit_kind("binary_de", X[:50], y[:50], clusters[:50])
    assert m2 is None and rep2["status"] == "not_fitted_insufficient_rows"


def test_join_and_write_once(tmp_path):
    golds = {"e1": {"episode_id": "e1", "queries": [
        {"query_id": "q01", "eligible": True, "categorical_label": "up", "cluster_id": "k562:A",
         "strata": {"subset": "k562", "pert": "A"}},
        {"query_id": "q02", "eligible": False, "categorical_label": "down", "cluster_id": "k562:A"}]}}
    cap = [{"episode_id": "e1", "query_id": "q01", "kind": "binary_direction", "x": [0.2, 1.0]},
           {"episode_id": "e1", "query_id": "q02", "kind": "binary_direction", "x": [-0.2, 0.0]},
           {"episode_id": "eX", "query_id": "q01", "kind": "binary_direction", "x": [0.1, 0.0]}]
    d = C.join(cap, golds)
    X, y, cl = d["binary_direction"]
    assert X.shape == (1, 2) and list(y) == [0] and cl == [f"{CELL_LINE['k562']}:A"]
    from perturb_eval.models.calibration import Calibrator

    cal = Calibrator({"binary_de": {"classes": ["de", "not_de"], "W": [[0.0, 0.0], [0.0, 0.0]], "b": [0.0, 0.0],
                                    "mu": [0.0, 0.0], "sd": [1.0, 1.0]}})
    lock = tmp_path / "locks" / "c.json"
    C.write(cal, {"x": 1.0}, lock, tmp_path / "r.json")
    C.write(cal, {"x": 1.0}, lock, tmp_path / "r.json")  # identical content: idempotent
    other = Calibrator({"binary_de": {**cal.maps["binary_de"], "b": [1.0, 0.0]}})
    with pytest.raises(FileExistsError):
        C.write(other, {}, lock, tmp_path / "r.json")


def test_fit_train_reads_only_the_train_only_private_store(tmp_path):
    calib = tmp_path / "derived" / "tasks" / "v0.1.0-calib" / "P01" / "private" / "gold.jsonl"
    rel = tmp_path / "derived" / "tasks" / "v0.1.0" / "P01" / "private" / "gold.jsonl"
    assert check_path(calib, "fit_train")
    with pytest.raises(PermissionError):
        check_path(rel, "fit_train")
    with pytest.raises(PermissionError):
        check_path(calib, "predict")
