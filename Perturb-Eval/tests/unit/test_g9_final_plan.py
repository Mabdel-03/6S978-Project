"""G9 final-grid cohorts (DR-054): TEST only, under the cohort's profile; pilot-lineage units always dropped;
inventory-exposed units dropped or kept as the stratum; units keep every shard and paired view; salted order with
nested stage caps; labels never influence the selection; written cohorts never change; the registry cohorts are the
primary stage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from perturb_eval.runs import final as F
from perturb_eval.runs.pilot import PlanChanged


def _write(root: Path, ts: str, fam: str, metas: list[dict], golds: list[dict]) -> None:
    d = root / "derived" / "tasks" / ts / fam
    (d / "index").mkdir(parents=True, exist_ok=True)
    (d / "private").mkdir(parents=True, exist_ok=True)
    (d / "index" / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in metas))
    (d / "private" / "gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in golds))


def _gold(eid: str, comps=(), exposure="audited_no_known_overlap", label="up"):
    return {"episode_id": eid, "provenance": {"lineage_component_ids": list(comps)},
            "queries": [{"query_id": "q01", "categorical_label": label, "strata": {"exposure": exposure}}]}


def _root(tmp_path: Path, label="up") -> Path:
    metas, golds, vm, vg = [], [], [], []
    for i in range(60):  # 60 G02 test conditions x 2 shards, paired metadata_only view for all but c59
        for s in range(2):
            e = f"e{i}s{s}"
            metas.append({"episode_id": e, "profile": "G02", "partition": "test", "condition_id": f"c{i}", "shard": s})
            exposure = "development_exposed" if i in (3, 4) else "audited_no_known_overlap"
            golds.append(_gold(e, ["L:pilot"] if i == 5 else [f"L:{i}"], exposure, label))
            if i != 59:
                vm.append({"episode_id": f"m{i}s{s}", "profile": "G02", "partition": "test", "condition_id": f"c{i}"})
                vg.append(_gold(f"m{i}s{s}", [f"L:{i}"], exposure, label))
    metas.append({"episode_id": "dev0", "profile": "G02", "partition": "dev", "condition_id": "c999"})
    golds.append(_gold("dev0"))
    metas.append({"episode_id": "g1x", "profile": "G01", "partition": "test", "condition_id": "c0"})
    golds.append(_gold("g1x"))
    _write(tmp_path, "v0.1.0", "P03", metas, golds)
    _write(tmp_path, "v0.1.0-view-metadata_only", "P03", vm, vg)
    p4 = [{"episode_id": f"p4_{i}", "condition_id": f"c{i}", "membership": {"G02": "test", "G01": "train"}}
          for i in range(60)] + [{"episode_id": "p4_x", "condition_id": "cx", "membership": {"G02": "dev"}}]
    _write(tmp_path, "v0.1.0", "P04", p4, [_gold(m["episode_id"]) for m in p4])
    (tmp_path / "derived" / "exposure").mkdir(parents=True, exist_ok=True)
    (tmp_path / "derived" / "exposure" / "pilot.json").write_text(json.dumps({"components": ["L:pilot"]}))
    return tmp_path


def _cfg(inventory="exclude"):
    return {"plan_name": "t", "salt": "s", "partition": "test",
            "draws": {"all": [0], "multi_draw_fraction": 0.2, "multi_draw": [0, 1, 2]},
            "exposure": {"pilot_lineage": "derived/exposure/pilot.json", "inventory_field": "development_exposed"},
            "cohorts": {
                "P03.G02": {"family": "P03", "profile": "G02", "unit": ["@profile", "condition_id"], "order_key": "G02",
                            "inventory": inventory, "task_sets": ["v0.1.0", "v0.1.0-view-metadata_only"],
                            "caps": {"primary": None, "grid": 10}},
                "P04.G02": {"family": "P04", "profile": "G02", "unit": ["@profile", "condition_id"], "order_key": "G02",
                            "inventory": inventory, "task_sets": ["v0.1.0"], "caps": {"grid": 10}}},
            "stages": {"primary": {"systems": ["x"], "cohorts": ["P03.G02"]},
                       "grid": {"systems": "all_unblocked", "cohorts": "all"}}}


def _sel(root, cfg, cid="P03.G02"):
    return F.select_cohort(root, cid, cfg["cohorts"][cid], cfg, {"L:pilot"})


def test_test_partition_profile_pilot_inventory_and_pairing(tmp_path):
    root = _root(tmp_path)
    r = _sel(root, _cfg())
    assert r["counts"] == {"units_test": 60, "dropped_pilot_lineage": 1, "dropped_inventory": 2,
                           "dropped_unpaired_view": 1, "inventory_stratum_units": 0, "units_kept": 56}
    ids = r["stages"]["primary"]["episode_ids"]
    assert len(ids["v0.1.0"]) == 112 and len(ids["v0.1.0-view-metadata_only"]) == 112  # every shard, both views
    assert not {"dev0", "g1x", "e5s0", "e3s0", "e59s0"} & set(ids["v0.1.0"])
    s = _sel(root, _cfg("stratum"))
    assert s["counts"]["units_kept"] == 58 and s["counts"]["inventory_stratum_units"] == 2 and s["exposure_stratum"]
    assert "e5s0" not in s["stages"]["primary"]["episode_ids"]["v0.1.0"]  # pilot lineage is dropped even as stratum


def test_membership_family_and_shared_order(tmp_path):
    root = _root(tmp_path)
    cfg = _cfg()
    p3, p4 = _sel(root, cfg), _sel(root, cfg, "P04.G02")
    assert p4["counts"]["units_test"] == 60  # p4_x is dev under G02
    grid3 = {e.split("s")[0][1:] for e in p3["stages"]["grid"]["episode_ids"]["v0.1.0"]}
    grid4 = {e.split("_")[1] for e in p4["stages"]["grid"]["episode_ids"]["v0.1.0"]}
    # same order_key -> same salted order: P04's first 10 units are P03's first 10 unless P03 dropped some of them
    assert len(grid3) == 10 and len(grid4) == 10 and len(grid3 & grid4) >= 7


def test_stages_are_nested_and_deterministic_and_multi_draw_is_unit_level(tmp_path):
    root = _root(tmp_path)
    a, b = _sel(root, _cfg()), _sel(root, _cfg())
    assert a == b
    g, p = a["stages"]["grid"], a["stages"]["primary"]
    assert set(g["episode_ids"]["v0.1.0"]) <= set(p["episode_ids"]["v0.1.0"]) and g["n_units"] == 10
    multi = p["multi_draw_episode_ids"]["v0.1.0"]
    assert multi and all(f"{e[:-1]}{1 - int(e[-1])}" in multi for e in multi)  # both shards of a unit, never one


def test_labels_never_change_the_selection(tmp_path):
    a = _sel(_root(tmp_path / "a", label="up"), _cfg())
    b = _sel(_root(tmp_path / "b", label="down"), _cfg())
    assert a == b


def test_write_plan_unions_stage_ids_and_refuses_changes(tmp_path):
    root = _root(tmp_path)
    cfg = _cfg()
    s = F.write_plan(root, cfg)
    out = root / "runs" / "_plans" / "t"
    prim = (out / "primary.v0.1.0.ids").read_text().split()
    grid = (out / "grid.v0.1.0.ids").read_text().split()
    assert len(prim) == 112 and len(grid) == 20 + 10  # grid = P03 10 units x 2 shards + P04 10 units
    assert s["stages"]["primary"]["v0.1.0"]["families"] == ["P03"]
    assert s["stages"]["grid"]["v0.1.0"]["families"] == ["P03", "P04"]
    assert F.write_plan(root, cfg) == s  # idempotent
    cfg["salt"] = "other"
    with pytest.raises(PlanChanged):
        F.write_plan(root, cfg)


def test_config_primary_stage_covers_the_registry_cohorts_and_is_frozen():
    from perturb_eval.paths import CONFIG_DIR
    from perturb_eval.runs.freeze import GLOBAL_CONFIGS

    cfg = F.load()
    reg = yaml.safe_load((CONFIG_DIR / "runs" / "core_primary_comparisons.yaml").read_text())
    prim = {(cfg["cohorts"][c]["family"], cfg["cohorts"][c]["profile"]) for c in cfg["stages"]["primary"]["cohorts"]}
    for comp in reg["comparisons"]:
        assert (comp["family"], comp["profile"]) in prim, comp["id"]
        assert comp.get("system") in cfg["stages"]["primary"]["systems"]
    pc7 = cfg["cohorts"]["P03.G02"]
    assert "v0.1.0-view-metadata_only" in pc7["task_sets"]  # PC7 paired views
    assert all(cfg["cohorts"][c]["inventory"] == "exclude" and cfg["cohorts"][c]["caps"]["primary"] is None
               for c in cfg["stages"]["primary"]["cohorts"])  # every clean unit, never the exposed stratum
    assert cfg["partition"] == "test" and "runs/final_g9.yaml" in GLOBAL_CONFIGS


def _dev_report(tmp_path: Path, **over) -> Path:
    sel = {"max_parents": None, "explicit_episode_ids": None, "variants": None,
           "n_parents": {"P03|G02": 40, "P03|G04": 31}, "n_episodes": {"P03|G02": 80, "P03|G04": 62}}
    best = lambda b: {"best": b, "candidates": ["no_change", "gene_prior"], "metric": "balanced_accuracy",
                      "tie_rule": "earlier in candidates", "values": {"no_change": 0.33, "gene_prior": 0.6},
                      "fit_manifest_sha256": "f" * 64}
    rep = {"partition": "dev", "selection": sel, "scorer_version": "pe-scorer-1.2.0", "split_version": None,
           "dev_best": {"P03|G02": best("gene_prior"), "P03|G04": best("gene_prior")}}
    rep.update(over)
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(rep))
    return p


def test_freeze_comparators_once_before_test_and_dev_full_only(tmp_path):
    rec = F.freeze_comparators(tmp_path, "r1", _dev_report(tmp_path))
    assert set(rec["comparators"]) == {"B*_P03_G02", "B*_P03_G04"}
    assert rec["comparators"]["B*_P03_G02"]["used_by"] == ["PC1", "PC2"]
    assert rec["fixed_comparators"] == {"PC5": "mean_shift", "PC6": "additive"}
    assert F.freeze_comparators(tmp_path, "r1", _dev_report(tmp_path)) == rec  # idempotent
    with pytest.raises(PlanChanged):  # a different selection later
        F.freeze_comparators(tmp_path, "r1", _dev_report(tmp_path, scorer_version="x"))
    (tmp_path / "runs" / "r2" / "predict").mkdir(parents=True)
    with pytest.raises(PlanChanged):  # test predictions began
        F.freeze_comparators(tmp_path, "r2", _dev_report(tmp_path))
    with pytest.raises(ValueError):
        F.freeze_comparators(tmp_path, "r3", _dev_report(tmp_path, partition="test"))
    with pytest.raises(ValueError):
        F.freeze_comparators(tmp_path, "r3", _dev_report(tmp_path, selection={"max_parents": 50}))
    assert F.check_comparators(tmp_path, "r1", {"fit_manifest_sha256": {"P03|G02|gene_prior": "f" * 64,
                                                                        "P03|G04|gene_prior": "e" * 64}}) == [
        "B*_P03_G04: test fit sha eeeeeeeeeeee != frozen ffffffffffff"]
