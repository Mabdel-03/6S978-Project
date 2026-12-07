"""G6 pilot selection (runs/pilot.py): dev only, outcome-blind (meta/public fields only), paired across views,
deterministic, independent of other families, and frozen (a changed selection for an existing plan is a hard stop)."""

from __future__ import annotations

import json

import pytest

from perturb_eval.runs import pilot


def _family(root, fam, rows):
    d = root / "derived" / "tasks" / "v0.1.0" / fam
    (d / "index").mkdir(parents=True)
    (d / "public").mkdir(parents=True)
    (d / "index" / "meta.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "public" / "episodes.jsonl").write_text("".join(json.dumps({"episode_id": r["episode_id"],
                                                                     "parent_episode_id": "p-" + r["episode_id"]})
                                                         + "\n" for r in rows))


def test_selection_is_paired_dev_only_and_frozen(tmp_path, monkeypatch):
    rows = [{"episode_id": f"e{u}{v}", "partition": "dev" if u < 8 else "test", "pert": f"g{u}", "shard": 0,
             "subset": "k562", "view": v} for u in range(10) for v in ("a", "b")]
    _family(tmp_path, "P01", rows)
    cfg = {"salt": "s", "partition": "dev", "draws": {"multi_draw_fraction": 0.5},
           "families": {"P01": {"pair_key": ["subset", "pert", "shard"], "n_units": 3},
                        "P09": {"pair_key": ["parent_episode_id"], "n_units": 5}}}
    monkeypatch.setattr(pilot, "load", lambda name="x": cfg)
    s = pilot.write_plan(tmp_path, "t")
    sel = json.loads((tmp_path / "runs" / "_plans" / "t" / "P01.json").read_text())
    assert s["families"]["P01"]["n_units_available"] == 8 and s["skipped"] == {"P09": "not built"}
    eids = sel["episode_ids"]
    assert len(eids) == 6 and all(int(e[1]) < 8 for e in eids)  # test never selected
    units = {e[:-1] for e in eids}
    assert all({u + "a", u + "b"} <= set(eids) for u in units)  # both views of every unit
    assert set(sel["multi_draw_episode_ids"]) <= set(eids)
    assert pilot.write_plan(tmp_path, "t")["families"] == s["families"]  # deterministic re-run is a no-op
    cfg["families"]["P01"]["n_units"] = 4
    with pytest.raises(pilot.PlanChanged):
        pilot.write_plan(tmp_path, "t")


def test_measured_families_never_select_a_condition_tested_in_any_profile(tmp_path, monkeypatch):
    """P03 meta carries one partition per profile; P04/P05 carry ``membership``. A dev pilot of a measured family
    admits only conditions that no built profile assigns to TEST."""
    sp = tmp_path / "derived" / "splits" / "v0.1.0"
    sp.mkdir(parents=True)
    (sp / "G01.json").write_text(json.dumps({"status": "built", "profile": "G01",
                                             "assignment": {"n0": "dev", "n1": "dev", "n2": "dev"}}))
    (sp / "G02.json").write_text(json.dumps({"status": "built", "profile": "G02",
                                             "assignment": {"n0": "train", "n1": "test", "n2": "dev"}}))
    _family(tmp_path, "P03", [{"episode_id": f"a{i}", "partition": "dev", "profile": "G01", "node": f"n{i}"}
                              for i in range(3)])
    _family(tmp_path, "P04", [{"episode_id": "b0", "membership": {"G01": "dev", "G02": "train"}, "node": "n0"},
                              {"episode_id": "b1", "membership": {"G01": "dev", "G02": "test"}, "node": "n1"},
                              {"episode_id": "b3", "membership": {"G02": "train"}, "node": "n3"}])
    cfg = {"salt": "s", "partition": "dev", "draws": {"multi_draw_fraction": 0.0},
           "never_test_families": ["P03", "P04"],
           "families": {"P03": {"pair_key": ["parent_episode_id"], "n_units": 10},
                        "P04": {"pair_key": ["parent_episode_id"], "n_units": 10}}}
    monkeypatch.setattr(pilot, "load", lambda name="x": cfg)
    s = pilot.write_plan(tmp_path, "t")
    p03 = json.loads((tmp_path / "runs" / "_plans" / "t" / "P03.json").read_text())
    p04 = json.loads((tmp_path / "runs" / "_plans" / "t" / "P04.json").read_text())
    assert sorted(p03["episode_ids"]) == ["a0", "a2"] and p03["n_episodes_excluded_test_elsewhere"] == 1
    assert p04["episode_ids"] == ["b0"]  # b1 is test under G02; b3 is never dev
    assert s["families"]["P03"]["n_units"] == 2


def test_predict_partition_filter_reads_membership_meta():
    from perturb_eval.runs.predict import in_partitions

    assert in_partitions({"partition": "dev"}, ["dev"]) and not in_partitions({"partition": "test"}, ["dev"])
    assert in_partitions({"membership": {"G01": "dev", "G04": "test"}}, ["dev"])
    assert not in_partitions({"membership": {"G04": "test"}}, ["dev"])
    assert not in_partitions({}, ["dev"])


def test_adapted_scope_refuses_episodes_outside_the_systems_profile():
    """DR-024: an adapted system is evaluated only on its own split profile (and partition under that profile)."""
    from perturb_eval.runs.predict import profile_partition, profile_scope_violations

    metas = [{"episode_id": "a", "profile": "G02", "partition": "test"},
             {"episode_id": "b", "profile": "G04", "partition": "test"},
             {"episode_id": "c", "membership": {"G02": "dev", "G04": "test"}},
             {"episode_id": "d", "membership": {"G04": "test"}}]
    assert profile_partition(metas[2], "G02") == "dev" and profile_partition(metas[3], "G02") is None
    assert profile_scope_violations(metas, "G02") == ["b", "d"]
    # test under G04 is not test under G02: c is dev in G02 and so outside a test-only plan
    assert profile_scope_violations(metas, "G02", ["test"]) == ["b", "c", "d"]


def test_template_parity_sample_is_salted_stratified_and_order_free():
    from perturb_eval.models.template_parity import sample

    reqs = [{"request_id": f"r{i:03d}", "family": f} for i in range(60) for f in ("P01", "S01", "M04")]
    a = sample(reqs, 9)
    b = sample(list(reversed(reqs)), 9)
    assert [r["request_id"] for r in a] == [r["request_id"] for r in b]  # input order does not matter
    assert sorted({r["family"] for r in a}) == ["M04", "P01", "S01"] and len(a) == 9


def test_pilot_exposed_lineage_excludes_conditions_from_every_test_cohort(tmp_path):
    """T-L10: a condition the dev pilot showed to a model is excluded from G9 test cohorts under ANY profile."""
    import json

    from perturb_eval.runs.pilot import cohort_exclusions, exposed_lineage

    root = tmp_path
    plan = root / "runs" / "_plans" / "pilot_g6"
    plan.mkdir(parents=True)
    (plan / "P03.json").write_text(json.dumps({"family": "P03", "episode_ids": ["e1"]}))
    (plan / "summary.json").write_text("{}")
    gd = root / "derived" / "tasks" / "v0.1.0" / "P03" / "private"
    gd.mkdir(parents=True)
    rows = [{"episode_id": "e1", "provenance": {"partition": "dev", "split_profile": "G01",
                                                "lineage_component_ids": ["cond:A"]}},
            {"episode_id": "e2", "provenance": {"partition": "test", "split_profile": "G02",
                                                "lineage_component_ids": ["cond:A"]}},
            {"episode_id": "e3", "provenance": {"partition": "test", "split_profile": "G02",
                                                "lineage_component_ids": ["cond:B"]}}]
    (gd / "gold.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = exposed_lineage(root)
    assert res["components"] == ["cond:A"] and res["by_family"] == {"P03": 1}
    # e2 is the same condition tested under another profile: excluded; e3 untouched
    assert cohort_exclusions(rows[1:], set(res["components"])) == ["e2"]
