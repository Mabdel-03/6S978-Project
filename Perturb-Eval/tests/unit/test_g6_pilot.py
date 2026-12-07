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
