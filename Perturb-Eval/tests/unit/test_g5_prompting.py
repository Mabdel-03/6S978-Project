"""G5 text protocol: deterministic rendering from public inputs only; strict per-query parsing (think blocks
stripped, duplicates and malformed probabilities dropped, rounding-level renormalization recorded); P04 gene lists
become profiles; parsed submissions validate."""

from __future__ import annotations

import json

import numpy as np

from perturb_eval.models.prompting import PublicAssets, parse, render
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.submission import Submission
from perturb_eval.tasks.measured import public_p04
from test_g4_p03 import _inputs  # noqa: E402  (tests dir is on sys.path under pytest rootdir conftest)


def _p03_episode():
    import pandas as pd

    from perturb_eval.tasks.measured import public_p03

    cons, panels, asset = _inputs()
    recs = public_p03("D02", "K562_gwps", panels, cons, lambda c, g: asset, lambda h: f"SYM{h[5:]}")
    return Episode.model_validate(recs[0].episode), asset


def _assets(tmp_path, asset):
    d = tmp_path / "pa" / "controls"
    d.mkdir(parents=True)
    ids = [f"HGNC:{i}" for i in range(1, 49)]
    np.savez(d / "a.npz", hgnc_ids=np.array(ids), mean_log1p_tp10k=np.linspace(0, 2, 48).astype(np.float32),
             detection=np.full(48, 0.5, np.float32))
    (d / "index.json").write_text(json.dumps({asset["handle"]: {"path": "a.npz"}}))
    return PublicAssets(tmp_path / "pa")


def test_render_is_deterministic_and_uses_only_query_genes(tmp_path):
    ep, asset = _p03_episode()
    pa = _assets(tmp_path, asset)
    m1, m2 = render(ep, pa), render(ep, pa)
    assert m1 == m2
    u = m1[1]["content"]
    assert "SYM791 (HGNC:791)" in u and "detected in 50% of cells" in u
    qgenes = {q.readout.id for q in ep.queries}
    other = {f"HGNC:{i}" for i in range(1, 49)} - qgenes
    assert not any(f"({g})" in u for g in other)  # numeric context only for queried genes
    assert "margin 0.1" in u and '"answers"' in u


def test_parse_strict_per_query(tmp_path):
    ep, _ = _p03_episode()
    qs = [q.query_id for q in ep.queries]
    ans = [{"query_id": q, "probabilities": {"up": 0.2, "down": 0.3, "equivalent_mean": 0.5}} for q in qs]
    ans[1]["probabilities"] = {"up": 0.334, "down": 0.333, "equivalent_mean": 0.334}  # rounding -> renormalized
    ans[2]["probabilities"] = {"up": 0.9, "down": 0.9, "equivalent_mean": 0.1}  # invalid -> dropped
    ans[3]["probabilities"] = {"up": 1.0, "down": 0.0}  # wrong keys -> dropped
    ans.append(dict(ans[4]))  # duplicate -> both dropped
    text = "<think>blah {\"answers\": []}</think>\nHere you go:\n```json\n" + json.dumps({"answers": ans}) + "\n```"
    sub, prof, rep = parse(text, ep)
    assert rep.status == "ok" and not prof
    assert set(rep.dropped) == {qs[2], qs[3], qs[4]} and rep.renormalized == [qs[1]]
    Submission.model_validate(sub)
    assert len(sub["answers"]) == len(qs) - 3
    bad, _, rep2 = parse("no json here", ep)
    assert bad is None and rep2.code == "unparseable_json"
    _, _, rep3 = parse('{"answers": [{"query_id": "q01", "probabilities": {"up": NaN}}]}', ep)
    assert rep3.status == "invalid_output"  # NaN literal rejected


def test_p04_gene_lists_become_profiles():
    import pandas as pd

    parents = pd.DataFrame({"condition_id": ["c1"], "node": ["n1"], "intervention_key": ["crispri:HGNC:1"],
                            "context_key": ["cell_line=RPE1|species=human"], "hgnc_id": ["HGNC:1"],
                            "control_group": [""], "compound_id": [None], "dose_value": [None]})
    asset = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 9}
    ep = Episode.model_validate(public_p04("D02", "s", parents, parents, {"G01": {"n1": "test"}},
                                           lambda c, g: asset, lambda h: "X")[0].episode)
    text = json.dumps({"answers": [{"query_id": "q01", "genes": [{"gene": "HGNC:5", "delta": -0.4},
                                                                 {"gene": "HGNC:5", "delta": 9.0},
                                                                 {"gene": "HGNC:7", "delta": 0.2}]},
                                   {"query_id": "q02", "ranked": [{"gene": "HGNC:5", "sign": -1}]}]})
    sub, prof, rep = parse(text, ep)
    assert [p["kind"] for p in prof] == ["delta_profile", "ranked_genes"]
    assert prof[0]["genes"] == ["HGNC:5", "HGNC:7"] and prof[0]["values"] == [-0.4, 0.2]  # first entry wins
