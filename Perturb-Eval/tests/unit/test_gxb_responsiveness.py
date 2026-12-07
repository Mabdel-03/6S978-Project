"""GX-b: responsiveness of the new contexts uses exactly the core rule (DR-031 §8).

``gx_extend.pooled_responsiveness`` works from integer hit counts (core contexts restored from their frozen files).
Checked against the core ``labels.responsiveness_by_profile`` on a tiny fixture: own-context fractions, pooled
fractions over contexts with different gene universes, ``no_training_arms``, and the n_train / source fields.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.gx_extend import pooled_responsiveness
from perturb_eval.data.labels import responsiveness_by_profile, train_fraction


def _ctx(cid: str, genes: list[str], t: np.ndarray, nodes: list[str]):
    n = len(nodes)
    o = SimpleNamespace(hgnc_ids=genes, row={f"{cid}:c{i}": i for i in range(n)},
                        delta=t.astype(np.float64), se_raw=np.ones_like(t, dtype=np.float64))
    par = pd.DataFrame({"condition_id": [f"{cid}:c{i}" for i in range(n)], "node": nodes})
    return {"cid": cid, "outcomes": o, "parents": par}


def test_pooled_matches_core_rule():
    rng = np.random.default_rng(0)
    pol = LabelPolicy()
    g1, g2, g3 = ["HGNC:1", "HGNC:2", "HGNC:3"], ["HGNC:2", "HGNC:3", "HGNC:4"], ["HGNC:1", "HGNC:4", "HGNC:5"]
    ctxs = [_ctx("A", g1, rng.normal(0, 4, (5, 3)), [f"a{i}" for i in range(5)]),
            _ctx("B", g2, rng.normal(0, 4, (4, 3)), [f"b{i}" for i in range(4)]),
            _ctx("C", g3, rng.normal(0, 4, (3, 3)), [f"c{i}" for i in range(3)])]
    splits = {"P1": {"a0": "train", "a1": "train", "a2": "test", "b0": "train", "b3": "train", "c0": "test"},
              "P2": {"a0": "test", "c1": "test"},   # nobody trains: no_training_arms everywhere
              "P3": {"a3": "train", "a4": "train", "b1": "train"}}
    core = responsiveness_by_profile(ctxs, splits, pol)
    hits, arms = {}, {}
    for c in ctxs:
        o, par = c["outcomes"], c["parents"]
        for prof, asg in splits.items():
            rows = np.array(sorted(o.row[i] for i, nd in zip(par.condition_id, par.node) if asg.get(nd) == "train"),
                            dtype=np.int64)
            arms[(prof, c["cid"])] = len(rows)
            if len(rows):
                hits[(prof, c["cid"])] = (o.hgnc_ids, np.rint(train_fraction(o, rows, pol) * len(rows)))
    got = pooled_responsiveness(hits, arms, [(c["cid"], c["outcomes"].hgnc_ids) for c in ctxs], list(splits))
    assert set(got) == set(core)
    for k, ref in core.items():
        assert got[k]["source"] == ref["source"], k
        assert got[k]["n_train"] == ref["n_train"], k
        np.testing.assert_allclose(got[k]["frac"], ref["frac"], rtol=0, atol=1e-12, err_msg=str(k))
    assert core[("P1", "C")]["source"] == "pooled_other_context_train"
    assert core[("P2", "A")]["source"] == "no_training_arms"
