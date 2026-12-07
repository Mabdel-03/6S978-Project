"""RegMech grouping and splits (T-SPLIT-01..04): toy graphs always; the frozen split manifests when $R holds them."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd
import pytest

from dnaharness.bm.regmech import grouping as G
from dnaharness.bm.regmech import splits as S

REPO = Path(__file__).resolve().parents[2]
# the session conftest points DNAH_ROOT at a temp dir; the frozen manifests live under the configured real root
RM = Path(re.search(r"^root:\s*(\S+)", (REPO / "configs" / "paths.yaml").read_text(), re.M).group(1)) / "bm" / "regmech"
needs_data = pytest.mark.skipif(not (RM / "splits" / "region_holdout_v1" / "assignments.parquet").exists(),
                                reason="frozen split manifests not present")


# ------------------------------------------------------------------------------------------------ T-SPLIT-02

def test_components_transitive_and_order_free():
    nodes = [f"f{i}" for i in range(6)]
    edges = [("f0", "f1", "region"), ("f1", "f2", "exact"), ("f4", "f5", "homology")]
    cid = G.components(nodes, edges)
    assert cid["f0"] == cid["f1"] == cid["f2"] and cid["f3"] not in (cid["f0"], cid["f4"]) and cid["f4"] == cid["f5"]
    for seed in range(5):
        e2 = edges[:]
        random.Random(seed).shuffle(e2)
        n2 = nodes[:]
        random.Random(seed + 9).shuffle(n2)
        assert G.components(n2, [(b, a, k) for a, b, k in e2]) == cid       # reproducible, direction-free


def test_sequence_edges_exact_and_reverse_complement():
    seq = "ACGTTGCAAACCCGGGTTTA"
    nodes = pd.DataFrame([{"family_id": "a", "seqs": [seq, "AAAA"]},
                          {"family_id": "b", "seqs": [G.revcomp(seq)]},
                          {"family_id": "c", "seqs": ["AAAA"]},
                          {"family_id": "d", "seqs": ["GGGGCCCCAT"]}])
    kinds = {(a, b): k for a, b, k in G.sequence_edges(nodes)}
    assert kinds[("a", "b")] == "revcomp" and kinds[("a", "c")] == "exact"
    assert not any("d" in pair for pair in kinds)


def test_metadata_edges_region_and_feature_overlap():
    nodes = pd.DataFrame([{"family_id": "a", "region": "r1", "features": "chr1:100-1100"},
                          {"family_id": "b", "region": "r1", "features": "chr2:0-1000"},
                          {"family_id": "c", "region": "r2", "features": "chr1:1099-2099"},
                          {"family_id": "e", "region": "r3", "features": "chr1:1100-2100"}])
    e = {(a, b, k) for a, b, k in G.metadata_edges(nodes)}
    assert ("a", "b", "region") in e and ("a", "c", "feature") in e
    assert ("a", "e", "feature") not in e                         # half-open: touching is not overlapping


# ------------------------------------------------------------------------------------------------ T-SPLIT-01

def test_region_holdout_keeps_components_whole():
    fams = pd.DataFrame({"family_id": [f"f{i}" for i in range(60)], "kind": "pair",
                         "label": [f"L{i % 6}" for i in range(60)]})
    edges = [(f"f{i}", f"f{i + 1}", "region") for i in range(0, 60, 3)]          # components of size 2 and 1
    cid = G.components(fams["family_id"].tolist(), edges)
    a = S.region_holdout(fams, cid, seed=1729)
    assert a.groupby("component_id")["split"].nunique().max() == 1
    assert set(a["split"]) <= {"train", "dev", "eval"}
    b = S.region_holdout(fams, cid, seed=1729)
    pd.testing.assert_frame_equal(a, b)                                           # seed-stable


# ------------------------------------------------------------------------------------------------ T-SPLIT-03

def test_pair_holdout_purges_bridges():
    keys = ["A|B", "A|C", "B|C", "C|D", "A|D", "B|D"]
    fams = pd.DataFrame({"family_id": [f"f{i}" for i in range(24)], "kind": "pair",
                         "pair_key": [keys[i % 6] for i in range(24)]})
    # f0 (A|B) and f1 (A|C) share a component: a held-out/training bridge if exactly one is held out
    cid = G.components(fams["family_id"].tolist(), [("f0", "f1", "region")])
    a = S.pair_holdout(fams, cid, n_heldout=2, seed=3)
    held = set(a.attrs["heldout_labels"])
    for comp, g in a.groupby("component_id"):
        ks = set(g["pair_key"])
        if ks <= held:
            assert set(g["split"]) == {"eval"}
        elif ks & held:
            assert set(g["split"]) == {"purged"} and g["purge_reason"].notna().all()
        else:
            assert set(g["split"]) <= {"train", "dev"}
    # every motif of a held-out label keeps a training label
    train_keys = set(a[a["split"].isin(["train", "dev", "purged"]) & ~a["heldout_label"]]["pair_key"])
    for k in held:
        for m in k.split("|"):
            assert any(m in tk.split("|") for tk in train_keys)


# --------------------------------------------------------------------------------------- frozen manifests

@needs_data
def test_frozen_region_split_is_component_closed():
    a = pd.read_parquet(RM / "splits" / "region_holdout_v1" / "assignments.parquet")
    man = json.loads((RM / "splits" / "region_holdout_v1" / "manifest.json").read_text())
    assert a.groupby("component_id")["split"].nunique().max() == 1
    assert a["family_id"].is_unique
    assert man["cross_split_edges"] == 0 and man["largest_component_fraction"] <= 0.01


@needs_data
def test_measurements_inherit_family_split():
    a = pd.read_parquet(RM / "splits" / "region_holdout_v1" / "assignments.parquet")
    builds = sorted((RM / "measure").glob("*/family_day.parquet"))
    if not builds:
        pytest.skip("no measurement build")
    fd = pd.read_parquet(builds[-1])
    j = fd.merge(a[["family_id", "split", "component_id"]], on="family_id", how="left", suffixes=("", "_frozen"))
    assert (j["split"] == j["split_frozen"]).all() and (j["component_id"] == j["component_id_frozen"]).all()
    assert fd.groupby("family_id")["split"].nunique().max() == 1                 # every day in one split


@needs_data
def test_frozen_pair_split_purges_bridges():
    p = pd.read_parquet(RM / "splits" / "pair_holdout_v1" / "assignments.parquet")
    assert p.groupby("component_id")["split"].nunique().max() == 1
    for comp, g in p.groupby("component_id"):
        held = g["heldout_label"]
        if held.all():
            assert (g["split"] == "eval").all()
        elif held.any():
            assert (g["split"] == "purged").all()


# ------------------------------------------------------------------------------------------------ T-SPLIT-04

@needs_data
def test_step0_training_tables_hold_no_eval_components(monkeypatch):
    """Baselines (G9), their cached features and predictions, and every dev release see train/dev only."""
    a = pd.read_parquet(RM / "splits" / "region_holdout_v1" / "assignments.parquet")
    eval_fams = set(a[a["split"] == "eval"]["family_id"])
    eval_comps = set(a[a["split"] == "eval"]["component_id"])
    from dnaharness.bm.regmech import baselines as BL
    monkeypatch.setattr(BL, "root", lambda: RM)                  # read-only use of the real build
    data = BL.load()
    assert set(data.items["split"]) <= {"train", "dev"} and len(data.items) > 0
    assert not (set(data.items["family_id"]) & eval_fams) and not (set(data.items["component_id"]) & eval_comps)
    assert not (set(data.fam["family_id"]) & eval_fams)
    for p in sorted((RM / "step0").glob("preds_*.parquet")):
        assert not (set(pd.read_parquet(p)["family_id"]) & eval_fams), p
    # dev releases (pilot / agreement) carry no eval family
    import json as _json
    ds = RM.parent.parent / "datasets" / "bm-regmech-dev"
    for idx in sorted(ds.glob("*/_meta/index.jsonl")):
        fams = {(_json.loads(x)["meta"] or {}).get("family_id") for x in idx.read_text().splitlines()}
        assert not (fams & eval_fams), idx


def test_eval_split_sealed_until_frozen(monkeypatch):
    """Eval rows are never fit on; they are predicted only inside eval_predictions() (frozen eval release)."""
    from dnaharness.bm.regmech import baselines as BL
    df = pd.DataFrame({"split": ["train", "eval"]})
    with pytest.raises(AssertionError):
        BL.load(include_eval=True)
    with pytest.raises(AssertionError):
        BL._sealed(df, "test")
    monkeypatch.setattr(BL, "_EVAL_UNSEALED", True)
    BL._sealed(df, "test")
    with pytest.raises(AssertionError):
        BL._sealed(df, "train")
