"""M01/M02 design logic (tasks/mechanism.py): profile roles never overlap, discriminating sets follow the partition
criterion, and every queried arm is hidden in its own profile."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from perturb_eval.tasks import mechanism as mech

BR = {"ATF6": "HGNC:791", "ERN1": "HGNC:3449", "EIF2AK3": "HGNC:3255"}
CTX = {"thapsigargin_100nM_4h": "dev", "tunicamycin_4ugml_6h": "test"}


def _cfg():
    cfg = mech.load_cfg()
    assert cfg["adamson"]["branches"] == BR and cfg["adamson"]["stressors"] == CTX
    return cfg


def _arms(cfg):
    out = {}
    for t in CTX:
        ctx = f"cell_line=K562|screen=adamson2016_upr_epistasis|species=human|treatment={t}"
        A = {}
        for k in (1, 2, 3):
            for s in itertools.combinations(sorted(BR), k):
                hg = "+".join(sorted(BR[x] for x in s))
                A[frozenset(s)] = SimpleNamespace(hgnc_id=hg, condition_id=f"D05:{t}:{hg}", node=f"node:{t}:{hg}",
                                                  context_key=ctx)
        out[ctx] = A
    return out


def test_profiles_partition_arms_and_never_overlap():
    cfg = _cfg()
    roles = mech.profile_roles(cfg, _arms(cfg))
    assert sorted(roles) == ["MECH-P", "MECH-S"]
    assert mech.audit_profiles(roles) == []
    for prof, k_sup in (("MECH-S", 1), ("MECH-P", 2)):
        for r in roles[prof].values():
            assert all(len(mech.targets_of(x, cfg)) == k_sup for x in r["supplied"]) and len(r["supplied"]) == 3
            assert len(r["hidden"]) == 4 and len(mech.targets_of(r["triple"], cfg)) == 3
    assign = mech.profile_assignment(cfg, roles)
    for prof, a in assign.items():
        assert sorted(set(a.values())) == ["dev", "test", "train"]
        assert sum(v == "train" for v in a.values()) == 6  # 3 supplied arms x 2 stressors


def test_audit_catches_an_overlap():
    cfg = _cfg()
    roles = mech.profile_roles(cfg, _arms(cfg))
    r = next(iter(roles["MECH-S"].values()))
    r["hidden"] = r["hidden"] + [r["supplied"][0]]
    assert mech.audit_profiles(roles)


def test_m01_designs():
    cfg = _cfg()
    roles = mech.profile_roles(cfg, _arms(cfg))
    ds = mech.m01_designs(cfg, roles)
    assert len(ds) == 4
    for d in ds:
        hid = {x.condition_id for x in roles[d["profile"]][d["context_key"]]["hidden"]}
        assert {x.condition_id for x in d["diagnostic"]} | {d["query"].condition_id} == hid
        assert not ({x.condition_id for x in d["supplied"]} & hid)
        assert d["partition"] == CTX[mech.stressor(d["context_key"])]


def test_m02_partition_criterion():
    cfg = _cfg()
    roles = mech.profile_roles(cfg, _arms(cfg))
    ds = mech.m02_designs(cfg, roles, ["R1", "R2", "R3"])
    assert len(ds) == 2 * 2 * 3 * 3 * 2
    for d in ds:
        hid = {x.condition_id for x in roles[d["profile"]][d["context_key"]]["hidden"]}
        assert {x.condition_id for x in d["candidates"]} <= hid
        for x in d["candidates"]:
            n = len(mech.targets_of(x, cfg) & {d["a"], d["b"]})
            # H_a predicts down iff a is knocked down; H_b likewise: they differ iff exactly one is in the target set
            assert (x.condition_id in d["discriminating"]) == (n == 1)
        if d["panel"] == "identifiable":
            assert len(d["candidates"]) == 4 and len(d["discriminating"]) == 2
        else:
            assert len(d["candidates"]) == 2 and d["discriminating"] == []
    # MECH-S candidates are pairs + triple only; MECH-P candidates are singles + triple only
    for d in ds:
        sizes = {len(mech.targets_of(x, cfg)) for x in d["candidates"]}
        assert sizes <= ({2, 3} if d["profile"] == "MECH-S" else {1, 3})


def test_stressor_parse_and_bad_tiers():
    assert mech.stressor("cell_line=K562|treatment=DMSO_6h") == "DMSO_6h"
    cfg = _cfg()
    arms = _arms(cfg)
    ctx = next(iter(arms))
    del arms[ctx][frozenset(["ATF6"])]
    with pytest.raises((SystemExit, IndexError, KeyError, ValueError)):
        roles = mech.profile_roles(cfg, arms)
        mech.m02_designs(cfg, roles, ["R1"])
