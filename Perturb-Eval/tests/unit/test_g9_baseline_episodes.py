"""G9 measured-family baselines as per-episode submissions (DR-036 comparators): direction3 probabilities are a
distribution over the episode's declared classes and score through the vendored scorer; a non-ok prediction is a
counted failure, never a dropped episode; predictions never open gold; baseline rows align 1:1 with a model's rows
on (episode_id, query_id); the test partition is refused without ``allow_test``."""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

from perturb_eval.analysis.aggregate import episode_rows
from perturb_eval.analysis.primary import align, metric_fn
from perturb_eval.baselines import episodes as E
from perturb_eval.data.effects import LabelPolicy
from perturb_eval.data.outcomes import Outcomes
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold
from perturb_eval.schemas.submission import Submission
from perturb_eval.scoring.episode_scorer import argmax_label, score_episode
from perturb_eval.tasks.combination_tasks import gold_combination, public_combination
from perturb_eval.tasks.common import TaskRecord, write_jsonl
from perturb_eval.tasks.measured import gold_p03, gold_p04, gold_p04_arrays, p04_n_affected, public_p03, public_p04
from perturb_eval.tasks.oracle import oracle_submission

U = 40
GENES = [f"HGNC:{i}" for i in range(1, U + 1)]
PANEL = GENES[:12]
TGT_A = [f"HGNC:{i}" for i in range(101, 109)]
TGT_B = [f"HGNC:{i}" for i in range(201, 207)]
CTX_A = "cell_line=K562|day=6|screen=essential|species=human"
CTX_B = "cell_line=K562|screen=norman2019_crispra|species=human"
CTX_C = "cell_line=A549|screen=sciplex3|species=human|time=24.0"
# real sci-Plex3 names containing "+": one compound each, never a combination (DR-038)
COMPOUNDS = ["(+)-JQ1", "ENMD-2076 L-(+)-Tartaric acid"]
DOSES = [10.0, 100.0, 1000.0, 10000.0]
ASSET = {"handle": "ctrl-0123456789ab", "gene_universe_sha256": "a" * 64, "sha256": "b" * 64, "n_cells": 900}
# ok on every P03 parent of the fixture (ridge is unsupported on chemical parents: test_non_ok_...)
OK_SINGLE = ("no_change", "gene_prior", "mean_shift", "knn", "control_expression")


class _Kn:
    """Minimal knowledge: one leaf pathway per pair of context-A targets."""

    def __init__(self):
        self.gene_pathways = {t: {f"R-P{i // 2}"} for i, t in enumerate(TGT_A)}
        self.gene_groups = {}


def _outcomes(path, cids, delta):
    m0 = np.full(U, 1.0, np.float32)
    det0 = np.full(U, 0.5, np.float32)
    m0[-3:], det0[-3:] = 0.01, 0.01  # unexpressed: ineligible
    C = len(cids)
    np.savez(path, hgnc_ids=np.array(GENES), m0=m0, det0=det0, condition_ids=np.array(cids),
             delta=delta.astype(np.float32), se_raw=np.full((C, U), 0.02, np.float32),
             m_p=np.zeros((C, U), np.float32), det_p=np.zeros((C, U), np.float32), n_cells=np.full(C, 100),
             self_idx=np.full(C, -1), primary=np.ones(C, bool))
    return Outcomes(path)


def _sig(rng):
    s = np.zeros(U)
    idx = rng.choice(U - 3, 12, replace=False)
    s[idx] = rng.choice([-0.6, 0.6], 12)
    return s


def _label(d):
    lo, hi = d - 0.06, d + 0.06
    lab = "up" if lo > 0.1 else "down" if hi < -0.1 else "equivalent_mean" if (lo >= -0.1 and hi <= 0.1) \
        else "unresolved"
    return {"label_e010": lab, "eligible": True, "delta": float(d), "lower": float(lo), "upper": float(hi)}


def _parents(rows, ctx):
    return pd.DataFrame([{"condition_id": c, "node": n, "intervention_key": k, "context_key": ctx, "hgnc_id": h,
                          "control_group": "", "compound_id": None, "dose_value": None, "dose_unit": None}
                         for c, n, k, h in rows])


def _write(d, family, recs, golds):
    write_jsonl(d / family / "public" / "episodes.jsonl", (r.episode for r in recs))
    write_jsonl(d / family / "index" / "meta.jsonl", ({"episode_id": r.episode_id, **r.meta} for r in recs))
    write_jsonl(d / family / "private" / "gold.jsonl", golds)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("g9")
    rng = np.random.default_rng(7)
    pol = LabelPolicy()
    sym = lambda h: f"SYM{h[5:]}"  # noqa: E731
    # ---- context A: 32 CRISPRi singles over 8 targets (G01/G02 splits)
    sig = {t: _sig(rng) for t in TGT_A}
    ca = [f"cA{i:02d}" for i in range(32)]
    DA = np.stack([sig[TGT_A[i % 8]] + rng.normal(0, 0.03, U) for i in range(32)])
    oa = _outcomes(tmp / "kA.npz", ca, DA)
    pa = _parents([(c, f"nA{i:02d}", f"crispri:{TGT_A[i % 8]}", TGT_A[i % 8]) for i, c in enumerate(ca)], CTX_A)
    g01 = {f"nA{i:02d}": "train" if i < 16 else ("test" if i < 24 else "dev") for i in range(32)}
    g02 = {f"nA{i:02d}": "train" if i < 24 else ("dev" if i < 28 else "test") for i in range(32)}
    # ---- context B: Norman-like CRISPRa singles + additive combinations (G06)
    sb = {t: _sig(rng) for t in TGT_B}
    combos = [("abB1", TGT_B[0], TGT_B[1], "dev"), ("abB2", TGT_B[2], TGT_B[3], "dev"),
              ("abB3", TGT_B[4], TGT_B[5], "test")]
    cb = [f"sB{t[5:]}" for t in TGT_B] + [c[0] for c in combos]
    DB = np.stack([sb[t] + rng.normal(0, 0.03, U) for t in TGT_B]
                  + [sb[a] + sb[b] + rng.normal(0, 0.03, U) for _, a, b, _ in combos])
    ob = _outcomes(tmp / "norman.npz", cb, DB)
    pb = _parents([(f"sB{t[5:]}", f"nB{t[5:]}", f"crispra:{t}", t) for t in TGT_B]
                  + [(c, f"n{c}", f"crispra:{a}+crispra:{b}", f"{a}+{b}") for c, a, b, _ in combos], CTX_B)
    g06 = {f"nB{t[5:]}": "train" for t in TGT_B} | {f"n{c}": part for c, _, _, part in combos}
    # ---- context C: sci-Plex-like chemical doses (G02: 10/100 nM train, 1000 nM dev, 10000 nM test)
    cc, rows_c, DC = [], [], []
    for j, cpd in enumerate(COMPOUNDS):
        eff = _sig(rng)
        for d in DOSES:
            cid = f"cC{j}@{int(d)}"
            cc.append(cid)
            rows_c.append({"condition_id": cid, "node": f"n{cid}", "intervention_key": f"chemical:compound:{cpd}@{d:g}nM",
                           "context_key": CTX_C, "hgnc_id": None, "control_group": "",
                           "compound_id": f"compound:{cpd}", "dose_value": d, "dose_unit": "nM"})
            DC.append(eff * np.log10(d) / 4 + rng.normal(0, 0.03, U))
    DC = np.stack(DC)
    oc = _outcomes(tmp / "sciplex.npz", cc, DC)
    pc = pd.DataFrame(rows_c)
    g02 |= {f"n{c}": {10: "train", 100: "train", 1000: "dev", 10000: "test"}[int(c.split("@")[1])] for c in cc}
    splits = {"G01": g01, "G02": g02, "G06": g06}
    tasks = tmp / "derived" / "tasks" / "v0.1.0"
    # ---- P03 (G02 dev/test parents of context A)
    pan = pd.DataFrame([{"profile": "G02", "partition": g02[f"nA{i:02d}"], "condition_id": ca[i], "node": f"nA{i:02d}",
                         "gene": g, "pool": "expression_stratified", "rank": k, "shortfall": False}
                        for i in range(24, 32) for k, g in enumerate(PANEL)])
    recs = public_p03("D02", "kA", pan, pa, lambda c, g: ASSET, sym)
    lab = {("G02", ca[i], g): _label(DA[i, GENES.index(g)]) for i in range(24, 32) for g in PANEL}
    pan_c = pd.DataFrame([{"profile": "G02", "partition": g02[f"n{c}"], "condition_id": c, "node": f"n{c}", "gene": g,
                           "pool": "expression_stratified", "rank": k, "shortfall": False}
                          for c in cc if g02[f"n{c}"] != "train" for k, g in enumerate(PANEL)])
    recs += public_p03("D06", "sciplex", pan_c, pc, lambda c, g: ASSET, sym)
    lab |= {("G02", c, g): _label(DC[cc.index(c), GENES.index(g)]) for c in cc for g in PANEL}
    _write(tasks, "P03", recs, [gold_p03(r, lab, pol) for r in recs])
    # ---- P04 (context A under G01+G02; context B combinations under G06)
    prof_dir = tasks / "P04" / "private" / "profiles"
    prof_dir.mkdir(parents=True)
    p4 = public_p04("D02", "kA", pa, pa, {"G01": g01, "G02": g02}, lambda c, g: ASSET, sym) + \
        public_p04("D04", "norman", pb, pb, {"G06": g06}, lambda c, g: ASSET, sym)
    g4 = []
    for r in p4:
        o = oa if r.meta["source_id"] == "D02" else ob
        arr = gold_p04_arrays(o, r.meta["condition_id"], r.meta["target_ids"], pol)
        np.savez(prof_dir / f"{r.episode_id}.npz", **arr)
        sha = __import__("hashlib").sha256((prof_dir / f"{r.episode_id}.npz").read_bytes()).hexdigest()
        g4.append(gold_p04(r, sha, pol, "audited_no_known_overlap", n_affected=p04_n_affected(arr)))
    _write(tasks, "P04", p4, g4)
    # ---- P07 (G06 combinations of context B, both variants)
    pan7 = pd.DataFrame([{"profile": "G06", "partition": part, "condition_ab": c, "node_ab": f"n{c}",
                          "condition_a": f"sB{a[5:]}", "node_a": f"nB{a[5:]}", "condition_b": f"sB{b[5:]}",
                          "node_b": f"nB{b[5:]}", "seen": "both_seen", "single_support_ok": True, "source_id": "D04",
                          "store": "norman", "context_key": CTX_B, "gene": g, "pool": "expression_stratified",
                          "rank": k} for c, a, b, part in combos for k, g in enumerate(PANEL)])
    cons_b = pb.set_index("condition_id")
    r7, _ = public_combination("P07", pan7, lambda c: cons_b.loc[c], lambda c, g: ASSET,
                               lambda p, c: {"handle": f"sup-{c}", "sha256": "c" * 64, "n_cells": 100}, sym)
    lab7 = {("G06", c, g): _label(DB[cb.index(c), GENES.index(g)]) for c, _, _, _ in combos for g in PANEL}
    _write(tasks, "P07", r7, [gold_combination(r, lab7, pol, "audited_no_known_overlap", "label_e010") for r in r7])
    contexts = [{"cid": E.context_id("D02", "kA", CTX_A), "outcomes": oa, "context_key": CTX_A, "parents": pa},
                {"cid": E.context_id("D04", "norman", CTX_B), "outcomes": ob, "context_key": CTX_B, "parents": pb},
                {"cid": E.context_id("D06", "sciplex", CTX_C), "outcomes": oc, "context_key": CTX_C, "parents": pc}]
    return {"root": tmp, "src": tasks, "contexts": contexts, "splits": splits, "kn": _Kn()}


def _run(fx, partition="dev", **kw):
    return E.run_episodes(fx["root"], fx["src"], ("P03", "P04", "P07"), partition, contexts=fx["contexts"],
                          splits=fx["splits"], knowledge=fx["kn"], log=lambda *_: None, **kw)


@pytest.fixture(scope="module")
def dev_run(fx):
    dest = fx["root"] / "out_dev"
    return _run(fx, dest=dest), dest


def test_source_layouts(fx, tmp_path):
    p = E.family_paths(E.resolve_source(fx["root"], "v0.1.0"), "P03")
    assert p.episodes == fx["src"] / "P03" / "public" / "episodes.jsonl"
    rel = tmp_path / "releases" / "r1"
    (rel / "public" / "P07").mkdir(parents=True)
    (rel / "public" / "P07" / "episodes.jsonl").write_text("")
    q = E.family_paths(E.resolve_source(tmp_path, "r1"), "P07")
    assert q.gold == rel / "private" / "P07" / "gold.jsonl" and q.meta == rel / "index" / "P07" / "meta.jsonl"
    # selection: P04 yields one item per (profile, episode) of the partition; a cohort file restricts it
    p4 = E.family_paths(fx["src"], "P04")
    its = E.select_items(p4, "dev")
    assert {(i.profile, i.partition) for i in its} == {("G01", "dev"), ("G02", "dev"), ("G06", "dev")}
    keep = sorted({i.episode_id for i in its if i.profile == "G02"})[:2]
    sub = E.select_items(p4, "dev", episode_ids=keep)
    assert {i.episode_id for i in sub} == set(keep) and {i.profile for i in sub} == {"G01", "G02"}
    assert len(E.select_items(p4, "dev", ["G01"], max_parents=3)) == 3


def test_direction3_probabilities_are_distributions_and_score(fx, dev_run):
    run, dest = dev_run
    eps = {json.loads(x)["episode_id"]: json.loads(x)
           for f in ("P03", "P07") for x in (fx["src"] / f / "public" / "episodes.jsonl").read_text().splitlines()}
    n = 0
    for f, prof in (("P03", "G02"), ("P07", "G06")):
        for b in E.BASELINES:
            for line in (dest / "submissions" / b / f / f"{prof}.jsonl").read_text().splitlines():
                sd = json.loads(line)
                Submission.model_validate(sd)
                qs = {q["query_id"]: q for q in eps[sd["episode_id"]]["queries"]}
                assert {a["query_id"] for a in sd["answers"]} == set(qs)  # complete: every query answered
                for a in sd["answers"]:
                    if a.get("abstain"):
                        continue
                    classes = qs[a["query_id"]]["classes"]
                    assert set(a["probabilities"]) == set(classes)
                    assert abs(math.fsum(a["probabilities"].values()) - 1.0) <= 1e-6
                    assert a["label"] == argmax_label(a["probabilities"], classes)
                    n += 1
    assert n > 0
    # every ok baseline's eligible query went through the scorer as "scored"
    for b in OK_SINGLE:
        rows = run.comparator_rows("P03", "G02", b)
        assert rows and all(r.qstatus == "scored" for r in rows if r.eligible)
        assert all(r.probs and set(r.probs) == set(r.classes) for r in rows if r.eligible)
    add7 = run.comparator_rows("P07", "G06", "additive")
    assert add7 and all(r.qstatus == "scored" for r in add7 if r.eligible)
    assert not run.report["parent_flags"]["P07|G06|additive"]  # both singles TRAIN: exact components, no fallback
    s = run.report["summary"]
    assert s["P07|G06|additive"]["balanced_accuracy"] >= s["P07|G06|no_change"]["balanced_accuracy"]
    # P04: delta_profile and ranked_genes artifacts scored with numeric metrics; rows per (profile, episode)
    ms = run.comparator_rows("P04", "G02", "mean_shift")
    q1 = [r for r in ms if r.kind == "numeric_delta"]
    assert q1 and all(r.qstatus == "scored" and r.detail.get("all.mse") is not None for r in q1)
    assert {r.partition for r in ms} == {"dev"}
    g01 = {r.episode_id for r in run.comparator_rows("P04", "G01", "mean_shift")}
    assert {r.episode_id for r in ms} < g01  # G02 dev parents are also G01 dev: one row set per profile
    assert s["P04|G02|mean_shift"]["q01"]["skill_mse_vs_mean_shift"] == pytest.approx(0.0)
    assert run.report["dev_best"]["P03|G02"]["best"] in E.COMPARATOR_CANDIDATES
    sha = run.report["fit_manifest_sha256"]
    assert sha["P03|G02|knn"] != sha["P03|G02|ridge"] and sha["P03|G02|knn"] == sha["P04|G02|knn"]
    test_sha = _run(fx, partition="test", allow_test=True).report["fit_manifest_sha256"]
    assert test_sha["P03|G02|knn"] == sha["P03|G02|knn"]  # the frozen dev fingerprint is the test fit's
    assert "P03|G02" in run.report["cells"] and "P07|G06|components_hidden" in run.report["cells"]
    back = E.load_rows(dest, "P03", "G02", "knn")
    assert [(r.episode_id, r.query_id, r.label) for r in back] == \
        [(r.episode_id, r.query_id, r.label) for r in run.comparator_rows("P03", "G02", "knn")]


def test_non_ok_prediction_is_a_counted_failure(fx, dev_run, monkeypatch):
    run, _ = dev_run
    s = run.report["summary"]
    # additive on single perturbations: not_applicable -> abstains on every query; episodes kept
    add = run.comparator_rows("P03", "G02", "additive")
    elig = [r for r in add if r.eligible]
    assert elig and all(r.qstatus == "abstained" and r.correct == 0.0 and r.label is None for r in elig)
    assert s["P03|G02|additive"]["n_failed"] == len(elig)
    assert s["P03|G02|additive"]["n_episodes"] == s["P03|G02|knn"]["n_episodes"]
    assert run.report["parent_predict_status"]["P03|G02|additive"] == {"not_applicable": 6}
    # a compound whose NAME contains "+" is one chemical intervention (DR-038): ridge has no features for it
    # (unsupported -> failures), whereas a fake "mixed" parse would have made ridge answer
    assert run.report["parent_predict_status"]["P03|G02|ridge"] == {"ok": 4, "unsupported": 2}
    meta = {json.loads(x)["episode_id"]: json.loads(x)
            for x in (fx["src"] / "P03" / "index" / "meta.jsonl").read_text().splitlines()}
    chem = {e for e, m in meta.items() if m["modality"] == "chemical" and m["partition"] == "dev"}
    assert len(chem) == 2 and all(meta[e]["modality"] == "chemical" for e in chem)
    rid = [r for r in run.comparator_rows("P03", "G02", "ridge") if r.eligible]
    assert all((r.qstatus == "abstained") == (r.episode_id in chem) for r in rid)
    assert all(r.qstatus == "scored" for r in run.comparator_rows("P03", "G02", "knn")
               if r.eligible and r.episode_id in chem)
    # ridge with fewer than 20 same-context TRAIN arms (G01 has 16): unsupported -> failed P04 answers
    assert run.report["parent_predict_status"]["P04|G01|ridge"] == {"unsupported": 8}
    r1 = [r for r in run.comparator_rows("P04", "G01", "ridge") if r.eligible]
    assert r1 and all(r.qstatus == "abstained" for r in r1)
    # one parent's kNN prediction fails: only that parent's episodes fail, nothing is dropped
    real = E.predict
    victim = sorted({r.episode_id for r in run.comparator_rows("P03", "G02", "knn")})
    bad_cond = "cA25"

    def patched(fc, q, kn, k=20):
        out = real(fc, q, kn, k)
        if q.condition_id == bad_cond:
            out["knn"] = {"status": "unsupported", "reason": "test"}
        return out

    monkeypatch.setattr(E, "predict", patched)
    run2 = _run(fx)
    kr = run2.comparator_rows("P03", "G02", "knn")
    assert sorted({r.episode_id for r in kr}) == victim
    meta = {json.loads(x)["episode_id"]: json.loads(x)
            for x in (fx["src"] / "P03" / "index" / "meta.jsonl").read_text().splitlines()}
    for r in kr:
        if r.eligible:
            assert (r.qstatus == "abstained") == (meta[r.episode_id]["condition_id"] == bad_cond)
    assert run2.report["parent_predict_status"]["P03|G02|knn"] == {"ok": 5, "unsupported": 1}
    n_bad = sum(r.eligible and meta[r.episode_id]["condition_id"] == bad_cond for r in kr)
    assert run2.report["summary"]["P03|G02|knn"]["n_failed"] == n_bad > 0


_GUARD: dict = {"roots": (), "active": False}


def _install_guard():
    if _GUARD.get("installed"):
        return

    def hook(event, args):
        if event == "open" and _GUARD["active"] and args and isinstance(args[0], (str, bytes, os.PathLike)):
            t = os.path.realpath(os.fsdecode(args[0]))
            if t.startswith(_GUARD["roots"]):
                raise PermissionError(f"prediction phase opened private path {t}")

    sys.addaudithook(hook)  # permanent, but inert unless a test activates it
    _GUARD["installed"] = True


def test_predictions_never_read_gold(fx, monkeypatch):
    _install_guard()
    src = fx["src"]
    _GUARD["roots"] = tuple(os.path.realpath(src / f / "private") + os.sep for f in ("P03", "P04", "P07"))
    paths = {f: E.family_paths(src, f) for f in ("P03", "P04", "P07")}
    _GUARD["active"] = True
    try:
        items = []
        for f in paths:
            its = E.select_items(paths[f], "dev")
            E.attach_episodes(paths[f], its)
            items += its
        pr = E.predict_phase(items, fx["contexts"], fx["splits"], fx["kn"], log=lambda *_: None)
        with pytest.raises(PermissionError):  # the guard is live: gold is unreadable during prediction
            open(paths["P03"].gold).read()
        with pytest.raises(PermissionError):
            np.load(next(paths["P04"].profiles.glob("*.npz")))
    finally:
        _GUARD["active"] = False
    rows, _ = E.score_phase(items, pr, paths)
    assert rows[("P03", "G02", "knn")]
    # and in the full run, gold is first opened only after every prediction exists
    seen = {"predicted": False}
    real_pred, real_gold = E.predict_phase, E._gold_records

    def pred(*a, **k):
        out = real_pred(*a, **k)
        seen["predicted"] = True
        return out

    def gold(*a, **k):
        assert seen["predicted"], "gold read before the prediction phase finished"
        return real_gold(*a, **k)

    monkeypatch.setattr(E, "predict_phase", pred)
    monkeypatch.setattr(E, "_gold_records", gold)
    _run(fx)


def test_rows_align_one_to_one_with_model_rows(fx, dev_run):
    run, _ = dev_run
    eps = [json.loads(x) for x in (fx["src"] / "P03" / "public" / "episodes.jsonl").read_text().splitlines()]
    golds = {json.loads(x)["episode_id"]: json.loads(x)
             for x in (fx["src"] / "P03" / "private" / "gold.jsonl").read_text().splitlines()}
    model = []
    for ep in eps:
        g = golds[ep["episode_id"]]
        if g["provenance"]["partition"] != "dev":
            continue
        epm, gm = Episode.model_validate(ep), Gold.model_validate(g)
        sub = oracle_submission(epm, gm)
        res = score_episode(epm, gm, "ok", Submission.model_validate(sub))
        model += episode_rows("model", 0, ep, g, res.status, {r.query_id: r.row() for r in res.queries},
                              {a["query_id"]: a for a in sub["answers"]})
    for b in E.BASELINES:
        cmp = run.comparator_rows("P03", "G02", b)
        assert {(r.episode_id, r.query_id) for r in cmp} == {(r.episode_id, r.query_id) for r in model}
        assert len(cmp) == len(model)
        pairs = align(model, cmp, by_parent=False)
        assert len(pairs) == sum(r.eligible for r in model)
        assert metric_fn("balanced_accuracy")(pairs)[0] == 1.0  # the oracle "model"
    # P04: a model that failed every trial still aligns 1:1 with the profile's comparator rows
    eps4 = {json.loads(x)["episode_id"]: json.loads(x)
            for x in (fx["src"] / "P04" / "public" / "episodes.jsonl").read_text().splitlines()}
    g4 = {json.loads(x)["episode_id"]: json.loads(x)
          for x in (fx["src"] / "P04" / "private" / "gold.jsonl").read_text().splitlines()}
    cmp4 = run.comparator_rows("P04", "G02", "mean_shift")
    model4 = []
    for eid in sorted({r.episode_id for r in cmp4}):
        epm, gm = Episode.model_validate(eps4[eid]), Gold.model_validate(g4[eid])
        res = score_episode(epm, gm, "missing_submission", None)
        model4 += episode_rows("model", 0, eps4[eid], g4[eid], res.status,
                               {r.query_id: r.row() for r in res.queries}, {})
    assert len(align(model4, cmp4, by_parent=False)) == sum(r.eligible for r in model4) > 0


def test_test_partition_refused_without_allow_test(fx):
    with pytest.raises(PermissionError):
        _run(fx, partition="test")
    with pytest.raises(PermissionError):
        E.evaluate_episodes(fx["root"], fx["src"], ["P03"], "test", contexts=fx["contexts"], splits=fx["splits"],
                            knowledge=fx["kn"], log=lambda *_: None)
    run = _run(fx, partition="test", allow_test=True)
    rows = run.comparator_rows("P03", "G02", "knn")
    assert rows and {r.partition for r in rows} == {"test"}
    assert run.report["dev_best"] == {}  # the comparator rule is computed on dev only
