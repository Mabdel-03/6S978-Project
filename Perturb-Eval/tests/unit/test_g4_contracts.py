"""G4 contract tests not covered elsewhere (spec §22): T-D09, T-L06 (schema level) and T-L08.

* T-D09 unbiased headline selection: swapping model and baseline predictions cannot change which episodes or queries
  enter a headline. Every selector (pilot plan, cohort exclusion, P04 evaluation sets, paired alignment, cell
  denominators) reads metadata or gold only.
* T-L06 reference path isolation: no gold-only field can exist in a public episode. Public models are strict
  (unknown keys rejected), and no public model declares a gold field. The data-level scan of every built task set is
  ``tasks.contracts`` (its own test is below).
* T-L08 conversation and cache isolation: an interpretation-view request cannot alter a later prediction's input
  state or cache identity. The chat engine is stateless per request, request ids are pure functions of the public
  episode, and profile caches are content-addressed on the exact model input.
"""

from __future__ import annotations

import dataclasses
import inspect
import json

import numpy as np
import pytest

from perturb_eval.analysis.aggregate import QRow, summarize_cell
from perturb_eval.analysis.primary import align
from perturb_eval.hashing import request_id, sha256_obj
from perturb_eval.runs import pilot
from perturb_eval.schemas import episode as pub
from perturb_eval.schemas.episode import Episode
from perturb_eval.schemas.gold import Gold, GoldQuery, MechanismReference, Provenance
from perturb_eval.scoring.profile_scorer import gold_sets

PRED_FIELDS = ("qstatus", "estatus", "correct", "label", "probs")


def _rows(system, labels, eligible):
    out = []
    for i, (lab, el) in enumerate(zip(labels, eligible)):
        out.append(QRow(system, 0, "P03", "full", "test", f"e{i // 2}", f"q{i % 2:02d}", "direction3", f"G{i}",
                        f"T{i // 4}", {"exposure": "none"}, el, "scored" if lab else "missing",
                        "ok" if lab else "invalid_output", (1.0 if lab == "up" else 0.0) if lab else None, lab, "up",
                        {lab: 1.0} if lab else None, ["down", "equivalent_mean", "up"]))
    return out


def _swap(a, b):
    """The same rows with the prediction fields exchanged between system and comparator."""
    a2 = [dataclasses.replace(x, **{f: getattr(y, f) for f in PRED_FIELDS}) for x, y in zip(a, b)]
    b2 = [dataclasses.replace(y, **{f: getattr(x, f) for f in PRED_FIELDS}) for x, y in zip(a, b)]
    return a2, b2


def test_t_d09_paired_alignment_and_denominators_ignore_predictions():
    elig = [True, True, False, True, True, True, False, True]
    a = _rows("model", ["up", None, "down", "up", "equivalent_mean", "up", "up", None], elig)  # two model failures
    b = _rows("baseline", ["down"] * 8, elig)
    keys = [(x.episode_id, x.query_id) for x, _ in align(a, b, by_parent=False)]
    a2, b2 = _swap(a, b)
    assert [(x.episode_id, x.query_id) for x, _ in align(a2, b2, by_parent=False)] == keys
    assert len(keys) == sum(elig)  # failures stay in the pair set (scored as incorrect), never dropped
    for x, y in ((a, a2), (b, b2)):
        cx, cy = summarize_cell(x), summarize_cell(y)
        assert (cx["n_queries"], cx["n_eligible"], cx["n_clusters"]) == (cy["n_queries"], cy["n_eligible"],
                                                                         cy["n_clusters"])


def test_t_d09_selectors_take_no_prediction_input():
    banned = {"pred", "prediction", "predictions", "submission", "submissions", "answers", "rows", "scores",
              "ledger", "run_dir", "run_id", "system"}
    for fn in (pilot.select_family, pilot.write_plan, pilot.cohort_exclusions, pilot.exposed_lineage, gold_sets):
        params = set(inspect.signature(fn).parameters)
        assert not params & banned, (fn.__name__, params & banned)


def test_t_d09_p04_evaluation_sets_are_gold_only():
    rng = np.random.default_rng(3)
    n = 60
    gold = {"genes": np.array([f"HGNC:{i}" for i in range(n)]), "delta": rng.normal(0, 1, n),
            "se": np.full(n, 0.1), "eligible": np.ones(n, bool), "target": np.zeros(n, bool),
            "affected_sign": np.sign(rng.normal(0, 1, n)).astype(np.int64)}
    s1 = {k: v.tolist() for k, v in gold_sets(gold).items()}
    gold2 = {**gold, "genes": gold["genes"].copy()}
    s2 = {k: v.tolist() for k, v in gold_sets(gold2).items()}
    assert s1 == s2 and len(s1["gold_top20"]) == 20


def test_t_d09_pilot_selection_is_unchanged_by_prediction_files(tmp_path):
    fam = tmp_path / "P03"
    (fam / "index").mkdir(parents=True)
    (fam / "public").mkdir()
    metas = [{"episode_id": f"pe-{i:03d}", "membership": {"G02": "dev"}, "unit": f"u{i // 2}"} for i in range(40)]
    (fam / "index" / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in metas) + "\n")
    (fam / "public" / "episodes.jsonl").write_text("")
    spec = {"pair_key": ["unit"], "n_units": 7}
    cfg = {"partition": "dev", "salt": "s", "draws": {"multi_draw_fraction": 0.3}}
    before = pilot.select_family(tmp_path, "P03", spec, cfg)
    (fam / "predictions.jsonl").write_text(json.dumps({"episode_id": "pe-000", "label": "up"}) + "\n")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "ledger.jsonl").write_text("{}\n")
    assert pilot.select_family(tmp_path, "P03", spec, cfg) == before
    assert before["n_units"] == 7 and before["n_episodes"] == 14


GOLD_ONLY = ({f.name for f in dataclasses.fields(QRow)} & {"gold", "correct"}) | set(GoldQuery.model_fields) | {
    "mechanism_reference", "truth_type", "label_policy_sha256", "provenance"} | set(MechanismReference.model_fields)
SHARED = {"query_id", "schema_version", "episode_id"}  # identifiers present on both sides by design


def test_t_l06_no_public_model_declares_a_gold_field():
    public_models = [v for v in vars(pub).values() if isinstance(v, type) and hasattr(v, "model_fields")
                     and v.__module__ == pub.__name__]
    assert Episode in public_models
    for m in public_models:
        leak = (set(m.model_fields) & GOLD_ONLY) - SHARED
        assert not leak, (m.__name__, leak)
    assert set(Provenance.model_fields) - SHARED - {"parent_episode_id"} <= GOLD_ONLY | set(Provenance.model_fields)


def test_t_l06_public_episode_rejects_any_gold_key():
    from test_g5_prompting import _p03_episode

    ep, _ = _p03_episode()
    d = ep.model_dump(mode="json")
    for key in ("mechanism_reference", "provenance", "truth_type"):
        with pytest.raises(Exception):
            Episode.model_validate({**d, key: None})
    q = dict(d["queries"][0])
    for key in ("categorical_label", "label_state", "point_estimate", "eligible", "accepted_alternatives"):
        with pytest.raises(Exception):
            Episode.model_validate({**d, "queries": [{**q, key: None}] + d["queries"][1:]})


def test_t_l08_request_identity_is_a_pure_function_of_the_public_inputs():
    params = set(inspect.signature(request_id).parameters)
    assert params == {"run_id", "system_config_sha256", "model_manifest_sha256", "episode_public_sha256", "view",
                      "draw_index"}
    kw = dict(run_id="r", system_config_sha256="c" * 64, model_manifest_sha256="d" * 64,
              episode_public_sha256="e" * 64, view="full", draw_index=0)
    first = request_id(**kw)
    request_id(**{**kw, "episode_public_sha256": "f" * 64, "view": "evidence_only"})  # an interpretation view
    assert request_id(**kw) == first


def test_t_l08_chat_engine_carries_no_state_between_requests(tmp_path):
    import test_g5_chat_engine as t

    from perturb_eval.models.prompting import PublicAssets
    from perturb_eval.services.app import FrontEnd, FrontEndConfig
    from perturb_eval.services.openai_engine import ChatEngine

    fake = t.Fake()
    srv, url = t._server(fake)
    try:
        ep, _ = t._p03_episode()
        interp = ep.model_copy(update={"episode_id": "pe-interp01", "question": "INTERPRETATION-VIEW CANARY 7f3a"})
        bodies = {}
        for order in (("pred",), ("interp", "pred")):
            eng = ChatEngine("qwen3_8b_think", url, "k", "served", t.SERVING, PublicAssets(None))
            cfg = FrontEndConfig(run_id="r1", system_id="qwen3_8b_think", system_config_sha256="c" * 64,
                                 model_manifest_sha256="d" * 64, token="t", run_dir=tmp_path / "-".join(order),
                                 writer="w1")
            core = FrontEnd(cfg, eng)
            for which in order:
                e = ep if which == "pred" else interp
                req = t._req(e, core)
                core.handle(req)
            bodies[order] = (req.request_id, json.dumps(fake.bodies[-1], sort_keys=True))
        assert bodies[("pred",)] == bodies[("interp", "pred")]
        assert "CANARY" not in bodies[("interp", "pred")][1]
    finally:
        srv.shutdown()


def test_t_l08_profile_cache_identity_is_the_exact_model_input(tmp_path):
    from test_g5_prompting import _p03_episode

    from perturb_eval.services.c2s_engine import C2SRuntime

    ep, asset = _p03_episode()
    ids = sorted({q.readout.id for q in ep.queries} | {f"HGNC:{i}" for i in range(1, 40)})
    vals = np.linspace(40, 1, len(ids)).astype(np.float32)
    d = tmp_path / "pa" / "controls"
    d.mkdir(parents=True)
    for name, v in (("a.npz", vals), ("b.npz", vals[::-1].copy())):
        np.savez(d / name, hgnc_ids=np.array(ids), symbols=np.array([f"SYM{h[5:]}" for h in ids]),
                 mean_tp10k=v, mean_log1p_tp10k=np.log1p(v))
    (d / "index.json").write_text(json.dumps({asset["handle"]: {"path": "a.npz", "sha256": "e" * 64},
                                              "ctrl-other": {"path": "b.npz", "sha256": "f" * 64}}))
    eng = C2SRuntime("c2s_scale_2b", tmp_path / "pa", tmp_path / "cache", "d" * 64, 8192,
                     base_url="http://127.0.0.1:9", api_key="k", served_model="served")  # the cache-keying runtime
    sym = {}
    k_pred = eng.spec(ep.interventions, asset["handle"], sym).key
    # an interpretation view of the same intervention on the same control is the same model input: same key,
    # whatever episode, family or view asks; a different control is a different input: a different key
    interp = ep.model_copy(update={"episode_id": "pe-interp01", "task_family": "I02"})
    assert eng.spec(interp.interventions, asset["handle"], sym).key == k_pred
    assert eng.spec(ep.interventions, "ctrl-other", sym).key != k_pred
    assert sha256_obj(sorted(inspect.signature(eng.spec).parameters)) == sha256_obj(
        sorted(["interventions", "handle", "symbol_of"]))


# ------------------------------------------------------------------ G4 data-level scan (tasks.contracts)
def _write_set(root, ep, gold_rows, fam="P03", public_override=None):
    d = root / "derived" / "tasks" / "ts" / fam
    (d / "public").mkdir(parents=True)
    (d / "private").mkdir()
    (d / "public" / "episodes.jsonl").write_text((public_override or ep.model_dump_json()) + "\n")
    (d / "private" / "gold.jsonl").write_text("\n".join(json.dumps(g) for g in gold_rows) + "\n")


def _gold(ep, label="up", lineage=("cond:x",), qids=None):
    from perturb_eval.scoring.episode_scorer import SCORER_VERSION

    return {"schema_version": ep.schema_version, "episode_id": ep.episode_id, "truth_type": "measured_label",
            "inference_scope": "conditional_screen", "label_policy_id": "p", "label_policy_sha256": None,
            "scorer": {"family": "P03", "version": SCORER_VERSION, "config": {}},
            "queries": [{"query_id": q, "eligible": True, "ineligibility_reason": None, "label_state": None,
                         "categorical_label": label, "point_estimate": None, "interval": None,
                         "eligible_metrics": [], "accepted_alternatives": [], "cluster_id": "T", "experimental_units": [],
                         "strata": {}} for q in (qids or [x.query_id for x in ep.queries])],
            "mechanism_reference": None,
            "provenance": {"source_ids": ["D02"], "lineage_component_ids": list(lineage), "split_profile": "G02",
                           "partition": "dev", "parent_episode_id": ep.parent_episode_id}}


def test_g4_scan_passes_a_clean_set_and_catches_each_planted_defect(tmp_path):
    from test_g5_prompting import _p03_episode

    from perturb_eval.schemas.enums import TruthType
    from perturb_eval.tasks.contracts import scan

    ep, _ = _p03_episode()
    tt = next(iter(TruthType)).value

    def run(name, gold_rows, ep_=ep):
        root = tmp_path / name
        for g in gold_rows:
            g["truth_type"] = tt
        _write_set(root, ep_, gold_rows)
        return scan(root, ["ts"])["task_sets"]["ts"]["P03"]

    clean = run("clean", [_gold(ep)])
    assert clean["pass"] and clean["n_episodes"] == 1 and clean["task_card"], clean
    # a hidden free-text reference that the public question repeats -> T-L06 hit
    leak_ep = ep.model_copy(update={"question": (ep.question or "") + " Hint: ATF6 branch dominates here."})
    hit = run("leak", [_gold(leak_ep, label="ATF6 branch dominates")], leak_ep)
    assert not hit["pass"] and hit["secret_hits_total"] == 1
    # a class name that is one of the public options is not a secret
    assert run("option", [_gold(ep, label="equivalent_mean")])["pass"]
    nolin = run("nolineage", [_gold(ep, lineage=())])
    assert not nolin["pass"] and any("lineage" in p for p in nolin["problems"])
    qmis = run("qids", [_gold(ep, qids=[q.query_id for q in ep.queries][:-1])])
    assert not qmis["pass"] and any("query ids differ" in p for p in qmis["problems"])


def test_g4_scan_family_filter_scans_only_the_named_families(tmp_path):
    """Addendum scans (P05 k7, P06, P09 after G4) read only the named family directories."""
    from test_g5_prompting import _p03_episode

    from perturb_eval.schemas.enums import TruthType
    from perturb_eval.tasks.contracts import main, scan

    ep, _ = _p03_episode()
    g = _gold(ep)
    g["truth_type"] = next(iter(TruthType)).value
    _write_set(tmp_path, ep, [g], fam="P03")
    _write_set(tmp_path, ep, [g], fam="P04", public_override="{not json")  # would fail if it were read
    assert set(scan(tmp_path, ["ts"], ["P03"])["task_sets"]["ts"]) == {"P03"}
    assert scan(tmp_path, ["ts"], ["P03"])["pass"]
    out = tmp_path / "r.json"
    assert main(["--root", str(tmp_path), "--task-set", "ts", "--family", "P03", "--out", str(out)]) == 0
    assert main(["--root", str(tmp_path), "--task-set", "ts", "--family", "P99", "--out", str(out)]) == 1
