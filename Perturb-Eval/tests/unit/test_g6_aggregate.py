"""G6/G9 host aggregation: joins verified trials, verifier rows, submissions and release gold; denominators keep
model failures as incorrect; unsupported/infra are reported, not scored; output is deterministic (T-A09)."""

from __future__ import annotations

import json
from pathlib import Path

from perturb_eval.analysis.aggregate import aggregate, cluster_bootstrap_ci, markdown


def _w(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))


def _fixture(tmp: Path) -> Path:
    root = tmp / "pe"
    rel = root / "releases" / "relA"
    eps, golds, tasks = [], [], {}
    # 4 perturbations x 3 genes, P01 binary_de; gene G1 DE in perts 0,1
    for k in range(4):
        eid = f"pe-ep{k:010d}"
        eps.append({"episode_id": eid, "task_family": "P01", "baseline_inputs": [],
                    "queries": [{"query_id": f"q0{j + 1}", "prediction_kind": "binary_de", "classes": ["de", "not_de"],
                                 "readout": {"kind": "gene", "id": f"G{j}"}} for j in range(3)]})
        golds.append({"episode_id": eid, "provenance": {"partition": "dev"},
                      "queries": [{"query_id": f"q0{j + 1}", "eligible": True, "cluster_id": f"k562:P{k}",
                                   "categorical_label": "de" if (j == 1 and k < 2) or (j == 2 and k == 3) else "not_de",
                                   "strata": {"subset": "k562", "view": "metadata_only"}} for j in range(3)]})
        tasks[f"pe-t{k:011d}"] = eid
    _w(rel / "public" / "P01" / "episodes.jsonl", "".join(json.dumps(e) + "\n" for e in eps))
    _w(rel / "private" / "P01" / "gold.jsonl", "".join(json.dumps(g) + "\n" for g in golds))
    sub = root / "harbor" / "relA" / "singularity" / "s1"
    _w(sub / "subset.json", {"release": "relA", "tasks": tasks})
    rd = root / "runs" / "r" / "harbor" / "sysA" / "20261207T000000Z"
    cls = {tn: {"class": "packaged", "family": "P01", "episode_id": eid} for tn, eid in tasks.items()}
    cls["pe-unsupported"] = {"class": "declared_unsupported", "family": "S01", "episode_id": "x"}
    _w(rd / "classification.json", cls)
    _w(rd / "receipt.json", {"system": "sysA", "draw": 0, "subset": str(sub), "classes": {"packaged": 4},
                             "n_trials": 4, "passed": True, "complete": True})
    for k, (tn, eid) in enumerate(sorted(tasks.items())):
        t = rd / "jobs" / "package" / f"{tn}__x"
        _w(t / "result.json", {"task_name": tn, "config": {"agent": {"name": "pe"}}, "verifier_environment_mode": "separate"})
        if k == 3:  # model failure: invalid output, no per-query rows, no submission
            _w(t / "verifier" / "metrics.json", {"status": "invalid_output"})
            _w(t / "verifier" / "reward.json", {"reward": 0.0})
            continue
        g = golds[k]
        rows, answers = [], []
        for j, q in enumerate(g["queries"]):
            p_de = 0.9 if q["categorical_label"] == "de" else 0.2
            lab = "de" if p_de > 0.5 else "not_de"
            rows.append({"query_id": q["query_id"], "eligible": True, "scored": True, "status": "scored",
                         "correct": 1.0 if lab == q["categorical_label"] else 0.0, "label": lab,
                         "gold": q["categorical_label"]})
            answers.append({"query_id": q["query_id"], "probabilities": {"de": p_de, "not_de": 1 - p_de}})
        _w(t / "verifier" / "metrics.json", {"status": "ok"})
        _w(t / "verifier" / "reward.json", {"reward": 1.0})
        _w(t / "verifier" / "per_query.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        _w(t / "artifacts" / "logs" / "artifacts" / "submission.json", {"answers": answers})
    return rd


def test_aggregate_denominators_distributions_and_determinism(tmp_path):
    rd = _fixture(tmp_path)
    root = tmp_path / "pe"
    s1 = aggregate([rd], root)
    s2 = aggregate([rd], root)
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)  # T-A09
    c = s1["cells"]["sysA|0|P01|metadata_only"]
    assert c["n_episodes"] == 4 and c["n_eligible"] == 12
    assert c["episode_status"] == {"invalid_output": 1, "ok": 3}
    assert c["mean_correct"] == round(9 / 12, 6)  # the failed episode's 3 queries count as incorrect
    assert c["predicted_class_distribution"]["<failed>"] == 3
    assert sum(c["gold_class_distribution"].values()) == 12
    auc = c["auroc"]["by_group"]["k562"]
    assert auc["n_filled_0.5"] == 3 and auc["auroc_within_gene"] is not None
    assert s1["receipts"][0]["declared_unsupported_by_family"] == {"S01": 1}
    assert "sysA" in markdown(s1)


def test_cluster_bootstrap_ci_brackets_the_mean_and_is_seeded():
    v = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    c = ["a", "a", "b", "b", "c", "c", "d", "d"]
    lo, hi = cluster_bootstrap_ci(v, c)
    assert lo <= sum(v) / len(v) <= hi and (lo, hi) == cluster_bootstrap_ci(v, c)
