"""Fit every baseline per (split profile, store context) on TRAIN arms and score one partition's P03/P04 gold.

G3 runs this on DEV only (sanity of labels and the baseline floor); the test partition is refused unless
``allow_test`` is set by the final grid (G9). Support for kNN transfer comes from every other context's TRAIN arms of
the same profile (e.g. the same target in RPE1 for a held-out K562 arm under G04). Each fit's manifests pass
``support.preflight`` before any prediction is made (T-L07).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..scoring import metrics as M
from .models import BASELINES, CLASSES, Query, class_probs, fit_context, predict
from .support import SupportPolicy, SupportView, preflight

UNIT_TO_NM = {"nM": 1.0, "uM": 1e3, "µM": 1e3, "mM": 1e6, "pM": 1e-3}
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}


def condition_meta(parents, context_key: str) -> dict[str, dict[str, Any]]:
    out = {}
    for r in parents.itertuples(index=False):
        kinds = sorted({c.split(":", 1)[0] for c in str(r.intervention_key).split("+")})
        modality = kinds[0] if len(kinds) == 1 else "mixed"
        if modality == "chemical":
            targets = (str(r.compound_id),)
            unit = getattr(r, "dose_unit", None)
            dv = getattr(r, "dose_value", None)
            dose = float(dv) * UNIT_TO_NM[unit] if (unit in UNIT_TO_NM and dv is not None and dv == dv) else None
        else:
            targets = tuple(sorted(str(r.hgnc_id).split("+")))
            dose = None
        out[r.condition_id] = {"targets": targets, "modality": modality, "dose_nM": dose, "context": context_key,
                               "node": r.node}
    return out


def score_rows(true_idx: list[int], probs: np.ndarray, keys: list[tuple[str, str]], d_pred: np.ndarray,
               d_true: np.ndarray) -> dict[str, Any]:
    pred = probs.argmax(1)
    return {"n": len(true_idx),
            "within_gene_auroc": M.within_gene_ovr_auroc(keys, probs, true_idx, 3),
            "accuracy": M.accuracy(pred.tolist(), true_idx),
            "balanced_accuracy": M.balanced_accuracy(pred.tolist(), true_idx, [0, 1, 2]),
            "macro_f1": M.macro_f1(pred.tolist(), true_idx, [0, 1, 2]),
            "brier": M.brier_multiclass(probs, true_idx), "log_loss": M.log_loss(probs, true_idx),
            "true_class_distribution": M.class_distribution([CLASSES[i] for i in true_idx]),
            "predicted_class_distribution": M.class_distribution([CLASSES[i] for i in pred]),
            "delta_mae": float(np.mean(np.abs(d_pred - d_true))) if len(d_true) else None}


def evaluate(contexts: list[dict[str, Any]], splits: dict[str, dict[str, str]], knowledge, partition: str = "dev",
             allow_test: bool = False, eps: float = 0.10, label_col: str = "label_e010",
             profiles: Iterable[str] | None = None, log=print) -> dict[str, Any]:
    """``contexts``: [{cid, outcomes, parents (DataFrame with node), context_key, labels (DataFrame of ONE partition)}]."""
    if partition == "test" and not allow_test:
        raise PermissionError("baseline evaluation on the test partition is reserved for the final grid (G9)")
    metas = {c["cid"]: condition_meta(c["parents"], c["context_key"]) for c in contexts}
    allmeta = {cid: m for d in metas.values() for cid, m in d.items()}
    is_chem = {k: any(m["modality"] == "chemical" for m in d.values()) for k, d in metas.items()}
    results: dict[str, Any] = {}
    manifests_digest: dict[str, str] = {}
    for prof in sorted(profiles or splits):
        pol = SupportPolicy(prof, splits[prof])
        views = {c["cid"]: SupportView(c["outcomes"], {k: m["node"] for k, m in metas[c["cid"]].items()}, pol, "fit")
                 for c in contexts}
        for c in contexts:
            lab = c["labels"]
            lab = lab[(lab.profile == prof) & (lab.partition == partition) & lab.eligible]
            if not len(lab):
                continue
            chem = is_chem[c["cid"]]
            others = [v for k, v in views.items() if k != c["cid"] and is_chem[k] == chem]  # same modality family
            fc = fit_context(prof, views[c["cid"]], others, allmeta, knowledge, eps=eps)
            manifests_digest.update({f"{k}@{c['cid']}": v for k, v in preflight(fc.manifests, {prof: pol}).items()})
            o = c["outcomes"]
            per: dict[str, dict[str, list]] = {b: {"t": [], "p": [], "k": [], "dp": [], "dt": []} for b in BASELINES}
            status: Counter = Counter()
            for cid, rows in lab.groupby("condition_id", sort=True):
                m = metas[c["cid"]][cid]
                q = Query(cid, m["targets"], m["modality"], m["dose_nM"])
                pr = predict(fc, q, knowledge)
                det = rows[rows[label_col].isin(CLASSES)]
                if not len(det):
                    continue
                gi = [o.pos[g] for g in det.gene]
                t = [CLS_IDX[x] for x in det[label_col]]
                for b in BASELINES:
                    rec = pr[b]
                    status[f"{b}:{rec['status']}"] += 1
                    if rec["status"] != "ok":
                        continue
                    acc = per[b]
                    acc["t"] += t
                    acc["p"].append(class_probs(rec, gi, eps))
                    acc["k"] += [(cid, g) for g in det.gene]
                    acc["dp"].append(np.asarray(rec["delta"])[gi])
                    acc["dt"].append(det.delta.to_numpy())
            out = {"n_train_same_context": fc.n_train, "status": dict(status)}
            for b, acc in per.items():
                if acc["t"]:
                    out[b] = score_rows(acc["t"], np.concatenate(acc["p"]), acc["k"], np.concatenate(acc["dp"]),
                                        np.concatenate(acc["dt"]))
            results[f"{prof}/{c['cid']}"] = out
            log(f"[baselines] {prof} {c['cid']} n_train={fc.n_train} "
                + " ".join(f"{b}={out[b]['within_gene_auroc']['macro']:.3f}" for b in BASELINES if b in out))
    return {"partition": partition, "label_column": label_col, "eps": eps, "results": results,
            "fit_manifest_digests": manifests_digest}


def write(report: dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    return dest
