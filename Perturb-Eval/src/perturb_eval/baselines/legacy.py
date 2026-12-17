"""Legacy G00 (P01 DE, P02 direction) non-LLM baselines (spec §12; plan B1, B3, B6; DR-029).

Fit data. Every baseline is fitted ONLY on ``tasks.legacy.legacy_fit_rows``: the official TRAIN rows of each
(subset, kind) file minus every dev-carve perturbation of the same cell line (both kinds; for K562 both subsets).
One fit serves dev and test, so dev selection never sees a row the test fit would not. Fits are per (subset, kind)
(B1: K562 and K562-Set splits are inconsistent, so they never share rows). The episode target is asserted absent from
the fit perturbations (a hard leakage failure otherwise).

Inputs at prediction time are the PUBLIC episode only: cell line, the CRISPRi target, the readout IDs, and the query
classes. The subset is recovered from public fields (K562 gene readouts -> k562, set readouts -> k562_set).

Baselines (positive class: ``de`` for P01, ``up`` for P02; probabilities for both classes, label = argmax):
* ``legacy_base_rate``: p = TRAIN positive rate of the (subset, kind) file. Constant, so within-gene AUROC = 0.5.
* ``perturbqa_within_gene_prior``: p_g = (k_g + a*p0) / (n_g + a), the readout's TRAIN positive rate across
  perturbations, shrunk to the base rate (a = 1). Constant per readout gene, so its within-gene AUROC is 0.5 by
  construction: it is the pooled-accuracy floor that a model must beat with perturbation-specific signal.
* ``legacy_knn``: perturbation-specific transfer. Similarity of target t to a TRAIN perturbation t' is the Jaccard
  index of their pinned knowledge terms (leaf Reactome pathways + leaf HGNC groups; ``baselines.models._terms``).
  The k = 20 most similar TRAIN perturbations with similarity > 0 (ties by symbol) vote on each readout they share:
  p = (sum s*y + a*p_g) / (sum s + a), a = 1, shrunk to the readout's gene prior. With no knowledge terms or no
  neighbour, p = p_g. k and a are fixed a priori (no dev tuning).

The baselines ignore ``baseline_inputs``: both views get identical answers (a control profile is constant across
perturbations of one cell line, so it cannot carry within-gene signal; the measured families' control-expression
baseline covers that case).

Scoring goes through the vendored verifier code (``score_episode`` on validated ``Episode``/``Gold``/``Submission``),
and aggregation through ``analysis.aggregate.episode_rows``/``cells_of``, so the tables are the ones a Harbor run of
the same submissions would give (G8 checks host == container on fixtures).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from ..tasks.legacy import CELL_LINE, _readout, dev_union_by_cell, legacy_fit_rows
from .models import _terms

LEGACY_BASELINES = ("legacy_base_rate", "perturbqa_within_gene_prior", "legacy_knn")
FAMILY_KIND = {"P01": "de", "P02": "dir"}
POSITIVE = {"de": "de", "dir": "up"}
NEGATIVE = {"de": "not_de", "dir": "down"}
K_NEIGHBOURS = 20
ALPHA = 1.0


class LegacyLeak(RuntimeError):
    """An episode target is present in its fit rows (hard stop: leakage)."""


@dataclass
class FileFit:
    subset: str
    kind: str
    p0: float
    gene_n: dict[str, int]
    gene_k: dict[str, int]
    pert_labels: dict[str, dict[str, int]]
    pert_target: dict[str, str]
    pert_terms: dict[str, frozenset[str]]
    manifest: dict[str, Any] = field(default_factory=dict)

    def gene_prior(self, rid: str) -> float:
        return (self.gene_k.get(rid, 0) + ALPHA * self.p0) / (self.gene_n.get(rid, 0) + ALPHA)


def _target_id(pert: str, resolve: Callable[[str], str | None]) -> str:
    h = resolve(pert)
    return h if h else f"symbol:{pert}"


def fit_legacy(rows_by_sk: dict[tuple[str, str], list], resolve: Callable[[str], str | None], knowledge
               ) -> dict[tuple[str, str], FileFit]:
    fit_rows = legacy_fit_rows(rows_by_sk)
    union = dev_union_by_cell(rows_by_sk)
    out = {}
    for (sub, kind), rs in sorted(fit_rows.items()):
        assert all(r.split == "train" for r in rs) and not any(r.pert in union[CELL_LINE[sub]] for r in rs)
        y = [1 if r.label == "1" else 0 for r in rs]
        gene_n: dict[str, int] = defaultdict(int)
        gene_k: dict[str, int] = defaultdict(int)
        pert_labels: dict[str, dict[str, int]] = defaultdict(dict)
        for r, yy in zip(rs, y):
            rid = _readout(sub, r.gene, resolve)["id"]
            gene_n[rid] += 1
            gene_k[rid] += yy
            pert_labels[r.pert][rid] = yy
        tgt = {p: _target_id(p, resolve) for p in pert_labels}
        terms = {p: frozenset(_terms(knowledge, [t])) if t.startswith("HGNC:") else frozenset() for p, t in tgt.items()}
        ids = hashlib.sha256("".join(sorted(r.legacy_id + "\n" for r in rs)).encode()).hexdigest()
        out[(sub, kind)] = FileFit(sub, kind, sum(y) / len(y), dict(gene_n), dict(gene_k), dict(pert_labels), tgt,
                                   terms, {"subset": sub, "kind": kind, "n_rows": len(rs),
                                           "n_perturbations": len(pert_labels), "positive_rate": sum(y) / len(y),
                                           "n_perts_with_terms": sum(1 for v in terms.values() if v),
                                           "fit_rows_sha256": ids, "partitions": ["train"],
                                           "excluded_dev_union": len(union[CELL_LINE[sub]])})
    return out


def subset_of(ep: dict) -> tuple[str, str]:
    kind = FAMILY_KIND[ep["task_family"]]
    cl = ep["context"]["cell_line"]
    if cl == "K562":
        kinds = {q["readout"]["kind"] for q in ep["queries"]}
        sub = "k562_set" if kinds == {"set"} else "k562"
    else:
        sub = {v: k for k, v in CELL_LINE.items() if k != "k562_set"}[cl]
    return sub, kind


class LegacyPredictor:
    def __init__(self, fits: dict[tuple[str, str], FileFit], knowledge):
        self.fits = fits
        self.kn = knowledge
        self._nb: dict[tuple, list[tuple[float, str]]] = {}

    def neighbours(self, f: FileFit, target: str) -> list[tuple[float, str]]:
        key = (f.subset, f.kind, target)
        if key not in self._nb:
            if target in set(f.pert_target.values()):
                raise LegacyLeak(f"{f.subset}-{f.kind}: target {target} is in the fit rows")
            tt = frozenset(_terms(self.kn, [target])) if target.startswith("HGNC:") else frozenset()
            sims = []
            if tt:
                for p, pt in f.pert_terms.items():
                    if pt:
                        s = len(tt & pt) / len(tt | pt)
                        if s > 0:
                            sims.append((-s, p))
            sims.sort()
            self._nb[key] = [(-s, p) for s, p in sims[:K_NEIGHBOURS]]
        return self._nb[key]

    def p_positive(self, name: str, f: FileFit, target: str, rid: str) -> float:
        if name == "legacy_base_rate":
            return f.p0
        pg = f.gene_prior(rid)
        if name == "perturbqa_within_gene_prior":
            return pg
        if name == "legacy_knn":
            num, den = ALPHA * pg, ALPHA
            for s, p in self.neighbours(f, target):
                y = f.pert_labels[p].get(rid)
                if y is not None:
                    num += s * y
                    den += s
            return num / den
        raise KeyError(name)

    def submission(self, name: str, ep: dict) -> dict[str, Any]:
        from ..scoring.episode_scorer import argmax_label

        sub, kind = subset_of(ep)
        f = self.fits[(sub, kind)]
        target = ep["interventions"][0]["targets"][0]
        pos, neg = POSITIVE[kind], NEGATIVE[kind]
        answers = []
        for q in ep["queries"]:
            p = min(1.0, max(0.0, self.p_positive(name, f, target, q["readout"]["id"])))
            probs = {pos: round(p, 9), neg: round(1.0 - round(p, 9), 9)}
            answers.append({"query_id": q["query_id"], "prediction_kind": q["prediction_kind"],
                            "label": argmax_label(probs, list(q["classes"])), "probabilities": probs,
                            "effect_scale": q["effect_scale"], "reference_frame": q["reference_frame"]})
        return {"schema_version": ep["schema_version"], "episode_id": ep["episode_id"], "answers": answers}


def _jsonl(p: Path) -> Iterable[dict]:
    with open(p) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def evaluate_release(root: Path, release: str, partitions: Iterable[str], fits: dict, knowledge,
                     families: Iterable[str] = ("P01", "P02"), names: Iterable[str] = LEGACY_BASELINES,
                     dest: Path | None = None) -> dict[str, Any]:
    """Predict from PUBLIC episodes, score with the vendored scorer against the release's private gold."""
    from ..analysis.aggregate import cells_of, episode_rows
    from ..schemas.episode import Episode
    from ..schemas.gold import Gold
    from ..schemas.submission import Submission
    from ..scoring.episode_scorer import score_episode

    parts = set(partitions)
    pred = LegacyPredictor(fits, knowledge)
    rel = root / "releases" / release
    allrows = []
    counts: dict[str, int] = defaultdict(int)
    sub_fh = {}
    if dest is not None:
        (dest / "submissions").mkdir(parents=True, exist_ok=True)
    try:
        for fam in families:
            golds = {g["episode_id"]: g for g in _jsonl(rel / "private" / fam / "gold.jsonl")
                     if g["provenance"]["partition"] in parts}
            for ep in _jsonl(rel / "public" / fam / "episodes.jsonl"):
                g = golds.get(ep["episode_id"])
                if g is None:
                    continue
                epm, gm = Episode.model_validate(ep), Gold.model_validate(g)
                for name in names:
                    sd = pred.submission(name, ep)
                    if dest is not None:
                        key = f"{name}/{fam}"
                        if key not in sub_fh:
                            (dest / "submissions" / name).mkdir(parents=True, exist_ok=True)
                            sub_fh[key] = open(dest / "submissions" / name / f"{fam}.jsonl", "w")
                        sub_fh[key].write(json.dumps(sd, sort_keys=True, allow_nan=False) + "\n")
                    res = score_episode(epm, gm, "ok", Submission.model_validate(sd))
                    per = {r.query_id: r.row() for r in res.queries}
                    allrows += episode_rows(name, 0, ep, g, res.status if isinstance(res.status, str)
                                            else str(res.status), per, {a["query_id"]: a for a in sd["answers"]})
                    counts[f"{name}|{fam}"] += 1
    finally:
        for fh in sub_fh.values():
            fh.close()
    return {"release": release, "partitions": sorted(parts), "episodes_scored": dict(sorted(counts.items())),
            "fits": {f"{k[0]}-{k[1]}": v.manifest for k, v in sorted(fits.items())},
            "hyperparameters": {"k_neighbours": K_NEIGHBOURS, "alpha": ALPHA}, "cells": cells_of(allrows)}


def summary_markdown(rep: dict[str, Any]) -> str:
    from ..analysis.aggregate import split_cell_key

    lines = [f"# Legacy baselines — {rep['release']} ({', '.join(rep['partitions'])})", "",
             "| baseline | family | view | episodes | eligible | accuracy [95% CI] | bal. acc | within-gene AUROC "
             "(macro over subsets) | predicted classes | gold classes |", "|" + "---|" * 10]
    for key, c in rep["cells"].items():
        sysid, _draw, fam, view, _variant = split_cell_key(key)
        ci = c.get("mean_correct_ci95") or [None, None]
        mc = c.get("mean_correct")
        mcs = "—" if mc is None else (f"{mc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else f"{mc:.3f}")
        auc = (c.get("auroc") or {}).get("macro_over_groups")
        lines.append(f"| {sysid} | {fam} | {view} | {c['n_episodes']} | {c['n_eligible']} | {mcs} | "
                     f"{c.get('balanced_accuracy', '—')} | {'—' if auc is None else f'{auc:.3f}'} | "
                     f"{json.dumps(c.get('predicted_class_distribution', {}))} | "
                     f"{json.dumps(c.get('gold_class_distribution', {}))} |")
    lines += ["", "Per-subset within-gene AUROC:", ""]
    for key, c in rep["cells"].items():
        by = (c.get("auroc") or {}).get("by_group") or {}
        lines.append(f"- {key}: " + ", ".join(f"{g} {v['auroc_within_gene']}" for g, v in by.items()))
    return "\n".join(lines) + "\n"


def _finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))
