"""Measured-family (P03, P04, P07) non-LLM baselines as per-episode SUBMISSIONS (spec §12, §13.5-§13.6; DR-036).

The measured-family analogue of ``baselines.legacy.evaluate_release``. Every registered baseline answers the SAME
public episodes a model sees. Its answers are scored by the vendored verifier code (``score_episode``) against the
private gold. The scored episodes then become ``analysis.aggregate.QRow`` rows through ``episode_rows``. A model's
rows and a baseline's rows therefore pair 1:1 on (episode_id, query_id), which the preregistered primary comparisons
need (``configs/runs/core_primary_comparisons.yaml``, ``analysis.primary``).

Phases. Gold is never an input to a prediction:
1. select: ``index/meta.jsonl`` (profile, partition, condition, context; run metadata, not labels) and
   ``public/episodes.jsonl``. ``max_parents`` keeps an outcome-blind sample: the parents with the smallest salted
   hash of (profile, condition_id). The salt is shared by all families, so P03 and P04 samples overlap.
2. predict: one ``fit_context`` per (split profile, store context). It uses the TRAIN arms only, exactly as
   ``baselines.evaluate`` does (``SupportView`` purpose ``fit``; kNN support from every other context of the same
   modality family). ``support.preflight`` runs on every fit's manifests before any prediction (T-L04, T-L07). Each
   parent condition gets one ``predict``, reused by all of its shards, variants and families.
3. score: ``private/gold.jsonl`` (and the P04 vector gold) are opened only now. Scoring goes through
   ``score_episode`` and rows through ``episode_rows``.

Answers:
* direction3 (P03, P07): probabilities over the query's declared classes. They come from the baseline's
  probability model (``models.class_probs``, mapped from the ``CLASSES`` order) and are rounded to 9 decimals. The
  label is their argmax under the scorer's frozen tie rule (declared class order). ``predicted_effect`` is the
  baseline's mean Δ̂ at the gene; it feeds the scorer's ``abs_error`` diagnostic only.
* P04: q01 numeric_delta <- a ``delta_profile`` artifact holding Δ̂ for every gene of the context universe on
  ``mean_log1p_tp10k_delta``. q02 signed_rank <- a ``ranked_genes`` artifact: the same genes by |Δ̂| descending,
  ties by HGNC ID ascending, value = sign(Δ̂). The rule is fixed a priori. Artifacts are the service front-end's
  byte-deterministic .npz (``services.engine.npz_bytes``), declared in ``profile_artifacts`` with sha256, shape and
  universe digest as ``services.app`` does. They are re-read from those bytes for scoring, as the verifier does.
* A baseline whose prediction status is not ``ok`` for a parent abstains on every query of that parent's episodes.
  Examples: ridge on chemical queries, additive on single perturbations. The abstention is a counted model failure
  (spec §13.6); the episode is never dropped.

P04 episodes do not depend on the split profile. ``meta.membership`` maps {profile: partition}, so one row set is
built per (profile, episode) for the requested partition, fitted under that profile. P04 gold provenance names only
the first membership, so these rows carry the evaluated profile's partition. This is a row label only: the scorer
never reads provenance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .evaluate import condition_meta
from .models import BASELINES, CLASSES, Query, class_probs, fit_context, predict
from .support import SupportPolicy, SupportView, preflight

FAMILIES = ("P03", "P04", "P07")
DIRECTION3_FAMILIES = ("P03", "P07")
# comparator_rule.candidates of configs/runs/core_primary_comparisons.yaml (B* for P03; P04/P07 comparators are fixed)
COMPARATOR_CANDIDATES = ("no_change", "gene_prior", "mean_shift", "knn", "ridge", "control_expression")
FIXED_COMPARATORS = {"P04": "mean_shift", "P07": "additive"}
EPS = 0.10  # LabelPolicy().equivalence_margin; every query's declared margin must equal the fit margin
SAMPLE_SALT = "perturb-eval/baselines/episodes/sample-v1"
RANK_RULE = "|delta| descending, ties by HGNC ID ascending; value = sign(delta)"
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
_ID_RE = re.compile(r'"episode_id"\s*:\s*"([^"]+)"')
HYPERPARAMETERS = {"eps": EPS, "c_ref": 3.0, "floor": 0.005, "shrink_k": 5.0, "knn_k": 20,
                   "ridge_lambdas": [1.0, 10.0, 100.0, 1000.0], "max_ce_rows": 2_000_000, "prob_round": 9,
                   "rank_rule": RANK_RULE}


# --------------------------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class FamilyPaths:
    family: str
    episodes: Path
    meta: Path
    gold: Path
    profiles: Path  # P04 vector gold <episode_id>.npz


def resolve_source(root: Path, source: str | Path) -> Path:
    """A directory path, a release name (``$PE/releases/<name>``) or a task version (``$PE/derived/tasks/<v>``)."""
    p = Path(source)
    if p.is_absolute() or p.is_dir():
        if not p.is_dir():
            raise FileNotFoundError(f"episode source {p} is not a directory")
        return p.resolve()
    for cand in (Path(root) / "releases" / str(source), Path(root) / "derived" / "tasks" / str(source)):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"no release or task version {source!r} under {root}")


def family_paths(src: Path, family: str) -> FamilyPaths:
    """Task layout ``<src>/<F>/{public,index,private}`` or release layout ``<src>/{public,index,private}/<F>``."""
    d = Path(src) / family
    if (d / "public" / "episodes.jsonl").exists():
        return FamilyPaths(family, d / "public" / "episodes.jsonl", d / "index" / "meta.jsonl",
                           d / "private" / "gold.jsonl", d / "private" / "profiles")
    s = Path(src)
    if (s / "public" / family / "episodes.jsonl").exists():
        return FamilyPaths(family, s / "public" / family / "episodes.jsonl", s / "index" / family / "meta.jsonl",
                           s / "private" / family / "gold.jsonl", s / "private" / family / "profiles")
    raise FileNotFoundError(f"{family}: no public episodes under {src} (task or release layout)")


def context_id(source_id: str, store: str, context_key: str) -> str:
    """The ``cid`` used by ``baselines evaluate`` for one outcomes context."""
    from ..data.outcomes import context_tag

    return f"{source_id}/{store}/{context_tag(context_key)}"


def load_inputs(root: Path, only: list[str] | None = None) -> tuple[list[dict[str, Any]], dict, Any, str]:
    """(contexts, splits, knowledge, split_version), loaded the way ``perturb-eval baselines evaluate`` loads them:
    every built outcomes context (with its QC-passing primary parents), the built split profiles and the pinned
    knowledge. Labels are not loaded."""
    import pandas as pd

    from ..cli import _label_contexts, _splits
    from ..data.hgnc import HGNC
    from ..data.labels import parents_of
    from ..data.outcomes import Outcomes
    from ..evidence.knowledge import Knowledge

    r = Path(root)
    v, splits = _splits(r)
    ref = r / "raw" / "REF_HGNC"
    hgnc = HGNC(ref / "hgnc_complete_set.txt")
    kn = Knowledge(r / "raw" / "REF_REACTOME" / "ReactomePathways.gmt.zip",
                   r / "raw" / "REF_REACTOME" / "ReactomePathwaysRelation.txt", hgnc,
                   hierarchy_csv=ref / "hgnc_hierarchy.csv", gene_has_family_csv=ref / "hgnc_gene_has_family.csv")
    ctxs = []
    cons_cache: dict[tuple[str, str], Any] = {}
    for sid, _fname, stem, _fmt, ctx, npz in _label_contexts(r, only):
        if (sid, stem) not in cons_cache:
            cons_cache[(sid, stem)] = pd.read_parquet(r / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        cons = cons_cache[(sid, stem)]
        ctxs.append({"cid": context_id(sid, stem, ctx), "outcomes": Outcomes(npz), "context_key": ctx,
                     "parents": parents_of(cons[cons.context_key == ctx], sid, stem)})
    return ctxs, splits, kn, v


# ------------------------------------------------------------------------------------------------------ selection
@dataclass
class Item:
    """One (family, split profile, public episode) to answer; ``cid`` is its outcomes context."""

    family: str
    profile: str
    partition: str
    episode_id: str
    condition_id: str
    cid: str
    variant: str | None = None
    episode: dict[str, Any] | None = None


def _salted(profile: str, condition_id: str) -> str:
    return hashlib.sha256(f"{SAMPLE_SALT}\x1f{profile}\x1f{condition_id}".encode()).hexdigest()


def select_items(paths: FamilyPaths, partition: str, profiles: Iterable[str] | None = None,
                 variants: Iterable[str] | None = None, max_parents: int | None = None,
                 episode_ids: Iterable[str] | None = None) -> list[Item]:
    """Items of one family for one partition, from the index metadata only (no outcomes, labels or gold).
    ``episode_ids``: restrict to an explicit cohort (e.g. a frozen primary-comparison plan)."""
    want = set(profiles) if profiles else None
    var = set(variants) if variants else None
    ids = set(episode_ids) if episode_ids is not None else None
    fam = paths.family
    items: list[Item] = []
    with open(paths.meta) as fh:
        for line in fh:
            if not line.strip():
                continue
            m = json.loads(line)
            if fam == "P07" and var is not None and m.get("variant") not in var:
                continue
            if ids is not None and m["episode_id"] not in ids:
                continue
            pairs = sorted(m["membership"].items()) if "membership" in m else [(m["profile"], m["partition"])]
            for prof, part in pairs:
                if part != partition or (want is not None and prof not in want):
                    continue
                items.append(Item(fam, prof, part, m["episode_id"], m["condition_id"],
                                  context_id(m["source_id"], m["store"], m["context_key"]), m.get("variant")))
    if max_parents is not None:
        by: dict[str, set[str]] = defaultdict(set)
        for it in items:
            by[it.profile].add(it.condition_id)
        keep = {p: set(sorted(c, key=lambda x, p_=p: _salted(p_, x))[:max_parents]) for p, c in by.items()}
        items = [it for it in items if it.condition_id in keep[it.profile]]
    items.sort(key=lambda it: (it.profile, it.cid, it.condition_id, it.episode_id))
    return items


def _stream_wanted(path: Path, wanted: set[str]) -> Iterable[dict[str, Any]]:
    """Records of a jsonl file whose episode_id is wanted (id matched before the line is parsed)."""
    with open(path) as fh:
        for line in fh:
            mo = _ID_RE.search(line)
            if mo is None or mo.group(1) not in wanted:
                continue
            rec = json.loads(line)
            if rec["episode_id"] != mo.group(1):
                raise ValueError(f"{path}: first episode_id key of a record is not its own ({mo.group(1)})")
            yield rec


def attach_episodes(paths: FamilyPaths, items: Sequence[Item]) -> None:
    wanted = {it.episode_id for it in items}
    eps = {e["episode_id"]: e for e in _stream_wanted(paths.episodes, wanted)}
    missing = wanted - set(eps)
    if missing:
        raise KeyError(f"{paths.family}: {len(missing)} indexed episodes absent from {paths.episodes}, "
                       f"e.g. {sorted(missing)[:3]}")
    for it in items:
        it.episode = eps[it.episode_id]
        if it.episode["task_family"] != it.family:
            raise ValueError(f"{it.episode_id}: task_family {it.episode['task_family']} != {it.family}")


# -------------------------------------------------------------------------------------------------------- predict
@dataclass
class Prediction:
    status: str
    reason: str | None = None
    answers: list[dict[str, Any]] | None = None  # direction3 families
    delta: np.ndarray | None = None  # P04: float32 Δ̂ on the context universe
    flags: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictResult:
    preds: dict[tuple[str, str, str], dict[str, Prediction]]  # (family, profile, episode_id) -> baseline -> pred
    genes: dict[str, np.ndarray]  # cid -> context universe (unicode HGNC IDs)
    fits: dict[str, dict[str, Any]]  # "<profile>/<cid>" -> fit summary + manifest digests
    parent_status: dict[tuple[str, str, str], Counter]  # (family, profile, baseline) -> status counts over parents
    parent_flags: dict[tuple[str, str, str], Counter]
    profile_manifests: dict[str, dict[str, str]] = field(default_factory=dict)  # profile -> {cid: digest}


def _abstain(q: dict[str, Any]) -> dict[str, Any]:
    return {"query_id": q["query_id"], "prediction_kind": q["prediction_kind"], "effect_scale": q["effect_scale"],
            "reference_frame": q.get("reference_frame"), "abstain": True}


def direction3_answers(ep: dict[str, Any], rec: dict[str, Any], pos: dict[str, int], eps: float
                       ) -> tuple[list[dict[str, Any]], int]:
    """Answers of one baseline for one direction3 episode -> (answers, n queries whose gene is not measured)."""
    from ..scoring.episode_scorer import argmax_label

    qs = ep["queries"]
    for q in qs:
        if q["prediction_kind"] != "direction3":
            raise ValueError(f"{ep['episode_id']}/{q['query_id']}: {q['prediction_kind']} is not direction3")
        mg = q.get("equivalence_margin")
        if mg is not None and abs(float(mg) - eps) > 1e-9:
            raise ValueError(f"{ep['episode_id']}: query margin {mg} != fit margin {eps}")
    if rec["status"] != "ok":
        return [_abstain(q) for q in qs], 0
    have = [k for k, q in enumerate(qs) if q["readout"]["id"] in pos]
    idx = [pos[qs[k]["readout"]["id"]] for k in have]
    P = class_probs(rec, idx, eps) if idx else np.zeros((0, 3))
    delta = np.asarray(rec["delta"]) if "delta" in rec else None
    row = dict(zip(have, range(len(have))))
    out = []
    for k, q in enumerate(qs):
        if k not in row:
            out.append(_abstain(q))
            continue
        p = P[row[k]]
        classes = list(q["classes"])
        probs = {c: round(float(p[CLS_IDX[c]]), 9) for c in classes}
        a = {"query_id": q["query_id"], "prediction_kind": q["prediction_kind"],
             "label": argmax_label(probs, classes), "probabilities": probs, "effect_scale": q["effect_scale"],
             "reference_frame": q.get("reference_frame")}
        if delta is not None:
            v = float(delta[idx[row[k]]])
            if math.isfinite(v):
                a["predicted_effect"] = round(v, 6)
        out.append(a)
    return out, len(qs) - len(have)


def _flags(b: str, rec: dict[str, Any]) -> list[str]:
    f = rec.get("flags") or {}
    out = []
    if b == "knn" and f.get("fallback"):
        out.append("knn_no_neighbour_mean_shift_fallback")
    if b == "additive" and f.get("partial"):
        out.append("additive_partial_mean_shift_component")
    if b == "ridge" and rec["status"] == "ok" and not f.get("n_active_terms"):
        out.append("ridge_no_active_terms_intercept_only")
    return out


def predict_phase(items: Sequence[Item], contexts: Sequence[dict[str, Any]], splits: dict[str, dict[str, str]],
                  knowledge, names: Sequence[str] = BASELINES, eps: float = EPS,
                  log: Callable[..., None] = print) -> PredictResult:
    """Fit per (profile, context) on TRAIN arms (as ``baselines.evaluate``) and answer every item's public episode.
    Reads only in-memory outcomes (through ``SupportView``), parents, splits, knowledge and public episodes."""
    bad = [b for b in names if b not in BASELINES]
    if bad:
        raise ValueError(f"unknown baselines {bad}; registered: {BASELINES}")
    ctx_by = {c["cid"]: c for c in contexts}
    missing = sorted({it.cid for it in items} - set(ctx_by))
    if missing:
        raise KeyError(f"no outcomes context loaded for {len(missing)} item contexts, e.g. {missing[:3]}")
    metas = {c["cid"]: condition_meta(c["parents"], c["context_key"]) for c in contexts}
    allmeta = {cid: m for d in metas.values() for cid, m in d.items()}
    is_chem = {k: any(m["modality"] == "chemical" for m in d.values()) for k, d in metas.items()}
    res = PredictResult({}, {}, {}, defaultdict(Counter), defaultdict(Counter))
    by_prof: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        if it.episode is None:
            raise ValueError(f"{it.episode_id}: public episode not attached")
        by_prof[it.profile][it.cid].append(it)
    for prof in sorted(by_prof):
        if prof not in splits:
            raise KeyError(f"no built split profile {prof}")
        pol = SupportPolicy(prof, splits[prof])
        views = {c["cid"]: SupportView(c["outcomes"], {k: m["node"] for k, m in metas[c["cid"]].items()}, pol, "fit")
                 for c in contexts}
        # the profile's whole fit population (every loaded context's TRAIN arms), independent of which partition or
        # sample is evaluated: the stable fingerprint frozen with a comparator (registry comparator_rule)
        own_m = {k: v.manifest("baselines:same_context", pooled_other_contexts=len(v.rows) == 0)
                 for k, v in views.items()}
        preflight(own_m.values(), {prof: pol})
        res.profile_manifests[prof] = {k: m.digest() for k, m in sorted(own_m.items())}
        for cid in sorted(by_prof[prof]):
            its = by_prof[prof][cid]
            chem = is_chem[cid]
            others = [v for k, v in views.items() if k != cid and is_chem[k] == chem]  # same modality family
            t0 = time.time()
            fc = fit_context(prof, views[cid], others, allmeta, knowledge, eps=eps)
            digests = {f"{k}@{cid}": v for k, v in preflight(fc.manifests, {prof: pol}).items()}
            if fc.manifests[0].digest() != res.profile_manifests[prof][cid]:
                raise RuntimeError(f"{prof}/{cid}: fitted same-context manifest differs from the profile manifest")
            o = ctx_by[cid]["outcomes"]
            pos = o.pos
            if any(it.family == "P04" for it in its):
                res.genes[cid] = np.asarray(o.hgnc_ids).astype("U")
            by_cond: dict[str, list[Item]] = defaultdict(list)
            for it in its:
                by_cond[it.condition_id].append(it)
            for cond in sorted(by_cond):
                m = metas[cid].get(cond)
                if m is None:
                    raise KeyError(f"{cond} is not a QC-passing primary parent of {cid}")
                pr = predict(fc, Query(cond, tuple(m["targets"]), m["modality"], m["dose_nM"]), knowledge)
                seen_fam: set[str] = set()
                for it in by_cond[cond]:
                    out: dict[str, Prediction] = {}
                    for b in names:
                        rec = pr[b]
                        fl = _flags(b, rec)
                        if it.family not in seen_fam:  # parent-level counts, once per family
                            res.parent_status[(it.family, prof, b)][rec["status"]] += 1
                            for f in fl:
                                res.parent_flags[(it.family, prof, b)][f] += 1
                        p = Prediction(rec["status"], rec.get("reason"), flags={k: v for k, v in
                                                                                 (rec.get("flags") or {}).items()})
                        if it.family == "P04":
                            if rec["status"] == "ok":
                                p.delta = np.asarray(rec["delta"], np.float32)
                        else:
                            p.answers, n_miss = direction3_answers(it.episode, rec, pos, eps)
                            if n_miss:
                                res.parent_flags[(it.family, prof, b)]["query_gene_not_in_universe"] += n_miss
                        out[b] = p
                    seen_fam.add(it.family)
                    res.preds[(it.family, prof, it.episode_id)] = out
            res.fits[f"{prof}/{cid}"] = {
                "profile": prof, "cid": cid, "n_train_same_context": int(fc.n_train), "n_support_arms": len(fc.arms),
                "pooled_other_contexts": bool(fc.manifests[0].extra.get("pooled_other_contexts")),
                "ridge": None if fc.ridge is None else {"lambda": fc.ridge["lambda"], "n": fc.ridge["n"],
                                                         "n_terms": fc.ridge["n_terms"]},
                "control_expression_fitted": fc.ce_coef is not None, "manifest_digests": digests,
                "n_parents": len(by_cond), "n_items": len(its), "fit_seconds": round(time.time() - t0, 1)}
            log(f"[baselines-episodes] {prof} {cid} n_train={fc.n_train} arms={len(fc.arms)} parents={len(by_cond)} "
                f"items={len(its)} ({time.time() - t0:.0f}s)")
            del fc
    return res


# ---------------------------------------------------------------------------------------------------------- score
def _profile_artifacts(ep: dict[str, Any], genes: np.ndarray, delta: np.ndarray
                       ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, bytes]]:
    """(answers, profile_artifacts, files) of an ok P04 prediction, shaped as ``services.app`` shapes an engine's."""
    from ..hashing import sha256_bytes
    from ..scoring.safeio import gene_universe_sha256
    from ..services.engine import npz_bytes

    order = np.lexsort((genes, -np.abs(delta.astype(np.float64))))
    arrays = {"numeric_delta": ("delta_profile", genes, delta.astype(np.float32)),
              "signed_rank": ("ranked_genes", genes[order], np.sign(delta[order]).astype(np.float32))}
    answers, arts, files = [], [], {}
    for q in ep["queries"]:
        pk = q["prediction_kind"]
        if pk not in arrays:
            answers.append(_abstain(q))
            continue
        kind, g, v = arrays[pk]
        data = npz_bytes({"genes": g.astype("U"), "values": v})
        path = f"profiles/{kind}.npz"
        files[path] = data
        arts.append({"path": path, "sha256": sha256_bytes(data), "shape": list(v.shape),
                     "gene_universe_sha256": gene_universe_sha256(g.tolist()), "effect_scale": q["effect_scale"],
                     "reference_frame": q.get("reference_frame") or "matched_control", "kind": kind})
        answers.append({"query_id": q["query_id"], "prediction_kind": pk, "effect_scale": q["effect_scale"],
                        "reference_frame": q.get("reference_frame")})
    return answers, arts, files


def build_submission(ep: dict[str, Any], pred: Prediction, genes: np.ndarray | None
                     ) -> tuple[dict[str, Any], dict[str, bytes], str | None]:
    """(submission JSON, profile files {path: bytes}, submission error or None)."""
    sd: dict[str, Any] = {"schema_version": ep["schema_version"], "episode_id": ep["episode_id"], "answers": [],
                          "claims": [], "profile_artifacts": []}
    if ep["task_family"] != "P04":
        sd["answers"] = pred.answers
        return sd, {}, None
    if pred.status != "ok":
        sd["answers"] = [_abstain(q) for q in ep["queries"]]
        return sd, {}, None
    if genes is None or pred.delta is None or len(genes) != len(pred.delta):
        raise ValueError(f"{ep['episode_id']}: P04 prediction without its context universe")
    if not np.all(np.isfinite(pred.delta)):
        # the verifier rejects a non-finite profile (UnsafeArtifact): the whole submission is invalid_output
        sd["answers"] = [_abstain(q) for q in ep["queries"]]
        return sd, {}, "non-finite profile values"
    sd["answers"], sd["profile_artifacts"], files = _profile_artifacts(ep, genes, pred.delta)
    return sd, files, None


def _profiles_from_bytes(sub, files: dict[str, bytes]) -> dict[str, tuple]:
    """The verifier's view of the declared profile artifacts: hash-checked, loaded without pickle."""
    out = {}
    for p in sub.profile_artifacts:
        data = files[p.path]
        if hashlib.sha256(data).hexdigest() != p.sha256:
            raise RuntimeError(f"profile {p.path} bytes differ from the declared sha256")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            genes, values = z["genes"], z["values"]
        out[p.kind] = (genes, values, {"effect_scale": p.effect_scale.value,
                                       "reference_frame": p.reference_frame.value})
    return out


def _gold_records(paths: FamilyPaths, wanted: set[str]) -> dict[str, dict[str, Any]]:
    golds = {g["episode_id"]: g for g in _stream_wanted(paths.gold, wanted)}
    missing = wanted - set(golds)
    if missing:
        raise KeyError(f"{paths.family}: no gold for {len(missing)} episodes, e.g. {sorted(missing)[:3]}")
    return golds


def _gold_arrays(paths: FamilyPaths, g: dict[str, Any]) -> dict[str, np.ndarray]:
    data = (paths.profiles / f"{g['episode_id']}.npz").read_bytes()
    want = g["scorer"]["config"].get("gold_profile_sha256")
    if want is not None and hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(f"{g['episode_id']}: P04 gold profile bytes differ from the gold's sha256")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def mse_no_change_all(arrays: dict[str, np.ndarray]) -> float | None:
    """Gold-only MSE of the no-change prediction over the scorer's ``all`` set (eligible non-target genes)."""
    keep = np.asarray(arrays["eligible"], bool) & ~np.asarray(arrays["target"], bool)
    t = np.asarray(arrays["delta"], np.float64)[keep]
    return math.fsum(float(x) * float(x) for x in t) / len(t) if len(t) else None


class _Writers:
    def __init__(self, dest: Path | None, write_profiles: bool):
        self.dest, self.write_profiles, self.fh = dest, write_profiles, {}

    def write(self, b: str, fam: str, prof: str, sd: dict[str, Any], files: dict[str, bytes]) -> None:
        if self.dest is None:
            return
        key = (b, fam, prof)
        if key not in self.fh:
            d = self.dest / "submissions" / b / fam
            d.mkdir(parents=True, exist_ok=True)
            self.fh[key] = open(d / f"{prof}.jsonl", "w")
        self.fh[key].write(json.dumps(sd, sort_keys=True, allow_nan=False) + "\n")
        if self.write_profiles and files:
            d = self.dest / "submissions" / b / fam / prof / sd["episode_id"]
            d.mkdir(parents=True, exist_ok=True)
            for rel, data in files.items():
                (d / Path(rel).name).write_bytes(data)

    def close(self) -> None:
        for fh in self.fh.values():
            fh.close()


def score_phase(items: Sequence[Item], pr: PredictResult, paths: dict[str, FamilyPaths],
                names: Sequence[str] = BASELINES, dest: Path | None = None, write_profiles: bool = False
                ) -> tuple[dict[tuple[str, str, str], list], dict[str, float | None]]:
    """Score every (item, baseline) submission with the vendored scorer -> ({(family, profile, baseline): QRows},
    {P04 episode_id: gold-only all-set no-change MSE})."""
    from ..analysis.aggregate import episode_rows
    from ..schemas.episode import Episode
    from ..schemas.gold import Gold
    from ..schemas.submission import Submission
    from ..scoring.episode_scorer import score_episode

    rows: dict[tuple[str, str, str], list] = defaultdict(list)
    mse0: dict[str, float | None] = {}
    by_fam: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_fam[it.family].append(it)
    w = _Writers(dest, write_profiles)
    try:
        for fam in sorted(by_fam):
            its = by_fam[fam]
            golds = _gold_records(paths[fam], {it.episode_id for it in its})
            by_eid: dict[str, list[Item]] = defaultdict(list)
            for it in its:
                by_eid[it.episode_id].append(it)
            for eid in sorted(by_eid):
                ep, g = by_eid[eid][0].episode, golds[eid]
                epm, gm = Episode.model_validate(ep), Gold.model_validate(g)
                arrays = None
                if fam == "P04":
                    arrays = _gold_arrays(paths[fam], g)
                    mse0[eid] = mse_no_change_all(arrays)
                for it in by_eid[eid]:
                    grow = g if fam != "P04" else {**g, "provenance": {**g["provenance"], "split_profile": it.profile,
                                                                       "partition": it.partition}}
                    for b in names:
                        sd, files, err = build_submission(ep, pr.preds[(fam, it.profile, eid)][b],
                                                          pr.genes.get(it.cid))
                        w.write(b, fam, it.profile, sd, files)
                        if err is None:
                            sub = Submission.model_validate(sd)
                            res = score_episode(epm, gm, "ok", sub,
                                                profiles=_profiles_from_bytes(sub, files) if files else None,
                                                gold_arrays=arrays)
                        else:
                            res = score_episode(epm, gm, "ok", None, err, gold_arrays=arrays)
                        per = {r.query_id: r.row() for r in res.queries}
                        rows[(fam, it.profile, b)] += episode_rows(
                            b, 0, ep, grow, res.status if isinstance(res.status, str) else str(res.status), per,
                            {a["query_id"]: a for a in sd["answers"]})
    finally:
        w.close()
    return dict(rows), mse0


# -------------------------------------------------------------------------------------------------------- summary
def _mean(v: list[float]) -> float | None:
    return math.fsum(v) / len(v) if v else None


def _fin(x: Any) -> Any:
    return None if (isinstance(x, float) and not math.isfinite(x)) else x


def _summary(fam: str, rows: list, mse0: dict[str, float | None]) -> dict[str, Any]:
    from ..analysis.aggregate import shown_label, tie_summary
    from ..analysis.primary import _pearson, metric_fn
    from ..scoring import metrics as M

    elig = [r for r in rows if r.eligible]
    obj = [r for r in elig if r.qstatus != "protocol_only"]
    est: dict[str, str] = {}
    for r in rows:
        est.setdefault(r.episode_id, r.estatus)
    out: dict[str, Any] = {
        "n_episodes": len(est), "n_queries": len(rows), "n_eligible": len(elig),
        "n_failed": sum(r.qstatus != "scored" for r in obj),
        "failure_status": dict(sorted(Counter(r.qstatus for r in obj if r.qstatus != "scored").items())),
        "episode_status": dict(sorted(Counter(est.values()).items())), "n_clusters": len({r.cluster for r in obj})}
    if fam in DIRECTION3_FAMILIES:
        if obj:
            out["balanced_accuracy"] = _fin(metric_fn("balanced_accuracy")([(r, r) for r in obj])[0])
            out["accuracy"] = _fin(metric_fn("accuracy")([(r, r) for r in obj])[0])
            out["predicted_class_distribution"] = M.class_distribution([shown_label(r) for r in obj])
            out.update(tie_summary(obj))
            out["gold_class_distribution"] = M.class_distribution([r.gold for r in obj])
        return out
    q1 = [r for r in obj if r.kind == "numeric_delta"]
    q2 = [r for r in obj if r.kind == "signed_rank"]
    s1 = [r for r in q1 if r.qstatus == "scored"]
    mse = [float(r.detail["all.mse"]) if (r.qstatus == "scored" and r.detail.get("all.mse") is not None)
           else mse0.get(r.episode_id) for r in q1]
    m0 = [mse0.get(r.episode_id) for r in q1]
    ok = [(a, b) for a, b in zip(mse, m0) if a is not None and b is not None]
    out["q01"] = {"n_eligible": len(q1), "n_scored": len(s1),
                  "mean_reward_gold_top50_pearson": _mean([float(r.correct or 0.0) for r in q1]),
                  # failed and constant predictions count 0, as in primary._pearson and the model cells (DR-056)
                  "mean_all_pearson": _mean([_pearson(r, "all") for r in q1]),
                  "n_all_pearson_undefined": sum(r.detail.get("all.pearson") is None for r in s1),
                  "sum_all_mse_missing_as_no_change": math.fsum(a for a, _ in ok),
                  "sum_all_mse_no_change": math.fsum(b for _, b in ok)}
    out["q01"]["skill_vs_no_change"] = (1.0 - out["q01"]["sum_all_mse_missing_as_no_change"]
                                        / out["q01"]["sum_all_mse_no_change"]) if ok and \
        out["q01"]["sum_all_mse_no_change"] > 0 else None
    out["q02"] = {"n_eligible": len(q2), "n_scored": sum(r.qstatus == "scored" for r in q2),
                  "mean_normalized_signed_precision_at_50": _mean([float(r.correct or 0.0) for r in q2])}
    return out


def _skill_vs(rows_b: list, rows_ref: list, mse0: dict[str, float | None]) -> float | None:
    """1 - Σ MSE_b / Σ MSE_ref over the q01 (all set) episodes both cover; a failed answer = no change (PC5 rule)."""
    def per(rows):
        out = {}
        for r in rows:
            if r.eligible and r.kind == "numeric_delta":
                v = r.detail.get("all.mse") if r.qstatus == "scored" else None
                out[r.episode_id] = float(v) if v is not None else mse0.get(r.episode_id)
        return out
    a, b = per(rows_b), per(rows_ref)
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    sb = math.fsum(b[k] for k in keys)
    return (1.0 - math.fsum(a[k] for k in keys) / sb) if keys and sb > 0 else None


def select_comparator(rows_by_baseline: dict[str, list], candidates: Sequence[str] = COMPARATOR_CANDIDATES,
                      metric: str = "balanced_accuracy") -> dict[str, Any]:
    """The registry's B* rule on scored DEV rows: the candidate with the highest primary metric over its eligible
    queries (failures incorrect, ``analysis.primary.metric_fn``); ties -> earlier in ``candidates``."""
    from ..analysis.primary import metric_fn

    fn = metric_fn(metric)
    vals: dict[str, float | None] = {}
    for b in candidates:
        rs = [r for r in rows_by_baseline.get(b, []) if r.eligible and r.qstatus != "protocol_only"]
        vals[b] = _fin(fn([(r, r) for r in rs])[0]) if rs else None
    best = None
    for b in candidates:
        if vals[b] is not None and (best is None or vals[b] > vals[best]):
            best = b
    return {"metric": metric, "candidates": list(candidates), "values": vals, "best": best,
            "tie_rule": "earlier in candidates"}


def _fit_sha(baseline: str, profile: str, digests: dict[str, str]) -> str:
    """Fingerprint of one baseline's fitted state under a profile: its name, the TRAIN manifests of every context
    (``PredictResult.profile_manifests``; identical for dev and test runs) and the fixed hyperparameters."""
    body = {"baseline": baseline, "profile": profile, "manifests": dict(sorted(digests.items())),
            "hyperparameters": HYPERPARAMETERS}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ run
@dataclass
class EpisodeRun:
    report: dict[str, Any]
    rows: dict[tuple[str, str, str], list]  # (family, profile, baseline) -> aggregate.QRow list

    def comparator_rows(self, family: str, profile: str, baseline: str) -> list:
        """QRows of one baseline on one family x profile (one row per (episode_id, query_id): ``primary.align``)."""
        return self.rows[(family, profile, baseline)]


def run_episodes(root: Path, source: str | Path, families: Iterable[str], partition: str,
                 names: Sequence[str] = BASELINES, profiles: Iterable[str] | None = None, dest: Path | None = None,
                 allow_test: bool = False, *, contexts: Sequence[dict[str, Any]] | None = None,
                 splits: dict[str, dict[str, str]] | None = None, knowledge=None, only: list[str] | None = None,
                 variants: Iterable[str] | None = None, max_parents: int | None = None,
                 episode_ids: Iterable[str] | None = None, eps: float = EPS,
                 write_profiles: bool = False, with_cells: bool = True,
                 log: Callable[..., None] = print) -> EpisodeRun:
    """Select -> predict (no gold) -> score. ``contexts``/``splits``/``knowledge`` default to ``load_inputs(root)``
    (pass ``knowledge=None`` together with explicit contexts and splits to run without knowledge terms)."""
    from ..analysis.aggregate import cells_of
    from ..scoring.episode_scorer import SCORER_VERSION

    if partition == "test" and not allow_test:
        raise PermissionError("baseline episodes on the test partition are reserved for the final grid (G9)")
    fams = list(dict.fromkeys(families))
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        raise ValueError(f"families {bad} are not measured baseline families {FAMILIES}")
    names = list(dict.fromkeys(names))
    src = resolve_source(root, source)
    paths = {f: family_paths(src, f) for f in fams}
    t0 = time.time()
    items: list[Item] = []
    for f in fams:
        its = select_items(paths[f], partition, profiles, variants if f == "P07" else None, max_parents,
                           episode_ids)
        attach_episodes(paths[f], its)
        items += its
        log(f"[baselines-episodes] {f}: {len(its)} episodes, {len({(i.profile, i.condition_id) for i in its})} "
            f"(profile, parent) units")
    if not items:
        raise ValueError(f"no {fams} episodes for partition {partition!r} and profiles {profiles}")
    split_version = None
    if contexts is None or splits is None:
        contexts, splits, knowledge, split_version = load_inputs(root, only)
    pr = predict_phase(items, contexts, splits, knowledge, names, eps, log)
    t_pred = time.time() - t0
    rows, mse0 = score_phase(items, pr, paths, names, dest, write_profiles)
    # ---- report
    fam_prof = sorted({(it.family, it.profile) for it in items})
    summary, fit_sha, status, flags, cells = {}, {}, {}, {}, {}
    for fam, prof in fam_prof:
        for b in names:
            k = f"{fam}|{prof}|{b}"
            summary[k] = _summary(fam, rows.get((fam, prof, b), []), mse0)
            fit_sha[k] = _fit_sha(b, prof, pr.profile_manifests[prof])
            status[k] = dict(sorted(pr.parent_status[(fam, prof, b)].items()))
            flags[k] = dict(sorted(pr.parent_flags[(fam, prof, b)].items()))
        if fam == "P04" and "mean_shift" in names:
            for b in names:
                summary[f"{fam}|{prof}|{b}"]["q01"]["skill_mse_vs_mean_shift"] = _skill_vs(
                    rows.get((fam, prof, b), []), rows.get((fam, prof, "mean_shift"), []), mse0)
        if with_cells:
            fr = [r for b in names for r in rows.get((fam, prof, b), [])]
            cells[f"{fam}|{prof}"] = cells_of(fr)
            if fam == "P07":
                var_of = {it.episode_id: it.variant for it in items if it.family == "P07"}
                for v in sorted({x for x in var_of.values() if x}):
                    cells[f"{fam}|{prof}|{v}"] = cells_of([r for r in fr if var_of.get(r.episode_id) == v])
    dev_best = {}
    if partition == "dev":
        for fam, prof in fam_prof:
            if fam != "P03":
                continue
            sel = select_comparator({b: rows.get((fam, prof, b), []) for b in names})
            if sel["best"] is not None:
                sel["fit_manifest_sha256"] = fit_sha[f"{fam}|{prof}|{sel['best']}"]
            dev_best[f"{fam}|{prof}"] = sel
    report = {
        "source": str(src), "partition": partition, "families": fams, "baselines": names,
        "profiles": sorted({it.profile for it in items}), "split_version": split_version,
        "scorer_version": SCORER_VERSION, "hyperparameters": HYPERPARAMETERS,
        "selection": {"max_parents": max_parents, "sample_salt": SAMPLE_SALT if max_parents is not None else None,
                      "explicit_episode_ids": None if episode_ids is None else len(set(episode_ids)),
                      "variants": sorted(variants) if variants else None,
                      "n_episodes": dict(sorted(Counter(f"{i.family}|{i.profile}" for i in items).items())),
                      "n_parents": dict(sorted(Counter(f"{f}|{p}" for f, p, _ in
                                                       {(i.family, i.profile, i.condition_id) for i in items}).items()))},
        "files": {f: {k: str(getattr(p, k)) for k in ("episodes", "meta", "gold")} for f, p in paths.items()},
        "fits": dict(sorted(pr.fits.items())), "fit_manifest_sha256": fit_sha,
        "profile_fit_manifests": pr.profile_manifests,
        "parent_predict_status": status, "parent_flags": flags, "summary": summary, "dev_best": dev_best,
        "fixed_comparators": FIXED_COMPARATORS, "cells": cells,
        "notes": ["P04 rows carry the evaluated profile's partition (gold provenance names only the first "
                  "membership); P04 q01 failures enter MSE sums as the no-change prediction (gold-only all-set MSE)",
                  "non-ok predictions (e.g. ridge on chemical parents, additive on single perturbations) abstain: "
                  "counted failures, never dropped episodes"],
        "seconds": {"select_and_predict": round(t_pred, 1), "total": round(time.time() - t0, 1)}}
    if dest is not None:
        write_run(EpisodeRun(report, rows), dest)
    return EpisodeRun(report, rows)


def evaluate_episodes(root: Path, source: str | Path, families: Iterable[str], partition: str,
                      names: Sequence[str] = BASELINES, profiles: Iterable[str] | None = None,
                      dest: Path | None = None, allow_test: bool = False, **kw: Any) -> dict[str, Any]:
    """The report of ``run_episodes`` (cells via ``analysis.aggregate.cells_of``)."""
    return run_episodes(root, source, families, partition, names, profiles, dest, allow_test, **kw).report


# -------------------------------------------------------------------------------------------------------- outputs
def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return _clean(x.item())
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def write_run(run: EpisodeRun, dest: Path) -> Path:
    """``summary.json``, ``summary.md`` and ``rows/<family>/<profile>/<baseline>.jsonl`` (QRows incl. gold labels:
    keep the destination host-side/private)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for (fam, prof, b), rs in sorted(run.rows.items()):
        d = dest / "rows" / fam / prof
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{b}.jsonl", "w") as fh:
            for r in rs:
                fh.write(json.dumps(_clean(dataclasses.asdict(r)), sort_keys=True, allow_nan=False) + "\n")
    (dest / "summary.json").write_text(json.dumps(_clean(run.report), indent=1, sort_keys=True, allow_nan=False)
                                       + "\n")
    (dest / "summary.md").write_text(summary_markdown(run.report))
    return dest / "summary.json"


def load_rows(dest: Path, family: str, profile: str, baseline: str) -> list:
    """QRows written by ``write_run`` (for ``analysis.primary`` without refitting)."""
    from ..analysis.aggregate import QRow

    p = Path(dest) / "rows" / family / profile / f"{baseline}.jsonl"
    return [QRow(**json.loads(x)) for x in p.read_text().splitlines() if x.strip()]


def summary_markdown(rep: dict[str, Any]) -> str:
    def f3(x: Any) -> str:
        return "—" if x is None else f"{x:.3f}"

    lines = [f"# Measured-family baselines on public episodes — {Path(rep['source']).name} ({rep['partition']})", "",
             f"Scorer {rep['scorer_version']}; selection {json.dumps(rep['selection']['n_parents'])} parents.", ""]
    d3 = [k for k in rep["summary"] if k.split("|")[0] in DIRECTION3_FAMILIES]
    if d3:
        lines += ["| family | profile | baseline | episodes | eligible | failed | bal. acc | accuracy | parent status | "
                  "predicted classes | gold classes |", "|" + "---|" * 11]
        for k in d3:
            fam, prof, b = k.split("|")
            s = rep["summary"][k]
            lines.append(f"| {fam} | {prof} | {b} | {s['n_episodes']} | {s['n_eligible']} | {s['n_failed']} | "
                         f"{f3(s.get('balanced_accuracy'))} | {f3(s.get('accuracy'))} | "
                         f"{json.dumps(rep['parent_predict_status'][k])} | "
                         f"{json.dumps(s.get('predicted_class_distribution', {}))} | "
                         f"{json.dumps(s.get('gold_class_distribution', {}))} |")
    p4 = [k for k in rep["summary"] if k.startswith("P04|")]
    if p4:
        lines += ["", "| profile | baseline | episodes | q01 eligible | q01 failed | mean all-set Pearson | "
                      "q01 reward (top50 r+) | skill vs no change | skill vs mean_shift | q02 eligible | "
                      "q02 norm. signed P@50 |", "|" + "---|" * 11]
        for k in p4:
            _, prof, b = k.split("|")
            s = rep["summary"][k]
            q1, q2 = s["q01"], s["q02"]
            lines.append(f"| {prof} | {b} | {s['n_episodes']} | {q1['n_eligible']} | "
                         f"{q1['n_eligible'] - q1['n_scored']} | {f3(q1['mean_all_pearson'])} | "
                         f"{f3(q1['mean_reward_gold_top50_pearson'])} | {f3(q1['skill_vs_no_change'])} | "
                         f"{f3(q1.get('skill_mse_vs_mean_shift'))} | {q2['n_eligible']} | "
                         f"{f3(q2['mean_normalized_signed_precision_at_50'])} |")
    if rep.get("dev_best"):
        lines += ["", "Dev B* (registry comparator rule; failures incorrect):", ""]
        for k, v in rep["dev_best"].items():
            lines.append(f"- {k}: best = {v['best']} ({json.dumps({b: (None if x is None else round(x, 4)) for b, x in v['values'].items()})})")
    return "\n".join(lines) + "\n"
