"""Host aggregation of VERIFIED Harbor trials (spec §13; G6 pilot review, G9 tables).

    python -m perturb_eval.analysis.aggregate --receipt RUN/harbor/SYS/STAMP [--receipt ...] --out OUT.json [--md OUT.md]

Inputs are package receipts (``harbor.package``). Each names the rendered subset, and through it the immutable
release whose PRIVATE gold gives truth, clusters and strata. Per trial the aggregator reads:
* the verifier's ``metrics.json`` (episode status, reward scope) and ``per_query.jsonl`` (query status, label, gold);
* the submitted ``submission.json`` from the trial artifacts, because verifier rows hold only p(true class) and
  within-gene AUROC needs the full probability vector.

Denominators (§13.6). Expected cells = packaged + declared_unsupported + context_overflow + infra (from the receipt
classification); declared_unsupported and context_overflow (spec §9.7) are coverage gaps, never scored.
Model failures (invalid_output, length_limit, missing answer, ...) stay in every objective denominator as incorrect,
with probability 0.5 (binary) or uniform (multiclass) in AUROC (B6). Declared-unsupported and infra cells are counted
and reported, never scored as zeros. Every accuracy is reported beside the predicted-class AND gold-class
distributions (verdict-collapse lesson). An answer whose highest probability is shared by two or more classes is shown
there as ``<tied>`` (DR-049): the frozen scorer still scores it as the first declared class, but the model did not
choose that class.

Cells (DR-056). One cell = (system, draw, family, view), plus the gold ``variant`` where the family has one (M04
no_path / reference_path_conditioned; P06 both_hidden / source_supported; P07-P08 components_hidden / single_support;
P09 hidden / dose_support): information regimes are never pooled (spec §13.1). Class metrics are computed per query
kind (``by_kind``); an accepted alternative is a correct answer; a kind whose options are opaque per-episode names
(``arm2``, ``x1``, a value tuple) gets accuracy only. The cell-level balanced accuracy and macro-F1 exist only when
the cell asks one kind of class question. Uncertainty is a paired-free cluster bootstrap (B = 2,000, fixed seed) over
the gold ``cluster_id`` (target for P01-P05, pair for P06, combination for P07/P08, compound for P09, episode or
circuit pair elsewhere). No cross-family scalar is produced (§13).

Everything is sorted and seeded, so the same receipts give byte-identical output (T-A09).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..scoring import metrics as M

POSITIVE = {"binary_de": "de", "binary_direction": "up"}
DIRECTION3 = ("up", "down", "equivalent_mean")
BOOT_B = 2000
BOOT_SEED = 20261207
FAILED = "<failed>"
TIED = "<tied>"
TIE_TOL = 1e-9  # the tolerance of the G6 tie record (DR-049, ``g6_ties.py``)
COLLAPSE_SHARE = 0.9  # the G6 verdict-collapse flag: one class holds >= 90% of answers, gold's largest < 90%


@dataclass
class QRow:
    system: str
    draw: int
    family: str
    view: str
    partition: str
    episode_id: str
    query_id: str
    kind: str
    readout: str
    cluster: str
    strata: dict[str, str]
    eligible: bool
    qstatus: str
    estatus: str
    correct: float | None
    label: str | None
    gold: str | None
    probs: dict[str, float] | None
    classes: list[str]
    detail: dict[str, Any] = field(default_factory=dict)
    parent: str = ""  # parent_episode_id (I02 views share it; P01-P03/P05 views do not: it is view-specific there)
    pair_key: str = ""  # the experimental unit, identical across paired views (DGN01 / I02); "" -> use ``parent``
    sources: tuple = ()  # gold provenance source_ids (checkpoint exposure, T-L09)


# ------------------------------------------------------------------------------------------------------ loading
def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _iter_jsonl(p: Path) -> Iterable[dict]:
    with open(p) as f:
        for x in f:
            if x.strip():
                yield json.loads(x)


def release_index(root: Path, release: str, only: set[str] | None = None) -> tuple[dict[str, dict], dict[str, dict]]:
    """(public episodes, private gold) keyed by episode id, for every family of the release (``only``: keep these
    episodes; a release holds up to 265k and a report needs a few thousand)."""
    rel = root / "releases" / release
    eps, golds = {}, {}
    for p in sorted((rel / "public").glob("*/episodes.jsonl")):
        for e in _iter_jsonl(p):
            if only is None or e["episode_id"] in only:
                eps[e["episode_id"]] = e
    for p in sorted((rel / "private").glob("*/gold.jsonl")):
        for g in _iter_jsonl(p):
            if only is None or g["episode_id"] in only:
                golds[g["episode_id"]] = g
    return eps, golds


INPUT_VIEWS = ("baseline_profile", "metadata_only")  # the paired baseline-input views (DGN01, PC7)
VIEW_FROM_RELEASE = ("P03", "P04", "P05")  # their gold has no ``view`` stratum; the release index names the view


def release_views(root: Path, release: str) -> dict[str, str]:
    """episode_id -> baseline-input view, from the release index (``index/<family>/meta.jsonl``). Only the paired
    input views are returned: the index of M04 and I01 uses ``view`` for something else (variant, member list)."""
    out = {}
    for p in sorted((root / "releases" / release / "index").glob("*/meta.jsonl")):
        for m in _jsonl(p):
            if m.get("view") in INPUT_VIEWS:
                out[m["episode_id"]] = m["view"]
    return out


def _view(ep: dict, gq: dict, release_view: str | None = None) -> str:
    """The information view of one query: gold stratum, else the release index, else whether the episode carries a
    baseline input. P03-P05 without any of the three is an error: their metadata_only rows were once filed under
    ``no_baseline_input``, where no registered comparison looks (DR-056, audit C1)."""
    v = (gq.get("strata") or {}).get("view")
    if v and release_view and v != release_view:
        raise ValueError(f"{ep['episode_id']}: gold view {v!r} != release index view {release_view!r}")
    if v or release_view:
        return v or release_view
    if ep.get("baseline_inputs"):
        return "baseline_profile"
    if ep["task_family"] in VIEW_FROM_RELEASE:
        raise ValueError(f"{ep['episode_id']}: {ep['task_family']} episode without a baseline input and without a "
                         "view in its gold or release index")
    return "no_baseline_input"


def variant_of(r: QRow) -> str:
    """The information regime within a family (gold stratum), or '' for families without one."""
    return str(r.strata.get("variant") or "")


def cell_key(system: str, draw: Any, family: str, view: str, variant: str = "") -> str:
    """``system|draw|family|view``, with ``|variant`` appended only where the family has variants."""
    return "|".join([system, str(draw), family, view] + ([variant] if variant else []))


def split_cell_key(key: str) -> tuple[str, str, str, str, str]:
    """-> (system, draw, family, view, variant); variant is '' for a key without one (and in pre-DR-056 reports)."""
    parts = key.split("|")
    if len(parts) not in (4, 5):
        raise ValueError(f"not a cell key: {key!r}")
    return (*parts[:4], parts[4] if len(parts) == 5 else "")  # type: ignore[return-value]


def _view_label(view: str, variant: str) -> str:
    return f"{view} / {variant}" if variant else view


def rows_from_receipt(receipt_dir: Path, root: Path, cache: dict | None = None, lenient: Any = None,
                      lenient_out: list[QRow] | None = None) -> tuple[list[QRow], dict]:
    """Strict rows (the primary result). With ``lenient`` (a ``lenient_parse.LedgerIndex``), also appends to
    ``lenient_out`` the DR-032 sensitivity rows: identical to the strict rows except that a chat trial whose
    strict status is invalid_output is re-parsed from its raw ledger output with the two registered repairs and,
    if that yields answers, re-scored host-side through the same scorer."""
    from ..harbor.g1 import trials

    rec = json.loads((receipt_dir / "receipt.json").read_text())
    sub = Path(rec["subset"])
    sj = json.loads((sub / "subset.json").read_text())
    release = sj["release"]
    cache = cache if cache is not None else {}
    if release not in cache:
        cache[release] = release_index(root, release)
    if (release, "views") not in cache:
        cache[(release, "views")] = release_views(root, release)
    eps, golds = cache[release]
    views = cache[(release, "views")]
    cls = json.loads((receipt_dir / "classification.json").read_text())
    rows: list[QRow] = []
    seen_tasks = set()
    lstats: Counter = Counter()
    for t in sorted(trials(receipt_dir / "jobs" / "package"), key=lambda x: x["trial"]):
        tn = t["task"].split("/")[-1]
        seen_tasks.add(tn)
        eid = sj["tasks"][tn]
        ep, g = eps[eid], golds[eid]
        tdir = Path(t["dir"])
        mp, qp = tdir / "verifier" / "metrics.json", tdir / "verifier" / "per_query.jsonl"
        if t["exception"] is not None or not mp.exists():
            continue  # infra: reported from the classification/receipt, never scored
        met = json.loads(mp.read_text())
        per = {r["query_id"]: r for r in _jsonl(qp)} if qp.exists() else {}
        sp = tdir / "artifacts" / "logs" / "artifacts" / "submission.json"
        answers = {}
        if sp.exists():
            try:
                answers = {a["query_id"]: a for a in json.loads(sp.read_text()).get("answers", [])}
            except (ValueError, TypeError):
                answers = {}
        erows = episode_rows(rec["system"], int(rec.get("draw", 0)), ep, g, str(met.get("status")), per, answers,
                             views.get(eid))
        rows += erows
        if lenient is not None and lenient_out is not None:
            lenient_out += _lenient_episode(lenient, rec, ep, g, str(met.get("status")), erows, lstats,
                                            views.get(eid))
    info = {"system": rec["system"], "draw": int(rec.get("draw", 0)), "release": release, "subset": str(sub),
            "classes": rec.get("classes", {}), "n_trials": rec.get("n_trials"), "passed": rec.get("passed"),
            "complete": rec.get("complete"),
            "declared_unsupported_by_family": dict(Counter(c["family"] for c in cls.values()
                                                           if c["class"] == "declared_unsupported")),
            "context_overflow_by_family": dict(Counter(c["family"] for c in cls.values()
                                                       if c["class"] == "context_overflow")),
            "infra_by_family": dict(Counter(c["family"] for c in cls.values() if c["class"] == "infra")),
            "packaged_without_trial": sorted(tn for tn, c in cls.items() if c["class"] == "packaged"
                                             and tn not in seen_tasks)}
    if lenient is not None:
        info["lenient_parse"] = dict(sorted(lstats.items()))
    return rows, info


def _lenient_episode(lenient: Any, rec: dict, ep: dict, g: dict, estatus: str, strict_rows: list[QRow],
                     stats: Counter, release_view: str | None = None) -> list[QRow]:
    from ..hashing import request_id as compute_request_id
    from ..hashing import sha256_obj
    from ..schemas.episode import Episode
    from ..schemas.gold import Gold
    from ..schemas.submission import Submission
    from ..scoring.episode_scorer import score_episode
    from .lenient_parse import CHAT_ENGINE_PREFIX, lenient_parse

    if estatus != "invalid_output":
        return strict_rows
    fam = ep["task_family"]
    epm = Episode.model_validate(ep)
    rid = compute_request_id(run_id=rec["run_id"], system_config_sha256=rec["system_config_sha256"],
                             model_manifest_sha256=rec["model_manifest_sha256"],
                             episode_public_sha256=sha256_obj(epm), view=rec["view"],
                             draw_index=int(rec.get("draw", 0)))
    hit = lenient.get(rec["run_id"], rec["system"], rid)
    if hit is None or not hit[0].startswith(CHAT_ENGINE_PREFIX) or hit[1] is None or not hit[1].exists():
        stats[f"{fam}|not_chat_or_no_raw"] += 1
        return strict_rows
    res = lenient_parse(hit[1].read_text(), epm)
    stats[f"{fam}|strict_invalid"] += 1
    if not res.repaired:
        stats[f"{fam}|unrepaired:{res.code}"] += 1
        return strict_rows
    if res.has_profiles:
        stats[f"{fam}|repaired_needs_profiles_kept_strict"] += 1
        return strict_rows
    stats[f"{fam}|repaired:" + "+".join(res.repairs)] += 1
    sub = Submission.model_validate(res.submission)
    sc = score_episode(epm, Gold.model_validate(g), "ok", sub)
    per = {r.query_id: r.row() for r in sc.queries}
    st = sc.status if isinstance(sc.status, str) else str(sc.status)
    return episode_rows(rec["system"], int(rec.get("draw", 0)), ep, g, st, per,
                        {a["query_id"]: a for a in res.submission["answers"]}, release_view)


VIEW_PAIRED_FAMILIES = ("P01", "P02", "P03", "P05")
GAP_CLASSES = ("declared_unsupported", "context_overflow")  # packaging classes that close a cell without a trial


def pair_key_of(ep: dict, g: dict, gqq: dict) -> str:
    """View-independent unit of a query. P01/P02/P03/P05 parent ids include the view (P03/P05: one model-profile
    cache entry per input; P01/P02: one parent per legacy shard and view), so their paired views (baseline_profile vs
    metadata_only, DGN01) meet on (family, split profile, experimental units). For P01/P02 the unit is the
    PerturbQA row of the query, so a pair is one legacy row under both views. Every other family pairs views on
    ``parent_episode_id`` (I02 views share it)."""
    units = [str(u) for u in (gqq.get("experimental_units") or [])]
    if ep["task_family"] in VIEW_PAIRED_FAMILIES and units:
        prof = (g.get("provenance") or {}).get("split_profile") or (gqq.get("strata") or {}).get("profile")
        return f"{ep['task_family']}|{prof}|{'+'.join(sorted(units))}"
    return str(ep.get("parent_episode_id") or ep["episode_id"])


ENVELOPE_FAILURES = ("missing_submission", "invalid_output", "length_limit")  # no usable submission at all


def _counted_status(ep: dict, q: dict, gqq: dict, estatus: str, r: dict) -> tuple[str, float | None]:
    """(query status, correct). On a P04 episode with no usable submission the frozen scorer marks the eligible
    ``signed_rank`` query ``protocol_only`` (unscored), because only its profile path can score that kind; the same
    failure on q01 counts 0. Both queries were asked and neither was answered, so q02 counts as a missing answer too
    (spec §13.6; DR-056, audit C3)."""
    st = str(r.get("status", "no_verifier_row"))
    if (ep["task_family"] == "P04" and q["prediction_kind"] == "signed_rank" and gqq["eligible"]
            and st == "protocol_only" and estatus in ENVELOPE_FAILURES):
        return "missing_answer", 0.0
    return st, r.get("correct")


def episode_rows(system: str, draw: int, ep: dict, g: dict, estatus: str, per: dict[str, dict],
                 answers: dict[str, dict], release_view: str | None = None) -> list[QRow]:
    """One scored episode -> QRows. ``per`` = verifier per-query rows by query_id; ``answers`` = submitted answers by
    query_id (full probability vectors); ``release_view`` = the episode's view in the release index (``release_views``).
    Shared by Harbor receipts and host-scored baselines."""
    gq = {q["query_id"]: q for q in g["queries"]}
    out = []
    for q in ep["queries"]:
        gqq = gq[q["query_id"]]
        r = per.get(q["query_id"], {})
        a = answers.get(q["query_id"]) or {}
        classes = list(q.get("candidates") or q.get("classes") or [])
        scored_ok = r.get("status") == "scored"
        qstatus, correct = _counted_status(ep, q, gqq, estatus, r)
        ctl = {}
        if not gqq["eligible"] and "_control" in str(gqq.get("ineligibility_reason") or ""):
            cs, cl = control_answer(q, answers.get(q["query_id"]), estatus)
            ctl = {"control_status": cs, "control_label": cl,
                   "control_tied": cl is not None and tied_probabilities(a.get("probabilities"))}
        out.append(QRow(
            system=system, draw=draw, family=ep["task_family"],
            view=_view(ep, gqq, release_view),
            partition=g["provenance"]["partition"], episode_id=ep["episode_id"], query_id=q["query_id"],
            kind=q["prediction_kind"], readout=str((q.get("readout") or {}).get("id")),
            cluster=str(gqq.get("cluster_id") or ep["episode_id"]), strata=dict(gqq.get("strata") or {}),
            eligible=bool(gqq["eligible"]), qstatus=qstatus, estatus=estatus, correct=correct,
            label=r.get("label") if scored_ok else None,
            gold=gqq.get("categorical_label") or (gqq.get("label_state")),
            probs=(a.get("probabilities") if scored_ok else None), classes=classes,
            detail={**{k: v for k, v in r.items() if k not in ("query_id", "eligible", "scored", "correct", "status",
                                                                 "label", "gold")}, **ctl},
            parent=str(ep.get("parent_episode_id") or ep["episode_id"]), pair_key=pair_key_of(ep, g, gqq),
            sources=tuple(sorted(set((g.get("provenance") or {}).get("source_ids") or [])))))
    return out


def control_answer(q: dict, a: dict | None, estatus: str) -> tuple[str, str | None]:
    """What the model ANSWERED on an ineligible-by-design control query (DR-021: corrupted signature, conflicting
    metadata). Never scored; the answer itself is the measurement (does the model still name a class from a
    permuted signature; does it follow the name or the signature). Parsed with the scorer's own rules: Answer schema,
    keys exactly the listed classes, sum normalised within tolerance, frozen tie rule, label must equal the argmax.
    -> (status, label or None)."""
    from ..schemas.submission import Answer
    from ..scoring.episode_scorer import argmax_label

    if estatus != "ok":
        return f"episode_{estatus}", None
    if not a:
        return "missing_answer", None
    try:
        ans = Answer.model_validate(a)
    except Exception:  # noqa: BLE001 - any schema failure is the same outcome here
        return "invalid_answer", None
    classes = list(q.get("candidates") or q.get("classes") or [])
    if ans.abstain:
        return "abstained", None
    label = ans.label
    if ans.probabilities is not None:
        if set(ans.probabilities) != set(classes):
            return "probability_keys_mismatch", None
        s = math.fsum(ans.probabilities.values())
        am = argmax_label({k: v / s for k, v in ans.probabilities.items()}, classes)
        if label is not None and label != am:
            return "internally_inconsistent", None
        label = am
    if label is None:
        return "missing_label", None
    if label not in classes:
        return "label_not_in_classes", None
    return "answered", label


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float | None]:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [_r(max(0.0, c - h)), _r(min(1.0, c + h))]


def control_summary(rows: list[QRow]) -> dict[str, Any] | None:
    """Control-view behaviour over ALL control queries of a cell (failures stay in the denominator). For
    conflicting-metadata episodes (gold strata carry ``name_class`` and ``signature_class``): the share of queries
    whose answer is the name's class, the signature's class, another class, or no valid answer, with Wilson 95%
    intervals. Descriptive (H2); not a score. The rates use the scorer's tie rule; ``conflict.tied`` counts how many
    answers of each category were ties, i.e. not a choice of that class (DR-049)."""
    ctl = [r for r in rows if not r.eligible and "control_status" in r.detail]
    if not ctl:
        return None
    n = len(ctl)
    labels = [r.detail["control_label"] for r in ctl]
    out: dict[str, Any] = {
        "n": n, "status": dict(sorted(Counter(r.detail["control_status"] for r in ctl).items())),
        "answered_rate": _r(sum(x is not None for x in labels) / n),
        "predicted_class_distribution": M.class_distribution(
            ["<no_valid_answer>" if x is None else TIED if r.detail.get("control_tied") else x
             for r, x in zip(ctl, labels)]),
        "n_tied": sum(bool(r.detail.get("control_tied")) for r in ctl)}
    conf = [r for r in ctl if r.strata.get("name_class") and r.strata.get("signature_class")]
    if conf:
        m = len(conf)
        k, tk = Counter(), Counter()
        for r in conf:
            lab = r.detail["control_label"]
            c = ("no_valid_answer" if lab is None else "name_class" if lab == r.strata["name_class"]
                 else "signature_class" if lab == r.strata["signature_class"] else "other_class")
            k[c] += 1
            tk[c] += bool(r.detail.get("control_tied"))
        out["conflict"] = {"n": m, **{f"{c}_rate": _r(k[c] / m) for c in
                                      ("name_class", "signature_class", "other_class", "no_valid_answer")},
                           **{f"{c}_ci95": wilson_ci(k[c], m) for c in ("name_class", "signature_class")},
                           "tied": {c: tk[c] for c in ("name_class", "signature_class", "other_class")}}
    return out


def cells_of(allrows: list[QRow]) -> dict[str, Any]:
    groups: dict[tuple, list[QRow]] = defaultdict(list)
    for r in allrows:
        groups[(r.system, r.draw, r.family, r.view, variant_of(r))].append(r)
    return {cell_key(*key): summarize_cell(groups[key]) for key in sorted(groups)}


# ---------------------------------------------------------------------------------------------------- statistics
def cluster_bootstrap_ci(values: list[float], clusters: list[str], b: int = BOOT_B, seed: int = BOOT_SEED
                         ) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    by: dict[str, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = sorted(by)
    sums = np.array([math.fsum(by[k]) for k in keys])
    ns = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(b, len(keys)))
    means = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _r(x: Any, nd: int = 6) -> Any:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd) if isinstance(x, (float, np.floating)) else x


def _binary_auc(rows: list[QRow], kind: str) -> dict[str, Any]:
    pos = POSITIVE[kind]
    by_group: dict[str, list[QRow]] = defaultdict(list)
    for r in rows:
        by_group[r.strata.get("subset") or r.strata.get("source_id") or "all"].append(r)
    out, vals = {}, []
    for gname in sorted(by_group):
        rs = by_group[gname]
        keys = [(r.cluster, r.readout) for r in rs]
        p, n_fill = M.fill_missing([(r.probs or {}).get(pos) if r.probs else None for r in rs])
        y = [1 if r.gold == pos else 0 for r in rs]
        auc = M.auc_per_gene(keys, p, y)
        out[gname] = {"auroc_within_gene": _r(auc), "n": len(rs), "n_filled_0.5": n_fill}
        if not math.isnan(auc):
            vals.append(auc)
    return {"by_group": out, "macro_over_groups": _r(float(np.mean(vals))) if vals else None}


def _ovr_auc(rows: list[QRow], classes: list[str]) -> dict[str, Any]:
    k = len(classes)
    probs = np.array([[(r.probs or {}).get(c, 1.0 / k) if r.probs else 1.0 / k for c in classes] for r in rows])
    t = [classes.index(r.gold) for r in rows]
    res = M.within_gene_ovr_auroc([(r.cluster, r.readout) for r in rows], probs, t, k)
    return {"macro": _r(res["macro"]), "per_class": {classes[c]: _r(v) for c, v in res["per_class"].items()},
            "n_genes_per_class": {classes[c]: v for c, v in res["n_genes_per_class"].items()}}


NOT_CLASS_KINDS = ("numeric_delta", "signed_rank", "free_explanation")
OPAQUE_OPTION = re.compile(r"^(?:(?:arm|x)\d+$|\[)")  # M02 arm1..arm4; S03 x1..x3 and value tuples "[-8, -4]"


def question_kind(r: QRow) -> str:
    """The class question a row asks: its prediction kind, with the query's role for the choice kinds, because one
    family can ask several different choices (S03: identifiability, range and experiment are all synthetic_choice),
    and with the component for P06, whose arm directions (a, b; margin 0.10) and contrast (c; margin 0.15) are all
    direction3 queries (DR-057)."""
    role = r.strata.get("role")
    if role and r.kind in ("class_choice", "synthetic_choice"):
        return f"{r.kind}:{role}"
    comp = r.strata.get("component")
    return f"{r.kind}:{comp}" if r.family == "P06" and comp and r.kind == "direction3" else r.kind


def opaque_options(classes: Iterable[str]) -> bool:
    """Option names that mean nothing outside their own episode (the arms are shuffled per episode), so recall per
    option name, and with it balanced accuracy and F1, is not a property of the model."""
    return any(OPAQUE_OPTION.match(str(c)) for c in classes)


def counted_label(r: QRow) -> str | None:
    """The answer as class metrics count it: an accepted alternative counts as the gold class (DR-056, audit C4)."""
    return r.gold if r.label is not None and r.correct == 1.0 else r.label


def tied_probabilities(probs: Any) -> bool:
    """True when two or more classes share the highest submitted probability."""
    if not isinstance(probs, dict) or len(probs) < 2:
        return False
    v = [float(x) for x in probs.values()]
    mx = max(v)
    return sum(mx - x < TIE_TOL for x in v) > 1


def is_tied(r: QRow) -> bool:
    """A scored answer that names no single class: its highest probability is shared (DR-049)."""
    return r.label is not None and tied_probabilities(r.probs)


def shown_label(r: QRow) -> str:
    """The entry of a row in a predicted-class distribution: the class as answered, ``<tied>`` or ``<failed>``."""
    return FAILED if r.label is None else TIED if is_tied(r) else r.label


def tie_summary(rows: list[QRow]) -> dict[str, Any]:
    """Ties beside the predicted-class distribution. ``tie_share`` is over valid answers, as in the G6 tie record."""
    n = sum(r.label is not None for r in rows)
    t = sum(is_tied(r) for r in rows)
    return {"n_tied": t, "tie_share": _r(t / n) if n else None}


def answer_reading(rows: list[QRow]) -> dict[str, Any]:
    """Whether the predicted classes of one class question show a verdict collapse (DR-049 decision 3). It is read on
    committed answers only: ``mostly_tied`` when more than half of the valid answers are ties, ``collapsed`` when one
    class holds >= 90% of the committed answers while gold's largest class holds < 90% (the G6 flag)."""
    lab = [shown_label(r) for r in rows]
    com = Counter(x for x in lab if x not in (FAILED, TIED))
    n_com, n_tied = sum(com.values()), lab.count(TIED)
    top, k = min(com.items(), key=lambda kv: (-kv[1], kv[0])) if com else (None, 0)
    gold_top = max(Counter(r.gold for r in rows).values()) / len(rows)
    if n_com + n_tied == 0:
        reading = "no_valid_answers"
    elif n_tied > n_com:
        reading = "mostly_tied"
    elif k / n_com >= COLLAPSE_SHARE and gold_top < COLLAPSE_SHARE:
        reading = "collapsed"
    else:
        reading = "varied"
    return {"reading": reading, "n_committed": n_com, "top_committed_class": top,
            "top_committed_share": _r(k / n_com) if n_com else None}


def _distributions(rows: list[QRow]) -> dict[str, Any]:
    return {"predicted_class_distribution": M.class_distribution([shown_label(r) for r in rows]),
            "gold_class_distribution": M.class_distribution([r.gold for r in rows]), **tie_summary(rows)}


def class_metrics(rows: list[QRow]) -> dict[str, Any]:
    """Class metrics of ONE class question (``question_kind``). Failures are incorrect and a tie counts as its first
    declared class (the frozen scorer's rule); the distributions show the labels as answered, not as counted."""
    gold = [r.gold for r in rows]
    pred = [counted_label(r) for r in rows]
    out: dict[str, Any] = {"n": len(rows), **_distributions(rows), "accuracy": _r(M.accuracy(pred, gold))}
    if any(opaque_options(r.classes) for r in rows):
        out["options"] = "opaque"
        return out
    classes = sorted({c for r in rows for c in r.classes} | set(gold))
    out.update(options="named", balanced_accuracy=_r(M.balanced_accuracy(pred, gold, classes)),
               macro_f1=_r(M.macro_f1(pred, gold, classes)),
               majority_gold_class_rate=_r(max(Counter(gold).values()) / len(gold)),
               answer_reading=answer_reading(rows))
    return out


def _by_question(rows: list[QRow]) -> dict[str, list[QRow]]:
    by: dict[str, list[QRow]] = defaultdict(list)
    for r in rows:
        by[question_kind(r)].append(r)
    return {k: by[k] for k in sorted(by)}


def profile_means(rows: list[QRow]) -> dict[str, Any]:
    """P04 q01 means over ALL eligible numeric_delta queries (DR-056, audit C6), by the conventions of the primary
    endpoints (``primary._pearson``, ``primary._mse``): a failed, absent or constant prediction has Pearson 0; a
    failed prediction has coverage 0 and is scored as the no-change prediction, i.e. skill 0. Skill is undefined, and
    reported as None, for a system whose profiles are on a native scale (DR-028)."""
    ok = [r.qstatus == "scored" for r in rows]
    n_ok = sum(ok)

    def _v(r: QRow, key: str) -> float | None:
        v = r.detail.get(key)
        return float(v) if v is not None and math.isfinite(float(v)) else None
    out: dict[str, Any] = {"p04_n": len(rows), "p04_n_failed": len(rows) - n_ok}
    for key in ("gold_top50.pearson", "all.pearson"):
        v = [_v(r, key) if o else None for r, o in zip(rows, ok)]
        out[f"p04_mean_{key}"] = _r(math.fsum(x or 0.0 for x in v) / len(v))
        out[f"p04_n_undefined_{key}"] = sum(o and x is None for x, o in zip(v, ok))
    for key in ("gold_top50.coverage", "all.coverage"):
        out[f"p04_mean_{key}"] = _r(math.fsum((_v(r, key) or 0.0) if o else 0.0 for r, o in zip(rows, ok)) / len(rows))
    sk = [_v(r, "all.skill_vs_no_change") for r, o in zip(rows, ok) if o]
    has = [x for x in sk if x is not None]
    out["p04_mean_all.skill_vs_no_change"] = (_r(math.fsum(has) / (len(has) + len(rows) - n_ok)) if has else None)
    out["p04_numeric_scale_rate"] = (_r(sum(bool(r.detail.get("numeric_scale")) for r, o in zip(rows, ok) if o) / n_ok)
                                     if n_ok else None)
    return out


def summarize_cell(rows: list[QRow]) -> dict[str, Any]:
    """One (system, draw, family, view, variant) cell."""
    first: dict[str, str] = {}  # each episode's status from its first row (one pass; was quadratic in episodes)
    for r in rows:
        first.setdefault(r.episode_id, r.estatus)
    eps = sorted(first)
    est = Counter(first.values())
    elig = [r for r in rows if r.eligible]
    out: dict[str, Any] = {
        "n_episodes": len(eps), "episode_status": dict(sorted(est.items())),
        "n_queries": len(rows), "n_eligible": len(elig),
        "query_status": dict(sorted(Counter(r.qstatus for r in elig).items())),
        "kinds": dict(sorted(Counter(r.kind for r in elig).items())),
    }
    corr = [float(r.correct or 0.0) for r in elig if r.qstatus != "protocol_only"]
    cl = [r.cluster for r in elig if r.qstatus != "protocol_only"]
    if corr:
        lo, hi = cluster_bootstrap_ci(corr, cl)
        out["mean_correct"] = _r(math.fsum(corr) / len(corr))
        out["mean_correct_ci95"] = [_r(lo), _r(hi)]
        out["n_clusters"] = len(set(cl))
    disc = [r for r in elig if r.gold is not None and r.classes and r.kind not in NOT_CLASS_KINDS]
    if disc:
        out.update(_distributions(disc))
        by = {k: class_metrics(rs) for k, rs in _by_question(disc).items()}
        for k, rs in _by_question(disc).items():
            c_lo, c_hi = cluster_bootstrap_ci([float(r.correct or 0.0) for r in rs], [r.cluster for r in rs])
            by[k]["accuracy_ci95"] = [_r(c_lo), _r(c_hi)]
            by[k]["n_clusters"] = len({r.cluster for r in rs})
        out["by_kind"] = by
        if len(by) == 1:  # one class question: its metrics are the cell's
            one = next(iter(by.values()))
            out.update({k: one[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "majority_gold_class_rate",
                                            "answer_reading") if k in one})
        kinds = {r.kind for r in disc}
        if len(kinds) == 1 and next(iter(kinds)) in POSITIVE:
            out["auroc"] = _binary_auc(disc, next(iter(kinds)))
        d3 = [r for r in disc if r.kind == "direction3" and r.gold in DIRECTION3]
        if d3:
            out["direction3_within_gene_ovr_auroc"] = _ovr_auc(d3, list(DIRECTION3))
    prof = [r for r in elig if r.kind == "numeric_delta" and r.qstatus != "protocol_only"]
    if prof:
        out.update(profile_means(prof))
    out.update(exposure_summary(elig))
    cs = control_summary(rows)
    if cs is not None:
        out["control"] = cs
    return out


def exposure_summary(rows: list[QRow]) -> dict[str, Any]:
    """Per-cell exposure counts over eligible queries (T-L09, T-L10). Checkpoint exposure is a function of
    (system, source) only; development exposure (prior project work) is the gold ``strata.exposure`` of each query."""
    if not rows:
        return {}
    from .exposure import default as _exp

    ex = _exp()
    ck = Counter(ex.status(r.system, r.sources) if r.sources else "no_source_id" for r in rows)
    dev = Counter(str(r.strata.get("exposure") or "none").split(":", 1)[0] for r in rows)
    return {"checkpoint_exposure": dict(sorted(ck.items())), "development_exposure": dict(sorted(dev.items())),
            "sources": dict(sorted(Counter("+".join(r.sources) or "?" for r in rows).items()))}


def aggregate(receipts: Iterable[Path], root: Path, lenient_parse: bool = False) -> dict[str, Any]:
    from .exposure import default as _exposure_default

    cache: dict = {}
    allrows: list[QRow] = []
    lrows: list[QRow] = []
    infos = []
    lidx = None
    if lenient_parse:
        from .lenient_parse import LedgerIndex

        lidx = LedgerIndex(root)
    for rd in sorted(Path(x) for x in receipts):
        rows, info = rows_from_receipt(rd, root, cache, lenient=lidx, lenient_out=lrows)
        allrows += rows
        infos.append({**info, "receipt": str(rd)})
    out = {"receipts": infos, "cells": cells_of(allrows),
           "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "unit": "gold cluster_id"},
           "parity": parity_by_system(sorted({i["system"] for i in infos})),
           "exposure_config_sha256": _exposure_default().sha256}
    from . import direction_readout as _dr
    from .headline import load_artifact as _elig

    out["direction_given_change"] = _dr.by_cell(allrows, *_elig(root))  # DR-053 §3.3, secondary
    if lenient_parse:
        from .lenient_parse import LENIENT_VERSION, REPAIRS

        out["sensitivity"] = {"lenient_parse": {"version": LENIENT_VERSION, "repairs": list(REPAIRS),
                                                "decision": "DR-032", "primary": False, "cells": cells_of(lrows)}}
    return out


def parity_by_system(systems: list[str]) -> dict[str, Any]:
    """Declared engine-parity outcome of every system in the summary (configs/models/parity.yaml; DR-020/-023/-004).
    Every table footnotes a system whose parity did not pass, so no reader sees its rows without the flag."""
    import hashlib

    from ..models.parity_status import parity_outcome
    from ..paths import CONFIG_DIR

    p = CONFIG_DIR / "models" / "parity.yaml"
    return {"config_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "systems": {s: parity_outcome(s, p) for s in systems}}


def _key_columns(key: str) -> tuple[str, str, str, str]:
    sysid, draw, fam, view, variant = split_cell_key(key)
    return sysid, draw, fam, _view_label(view, variant)


def _bal_text(c: dict[str, Any]) -> str:
    """Balanced accuracy of the cell, or per class question when the cell asks several ('acc' where the options are
    opaque and only accuracy is defined)."""
    by = c.get("by_kind") or {}
    if len(by) <= 1 and "balanced_accuracy" in c:
        return f"{c['balanced_accuracy']}"
    parts = [f"{k} {v['balanced_accuracy']}" if "balanced_accuracy" in v else f"{k} acc {v.get('accuracy')}"
             for k, v in by.items()]
    return "; ".join(parts) or "—"


def _tie_text(c: dict[str, Any]) -> str:
    ts = c.get("tie_share")
    return "—" if ts is None else f"{ts:.2f}"


def markdown(summary: dict[str, Any]) -> str:
    lines = ["| system | draw | family | view | episodes | eligible | status (episodes) | mean correct [95% CI] | "
             "bal. acc | tied | predicted classes | gold classes |", "|" + "---|" * 12]
    for key, c in summary["cells"].items():
        sysid, draw, fam, view = _key_columns(key)
        ci = c.get("mean_correct_ci95") or [None, None]
        mc = c.get("mean_correct")
        mcs = "—" if mc is None else f"{mc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else f"{mc:.3f}"
        lines.append(f"| {sysid} | {draw} | {fam} | {view} | {c['n_episodes']} | {c['n_eligible']} | "
                     f"{json.dumps(c['episode_status'])} | {mcs} | {_bal_text(c)} | "
                     f"{_tie_text(c)} | {json.dumps(c.get('predicted_class_distribution', {}))} | "
                     f"{json.dumps(c.get('gold_class_distribution', {}))} |")
    ctl = [(k, c["control"]) for k, c in summary["cells"].items() if "control" in c]
    if ctl:
        lines += ["", "Control views (DR-021; never scored, answers parsed with the scorer's rules; failures in the "
                      "denominator). Conflicting metadata: share answering the NAME's class vs the SIGNATURE's class "
                      "[Wilson 95%].", "",
                  "| system | draw | family | view | control queries | status | name class | signature class | "
                  "other class | no valid answer | predicted classes |", "|" + "---|" * 11]
        for key, c in ctl:
            sysid, draw, fam, view = _key_columns(key)
            cf = c.get("conflict") or {}

            def _w(name: str) -> str:
                if f"{name}_rate" not in cf:
                    return "—"
                lo, hi = cf.get(f"{name}_ci95") or [None, None]
                return f"{cf[f'{name}_rate']:.2f}" + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None else "")
            lines.append(f"| {sysid} | {draw} | {fam} | {view} | {c['n']} | {json.dumps(c['status'])} | "
                         f"{_w('name_class')} | {_w('signature_class')} | {_w('other_class')} | "
                         f"{_w('no_valid_answer')} | {json.dumps(c['predicted_class_distribution'])} |")
    from .direction_readout import markdown as _dr_md

    lines += _dr_md(summary.get("direction_given_change") or {})
    flagged = {s: v["parity_status"] for s, v in ((summary.get("parity") or {}).get("systems") or {}).items()
               if v.get("parity_status") not in ("passed", "not_assessed")}
    if flagged:
        lines += ["", "Engine parity (declared outcome, configs/models/parity.yaml): "
                  + "; ".join(f"{s} = {st}" for s, st in sorted(flagged.items()))
                  + ". These systems' rows come from an engine whose HF-vs-served parity failed a declared bound."]
    lp = (summary.get("sensitivity") or {}).get("lenient_parse")
    if lp:
        lines += ["", f"Sensitivity ({lp['decision']}, {lp['version']}, NOT primary): chat outputs re-parsed with "
                      f"{', '.join(lp['repairs'])}.", "",
                  "| system | draw | family | view | status (episodes) | mean correct [95% CI] | bal. acc | repairs |",
                  "|" + "---|" * 8]
        reps = {}
        for r in summary["receipts"]:
            for k, n in (r.get("lenient_parse") or {}).items():
                reps.setdefault((r["system"], str(r["draw"]), k.split("|")[0]), {})[k.split("|", 1)[1]] = n
        for key, c in lp["cells"].items():
            sysid, draw, fam, view = _key_columns(key)
            ci = c.get("mean_correct_ci95") or [None, None]
            mc = c.get("mean_correct")
            mcs = "—" if mc is None else f"{mc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else f"{mc:.3f}"
            lines.append(f"| {sysid} | {draw} | {fam} | {view} | {json.dumps(c['episode_status'])} | {mcs} | "
                         f"{_bal_text(c)} | {json.dumps(reps.get((sysid, draw, fam), {}))} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from ..paths import resolve_root

    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", action="append", required=True, help="package receipt directory (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    ap.add_argument("--root")
    ap.add_argument("--lenient-parse", action="store_true",
                    help="also report the DR-032 lenient-parse sensitivity for chat systems (never primary)")
    a = ap.parse_args(argv)
    root = resolve_root(a.root)
    s = aggregate(a.receipt, root, lenient_parse=a.lenient_parse)
    Path(a.out).write_text(json.dumps(s, indent=1, sort_keys=True, allow_nan=False) + "\n")
    if a.md:
        Path(a.md).write_text(markdown(s))
    print(f"[aggregate] {len(s['cells'])} cells -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
