"""G9 final report: one table per frozen cohort, never pooled over split profiles (DR-057; audit C8 and C10).

    python -m perturb_eval.analysis.final_report --root $PE --run final-g9-20261209 --out-dir DIR \
        [--baselines DIR] [--system S ...] [--jobs N] [--lenient-parse]

**Rows per table.** The G9 plan (``configs/runs/final_g9.yaml``, written to ``runs/_plans/final_g9/<cohort>.json``)
froze the episode ids of every cohort before any prediction. A table takes exactly those ids. Selecting by id, not by
the profile named in gold, is what makes P04 and P05 right: one episode can be test under several profiles and gold
names only the first. A cohort without a profile (P07.all, P08.all, M01.all, M02.all) is split into one table per
profile of the release index; a split that has its own cohort is not repeated.

**Accounting.** For each table, system and draw every expected episode ends in exactly one state: ``scored``,
``declared_unsupported``, ``context_overflow``, ``trial_failed`` (packaged, but an infrastructure exception or no
verifier output), ``infra`` or ``absent`` (no packaged receipt names it). Only the first three close the cell. A system
outside a table is named as such (``not_in_stage``, ``out_of_scope`` for a split-profile system, ``view_absent`` for a
system without text input on the metadata_only view), never shown as a gap.

**Numbers.** Draw 0 is the result. Draws 1-2 cover 20% of units, so they are compared with draw 0 on the same episodes
only (``draws``). Cells come from ``aggregate.summarize_cell``; each direction3 table also has a block per source with
balanced accuracy, recall per class (cluster-bootstrap intervals), ties and its DR-053 headline status. No number is
averaged over tables (spec §13).

**Registered comparisons (PC1-PC8).** Rows are the primary-stage ids of the registered cohort, selected by the view and
variant of the RELEASE INDEX; ``primary.check_registered_scope`` then checks the labels on the rows themselves. A
missing episode, a development-exposed row, a changed registry or a comparator fitted differently from the frozen B*
stops the report. ``--baselines`` is the ``baselines episodes --partition test`` output holding the comparator rows;
the same rows also appear as ``baseline:<name>`` in the P03, P04 and P07 tables (baseline_profile episodes only: a
baseline reads the profile, so it has no metadata_only answer).

The receipts must be from the frozen system configs and releases (``configs/runs/final_freeze.json``). Output is sorted
and seeded: the same inputs give byte-identical files (T-A09).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from . import direction_readout as DR
from .aggregate import (BOOT_B, BOOT_SEED, GAP_CLASSES, QRow, _r, _view_label, cells_of, counted_label,
                        exposure_summary, release_index, release_views, rows_from_receipt, shown_label, split_cell_key,
                        tie_summary, variant_of)

VERSION = "pe-final-report-2"  # 2: training exposure shown in the tables and on PC1-PC8 (no number changed)
CLOSED = ("scored", *GAP_CLASSES)
D3_FAMILIES = DR.FAMILIES
D3 = ("up", "down", "equivalent_mean")
TEXT_CLASSES = ("qwen", "composite")  # registry classes that read text, so the metadata_only view exists for them
METADATA_TASK_SET = "v0.1.0-view-metadata_only"


class ReportRefusal(RuntimeError):
    """An input differs from what was frozen, or a registered comparison is incomplete."""


# ------------------------------------------------------------------------------------------------------ the plan
@dataclass
class Table:
    """One cohort at one stage, for one split profile."""
    id: str
    stage: str
    cohort: str
    family: str
    profile: str | None
    ids: dict[str, set[str]]  # task set -> episode ids (draw 0)
    multi: dict[str, set[str]]  # task set -> the episodes that also have draws 1 and 2
    exposed: bool  # a development-exposed stratum: descriptive only
    n_units: int | None = None

    def all_ids(self) -> set[str]:
        return set().union(*self.ids.values()) if self.ids else set()


@dataclass
class Plan:
    cfg: dict[str, Any]
    cohorts: dict[str, dict[str, Any]]
    metas: dict[str, dict[str, Any]] = field(default_factory=dict)  # episode id -> release index row

    def episode_ids(self) -> set[str]:
        return {e for c in self.cohorts.values() for s in c["stages"].values() for x in s["episode_ids"].values()
                for e in x}


def load_plan(root: Path, cfg: dict[str, Any] | None = None) -> Plan:
    from ..runs import final
    from ..runs.pilot import _h

    cfg = cfg if cfg is not None else final.load()
    d = root / "runs" / "_plans" / cfg["plan_name"]
    summ = json.loads((d / "summary.json").read_text())
    if summ["config_sha256"] != _h(json.dumps(cfg, sort_keys=True)):
        raise ReportRefusal(f"{d}/summary.json was written for another final_g9.yaml")
    return Plan(cfg, {c: json.loads((d / f"{c}.json").read_text()) for c in sorted(cfg["cohorts"])})


def load_metas(root: Path, releases: Iterable[str], want: set[str]) -> dict[str, dict[str, Any]]:
    """Release index rows of the planned episodes. Every one must sit in exactly one release."""
    out: dict[str, dict[str, Any]] = {}
    for rel in sorted(releases):
        for p in sorted((root / "releases" / rel / "index").glob("*/meta.jsonl")):
            with open(p) as f:
                for line in f:
                    m = json.loads(line)
                    if m["episode_id"] in want:
                        if m["episode_id"] in out:
                            raise ReportRefusal(f"{m['episode_id']} is in two releases")
                        out[m["episode_id"]] = {**m, "release": rel, "family": p.parent.name}
    missing = want - set(out)
    if missing:
        raise ReportRefusal(f"{len(missing)} planned episodes are in no frozen release, e.g. {sorted(missing)[:3]}")
    return out


def planned_requests(plan: Plan) -> set[tuple[str, int, str]]:
    """Every (stage, draw, episode id) the plan asks for."""
    out = set()
    for c in plan.cohorts.values():
        for stage, s in c["stages"].items():
            out |= {(stage, 0, e) for x in s["episode_ids"].values() for e in x}
            out |= {(stage, d, e) for x in s["multi_draw_episode_ids"].values() for e in x for d in (1, 2)}
    return out


def tables_of(plan: Plan) -> list[Table]:
    """The report's tables. Together they must hold every planned request: a cell in no table would be missing from
    the ledger check without anyone noticing."""
    out = _tables(plan)
    have = {(t.stage, 0, e) for t in out for e in t.all_ids()}
    have |= {(t.stage, d, e) for t in out for x in t.multi.values() for e in x for d in (1, 2)}
    want = planned_requests(plan)
    if have != want:
        raise ReportRefusal(f"tables hold {len(have & want)} of {len(want)} planned requests"
                            f" and {len(have - want)} unplanned ones")
    return out


def _tables(plan: Plan) -> list[Table]:
    out: list[Table] = []
    for stage in sorted(plan.cfg["stages"]):
        st = plan.cfg["stages"][stage]
        names = (sorted(c for c, s in plan.cfg["cohorts"].items() if stage in (s.get("caps") or {}))
                 if st["cohorts"] == "all" else list(st["cohorts"]))
        own: dict[tuple[str, str], Table] = {}
        for c in sorted(names, key=lambda c: (plan.cohorts[c]["profile"] is None, c)):  # single-profile cohorts first
            rec = plan.cohorts[c]
            s = rec["stages"][stage]
            ids = {ts: set(x) for ts, x in s["episode_ids"].items()}
            multi = {ts: set(x) for ts, x in s["multi_draw_episode_ids"].items()}
            kw = {"stage": stage, "cohort": c, "family": rec["family"], "exposed": bool(rec["exposure_stratum"])}
            if rec["profile"]:
                t = Table(f"{stage}/{c}", profile=rec["profile"], ids=ids, multi=multi, n_units=s["n_units"], **kw)
                own[(rec["family"], rec["profile"])] = t
                out.append(t)
                continue
            profs = {e: plan.metas[e].get("profile") for x in ids.values() for e in x}
            distinct = sorted({str(p) for p in profs.values() if p is not None})
            if len(distinct) <= 1:
                out.append(Table(f"{stage}/{c}", profile=distinct[0] if distinct else None, ids=ids, multi=multi,
                                 n_units=s["n_units"], **kw))
                continue
            for p in distinct:
                def pick(d: dict[str, set[str]], p: str = p) -> dict[str, set[str]]:
                    return {ts: {e for e in x if str(profs.get(e)) == p} for ts, x in d.items()}
                pi, pm = pick(ids), pick(multi)
                o = own.get((rec["family"], p))
                if o is not None and all(x <= o.ids.get(ts, set()) for ts, x in pi.items()):
                    # the same episodes are the table of their own cohort. The two cohorts drew their repeat samples
                    # under different salts, so that table takes both samples.
                    for ts, x in pm.items():
                        o.multi[ts] = o.multi.get(ts, set()) | x
                    continue
                out.append(Table(f"{stage}/{c}[{p}]", profile=p, ids=pi, multi=pm, **kw))
    return sorted(out, key=lambda t: t.id)


def scope_of(table: Table, task_set: str, system: str, reg: dict[str, Any], cfg: dict[str, Any]) -> str:
    want = cfg["stages"][table.stage]["systems"]
    if want != "all_unblocked" and system not in want:
        return "not_in_stage"
    sp = reg.get("split_profile")
    if sp and table.profile != sp:
        return "out_of_scope"
    if task_set == METADATA_TASK_SET and reg["class"] not in TEXT_CLASSES:
        return "view_absent"
    return "expected"


# ----------------------------------------------------------------------------------------------------- receipts
@dataclass
class Evidence:
    """Everything the receipts of one system say."""
    rows: list[QRow]
    state: dict[tuple[int, str], str]  # (draw, episode id) -> accounting state
    lenient: list[QRow] = field(default_factory=list)
    used: list[str] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    n_superseded_episodes: int = 0


def usable(rec: dict[str, Any], frozen: dict[str, Any], releases: set[str], release: str) -> str | None:
    """Why a receipt is not evidence, or None. A complete receipt whose every task is a declared coverage gap has no
    trial to pass and is evidence for those gaps."""
    for k in ("system_config_sha256", "model_manifest_sha256"):
        if rec.get(k) != frozen[k]:
            return f"not the frozen {k}"
    if release not in releases:
        return f"release {release} is not frozen"
    if not rec.get("complete"):
        return "incomplete"
    gaps_only = bool(rec.get("classes")) and set(rec["classes"]) <= set(GAP_CLASSES)
    if not gaps_only and (not rec.get("passed") or rec.get("n_trial_exceptions")):
        return "not_passed"
    return None


def collect(root: Path, run: str, system: str, frozen: dict[str, Any], releases: set[str], cache: dict,
            lenient: Any = None) -> Evidence:
    """Rows and accounting from every usable receipt of one system. Two receipts may both hold an episode (a repeated
    packaging of the same ledger): the newest one counts, once."""
    ev = Evidence([], {})
    d = root / "runs" / run / "harbor" / system
    dirs = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True) if d.is_dir() else []
    for rd in dirs:
        rp = rd / "receipt.json"
        if not rp.exists():
            ev.excluded.append({"receipt": rd.name, "reason": "no receipt.json"})
            continue
        rec = json.loads(rp.read_text())
        release = json.loads((Path(rec["subset"]) / "subset.json").read_text())["release"]
        why = usable(rec, frozen, releases, release)
        if why:
            ev.excluded.append({"receipt": rd.name, "reason": why})
            continue
        draw = int(rec.get("draw", 0))
        cls = json.loads((rd / "classification.json").read_text())
        new = {c["episode_id"] for c in cls.values() if (draw, c["episode_id"]) not in ev.state}
        ev.n_superseded_episodes += len(cls) - len(new)
        if not new:
            ev.excluded.append({"receipt": rd.name, "reason": "superseded by newer receipts"})
            continue
        lrows: list[QRow] = []
        rows = (rows_from_receipt(rd, root, cache, lenient=lenient, lenient_out=lrows)[0]
                if any(c["class"] == "packaged" for c in cls.values()) else [])
        scored = {r.episode_id for r in rows}
        for c in cls.values():
            e = c["episode_id"]
            if e in new:
                ev.state[(draw, e)] = (c["class"] if c["class"] != "packaged" else "scored" if e in scored
                                       else "trial_failed")
        ev.rows += [r for r in rows if r.episode_id in new]
        ev.lenient += [r for r in lrows if r.episode_id in new]
        ev.used.append(rd.name)
    ev.used.sort()
    ev.excluded.sort(key=lambda x: x["receipt"])
    return ev


def coverage(table: Table, system: str, reg: dict[str, Any], cfg: dict[str, Any],
             state: dict[tuple[int, str], str]) -> dict[str, Any]:
    """Per task set: the scope, or the state counts per draw. ``closed``: no expected episode is open."""
    out: dict[str, Any] = {"task_sets": {}, "closed": True, "status": ""}
    seen: Counter = Counter()
    for ts in sorted(table.ids):
        sc = scope_of(table, ts, system, reg, cfg)
        if sc != "expected":
            out["task_sets"][ts] = {"scope": sc}
            continue
        per: dict[str, Any] = {}
        for draw, ids in ((0, table.ids[ts]), (1, table.multi.get(ts, set())), (2, table.multi.get(ts, set()))):
            c = Counter(state.get((draw, e), "absent") for e in ids)
            seen += c
            per[str(draw)] = {"expected": len(ids), **dict(sorted(c.items()))}
            out["closed"] &= set(c) <= set(CLOSED)
        out["task_sets"][ts] = {"scope": sc, "draws": per}
    scopes = {v["scope"] for v in out["task_sets"].values()}
    if "expected" not in scopes:
        out["status"] = sorted(scopes)[0] if scopes else "empty"
    elif not seen:
        out["status"] = "empty"  # the cohort has no episode left after the exposure filter
    elif not out["closed"]:
        out["status"] = "missing" if set(seen) == {"absent"} else "incomplete"
    else:
        out["status"] = "complete" if seen["scored"] else "unsupported"
    return out


# ------------------------------------------------------------------------------------------------ numbers of a table
def recall_block(rows: Sequence[QRow], classes: Sequence[str] = D3, b: int = BOOT_B, seed: int = BOOT_SEED
                 ) -> dict[str, Any]:
    """Balanced accuracy and recall per class with percentile intervals from resampling whole gold clusters. A draw
    without any query of a class leaves that class out of its mean, as ``metrics.balanced_accuracy`` does."""
    keys = {k: i for i, k in enumerate(sorted({r.cluster for r in rows}))}
    n, k = np.zeros((len(keys), len(classes))), np.zeros((len(keys), len(classes)))
    clusters: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        j = classes.index(r.gold)
        n[keys[r.cluster], j] += 1
        k[keys[r.cluster], j] += counted_label(r) == r.gold
        clusters[r.gold].add(r.cluster)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = k.sum(0) / n.sum(0)
        rng = np.random.default_rng(seed)
        draws = np.empty((b, len(classes)))
        for i in range(b):
            idx = rng.integers(0, len(keys), len(keys))
            draws[i] = k[idx].sum(0) / n[idx].sum(0)
    have = ~np.isnan(rec)

    def ci(v: np.ndarray) -> list[float | None]:
        v = v[np.isfinite(v)]
        return [_r(float(x)) for x in np.quantile(v, [0.025, 0.975])] if v.size else [None, None]
    ba = np.array([np.mean(x[~np.isnan(x)]) if (~np.isnan(x)).any() else np.nan for x in draws])
    return {"n": len(rows), "n_clusters": len(keys), "balanced_accuracy": _r(float(rec[have].mean())),
            "balanced_accuracy_ci95": ci(ba),
            "recall": {c: {"recall": _r(float(rec[j])) if have[j] else None, "ci95": ci(draws[:, j]),
                           "n": int(n[:, j].sum()), "n_clusters": len(clusters[c])} for j, c in enumerate(classes)}}


def headline_status(family: str, source_key: str, block: dict[str, Any], exposed: bool,
                    elig: dict[str, Any] | None) -> tuple[str, str | None]:
    """DR-053 count criterion on train/dev labels, and the registry's 30-cluster minimum on the scored cohort itself
    for every class (the rule the direction readout already applies)."""
    from .primary import MIN_CLUSTERS

    if exposed:
        return "descriptive", "development-exposed stratum"
    e = ((elig or {}).get("cells") or {}).get(source_key)
    if e is None:
        return "not_assessed", "no headline-eligibility record for the cell"
    if not e.get("headline_eligible"):
        return "descriptive", e.get("reason") or "a class has K_eff < 30 in train/dev labels (DR-053)"
    low = min(v["n_clusters"] for v in block["recall"].values())
    if low < MIN_CLUSTERS:
        return "descriptive", f"cohort: {low} < {MIN_CLUSTERS} clusters in a class"
    return "headline", None


def by_source(rows: Sequence[QRow], exposed: bool, elig: dict[str, Any] | None) -> dict[str, Any]:
    """One block per (view, variant, source) of a direction3 family (P06: the contrast only)."""
    from ..scoring import metrics as M

    groups: dict[tuple, list[QRow]] = defaultdict(list)
    for r in rows:
        if r.kind != "direction3" or not r.eligible or r.gold not in D3 or r.qstatus == "protocol_only":
            continue
        if r.family in DR.CONTRAST_ONLY and r.strata.get("component") != DR.CONTRAST_ONLY[r.family]:
            continue
        groups[(r.view, variant_of(r), DR.cell_key(r.family, r.sources))].append(r)
    out = {}
    for (view, variant, src), rs in sorted(groups.items()):
        b = recall_block(rs)
        st, why = headline_status(rs[0].family, src, b, exposed, elig)
        bal = (((elig or {}).get("cells") or {}).get(src) or {}).get("class_balance") or {}
        out["|".join([view, variant, src])] = {
            "status": st, "status_reason": why, "class_balanced": bal.get("balanced"), **b, **tie_summary(list(rs)),
            "predicted_class_distribution": M.class_distribution([shown_label(r) for r in rs]),
            "gold_class_distribution": M.class_distribution([r.gold for r in rs])}
    return out


def draw_stability(rows: Sequence[QRow], multi: set[str]) -> dict[str, Any]:
    """Draws 0-2 on the episodes that have all three: the mean per draw, and how often the answered class agrees."""
    groups: dict[tuple, dict[int, dict[tuple, QRow]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.episode_id in multi and r.eligible and r.qstatus != "protocol_only":
            groups[(r.view, variant_of(r))][r.draw][(r.episode_id, r.query_id)] = r
    out = {}
    for (view, variant), by in sorted(groups.items()):
        keys = sorted(set.intersection(*(set(by.get(d, {})) for d in (0, 1, 2))))
        if not keys:
            continue
        cls = [k for k in keys if by[0][k].classes and by[0][k].gold is not None]
        agree = [len({shown_label(by[d][k]) for d in (0, 1, 2)}) == 1 for k in cls]
        out[_view_label(view, variant)] = {
            "n_queries": len(keys), "mean_correct_by_draw":
                {str(d): _r(math.fsum(float(by[d][k].correct or 0.0) for k in keys) / len(keys)) for d in (0, 1, 2)},
            "n_class_queries": len(cls), "same_answer_all_draws": _r(sum(agree) / len(cls)) if cls else None}
    return out


def table_result(table: Table, system: str, reg: dict[str, Any], cfg: dict[str, Any], ev: Evidence,
                 elig: tuple[dict[str, Any] | None, str | None]) -> dict[str, Any]:
    cov = coverage(table, system, reg, cfg, ev.state)
    out: dict[str, Any] = {"coverage": cov}
    ids: set[str] = set()
    multi: set[str] = set()
    for ts, x in cov["task_sets"].items():
        if x["scope"] == "expected":
            ids |= table.ids[ts]
            multi |= table.multi.get(ts, set())
    mine = [r for r in ev.rows if r.episode_id in ids]
    r0 = [r for r in mine if r.draw == 0]
    if not r0:
        return out
    fams = {r.family for r in r0}
    if fams != {table.family}:
        raise ReportRefusal(f"{table.id}: rows of families {sorted(fams)}")
    out["cells"] = cells_of(r0)
    if table.family in D3_FAMILIES:
        out["by_source"] = by_source(r0, table.exposed, elig[0])
        dr = DR.by_cell(r0, *elig)
        if table.exposed:
            for c in dr["cells"].values():
                if c["status"] == "headline":
                    c.update(status="descriptive", status_reason="development-exposed stratum")
        out["direction_given_change"] = dr
    if multi:
        out["draws"] = draw_stability(mine, multi)
    l0 = [r for r in ev.lenient if r.episode_id in ids and r.draw == 0]
    if l0:
        out["lenient_parse"] = cells_of(l0)
    return out


def baseline_tables(table: Table, names: Sequence[str], load: Callable[[str, str, str], list[QRow]],
                    elig: dict[str, Any] | None) -> dict[str, Any]:
    """The non-LLM baselines on exactly the episodes of one table; a baseline that misses one stops the report."""
    ids = set().union(*(x for ts, x in table.ids.items() if ts != METADATA_TASK_SET))
    out: dict[str, Any] = {}
    for b in names:
        rows = [r for r in load(table.family, str(table.profile), b) if r.episode_id in ids]
        have = {r.episode_id for r in rows}
        if have != ids:
            raise ReportRefusal(f"{table.id}: baseline {b} covers {len(have)} of {len(ids)} episodes")
        ent: dict[str, Any] = {"cells": cells_of(rows)}
        if table.family in D3_FAMILIES:
            ent["by_source"] = by_source(rows, table.exposed, elig)
        out[b] = ent
    return out


def composition(table: Table, metas: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Episodes per source and cell line, from the release index (measured families only). The exposure filter removes
    whole contexts, so what a split tests is not visible from its name (DR-054 §5)."""
    c: Counter = Counter()
    for ts, ids in table.ids.items():
        if ts == METADATA_TASK_SET:
            continue  # the same units as the profile view
        for e in ids:
            m = metas[e]
            src, ctx = m.get("source_id") or m.get("source_scored"), m.get("context_key") or m.get("context_scored")
            if src and ctx:
                line = next((x.split("=", 1)[1] for x in str(ctx).split("|") if x.startswith("cell_line=")), "?")
                c[f"{src} {line}"] += 1
    return dict(sorted(c.items()))


def option_count_rule(ids: Iterable[str], eps: dict[str, dict], golds: dict[str, dict]) -> dict[str, Any]:
    """What M02 q01 gives away through its number of options (audit A2): every 2-arm panel has the answer "not
    identifiable" and every 4-arm panel has an arm. ``rule``: accuracy of "two arms: not identifiable, else the first
    arm"; ``rule_random_arm``: the same with a random arm (expected); ``uniform``: a random option (expected)."""
    rule, rand, uni = [], [], []
    for e in sorted(ids):
        q = next(x for x in eps[e]["queries"] if x["prediction_kind"] == "class_choice")
        g = next(x for x in golds[e]["queries"] if x["query_id"] == q["query_id"])
        if not g["eligible"]:
            continue
        acc = {g["categorical_label"], *(g.get("accepted_alternatives") or [])}
        opts = list(q.get("candidates") or q["classes"])
        arms = [x for x in opts if x.startswith("arm")]
        rest = [x for x in opts if x not in arms]
        rule.append(float((rest[0] if len(arms) == 2 else arms[0]) in acc))
        rand.append(float(rest[0] in acc) if len(arms) == 2 else len(acc & set(arms)) / len(arms))
        uni.append(len(acc & set(opts)) / len(opts))
    n = len(rule)
    return {"n": n, **{k: _r(sum(v) / n) if n else None for k, v in (("rule", rule), ("rule_random_arm", rand),
                                                                  ("uniform", uni))}}


def notes_of(table: Table, comp: dict[str, int]) -> list[str]:
    """Standing limits a reader of one table needs (AUDIT-2026-12-09 A2-A4, spec G07)."""
    out = []
    if table.family == "M02":
        out.append("The number of options gives part of the first question away: read its accuracy against the "
                   "option-count rule, not against a uniform guess (audit A2).")
    if table.profile in ("G08i", "G08e"):
        out.append("The effects of nearly all held-out doses are public training support under another split. Systems "
                   "that can read the whole release are not tested out of distribution here (audit A3).")
    if table.profile == "G03" and any(k.startswith("D06 ") for k in comp):
        out.append("For drugs, this split holds out single compounds, not mechanism groups (audit A4).")
    if table.profile == "G07":
        out.append("The held-out study also uses other cell lines, so study and context cannot be separated.")
    return out


# ------------------------------------------------------------------------------------------- registered comparisons
def _side(comp: dict[str, Any], plan: Plan, view: str | None) -> set[str]:
    """Primary-stage ids of the registered cohort under one view and variant, as the release index names them."""
    rec = plan.cohorts[f"{comp['family']}.{comp['profile']}"]
    if rec["exposure_stratum"]:
        raise ReportRefusal(f"{comp['id']}: the registered cohort is a development-exposed stratum")
    out = set()
    for x in rec["stages"]["primary"]["episode_ids"].values():
        for e in x:
            m = plan.metas[e]
            # families with a single input view do not name it in the index
            if (view is None or m.get("view") in (None, view)) and \
                    (not comp.get("variant") or m.get("variant") == comp["variant"]):
                out.add(e)
    return out


def _take(comp: dict[str, Any], side: str, want: set[str], rows: Sequence[QRow],
          state: dict[tuple[int, str], str] | None) -> tuple[list[QRow], dict[str, int]]:
    got = [r for r in rows if r.episode_id in want and r.draw == 0]
    have = {r.episode_id for r in got}
    gaps = Counter(state.get((0, e), "absent") if state is not None else "absent" for e in want - have)
    opened = {k: v for k, v in gaps.items() if k not in GAP_CLASSES}
    if opened:
        raise ReportRefusal(f"{comp['id']}: {side} side is incomplete ({len(have)} of {len(want)} episodes; "
                            f"{dict(sorted(opened.items()))})")
    bad = sum(str(r.strata.get("exposure") or "none").split(":", 1)[0] == "development_exposed" for r in got)
    if bad:
        raise ReportRefusal(f"{comp['id']}: {bad} development-exposed {side} rows (registry: excluded, T-L10)")
    return got, dict(sorted(gaps.items()))


def comparator_name(comp: dict[str, Any], frozen: dict[str, Any]) -> str:
    c = comp["comparator"]
    return frozen["comparators"][c]["best"] if c.startswith("B*_") else c


def comparison_rows(comp: dict[str, Any], plan: Plan, ev: Evidence,
                    baseline: Callable[[str, str, str], list[QRow]], frozen: dict[str, Any]
                    ) -> tuple[list[QRow], list[QRow], dict[str, Any]]:
    """(system rows, comparator rows, what was selected) of one registered comparison."""
    pv = comp.get("paired_views")
    if pv:
        full, abl = _side(comp, plan, pv["full"]), _side(comp, plan, pv["ablated"])
        a, ga = _take(comp, pv["full"], full, ev.rows, ev.state)
        b, gb = _take(comp, pv["ablated"], abl, ev.rows, ev.state)
        if (a or b) and (ga or gb):
            raise ReportRefusal(f"{comp['id']}: coverage gaps in a paired comparison ({ga} / {gb}); the pairs to drop "
                                "need a recorded decision")
        return a, b, {"n_episodes": {pv["full"]: len(full), pv["ablated"]: len(abl)}, "gaps": {**ga, **gb}}
    want = _side(comp, plan, comp.get("view"))
    a, ga = _take(comp, "system", want, ev.rows, ev.state)
    if not a:
        return [], [], {"n_episodes": len(want), "gaps": ga}
    name = comparator_name(comp, frozen)
    b, _ = _take(comp, f"comparator {name}", want, baseline(comp["family"], comp["profile"], name), None)
    return a, b, {"n_episodes": len(want), "gaps": ga, "comparator_baseline": name}


def run_primary(reg: dict[str, Any], plan: Plan, evidence: dict[str, Evidence],
                baseline: Callable[[str, str, str], list[QRow]], frozen: dict[str, Any]) -> dict[str, Any]:
    from .primary import run_comparison, run_family

    rows, info = {}, {}
    for comp in reg["comparisons"]:
        a, b, info[comp["id"]] = comparison_rows(comp, plan, evidence[comp["system"]], baseline, frozen)
        rows[comp["id"]] = (a, b)
    res = run_family(reg, rows)
    for comp in reg["comparisons"]:
        r = res["comparisons"][comp["id"]]
        r["selection"] = info[comp["id"]]
        # registry ``system_exposure: report``: what the system's training may have contained (T-L09)
        scored = [x for x in rows[comp["id"]][0] if x.eligible]
        r["checkpoint_exposure"] = exposure_summary(scored).get("checkpoint_exposure", {})
        if comp["metric"] == "pearson_gain_vs_mean_shift" and r["estimable"]:
            # the registered companion set: reported, never tested
            top = run_comparison({**comp, "scope": "gold_top50"}, *rows[comp["id"]], reg["test"])
            r["companion_gold_top50"] = {k: top[k] for k in ("estimate", "value_system", "value_comparator", "ci95")}
    return res


# --------------------------------------------------------------------------------------------------------- build
_G: dict[str, Any] = {}


def _one_system(system: str) -> tuple[str, dict[str, Any], Evidence | None]:
    g = _G
    ev = collect(g["root"], g["run"], system, g["freeze"]["systems"][system], set(g["freeze"]["releases"]), g["cache"],
                 lenient=g["lenient"] if g["classes"][system]["class"] in TEXT_CLASSES else None)
    tabs = {t.id: table_result(t, system, g["classes"][system], g["plan"].cfg, ev, g["elig"]) for t in g["tables"]}
    ent = {"receipts_used": ev.used, "receipts_excluded": ev.excluded,
           "n_superseded_episodes": ev.n_superseded_episodes, "tables": tabs}
    return system, ent, ev if system in g["primary_systems"] else None


def build(root: Path, run: str, baselines: Path | None = None, systems: Sequence[str] | None = None, jobs: int = 1,
          lenient: bool = False, plan: Plan | None = None, freeze: dict[str, Any] | None = None,
          classes: dict[str, dict[str, Any]] | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    from ..models.manifest import registry
    from ..runs.freeze import FREEZE_PATH, check
    from .exposure import default as exposure_default
    from .headline import load_artifact
    from .primary import load_registry

    if freeze is None:
        freeze = json.loads(FREEZE_PATH.read_text())
        probs = check(root, sorted(freeze["systems"]), sorted(freeze["releases"]))
        if probs:
            raise ReportRefusal("the final freeze does not hold: " + "; ".join(probs[:8]))
    classes = classes if classes is not None else registry()["systems"]
    plan = plan if plan is not None else load_plan(root)
    if not plan.metas:
        plan.metas = load_metas(root, freeze["releases"], plan.episode_ids())
    tables = tables_of(plan)
    todo = sorted(systems or freeze["systems"])
    reg, reg_sha = load_registry(expected_sha256=(freeze.get("configs") or {}).get("runs/core_primary_comparisons.yaml"))
    elig = load_artifact(root)
    need: dict[str, set[str]] = defaultdict(set)
    for e, m in plan.metas.items():
        need[m["release"]].add(e)
    cache: dict = {}
    for rel, ids in sorted(need.items()):
        cache[rel] = release_index(root, rel, only=ids)
        cache[(rel, "views")] = {e: v for e, v in release_views(root, rel).items() if e in ids}
    log(f"[final-report] {len(tables)} tables, {len(plan.metas)} episodes, {len(todo)} systems")
    lidx = None
    if lenient:
        from .lenient_parse import LedgerIndex

        lidx = LedgerIndex(root)
    _G.update(root=root, run=run, freeze=freeze, classes=classes, plan=plan, tables=tables, elig=elig, cache=cache,
              lenient=lidx, primary_systems={c["system"] for c in reg["comparisons"]})
    evidence: dict[str, Evidence] = {}
    ents: dict[str, Any] = {}
    if jobs > 1 and len(todo) > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(jobs, len(todo))) as pool:
            done: Iterable = pool.imap_unordered(_one_system, todo)
            done = list(done)
    else:
        done = [_one_system(s) for s in todo]
    for s, ent, ev in done:
        ents[s] = ent
        if ev is not None:
            evidence[s] = ev
    out: dict[str, Any] = {
        "version": VERSION, "run": run, "plan_config": plan.cfg["plan_name"], "registry_sha256": reg_sha,
        "eligibility_sha256": elig[1], "exposure_config_sha256": exposure_default().sha256,
        "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "unit": "gold cluster_id"},
        "systems": {s: {k: v for k, v in ents[s].items() if k != "tables"} for s in sorted(ents)},
        "tables": {t.id: {"stage": t.stage, "cohort": t.cohort, "family": t.family, "profile": t.profile,
                          "n_units": t.n_units, "n_episodes": {ts: len(x) for ts, x in sorted(t.ids.items())},
                          "development_exposed_stratum": t.exposed, "composition": composition(t, plan.metas),
                          "notes": notes_of(t, composition(t, plan.metas)),
                          "systems": {s: ents[s]["tables"][t.id] for s in sorted(ents)}} for t in tables}}
    for t in tables:
        if t.family == "M02" and t.all_ids():
            rel = plan.metas[min(t.all_ids())]["release"]
            out["tables"][t.id]["option_count_rule"] = option_count_rule(t.all_ids(), *cache[rel])
    op = [f"{t}|{s}" for t, x in out["tables"].items() for s, v in x["systems"].items() if not v["coverage"]["closed"]]
    out["ledger"] = {"closed": not op, "n_open_cells": len(op), "open_cells": op}
    if baselines is not None:
        from ..baselines.episodes import load_rows

        bd = Path(baselines)
        out["primary"] = primary_section(root, run, bd, reg, plan, evidence)
        names = json.loads((bd / "summary.json").read_text())["baselines"]
        for t in tables:
            if t.all_ids() and (bd / "rows" / t.family / str(t.profile)).is_dir():
                out["tables"][t.id]["baselines"] = baseline_tables(
                    t, names, lambda f, p, b: load_rows(bd, f, p, b), elig[0])
    else:
        out["primary"] = {"status": "not_run", "reason": "no --baselines directory given"}
    return out


def primary_section(root: Path, run: str, baselines: Path, reg: dict[str, Any], plan: Plan,
                    evidence: dict[str, Evidence]) -> dict[str, Any]:
    from ..baselines.episodes import load_rows
    from ..runs.final import check_comparators

    rep = json.loads((baselines / "summary.json").read_text())
    if rep.get("partition") != "test":
        raise ReportRefusal(f"{baselines} holds {rep.get('partition')} baselines, not test")
    probs = check_comparators(root, run, rep)
    if probs:
        raise ReportRefusal("comparators differ from the frozen B*: " + "; ".join(probs))
    frozen = json.loads((root / "runs" / run / "primary" / "comparators.json").read_text())
    missing = sorted({c["system"] for c in reg["comparisons"]} - set(evidence))
    if missing:
        raise ReportRefusal(f"registered systems not in this report: {missing}")
    return {"status": "run", "comparators": {c: {k: x.get(k) for k in ("best", "fit_manifest_sha256")}
                                             for c, x in sorted(frozen["comparators"].items())},
            **run_primary(reg, plan, evidence, lambda f, p, b: load_rows(baselines, f, p, b), frozen)}


# ------------------------------------------------------------------------------------------------------- markdown
def _num(v: Any, ci: Sequence[Any] | None = None) -> str:
    if v is None:
        return "—"
    lo, hi = ci or (None, None)
    return f"{v:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if lo is not None else "")


def _dist(d: dict[str, int] | None) -> str:
    return ", ".join(f"{k} {v}" for k, v in (d or {}).items()) or "—"


EXPOSURE_LABEL = {"exposure_confirmed": "confirmed", "exposure_possible": "possible",
                  "audited_no_known_overlap": "no known overlap", "prospective_after_freeze": "made after training",
                  "not_applicable": "train split only"}


def _exposed(d: dict[str, int] | None) -> str:
    """Training exposure of the rows behind a number (T-L09); counts only where the statuses differ."""
    if not d:
        return "—"
    if len(d) == 1:
        return EXPOSURE_LABEL.get(next(iter(d)), next(iter(d)))
    return ", ".join(f"{EXPOSURE_LABEL.get(k, k)} {v}" for k, v in d.items())


def _cell_lines(system: str, key: str, c: dict[str, Any]) -> list[str]:
    _, _, _, view, variant = split_cell_key(key)
    head = f"| {system} | {_view_label(view, variant)}"
    st = ", ".join(f"{k} {v}" for k, v in c["episode_status"].items())
    by = c.get("by_kind") or {}
    ex = _exposed(c.get("checkpoint_exposure"))
    out = []
    if not by or set(c["kinds"]) - {k.split(":", 1)[0] for k in by}:  # some question has no classes (P04, S01, ...)
        extra = f"Pearson all genes {_num(c['p04_mean_all.pearson'])}" if "p04_mean_all.pearson" in c else "—"
        out = [f"{head} | all | {c['n_episodes']} | {c['n_eligible']} | {st} | "
               f"{_num(c.get('mean_correct'), c.get('mean_correct_ci95'))} | {extra} | — | — | — | — | {ex} |"]
    return out + [f"{head} | {k} | {c['n_episodes']} | {b['n']} | {st} | {_num(b['accuracy'], b.get('accuracy_ci95'))} | "
            f"{_num(b.get('balanced_accuracy'))} | {_num(b.get('tie_share'))} | "
            f"{(b.get('answer_reading') or {}).get('reading', '—')} | {_dist(b['predicted_class_distribution'])} | "
            f"{_dist(b['gold_class_distribution'])} | {ex} |" for k, b in by.items()]


def markdown(rep: dict[str, Any]) -> str:
    L = [f"# G9 final report ({rep['run']})", "",
         "One table per cohort and split profile; nothing is averaged over tables. Draw 0. Failed answers count as "
         "wrong. `tied` is the share of valid answers whose highest probability is shared by two or more classes; "
         "they are scored as the first declared class (DR-049). Intervals are 95% cluster-bootstrap percentiles. "
         "`training exposure` says whether the system's training data held the measured sources behind the row: a split "
         "that is unseen for the baselines is not unseen for a system marked `confirmed` (T-L09).", ""]
    led = rep["ledger"]
    L += [f"Ledger: {'every expected cell is a result or a declared gap' if led['closed'] else str(led['n_open_cells']) + ' table x system cells are still open'}.", ""]
    L += _primary_md(rep["primary"])
    for tid, t in rep["tables"].items():
        n = " + ".join(str(x) for x in t["n_episodes"].values())
        L += ["", f"## {tid}", "", f"Family {t['family']}, profile {t['profile'] or 'none'}, {n} episodes"
              + (f", {t['n_units']} units" if t["n_units"] is not None else "")
              + (". **Development-exposed stratum: descriptive only.**" if t["development_exposed_stratum"] else "."),
              ""]
        if t["composition"]:
            L += [f"Episodes by source and cell line: {_dist(t['composition'])}.", ""]
        for x in t["notes"]:
            L += [f"Note: {x}", ""]
        if t.get("option_count_rule"):
            o = t["option_count_rule"]
            L += [f"Option-count rule on the first question ({o['n']} queries): {_num(o['rule'])} (first arm), "
                  f"{_num(o['rule_random_arm'])} expected (random arm); uniform guess {_num(o['uniform'])}.", ""]
        miss: dict[str, list[str]] = defaultdict(list)
        body, src, dr, stab = [], [], [], []
        bases = {f"baseline:{b}": v for b, v in (t.get("baselines") or {}).items()}
        for s, v in [*t["systems"].items(), *bases.items()]:
            if s not in bases and ("cells" not in v or v["coverage"]["status"] != "complete"):
                miss[v["coverage"]["status"]].append(s)
            for key, c in (v.get("cells") or {}).items():
                body += _cell_lines(s, key, c)
            for key, b in (v.get("by_source") or {}).items():
                view, variant, cell = key.split("|")
                rc = "; ".join(f"{k} {_num(x['recall'], x['ci95'])}" for k, x in b["recall"].items())
                src.append(f"| {s} | {_view_label(view, variant)} | {cell} | {b['status']} | {b['n']} | "
                           f"{b['n_clusters']} | {_num(b['balanced_accuracy'], b['balanced_accuracy_ci95'])} | {rc} | "
                           f"{_num(b['tie_share'])} |")
            for k, x in (v.get("draws") or {}).items():
                m = x["mean_correct_by_draw"]
                stab.append(f"| {s} | {k} | {x['n_queries']} | {_num(m['0'])} | {_num(m['1'])} | {_num(m['2'])} | "
                            f"{_num(x['same_answer_all_draws'])} |")
            for c in ((v.get("direction_given_change") or {}).get("cells") or {}).items():
                dr.append(c)
        for st, ss in sorted(miss.items()):
            L.append(f"- {st}: {', '.join(ss)}")
        if body:
            L += ["", "| system | view | question | episodes | queries | episode status | accuracy / mean correct | "
                      "bal. acc | tied | reading | predicted | gold | training exposure |", "|" + "---|" * 13, *body]
        if src:
            L += ["", "By source (P06: the contrast only):", "",
                  "| system | view | cell | status | queries | clusters | bal. acc | recall per class | tied |",
                  "|" + "---|" * 9, *src]
        if dr:
            L += DR.markdown({"cells": dict(dr)})
        if stab:
            L += ["", "Draws 0, 1 and 2 on the same episodes:", "",
                  "| system | view | queries | draw 0 | draw 1 | draw 2 | same answer in all |", "|" + "---|" * 7, *stab]
    return "\n".join(L) + "\n"


def _primary_md(p: dict[str, Any]) -> list[str]:
    if p.get("status") != "run":
        return ["## Registered comparisons", "", f"Not run: {p.get('reason')}."]
    L = ["## Registered comparisons (PC1-PC8; Holm over all eight)", "",
         "| id | claim | system | against | metric | queries / clusters | system | comparator | difference [95% CI] | "
         "p (Holm) | rejected | ties system / comparator | system's training exposure |", "|" + "---|" * 13]
    for k, r in p["comparisons"].items():
        cmp_ = r.get("selection", {}).get("comparator_baseline") or json.dumps(r.get("comparator"))
        if not r["estimable"]:
            L.append(f"| {k} | {r['claim']} | {r.get('system', '—')} | {cmp_} | {r.get('metric', '—')} | "
                     f"{r.get('n_queries', 0)} / {r.get('n_clusters', 0)} | — | — | not estimable: {r.get('reason')} | "
                     f"{r['p_holm']:.4f} | no | — | {_exposed(r.get('checkpoint_exposure'))} |")
            continue
        t = r.get("ties") or {}
        ties = " / ".join(_num((t.get(x) or {}).get("tie_share")) for x in ("system", "comparator")) if t else "—"
        L.append(f"| {k} | {r['claim']} | {r['system']} | {cmp_} | {r['metric']} | {r['n_queries']} / "
                 f"{r['n_clusters']} | {_num(r['value_system'])} | {_num(r['value_comparator'])} | "
                 f"{_num(r['estimate'], r['ci95'])} | {r['p_holm']:.4f} | {'yes' if r['reject'] else 'no'} | {ties} | "
                 f"{_exposed(r.get('checkpoint_exposure'))} |")
    return L


def main(argv: list[str] | None = None) -> int:
    import sys

    from ..paths import resolve_root

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baselines", help="`baselines episodes --partition test` directory (PC1-PC6 comparator rows)")
    ap.add_argument("--system", action="append", help="only these systems (a partial report: no registered comparisons)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--lenient-parse", action="store_true", help="add the DR-032 sensitivity cells for chat systems")
    a = ap.parse_args(argv)
    if a.system and a.baselines:
        ap.error("--baselines needs the full report: drop --system")
    try:
        rep = build(resolve_root(a.root), a.run, Path(a.baselines) if a.baselines else None, a.system, a.jobs,
                    a.lenient_parse)
    except ReportRefusal as e:
        print(f"[final-report] REFUSED: {e}", file=sys.stderr)
        return 3
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "final_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (od / "final_report.md").write_text(markdown(rep))
    print(f"[final-report] {len(rep['tables'])} tables, ledger closed: {rep['ledger']['closed']} -> {od}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
