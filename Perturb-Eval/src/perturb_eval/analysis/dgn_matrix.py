"""G7 diagnostic matrix (DR-040; spec §14.1): every DGN for every system, from the same QRows as the main tables.

    python -m perturb_eval.analysis.dgn_matrix --report pilot_report.json --root $PE --out-dir DIR [--draw 0]

``--report`` is an ``analysis.pilot_report`` output: only its USED receipts (passed, current config) are read.

* **Paired views** (DGN01, DGN02, DGN04, DGN05): the two views of one unit are matched on (pair_key or parent,
  query id, readout), the same key as ``primary.align(by_parent=True)``. Every table carries the pair count and the
  unpaired counts on each side. A unit present in one view and missing in the other is reported as
  ``incomplete_pairs`` (T-A05), never silently dropped. The estimate is metric(first view) − metric(second view)
  with a paired cluster bootstrap over gold clusters. The stability contrast (DGN04) also reports the label flip rate.
* **Paired systems** (DGN09): thinking vs non-thinking on the same checkpoint, matched on (episode, query).
* **Control views** (DGN06 ``corrupted``, DGN07 ``conflicting_metadata``): answer distributions only, never scored
  (DR-021). DGN06 also reports the share of units whose corrupted-view answer equals the ``evidence_only`` answer.
* **Strata** (DGN08 S01 depth/motif/distractors and S02 depth/pair role; DGN12 S03 identifiability, M02 panel
  identifiability, I02 ``insufficient_evidence`` use): accuracy per stratum with cluster-bootstrap intervals, plus
  appropriate abstention (an underdetermined item answered as such) and false abstention (an identifiable one
  answered as underdetermined).
* **DGN03**: ``analysis.dgn.dgn03`` on P03.
* DGN10 is ``not_applicable`` (no v0.1.0 system retrieves); DGN11 is ``planned`` (v0.2).

Everything here is exploratory (only PC7 and PC8 are primary, in ``analysis.primary``). Failures count as incorrect
in each view's own denominator. Deterministic for fixed inputs (T-A09).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .aggregate import (BOOT_B, BOOT_SEED, INPUT_VIEWS, QRow, cluster_bootstrap_ci, control_summary,
                        rows_from_receipt)
from .primary import metric_fn, paired_cluster_bootstrap

DISCRETE_KINDS = ("binary_de", "binary_direction", "direction3", "class_choice", "synthetic_choice")
VIEW_PAIRS: tuple[tuple[str, str, str, str, str], ...] = (
    # (dgn, family, first view, second view, metric): estimate = metric(first) - metric(second)
    ("DGN01", "P01", "baseline_profile", "metadata_only", "balanced_accuracy"),
    ("DGN01", "P02", "baseline_profile", "metadata_only", "balanced_accuracy"),
    ("DGN01", "P03", "baseline_profile", "metadata_only", "balanced_accuracy"),
    ("DGN02", "I02", "full", "evidence_only", "accuracy"),
    ("DGN04", "I02", "evidence_only", "background_removed", "accuracy"),
    ("DGN05", "I02", "evidence_only", "members_masked", "accuracy"),
    ("DGN05", "I02", "full", "name_only", "accuracy"),
)
INPUT_VIEW_FAMILIES = tuple(sorted({fam for dgn, fam, *_ in VIEW_PAIRS if dgn == "DGN01"}))
THINK_PAIRS = (("qwen3_8b_think", "qwen3_8b_nothink"), ("qwen3_1p7b_think", "qwen3_1p7b_nothink"))
STRATA = (("DGN08", "S01", ("depth", "motif", "n_distractors")), ("DGN08", "S02", ("depth", "motif", "pair_role")),
          ("DGN12", "S03", ("identifiability",)), ("DGN12", "M02", ("panel",)))
UNDERDETERMINED = {"not_identifiable", "not_identifiable_from_candidates", "insufficient_evidence"}


def _key(r: QRow) -> tuple:
    return (r.pair_key or r.parent, r.query_id, r.readout)


def _scored(rows: Iterable[QRow]) -> list[QRow]:
    return [r for r in rows if r.eligible and r.kind in DISCRETE_KINDS and r.qstatus != "protocol_only"]


def _dist(rows: Iterable[QRow]) -> dict[str, int]:
    return dict(sorted(Counter("<failed>" if r.label is None else r.label for r in rows).items()))


def pair_rows(a_rows: list[QRow], b_rows: list[QRow], key=_key) -> tuple[list[tuple[QRow, QRow]], dict[str, int]]:
    a = {key(r): r for r in a_rows}
    b = {key(r): r for r in b_rows}
    both = sorted(set(a) & set(b), key=str)
    pairs = sorted(((a[k], b[k]) for k in both), key=lambda p: (p[0].cluster, p[0].episode_id, p[0].query_id))
    return pairs, {"only_first": len(set(a) - set(b)), "only_second": len(set(b) - set(a))}


def contrast(pairs: list[tuple[QRow, QRow]], unpaired: dict[str, int], metric: str, b: int, seed: int
             ) -> dict[str, Any]:
    out: dict[str, Any] = {"n_pairs": len(pairs), "n_clusters": len({p[0].cluster for p in pairs}),
                           "unpaired": unpaired, "metric": metric,
                           "incomplete_pairs": bool(pairs) and any(unpaired.values())}
    if not pairs:
        # one view has no rows at all: not run in this plan, or declared unsupported for the system (e.g. profile
        # systems and metadata_only). Not estimable here; never an "incomplete pair" and never a zero.
        absent = [v for v, k in (("second", "only_first"), ("first", "only_second")) if unpaired.get(k)]
        out["status"] = f"view_absent:{absent[0]}" if len(absent) == 1 else "no_pairs"
        return out
    out.update(paired_cluster_bootstrap(pairs, metric_fn(metric), b, seed))
    out["flip_rate"] = round(sum((x.label != y.label) for x, y in pairs) / len(pairs), 6)
    out["predicted_first"] = _dist(x for x, _ in pairs)
    out["predicted_second"] = _dist(y for _, y in pairs)
    out["status"] = "estimated"
    return out


def strata_table(rows: list[QRow], field: str, b: int, seed: int) -> dict[str, Any]:
    by: dict[str, list[QRow]] = defaultdict(list)
    for r in rows:
        by[str(r.strata.get(field, "?"))].append(r)
    out = {}
    for v, rs in sorted(by.items()):
        corr = [float(r.correct or 0.0) for r in rs]
        lo, hi = cluster_bootstrap_ci(corr, [r.cluster for r in rs], b, seed)
        out[v] = {"n": len(rs), "accuracy": round(math.fsum(corr) / len(rs), 6),
                  "ci95": [None if lo is None else round(lo, 6), None if hi is None else round(hi, 6)],
                  "predicted": _dist(rs)}
    return out


def abstention(rows: list[QRow]) -> dict[str, Any]:
    under = [r for r in rows if r.gold in UNDERDETERMINED]
    ident = [r for r in rows if r.gold is not None and r.gold not in UNDERDETERMINED
             and any(c in UNDERDETERMINED for c in r.classes)]
    return {"n_underdetermined": len(under), "appropriate_abstention": (round(sum(r.label == r.gold for r in under)
                                                                             / len(under), 6) if under else None),
            "n_identifiable_with_abstain_option": len(ident),
            "false_abstention": (round(sum(r.label in UNDERDETERMINED for r in ident) / len(ident), 6)
                                 if ident else None)}


def system_dgn(rows: list[QRow], draw: int, b: int, seed: int) -> dict[str, Any]:
    from .dgn import dgn03

    rows = [r for r in rows if r.draw == draw]
    by_fv: dict[tuple[str, str], list[QRow]] = defaultdict(list)
    for r in rows:
        by_fv[(r.family, r.view)].append(r)
    for fam in INPUT_VIEW_FAMILIES:  # a mislabelled view would otherwise read as "view absent" (DR-056, audit C1)
        odd = sorted(v for (f, v) in by_fv if f == fam and v not in INPUT_VIEWS)
        if odd:
            raise ValueError(f"{fam} rows carry views {odd}; DGN01 knows only {list(INPUT_VIEWS)}")
    out: dict[str, Any] = {}
    for dgn, fam, v1, v2, metric in VIEW_PAIRS:
        a, c = _scored(by_fv.get((fam, v1), [])), _scored(by_fv.get((fam, v2), []))
        if not a and not c:
            continue
        pairs, un = pair_rows(a, c)
        out.setdefault(dgn, {})[f"{fam}:{v1}-{v2}"] = contrast(pairs, un, metric, b, seed)
    ev = {_key(r): r for r in _scored(by_fv.get(("I02", "evidence_only"), []))}
    cor = [r for r in by_fv.get(("I02", "corrupted"), []) if "control_label" in r.detail]
    if cor:
        same = [r.detail["control_label"] == ev[_key(r)].label for r in cor if _key(r) in ev]
        out["DGN06"] = {"I02:corrupted": {"n": len(cor), "answers": dict(sorted(Counter(
            str(r.detail["control_label"]) for r in cor).items())), "n_paired_with_evidence_only": len(same),
            "same_answer_as_evidence_only": round(sum(same) / len(same), 6) if same else None}}
    conf = by_fv.get(("I02", "conflicting_metadata"), [])
    cs = control_summary(conf) if conf else None
    if cs is not None:
        out["DGN07"] = {"I02:conflicting_metadata": cs}
    for dgn, fam, fields in STRATA:
        rs = _scored(r for (f, _), lst in by_fv.items() if f == fam for r in lst)
        if rs:
            ent = {fld: strata_table(rs, fld, b, seed) for fld in fields}
            if dgn == "DGN12":
                ent["abstention"] = abstention(rs)
            out.setdefault(dgn, {})[fam] = ent
    rates = {}
    for v in sorted(v for (f, v) in by_fv if f == "I02"):
        rs = _scored(by_fv[("I02", v)])
        if rs:
            rates[v] = round(sum(r.label == "insufficient_evidence" for r in rs) / len(rs), 6)
    if rates:
        out.setdefault("DGN12", {})["I02:insufficient_evidence_rate_by_view"] = rates
    p03 = [r for r in rows if r.family == "P03" and r.view == "baseline_profile"]
    if p03:
        out["DGN03"] = {"P03": dgn03(p03, b, seed)}
    return out


def build(report: dict[str, Any], root: Path, draw: int = 0, b: int = BOOT_B, seed: int = BOOT_SEED
          ) -> dict[str, Any]:
    cache: dict = {}
    rows_by_sys: dict[str, list[QRow]] = {}
    for s, e in sorted((report.get("systems") or {}).items()):
        rs: list[QRow] = []
        for rd in e.get("receipts_used") or []:
            rs += rows_from_receipt(Path(rd), root, cache)[0]
        if rs:
            rows_by_sys[s] = rs
    out: dict[str, Any] = {"version": "pe-dgn-matrix-1", "draw": draw, "runs": report.get("runs"),
                           "bootstrap": {"B": b, "seed": seed}, "systems": {},
                           "not_applicable": {"DGN10": "no v0.1.0 system retrieves; evidence packets are fixed"},
                           "planned": {"DGN11": "paraphrase: a second frozen wording is a protocol change (DR-034)"}}
    for s, rs in rows_by_sys.items():
        out["systems"][s] = system_dgn(rs, draw, b, seed)
    for th, nt in THINK_PAIRS:
        if th in rows_by_sys and nt in rows_by_sys:
            a = _scored(r for r in rows_by_sys[th] if r.draw == draw)
            c = _scored(r for r in rows_by_sys[nt] if r.draw == draw)
            pairs, un = pair_rows(a, c, key=lambda r: (r.episode_id, r.query_id))
            fam = defaultdict(list)
            for p in pairs:
                fam[p[0].family].append(p)
            out.setdefault("DGN09", {})[f"{th}-{nt}"] = {
                "all": contrast(pairs, un, "accuracy", b, seed),
                "by_family": {f: contrast(ps, {}, "accuracy", b, seed) for f, ps in sorted(fam.items())}}
    return out


def to_markdown(mx: dict[str, Any]) -> str:
    L = [f"# DGN matrix (draw {mx['draw']}; exploratory; DR-040)", "",
         "| system | DGN | contrast | pairs (clusters) | unpaired | estimate [95% CI] | flip rate | first view predicted | "
         "second view predicted |", "|" + "---|" * 9]
    for s, d in mx["systems"].items():
        for dgn in sorted(k for k in d if k in ("DGN01", "DGN02", "DGN04", "DGN05")):
            for name, c in d[dgn].items():
                est = c["status"].replace("_", " ") if c.get("status", "").startswith("view_absent") else (
                    "—" if c.get("estimate") is None else f"{c['estimate']:+.3f} [{c['ci95'][0]:+.3f}, "
                                                          f"{c['ci95'][1]:+.3f}]")
                flag = " **incomplete**" if c.get("incomplete_pairs") else ""
                L.append(f"| {s} | {dgn} | {name} | {c['n_pairs']} ({c['n_clusters']}) | {json.dumps(c['unpaired'])}"
                         f"{flag} | {est} | {c.get('flip_rate', '—')} | {json.dumps(c.get('predicted_first', {}))} | "
                         f"{json.dumps(c.get('predicted_second', {}))} |")
    for k, v in (mx.get("DGN09") or {}).items():
        c = v["all"]
        est = "—" if c.get("estimate") is None else f"{c['estimate']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
        L.append(f"| {k} | DGN09 | think − nothink (accuracy) | {c['n_pairs']} ({c['n_clusters']}) | "
                 f"{json.dumps(c['unpaired'])} | {est} | {c.get('flip_rate', '—')} | "
                 f"{json.dumps(c.get('predicted_first', {}))} | {json.dumps(c.get('predicted_second', {}))} |")
    L += ["", "Strata, control views, DGN03 and abstention: see dgn_matrix.json.",
          f"DGN10: not_applicable ({mx['not_applicable']['DGN10']}). DGN11: planned ({mx['planned']['DGN11']})."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--draw", type=int, default=0)
    a = ap.parse_args(argv)
    mx = build(json.loads(Path(a.report).read_text()), Path(a.root), a.draw)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "dgn_matrix.json").write_text(json.dumps(mx, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n")
    (od / "dgn_matrix.md").write_text(to_markdown(mx))
    print(f"[dgn_matrix] {len(mx['systems'])} systems -> {od}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
