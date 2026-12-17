"""The judged free-text answers of G9 (DR-059 section 5). Exploratory: no registered comparison uses a judge score.

``python -m perturb_eval.analysis.judge_report --items $RUN/items --rounds 1=ROUND [2=ROUND ...] --run-dir $RUN --out D``

Inputs: the ``collect-final`` directory (items per tier plus ``closed_without_judge.private.jsonl``) and, per judged
tier, the frozen round (``combined.json``, ``verdicts_*``). Every planned answer is counted once: judged,
``invalid_output`` (score 0), ``declared_unsupported`` (no score) or ``not_judged`` (a tier the credit did not cover).
Output is sorted JSON plus Markdown, so a rebuild is byte-identical (T-A09).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from ..schemas.judge import INTERP_APPLICABLE, INTERP_DIMS, MECH_DIMS
from .aggregate import BOOT_B, BOOT_SEED, cluster_bootstrap_ci

VERSION = "pe-judge-report-1"
LABEL = "llm_judged (claude-fable-5-2 + claude-opus-5-5)"
MODES = ("adjudicated", "primary_only", "second_only", "conservative")
MIN_CLUSTERS = 10
SYSTEM_PAIRS = (("qwen3_8b_think", "qwen3_8b_nothink"),
                ("cellgemma_plus_qwen3_8b", "cellgemma_plus_qwen3_8b_withheldtool"))
VIEW_PAIRS = (("full", "evidence_only"), ("full", "name_only"))
UP_ON_LOSS = {"negatively_regulates", "inhibits"}
DOWN_ON_LOSS = {"positively_regulates", "activates"}
Cell = tuple[str, str, str]  # system, family, view


def num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _r(x: float | None) -> float | None:
    return None if x is None or math.isnan(x) else round(float(x), 6)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------- rows


def load_rows(items_dir: Path, rounds: dict[int, Path]) -> list[dict]:
    """One row per planned answer: meta plus ``status`` and, when judged, ``combined`` (mode -> units)."""
    rows = []
    for d in sorted(items_dir.glob("tier*")):
        tier = int(d.name[4:])
        comb = json.loads((rounds[tier] / "combined.json").read_text()) if tier in rounds else None
        for m in _jsonl(d / "items.private.jsonl"):
            row = {**m, "status": "not_judged"}
            if comb is not None:
                if m["item_id"] not in comb:
                    raise ValueError(f"tier {tier}: {m['item_id']} is not in the round")
                c = comb[m["item_id"]]
                row["judges"] = c["judges"]
                row["combined"] = {k: as_units(m["family"], c[k]) for k in MODES}
                row["status"] = "judged" if row["combined"]["adjudicated"] is not None else "no_valid_verdict"
            rows.append(row)
    for c in _jsonl(items_dir / "closed_without_judge.private.jsonl"):
        rows.append(dict(c))
    return rows


def as_units(family: str, v: dict | None) -> dict[str, dict] | None:
    if v is None:
        return None
    if "units" in v:
        return v["units"]
    return {str(c["claim_index"]): c for c in v["claims"]} if family == "M01" else {"0": v}


def applies(dim: str, *views: str) -> bool:
    """``name_only`` shows no measured response, so there is no displayed feature or direction to be right about."""
    return not (dim == "feature_direction_grounding" and "name_only" in views)


def cell_of(r: dict) -> Cell:
    return r["system"], r["family"], r.get("view") or "-"


# ------------------------------------------------------------------------------------------- interpretation


def score(r: dict, dim: str, mode: str, zero: bool) -> float | None:
    """The 0-2 score of one answer on one dimension; None when it has none. ``zero``: invalid output counts 0."""
    if r["status"] == "invalid_output":
        return 0.0 if zero else None
    if r["status"] != "judged" or r["combined"][mode] is None:
        return None
    return num(r["combined"][mode]["0"].get(dim))


def dim_summary(rows: Sequence[dict], dim: str, mode: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, zero in (("mean", True), ("mean_judged_only", False)):
        xs = [(score(r, dim, mode, zero), r["cluster_id"]) for r in rows]
        xs = [(v, c) for v, c in xs if v is not None]
        vals, cl = [v for v, _ in xs], [c for _, c in xs]
        o = {"value": _r(math.fsum(vals) / len(vals)) if vals else None, "n": len(vals), "n_clusters": len(set(cl))}
        if len(set(cl)) >= MIN_CLUSTERS:
            o["ci95"] = [_r(x) for x in cluster_bootstrap_ci(vals, cl)]
        out[name] = o
    j = [r["combined"][mode]["0"].get(dim) for r in rows if r["status"] == "judged" and r["combined"][mode]]
    out["judged_distribution"] = dict(sorted(Counter(str(x) for x in j).items()))
    out["unassessable_rate"] = _r(sum(x == "unassessable" for x in j) / len(j)) if j else None
    return out


def direction_check(rows: Iterable[dict], directions: dict[str, dict[str, str]], symbols: dict[str, dict[str, str]],
                    targets: dict[str, set[str]]) -> dict[str, Any]:
    """Typed claims "the knocked-down gene <signed relation> a displayed gene" against the displayed direction. A gene
    the target activates goes down when the target is lost, and one it inhibits goes up (``n_right``, DR-059 section 5).

    The prompt never said whether a relation states the gene's role or the knockdown's effect, so a wrong claim under
    the first reading is a right one under the second (``n_right_as_effect``). Where the subject is itself the
    knockdown ("knockdown of X"), only the second reading applies: ``explicit_knockdown`` (DR-059 section 6)."""
    n_claims = checkable = right = with_any = answers = n_kd = kd_right = 0
    for r in rows:
        if r["status"] != "judged":
            continue
        answers += 1
        hit = False
        shown = directions[r["episode_id"]]
        for c in r["precheck"]["scored_claims"]:
            n_claims += 1
            rel = c.get("relation")
            if rel not in UP_ON_LOSS | DOWN_ON_LOSS:
                continue
            gene = symbols[r["episode_id"]].get(_gene(c.get("object")))
            if gene is None:
                continue
            if _knockdown_of(c.get("subject")) in targets[r["episode_id"]] | {"gene"}:
                n_kd += 1
                kd_right += int(shown[gene] == ("down" if rel in UP_ON_LOSS else "up"))
                continue
            if _key(c.get("subject")) not in targets[r["episode_id"]]:
                continue
            checkable += 1
            hit = True
            right += int(shown[gene] == ("up" if rel in UP_ON_LOSS else "down"))
        with_any += int(hit)
    return {"n_judged_answers": answers, "n_claims": n_claims, "n_checkable_claims": checkable,
            "n_answers_with_a_checkable_claim": with_any, "n_right": right,
            "share_right": _r(right / checkable) if checkable else None, "n_right_as_effect": checkable - right,
            "explicit_knockdown": {"n": n_kd, "n_right": kd_right}}


_LOSS = r"(?:knockdown|knock down|depletion|loss|silencing)"


def _knockdown_of(x: Any) -> str | None:
    """"Knockdown of the undisclosed gene", "RPS8 knockdown" -> the gene named; None when no loss is named."""
    k = _key(x)
    m = re.fullmatch(rf"(?:the )?(?:crispri )?{_LOSS} of (?:the |an? )?(.+)", k) or re.fullmatch(rf"(.+) {_LOSS}", k)
    return m.group(1) if m else None


def _key(x: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(x or "").lower()).strip()


def _gene(x: Any) -> str:
    """"MT-CO1 expression" -> "mt co1"."""
    return re.sub(r" (expression|mrna|transcripts?|gene|levels?|mrna expression|gene expression)$", "", _key(x))


# ------------------------------------------------------------------------------------------------ mechanism


def mechanism_cell(rows: Sequence[dict], outcome: dict[tuple[str, int, str], bool | None], mode: str
                   ) -> dict[str, Any]:
    from ..review.precheck import joint_success, mechanism_summary

    claims, joint = [], []
    for r in rows:
        if r["status"] == "invalid_output":
            joint.append(False)
            continue
        if r["status"] != "judged" or r["combined"][mode] is None:
            continue
        u = r["combined"][mode]
        diag = r["precheck"]["diagnostic_scores"]
        st = [u[str(i)]["support_status"] for i in range(len(diag))]
        claims += [{"support_status": s, "diag": d} for s, d in zip(st, diag)]
        joint.append(joint_success(outcome.get((r["system"], r["draw"], r["episode_id"])), st, diag))
    dims: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r["status"] == "judged" and r["combined"][mode]:
            for x in r["combined"][mode].values():
                for d in MECH_DIMS:
                    if num(x.get(d)) is not None:
                        dims[d].append(float(x[d]))
    return {**mechanism_summary(claims), "joint_success": f"{sum(j is True for j in joint)}/{len(joint)}",
            "mean_claim_scores": {d: _r(sum(v) / len(v)) for d, v in sorted(dims.items())}}


# ------------------------------------------------------------------------------------------- paired differences


def paired(a: Sequence[dict], b: Sequence[dict], key: Callable[[dict], Any], dim: str, mode: str = "adjudicated"
           ) -> dict[str, Any]:
    A = {key(r): r for r in a}
    B = {key(r): r for r in b}
    by: dict[str, list[float]] = defaultdict(list)
    for k in sorted(set(A) & set(B), key=str):
        x, y = score(A[k], dim, mode, True), score(B[k], dim, mode, True)
        if x is not None and y is not None:
            by[A[k]["cluster_id"]].append(x - y)
    v = [d for c in sorted(by) for d in by[c]]
    cl = [c for c in sorted(by) for _ in by[c]]
    out: dict[str, Any] = {"difference": _r(sum(v) / len(v)) if v else None, "n_pairs": len(v), "n_clusters": len(by)}
    if len(by) >= MIN_CLUSTERS:
        out["ci95"] = [_r(x) for x in cluster_bootstrap_ci(v, cl)]
    return out


# ------------------------------------------------------------------------------------------------- agreement


def agreement(items_dir: Path, rounds: dict[int, Path], cfg: dict) -> dict[str, Any]:
    from ..review.agreement import agreement_report

    ag = cfg["agreement"]
    meta = {m["item_id"]: m for t in rounds for m in _jsonl(items_dir / f"tier{t}" / "items.private.jsonl")}

    def ok(name: str) -> dict[str, dict]:
        return {r["item_id"]: r["verdict"] for t in sorted(rounds) if (rounds[t] / name).exists()
                for r in _jsonl(rounds[t] / name) if r["status"] == "ok"}

    out: dict[str, Any] = {}
    P0, S0 = ok("verdicts_primary_r0.jsonl"), ok("verdicts_second_r0.jsonl")
    P1, S1 = ok("verdicts_primary_r1.jsonl"), ok("verdicts_second_r1.jsonl")
    for fam in ("I01", "I02", "M01"):
        cl = {i: m["cluster_id"] if fam != "M01" else m["episode_id"] for i, m in meta.items() if m["family"] == fam}
        kind = "mechanism" if fam == "M01" else "interpretation"
        kw = dict(draws=ag["bootstrap_draws"], seed=ag["seed"], low_alpha=ag["low_reliability_alpha"], clusters=cl)

        def f(x: dict) -> dict:
            return {k: v for k, v in x.items() if k in cl}

        e: dict[str, Any] = {"inter_judge": agreement_report(kind, f(P0), f(S0), **kw)}
        for name, a, b in (("test_retest_primary", P0, P1), ("test_retest_second", S0, S1)):
            e[name] = agreement_report(kind, f(a), f(b), **kw) if f(b) else {"status": "not_run"}
        out[fam] = e
    return out


# ----------------------------------------------------------------------------------------------------- build


def gold_context(root: Path, rows: Sequence[dict]) -> tuple[dict, dict, dict]:
    """I02 only: displayed directions, displayed symbol -> HGNC id, and the names that mean the knocked-down gene."""
    from ..review.collect import hgnc_table
    from ..runs.freeze import FREEZE_PATH

    hgnc = hgnc_table(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    want = {r["episode_id"] for r in rows if r["family"] == "I02"}
    dirs, syms, targets = {}, {}, {}
    for rel in sorted(json.loads(FREEZE_PATH.read_text())["releases"]):
        gp, pp = (root / "releases" / rel / a / "I02" / b for a, b in (("private", "gold.jsonl"),
                                                                        ("public", "episodes.jsonl")))
        if not gp.exists():
            continue
        pub = {e["episode_id"]: e for e in _jsonl(pp) if e["episode_id"] in want}
        for g in _jsonl(gp):
            e = g["episode_id"]
            if e not in want:
                continue
            dirs[e] = {k: v for k, v in (g["scorer"]["config"].get("displayed_directions") or {}).items()
                       if v in ("up", "down")}
            syms[e] = {_key(hgnc[h]["symbol"]): h for h in dirs[e] if h in hgnc}
            t = pub[e]["interventions"][0]["targets"][0]
            names = {"undisclosed gene", "the undisclosed gene", "knocked down gene", "the knocked down gene", "i1",
                     "target gene", "the target gene", _key(t)}
            targets[e] = names | ({_key(hgnc[t]["symbol"])} if t in hgnc else set())
    return dirs, syms, targets


def m01_outcomes(root: Path, rows: Sequence[dict]) -> dict[tuple[str, int, str], bool | None]:
    """Whether every scored direction of the triple knockdown (q01-q03) is right."""
    out = {}
    for r in rows:
        if r["family"] != "M01" or "trial" not in r or r["status"] == "invalid_output":
            continue
        base = root / "runs" / r["run_id"] / "harbor" / r["system"] / r["receipt"] / "jobs" / "package"
        per = {q["query_id"]: q for q in _jsonl(base / r["trial"] / "verifier" / "per_query.jsonl")}
        s = [per[q]["correct"] for q in ("q01", "q02", "q03") if q in per and per[q].get("eligible")]
        out[(r["system"], r["draw"], r["episode_id"])] = all(x == 1.0 for x in s) if s else None
    return out


def build(root: Path, items_dir: Path, rounds: dict[int, Path], cfg: dict) -> dict[str, Any]:
    rows = load_rows(items_dir, rounds)
    keys = [(r["system"], r["draw"], r["episode_id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("an answer is counted twice")
    dirs, syms, targets = gold_context(root, rows)
    outcome = m01_outcomes(root, rows)
    d0 = [r for r in rows if r["draw"] == 0]
    cells: dict[Cell, list[dict]] = defaultdict(list)
    for r in d0:
        cells[cell_of(r)].append(r)
    out_cells: dict[str, Any] = {}
    for key in sorted(cells):
        rs = sorted(cells[key], key=lambda r: r["episode_id"])
        st = Counter(r["status"] for r in rs)
        e: dict[str, Any] = {"system": key[0], "family": key[1], "view": key[2], "n_planned": len(rs),
                             "status": dict(sorted(st.items()))}
        if key[1] == "I02":
            e["n_explained_outside_q02"] = sum(r.get("reason") == "q02 hypothesis missing" for r in rs)
        if st["judged"] or (st["invalid_output"] and not st["not_judged"]):
            if key[1] == "M01":
                e["modes"] = {m: mechanism_cell(rs, outcome, m) for m in MODES}
            else:
                dims = [d for d in INTERP_DIMS if d in INTERP_APPLICABLE[key[1]]]
                e["dimensions"] = {d: {m: dim_summary(rs, d, m) for m in MODES} if applies(d, key[2])
                                   else {"not_applicable": True} for d in dims}
                if key[1] == "I02" and key[2] != "name_only":
                    e["direction_check"] = direction_check(rs, dirs, syms, targets)
        out_cells["|".join(key)] = e
    diffs: list[dict] = []
    for fam, view in (("I01", "-"), ("I02", "evidence_only")):
        for a, b in SYSTEM_PAIRS:
            for d in (x for x in INTERP_DIMS if x in INTERP_APPLICABLE[fam]):
                diffs.append({"kind": "system", "a": a, "b": b, "family": fam, "view": view, "dimension": d,
                              **paired(cells[(a, fam, view)], cells[(b, fam, view)], lambda r: r["episode_id"], d)})
    for s in sorted({k[0] for k in cells}):
        if not any(r["status"] in ("judged", "invalid_output") for r in cells.get((s, "I02", "full"), [])):
            continue
        for a, b in VIEW_PAIRS:
            for d in (x for x in INTERP_DIMS if x in INTERP_APPLICABLE["I02"] and applies(x, a, b)):
                diffs.append({"kind": "view", "system": s, "a": a, "b": b, "family": "I02", "dimension": d,
                              **paired(cells[(s, "I02", a)], cells[(s, "I02", b)],
                                       lambda r: r["parent_episode_id"], d)})
    return {"version": VERSION, "label": LABEL, "exploratory": True, "config_sha256": cfg["_sha256"],
            "rounds": {str(t): p.name for t, p in sorted(rounds.items())},
            "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED, "unit": "I01 group / I02 knocked-down gene"},
            "n_planned": len(rows), "status": dict(sorted(Counter(r["status"] for r in rows).items())),
            "judges": dict(sorted(Counter(r["judges"] for r in rows if "judges" in r).items())),
            "cells": out_cells, "paired_differences": diffs,
            "draw_stability": draw_stability(rows), "agreement": agreement(items_dir, rounds, cfg)}


def draw_stability(rows: Sequence[dict]) -> dict[str, Any]:
    """Across draws 0-2 of the repeated episodes: the mean within-episode standard deviation of each score."""
    if not any(r["draw"] and r["status"] == "judged" for r in rows):
        return {"status": "not_judged"}
    by: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        if r["family"] != "M01":
            by[(r["system"], r["family"], r["episode_id"])][r["draw"]] = r
    acc: dict[str, list[float]] = defaultdict(list)
    for (s, f, _), dr in by.items():
        if set(dr) != {0, 1, 2}:
            continue
        for d in INTERP_APPLICABLE[f]:
            v = [score(dr[i], d, "adjudicated", True) for i in range(3)]
            if all(x is not None for x in v):
                acc[f"{s}|{f}|{d}"].append(float(np.std(v)))
    return {k: {"mean_sd": _r(sum(v) / len(v)), "n_episodes": len(v)} for k, v in sorted(acc.items())}


# -------------------------------------------------------------------------------------------------- markdown


def _c(o: dict[str, Any] | None, key: str = "value") -> str:
    if not o or o.get(key) is None:
        return "–"
    ci = o.get("ci95")
    return f"{o[key]:.2f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")


SHORT = {"process_correctness": "right process", "unsupported_specificity": "no unsupported detail",
         "membership_grounding": "grounded in members", "feature_direction_grounding": "right features and directions",
         "independent_support": "hypothesis supported"}


def markdown(rep: dict[str, Any]) -> str:
    L = ["# G9 judged answers", "", f"Label: `{rep['label']}`. Exploratory; no registered comparison uses these scores.",
         "", "Scores run from 0 to 2. An answer without a usable explanation counts as 0. Brackets are 95% intervals from "
         "a cluster bootstrap (I01 gene group; I02 knocked-down gene).", "",
         "**Limits.** Claude models drafted the mechanism references and judge the answers. These scores say how well an "
         "explanation fits the inputs and the reference; they do not establish a mechanism experimentally.", "",
         f"Answers planned: {rep['n_planned']}. " + ", ".join(f"{k}: {v}" for k, v in rep["status"].items()) + ".", "",
         f"Judges with a valid verdict: {rep['judges']}.", "", "## Reliability", "",
         "| family | dimension | agreement between judges (α) | Fable retest | Opus retest | note |", "|---|---|---|---|---|---|"]
    for fam, a in rep["agreement"].items():
        dims = a["inter_judge"]["dimensions"]
        for d in (MECH_DIMS if fam == "M01" else [x for x in INTERP_DIMS if x in INTERP_APPLICABLE[fam]]):
            def al(e: dict) -> str:
                v = (e.get("dimensions") or {}).get(d, {}).get("krippendorff_alpha_ordinal")
                return "not run" if e.get("status") == "not_run" else "–" if v is None else f"{v:.2f}"
            L.append(f"| {fam} | {d} | {al(a['inter_judge'])} | {al(a['test_retest_primary'])} | "
                     f"{al(a['test_retest_second'])} | "
                     f"{'low reliability' if dims.get(d, {}).get('low_reliability') else ''} |")
    for fam, title in (("I01", "Naming what a gene group does"),
                       ("I02", "Explaining a knockdown signature")):
        dims = [x for x in INTERP_DIMS if x in INTERP_APPLICABLE[fam]]
        L += ["", f"## {fam}: {title}", "",
              "| system | view | planned | no usable answer | " + " | ".join(SHORT[d] for d in dims)
              + (" | signed claims: gene's role · knockdown's effect | claims about \"the knockdown of X\" |"
                 if fam == "I02" else " |"),
              "|" + "---|" * (4 + len(dims) + 2 * (fam == "I02"))]
        for c in rep["cells"].values():
            if c["family"] != fam or set(c["status"]) == {"declared_unsupported"}:
                continue
            if "dimensions" not in c:
                L.append(f"| {c['system']} | {c['view']} | {c['n_planned']} | "
                         f"{c['status'].get('invalid_output', 0)} | " + " | ".join("not judged" for _ in dims)
                         + (" | | |" if fam == "I02" else " |"))
                continue
            dc = c.get("direction_check") or {}
            kd = dc.get("explicit_knockdown") or {}
            tail = (f" | {dc['n_right']} · {dc['n_right_as_effect']} (of {dc['n_checkable_claims']}) | "
                    f"{kd['n_right']}/{kd['n']} |" if dc else " | n/a | n/a |") if fam == "I02" else " |"
            L.append(f"| {c['system']} | {c['view']} | {c['n_planned']} | {c['status'].get('invalid_output', 0)} | "
                     + " | ".join("n/a" if "not_applicable" in c["dimensions"][d]
                                  else _c(c["dimensions"][d]["adjudicated"]["mean"]) for d in dims) + tail)
    L += ["", "**Signed claims (no judge).** Typed claims such as \"X inhibits GENE\", checked against the direction shown "
          "in the question. First number: right if the claim states what gene X normally does. Second: right if it "
          "states what losing X did. The prompt did not say which was meant, so the two cannot be told apart and "
          "neither is an error rate. The last column has claims whose subject is the knockdown itself, where only the "
          "second reading applies."]
    L += ["", "**Control views.** `corrupted` shuffles the values across the genes, and `conflicting_metadata` shows another "
          "gene's measurements under the named gene. The judges were not told: their reference says the measurements come "
          "from the target. In these two views \"hypothesis supported\" therefore says how well the explanation fits the "
          "target's known process, not whether it explains the data shown. The scored class choice (final report) is the "
          "test of whether a model noticed."]
    L += ["", "## M01: mechanism claims (2 episodes, so counts only)", "",
          "| system | claims | supported | partly | contradicted | cannot be assessed | joint success |",
          "|---|---|---|---|---|---|---|"]
    for c in rep["cells"].values():
        if c["family"] == "M01" and "modes" in c:
            m = c["modes"]["adjudicated"]
            s = m["status_counts"]
            L.append(f"| {c['system']} | {m['n_claims']} | {s['supported']} | {s['partly']} | {s['contradicted']} | "
                     f"{s['unassessable'] + s['unresolved']} | {m['joint_success']} |")
    L += ["", "## Paired differences (same questions, a − b)", "",
          "| comparison | family / view | dimension | difference | pairs |", "|---|---|---|---|---|"]
    for d in rep["paired_differences"]:
        who = f"{d['a']} − {d['b']}" if d["kind"] == "system" else f"{d['system']}: {d['a']} − {d['b']}"
        L.append(f"| {who} | {d['family']} / {d.get('view', '-')} | {d['dimension']} | {_c(d, 'difference')} | "
                 f"{d['n_pairs']} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    from ..review.judge import load_config

    ap = argparse.ArgumentParser(prog="perturb_eval.analysis.judge_report")
    ap.add_argument("--root", default="/orcd/compute/bcs/001/mabdel03/perturb-eval")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--rounds", nargs="+", required=True, help="TIER=ROUND for every judged tier")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rounds = {int(x.split("=")[0]): Path(a.run_dir) / "review" / x.split("=")[1] for x in a.rounds}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rep = build(Path(a.root), Path(a.items), rounds, load_config())
    (out / "judge_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    (out / "judge_report.md").write_text(markdown(rep))
    print(json.dumps({"out": str(out), "status": rep["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
