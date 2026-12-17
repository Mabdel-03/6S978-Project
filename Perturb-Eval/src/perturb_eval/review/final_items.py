"""Judge items of the G9 final run (DR-059): I01, I02 (the q02 hypothesis) and M01 answers.

Differences from the dev collector (``collect.py``, used for the G7 dev round and left as it was run):

* **Receipts** are selected exactly as the final report selects them (``analysis.final_report.usable``, newest first,
  each (draw, episode) once), from the frozen system configs and releases.
* **Every planned request closes.** Each planned (system, draw, episode) of the judged families is one of: a judge
  item, ``invalid_output`` (a missing or contract-breaking explanation: score 0, never sent), ``declared_unsupported``
  or ``context_overflow`` (a coverage gap). Anything else raises.
* **The judge sees the whole explanation.** The answer text of the free_explanation query (the I01 summary, the I02
  q02 hypothesis, the M01 q13 text) goes in front of the rationale. The dev collector sent the rationale and the
  claims only, so the I02 hypothesis itself was never judged.
* **I01** is collected. Its contract verdict is the verifier's (``judge_eligible``).

Items are split into tiers (``TIERS``), judged in order as credit allows. The split looks at family, view and draw
only, never at an answer.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .canonicalize import canonicalize, scan_for_identity
from .collect import hgnc_table, i02_reference
from .judge import JudgeItem, build_params, make_item_id
from .precheck import diagnostic_scores, precheck
from .reference import render_interpretation_packet, render_mechanism_packet

FAMILIES = ("I01", "I02", "M01")
I02_TIER1_VIEWS = ("evidence_only", "full", "members_masked", "name_only")
TIERS = {1: "draw 0: M01, I01 and the four I02 views whose reference is well defined and that the analysis compares",
         2: "draw 0: the other three I02 views (background_removed and the two controls)",
         3: "draws 1 and 2 of the repeated episodes"}


def tier_of(family: str, view: str | None, draw: int) -> int:
    if draw:
        return 3
    return 1 if family != "I02" or view in I02_TIER1_VIEWS else 2


def free_text(submission: dict, episode: dict) -> str:
    """The answer text of the episode's free_explanation query ("" when absent or abstained)."""
    qids = {q["query_id"] for q in episode["queries"] if q["prediction_kind"] == "free_explanation"}
    return " ".join((a.get("label") or "").strip() for a in submission.get("answers") or []
                    if a["query_id"] in qids and not a.get("abstain")).strip()


def explanation(submission: dict, episode: dict, claims: list[dict]) -> dict:
    """What is canonicalized: the claims, and the answer text followed by the rationale, each named."""
    txt, rat = free_text(submission, episode), (submission.get("rationale") or "").strip()
    parts = [f"Answer: {txt}"] if txt else []
    parts += [f"Rationale: {rat}"] if rat else []
    return {"claims": claims, "rationale": " ".join(parts)}


def contract(submission: dict | None, episode: dict, per_query: dict[str, dict]) -> dict[str, Any]:
    """The deterministic precheck plus the family's own contract. ``send_to_judge`` False means score 0."""
    pc = precheck(submission, episode)
    if not pc.get("send_to_judge"):
        return pc
    fam = episode["task_family"]
    if fam == "I01":  # the verifier owns the I01 contract (word caps, missing summary or rationale)
        r = per_query.get("q01") or {}
        if not r.get("judge_eligible"):  # per_query.jsonl rows are flat (QueryResult.row)
            return {"status": "invalid_output", "reason": f"I01 contract: {r.get('status')}", "send_to_judge": False}
    if fam == "I02" and not free_text(submission or {}, episode):
        return {"status": "invalid_output", "reason": "q02 hypothesis missing", "send_to_judge": False}
    return pc


def i01_reference(g: dict) -> tuple[str, str]:
    q = g["queries"][0]
    gid = q["cluster_id"].split(":", 1)[1]
    return (f"Curated annotation of the gene group (published by the PerturbQA authors): {q['categorical_label']}.",
            f"i01-ref-{gid}")


def build_item(iid: str, ep: dict, g: dict, answer: dict, pc: dict, meta: dict, cfg: dict, hgnc: dict,
               refs: dict[str, Any]) -> JudgeItem | None:
    """None when the episode has no curated reference (M01 only)."""
    fam, eid = ep["task_family"], ep["episode_id"]
    canon = canonicalize(answer, terms=cfg["redaction_terms"], word_cap=int(cfg["answer_word_cap"]))
    if fam == "M01":
        from .battery import arm_gold_of

        ref = refs.get(ep["parent_episode_id"])
        if ref is None:
            return None
        pc = {**pc, "diagnostic_scores": diagnostic_scores(pc["scored_claims"], arm_gold_of(g))}
        return JudgeItem(item_id=iid, kind="mechanism", family=fam, packet_key=eid,
                         packet=render_mechanism_packet(ref, ep), answer=canon,
                         allowed_reference_ids=ref.allowed_reference_ids, allowed_arms=ref.allowed_arms,
                         meta={**meta, "precheck": pc, "reference_id": ref.reference_id})
    text, rid = i01_reference(g) if fam == "I01" else i02_reference(g, hgnc)
    return JudgeItem(item_id=iid, kind="interpretation", family=fam, packet_key=eid,
                     packet=render_interpretation_packet(fam, ep, text, rid), answer=canon,
                     meta={**meta, "precheck": pc, "reference_id": rid})


def forbidden_tokens(systems: list[str], run: str) -> list[str]:
    return [*systems, run, "system_config_sha256", "draw_index"]


def collect_final(root: Path, run: str, cfg: dict, hgnc_path: Path, systems: list[str] | None = None
                  ) -> tuple[list[JudgeItem], list[dict], dict[str, Any]]:
    from ..analysis.aggregate import release_index, release_views
    from ..analysis.final_report import load_metas, load_plan, planned_requests, tables_of, usable
    from ..harbor.g1 import trials
    from ..models.manifest import registry
    from ..runs.freeze import FREEZE_PATH
    from ..tasks.mechanism import curated_references
    from .refreview import apply_overlay

    freeze = json.loads(FREEZE_PATH.read_text())
    todo = sorted(systems or freeze["systems"])
    plan = load_plan(root)
    plan.metas = load_metas(root, freeze["releases"], plan.episode_ids())
    tables_of(plan)  # raises unless the tables hold every planned request
    fam_of = {e: m["family"] for e, m in plan.metas.items() if m["family"] in FAMILIES}
    planned = {(d, e) for _, d, e in planned_requests(plan) if e in fam_of}
    eps: dict[str, dict] = {}
    golds: dict[str, dict] = {}
    for rel in sorted({plan.metas[e]["release"] for e in fam_of}):
        ids = {e for e in fam_of if plan.metas[e]["release"] == rel}
        a, b = release_index(root, rel, only=ids)
        eps.update(a)
        golds.update(b)
        release_views(root, rel)
    parents = {eps[e]["parent_episode_id"] for e, f in fam_of.items() if f == "M01"}
    refs = {p: apply_overlay(r) for p, r in curated_references(parents).items()}
    hgnc = hgnc_table(hgnc_path)
    reg = registry()["systems"]

    items: list[JudgeItem] = []
    closed: list[dict] = []  # everything that is not a judge item
    stats: Counter = Counter()
    for system in todo:
        frozen = freeze["systems"][system]
        seen: set[tuple[int, str]] = set()
        sp = reg[system].get("split_profile")
        want = {(d, e) for d, e in planned if not sp or plan.metas[e].get("profile") == sp}
        base = root / "runs" / run / "harbor" / system
        for rd in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
            if not (rd / "receipt.json").exists():
                continue
            rec = json.loads((rd / "receipt.json").read_text())
            sj = json.loads((Path(rec["subset"]) / "subset.json").read_text())
            if usable(rec, frozen, set(freeze["releases"]), sj["release"]):
                continue
            draw = int(rec.get("draw", 0))
            cls = json.loads((rd / "classification.json").read_text())
            mine = {tn: c for tn, c in cls.items() if (draw, c["episode_id"]) in want
                    and (draw, c["episode_id"]) not in seen}
            tdirs = {t["task"].split("/")[-1]: t for t in trials(rd / "jobs" / "package")} if any(
                c["class"] == "packaged" for c in mine.values()) else {}
            for tn, c in sorted(mine.items()):
                eid = c["episode_id"]
                ep, g, fam = eps[eid], golds[eid], fam_of[eid]
                view = ((g["queries"][0].get("strata") or {}).get("view")) if fam == "I02" else None
                meta = {"system": system, "run_id": run, "draw": draw, "episode_id": eid, "family": fam, "view": view,
                        "tier": tier_of(fam, view, draw), "system_config_sha256": rec["system_config_sha256"],
                        "receipt": rd.name, "cluster_id": g["queries"][0]["cluster_id"],
                        "parent_episode_id": ep.get("parent_episode_id")}
                if c["class"] != "packaged":
                    seen.add((draw, eid))
                    closed.append({**meta, "status": c["class"]})
                    stats[f"{system}|{fam}|{c['class']}"] += 1
                    continue
                t = tdirs.get(tn)
                if t is None or t["exception"] is not None:
                    raise RuntimeError(f"{system} {rd.name} {tn}: packaged without a clean trial")
                td = Path(t["dir"])
                met = json.loads((td / "verifier" / "metrics.json").read_text())
                qp = td / "verifier" / "per_query.jsonl"
                per = {r["query_id"]: r for r in map(json.loads, qp.read_text().splitlines())} if qp.exists() else {}
                spath = td / "artifacts" / "logs" / "artifacts" / "submission.json"
                sub = json.loads(spath.read_text()) if spath.exists() else None
                seen.add((draw, eid))
                meta["trial"] = t["trial"]
                pc = contract(sub, ep, per)
                if not pc.get("send_to_judge"):
                    closed.append({**meta, "status": "invalid_output", "reason": pc.get("reason"),
                                   "episode_status": met.get("status")})
                    stats[f"{system}|{fam}|invalid_output"] += 1
                    continue
                iid = make_item_id(salt=cfg["item_salt"], family=fam, episode_id=eid,
                                   system_config_sha256=rec["system_config_sha256"], draw=draw)
                it = build_item(iid, ep, g, explanation(sub, ep, pc["scored_claims"]), pc, meta, cfg, hgnc, refs)
                if it is None:
                    raise RuntimeError(f"M01 {eid} has no curated reference")
                items.append(it)
                stats[f"{system}|{fam}|judge"] += 1
        if seen != want:
            raise RuntimeError(f"{system}: {len(want - seen)} planned judged requests have no receipt and "
                               f"{len(seen - want)} are unplanned")
    if len({i.item_id for i in items}) != len(items):
        raise RuntimeError("duplicate item ids")
    tokens = forbidden_tokens(sorted(freeze["systems"]), run)
    hits: Counter = Counter()
    for it in items:
        p = {k: v for k, v in build_params(it, "primary", cfg).items() if k != "model"}
        hits.update(scan_for_identity(p, tokens))
    if hits:
        raise RuntimeError(f"identity leak in judge requests: {dict(hits)}")
    rep = {"run": run, "systems": todo, "n_items": len(items), "n_closed_without_judge": len(closed),
           "n_planned": len(items) + len(closed), "identity_scan": "clean", "tiers": TIERS,
           "items_by_tier": dict(sorted(Counter(i.meta["tier"] for i in items).items())),
           "by_system_family_status": dict(sorted(stats.items())),
           "text_transforms": {k: sum(int(bool(i.answer.transforms.get(k))) for i in items)
                               for k in ("think_blocks_removed", "redactions_table", "redactions_rationale",
                                         "truncated")}}
    return items, closed, rep
