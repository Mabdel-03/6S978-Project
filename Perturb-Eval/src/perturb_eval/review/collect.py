"""Judge items from packaged trials (DR-001): M01 claims (mechanism) and I02 q02 + claims (interpretation).

The trial set is the G6 report's: per system, the receipts ``analysis.pilot_report.receipts_for`` selects for the
current config hash (newest per subset and draw, passed, no trial exceptions). Each trial's ``submission.json`` goes
through the deterministic prechecks (``precheck.precheck``). A missing or unparseable required explanation is
``invalid_output`` (score 0) and is recorded in ``not_judged.private.jsonl``, never sent to a judge.

Packets are deterministic functions of frozen inputs only:

* M01: the episode's public inputs plus the frozen reference as judged (``refreview.apply_overlay``).
* I02: the episode's public inputs plus the gold class and the knocked-down target's HGNC record (symbol, name and
  gene groups from the pinned HGNC table, ``REF_HGNC``). The class choice itself is scored by the verifier.

``items.jsonl`` holds only judge-visible content; system, run, draw, view and precheck results are in
``items.private.jsonl`` (``JudgeItem.meta``). Item ids are salted hashes of (family, episode, config, draw).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .canonicalize import canonicalize
from .judge import JudgeItem, make_item_id
from .precheck import precheck
from .reference import render_interpretation_packet, render_mechanism_packet

FAMILIES = ("M01", "I02")


def hgnc_table(path: Path) -> dict[str, dict[str, str]]:
    with open(path, newline="") as f:
        return {r["hgnc_id"]: {"symbol": r["symbol"], "name": r["name"], "gene_group": r.get("gene_group") or ""}
                for r in csv.DictReader(f, delimiter="\t")}


def i02_reference(g: dict, hgnc: dict[str, dict[str, str]]) -> tuple[str, str]:
    q01 = next(q for q in g["queries"] if q["query_id"] == "q01")
    q02 = next(q for q in g["queries"] if q["query_id"] == "q02")
    cls = q01.get("categorical_label") or (q01.get("strata") or {}).get("class")
    hid = q02["cluster_id"].split(":", 1)[1]  # "I02:HGNC:14278" -> "HGNC:14278"
    rec = hgnc.get(hid)
    if cls is None or rec is None:
        raise ValueError(f"I02 gold {g['episode_id']}: class {cls!r} or HGNC record {hid} missing")
    groups = "; ".join(x for x in rec["gene_group"].split("|") if x) or "none listed"
    text = (f"Reference process class: {cls} (an HGNC gene group).\n"
            f"Knocked-down target: {rec['symbol']} ({hid}, {rec['name']}).\n"
            f"HGNC gene group membership of the target: {groups}.\n"
            "The class is defined by the target's HGNC gene group membership; the measured signature in the public "
            "inputs is the response to knocking the target down.")
    return text, f"i02-ref-{hid}"


def collect(root: Path, runs: list[str], systems: list[str] | None, cfg: dict, hgnc_path: Path,
            families: tuple[str, ...] = FAMILIES) -> tuple[list[JudgeItem], list[dict], dict[str, Any]]:
    from ..analysis.aggregate import release_index
    from ..analysis.pilot_report import current_hashes, receipts_for
    from ..harbor.g1 import trials
    from ..tasks.mechanism import curated_references
    from .refreview import apply_overlay

    hashes = current_hashes(systems)
    hgnc = hgnc_table(hgnc_path) if "I02" in families else {}
    cache: dict[str, tuple[dict, dict]] = {}
    refs_cache: dict[str, Any] = {}
    items: list[JudgeItem] = []
    not_judged: list[dict] = []
    stats: Counter = Counter()
    seen_ids: set[str] = set()
    for system, sha in sorted(hashes.items()):
        used, _, _ = receipts_for(root, runs, system, sha)
        for rd in used:
            rec = json.loads((rd / "receipt.json").read_text())
            sj = json.loads((Path(rec["subset"]) / "subset.json").read_text())
            release = sj["release"]
            if release not in cache:
                cache[release] = release_index(root, release)
            eps, golds = cache[release]
            draw = int(rec.get("draw", 0))
            for t in sorted(trials(rd / "jobs" / "package"), key=lambda x: x["trial"]):
                eid = sj["tasks"][t["task"].split("/")[-1]]
                ep = eps[eid]
                fam = ep["task_family"]
                if fam not in families:
                    continue
                key = f"{system}|{fam}"
                tdir = Path(t["dir"])
                if t["exception"] is not None or not (tdir / "verifier" / "metrics.json").exists():
                    stats[f"{key}|infra"] += 1
                    continue
                g = golds[eid]
                view = ((next((q for q in g["queries"] if q.get("strata")), {}) or {}).get("strata") or {}).get("view")
                meta = {"system": system, "run_id": rec["run_id"], "draw": draw, "episode_id": eid, "family": fam,
                        "view": view, "system_config_sha256": sha, "receipt": str(rd), "trial": t["trial"],
                        "parent_episode_id": ep.get("parent_episode_id")}
                sp = tdir / "artifacts" / "logs" / "artifacts" / "submission.json"
                sub = None
                if sp.exists():
                    try:
                        sub = json.loads(sp.read_text())
                    except ValueError:
                        sub = None
                pc = precheck(sub, ep)
                if not pc.get("send_to_judge"):
                    not_judged.append({**meta, "status": pc["status"], "reason": pc.get("reason")})
                    stats[f"{key}|{pc['status']}"] += 1
                    continue
                answer = {"claims": pc["scored_claims"], "rationale": (sub or {}).get("rationale") or ""}
                canon = canonicalize(answer, terms=cfg["redaction_terms"], word_cap=int(cfg["answer_word_cap"]))
                iid = make_item_id(salt=cfg["item_salt"], family=fam, episode_id=eid, system_config_sha256=sha,
                                   draw=draw)
                if iid in seen_ids:
                    raise RuntimeError(f"duplicate item {iid} ({system} {eid} draw {draw})")
                seen_ids.add(iid)
                if fam == "M01":
                    pid = ep["parent_episode_id"]
                    if pid not in refs_cache:
                        refs_cache[pid] = curated_references({pid}).get(pid)
                    ref = refs_cache[pid]
                    if ref is None:
                        not_judged.append({**meta, "status": "no_reference"})
                        stats[f"{key}|no_reference"] += 1
                        continue
                    ref = apply_overlay(ref)
                    from .battery import arm_gold_of
                    from .precheck import diagnostic_scores

                    pc = {**pc, "diagnostic_scores": diagnostic_scores(pc["scored_claims"], arm_gold_of(g))}
                    it = JudgeItem(item_id=iid, kind="mechanism", family=fam, packet_key=eid,
                                   packet=render_mechanism_packet(ref, ep), answer=canon,
                                   allowed_reference_ids=ref.allowed_reference_ids, allowed_arms=ref.allowed_arms,
                                   meta={**meta, "precheck": pc, "reference_id": ref.reference_id})
                else:
                    text, rid = i02_reference(g, hgnc)
                    it = JudgeItem(item_id=iid, kind="interpretation", family=fam, packet_key=eid,
                                   packet=render_interpretation_packet(fam, ep, text, rid), answer=canon,
                                   meta={**meta, "precheck": pc, "reference_id": rid})
                items.append(it)
                stats[f"{key}|judge"] += 1
    return items, not_judged, {"by_system_family_status": dict(sorted(stats.items())), "n_items": len(items),
                               "n_not_judged": len(not_judged), "systems": sorted(hashes)}
