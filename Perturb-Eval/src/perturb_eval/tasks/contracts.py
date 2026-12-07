"""G4 data-level contract scan of built task sets (spec §22 G4: "every query has a task card, lineage, eligibility and a
scoring rule"; T-L06 reference path isolation on the real bytes).

For every family directory of a task set:

* every public line validates as a strict ``Episode`` and every gold line as a strict ``Gold``, so no gold-only field
  can sit in a public packet (strict models reject unknown keys); the two sides list the same episodes and, per
  episode, the same query ids in the same order;
* every gold episode names its sources and at least one lineage component, and its parent matches the public one;
* every query has an eligibility decision (an ineligible one says why: enforced by ``GoldQuery``) and a scoring rule:
  its prediction kind is one the locked scorer handles;
* hidden reference answers never reach the forward input (T-L06): every gold string of at least ``MIN_SECRET``
  characters is searched for, case-insensitively, in that episode's public bytes. The strings come from
  mechanism-reference claims, quoted spans, alternatives, contradictions, context assumptions and diagnostic-arm
  descriptions, and from any categorical label that is not one of the query's public options. A class name the model
  must choose from is public by design; a free-text reference (I01 GSE description, M01 reference) is not. A
  label whose gold row already declares the overlap (I01 ``annotation_substring_of_inputs=true``: a legacy GSE name
  that contains an input gene symbol, reported as its own stratum) is counted as ``declared_overlaps``, not a hit;
* every family has a task card in ``docs/task_cards``.

    python -m perturb_eval.tasks.contracts --root $PE --task-set v0.1.0 [--task-set v0.1.0-calib] [--family P05] --out G4.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..paths import PKG_ROOT
from ..schemas.episode import Episode
from ..schemas.gold import Gold
from ..scoring.episode_scorer import DISCRETE, NUMERIC, PROTOCOL_ONLY

MIN_SECRET = 8
SCORED_KINDS = {k.value for k in DISCRETE | NUMERIC | PROTOCOL_ONLY}
CARD_DIR = PKG_ROOT / "docs" / "task_cards"


def _card_families() -> set[str]:
    out: set[str] = set()
    for p in CARD_DIR.glob("*.md"):
        stem = p.stem  # e.g. P07_P08, S01_S03, M01_M02, P11_M03
        parts = stem.split("_")
        if len(parts) == 2 and parts[0][0] == parts[1][0] and parts[0][1:].isdigit() and parts[1][1:].isdigit():
            lo, hi = int(parts[0][1:]), int(parts[1][1:])
            out |= {f"{parts[0][0]}{i:02d}" for i in range(lo, hi + 1)}
        out |= set(parts)
    return out


def _secrets(gold: Gold, public_options: dict[str, set[str]]) -> tuple[list[str], set[str]]:
    """(secret strings, those whose overlap with the inputs is declared in the gold strata)."""
    out: list[str] = []
    declared: set[str] = set()
    mr = gold.mechanism_reference
    if mr is not None:
        for c in mr.narrowest_supported_claims:
            out += [c.subject, c.object, c.context_scope, *c.quoted_spans]
        out += [*mr.alternatives, *mr.disqualifying_contradictions, *mr.context_assumptions]
        out += [a.description for a in mr.diagnostic_arms]
    for q in gold.queries:
        lab = q.categorical_label
        if lab and lab not in public_options.get(q.query_id, set()) and not lab.startswith("vector_gold:"):
            out.append(lab)
            if q.strata.get("annotation_substring_of_inputs") == "true":
                declared.add(lab.strip())
        out += [a for a in q.accepted_alternatives if a not in public_options.get(q.query_id, set())]
    return sorted({s.strip() for s in out if s and len(s.strip()) >= MIN_SECRET}), declared


def scan_family(fam_dir: Path) -> dict[str, Any]:
    fam = fam_dir.name
    pub_p, gold_p = fam_dir / "public" / "episodes.jsonl", fam_dir / "private" / "gold.jsonl"
    rep: dict[str, Any] = {"family": fam, "n_episodes": 0, "n_queries": 0, "n_eligible": 0, "kinds": {},
                           "problems": [], "secret_hits": [], "n_secrets_checked": 0, "declared_overlaps": 0}
    if not pub_p.exists() or not gold_p.exists():
        rep["problems"].append("missing public or gold file")
        return rep
    pub: dict[str, tuple[Episode, str]] = {}
    with open(pub_p) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                ep = Episode.model_validate_json(line)
            except Exception as e:  # noqa: BLE001 - every failure is reported, never skipped
                rep["problems"].append(f"public line {i}: {type(e).__name__}: {str(e)[:200]}")
                continue
            if ep.episode_id in pub:
                rep["problems"].append(f"duplicate public episode {ep.episode_id}")
            pub[ep.episode_id] = (ep, line.lower())
    seen: set[str] = set()
    with open(gold_p) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                g = Gold.model_validate_json(line)
            except Exception as e:  # noqa: BLE001
                rep["problems"].append(f"gold line {i}: {type(e).__name__}: {str(e)[:200]}")
                continue
            eid = g.episode_id
            if eid in seen:
                rep["problems"].append(f"duplicate gold episode {eid}")
            seen.add(eid)
            if eid not in pub:
                rep["problems"].append(f"gold episode {eid} has no public episode")
                continue
            ep, text = pub[eid]
            rep["n_episodes"] += 1
            if [q.query_id for q in ep.queries] != [q.query_id for q in g.queries]:
                rep["problems"].append(f"{eid}: public and gold query ids differ")
            if not g.provenance.lineage_component_ids or not g.provenance.source_ids:
                rep["problems"].append(f"{eid}: no lineage components or sources")
            if g.provenance.parent_episode_id != ep.parent_episode_id:
                rep["problems"].append(f"{eid}: gold parent differs from the public parent")
            for q in ep.queries:
                k = q.prediction_kind.value
                rep["kinds"][k] = rep["kinds"].get(k, 0) + 1
                if k not in SCORED_KINDS:
                    rep["problems"].append(f"{eid}/{q.query_id}: prediction kind {k} has no scoring rule")
            rep["n_queries"] += len(g.queries)
            rep["n_eligible"] += sum(q.eligible for q in g.queries)
            opts = {q.query_id: set(q.classes or []) | set(q.candidates or []) for q in ep.queries}
            sec, declared = _secrets(g, opts)
            rep["n_secrets_checked"] += len(sec)
            for s in sec:
                if s.lower() in text:
                    if s in declared:
                        rep["declared_overlaps"] += 1
                        continue
                    rep["secret_hits"].append({"episode_id": eid, "secret_sha256": hashlib.sha256(s.encode())
                                               .hexdigest()[:16], "length": len(s), "excerpt": s[:40]})
    for eid in sorted(set(pub) - seen):
        rep["problems"].append(f"public episode {eid} has no gold")
    rep["problems_total"] = len(rep["problems"])
    rep["problems"] = rep["problems"][:50]
    rep["secret_hits_total"] = len(rep["secret_hits"])
    rep["secret_hits"] = rep["secret_hits"][:50]
    return rep


def scan(root: Path, task_sets: list[str], families: list[str] | None = None) -> dict[str, Any]:
    cards = _card_families()
    out: dict[str, Any] = {"task_sets": {}, "task_card_families": sorted(cards), "min_secret_chars": MIN_SECRET,
                           "scored_kinds": sorted(SCORED_KINDS), "families_filter": sorted(families or [])}
    ok = True
    for ts in task_sets:
        fams = {}
        for d in sorted((root / "derived" / "tasks" / ts).iterdir()):
            if not d.is_dir() or not (d / "public").exists() or (families and d.name not in families):
                continue
            r = scan_family(d)
            r["task_card"] = d.name in cards
            r["pass"] = r["problems_total"] == 0 and r["secret_hits_total"] == 0 and r["task_card"] \
                and r["n_episodes"] > 0
            ok &= r["pass"]
            fams[d.name] = r
        out["task_sets"][ts] = fams
    out["pass"] = ok
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task-set", action="append", required=True)
    ap.add_argument("--family", action="append", default=[], help="scan only these families (an addendum scan)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = scan(Path(a.root), a.task_set, a.family)
    if a.family and not any(res["task_sets"].values()):
        print("[g4-contracts] no family matched", a.family)
        res["pass"] = False
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    for ts, fams in res["task_sets"].items():
        for f, r in fams.items():
            print(f"[g4-contracts] {ts}/{f}: {'PASS' if r['pass'] else 'FAIL'} episodes={r['n_episodes']} "
                  f"queries={r['n_queries']} eligible={r['n_eligible']} secrets={r['n_secrets_checked']} "
                  f"hits={r['secret_hits_total']} declared={r['declared_overlaps']} problems={r['problems_total']} "
                  f"card={r['task_card']}")
    print(f"[g4-contracts] overall {'PASS' if res['pass'] else 'FAIL'}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
