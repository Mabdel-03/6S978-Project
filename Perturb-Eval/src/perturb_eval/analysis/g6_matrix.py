"""G6 gate matrix: every (system, family) cell of the dev pilot has a verified result or an exact blocker.

    python -m perturb_eval.analysis.g6_matrix --report pilot_report.json --plan runs/_plans/pilot_g6/summary.json \
        --out-dir DIR

Inputs are the pilot report (``analysis.pilot_report`` over every pilot run, all systems) and the pilot plan summary
(families, draw-0 episode counts, multi-draw counts, excluded and skipped families). Per cell, at each draw:

* ``measured``: episodes in passed, current-config receipts (control views included: they are episodes too);
* ``declared_unsupported``: episodes the packager classified ``declared_unsupported`` (the system has no interface
  for them) or ``context_overflow`` (spec §9.7: the fixed input plus the declared generation cap exceeds the native
  context, DR-045); both are coverage gaps, reported, never scored as zeros. The overflow share of a cell is also
  reported on its own (``context_overflow``);
* expected: the plan's draw-0 count, and its multi-draw count for draws 1 and 2.

A cell is ``complete`` when measured + declared unsupported equals the expected count at draw 0 and at every multi
draw; ``unsupported`` when the whole cell is declared unsupported; ``blocked`` when the registry blocks the system
(the reason is quoted); ``excluded`` / ``not_built`` from the plan; otherwise ``incomplete`` or ``missing`` with the
counts. ``gate_pass`` is true only when no cell is ``incomplete`` or ``missing``. Completion rates (episode status
``ok`` over measured) and predicted-class distributions per cell are carried beside the state, so a reader never sees
a complete cell without what the system actually answered.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .aggregate import GAP_CLASSES, split_cell_key

OPEN_STATES = ("incomplete", "missing")
CLOSED_LABELS = ("blocked", "excluded", "not_built", "out_of_scope")


def scoped_plan(root: Path, plan_dir: Path, profile: str, families: list[str]) -> tuple[dict[str, dict[str, int]],
                                                                                         dict[str, list[str]]]:
    """A split-profile system (DR-024: adapted C2S) is piloted only on the plan's episodes that are DEV under its own
    profile. -> ({family: {n_episodes, n_multi_draw_episodes}} for families with any, {"draw0"|"multi": ids}).

    The episode ids are the plan's own per-family files (``<F>.ids``, ``<F>.multi.ids``, written by ``run pilot-plan``
    with the summary), so the scoped counts always describe the same plan as ``summary.json``. A missing family file
    is an error, never an empty family."""
    from ..runs.predict import profile_partition

    fams: dict[str, dict[str, int]] = {}
    keep: dict[str, list[str]] = {"draw0": [], "multi": []}
    for f in families:
        ids = set((plan_dir / f"{f}.ids").read_text().split())
        mids = set((plan_dir / f"{f}.multi.ids").read_text().split())
        mp = root / "derived" / "tasks" / "v0.1.0" / f / "index" / "meta.jsonl"
        metas = {m["episode_id"]: m for m in map(json.loads, mp.read_text().splitlines())}
        d0 = sorted(e for e in ids if e in metas and profile_partition(metas[e], profile) == "dev")
        dm = sorted(e for e in mids if e in metas and profile_partition(metas[e], profile) == "dev")
        if d0:
            fams[f] = {"n_episodes": len(d0), "n_multi_draw_episodes": len(dm)}
            keep["draw0"] += d0
            keep["multi"] += dm
    return fams, keep


def _unsupported_by_family_draw(receipt_dirs: list[str], classes: tuple[str, ...] = GAP_CLASSES) -> Counter:
    c: Counter = Counter()
    for rd in receipt_dirs:
        p = Path(rd)
        draw = json.loads((p / "receipt.json").read_text()).get("draw", 0)
        cls = json.loads((p / "classification.json").read_text())
        for v in cls.values():
            if v.get("class") in classes:
                c[(v["family"], int(draw))] += 1
    return c


def _measured(cells: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for key, c in cells.items():
        _, draw, fam, _view, _variant = split_cell_key(key)
        e = out.setdefault((fam, int(draw)), {"n": 0, "status": Counter(), "pred": Counter()})
        e["n"] += int(c.get("n_episodes") or 0)
        e["status"].update(c.get("episode_status") or {})
        e["pred"].update(c.get("predicted_class_distribution") or {})
    return out


def cell_state(expected: dict[int, int], measured: dict[int, int], unsupported: dict[int, int]) -> str:
    if all(unsupported.get(d, 0) == n for d, n in expected.items() if n) and any(expected.values()):
        return "unsupported"
    if all(measured.get(d, 0) + unsupported.get(d, 0) == n for d, n in expected.items()):
        return "complete"
    if not any(measured.values()) and not any(unsupported.values()):
        return "missing"
    return "incomplete"


def build(report: dict[str, Any], plan: dict[str, Any], systems: dict[str, dict[str, Any]],
          unsupported: dict[str, Counter] | None = None,
          scopes: dict[str, tuple[str, dict[str, dict[str, int]]]] | None = None) -> dict[str, Any]:
    """``scopes``: system -> (split profile, its scoped plan families); other families are ``out_of_scope``."""
    fams = sorted(plan["families"])
    col_block = {**{f: ("excluded", r) for f, r in (plan.get("excluded") or {}).items()},
                 **{f: ("not_built", r) for f, r in (plan.get("skipped") or {}).items()}}
    rows: dict[str, dict[str, Any]] = {}
    n_open = 0
    for s in sorted(systems):
        reg = systems[s]
        ent = (report.get("systems") or {}).get(s)
        row: dict[str, Any] = {}
        scope = (scopes or {}).get(s)
        if reg.get("blocked"):
            for f in fams:
                row[f] = {"state": "blocked", "reason": reg["blocked"]}
        else:
            meas = _measured(((ent or {}).get("aggregate") or {}).get("cells") or {})
            uns = (unsupported or {}).get(s)
            ovf: Counter = Counter()
            if uns is None and ent:
                rds = ent.get("receipts_used", []) + ent.get("receipts_unsupported_only", [])
                uns = _unsupported_by_family_draw(rds)
                ovf = _unsupported_by_family_draw(rds, ("context_overflow",))
            uns = uns or Counter()
            for f in fams:
                if scope is not None and f not in scope[1]:
                    row[f] = {"state": "out_of_scope",
                              "reason": f"split profile {scope[0]}: no dev pilot episode under it (DR-024)"}
                    continue
                fp = scope[1][f] if scope is not None else plan["families"][f]
                exp = {0: int(fp["n_episodes"])}
                if fp.get("n_multi_draw_episodes"):
                    exp.update({1: int(fp["n_multi_draw_episodes"]), 2: int(fp["n_multi_draw_episodes"])})
                m = {d: meas.get((f, d), {}).get("n", 0) for d in exp}
                u = {d: uns.get((f, d), 0) for d in exp}
                st = cell_state(exp, m, u)
                m0 = meas.get((f, 0)) or {"status": Counter(), "pred": Counter()}
                cell = {"state": st, "expected": exp, "measured": m, "declared_unsupported": u,
                        "episode_status_draw0": dict(sorted(m0["status"].items())),
                        "predicted_class_distribution_draw0": dict(sorted(m0["pred"].items()))}
                if any(ovf.get((f, d), 0) for d in exp):
                    cell["context_overflow"] = {d: ovf.get((f, d), 0) for d in exp}
                if m.get(0):
                    cell["ok_rate_draw0"] = round(m0["status"].get("ok", 0) / m[0], 4)
                if st in OPEN_STATES:
                    cell["system_status"] = (ent or {}).get("status", "no_report_entry")
                    n_open += 1
                row[f] = cell
        for f, (state, reason) in sorted(col_block.items()):
            row[f] = {"state": state, "reason": reason}
        rows[s] = row
    return {"version": "pe-g6-matrix-1", "runs": report.get("runs"), "families": fams,
            "column_blockers": {f: {"state": a, "reason": b} for f, (a, b) in sorted(col_block.items())},
            "rows": rows, "n_open_cells": n_open, "gate_pass": n_open == 0}


def _short(c: dict[str, Any]) -> str:
    st = c["state"]
    if st in CLOSED_LABELS:
        return st
    m, e, u = c["measured"], c["expected"], c["declared_unsupported"]
    if st == "unsupported":
        return f"unsupported ({u.get(0, 0)})"
    draws = "/".join(f"{m.get(d, 0) + u.get(d, 0)}" for d in sorted(e))
    exp = "/".join(str(e[d]) for d in sorted(e))
    ok = f", ok {c['ok_rate_draw0']:.2f}" if "ok_rate_draw0" in c else ""
    tag = "" if st == "complete" else f"**{st.upper()}** "
    return f"{tag}{draws} of {exp}{ok}"


def to_markdown(mx: dict[str, Any]) -> str:
    fams = mx["families"] + sorted(mx["column_blockers"])
    L = [f"# G6 family x system matrix ({', '.join(mx['runs'] or [])})", "",
         f"Gate: **{'PASS' if mx['gate_pass'] else 'OPEN'}** ({mx['n_open_cells']} open cells). A cell reads "
         "`measured + declared unsupported` episodes at draw 0 / 1 / 2 against the plan's expected counts, then the "
         "draw-0 share of episodes with status `ok`.", "",
         "| system | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for s, row in mx["rows"].items():
        L.append(f"| {s} | " + " | ".join(_short(row[f]) for f in fams) + " |")
    L += ["", "## Exact blockers", ""]
    for f, c in mx["column_blockers"].items():
        L.append(f"- every system / {f} ({c['state']}): {c['reason']}")
    for s, row in mx["rows"].items():
        reasons = {c["reason"] for c in row.values() if c["state"] == "blocked"}
        L += [f"- {s} / every family (blocked): {r}" for r in sorted(reasons)]
        oos = sorted(f for f, c in row.items() if c["state"] == "out_of_scope")
        if oos:
            L.append(f"- {s} / {', '.join(oos)} (out_of_scope): {row[oos[0]]['reason']}")
    unsup = sorted({(s, f) for s, row in mx["rows"].items() for f, c in row.items()
                    if any((c.get("declared_unsupported") or {}).values())})
    if unsup:
        L += ["", "Declared unsupported or context overflow (episodes the system has no interface for, or whose fixed "
              "input exceeds its native context; reported, never zeros): " + ", ".join(f"{s}/{f}" for s, f in unsup)
              + "."]
    ovf = sorted((s, f, c["context_overflow"].get(0, 0)) for s, row in mx["rows"].items() for f, c in row.items()
                 if c.get("context_overflow"))
    if ovf:
        L += ["", "Of which context overflow (draw 0): " + ", ".join(f"{s}/{f} {n}" for s, f, n in ovf) + "."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    from ..models.manifest import registry

    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--root", help="needed for split-profile systems (scoped expected counts)")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text())
    systems = registry()["systems"]
    scopes = {}
    if a.root:
        for s, reg in systems.items():
            if reg.get("split_profile") and not reg.get("blocked"):
                fams, _ = scoped_plan(Path(a.root), Path(a.plan).parent, reg["split_profile"], sorted(plan["families"]))
                scopes[s] = (reg["split_profile"], fams)
    mx = build(json.loads(Path(a.report).read_text()), plan, systems, scopes=scopes)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "g6_matrix.json").write_text(json.dumps(mx, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (od / "g6_matrix.md").write_text(to_markdown(mx))
    print(f"[g6_matrix] gate {'PASS' if mx['gate_pass'] else 'OPEN'}: {mx['n_open_cells']} open cells -> {od}")
    return 0 if mx["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
