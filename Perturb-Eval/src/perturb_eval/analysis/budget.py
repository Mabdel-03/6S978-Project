"""G6 budget derivation: measured per-request cost from the dev pilot, projected onto the full test grid.

    python -m perturb_eval.analysis.budget --root $PE --pilot RUN:SYSTEM[:WRITER] [--pilot ...] --out B.json [--md B.md]

Inputs per (run, system, writer job):
* ``runs/<run>/predict/<system>.<writer>.json``: the predict summary (system config sha, generation wall time,
  token totals, hardware is in the ledger);
* ``runs/<run>/predict/<system>.<writer>.requests.jsonl``: request id -> family, status (the planned requests);
* ``runs/<run>/ledger/<system>/*.jsonl``: per-request ``usage`` (prompt/generated/reasoning tokens, wall time,
  hardware), joined on request id.

Only the writer's own requests are used, so ledgers of superseded configurations in the same run (other config
hashes, hence other request ids) never leak in. With no writer given, the newest summary whose
``system_config_sha256`` equals the CURRENT config hash is used; none -> the system is reported ``no_current_pilot``.

Projection: the full grid of a family is its ``test`` rows in ``derived/tasks/<v>/<family>/index/meta.jsonl`` (one row
per episode x view), times a draw multiplier ``1 + extra_fraction x n_extra_draws`` (pilot design: 0.2 x 2).
Requests answered ``unsupported_interface`` by the pilot are projected at the same rate and cost nothing.
GPU-hours = projected requests x (pilot generation wall time / generated requests), at the pilot's concurrency
and hardware (reported; a different GPU type changes it, the token counts do not).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COST_STATUSES = ("ok", "invalid_output", "length_limit", "abstained", "context_overflow")


def _pct(xs: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(xs, float), q)) if xs else None


def pick_writer(root: Path, run: str, system: str, current_sha: str | None) -> str | None:
    cands = []
    for p in (root / "runs" / run / "predict").glob(f"{system}.*.json"):
        w = p.name[len(system) + 1:-len(".json")]
        if w.endswith(".requests") or "-" in w:
            continue
        s = json.loads(p.read_text())
        if current_sha is None or s.get("system_config_sha256") == current_sha:
            cands.append((p.stat().st_mtime, w))
    return max(cands)[1] if cands else None


def engine_for(system: str) -> str:
    """The config engine name the predict CLI uses for a system (so the CURRENT config hash can be recomputed)."""
    from ..models.cellgemma_plan import engine_name as cg_engine
    from ..models.manifest import registry, serving
    from ..services.cw_engine import engine_name as cw_engine

    reg = registry()["systems"][system]
    if reg["class"] == "cellwhisperer":
        return cw_engine(reg)
    if reg["class"] == "cellgemma":
        return cg_engine()
    if reg["class"] == "composite":
        return "vllm-composite"
    if system in (serving().get("profile_systems") or {}):
        return "vllm-c2s"
    return "vllm-chat"


def pilot_costs(root: Path, run: str, system: str, writer: str) -> dict[str, Any]:
    pdir = root / "runs" / run / "predict"
    summ = json.loads((pdir / f"{system}.{writer}.json").read_text())
    rows = [json.loads(x) for x in (pdir / f"{system}.{writer}.requests.jsonl").read_text().splitlines() if x]
    fam_of = {r["request_id"]: r["family"] for r in rows}
    usage: dict[str, dict] = {}
    for f in sorted((root / "runs" / run / "ledger" / system).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line:
                continue
            rec = json.loads(line)
            if rec["request_id"] in fam_of:
                usage[rec["request_id"]] = rec["response"].get("usage") or {}
    fams: dict[str, dict[str, Any]] = {}
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    hw = Counter()
    for fam, rs in sorted(by.items()):
        st = Counter(r["status"] for r in rs)
        us = [usage[r["request_id"]] for r in rs if r["request_id"] in usage and r["status"] in COST_STATUSES]
        for u in us:
            hw[u.get("hardware") or "unknown"] += 1
        g = [u["generated_tokens"] for u in us if u.get("generated_tokens") is not None]
        p = [u["prompt_tokens"] for u in us if u.get("prompt_tokens") is not None]
        rz = [u["reasoning_tokens"] for u in us if u.get("reasoning_tokens") is not None]
        w = [u["wall_time_s"] for u in us if u.get("wall_time_s") is not None]
        fams[fam] = {"n": len(rs), "status": dict(sorted(st.items())),
                     "length_limit_rate": st.get("length_limit", 0) / len(rs),
                     "unsupported_rate": st.get("unsupported_interface", 0) / len(rs),
                     "n_costed": len(us),
                     "prompt_tokens": {"mean": float(np.mean(p)) if p else None, "max": max(p) if p else None},
                     "generated_tokens": {"mean": float(np.mean(g)) if g else None, "p50": _pct(g, 50),
                                          "p90": _pct(g, 90), "p99": _pct(g, 99), "max": max(g) if g else None},
                     "reasoning_tokens_mean": float(np.mean(rz)) if rz else None,
                     "request_wall_s_mean": float(np.mean(w)) if w else None}
    n_gen = sum(1 for r in rows if r.get("served_from") == "generated")
    wall = summ.get("generation_wall_s")
    return {"run": run, "system": system, "writer": writer, "system_config_sha256": summ.get("system_config_sha256"),
            "n_requests": len(rows), "n_generated": n_gen, "generation_wall_s": wall,
            "job_s_per_generated_request": (wall / n_gen) if wall and n_gen else None,
            "tokens": summ.get("tokens"), "hardware": dict(hw), "families": fams}


def grid_counts(root: Path, version: str, families: list[str], partition: str = "test") -> dict[str, int]:
    out = {}
    for fam in families:
        meta = root / "derived" / "tasks" / version / fam / "index" / "meta.jsonl"
        if not meta.exists():
            continue
        out[fam] = sum(1 for line in meta.read_text().splitlines() if line and in_partition(json.loads(line), partition))
    return out


def in_partition(row: dict[str, Any], partition: str) -> bool:
    """Legacy/reference/synthetic rows carry ``partition``; measured families carry ``membership`` {profile: part}
    (an episode can serve several split profiles); it is in the grid if any profile puts it in ``partition``."""
    if "partition" in row and row["partition"] is not None:
        return row["partition"] == partition
    return partition in (row.get("membership") or {}).values()


def project(cost: dict[str, Any], grid: dict[str, int], draw_mult: float) -> dict[str, Any]:
    tot = {"requests": 0.0, "costed_requests": 0.0, "prompt_tokens": 0.0, "generated_tokens": 0.0}
    fams = {}
    for fam, c in cost["families"].items():
        if fam not in grid:
            continue
        n = grid[fam] * draw_mult
        costed = n * (c["n_costed"] / c["n"]) if c["n"] else 0.0
        pt = costed * (c["prompt_tokens"]["mean"] or 0.0)
        gt = costed * (c["generated_tokens"]["mean"] or 0.0)
        fams[fam] = {"grid_rows": grid[fam], "requests": n, "costed_requests": costed, "prompt_tokens": pt,
                     "generated_tokens": gt}
        tot["requests"] += n
        tot["costed_requests"] += costed
        tot["prompt_tokens"] += pt
        tot["generated_tokens"] += gt
    sp = cost.get("job_s_per_generated_request")
    tot["gpu_hours_at_pilot_rate"] = (tot["costed_requests"] * sp / 3600.0) if sp else None
    return {"draw_multiplier": draw_mult, "families": fams, "total": tot}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pilot", action="append", required=True, help="RUN:SYSTEM[:WRITER] (repeatable)")
    ap.add_argument("--version", default="v0.1.0")
    ap.add_argument("--extra-fraction", type=float, default=0.2)
    ap.add_argument("--n-extra-draws", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    from ..models.manifest import system_config_sha256

    root = Path(a.root)
    mult = 1.0 + a.extra_fraction * a.n_extra_draws
    out: dict[str, Any] = {"version": "pe-budget-1", "draw_multiplier": mult, "systems": {}}
    grids: dict[str, int] = {}
    for spec in a.pilot:
        parts = spec.split(":")
        run, system = parts[0], parts[1]
        writer = parts[2] if len(parts) > 2 else None
        if writer is None:
            writer = pick_writer(root, run, system, system_config_sha256(system, engine_for(system)))
        if writer is None:
            out["systems"][system] = {"status": "no_current_pilot", "run": run}
            continue
        cost = pilot_costs(root, run, system, writer)
        need = [f for f in cost["families"] if f not in grids]
        grids.update(grid_counts(root, a.version, need))
        out["systems"][system] = {"status": "measured", "pilot": cost, "projection": project(cost, grids, mult)}
    out["grid_rows_test"] = dict(sorted(grids.items()))
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    if a.md:
        L = [f"Draw multiplier {mult:g} (1 + {a.extra_fraction:g} x {a.n_extra_draws}); test grid rows (episode x view): "
             + ", ".join(f"{k} {v:,}" for k, v in sorted(grids.items())), "",
             "| system | hardware | pilot req | length_limit | gen tok mean/p90/max | proj. requests | proj. gen tokens "
             "| proj. GPU-h (pilot rate) |", "|---|---|---|---|---|---|---|---|"]
        for s, v in sorted(out["systems"].items()):
            if v["status"] != "measured":
                L.append(f"| {s} | — | — | — | — | — | — | {v['status']} |")
                continue
            c, pj = v["pilot"], v["projection"]["total"]
            ll = sum(f["status"].get("length_limit", 0) for f in c["families"].values())
            g = [f["generated_tokens"] for f in c["families"].values() if f["generated_tokens"]["mean"] is not None]
            gm = (sum(f["generated_tokens"]["mean"] * f["n_costed"] for f in c["families"].values()
                      if f["generated_tokens"]["mean"] is not None)
                  / max(1, sum(f["n_costed"] for f in c["families"].values()
                               if f["generated_tokens"]["mean"] is not None))) if g else None
            p90 = max((x["p90"] for x in g if x["p90"] is not None), default=None)
            mx = max((x["max"] for x in g if x["max"] is not None), default=None)
            gh = pj["gpu_hours_at_pilot_rate"]
            L.append(f"| {s} | {', '.join(c['hardware']) or '—'} | {c['n_requests']} | {ll} | "
                     f"{'—' if gm is None else f'{gm:,.0f}'}/{'—' if p90 is None else f'{p90:,.0f}'}/"
                     f"{'—' if mx is None else f'{mx:,}'} | {pj['requests']:,.0f} | {pj['generated_tokens']:,.0f} | "
                     f"{'—' if gh is None else f'{gh:,.1f}'} |")
        Path(a.md).write_text("\n".join(L) + "\n")
    print(f"[budget] {len(out['systems'])} systems -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
