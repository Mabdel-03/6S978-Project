"""G6 pilot report: every system x family cell, from CURRENT-configuration evidence only.

    python -m perturb_eval.analysis.pilot_report --root $PE --run RUN [--run ...] --out-dir DIR [--lenient-parse]

Per system (every registry system with a serving block):
* receipts: ``runs/<run>/harbor/<system>/<stamp>/receipt.json`` across the given runs (``_superseded`` excluded). A
  receipt is USED only if it passed and its ``system_config_sha256`` equals the system's current config hash; every
  other receipt is listed with the reason (stale config, failed) and never scored;
* completion: the newest predict summary per run whose config hash is current (status by family, failure codes,
  live audit, infra errors) — the denominators the receipts must account for;
* cells: ``aggregate.aggregate`` over the used receipts (predicted-class and gold-class distributions beside every
  accuracy), plus the DR-032 lenient sensitivity for chat systems when asked.

A system with no current evidence is reported ``no_current_pilot`` (never a silent gap). Output: ``pilot_report.json``
and ``pilot_report.md`` in ``--out-dir``; sorted and deterministic for the same inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .aggregate import GAP_CLASSES, aggregate, markdown
from .budget import engine_for


def current_hashes(systems: list[str] | None = None) -> dict[str, str]:
    from ..models.manifest import registry, serving, system_config_sha256

    srv = serving()
    out = {}
    for s, r in sorted(registry()["systems"].items()):
        if systems and s not in systems:
            continue
        has_block = (r["class"] in ("cellwhisperer", "cellgemma", "composite") or s in (srv.get("profile_systems") or {})
                     or s in srv.get("chat_systems", {}))
        if has_block:
            out[s] = system_config_sha256(s, engine_for(s))
    return out


def receipts_for(root: Path, runs: list[str], system: str, sha: str
                 ) -> tuple[list[Path], list[dict[str, Any]], list[Path]]:
    """-> (used, excluded, unsupported_only). A complete receipt whose every task is a coverage gap
    (declared_unsupported or context_overflow: the packager has nothing to replay) is evidence for the blocker cells,
    not a failure."""
    used, excluded, unsup = [], [], []
    for run in runs:
        d = root / "runs" / run / "harbor" / system
        if not d.is_dir():
            continue
        for rd in sorted(p for p in d.iterdir() if p.is_dir()):
            rp = rd / "receipt.json"
            if not rp.exists():
                excluded.append({"dir": str(rd), "reason": "no_receipt"})
                continue
            r = json.loads(rp.read_text())
            if r.get("system_config_sha256") != sha:
                excluded.append({"dir": str(rd), "reason": f"stale_config {str(r.get('system_config_sha256'))[:8]}"})
            elif not r.get("passed") and r.get("complete") and r.get("classes") \
                    and set(r["classes"]) <= set(GAP_CLASSES):
                unsup.append(rd)
            elif not r.get("passed") or r.get("n_trial_exceptions"):
                excluded.append({"dir": str(rd), "reason": "not_passed"})
            else:
                used.append(rd)
    # one receipt per (subset, draw): a requeued or repeated packaging keeps only the newest (stamped dir name)
    best: dict[tuple, Path] = {}
    for rd in used:
        r = json.loads((rd / "receipt.json").read_text())
        k = (r.get("subset"), r.get("draw"))
        if k not in best or rd.name > best[k].name:
            if k in best:
                excluded.append({"dir": str(best[k]), "reason": "duplicate_superseded"})
            best[k] = rd
        else:
            excluded.append({"dir": str(rd), "reason": "duplicate_superseded"})
    used = sorted(best.values())
    return used, excluded, unsup


def declared_unsupported(receipts: list[Path], klass: str = "declared_unsupported") -> dict[str, int]:
    from collections import Counter

    c: Counter = Counter()
    for rd in receipts:
        cls = json.loads((rd / "classification.json").read_text())
        c.update(v["family"] for v in cls.values() if v.get("class") == klass)
    return dict(sorted(c.items()))


def completion_for(root: Path, runs: list[str], system: str, sha: str) -> list[dict[str, Any]]:
    out = []
    for run in runs:
        best = None
        for p in sorted((root / "runs" / run / "predict").glob(f"{system}.*.json")):
            w = p.name[len(system) + 1:-len(".json")]
            if w.endswith(".requests"):
                continue
            s = json.loads(p.read_text())
            if s.get("system_config_sha256") != sha:
                continue
            if best is None or p.stat().st_mtime > best[0]:
                best = (p.stat().st_mtime, w, s)
        if best:
            s = best[2]
            out.append({"run": run, "writer": best[1], "n_requests": s.get("n_requests"), "status": s.get("status"),
                        "by_family": s.get("by_family"), "failure_codes": s.get("failure_codes"),
                        "infra_errors": s.get("infra_errors"), "live_audit": s.get("live_audit"),
                        "tokens": s.get("tokens"), "generation_wall_s": s.get("generation_wall_s")})
    return out


def build(root: Path, runs: list[str], systems: list[str] | None, lenient: bool) -> dict[str, Any]:
    rep: dict[str, Any] = {"version": "pe-pilot-report-1", "runs": runs, "systems": {}}
    for s, sha in current_hashes(systems).items():
        used, excl, unsup = receipts_for(root, runs, s, sha)
        comp = completion_for(root, runs, s, sha)
        ent: dict[str, Any] = {"system_config_sha256": sha, "receipts_used": [str(p) for p in used],
                               "receipts_unsupported_only": [str(p) for p in unsup],
                               "receipts_excluded": excl, "completion": comp,
                               "declared_unsupported_by_family": declared_unsupported(used + unsup),
                               "context_overflow_by_family": declared_unsupported(used + unsup, "context_overflow")}
        if used:
            ent["status"] = "measured"
            ent["aggregate"] = aggregate(used, root, lenient_parse=lenient and engine_for(s) == "vllm-chat")
        else:
            ent["status"] = "predicted_not_packaged" if comp else "no_current_pilot"
        rep["systems"][s] = ent
    return rep


def to_markdown(rep: dict[str, Any]) -> str:
    L = [f"# G6 pilot report ({', '.join(rep['runs'])})", "",
         "Only receipts whose system config hash is CURRENT and that passed are used; all others are listed as excluded.",
         "", "## Completion (predict summaries, current config)", "",
         "| system | run | requests | status | failure codes | live audit | infra |", "|---|---|---|---|---|---|---|"]
    for s, e in sorted(rep["systems"].items()):
        if not e["completion"]:
            L.append(f"| {s} | — | — | {e['status']} | — | — | — |")
        for c in e["completion"]:
            la = c.get("live_audit") or {}
            L.append(f"| {s} | {c['run']} | {c['n_requests']} | {json.dumps(c['status'], sort_keys=True)} | "
                     f"{json.dumps(c['failure_codes'], sort_keys=True)} | {la.get('compared')}/{la.get('selected')} "
                     f"{json.dumps(la.get('statuses'), sort_keys=True)} | {c['infra_errors']} |")
    L += ["", "## Declared unsupported (exact blockers; reported, never scored as zeros)", "",
          "| system | episodes x draws by family |", "|---|---|"]
    for s, e in sorted(rep["systems"].items()):
        if e.get("declared_unsupported_by_family"):
            L.append(f"| {s} | {json.dumps(e['declared_unsupported_by_family'], sort_keys=True)} |")
    L += ["", "## Context overflow (spec §9.7: fixed input + declared cap > native context; coverage gaps, never zeros)",
          "", "| system | episodes x draws by family |", "|---|---|"]
    for s, e in sorted(rep["systems"].items()):
        if e.get("context_overflow_by_family"):
            L.append(f"| {s} | {json.dumps(e['context_overflow_by_family'], sort_keys=True)} |")
    L += ["", "## Excluded receipts", ""]
    n = 0
    for s, e in sorted(rep["systems"].items()):
        for x in e["receipts_excluded"]:
            L.append(f"- {s}: `{x['dir']}` ({x['reason']})")
            n += 1
    if not n:
        L.append("- none")
    for s, e in sorted(rep["systems"].items()):
        if e["status"] == "measured":
            L += ["", f"## {s} (`{e['system_config_sha256'][:12]}…`)", "", markdown(e["aggregate"])]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--system", action="append")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lenient-parse", action="store_true")
    a = ap.parse_args(argv)
    rep = build(Path(a.root), a.run, a.system, a.lenient_parse)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "pilot_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    (od / "pilot_report.md").write_text(to_markdown(rep))
    print(f"[pilot_report] {len(rep['systems'])} systems -> {od}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
