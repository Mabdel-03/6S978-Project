"""``python -m perturb_eval.review <command>``: judge status, preflight, rounds, adjudication, agreement, forms.

Layout under a run: ``runs/<run_id>/review/{judge_ledger.jsonl, <round>/verdicts_<role>_r<k>.jsonl,
<round>/adjudication.jsonl, <round>/agreement*.json, human_forms/}``. Without credentials every judge command
exits 4 with ``blocked_missing_credentials`` (the rest of the benchmark proceeds).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .judge import (AnthropicTransport, JudgeLedger, ReviewRoundFrozen, combine, credentials_status, freeze_round,
                    load_config, needs_adjudication, rubric_sha256, run_round, sample_retest)

EXIT_BLOCKED = 4


def _verdicts(p: Path) -> dict[str, dict]:
    return {r["item_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def _need_creds() -> None:
    st = credentials_status()
    if st["status"] != "present":
        print(json.dumps(st))
        raise SystemExit(EXIT_BLOCKED)


def _ok_verdicts(p: Path) -> dict[str, dict]:
    return {k: v["verdict"] for k, v in _verdicts(p).items() if v["status"] == "ok"}


def main(argv: list[str] | None = None) -> int:
    from .items import enforce_budget, export_forms, project_cost, read_items

    ap = argparse.ArgumentParser(prog="perturb_eval.review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("preflight")
    p.add_argument("--items-dir", required=True)
    p.add_argument("--roles", nargs="+", default=["primary", "second"])
    p.add_argument("--offline", action="store_true")
    for name in ("judge", "adjudicate"):
        p = sub.add_parser(name)
        p.add_argument("--items-dir", required=True)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--round", required=True)
        if name == "judge":
            p.add_argument("--role", choices=["primary", "second"], required=True)
            p.add_argument("--retest", type=int, default=0, choices=[0, 1])
    p = sub.add_parser("agreement")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--round", required=True)
    p.add_argument("--kind", choices=["mechanism", "interpretation"], required=True)
    p = sub.add_parser("export-forms")
    p.add_argument("--items-dir", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = load_config()

    if a.cmd == "status":
        print(json.dumps({"credentials": credentials_status(), "config_sha256": cfg["_sha256"],
                          "rubric_sha256": {k: rubric_sha256(k) for k in ("mechanism", "interpretation")},
                          "judges": {r: cfg["judges"][r]["model"] for r in cfg["judges"]}}, indent=1))
        return 0
    if a.cmd == "preflight":
        items = read_items(Path(a.items_dir), with_meta=True)
        fn = None
        if not a.offline:
            _need_creds()
            fn = AnthropicTransport().count_tokens
        rep = project_cost(items, a.roles, cfg, fn)
        kept, rule = enforce_budget(items, rep["projected_usd_total"], float(cfg["cost"]["max_usd"]))
        rep["budget_rule"] = rule
        print(json.dumps(rep, indent=1))
        return 0 if rep["within_budget"] or rule["dropped"] else 5
    if a.cmd == "export-forms":
        print(json.dumps(export_forms(read_items(Path(a.items_dir)), Path(a.out), cfg["item_salt"] + ":forms")))
        return 0
    run_dir = Path(a.run_dir)
    rdir = run_dir / "review" / a.round
    ledger = JudgeLedger(run_dir / "review" / "judge_ledger.jsonl")
    if a.cmd == "agreement":
        from .agreement import agreement_report

        A, B = rdir / "verdicts_primary_r0.jsonl", rdir / "verdicts_second_r0.jsonl"
        ag = cfg["agreement"]
        rep = {"inter_judge": agreement_report(a.kind, _ok_verdicts(A), _ok_verdicts(B), draws=ag["bootstrap_draws"],
                                               seed=ag["seed"], low_alpha=ag["low_reliability_alpha"])}
        for role in ("primary", "second"):
            r1 = rdir / f"verdicts_{role}_r1.jsonl"
            if r1.exists():
                r0 = _ok_verdicts(rdir / f"verdicts_{role}_r0.jsonl")
                rep[f"test_retest_{role}"] = agreement_report(a.kind, r0, _ok_verdicts(r1), draws=ag["bootstrap_draws"],
                                                              seed=ag["seed"], low_alpha=ag["low_reliability_alpha"])
        (rdir / "agreement.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({"n_items": rep["inter_judge"]["n_items"], "path": str(rdir / "agreement.json")}))
        return 0
    _need_creds()
    items = read_items(Path(a.items_dir))
    tr = AnthropicTransport()
    if a.cmd == "judge":
        if a.retest == 1:
            first = [r for r in ledger.records() if r["event"] == "batch_created" and r.get("role") == a.role
                     and r.get("retest") == 0]
            if first and first[0]["ts"][:10] == time.strftime("%Y-%m-%d", time.gmtime()):
                print("retest must run on a different UTC day than the first judgement", file=sys.stderr)
                return 6
            keep = set(sample_retest([it.item_id for it in items], cfg["retest"]["fraction"], cfg["item_salt"]))
            items = [it for it in items if it.item_id in keep]
        out = run_round(items, a.role, cfg, tr, ledger, retest=a.retest)
        try:
            p = freeze_round(rdir, a.role, a.retest, out, cfg)
        except ReviewRoundFrozen as e:
            print(str(e), file=sys.stderr)
            return 7
        counts: dict[str, int] = {}
        for o in out.values():
            counts[o["status"]] = counts.get(o["status"], 0) + 1
        print(json.dumps({"verdicts": str(p), "status_counts": counts}))
        return 0
    # adjudicate
    A = _verdicts(rdir / "verdicts_primary_r0.jsonl")
    B = _verdicts(rdir / "verdicts_second_r0.jsonl")
    by_id = {it.item_id: it for it in items}
    need, reasons = {}, {}
    for iid, it in by_id.items():
        va, vb = A.get(iid, {}), B.get(iid, {})
        if va.get("status") == "ok" and vb.get("status") == "ok":
            why = needs_adjudication(it.kind, va["verdict"], vb["verdict"], cfg)
            if why:
                need[iid], reasons[iid] = (va["verdict"], vb["verdict"]), why
    sel = [by_id[i] for i in sorted(need)]
    out = run_round(sel, "adjudicator", cfg, tr, ledger, adjudicate=need) if sel else {}
    try:
        freeze_round(rdir, "adjudicator", 0, out, cfg)
    except ReviewRoundFrozen as e:
        print(str(e), file=sys.stderr)
        return 7
    final = {}
    for iid, it in by_id.items():
        va = A.get(iid, {}).get("verdict") if A.get(iid, {}).get("status") == "ok" else None
        vb = B.get(iid, {}).get("verdict") if B.get(iid, {}).get("status") == "ok" else None
        adj = out.get(iid, {}).get("verdict")
        status = ("both" if va and vb else "single_judge" if (va or vb) else "unassessable_by_judge")
        final[iid] = {"judges": status, "adjudication_reasons": reasons.get(iid, []),
                      **{m: combine(it.kind, va, vb, adj, m) for m in
                         ("adjudicated", "primary_only", "second_only", "conservative")}}
    (rdir / "combined.json").write_text(json.dumps(final, indent=1, sort_keys=True))
    print(json.dumps({"n_items": len(final), "n_adjudicated": len(sel), "path": str(rdir / "combined.json")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
