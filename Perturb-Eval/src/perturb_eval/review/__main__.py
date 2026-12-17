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
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .judge import (JudgeCreditsExhausted, JudgeLedger, ReviewRoundFrozen, combine, credentials_status, freeze_round,
                    load_config, make_transport, needs_adjudication, rubric_sha256, run_round, sample_retest)

EXIT_BLOCKED = 4


def _verdicts(p: Path) -> dict[str, dict]:
    return {r["item_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def _need_creds(cfg: dict) -> None:
    st = credentials_status(cfg)
    if st["status"] != "present":
        print(json.dumps(st))
        raise SystemExit(EXIT_BLOCKED)


def _ok_verdicts(p: Path) -> dict[str, dict]:
    return {k: v["verdict"] for k, v in _verdicts(p).items() if v["status"] == "ok"}


def retest_too_early(records: Iterable[dict], role: str, keep: set[str], min_days: int,
                     now: float | None = None) -> str | None:
    """Why a retest may not start yet, or None. Each retested item's first verdict must be at least ``min_days`` x 24 h
    old (DR-059). The G7 rule compared UTC dates only, so its retests ran 1-3 h after the first pass."""
    last = max((r["ts"] for r in records if r["event"] == "outcome" and r.get("role") == role
                and r.get("retest") == 0 and r.get("item_id") in keep), default=None)
    if last is None:
        return f"no first-pass verdict of the {role} judge for any retest item"
    age = (time.time() if now is None else now) - datetime.fromisoformat(last.replace("Z", "+00:00")).timestamp()
    if age < min_days * 86400:
        return f"retest must start {24 * min_days} h after the first verdicts; the newest is {age / 3600:.1f} h old"
    return None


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
        p.add_argument("--mode", choices=["batch", "sync"], default="batch",
                       help="sync: same request bodies through the Messages endpoint (DR-050 amendment)")
        p.add_argument("--concurrency", type=int, default=8, help="sync requests in flight")
        p.add_argument("--batch-chunk", type=int, default=None,
                       help="batch mode: at most N requests per batch, each collected before the next is submitted")
        p.add_argument("--abandon-open-batches", metavar="REASON", default=None,
                       help="mark this role's open batches abandoned (never used) and re-issue their requests")
        if name == "judge":
            p.add_argument("--role", choices=["primary", "second"], required=True)
            p.add_argument("--retest", type=int, default=0, choices=[0, 1])
    p = sub.add_parser("agreement")
    p.add_argument("--items-dir", required=True, help="items of the round: kind filter and episode clusters")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--round", required=True)
    p.add_argument("--kind", choices=["mechanism", "interpretation"], required=True)
    p = sub.add_parser("battery-items")
    p.add_argument("--release", required=True, help="release dir holding public/ and private/ M01 (and M02)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("battery-eval")
    p.add_argument("--items-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--round", required=True)
    p = sub.add_parser("ibattery-items", help="DR-059: anchors for the interpretation rubric")
    p.add_argument("--root", default="/orcd/compute/bcs/001/mabdel03/perturb-eval")
    p.add_argument("--legacy", default="v0.1.0-legacy-r2", help="release holding I01")
    p.add_argument("--core", default="v0.1.0-core-a-r2", help="release holding I02")
    p.add_argument("--out", required=True)
    p = sub.add_parser("ibattery-eval")
    p.add_argument("--items-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--round", required=True)
    p = sub.add_parser("collect-final", help="DR-059: the G9 final run's judge items, one directory per tier")
    p.add_argument("--root", default="/orcd/compute/bcs/001/mabdel03/perturb-eval")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("collect-items")
    p.add_argument("--root", default="/orcd/compute/bcs/001/mabdel03/perturb-eval")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--systems", nargs="*")
    p.add_argument("--families", nargs="+", default=["M01", "I02"])
    p.add_argument("--out", required=True)
    p = sub.add_parser("review-refs")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--root", default="/orcd/compute/bcs/001/mabdel03/perturb-eval")
    p = sub.add_parser("cost")
    p.add_argument("--run-dir", required=True)
    p = sub.add_parser("export-forms")
    p.add_argument("--items-dir", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = load_config()

    if a.cmd == "status":
        print(json.dumps({"credentials": credentials_status(cfg), "config_sha256": cfg["_sha256"],
                          "transport": cfg.get("transport", {}).get("kind", "anthropic"),
                          "rubric_sha256": {k: rubric_sha256(k) for k in ("mechanism", "interpretation")},
                          "judges": {r: cfg["judges"][r]["model"] for r in cfg["judges"]}}, indent=1))
        return 0
    if a.cmd == "preflight":
        items = read_items(Path(a.items_dir), with_meta=True)
        fn = None
        if not a.offline and cfg.get("transport", {}).get("kind", "anthropic") == "anthropic":
            _need_creds(cfg)  # only the official API counts tokens; OpenRouter has no endpoint (estimate, flagged)
            fn = make_transport(cfg).count_tokens
        rep = project_cost(items, a.roles, cfg, fn)
        kept, rule = enforce_budget(items, rep["projected_usd_total"], float(cfg["cost"]["max_usd"]))
        rep["budget_rule"] = rule
        print(json.dumps(rep, indent=1))
        return 0 if rep["within_budget"] or rule["dropped"] else 5
    if a.cmd == "battery-items":
        from .battery import build_battery
        from .items import write_items

        items, exps = build_battery(Path(a.release), cfg)
        rep = write_items(Path(a.out), items)
        ep = Path(a.out) / "battery_expectations.private.jsonl"
        ep.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in exps))
        counts: dict[str, int] = {}
        for e in exps:
            counts[e["battery"]] = counts.get(e["battery"], 0) + 1
        print(json.dumps({**rep, "by_kind": counts, "references": sorted({e["reference_id"] for e in exps})}))
        return 0
    if a.cmd == "battery-eval":
        from .battery import evaluate_round

        rdir = Path(a.run_dir) / "review" / a.round
        exps = [json.loads(x) for x in (Path(a.items_dir) / "battery_expectations.private.jsonl").read_text()
                .splitlines() if x.strip()]
        rep = evaluate_round(json.loads((rdir / "combined.json").read_text()), exps, cfg)
        (rdir / "battery.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({"gate": rep["gate"], "criteria": {k: v["passed"] for k, v in
                                                            rep["adjudicated"]["criteria"].items()}}))
        return 0 if rep["gate"] else 8
    if a.cmd == "ibattery-items":
        from .interp_battery import build
        from .items import write_items

        out, root = Path(a.out), Path(a.root)
        if (out / "items.jsonl").exists():
            print(f"{out} already holds items: a new collection is a new directory", file=sys.stderr)
            return 7
        items, exps = build(root / "releases" / a.legacy, root / "releases" / a.core,
                            root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt", cfg)
        rep = write_items(out, items)
        (out / "battery_expectations.private.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in exps))
        print(json.dumps(rep))
        return 0
    if a.cmd == "ibattery-eval":
        from .interp_battery import evaluate_round

        rdir = Path(a.run_dir) / "review" / a.round
        exps = [json.loads(x) for x in (Path(a.items_dir) / "battery_expectations.private.jsonl").read_text()
                .splitlines() if x.strip()]
        rep = evaluate_round(json.loads((rdir / "combined.json").read_text()), exps, cfg)
        (rdir / "battery.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({"gate": rep["gate"], "criteria": {k: v["passed"] for k, v in
                                                            rep["adjudicated"]["criteria"].items()}}))
        return 0 if rep["gate"] else 8
    if a.cmd == "collect-final":
        from .final_items import TIERS, collect_final
        from .items import write_items

        out, root = Path(a.out), Path(a.root)
        if out.exists():
            print(f"{out} exists: a new collection is a new directory", file=sys.stderr)
            return 7
        items, closed, rep = collect_final(root, a.run, cfg, root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
        rep["items_sha256_by_tier"] = {}
        for k in sorted(TIERS):
            w = write_items(out / f"tier{k}", [i for i in items if i.meta["tier"] == k])
            rep["items_sha256_by_tier"][str(k)] = w["items_sha256"]
        (out / "closed_without_judge.private.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in closed))
        (out / "collect.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({k: rep[k] for k in ("n_planned", "n_items", "n_closed_without_judge", "items_by_tier",
                                              "items_sha256_by_tier")}))
        return 0
    if a.cmd == "collect-items":
        from .collect import collect
        from .items import write_items

        out = Path(a.out)
        if (out / "items.jsonl").exists():
            print(f"{out} already holds items: a new collection is a new directory", file=sys.stderr)
            return 7
        items, nj, rep = collect(Path(a.root), a.runs, a.systems or None, cfg,
                                 Path(a.root) / "raw" / "REF_HGNC" / "hgnc_complete_set.txt", tuple(a.families))
        rep.update(write_items(out, items))
        (out / "not_judged.private.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in nj))
        (out / "collect.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({k: rep[k] for k in ("n_items", "n_not_judged", "items_sha256")}))
        return 0
    if a.cmd == "review-refs":
        from .refreview import OVERLAY, run as review_refs

        if OVERLAY.exists():
            print(f"{OVERLAY} exists: the reference review is frozen (a re-review is a new overlay version)",
                  file=sys.stderr)
            return 7
        _need_creds(cfg)
        ov = review_refs(cfg, make_transport(cfg), Path(a.run_dir),
                         Path(a.root) / cfg["reference_reviewer"]["sources"]["cache"])
        summ = {rid: {s: sum(1 for v in r["effective_status"].values() if v == s)
                      for s in ("llm_reviewed", "unassessable")} for rid, r in ov["references"].items()}
        print(json.dumps({"overlay": str(OVERLAY), "overlay_sha256": ov["overlay_sha256"], "by_reference": summ}))
        return 0
    if a.cmd == "cost":
        led = JudgeLedger(Path(a.run_dir) / "review" / "judge_ledger.jsonl")
        tot: dict[str, dict] = {}
        batch_usd: dict[str, float] = {}
        for r in led.records():
            if r["event"] == "batch_collected":  # OpenRouter batches report cost per batch, not per result
                c = ((r.get("counts") or {}).get("usage") or {}).get("cost")
                if c is not None:
                    batch_usd[r["role"]] = batch_usd.get(r["role"], 0.0) + float(c)
                continue
            if r["event"] != "result" or not (r["result"].get("message") or {}).get("usage"):
                continue
            u = r["result"]["message"]["usage"]
            t = tot.setdefault(r["role"], {"n": 0, "usd": 0.0, "input": 0, "cache_read": 0, "cache_write": 0,
                                           "output": 0, "usd_missing": 0})
            t["n"] += 1
            if u.get("cost") is None:
                t["usd_missing"] += 1
            t["usd"] += float(u.get("cost") or 0.0)
            t["input"] += int(u.get("input_tokens") or 0)
            t["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
            t["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)
            t["output"] += int(u.get("output_tokens") or 0)
        for role, usd in batch_usd.items():
            tot.setdefault(role, {"n": 0, "usd": 0.0, "usd_missing": 0})["usd"] += usd
        print(json.dumps({"by_role": tot, "batch_usd": batch_usd,
                          "usd_total": round(sum(t["usd"] for t in tot.values()), 4)}, indent=1))
        return 0
    if a.cmd == "export-forms":
        print(json.dumps(export_forms(read_items(Path(a.items_dir)), Path(a.out), cfg["item_salt"] + ":forms")))
        return 0
    run_dir = Path(a.run_dir)
    rdir = run_dir / "review" / a.round
    ledger = JudgeLedger(run_dir / "review" / "judge_ledger.jsonl")
    if a.cmd == "agreement":
        from .agreement import agreement_report

        kind_items = {it.item_id: it for it in read_items(Path(a.items_dir)) if it.kind == a.kind}
        clusters = {iid: it.packet_key for iid, it in kind_items.items()}  # the episode: all its answers move together

        def ok(p: Path) -> dict[str, dict]:
            return {k: v for k, v in _ok_verdicts(p).items() if k in kind_items}

        A, B = rdir / "verdicts_primary_r0.jsonl", rdir / "verdicts_second_r0.jsonl"
        ag = cfg["agreement"]
        kw = dict(draws=ag["bootstrap_draws"], seed=ag["seed"], low_alpha=ag["low_reliability_alpha"], clusters=clusters)
        rep = {"inter_judge": agreement_report(a.kind, ok(A), ok(B), **kw), "n_items_of_kind": len(kind_items)}
        for role in ("primary", "second"):
            r1 = rdir / f"verdicts_{role}_r1.jsonl"
            if r1.exists():
                rep[f"test_retest_{role}"] = agreement_report(a.kind, ok(rdir / f"verdicts_{role}_r0.jsonl"), ok(r1),
                                                              **kw)
        out = rdir / f"agreement_{a.kind}.json"
        out.write_text(json.dumps(rep, indent=1, sort_keys=True))
        print(json.dumps({"kind": a.kind, "n_items": rep["inter_judge"]["n_items"], "path": str(out)}))
        return 0
    _need_creds(cfg)
    items = read_items(Path(a.items_dir))
    tr = make_transport(cfg)
    if a.cmd == "judge":
        if a.retest == 1:
            keep = set(sample_retest([it.item_id for it in items], cfg["retest"]["fraction"], cfg["item_salt"]))
            items = [it for it in items if it.item_id in keep]
            early = retest_too_early(ledger.records(), a.role, keep, int(cfg["retest"]["min_days_apart"]))
            if early:
                print(early, file=sys.stderr)
                return 6
        try:
            out = run_round(items, a.role, cfg, tr, ledger, retest=a.retest, mode=a.mode, concurrency=a.concurrency,
                            abandon_reason=a.abandon_open_batches, batch_chunk=a.batch_chunk)
        except JudgeCreditsExhausted as e:
            print(f"blocked_insufficient_credits: {e} (round not frozen; re-run to resume)", file=sys.stderr)
            return 9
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
    try:
        out = run_round(sel, "adjudicator", cfg, tr, ledger, adjudicate=need, mode=a.mode, concurrency=a.concurrency,
                        abandon_reason=a.abandon_open_batches, batch_chunk=a.batch_chunk) if sel else {}
    except JudgeCreditsExhausted as e:
        print(f"blocked_insufficient_credits: {e} (round not frozen; re-run to resume)", file=sys.stderr)
        return 9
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
