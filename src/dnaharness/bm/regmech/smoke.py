"""RegMech smoke gate (M1, spec 24.1): passes only if, for the collected run,
  * every oracle trial: reward 1, valid parse, host == sandbox;
  * every nop trial: explicitly zero (parse absent, completed 0);
  * every probe trial: all isolation checks true (raw-socket egress is informational);
  * every regmech_direct trial (mock or real gateway): completed, valid or partial parse, host == sandbox,
    seed / slots / policy checks true (no serving mismatch);
  * the ledger is fully accounted for (no missing, nothing outside the ledger).

real=True (T-HARBOR-10, real checkpoints): a parse failure is a MODEL outcome (G6 measures it), not a plumbing
failure, so it is reported per (model, condition) with truncation (finish_reason == "length" or cut inside <think>)
instead of failing the gate; execution, host == sandbox and the serving checks stay hard requirements.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .collect import collect_run


def smoke_gate(run_id: str, real: bool = False) -> dict:
    res = collect_run(run_id)
    fails: List[str] = []
    probes = 0
    cells: dict = {}
    for t in res["trials"]:
        lab, arm = t.get("agent_label") or "", t.get("adapter_id")
        tag = f"{lab} {t['condition_id']} {t['task_name']}"
        if t["execution_status"] == "missing":
            fails.append(f"missing: {tag}")
            continue
        if arm == "oracle":
            if not (t["reward"] == 1.0 and t["parse_status"] == "valid" and t["host_sandbox_agree"]):
                fails.append(f"oracle not 1/valid/agree: {tag} r={t['reward']} p={t['parse_status']} "
                             f"agree={t['host_sandbox_agree']}")
        elif arm == "nop":
            if not (t["reward"] == 0.0 and t["parse_status"] == "absent" and t["host_sandbox_agree"]):
                fails.append(f"nop not explicit zero: {tag}")
        elif arm == "regmech_probe":
            probes += 1
            pj = Path(t["trial_dir"]) / "agent" / "probe.json"
            if not pj.exists():
                fails.append(f"probe wrote no probe.json: {tag}")
                continue
            checks = json.loads(pj.read_text())["checks"]
            bad = [k for k, v in checks.items() if not v]
            if bad:
                fails.append(f"probe failed {bad}: {tag}")
        elif arm == "regmech_direct":
            cs = t.get("component_scores") or {}
            c = cells.setdefault(f"{t.get('model_id')}|{t['condition_id']}",
                                 {"n": 0, "parse_ok": 0, "length": 0, "cut_in_think": 0, "reward_sum": 0.0})
            c["n"] += 1
            c["parse_ok"] += t["parse_status"] in ("valid", "partial_components")
            c["length"] += cs.get("finish_reason") == "length"
            c["cut_in_think"] += bool(cs.get("truncated_in_think"))
            c["reward_sum"] += float(t.get("reward") or 0.0)
            if t["execution_status"] != "completed":
                fails.append(f"direct not completed ({t['execution_status']}): {tag}")
            elif t["parse_status"] not in ("valid", "partial_components") and not real:
                fails.append(f"direct parse {t['parse_status']}: {tag}")
            if not t.get("host_sandbox_agree"):
                fails.append(f"direct host != sandbox: {tag}")
            if cs.get("serving_mismatch") or not cs.get("serving_checks"):
                fails.append(f"direct serving mismatch {cs.get('serving_checks')}: {tag}")
    s = res["summary"]
    if s["n_not_in_ledger"]:
        fails.append(f"{s['n_not_in_ledger']} trials outside the ledger")
    out = {"run_id": run_id, "passed": not fails, "real": real, "n_trials": len(res["trials"]), "n_probe": probes,
           "failures": fails[:50], "n_failures": len(fails), "summary": s,
           "direct_cells": {k: {**v, "mean_reward": round(v["reward_sum"] / max(v["n"], 1), 4)}
                            for k, v in sorted(cells.items())}}
    return out
