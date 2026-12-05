"""Validate the GENERATED Harbor datasets of the OOD compositional-reasoning suite (not the code that wrote them).

    python -m dnaharness.bm.ood_validate [--families ...] [--sample 300]

Per dataset root `R/datasets/bm-<family>`:
  harbor        Harbor's own TaskConfig parses a sample of task.toml files
  layout        environment/ holds inputs.json and nothing else; tests/ holds the four verifier files
  solvable      every sampled solution/solve.sh answer scores correct under the task's own gold.json
  no_leak       no agent-visible file (instruction, inputs, task.toml, dir name) contains a protein accession, a
                variant name, an element key, `gold_b`, or the word of the gold answer as a field value
  balance       in `wt`, every rule is exactly balanced (binary families) / gold position balanced (pick families)
  handles       a handle never appears in two different items
Exits non-zero if any check fails, so it can guard a release.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from dnaharness.bm import bm_scoring
from dnaharness.bm.harbor import dataset_root

FAMILIES = ["rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood", "rulecomp-nested", "rulecomp-relational",
            "rulecomp-train-atoms", "rulecomp-train-flat",
            "mutcomp-singles", "mutcomp-k2", "mutcomp-deep", "mutcomp-train-singles", "mutcomp-train-k2",
            "regcomp-atoms", "regcomp-pairs-id", "regcomp-pairs-ood", "regcomp-triads", "regcomp-train-atoms",
            "regcomp-train-pairs", "rulecomp-leafatoms", "regcomp-leafatoms"]
UNBALANCED_BY_DESIGN = {"rulecomp-leafatoms", "regcomp-leafatoms"}    # diagnostic join sets
HANDLE = re.compile(r"<[A-Z]+:[0-9a-f]{16}>")
ACCESSION = re.compile(r"\b(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")


def validate(family: str, sample: int, seed: int = 0) -> dict:
    root = dataset_root(family)
    out = {"family": family, "ok": True, "checks": {}}
    if not root.exists():
        out["ok"] = False
        out["checks"]["exists"] = f"missing {root}"
        return out
    idx = [json.loads(l) for l in open(root / "_meta" / "index.jsonl") if l.strip()]
    by_name = {r["task_name"]: r for r in idx}
    conds = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "_meta")
    dirs = [d for c in conds for d in (root / c).iterdir() if d.is_dir()]
    rng = random.Random(seed)
    pick = rng.sample(dirs, min(sample, len(dirs)))
    fails = defaultdict(list)
    try:
        from harbor.models.task.config import TaskConfig
    except Exception:                                    # harbor not importable here: report, do not pass
        TaskConfig = None
    for d in pick:
        meta = by_name.get(d.name)
        if meta is None:
            fails["index"].append(d.name)
            continue
        if TaskConfig is not None:
            try:
                TaskConfig.model_validate(tomllib.loads((d / "task.toml").read_text()))
            except Exception as e:
                fails["harbor"].append(f"{d.name}: {e}"[:200])
        env = sorted(p.name for p in (d / "environment").iterdir())
        if env != ["inputs.json"]:
            fails["layout"].append(f"{d.name}: environment has {env}")
        tests = sorted(p.name for p in (d / "tests").iterdir())
        if tests != ["bm_scoring.py", "gold.json", "score.py", "test.sh"]:
            fails["layout"].append(f"{d.name}: tests has {tests}")
        gold = json.loads((d / "tests" / "gold.json").read_text())
        sol = (d / "solution" / "solve.sh").read_text().split("EOF_ANSWER")[1].strip()
        if not bm_scoring.score(sol, gold).get("correct"):
            fails["solvable"].append(d.name)
        visible = ((d / "instruction.md").read_text() + (d / "environment" / "inputs.json").read_text()
                   + (d / "task.toml").read_text() + d.name)
        secrets = set()
        for k in ("protein_a", "protein_b", "winner", "loser", "swap_donor", "partner", "unit"):
            v = meta.get(k)
            if isinstance(v, str) and len(v) >= 5:
                secrets |= set(v.split("+"))
        for k in ("cand_ids", "elements", "shown"):
            for v in meta.get(k) or []:
                if isinstance(v, str) and len(v) >= 5:
                    secrets.add(v)
        hit = [s for s in secrets if s in visible]
        if hit:
            fails["no_leak"].append(f"{d.name}: {hit[:3]}")
        inputs = json.loads((d / "environment" / "inputs.json").read_text())
        if "gold_b" in json.dumps(inputs) or "leaf_values" in json.dumps(inputs):
            fails["no_leak"].append(f"{d.name}: host-only field in inputs")
    # balance, from the whole index of the reference condition
    wt = [r for r in idx if r["condition"] == "wt"]
    if family in UNBALANCED_BY_DESIGN:
        acc = sum(1 for r in wt if r["gold"]["answer"] == "accept") / max(1, len(wt))
        out["checks"]["balance"] = {"accept_rate": round(acc, 4), "note": "unbalanced by design (diagnostic)"}
    elif wt and wt[0]["gold"]["scorer"] == "binary":
        per_rule = defaultdict(Counter)
        for r in wt:
            per_rule[r["rule_id"]][r["gold"]["answer"]] += 1
        bad = [rid for rid, c in per_rule.items() if c["accept"] != c["reject"]]
        acc = sum(1 for r in wt if r["gold"]["answer"] == "accept") / len(wt)
        out["checks"]["balance"] = {"accept_rate": round(acc, 4), "n_rules": len(per_rule), "unbalanced_rules": len(bad)}
        if bad:
            fails["balance"].append(f"{len(bad)} rules unbalanced")
    elif wt:
        pos0 = sum(1 for r in wt if r.get("answer_slot") == 0) / len(wt)
        out["checks"]["balance"] = {"gold_at_pos0": round(pos0, 4)}
        if abs(pos0 - 0.5) > 0.02:
            fails["balance"].append(f"gold_at_pos0 {pos0:.3f}")
    # handles: never shared across items (read from the payload map, which every handle of every task is in)
    owner = {}
    for d in pick:
        meta = by_name.get(d.name)
        if meta is None:
            continue
        for h in HANDLE.findall((d / "environment" / "inputs.json").read_text()):
            if h in owner and owner[h] != meta["item_id"]:
                fails["handles"].append(h)
            owner[h] = meta["item_id"]
    out["checks"].update({"n_tasks": len(dirs), "n_index": len(idx), "conditions": conds, "sampled": len(pick),
                          "harbor_validated": TaskConfig is not None})
    if len(dirs) != len(idx):
        fails["index"].append(f"{len(dirs)} task dirs vs {len(idx)} index rows")
    out["failures"] = {k: v[:5] for k, v in fails.items()}
    out["ok"] = not fails and TaskConfig is not None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--out", default="results/bm/ood_suite/validate.json")
    a = ap.parse_args(argv)
    res = [validate(f, a.sample) for f in a.families]
    for r in res:
        c = r["checks"]
        print(f"[validate] {'PASS' if r['ok'] else 'FAIL'} {r['family']:<22} tasks {c.get('n_tasks', 0):>7} "
              f"index {c.get('n_index', 0):>7}  conds {c.get('conditions')}  balance {c.get('balance')}  "
              f"{r['failures'] if not r['ok'] else ''}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if all(r["ok"] for r in res) else 1)


if __name__ == "__main__":
    main()
