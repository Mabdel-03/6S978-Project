"""Convert native-arm answers (bm_runs/prot2text/prot2text-v2/<condition>/answers.jsonl) into BioMirage's
generation-file format, so the driver's own scorers (score_A.py, score_B.py, analyze.py) run unchanged.

    python -m dnaharness.bm.families.prot2text.export      # -> biomirage/.../runs/{genA,genB}/generations_shard00of01.jsonl

Each answers row is mapped back to its BioMirage request_id through the task index (_meta/index.jsonl).
"""
from __future__ import annotations

import json
from collections import Counter

from dnaharness.bm.families.prot2text import BIOMIRAGE, RUNS
from dnaharness.bm.harbor import dataset_root


def load_index():
    out = {}
    for line in open(dataset_root("prot2text") / "_meta" / "index.jsonl"):
        if line.strip():
            d = json.loads(line)
            out[d["task_name"]] = d
    return out


def export():
    idx = load_index()
    files = {"A": [], "B": []}
    n = Counter()
    seen = set()
    for p in sorted(RUNS.glob("*/answers*.jsonl")):      # answers.jsonl and per-worker answers.<tag>.jsonl
        for line in open(p):
            if not line.strip():
                continue
            a = json.loads(line)
            if a["task_name"] in seen:
                continue
            seen.add(a["task_name"])
            ix = idx[a["task_name"]]
            m = a.get("meta") or {}
            rec = {"request_id": ix["request_id"], "generation": a["answer"] or "",
                   "n_new_tokens": m.get("n_new_tokens"), "ended_with_eos": m.get("ended_with_eos"),
                   "prompt_len": m.get("prompt_len"), "protein_len": m.get("protein_len"),
                   "prompt_sha": m.get("prompt_sha"), "batch_size": m.get("batch_size"),
                   "task_name": a["task_name"]}
            files["B" if "pair_id" in ix else "A"].append(rec)
            n[ix["condition"]] += 1
    for k, rows in files.items():
        d = BIOMIRAGE / "runs" / f"gen{k}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "generations_shard00of01.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(dict(n), flush=True)
    return dict(n)


if __name__ == "__main__":
    export()
