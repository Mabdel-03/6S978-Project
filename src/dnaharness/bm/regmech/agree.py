"""Harbor-vs-batch agreement (plan D3): for the overlapping cell, a Harbor run and a native-batch run over the
same tasks must agree 100% on render SHA, prompt fingerprint, effective seed and effective decoding, per
(task_name, attempt_index, served model). Outputs are NOT compared: batched numerics may differ, even under greedy decoding.

    python -m dnaharness.bm.regmech.cli agree --harbor-run <run_id> --batch-run <run_id>
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

from .planner import runs_root

DECODING_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "enable_thinking")


def _harbor_rows(run_id: str) -> Dict[Tuple[str, int, str], dict]:
    man = json.loads((runs_root() / run_id / "run_manifest.json").read_text())
    out = {}
    for j in man["jobs"]:
        if not j.get("job_dir"):
            continue
        for rp in Path(j["job_dir"]).glob("*__*/agent/regmech_run.json"):
            m = json.loads(rp.read_text())
            if m.get("status") != "completed":
                continue
            out[(m["task_name"], int(m["attempt_index"]), m.get("model"))] = {
                "render_sha256": m.get("render_sha256"), "seed": (m.get("dnaharness") or {}).get("seed"),
                "fingerprint": (m.get("dnaharness") or {}).get("prompt_fingerprint"),
                "decoding": {k: ((m.get("dnaharness") or {}).get("decoding") or {}).get(k) for k in DECODING_KEYS},
                "model": m.get("model")}
    return out


def _batch_rows(run_id: str) -> Dict[Tuple[str, int, str], dict]:
    out = {}
    for p in (runs_root() / run_id / "batch").glob("*/answers.jsonl"):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            blk = b.get("dnaharness") or {}
            out[(b["task_name"], int(b["attempt_index"]), b.get("model"))] = {
                "render_sha256": b.get("render_sha256"), "seed": blk.get("seed"),
                "fingerprint": blk.get("prompt_fingerprint"),
                "decoding": {k: (blk.get("decoding") or {}).get(k) for k in DECODING_KEYS}, "model": b.get("model")}
    return out


def agree(harbor_run: str, batch_run: str) -> dict:
    h, b = _harbor_rows(harbor_run), _batch_rows(batch_run)
    keys = sorted(set(h) & set(b))
    fields = ("render_sha256", "fingerprint", "seed", "decoding")
    eq = {f: sum(h[k][f] == b[k][f] for k in keys) for f in fields}
    bad = [{"task_name": k[0], "attempt_index": k[1], "model": k[2], **{f: (h[k][f], b[k][f]) for f in fields if h[k][f] != b[k][f]}}
           for k in keys if any(h[k][f] != b[k][f] for f in fields)]
    n = len(keys)
    return {"harbor_run": harbor_run, "batch_run": batch_run, "n_overlap": n, "n_harbor": len(h), "n_batch": len(b),
            "equal": eq, "rates": {f: (eq[f] / n if n else None) for f in fields},
            "passed": bool(n) and all(eq[f] == n for f in fields), "mismatches": bad[:20]}
