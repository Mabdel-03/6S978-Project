"""G5 chat-template parity for text systems (CPU only; spec §11 "official-example parity", plan "Qwen template").

For a sample of a run's ledgered chat requests, the exact prompt is re-rendered from the public episode the way the
engine renders it (``prompting.render`` + the declared ``system_role`` merge), then tokenized with the checkpoint's
OWN chat template (``AutoTokenizer.apply_chat_template`` from the locked snapshot, ``add_generation_prompt=True`` and
the declared ``chat_template_kwargs`` such as ``enable_thinking``). The count must equal the ``prompt_tokens`` the
vLLM server reported for that request. Equality on every sampled request (several families) is evidence that the
served prompt is the official template applied to the declared messages; any difference fails the check and lists
the request. Sampling is a salted hash of the request id (outcome-blind), stratified by family.

    python -m perturb_eval.models.template_parity --root $PE --run RUN --system S [--n 40] --out OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

SALT = "pe-template-parity-v1"


def _requests(run_dir: Path, system: str) -> list[dict[str, Any]]:
    from .manifest import system_config_sha256

    cur = system_config_sha256(system, "vllm-chat")
    out = []
    for p in sorted((run_dir / "predict").glob(f"{system}.*.json")):
        if p.name.endswith(".requests.jsonl"):
            continue
        summ = json.loads(p.read_text())
        if summ.get("system_config_sha256") != cur:
            continue
        rq = p.with_name(p.name[:-5] + ".requests.jsonl")
        if rq.exists():
            out += [json.loads(x) for x in rq.read_text().splitlines() if x.strip()]
    return out


def _ledger(run_dir: Path, system: str) -> dict[str, dict[str, Any]]:
    led: dict[str, dict[str, Any]] = {}
    for p in sorted((run_dir / "ledger" / system).glob("*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                led[d["request_id"]] = d
    return led


def sample(reqs: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    by: dict[str, list] = defaultdict(list)
    for r in reqs:
        by[r["family"]].append(r)
    fams = sorted(by)
    per = max(1, n // max(1, len(fams)))
    out = []
    for f in fams:
        rs = sorted(by[f], key=lambda r: hashlib.sha256(f"{SALT}|{r['request_id']}".encode()).hexdigest())
        out += rs[:per]
    return out


def check(root: Path, run_id: str, system: str, n: int = 40) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from ..schemas.episode import Episode
    from .manifest import serve_spec, serving
    from .prompting import PublicAssets, render

    run_dir = root / "runs" / run_id
    srv = serving()["chat_systems"][system]
    path = serve_spec(system)["path"]
    # a request the server refused before prefill (DR-045 context_overflow) has no served prompt count to compare
    reqs = [r for r in _requests(run_dir, system) if r.get("served_from") == "generated"
            and r.get("code") != "context_overflow"]
    led = _ledger(run_dir, system)
    picked = [r for r in sample(reqs, n) if r["request_id"] in led]
    eps: dict[str, dict] = {}
    for fam in sorted({r["family"] for r in picked}):
        want = {r["episode_id"] for r in picked if r["family"] == fam}
        with open(root / "derived" / "tasks" / "v0.1.0" / fam / "public" / "episodes.jsonl") as f:
            for line in f:
                e = json.loads(line)
                if e["episode_id"] in want:
                    eps[e["episode_id"]] = e
    assets = PublicAssets(root / "derived" / "public_assets" / "v0.1.0")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    kw = dict(srv.get("chat_template_kwargs") or {})
    rows = []
    for r in picked:
        ep = Episode.model_validate(eps[r["episode_id"]])
        msgs = render(ep, assets)
        if srv.get("system_role") == "merge_into_first_user":
            msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **kw)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        served = (led[r["request_id"]].get("response") or {}).get("usage", {}).get("prompt_tokens")
        rows.append({"request_id": r["request_id"], "family": r["family"], "hf_template_tokens": len(ids),
                     "served_prompt_tokens": served, "equal": served == len(ids)})
    n_eq = sum(x["equal"] for x in rows)
    return {"system": system, "run_id": run_id, "snapshot": str(path), "chat_template_kwargs": kw,
            "system_role": srv.get("system_role"), "n": len(rows), "n_equal": n_eq,
            "families": sorted({x["family"] for x in rows}),
            "verdict": "pass" if rows and n_eq == len(rows) else "fail",
            "mismatches": [x for x in rows if not x["equal"]][:20], "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--system", action="append", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    res = {s: check(Path(a.root), a.run, s, a.n) for s in a.system}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    for s, v in res.items():
        print(f"[template-parity] {s}: {v['verdict']} {v['n_equal']}/{v['n']} families={v['families']}")
    return 0 if all(v["verdict"] == "pass" for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
