"""Predict phase of predict-then-package (plan; DR-003).

A GPU job runs ``perturb-eval run predict`` against a locally served model. Every planned (episode, draw) goes through
the SAME front-end core the Harbor agent later talks to, so each response is ledgered under the request id the agent
will recompute (run, system config, manifest, public episode, view, draw); the Harbor phase then replays it on CPU.

Before the first request (hard stops, exit 3):
* the served snapshot equals its lock (``models.manifest.verify_snapshot``);
* the server serves exactly the declared model path and context length (``/v1/models``).

The live audit (2% of every run, selected from the request id by the agent's own selector) is executed HERE, on the
GPU, right after the ledgered pass: the selected requests are re-generated with ``bypass_ledger`` and the comparison
is written to ``audit/``. The CPU Harbor phase then runs with ``live_audit_fraction = 0`` and replays everything.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..hashing import derived_seed, live_audit_selected, request_id as compute_request_id, sha256_bytes, sha256_obj
from ..schemas.episode import Episode
from ..schemas.service import PROTOCOL_VERSION, ServiceRequest


class ServedConfigMismatch(RuntimeError):
    """The running server is not the declared one (hard stop)."""


@dataclass
class PlanItem:
    episode: Episode
    episode_sha256: str
    draw_index: int
    family: str


def in_partitions(meta: dict[str, Any], partitions: Iterable[str]) -> bool:
    """P03/P07/P08 meta carry one ``partition`` per profile row; P04/P05 carry ``membership`` {profile: partition}
    (one episode per condition): such an episode is in a partition when any profile puts it there."""
    want = set(partitions)
    if "partition" not in meta and "membership" in meta:
        return bool(want & set((meta.get("membership") or {}).values()))
    return meta.get("partition") in want


def profile_partition(meta: dict[str, Any], profile: str) -> str | None:
    """The partition an episode occupies under one split profile, or None if that profile does not contain it."""
    if meta.get("profile") == profile:
        return meta.get("partition")
    return (meta.get("membership") or {}).get(profile)


def profile_scope_violations(metas: Iterable[dict[str, Any]], profile: str,
                             partitions: Iterable[str] | None = None) -> list[str]:
    """Episode ids outside ``profile`` (or, with ``partitions``, outside those partitions under that profile)."""
    want = set(partitions) if partitions else None
    out = []
    for m in metas:
        part = profile_partition(m, profile)
        if part is None or (want is not None and part not in want):
            out.append(m["episode_id"])
    return out


def select_episodes(task_root: Path, family: str, partitions: Iterable[str] | None = None,
                    views: Iterable[str] | None = None, limit: int | None = None, sample_seed: int = 0,
                    episode_ids: set[str] | None = None) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(public episode, meta) pairs of one family, filtered by partition/view, optional seeded sample."""
    d = task_root / family
    metas = {m["episode_id"]: m for m in map(json.loads, (d / "index" / "meta.jsonl").read_text().splitlines())}
    out = []
    with open(d / "public" / "episodes.jsonl") as f:
        for line in f:
            ep = json.loads(line)
            if episode_ids is not None and ep["episode_id"] not in episode_ids:
                continue  # before the meta lookup: an unselected family may be mid-rebuild (DR-045)
            m = metas[ep["episode_id"]]
            if partitions and not in_partitions(m, partitions):
                continue
            if views and m.get("view") not in set(views):
                continue
            out.append((ep, m))
    if limit is not None and len(out) > limit:
        rng = random.Random(f"pe-predict-sample|{family}|{sample_seed}")
        out = sorted(rng.sample(out, limit), key=lambda x: x[0]["episode_id"])
    return out


def build_request(item: PlanItem, *, run_id: str, system_id: str, system_config_sha256: str,
                  model_manifest_sha256: str, view: str, max_generated_tokens: int, timeout_s: float,
                  bypass_ledger: bool = False) -> ServiceRequest:
    from ..harbor.render import render_instruction

    rid = compute_request_id(run_id=run_id, system_config_sha256=system_config_sha256,
                             model_manifest_sha256=model_manifest_sha256, episode_public_sha256=item.episode_sha256,
                             view=view, draw_index=item.draw_index)
    return ServiceRequest.model_validate({
        "protocol_version": PROTOCOL_VERSION, "request_id": rid, "run_id": run_id,
        "episode_public_hash": item.episode_sha256, "system_id": system_id,
        "model_manifest_hash": model_manifest_sha256, "episode": item.episode.model_dump(mode="json"),
        "instruction_sha256": sha256_bytes(render_instruction(item.episode).encode("utf-8")),
        "budget": {"max_generated_tokens": max_generated_tokens, "max_calls": 1, "max_profile_draws": 1,
                   "timeout_s": timeout_s},
        "seed": derived_seed(item.episode.episode_id, item.draw_index), "draw_index": item.draw_index,
        "view": view, "profile_handles": [], "replay_only": False, "bypass_ledger": bypass_ledger})


def check_served(base_url: str, api_key: str, served_model: str, snapshot: str, max_model_len: int) -> dict[str, Any]:
    import urllib.request

    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers={"authorization": f"Bearer {api_key}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=60) as r:
        j = json.loads(r.read())
    models = {m["id"]: m for m in j.get("data", [])}
    if set(models) != {served_model}:
        raise ServedConfigMismatch(f"server lists {sorted(models)}, declared {served_model}")
    m = models[served_model]
    problems = []
    if str(m.get("root")) != str(snapshot):
        problems.append(f"root {m.get('root')} != lock snapshot {snapshot}")
    if m.get("max_model_len") is not None and int(m["max_model_len"]) != int(max_model_len):
        problems.append(f"max_model_len {m.get('max_model_len')} != declared {max_model_len}")
    if problems:
        raise ServedConfigMismatch("; ".join(problems))
    return m


def run_plan(core, items: list[PlanItem], *, run_id: str, system_id: str, system_config_sha256: str,
             model_manifest_sha256: str, view: str, max_generated_tokens: int, timeout_s: float,
             concurrency: int, audit_fraction: float, log=print) -> dict[str, Any]:
    """Generate (or reuse from the ledger) every planned request, then the live audit. Returns a summary."""
    reqs = [build_request(it, run_id=run_id, system_id=system_id, system_config_sha256=system_config_sha256,
                          model_manifest_sha256=model_manifest_sha256, view=view,
                          max_generated_tokens=max_generated_tokens, timeout_s=timeout_s) for it in items]
    fam_of = {r.request_id: it.family for r, it in zip(reqs, items)}
    per_request: list[dict[str, Any]] = []  # every planned request's outcome (packaging reads it: skips vs infra)
    status: Counter = Counter()
    by_family: dict[str, Counter] = {}
    codes: Counter = Counter()
    tokens = Counter()
    served: Counter = Counter()
    t0 = time.monotonic()
    done = 0

    def one(req):
        return req, core.handle(req)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one, r) for r in reqs]
        for f in as_completed(futs):
            req, resp = f.result()
            st = resp["status"]
            per_request.append({"request_id": req.request_id, "episode_id": req.episode.episode_id,
                                "family": fam_of[req.request_id], "draw_index": req.draw_index, "status": st,
                                "code": resp.get("error_code") or (resp.get("failure") or {}).get("code"),
                                "served_from": resp.get("served_from"),
                                **({"detail": str(resp.get("detail") or "")[:500]} if st == "service_error" else {})})
            status[st] += 1
            by_family.setdefault(fam_of[req.request_id], Counter())[st] += 1
            served[resp.get("served_from", "n/a")] += 1
            if st == "service_error":
                codes[f"service_error:{resp.get('error_code')}"] += 1
            elif resp.get("failure"):
                codes[f"{st}:{resp['failure']['code']}"] += 1
            u = resp.get("usage") or {}
            for k in ("prompt_tokens", "generated_tokens", "reasoning_tokens"):
                if isinstance(u.get(k), int):
                    tokens[k] += u[k]
            done += 1
            if done % 200 == 0 or done == len(reqs):
                rate = done / max(1e-9, time.monotonic() - t0)
                log(f"[predict] {done}/{len(reqs)} {dict(status)} {rate:.2f} req/s")
    gen_s = time.monotonic() - t0
    audit = {"fraction": audit_fraction, "selected": 0, "compared": 0}
    sel = [r for r in reqs if live_audit_selected(r.request_id, audit_fraction)]
    if sel:
        aud = [r.model_copy(update={"bypass_ledger": True}) for r in sel]
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            res = list(ex.map(core.handle, aud))
        audit.update(selected=len(sel), compared=len(res),
                     statuses=dict(Counter(x["status"] for x in res)))
    infra = sum(v for k, v in status.items() if k in ("service_error",))
    run_dir = getattr(core, "run_dir", None)
    if run_dir is not None:
        rp = Path(run_dir) / "predict" / f"{system_id}.{getattr(core.cfg, 'writer', 'local')}.requests.jsonl"
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_name(rp.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(per_request,
                                                                                    key=lambda r: r["request_id"])))
        tmp.replace(rp)
    return {"run_id": run_id, "system_id": system_id, "system_config_sha256": system_config_sha256,
            "model_manifest_sha256": model_manifest_sha256, "view": view, "n_requests": len(reqs),
            "status": dict(status), "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
            "failure_codes": dict(codes), "served_from": dict(served), "tokens": dict(tokens),
            "generation_wall_s": round(gen_s, 1), "infra_errors": infra, "live_audit": audit,
            "plan_sha256": sha256_obj(sorted(r.request_id for r in reqs))}
