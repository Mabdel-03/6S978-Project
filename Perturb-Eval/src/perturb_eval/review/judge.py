"""LLM-as-a-judge client (DR-001): frozen rubric, blinded canonical answers, Message Batches, append-only ledger.

Request layout (prompt caching): ``system`` = frozen rubric (cache_control, 1 h TTL); user block 1 = the episode's
reference packet (cache_control, shared by every system's answer to that episode); user block 2 = the canonical
answer. Requests are emitted grouped by packet so the prefix is reused. Structured output via
``output_config.format`` (wire schema, ``additionalProperties: false``), re-validated host-side.

Outcome handling per result (never by position, always by ``custom_id``):
* ``errored`` / ``expired`` / ``canceled`` -> resubmitted once;
* ``stop_reason == "max_tokens"`` -> resubmitted once at ``max_tokens_retry``;
* ``stop_reason == "refusal"`` -> ``judge_refused`` with ``stop_details.category`` (no fallback model);
* invalid JSON / schema / cross-check failure -> resubmitted once, then ``judge_invalid``.

Reproducibility: sampling cannot be fixed, so the record is the mechanism. Every request (params + sha256), batch
id, raw response, usage and timestamp is appended to ``judge_ledger.jsonl``; verdicts are frozen per review round
and a finished round is never overwritten (a re-judge is a new round).

Transport (DR-050): ``configs/review/judge_v1.yaml`` ``transport.kind`` selects OpenRouter (the production path,
same Messages request bodies, pinned to the first-party Anthropic provider and to a judge snapshot) or the
official Anthropic SDK. Requests are built identically for both; only the wire differs.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol

from ..hashing import sha256_bytes, sha256_obj
from ..schemas.judge import (INTERP_APPLICABLE, INTERP_DIMS, MECH_DIMS, from_wire, interpretation_wire_schema,
                             reference_review_wire_schema, verdict_wire_schema)
from .canonicalize import Canonical

PKG_ROOT = Path(__file__).resolve().parents[3]
RUBRICS = {"mechanism": "mechanism_rubric.v1.md", "interpretation": "interpretation_rubric.v1.md",
           "reference_review": "reference_review.v1.md"}
WIRE = {"mechanism": verdict_wire_schema, "interpretation": interpretation_wire_schema,
        "reference_review": reference_review_wire_schema}
ROLE_CODE = {"primary": "p", "second": "s", "adjudicator": "a"}


class ReviewRoundFrozen(RuntimeError):
    pass


class JudgeConfigError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ config


def load_config(path: Path | None = None) -> dict:
    import yaml

    p = path or PKG_ROOT / "configs" / "review" / "judge_v1.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["_sha256"] = sha256_bytes(p.read_bytes())
    for role in ("primary", "second", "adjudicator"):
        r = cfg["judges"][role]
        if r["thinking"] not in ("omit", "adaptive"):
            raise JudgeConfigError(f"{role}: thinking must be omit|adaptive (budgets are rejected by these models)")
    return cfg


def load_rubric(kind: str, adjudication: bool = False) -> str:
    d = PKG_ROOT / "prompts" / "judge"
    text = (d / RUBRICS[kind]).read_text()
    if adjudication:
        text += "\n" + (d / "adjudication.v1.md").read_text()
    return text


def rubric_sha256(kind: str, adjudication: bool = False) -> str:
    return sha256_bytes(load_rubric(kind, adjudication).encode())


# ------------------------------------------------------------------------------------------------ items


@dataclass(frozen=True)
class JudgeItem:
    """One answer to judge. ``meta`` (system, run, draw, episode) is private and never enters a request."""

    item_id: str
    kind: str  # mechanism | interpretation
    family: str
    packet_key: str  # cache group: one reference packet shared by every answer to the same episode
    packet: str
    answer: Canonical
    allowed_reference_ids: frozenset[str] = frozenset()
    allowed_arms: frozenset[str] = frozenset()
    meta: dict = field(default_factory=dict, compare=False, hash=False)


def make_item_id(*, salt: str, family: str, episode_id: str, system_config_sha256: str, draw: int) -> str:
    return "pej-" + sha256_obj({"s": salt, "f": family, "e": episode_id, "c": system_config_sha256, "d": draw})[:40]


def custom_id(item_id: str, role: str, retest: int, attempt: int) -> str:
    cid = f"{item_id}-{ROLE_CODE[role]}{retest}{attempt}"
    if len(cid) > 64:
        raise ValueError("custom_id longer than 64 characters")
    return cid


def _cache(cfg: dict) -> dict:
    return {"type": "ephemeral", "ttl": cfg["cache_ttl"]}


def build_params(item: JudgeItem, role: str, cfg: dict, *, max_tokens: int | None = None,
                 adjudicate: tuple[dict, dict] | None = None, ab_seed: str = "") -> dict:
    """Messages API params for one judgement. ``adjudicate`` = (verdict_primary, verdict_second) as wire JSON."""
    r = cfg["judges"][role]
    system = [{"type": "text", "text": load_rubric(item.kind, adjudication=adjudicate is not None),
               "cache_control": _cache(cfg)}]
    content = [{"type": "text", "text": "REFERENCE PACKET\n" + item.packet, "cache_control": _cache(cfg)},
               {"type": "text", "text": item.answer.as_block(item.item_id)}]
    if adjudicate is not None:
        a, b = adjudicate
        if int(sha256_obj({"ab": item.item_id, "s": ab_seed})[:2], 16) % 2:  # random, reproducible A/B order
            a, b = b, a
        content.append({"type": "text", "text": "REVIEWER A VERDICT\n" + json.dumps(a, sort_keys=True) +
                        "\n\nREVIEWER B VERDICT\n" + json.dumps(b, sort_keys=True)})
    params: dict[str, Any] = {
        "model": r["model"],
        "max_tokens": int(max_tokens or cfg["max_tokens"]),
        "system": system,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"effort": r["effort"], "format": {"type": "json_schema", "schema": WIRE[item.kind]()}},
    }
    if r["thinking"] == "adaptive":
        params["thinking"] = {"type": "adaptive"}
    return params


# ------------------------------------------------------------------------------------------------ validation


def _words(s: str) -> int:
    return len(s.split())


def validate_verdict(item: JudgeItem, obj: dict, cfg: dict) -> tuple[Any, list[str], list[str]]:
    """Return (host verdict | None, errors, flags). Errors make the verdict invalid; flags are recorded."""
    errors, flags = [], []
    try:
        v = from_wire(item.kind, obj)
    except Exception as e:  # pydantic ValidationError, KeyError
        return None, [f"schema: {str(e)[:300]}"], flags
    if v.item_id != item.item_id:
        errors.append("item_id mismatch")
    hard = int(cfg["verdict_rationale_hard_max_words"])
    soft = int(cfg["verdict_rationale_max_words"])
    if item.kind == "mechanism":
        idx = [c.claim_index for c in v.claims]
        if sorted(idx) != list(range(item.answer.n_claims)):
            errors.append(f"claims judged {sorted(idx)} != 0..{item.answer.n_claims - 1}")
        for c in v.claims:
            bad = set(c.reference_claim_ids) - item.allowed_reference_ids
            if bad:
                errors.append(f"claim {c.claim_index}: unknown reference ids {sorted(bad)}")
            if c.mapped_diagnostic_arm is not None and c.mapped_diagnostic_arm not in item.allowed_arms:
                errors.append(f"claim {c.claim_index}: unknown diagnostic arm {c.mapped_diagnostic_arm}")
            w = _words(c.rationale)
            if w > hard:
                errors.append(f"claim {c.claim_index}: rationale {w} words > {hard}")
            elif w > soft:
                flags.append(f"claim {c.claim_index}: rationale {w} words > {soft}")
            want = {"supported": 2, "partly": 1, "contradicted": 0, "unassessable": "unassessable"}[
                c.support_status.value]
            if c.independent_support != want:
                flags.append(f"claim {c.claim_index}: support_status {c.support_status.value} vs "
                             f"independent_support {c.independent_support}")
    else:
        app = INTERP_APPLICABLE[item.family]
        for d in INTERP_DIMS:
            val = getattr(v, d)
            if d in app and val == "not_applicable":
                errors.append(f"{d} must be scored for {item.family}")
            if d not in app and val != "not_applicable":
                errors.append(f"{d} must be not_applicable for {item.family}")
        if v.n_unsupported_claims > v.n_claims_assessed:
            errors.append("n_unsupported_claims > n_claims_assessed")
        w = _words(v.rationale)
        if w > hard:
            errors.append(f"rationale {w} words > {hard}")
        elif w > soft:
            flags.append(f"rationale {w} words > {soft}")
    return (v if not errors else None), errors, flags


def classify_result(item: JudgeItem, res: dict, cfg: dict) -> dict:
    """Map one batch/sync result to an outcome record (status ok | retry | retry_bigger | refused | invalid)."""
    t = res.get("type")
    if t != "succeeded":
        return {"status": "retry", "reason": t, "error": res.get("error")}
    msg = res["message"]
    sr = msg.get("stop_reason")
    usage = msg.get("usage")
    if sr == "refusal":
        sd = msg.get("stop_details") or {}
        return {"status": "refused", "category": sd.get("category"), "usage": usage}
    if sr == "max_tokens":
        return {"status": "retry_bigger", "usage": usage}
    if sr not in ("end_turn", "stop_sequence"):
        return {"status": "invalid", "errors": [f"stop_reason {sr}"], "usage": usage}
    text = next((b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text"), None)
    if text is None:
        return {"status": "invalid", "errors": ["no text block"], "usage": usage}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return {"status": "invalid", "errors": [f"json: {e}"], "usage": usage}
    v, errors, flags = validate_verdict(item, obj, cfg)
    if errors:
        return {"status": "invalid", "errors": errors, "flags": flags, "usage": usage}
    return {"status": "ok", "verdict": v.model_dump(mode="json"), "wire": obj, "flags": flags, "usage": usage}


# ------------------------------------------------------------------------------------------------ ledger


class JudgeLedger:
    """Append-only JSONL; each line sealed with the sha256 of its content; flock-serialized appends."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: str, **fields: Any) -> dict:
        rec = {"event": event, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
        rec["record_sha256"] = sha256_obj(rec)
        line = (json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n").encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, line)
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        return rec

    def records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        for i, line in enumerate(self.path.read_text().splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            seal = rec.pop("record_sha256", None)
            if seal != sha256_obj(rec):
                raise RuntimeError(f"judge ledger line {i + 1} fails its seal")
            yield rec


# ------------------------------------------------------------------------------------------------ transport


class Transport(Protocol):
    def create_batch(self, requests: list[dict]) -> str: ...
    def batch_status(self, batch_id: str) -> tuple[bool, dict]: ...
    def batch_results(self, batch_id: str) -> Iterable[dict]: ...
    def create_message(self, params: dict) -> dict: ...
    def count_tokens(self, params: dict) -> int: ...


class AnthropicTransport:
    """Official SDK. Credentials: the zero-argument client (ANTHROPIC_API_KEY or an ``ant auth login`` profile)."""

    def __init__(self, client: Any = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def create_batch(self, requests: list[dict]) -> str:
        b = self.client.messages.batches.create(
            requests=[{"custom_id": r["custom_id"], "params": r["params"]} for r in requests])
        return b.id

    def batch_status(self, batch_id: str) -> tuple[bool, dict]:
        b = self.client.messages.batches.retrieve(batch_id)
        return b.processing_status == "ended", b.request_counts.model_dump(mode="json")

    def batch_results(self, batch_id: str) -> Iterable[dict]:
        for r in self.client.messages.batches.results(batch_id):
            res = r.result
            yield {"custom_id": r.custom_id, "type": res.type,
                   "message": res.message.model_dump(mode="json") if res.type == "succeeded" else None,
                   "error": res.error.model_dump(mode="json") if res.type == "errored" else None}

    def create_message(self, params: dict) -> dict:
        with self.client.messages.stream(**params) as s:  # long outputs: stream to avoid request timeouts
            m = s.get_final_message()
        d = m.model_dump(mode="json")
        d["_request_id"] = getattr(m, "_request_id", None)
        return d

    def count_tokens(self, params: dict) -> int:
        keep = ("model", "system", "messages", "tools", "thinking", "output_config")
        return int(self.client.messages.count_tokens(**{k: v for k, v in params.items() if k in keep}).input_tokens)


class JudgeServedMismatch(RuntimeError):
    """A response not served by the declared judge snapshot through the declared provider (hard stop)."""


class OpenRouterHTTPError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"OpenRouter HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class JudgeCreditsExhausted(OpenRouterHTTPError):
    """HTTP 402: the account cannot cover the request (OpenRouter reserves each in-flight request's maximum cost).

    Not a judge outcome: the round stops without recording a result for the request, nothing is frozen, and a later
    run resumes it once credits are added.
    """


def _dotenv_value(path: Path, name: str) -> str | None:
    """``NAME=value`` from a dotenv file (``export`` prefix and one level of quotes allowed). Never logged."""
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:].lstrip()
        if s.startswith(name + "="):
            v = s.split("=", 1)[1].strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            return v or None
    return None


def _openrouter_key(t: dict) -> tuple[str | None, str, Path]:
    """(key | None, source label, dotenv path). The environment variable wins over the dotenv file."""
    name = t["key_env"]
    p = (PKG_ROOT / t["dotenv"]).resolve()
    if os.environ.get(name):
        return os.environ[name], f"env:{name}", p
    return _dotenv_value(p, name), f"dotenv:{p}", p


_ENDED = ("completed", "failed", "expired", "cancelled")


class OpenRouterTransport:
    """OpenRouter (DR-050): Anthropic Messages format at ``/messages`` and the Batch API at ``/batches``.

    Every request is pinned to the first-party provider (``provider.only``, no fallbacks; no ``models`` or
    ``fallbacks`` field is ever sent), and every response must name the declared provider and the pinned snapshot
    of the declared judge. Anything else raises ``JudgeServedMismatch`` (served != declared is a hard stop).
    The config's judge ids (``claude-fable-5-2``) stay the judge identity; ``model_map`` gives the OpenRouter slug
    and the pinned snapshot. OpenRouter has no token-counting endpoint, so ``count_tokens`` is not offered.
    """

    def __init__(self, cfg: dict, client: Any = None):
        t = cfg["transport"]
        if t["kind"] != "openrouter":
            raise JudgeConfigError(f"transport kind {t['kind']} is not openrouter")
        self.t = t
        self.max_batch_requests = int(t["max_batch_requests"])
        self._batch_judge: dict[str, str] = {}
        if client is None:
            import httpx

            key, _, _ = _openrouter_key(t)
            if not key:
                raise JudgeConfigError(f"{t['key_env']} not found (environment or {t['dotenv']})")
            client = httpx.Client(base_url=t["base_url"].rstrip("/"), timeout=float(t["timeout_s"]),
                                  headers={"Authorization": f"Bearer {key}", "User-Agent": t["user_agent"],
                                           "X-OpenRouter-Metadata": "enabled"})
        self.client = client

    # ---- identity
    def _map(self, judge: str) -> dict:
        try:
            return self.t["model_map"][judge]
        except KeyError:
            raise JudgeConfigError(f"no OpenRouter mapping for judge model {judge}") from None

    def _judge_of_snapshot(self, snapshot: str | None) -> str:
        for judge, m in self.t["model_map"].items():
            if snapshot == m["snapshot"]:
                return judge
        raise JudgeServedMismatch(f"batch served by {snapshot!r}, not a pinned judge snapshot")

    def _check_served(self, judge: str, body: dict) -> None:
        m = self._map(judge)
        if body.get("provider") != self.t["expect_provider"]:
            raise JudgeServedMismatch(f"{judge}: provider {body.get('provider')!r} != {self.t['expect_provider']!r}")
        if body.get("model") not in (m["slug"], m["snapshot"]):
            raise JudgeServedMismatch(f"{judge}: model {body.get('model')!r} != {m['slug']!r}")
        md = body.get("openrouter_metadata") or {}
        sel = [e for e in (md.get("endpoints") or {}).get("available", []) if e.get("selected")]
        if sel and sel[0].get("model") != m["snapshot"]:
            raise JudgeServedMismatch(f"{judge}: snapshot {sel[0].get('model')!r} != pinned {m['snapshot']!r}")

    def _body(self, params: dict) -> dict:
        b = dict(params)
        b["model"] = self._map(params["model"])["slug"]
        return b

    # ---- HTTP
    def _req(self, method: str, path: str, **kw: Any) -> dict:
        r = self.client.request(method, path, **kw)
        try:
            d = r.json()
        except ValueError:
            d = None
        if r.status_code >= 300 or not isinstance(d, dict):
            err = (d or {}).get("error") if isinstance(d, dict) else None
            msg = err.get("message") if isinstance(err, dict) else (r.text or "")[:300]
            cls = JudgeCreditsExhausted if r.status_code == 402 else OpenRouterHTTPError
            raise cls(r.status_code, str(msg)[:300])
        return d

    # ---- Transport protocol
    def create_message(self, params: dict) -> dict:
        body = {**self._body(params), "provider": self.t["provider_sync"]}
        d = self._req("POST", "/messages", json=body)
        self._check_served(params["model"], d)
        d["_request_id"] = d.get("id")
        return d

    def create_batch(self, requests: list[dict]) -> str:
        judges = {r["params"]["model"] for r in requests}
        if len(judges) != 1:
            raise ValueError(f"one judge model per batch, got {sorted(judges)}")
        if len(requests) > self.max_batch_requests:
            raise ValueError(f"{len(requests)} requests > max_batch_requests {self.max_batch_requests}")
        judge = judges.pop()
        sub = {"endpoint": "/v1/messages", "model": self._map(judge)["slug"], "provider": self.t["provider_batch"],
               "completion_window": self.t["completion_window"],
               "requests": [{"custom_id": r["custom_id"], "body": self._body(r["params"])} for r in requests]}
        d = self._req("POST", "/batches", json=sub)
        if d.get("provider") != self.t["expect_provider"] or self._judge_of_snapshot(d.get("model")) != judge:
            raise JudgeServedMismatch(f"batch {d.get('id')}: {d.get('provider')!r}/{d.get('model')!r} for {judge}")
        self._batch_judge[d["id"]] = judge
        return d["id"]

    def batch_status(self, batch_id: str) -> tuple[bool, dict]:
        try:
            d = self._req("GET", f"/batches/{batch_id}")
        except OpenRouterHTTPError as e:  # just-submitted batches can 404 briefly; 429/5xx are transient
            if e.status in (404, 408, 409, 425, 429) or e.status >= 500:
                return False, {"status": f"http_{e.status}"}
            raise
        st = d.get("status")  # batch-level usage carries the cost (per-result usage.cost is null in batches)
        return st in _ENDED, {"status": st, **(d.get("request_counts") or {}), "usage": d.get("usage")}

    def batch_results(self, batch_id: str) -> Iterable[dict]:
        meta = self._req("GET", f"/batches/{batch_id}")
        judge = self._judge_of_snapshot(meta.get("model"))
        if meta.get("provider") != self.t["expect_provider"]:
            raise JudgeServedMismatch(f"batch {batch_id}: provider {meta.get('provider')!r}")
        cursor = None
        while True:
            q: dict[str, Any] = {"limit": 500}
            if cursor:
                q["cursor"] = cursor
            page = self._req("GET", f"/batches/{batch_id}/results", params=q)
            for it in page.get("data") or []:
                resp = it.get("response") or {}
                body = resp.get("body")
                if it.get("error") or resp.get("status_code") != 200 or not isinstance(body, dict) \
                        or body.get("type") == "error":
                    yield {"custom_id": it["custom_id"], "type": "errored", "message": None,
                           "error": it.get("error") or {"status_code": resp.get("status_code"), "body": body}}
                    continue
                self._check_served(judge, body)
                yield {"custom_id": it["custom_id"], "type": "succeeded", "message": body, "error": None,
                       "request_id": resp.get("request_id")}
            cursor = page.get("next_cursor")
            if not cursor:
                break

    def count_tokens(self, params: dict) -> int:
        raise NotImplementedError("OpenRouter has no token-counting endpoint")


def make_transport(cfg: dict) -> Any:
    kind = cfg.get("transport", {}).get("kind", "anthropic")
    return OpenRouterTransport(cfg) if kind == "openrouter" else AnthropicTransport()


def credentials_status(cfg: dict | None = None) -> dict:
    """Presence-only credential check (never prints or stores a secret)."""
    import shutil
    import subprocess

    t = (cfg or {}).get("transport") or {}
    if t.get("kind") == "openrouter":
        key, via, p = _openrouter_key(t)
        if key:
            st = {"status": "present", "via": via, "transport": "openrouter"}
            if via.startswith("dotenv:"):
                mode = p.stat().st_mode & 0o777
                st["dotenv_mode"] = oct(mode)
                if mode & 0o077:
                    st["warning"] = "the dotenv file is readable by group/other: chmod 600 it"
            return st
        return {"status": "blocked_missing_credentials", "transport": "openrouter",
                "remedy": f"put {t['key_env']}=... in {p} or export it"}
    if os.environ.get("ANTHROPIC_API_KEY"):
        return {"status": "present", "via": "env:ANTHROPIC_API_KEY"}
    if shutil.which("ant"):
        try:
            p = subprocess.run(["ant", "auth", "status"], capture_output=True, text=True, timeout=30)
            if p.returncode == 0:
                return {"status": "present", "via": "ant auth profile"}
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"status": "blocked_missing_credentials",
            "remedy": "ant auth login   # or set ANTHROPIC_API_KEY"}


# ------------------------------------------------------------------------------------------------ rounds


def _request_record(cid: str, params: dict) -> dict:
    return {"custom_id": cid, "request_sha256": sha256_obj(params), "params": params}


def run_round(items: list[JudgeItem], role: str, cfg: dict, transport: Transport, ledger: JudgeLedger, *,
              retest: int = 0, adjudicate: dict[str, tuple[dict, dict]] | None = None,
              sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time,
              mode: str = "batch", concurrency: int = 8, abandon_reason: str | None = None,
              batch_chunk: int | None = None) -> dict[str, dict]:
    """Judge ``items`` with one role; resume-safe from the ledger. Returns item -> outcome.

    Two passes at most: pass 0 for every item, pass 1 for the retryable outcomes of pass 0.

    ``mode="batch"`` submits through the Batches API; ``mode="sync"`` sends the identical request bodies one by one
    (``concurrency`` in flight) through ``create_message``. ``abandon_reason`` (operator action, DR-050 amendment)
    marks every open batch of this role/retest as abandoned in the ledger: its requests are re-issued under fresh
    custom ids in the same pass (an abandoned batch does not consume a pass) and anything it later returns is never
    used. A stalled batch cannot be cancelled on every transport, hence abandonment rather than cancellation.

    ``batch_chunk``: submit at most this many requests per batch and collect each batch before submitting the next.
    OpenRouter reserves every in-flight request's maximum cost, so this bounds the reserved credit (1,559 Fable
    requests at once reserve about $515 for about $70 of real spend).
    """
    if mode not in ("batch", "sync"):
        raise ValueError(f"mode {mode!r}")
    by_id = {it.item_id: it for it in items}
    if len(by_id) != len(items):
        raise ValueError("duplicate item ids")
    tag = {"role": role, "retest": retest}
    outcomes: dict[str, dict] = {}
    # ---- resume: outcomes already collected, batches submitted but not yet collected
    open_batches: dict[str, dict] = {}
    abandoned_cids: set[str] = set()
    for rec in ledger.records():
        if rec.get("role") != role or rec.get("retest") != retest:
            continue
        if rec["event"] == "batch_created":
            open_batches[rec["batch_id"]] = rec
        elif rec["event"] == "batch_collected":
            open_batches.pop(rec["batch_id"], None)
        elif rec["event"] == "batch_abandoned":
            b = open_batches.pop(rec["batch_id"], None)
            abandoned_cids.update(rec.get("custom_ids") or (b or {}).get("custom_ids") or [])
        elif rec["event"] == "outcome" and rec["item_id"] in by_id:
            outcomes[rec["item_id"]] = rec["outcome"]
    if abandon_reason:
        for bid, b in list(open_batches.items()):
            ledger.append("batch_abandoned", **tag, batch_id=bid, **{"pass": b["pass"]}, custom_ids=b["custom_ids"],
                          reason=abandon_reason, status_at_abandon=transport.batch_status(bid)[1])
            abandoned_cids.update(b["custom_ids"])
            open_batches.pop(bid)

    def fresh_cid(item_id: str, pass_no: int) -> str:
        attempt = pass_no
        while custom_id(item_id, role, retest, attempt) in abandoned_cids:  # never reuse an abandoned request's id
            attempt += 2
        return custom_id(item_id, role, retest, attempt)

    for pass_no in (0, 1):
        for b in [b for b in open_batches.values() if b["pass"] == pass_no]:  # submitted, never collected
            _collect(b, by_id, cfg, transport, ledger, outcomes, tag, sleep, clock)
        todo = []
        for it in sorted(items, key=lambda x: (x.packet_key, x.item_id)):  # grouped by packet for cache reuse
            prev = outcomes.get(it.item_id)
            if pass_no == 0 and prev is None:
                todo.append((it, None))
            elif pass_no == 1 and prev is not None and prev["status"] in ("retry", "retry_bigger", "invalid") \
                    and prev.get("pass") == 0:
                todo.append((it, cfg["max_tokens_retry"] if prev["status"] == "retry_bigger" else None))
        if not todo:
            continue
        reqs = []
        for it, mt in todo:
            cid = fresh_cid(it.item_id, pass_no)
            params = build_params(it, role, cfg, max_tokens=mt, adjudicate=(adjudicate or {}).get(it.item_id),
                                  ab_seed=cfg["protocol"])
            reqs.append(_request_record(cid, params))
        if mode == "sync":
            _run_sync(reqs, pass_no, by_id, cfg, transport, ledger, outcomes, tag, concurrency, sleep)
            continue
        cap = int(getattr(transport, "max_batch_requests", 0) or len(reqs))
        if batch_chunk:
            cap = min(cap, int(batch_chunk))
        created = []
        for k in range(0, len(reqs), cap):  # every chunk is submitted before any is collected, unless batch_chunk
            chunk = reqs[k:k + cap]
            for r in chunk:
                ledger.append("request", **tag, **{"pass": pass_no}, custom_id=r["custom_id"],
                              request_sha256=r["request_sha256"], params=r["params"])
            bid = transport.create_batch(chunk)
            created.append(ledger.append("batch_created", **tag, batch_id=bid, **{"pass": pass_no},
                                         custom_ids=[r["custom_id"] for r in chunk], config_sha256=cfg["_sha256"],
                                         transport=cfg.get("transport", {}).get("kind", "anthropic")))
            if batch_chunk:
                _collect(created.pop(), by_id, cfg, transport, ledger, outcomes, tag, sleep, clock)
        for b in created:
            _collect(b, by_id, cfg, transport, ledger, outcomes, tag, sleep, clock)
    # ---- anything still retryable after pass 1 is final
    for iid, o in list(outcomes.items()):
        if o["status"] in ("retry", "retry_bigger"):
            outcomes[iid] = {**o, "status": "judge_failed"}
        elif o["status"] == "invalid" and o.get("pass") == 1:
            outcomes[iid] = {**o, "status": "judge_invalid"}
        elif o["status"] == "refused":
            outcomes[iid] = {**o, "status": "judge_refused"}
    return outcomes


_TRANSIENT_HTTP = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529)


def _run_sync(reqs: list[dict], pass_no: int, by_id: dict, cfg: dict, transport: Transport, ledger: JudgeLedger,
              outcomes: dict, tag: dict, concurrency: int, sleep: Callable) -> None:
    """Synchronous path: the same request bodies, ledgered and classified exactly like batch results.

    Transient HTTP failures (rate limits, 5xx, timeouts) are retried in place with backoff before a result is
    recorded; a request that still fails is recorded as ``errored`` (retried in pass 1 like a batch error).
    ``JudgeServedMismatch`` is a hard stop: queued requests are cancelled and the exception propagates.
    Only the calling thread writes the ledger.

    Leader-first scheduling (prompt caching): one request per packet is sent first; the packet's other requests are
    released only when it has returned, so they read the cached rubric + packet prefix instead of each writing it.
    """
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    tries = int((cfg.get("sync") or {}).get("transient_tries", 5))
    for r in reqs:
        ledger.append("request", **tag, **{"pass": pass_no}, mode="sync", custom_id=r["custom_id"],
                      request_sha256=r["request_sha256"], params=r["params"])

    def call(r: dict) -> dict:
        last: dict = {}
        for k in range(tries):
            try:
                d = transport.create_message(r["params"])
                return {"custom_id": r["custom_id"], "type": "succeeded", "message": d, "error": None,
                        "request_id": d.get("_request_id")}
            except (JudgeServedMismatch, JudgeCreditsExhausted):
                raise
            except OpenRouterHTTPError as e:
                last = {"kind": "http", "status": e.status, "detail": e.detail}
                if e.status not in _TRANSIENT_HTTP:
                    break
            except Exception as e:  # network / timeout; messages carry no credential
                last = {"kind": type(e).__name__, "detail": str(e)[:300]}
            if k + 1 < tries:
                sleep(min(300.0, 15.0 * 2 ** k))
        return {"custom_id": r["custom_id"], "type": "errored", "message": None, "error": last}

    width = max(1, int(concurrency))
    groups: dict[str, list[dict]] = {}
    for r in reqs:
        groups.setdefault(by_id[r["custom_id"].rsplit("-", 1)[0]].packet_key, []).append(r)
    ready = deque(g[0] for g in groups.values())  # leaders, in packet order
    followers = {pk: g[1:] for pk, g in groups.items() if len(g) > 1}
    ex = ThreadPoolExecutor(max_workers=width)
    try:
        pending: set = set()
        while ready or pending:
            while ready and len(pending) < width:
                pending.add(ex.submit(call, ready.popleft()))
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                res = f.result()  # JudgeServedMismatch / JudgeCreditsExhausted propagate from here
                cid = res["custom_id"]
                iid = cid.rsplit("-", 1)[0]
                ready.extend(followers.pop(by_id[iid].packet_key, []))
                ledger.append("result", **tag, mode="sync", custom_id=cid, result=res)
                o = classify_result(by_id[iid], res, cfg)
                o["pass"] = pass_no
                o["custom_id"] = cid
                outcomes[iid] = o
                ledger.append("outcome", **tag, item_id=iid, outcome=o)
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)


def _collect(b: dict, by_id: dict, cfg: dict, transport: Transport, ledger: JudgeLedger, outcomes: dict,
             tag: dict, sleep: Callable, clock: Callable) -> None:
    deadline = clock() + float(cfg["batch"]["max_wait_hours"]) * 3600
    while True:
        ended, counts = transport.batch_status(b["batch_id"])
        if ended:
            break
        if clock() > deadline:
            raise TimeoutError(f"batch {b['batch_id']} not ended after {cfg['batch']['max_wait_hours']} h")
        sleep(float(cfg["batch"]["poll_seconds"]))
    seen = set()
    for res in transport.batch_results(b["batch_id"]):
        cid = res["custom_id"]
        iid = cid.rsplit("-", 1)[0]
        if cid not in b["custom_ids"] or iid not in by_id:
            raise RuntimeError(f"batch {b['batch_id']} returned unknown custom_id {cid}")
        seen.add(cid)
        ledger.append("result", **tag, batch_id=b["batch_id"], custom_id=cid, result=res)
        o = classify_result(by_id[iid], res, cfg)
        o["pass"] = b["pass"]
        o["custom_id"] = cid
        outcomes[iid] = o
        ledger.append("outcome", **tag, item_id=iid, outcome=o)
    for cid in set(b["custom_ids"]) - seen:  # a request with no result line is retried like an expiry
        iid = cid.rsplit("-", 1)[0]
        o = {"status": "retry", "reason": "missing_result", "pass": b["pass"], "custom_id": cid}
        outcomes[iid] = o
        ledger.append("outcome", **tag, item_id=iid, outcome=o)
    ledger.append("batch_collected", **tag, batch_id=b["batch_id"], counts=counts)


def freeze_round(round_dir: Path, role: str, retest: int, outcomes: dict[str, dict], cfg: dict) -> Path:
    """Write the round's verdict file once; an existing file is never overwritten (a re-judge is a new round)."""
    p = round_dir / f"verdicts_{role}_r{retest}.jsonl"
    if p.exists():
        raise ReviewRoundFrozen(f"{p} exists: verdicts are frozen per review round")
    round_dir.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for iid in sorted(outcomes):
            o = outcomes[iid]
            f.write(json.dumps({"item_id": iid, "role": role, "retest": retest, "model": cfg["judges"][role]["model"],
                                "status": o["status"], "verdict": o.get("verdict"), "category": o.get("category"),
                                "flags": o.get("flags", []), "errors": o.get("errors", [])}, sort_keys=True) + "\n")
    os.replace(tmp, p)
    return p


# ------------------------------------------------------------------------------------------------ adjudication


def _num(x: Any) -> int | None:
    return x if isinstance(x, int) else None


def dims_of(kind: str) -> tuple[str, ...]:
    return MECH_DIMS if kind == "mechanism" else INTERP_DIMS


def _units(kind: str, v: dict) -> dict[str, dict]:
    """Scored units of one verdict: claims (mechanism) or the single explanation (interpretation)."""
    if kind == "mechanism":
        return {str(c["claim_index"]): c for c in v["claims"]}
    return {"0": v}


def needs_adjudication(kind: str, a: dict, b: dict, cfg: dict) -> list[str]:
    """Reasons to adjudicate: a 2-level gap, supported-vs-contradicted, or unassessable-vs-scored."""
    rule = cfg["adjudication"]
    why = []
    ua, ub = _units(kind, a), _units(kind, b)
    for u in sorted(set(ua) | set(ub)):
        x, y = ua.get(u), ub.get(u)
        if x is None or y is None:
            why.append(f"{u}: unit missing in one verdict")
            continue
        for d in dims_of(kind):
            p, q = x.get(d), y.get(d)
            if p == "not_applicable" or q == "not_applicable":
                continue
            if _num(p) is not None and _num(q) is not None and abs(p - q) >= int(rule["level_gap"]):
                why.append(f"{u}.{d}: {p} vs {q}")
            elif rule["unassessable_vs_scored"] == "adjudicate" and (p == "unassessable") != (q == "unassessable"):
                why.append(f"{u}.{d}: {p} vs {q}")
        if kind == "mechanism" and {x["support_status"], y["support_status"]} == set(rule["status_conflict"]):
            why.append(f"{u}.support_status: {x['support_status']} vs {y['support_status']}")
    return why


def combine(kind: str, a: dict | None, b: dict | None, adj: dict | None, mode: str) -> dict | None:
    """Per-unit final scores. mode: adjudicated (primary analysis) | primary_only | second_only | conservative."""
    if mode == "primary_only":
        return a
    if mode == "second_only":
        return b
    if a is None or b is None:  # one judge refused/failed: the other stands alone (flagged by the caller)
        return a or b
    ua, ub = _units(kind, a), _units(kind, b)
    ud = _units(kind, adj) if adj is not None else {}
    out_units = {}
    for u in sorted(ua):
        x, y = ua[u], ub.get(u, ua[u])
        row = {}
        for d in dims_of(kind):
            p, q = x.get(d), y.get(d)
            if mode == "conservative":
                row[d] = min(p, q) if _num(p) is not None and _num(q) is not None else (
                    "unassessable" if "unassessable" in (p, q) else p)
            elif p == q:
                row[d] = p
            elif _num(p) is not None and _num(q) is not None and abs(p - q) == 1:
                row[d] = (p + q) / 2
            else:
                row[d] = ud.get(u, {}).get(d, "unresolved")
        if kind == "mechanism":
            sa, sb = x["support_status"], y["support_status"]
            if mode == "conservative":
                order = ["contradicted", "unassessable", "partly", "supported"]
                row["support_status"] = min(sa, sb, key=order.index)
            else:
                row["support_status"] = sa if sa == sb else ud.get(u, {}).get("support_status", "unresolved")
        out_units[u] = row
    return {"units": out_units}


def sample_retest(item_ids: Iterable[str], fraction: float, salt: str) -> list[str]:
    """Deterministic retest subset (by salted hash, independent of content and system)."""
    ids = sorted(item_ids)
    k = int(round(fraction * len(ids)))
    rng = random.Random(int(sha256_obj({"retest": salt})[:12], 16))
    return sorted(rng.sample(ids, k)) if k else []
