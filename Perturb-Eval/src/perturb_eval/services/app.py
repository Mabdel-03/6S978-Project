"""Front-end model service (spec §17.3; plan: front-end + engines).

One process per system on its allocation, bound to 127.0.0.1, bearer-token protected. Responsibilities:

* contract checks before any inference (manifest hash, system id, episode hash, request_id recomputation);
* append-only request ledger; replay serving; live-audit comparison (bypass_ledger requests);
* content-addressed raw outputs and byte-deterministic .npz profiles; the front-end alone computes
  artifact hashes and fills ``submission.profile_artifacts``;
* model failures (unparseable / schema-invalid / truncated output) become typed ``invalid_output`` /
  ``length_limit`` responses with the raw output preserved; engine crashes become ``service_error``.
"""


import asyncio
import hmac
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from ..hashing import canonical_bytes, request_id as compute_request_id, sha256_bytes, sha256_obj
from ..schemas.service import PROTOCOL_VERSION, ServiceRequest, ServiceResponse
from ..schemas.submission import Submission
from ..scoring.safeio import gene_universe_sha256
from .engine import Engine, EngineCrashed, EngineOutput, npz_bytes, write_bytes_atomic
from .ledger import RequestLedger

RESPONSE = TypeAdapter(ServiceResponse)
USAGE_KEYS = ("prompt_tokens", "generated_tokens", "reasoning_tokens", "n_calls", "native_profile_draws",
              "wall_time_s", "peak_memory_mb", "hardware", "backend", "truncated")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class FrontEndConfig:
    run_id: str
    system_id: str
    system_config_sha256: str
    model_manifest_sha256: str
    token: str
    run_dir: Path
    writer: str  # ledger shard, e.g. slurm job id


class FrontEnd:
    """Transport-independent core (unit-testable without HTTP)."""

    def __init__(self, cfg: FrontEndConfig, engine: Engine):
        self.cfg = cfg
        self.engine = engine
        self.run_dir = Path(cfg.run_dir)
        self.ledger = RequestLedger(self.run_dir / "ledger" / cfg.system_id, cfg.writer)
        self.audit_path = self.run_dir / "audit" / f"{cfg.system_id}.{cfg.writer}.jsonl"
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- helpers
    def _error(self, rid: str, code: str, detail: str) -> dict[str, Any]:
        return {"protocol_version": PROTOCOL_VERSION, "request_id": rid, "status": "service_error",
                "error_code": code, "detail": detail[:2000]}

    def _store_raw(self, text: str | None) -> tuple[str | None, str | None]:
        if text is None:
            return None, None
        data = text.encode("utf-8")
        sha = sha256_bytes(data)
        rel = f"raw/{self.cfg.system_id}/{sha[:2]}/{sha}.txt"
        write_bytes_atomic(self.run_dir / rel, data)
        return rel, sha

    def _store_profiles(self, out: EngineOutput) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        import numpy as np

        handles, artifacts = [], []
        for p in out.profiles:
            genes = np.asarray(p.genes)
            values = np.asarray(p.values, dtype=np.float32)
            data = npz_bytes({"genes": genes.astype("U"), "values": values})
            sha = sha256_bytes(data)
            write_bytes_atomic(self.run_dir / "profiles" / sha[:2] / f"{sha}.npz", data)
            handles.append({"name": p.name, "handle": sha, "sha256": sha})
            artifacts.append({"path": f"profiles/{p.name}.npz", "sha256": sha, "shape": list(values.shape),
                              "gene_universe_sha256": gene_universe_sha256(genes.tolist()),
                              "effect_scale": p.effect_scale, "reference_frame": p.reference_frame,
                              "kind": p.kind})
        return handles, artifacts

    def _model_failure(self, base: dict[str, Any], status: str, code: str, detail: str) -> dict[str, Any]:
        return {**base, "status": status, "failure": {"code": code, "detail": detail[:2000]}}

    # ---------------------------------------------------------------- contract
    def check_contract(self, req: ServiceRequest) -> dict[str, Any] | None:
        c = self.cfg
        if not hmac.compare_digest(req.model_manifest_hash, c.model_manifest_sha256):
            return self._error(req.request_id, "manifest_mismatch",
                               "request manifest hash differs from the served manifest")
        if req.system_id != c.system_id or req.run_id != c.run_id:
            return self._error(req.request_id, "input_contract_mismatch", "system_id/run_id mismatch")
        if sha256_obj(req.episode) != req.episode_public_hash:
            return self._error(req.request_id, "input_contract_mismatch", "episode hash mismatch")
        rid = compute_request_id(run_id=c.run_id, system_config_sha256=c.system_config_sha256,
                                 model_manifest_sha256=c.model_manifest_sha256,
                                 episode_public_sha256=req.episode_public_hash, view=req.view,
                                 draw_index=req.draw_index)
        if rid != req.request_id:
            return self._error(req.request_id, "input_contract_mismatch", "request_id does not recompute")
        if req.profile_handles:
            return self._error(req.request_id, "handle_not_allowed", "input profile handles are not enabled")
        return None

    # ---------------------------------------------------------------- generation
    def _generate(self, req: ServiceRequest) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            out = self.engine.predict(req)
        except EngineCrashed as e:
            return self._error(req.request_id, "engine_crashed", str(e))
        except Exception as e:  # noqa: BLE001 - any engine exception is infrastructure, never a model zero
            return self._error(req.request_id, "engine_crashed", f"{type(e).__name__}: {e}")
        if out.status == "unsupported_interface":
            return {"protocol_version": PROTOCOL_VERSION, "request_id": req.request_id,
                    "status": "unsupported_interface", "detail": out.failure_detail or "unsupported"}
        usage = {k: out.usage.get(k) for k in USAGE_KEYS}
        if usage["wall_time_s"] is None:
            usage["wall_time_s"] = round(time.monotonic() - t0, 6)
        raw_ref, raw_sha = self._store_raw(out.raw_text)
        base = {"protocol_version": PROTOCOL_VERSION, "request_id": req.request_id,
                "system_manifest_hash": self.cfg.model_manifest_sha256, "native_output_ref": raw_ref,
                "native_output_sha256": raw_sha, "usage": usage,
                "timing": {"queued_s": None, "compute_s": usage["wall_time_s"], "total_s": None},
                "input_transform_hash": out.input_transform_sha256, "finish_reason": out.finish_reason,
                "served_from": "generated", "profiles": []}
        if out.status in ("invalid_output", "length_limit"):
            if raw_ref is None:
                raw_ref, raw_sha = self._store_raw("")
                base.update(native_output_ref=raw_ref, native_output_sha256=raw_sha)
            return self._model_failure(base, out.status, out.failure_code or out.status,
                                       out.failure_detail or "")
        if out.submission is None:
            return self._model_failure(base, "invalid_output", "no_submission", "engine produced no submission")
        handles, artifacts = self._store_profiles(out)
        sub = dict(out.submission)
        if artifacts:
            sub["profile_artifacts"] = list(sub.get("profile_artifacts") or []) + artifacts
        try:
            parsed = Submission.model_validate(sub)
        except ValidationError as e:
            if raw_ref is None:
                raw_ref, raw_sha = self._store_raw(json.dumps(sub, sort_keys=True, default=str))
                base.update(native_output_ref=raw_ref, native_output_sha256=raw_sha)
            return self._model_failure(base, "invalid_output", "schema", str(e.errors()[:5]))
        if parsed.episode_id != req.episode.episode_id:
            return self._model_failure(base, "invalid_output", "episode_id", "submission names another episode")
        return {**base, "status": out.status, "submission": parsed.model_dump(mode="json"), "profiles": handles}

    def handle(self, req: ServiceRequest) -> dict[str, Any]:
        err = self.check_contract(req)
        if err is not None:
            return err
        if not req.bypass_ledger:
            hit = self.ledger.get(req.request_id)
            if hit is not None:
                return {**hit["response"], "served_from": "ledger_replay"}
            if req.replay_only:
                return self._error(req.request_id, "ledger_miss_in_replay", "no ledger record for request")
        resp = self._generate(req)
        RESPONSE.validate_python(resp)  # the front-end never emits an off-protocol response
        if resp["status"] in ("service_error", "unsupported_interface"):
            return resp
        req_sha = sha256_obj(req)
        if req.bypass_ledger:
            prior = self.ledger.get(req.request_id)
            rec = {"request_id": req.request_id, "checked_utc": utcnow(), "engine": self.engine.name,
                   "deterministic": self.engine.deterministic, "ledger_hit": prior is not None,
                   "live_response_sha256": sha256_bytes(canonical_bytes(_comparable(resp)))}
            if prior is not None:
                rec["ledger_response_sha256"] = sha256_bytes(canonical_bytes(_comparable(prior["response"])))
                rec["byte_equal"] = rec["ledger_response_sha256"] == rec["live_response_sha256"]
            with open(self.audit_path, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
            return resp
        self.ledger.append(request_id=req.request_id, request_sha256=req_sha, response=resp,
                           engine=self.engine.name, created_utc=utcnow())
        return resp


def _comparable(resp: dict[str, Any]) -> dict[str, Any]:
    """Fields that must be byte-identical between live and ledger for deterministic configs."""
    keep = ("status", "submission", "failure", "native_output_sha256", "profiles", "finish_reason",
            "input_transform_hash")
    return {k: resp.get(k) for k in keep}


def create_app(core: FrontEnd):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="perturb-eval front-end", docs_url=None, redoc_url=None, openapi_url=None)
    token = core.cfg.token.encode()

    def authorized(request: Request) -> bool:
        h = request.headers.get("authorization", "")
        return h.startswith("Bearer ") and hmac.compare_digest(h[7:].encode(), token)

    @app.get("/health")
    async def health():
        return {"status": "ok", "protocol_version": PROTOCOL_VERSION, "system_id": core.cfg.system_id,
                "model_manifest_sha256": core.cfg.model_manifest_sha256, "ledger_records": len(core.ledger)}

    @app.get("/capabilities")
    async def capabilities(request: Request):
        if not authorized(request):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return core.engine.capabilities()

    @app.post("/v1/predict")
    async def predict(request: Request):
        if not authorized(request):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        body = await request.body()
        try:
            req = ServiceRequest.model_validate_json(body)
        except ValidationError as e:
            rid = ""
            try:
                rid = str(json.loads(body).get("request_id", ""))[:64]
            except Exception:  # noqa: BLE001
                pass
            return core._error(rid, "input_contract_mismatch", f"request schema: {e.errors()[:3]}")
        try:
            return await asyncio.wait_for(asyncio.to_thread(core.handle, req), timeout=req.budget.timeout_s)
        except asyncio.TimeoutError:
            return core._error(req.request_id, "timeout", f"no response within {req.budget.timeout_s}s")

    return app
