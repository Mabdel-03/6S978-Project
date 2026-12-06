"""Trusted host-side Harbor agent (spec §17.2; plan "Trial flow").

The agent never runs model code inside the sandbox. Per trial it:

1. parses the public episode from instruction.md and checks its declared hash;
2. creates /app/public and /logs/artifacts/profiles, uploads /app/public/episode.json;
3. writes an ``in_progress`` execution.json (a trial killed after this point can never be graded:
   the verifier refuses non-terminal envelopes);
4. calls the run's front-end service (replay or live; a deterministic 2%-style live-audit draw bypasses
   the ledger) and validates the pe-service-1 response;
5. on ok/abstained writes submission.json and validated profile .npz files, then the terminal
   execution.json LAST, carrying sha256 + size of every artifact;
6. on invalid_output/length_limit writes only the terminal envelope (raw output preserved by the service);
7. on anything else raises a typed infrastructure exception (no reward; job YAML error-policy override).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, ClassVar, Literal

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field, TypeAdapter, ValidationError

from .. import __version__
from ..hashing import canonical_bytes, derived_seed, request_id as compute_request_id, sha256_bytes, sha256_obj
from ..schemas.base import SCHEMA_VERSION
from ..schemas.execution import ExecutionEnvelope, Usage
from ..schemas.service import PROTOCOL_VERSION, ServiceResponse
from ..scoring.safeio import UnsafeArtifact, load_npz_safe, read_regular_file
from ..services.discovery import read_services, read_token
from ..services.errors import (AgentSetupFailure, IncompatibleModelManifest, PerturbEvalAgentError, PerturbEvalInfraError,
                               PredictionServiceProtocolError, PredictionServiceUnavailable)
from .render import parse_instruction_episode

RESPONSE = TypeAdapter(ServiceResponse)
SHA_RE = r"^[0-9a-f]{64}$"
ARTIFACTS = "/logs/artifacts"
MAX_PROFILE_BYTES = 64 * 1024 * 1024


class PerturbEvalOptions(AgentOptions):
    service: str = Field(description="logical service name in services.json")
    services_file: str = Field(description="absolute path of runs/<run_id>/services.json")
    system_id: str
    system_config_sha256: str = Field(pattern=SHA_RE)
    model_manifest_sha256: str = Field(pattern=SHA_RE)
    run_id: str
    draw_index: int = Field(default=0, ge=0)
    view: str = "full"
    mode: Literal["live", "replay"] = "replay"
    live_audit_fraction: float = Field(default=0.02, ge=0.0, le=1.0)
    request_timeout_sec: float = Field(default=900.0, gt=0)
    max_generated_tokens: int = Field(default=8192, gt=0)
    max_calls: int = Field(default=1, gt=0)
    max_profile_draws: int = Field(default=1, ge=0)


def live_audit_selected(request_id: str, fraction: float) -> bool:
    """Deterministic, outcome-blind selection from the request identity."""
    return int(request_id[:8], 16) < int(fraction * 0x1_0000_0000)


class PerturbEvalAgent(BaseAgent):
    options_model: ClassVar[type[AgentOptions]] = PerturbEvalOptions

    @staticmethod
    def name() -> str:
        return "perturb-eval"

    def version(self) -> str | None:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    # ------------------------------------------------------------------ sandbox I/O
    async def _exec_ok(self, environment: BaseEnvironment, cmd: str) -> None:
        r = await environment.exec(cmd, timeout_sec=120)
        if r.return_code != 0:
            raise AgentSetupFailure(f"sandbox command failed rc={r.return_code}: {(r.stderr or '')[:300]}")

    async def _put(self, environment: BaseEnvironment, tmp: Path, name: str, data: bytes, target: str) -> None:
        p = tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        try:
            await environment.upload_file(p, target)
        except Exception as e:  # noqa: BLE001
            raise AgentSetupFailure(f"upload to {target} failed: {type(e).__name__}: {e}") from e

    # ------------------------------------------------------------------ service
    async def _call(self, url: str, token: str, payload: bytes, timeout: float) -> dict[str, Any]:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0), trust_env=False) as c:
                r = await c.post(f"{url}/v1/predict", content=payload,
                                 headers={"authorization": f"Bearer {token}", "content-type": "application/json"})
        except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError,
                httpx.TimeoutException, httpx.NetworkError) as e:
            raise PredictionServiceUnavailable(f"{type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise PredictionServiceProtocolError(f"HTTP {r.status_code}")
        try:
            return json.loads(r.content)
        except ValueError as e:
            raise PredictionServiceProtocolError("response is not JSON") from e

    # ------------------------------------------------------------------ main
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        try:
            await self._run(instruction, environment, context)
        except PerturbEvalAgentError:
            raise
        except Exception as e:  # noqa: BLE001 - anything unexpected is infrastructure, never a scored zero
            raise PerturbEvalInfraError(f"{type(e).__name__}: {e}") from e

    async def _run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        o: PerturbEvalOptions = self.options  # type: ignore[assignment]
        try:
            episode, ep_sha = parse_instruction_episode(instruction)
        except (ValueError, ValidationError) as e:
            raise AgentSetupFailure(f"instruction does not carry a valid public episode: {e}") from e
        services = read_services(Path(o.services_file))
        if o.service not in services:
            raise PredictionServiceUnavailable(f"service {o.service!r} not registered")
        svc = services[o.service]
        if svc.model_manifest_sha256 != o.model_manifest_sha256 or svc.system_id != o.system_id \
                or svc.system_config_sha256 != o.system_config_sha256:
            raise IncompatibleModelManifest("registered service differs from the declared system/manifest")
        token = read_token(svc.token_file)

        rid = compute_request_id(run_id=o.run_id, system_config_sha256=o.system_config_sha256,
                                 model_manifest_sha256=o.model_manifest_sha256, episode_public_sha256=ep_sha,
                                 view=o.view, draw_index=o.draw_index)
        seed = derived_seed(episode.episode_id, o.draw_index)
        live_audit = live_audit_selected(rid, o.live_audit_fraction)
        envelope_base = {"schema_version": SCHEMA_VERSION, "episode_id": episode.episode_id,
                         "episode_public_sha256": ep_sha, "request_id": rid, "run_id": o.run_id,
                         "system_id": o.system_id, "model_manifest_sha256": o.model_manifest_sha256,
                         "draw_index": o.draw_index, "seed": seed, "oracle": False}
        log: dict[str, Any] = {"request_id": rid, "service": o.service, "mode": o.mode, "live_audit": live_audit}
        context.metadata = {**(context.metadata or {}), "pe_request_id": rid, "pe_live_audit": live_audit}

        with tempfile.TemporaryDirectory(prefix="pe-agent-") as td:
            tmp = Path(td)
            await self._exec_ok(environment, f"mkdir -p /app/public {ARTIFACTS}/profiles")
            await self._put(environment, tmp, "episode.json", canonical_bytes(episode), "/app/public/episode.json")
            in_prog = ExecutionEnvelope.model_validate({
                **envelope_base, "status": "in_progress", "finish_reason": None, "error_code": None,
                "usage": Usage.unmeasured().model_dump(), "raw_output_ref": None, "raw_output_sha256": None,
                "input_transform_sha256": None, "served_from": "generated", "submission": None, "profiles": []})
            await self._put(environment, tmp, "execution.inprog.json", canonical_bytes(in_prog),
                            f"{ARTIFACTS}/execution.json")

            req = {"protocol_version": PROTOCOL_VERSION, "request_id": rid, "run_id": o.run_id,
                   "episode_public_hash": ep_sha, "system_id": o.system_id,
                   "model_manifest_hash": o.model_manifest_sha256, "episode": episode.model_dump(mode="json"),
                   "instruction_sha256": sha256_bytes(instruction.encode("utf-8")),
                   "budget": {"max_generated_tokens": o.max_generated_tokens, "max_calls": o.max_calls,
                              "max_profile_draws": o.max_profile_draws, "timeout_s": o.request_timeout_sec},
                   "seed": seed, "draw_index": o.draw_index, "view": o.view, "profile_handles": [],
                   "replay_only": (o.mode == "replay") and not live_audit, "bypass_ledger": live_audit}
            t0 = time.monotonic()
            raw = await self._call(svc.url, token, canonical_bytes(req), o.request_timeout_sec + 30.0)
            log["service_wall_s"] = round(time.monotonic() - t0, 3)
            try:
                resp = RESPONSE.validate_python(raw)
            except ValidationError as e:
                raise PredictionServiceProtocolError(f"off-protocol response: {e.errors()[:3]}") from e
            if resp.request_id != rid:
                raise PredictionServiceProtocolError("response request_id mismatch")
            log["status"] = resp.status
            if resp.status == "service_error":
                log["error_code"] = resp.error_code
                self._write_log(log)
                if resp.error_code == "manifest_mismatch":
                    raise IncompatibleModelManifest(resp.detail)
                if resp.error_code == "input_contract_mismatch":
                    raise PredictionServiceProtocolError(resp.detail)
                if resp.error_code in ("engine_unavailable", "timeout"):
                    raise PredictionServiceUnavailable(f"{resp.error_code}: {resp.detail}")
                raise PerturbEvalInfraError(f"{resp.error_code}: {resp.detail}")
            if resp.status == "unsupported_interface":
                self._write_log(log)
                raise PerturbEvalInfraError(f"unsupported_interface reached a trial: {resp.detail}")
            if resp.system_manifest_hash != o.model_manifest_sha256:
                raise IncompatibleModelManifest("served manifest differs from declared manifest")
            expected_served = {"ledger_replay"} if req["replay_only"] else {"generated", "ledger_replay"}
            if live_audit:
                expected_served = {"generated"}
            if resp.served_from not in expected_served:
                raise PredictionServiceProtocolError(f"served_from={resp.served_from} not allowed here")

            usage = resp.usage
            terminal: dict[str, Any] = {
                **envelope_base, "status": resp.status, "finish_reason": resp.finish_reason, "error_code": None,
                "usage": usage.model_dump(), "raw_output_ref": resp.native_output_ref,
                "raw_output_sha256": resp.native_output_sha256, "input_transform_sha256": resp.input_transform_hash,
                "served_from": resp.served_from, "submission": None, "profiles": []}
            if resp.status in ("ok", "abstained"):
                sub = resp.submission
                if sub.episode_id != episode.episode_id:
                    raise PredictionServiceProtocolError("submission episode_id mismatch")
                by_name = {p["name"]: p for p in resp.profiles}
                if len(by_name) != len(resp.profiles):
                    raise PredictionServiceProtocolError("duplicate profile names")
                for art in sub.profile_artifacts:
                    name = art.path[len("profiles/"):-len(".npz")]
                    h = by_name.pop(name, None)
                    if h is None or h.get("sha256") != art.sha256 or h.get("handle") != art.sha256:
                        raise PredictionServiceProtocolError(f"profile {art.path} not backed by a handle")
                    src = Path(svc.run_dir) / "profiles" / art.sha256[:2] / f"{art.sha256}.npz"
                    try:
                        data = read_regular_file(src, MAX_PROFILE_BYTES)
                        if sha256_bytes(data) != art.sha256:
                            raise UnsafeArtifact("profile store bytes do not match the handle")
                        load_npz_safe(src)
                    except (UnsafeArtifact, OSError) as e:
                        raise PerturbEvalInfraError(f"profile store: {e}") from e
                    await self._put(environment, tmp, f"profiles/{name}.npz", data, f"{ARTIFACTS}/{art.path}")
                    terminal["profiles"].append({"path": art.path, "sha256": art.sha256, "size_bytes": len(data)})
                if by_name:
                    raise PredictionServiceProtocolError("service returned profiles the submission does not cite")
                sub_bytes = canonical_bytes(sub)
                await self._put(environment, tmp, "submission.json", sub_bytes, f"{ARTIFACTS}/submission.json")
                terminal["submission"] = {"path": "submission.json", "sha256": sha256_bytes(sub_bytes),
                                          "size_bytes": len(sub_bytes)}
            else:  # invalid_output / length_limit: a model failure, scored as zero by the verifier
                terminal["error_code"] = resp.failure.code
                if resp.native_output_ref is None:
                    raise PredictionServiceProtocolError("model failure without a preserved raw output")
            env = ExecutionEnvelope.model_validate(terminal)
            await self._put(environment, tmp, "execution.json", canonical_bytes(env), f"{ARTIFACTS}/execution.json")

        context.n_input_tokens = usage.prompt_tokens
        context.n_output_tokens = usage.generated_tokens
        context.metadata = {**(context.metadata or {}), "pe_status": resp.status, "pe_served_from": resp.served_from,
                            "pe_finish_reason": resp.finish_reason, "pe_reasoning_tokens": usage.reasoning_tokens,
                            "pe_envelope_sha256": sha256_obj(env)}
        log.update(served_from=resp.served_from, envelope_sha256=sha256_obj(env))
        self._write_log(log)

    def _write_log(self, log: dict[str, Any]) -> None:
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "perturb_eval_agent.json").write_text(json.dumps(log, sort_keys=True, indent=1))
        except OSError:
            pass
