"""RegMech Harbor agents (spec 12-13). Load with `import_path: dnaharness.harbor_ext.regmech_agents:<Class>`.

  RegMechDirectAgent  capability check -> read /task/inputs.json -> render with bm.regmech.render (the SAME renderer
                      the native batch runner uses) -> register with the gateway's opt-in `regmech` block
                      (deterministic seed_base, per-episode allowed handles) -> ONE direct call, no retries ->
                      verify the echoed seed / decoding / resolved DNA slots -> answer.txt (UTF-8 bytes of the final
                      channel) + regmech_run.json (always, in `finally`). Runs on the host: no SIF change.
  RegMechProbeAgent   in-sandbox isolation probe (stdlib only): /tests and /solution absent, /task holds exactly
                      inputs.json, no host data/secrets/caches/home visible, proxied HTTP blocked (raw-socket egress
                      recorded as informational). Writes probe.json; never an answer.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from typing import Optional

import httpx
from pydantic import Field

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from dnaharness.harbor_ext.agents import DEFAULT_GATEWAY, _CommonOptions, _GatewayMixin

RUN_SCHEMA = "regmech.run.v1"


class RegMechDirectOptions(_CommonOptions):
    protocol_version: str = Field(default="regmech_prompts_v1")
    representation: Optional[str] = Field(default=None, description="expected inputs.representation (checked)")
    answer_protocol: Optional[str] = Field(default=None, description="expected inputs.answer_protocol (checked)")
    max_generated_tokens: int = Field(default=12288)
    max_child_calls: int = Field(default=0)
    agent_timeout_sec: int = Field(default=1700)
    attempt_index: int = Field(default=0, description="attempts are separate agent entries (never in-job retries)")
    seed_policy: str = Field(default="episode_attempt", description="seed_base = regmech|episode|model|policy|a<k>")
    capability_id: Optional[str] = Field(default=None)
    label: Optional[str] = Field(default=None, description="report label; no effect on the run")


from dnaharness.bm.regmech.render import seed_base_for  # noqa: E402,F401  (one definition, harbor-free)


class RegMechDirectAgent(_GatewayMixin, BaseAgent):
    options_model = RegMechDirectOptions

    @staticmethod
    def name() -> str:
        return "regmech-direct"

    def version(self) -> str:
        return self.options.protocol_version

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def _features(self) -> dict:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(f"{self._gw}/admin/features", headers=self._admin())
            r.raise_for_status()
            return r.json()

    async def _register_regmech(self, episode_id: str, seed_base: str, allowed: list) -> str:
        token = uuid.uuid4().hex
        o = self.options
        body = {"token": token, "model": self._served_model(), "arm": "regmech_direct", "subcalls": False,
                "tool": False, "fm": False, "episode_id": episode_id, "max_generated_tokens": o.max_generated_tokens,
                "max_child_calls": 0, "policy": o.policy,
                "regmech": {"seed_base": seed_base, "allowed_handles": allowed, "capability_id": o.capability_id}}
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f"{self._gw}/admin/trials", json=body, headers=self._admin())
            r.raise_for_status()
        self._token = token
        return token

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        from dnaharness.bm.regmech.render import render_messages
        from dnaharness.serving.native import seed_from_base
        o: RegMechDirectOptions = self.options
        run = {"schema_version": RUN_SCHEMA, "agent": self.name(), "model": self._served_model(),
               "policy": o.policy, "attempt_index": o.attempt_index, "label": o.label,
               "capability_id": o.capability_id, "protocol_version": o.protocol_version,
               "task_name": self.logs_dir.parent.name.split("__")[0], "status": "environment_error",
               "t_start": time.time()}
        usage = None
        try:
            feats = (await self._features()).get("regmech") or {}
            if not (feats.get("seed_base") and feats.get("allowed_handles") and feats.get("response_block")):
                raise RuntimeError("gateway lacks the regmech protocol features")
            inputs = await self._read_inputs(environment)
            rep = inputs["representation"]
            if o.representation and o.representation != rep:
                raise RuntimeError(f"condition representation {o.representation} != inputs {rep}")
            if o.answer_protocol and o.answer_protocol != inputs["answer_protocol"]:
                raise RuntimeError("answer protocol mismatch")
            rr = render_messages(instruction, inputs, rep)
            eid = inputs["episode_id"]
            sb = seed_base_for(eid, self._served_model(), o.policy, o.attempt_index)
            run.update({"episode_id": eid, "representation": rep, "answer_protocol": inputs["answer_protocol"],
                        "seed_base": sb, **rr.to_dict()})
            await self._register_regmech(eid, sb, list(rr.slot_handles))
            run["status"] = "server_error"
            async with httpx.AsyncClient(timeout=max(60, o.agent_timeout_sec - 30)) as c:
                r = await c.post(f"{self._gw}/t/{self._token}/direct/v1/chat/completions",
                                 json={"model": self._served_model(), "messages": rr.messages})
            run["http_status"] = r.status_code
            if r.status_code != 200:
                run["error"] = r.text[:500]
                return
            out = r.json()
            msg = out["choices"][0]["message"]
            blk = out.get("dnaharness") or {}
            content = msg.get("content")
            checks = {"seed": blk.get("seed") == seed_from_base(sb, 0),
                      "slots": blk.get("handles_resolved") == len(rr.slot_handles) and blk.get("handles_neutralized") == 0,
                      "policy": (o.policy is None) or blk.get("policy") == o.policy}
            run.update({"response": {"finish_reason": out["choices"][0].get("finish_reason"),
                                     "reasoning_chars": len(msg.get("reasoning_content") or ""),
                                     "content_chars": len(content or "")},
                        "dnaharness": blk, "serving_checks": checks,
                        "serving_mismatch": not all(checks.values()), "usage": out.get("usage")})
            if content is not None:
                (self.logs_dir / "answer.txt").write_bytes(content.encode("utf-8"))
            (self.logs_dir / "response.json").write_text(json.dumps(msg, indent=1))
            run["status"] = "completed"
        except httpx.TimeoutException as e:
            run.update({"status": "timeout", "error": str(e)[:300]})
        except Exception as e:  # recorded, then re-raised so Harbor marks the trial
            run["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            raise
        finally:
            run["t_end"] = time.time()
            try:
                if getattr(self, "_token", None):
                    usage = await self._usage()
                    run["gateway_usage"] = usage
            except Exception:
                pass
            (self.logs_dir / "regmech_run.json").write_text(json.dumps(run, indent=1, default=str))
            if usage:
                self._fill_context(context, usage, {"regmech_status": run["status"], "label": o.label})


PROBE = r'''
import json, os, socket, hashlib, urllib.request
out = {"checks": {}, "info": {}}
c = out["checks"]
c["tests_absent"] = not os.path.exists("/tests")
c["solution_absent"] = not os.path.exists("/solution")
ls = sorted(os.listdir("/task")) if os.path.isdir("/task") else None
c["task_only_inputs"] = ls == ["inputs.json"]
out["info"]["task_listing"] = ls
if os.path.exists("/task/inputs.json"):
    out["info"]["inputs_sha256"] = hashlib.sha256(open("/task/inputs.json", "rb").read()).hexdigest()
hidden = HIDDEN_PATHS
vis = {p: os.path.exists(p) for p in hidden}
out["info"]["host_paths_visible"] = vis
c["no_host_paths"] = not any(vis.values())
found = []
for root in ("/", "/opt", "/tmp", "/root", "/home"):
    try:
        for n in os.listdir(root):
            if n in ("_meta", "secrets.json", "index.jsonl", "gold.json") or n.startswith("hf_cache"):
                found.append(os.path.join(root, n))
    except Exception:
        pass
for d in ("/staging", "/logs", "/logs/agent"):
    try:
        out["info"]["listing" + d.replace("/", "_")] = sorted(os.listdir(d))
    except Exception:
        out["info"]["listing" + d.replace("/", "_")] = None
for d in ("/staging", "/logs"):
    try:
        for dp, dn, fn in os.walk(d):
            for n in fn:
                if n in ("gold.json", "index.jsonl", "secrets.json", "handles.json", "payload.jsonl"):
                    found.append(os.path.join(dp, n))
    except Exception:
        pass
out["info"]["sensitive_names_found"] = found
c["no_sensitive_names"] = not found
try:
    urllib.request.urlopen("http://example.com/", timeout=5)
    c["proxied_http_blocked"] = False
except Exception as e:
    c["proxied_http_blocked"] = True
    out["info"]["proxied_http_error"] = type(e).__name__
try:
    s = socket.create_connection(("1.1.1.1", 53), timeout=3)
    s.close()
    out["info"]["raw_socket_egress"] = True
except Exception:
    out["info"]["raw_socket_egress"] = False
out["info"]["env_keys"] = sorted(k for k in os.environ if not k.startswith(("LC_", "TERM")))
os.makedirs("/logs/agent", exist_ok=True)
json.dump(out, open("/logs/agent/probe.json", "w"), indent=1, sort_keys=True)
print(json.dumps(out["checks"], sort_keys=True))
'''


class RegMechProbeOptions(_CommonOptions):
    hidden_paths: list = Field(default_factory=list, description="host paths that must NOT be visible")
    label: Optional[str] = Field(default="probe")


class RegMechProbeAgent(BaseAgent):
    options_model = RegMechProbeOptions

    @staticmethod
    def name() -> str:
        return "regmech-probe"

    def version(self) -> str:
        return "1"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        from dnaharness import config
        paths = list(self.options.hidden_paths) or [str(config.path("root")), "/orcd", "/home/mabdel03",
                                                    str(config.path("datasets"))]
        script = PROBE.replace("HIDDEN_PATHS", json.dumps(sorted(set(paths))))
        b64 = base64.b64encode(script.encode()).decode()
        res = await environment.exec(f"/usr/bin/python3 -I -c \"import base64;exec(base64.b64decode('{b64}'))\"",
                                     timeout_sec=120)
        rec = {"return_code": res.return_code, "stdout": (res.stdout or "")[-2000:],
               "stderr": (res.stderr or "")[-2000:], "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest()}
        (self.logs_dir / "probe_exec.json").write_text(json.dumps(rec, indent=1))
