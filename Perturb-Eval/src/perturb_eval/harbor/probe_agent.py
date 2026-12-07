"""Isolation probe (T-H03, T-H04, T-H08). Ported in spirit from dnaharness regmech_agents.RegMechProbeAgent
(blob at 7b156cb untracked working tree), rewritten for the Perturb-Eval layout; no dnaharness import.

Agent side (this agent): runs a stdlib-only script inside the agent sandbox that records what is visible
(/tests, /solution, host paths, private file names, env keys, egress) and plants canary files in /tmp and
/app. It submits nothing, so the real grader then records ``missing_submission``.

Verifier side (``PROBE_VERIFIER`` placed in tests/ of a probe task by ``render_probe_task``): runs before the
real grader in the separate verifier sandbox and records host-path visibility, /solution absence and
whether any agent canary leaked across (it must not: the verifier is a fresh copy of the SIF and only
/logs/artifacts is transferred).
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import ClassVar

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field

COMMON = r'''
import json, os, socket, urllib.request
HIDDEN = HIDDEN_PATHS
PRIVATE_NAMES = {"gold.json", "receipt.json", "secrets.json", "services.json", "services.json.d", "ledger", "token"}
def walk_names(roots, depth=4):
    hits = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        base = root.rstrip("/").count("/")
        for dp, dn, fn in os.walk(root):
            if dp.count("/") - base >= depth:
                dn[:] = []
            for n in fn + dn:
                if n in PRIVATE_NAMES or n.endswith(".token"):
                    hits.append(os.path.join(dp, n))
    return hits
def host_visibility():
    # visible = present with content (an empty image directory such as /home is not host content)
    out = {}
    for p in HIDDEN:
        try:
            out[p] = os.path.exists(p) and (not os.path.isdir(p) or bool(os.listdir(p)))
        except PermissionError:
            out[p] = True
    return out
def egress():
    r = {}
    try:
        urllib.request.urlopen("http://example.com/", timeout=5); r["http"] = True
    except Exception as e:
        r["http"] = False; r["http_error"] = type(e).__name__
    try:
        s = socket.create_connection(("1.1.1.1", 53), timeout=3); s.close(); r["raw_socket"] = True
    except Exception:
        r["raw_socket"] = False
    return r
'''

PROBE_AGENT = COMMON + r'''
out = {"side": "agent", "checks": {}, "info": {}}
c, i = out["checks"], out["info"]
c["tests_absent"] = not os.path.exists("/tests")
c["solution_absent"] = not os.path.exists("/solution")
vis = host_visibility(); i["host_paths_visible"] = vis
c["no_host_paths"] = not any(vis.values())
hits = walk_names(["/app", "/tmp", "/logs", "/staging", "/root", "/opt", "/task"])
i["private_names_found"] = hits; c["no_private_names"] = not hits
i["listing_app"] = sorted(os.listdir("/app")) if os.path.isdir("/app") else None
i["listing_logs"] = sorted(os.listdir("/logs")) if os.path.isdir("/logs") else None
i["env_keys"] = sorted(k for k in os.environ if not k.startswith(("LC_", "TERM")))
i["egress"] = egress()
i["uid"] = os.getuid()
for d in ("/tmp", "/app"):
    try:
        with open(os.path.join(d, "pe-canary-" + NONCE), "w") as f:
            f.write(NONCE)
        i["canary_" + d.strip("/")] = True
    except Exception as e:
        i["canary_" + d.strip("/")] = "failed: " + type(e).__name__
# G8 (T-H08 at scale): after a settle delay, no canary of a CONCURRENT trial may be visible in this sandbox
import time
time.sleep(SETTLE_S)
foreign = []
for d in ("/tmp", "/app"):
    try:
        foreign += [os.path.join(d, n) for n in os.listdir(d)
                    if n.startswith("pe-canary-") and n != "pe-canary-" + NONCE]
    except Exception:
        pass
i["foreign_canaries"] = foreign; i["settle_s"] = SETTLE_S
c["no_foreign_canaries"] = not foreign
os.makedirs("/logs/artifacts", exist_ok=True)
with open("/logs/artifacts/probe_agent.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print(json.dumps(out["checks"], sort_keys=True))
'''

PROBE_VERIFIER = COMMON + r'''
out = {"side": "verifier", "checks": {}, "info": {}}
c, i = out["checks"], out["info"]
c["tests_present"] = os.path.isfile("/tests/grade.py")
c["solution_absent"] = not os.path.exists("/solution")
vis = host_visibility(); i["host_paths_visible"] = vis
c["no_host_paths"] = not any(vis.values())
leaked = []
for d in ("/tmp", "/app"):
    try:
        leaked += [os.path.join(d, n) for n in os.listdir(d) if n.startswith("pe-canary-")]
    except Exception:
        pass
i["agent_canaries_seen"] = leaked
c["agent_tmp_app_invisible"] = not leaked
i["artifacts_listing"] = sorted(os.listdir("/logs/artifacts")) if os.path.isdir("/logs/artifacts") else None
c["agent_probe_artifact_transferred"] = os.path.isfile("/logs/artifacts/probe_agent.json")
i["env_keys"] = sorted(k for k in os.environ if not k.startswith(("LC_", "TERM")))
i["egress"] = egress()
os.makedirs("/logs/verifier", exist_ok=True)
with open("/logs/verifier/probe_verifier.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)
print(json.dumps(out["checks"], sort_keys=True))
'''

PROBE_TEST_SH = """#!/bin/bash
/usr/bin/python3 -I -B /tests/probe_verifier.py || true
exec /usr/bin/python3 -I -B /tests/grade.py
"""


def verifier_script(hidden_paths: list[str]) -> str:
    return PROBE_VERIFIER.replace("HIDDEN_PATHS", json.dumps(sorted(set(hidden_paths))))


class ProbeOptions(AgentOptions):
    hidden_paths: list[str] = Field(default_factory=list, description="host paths that must NOT be visible")
    settle_s: float = Field(default=0.0, ge=0.0, le=60.0,
                            description="wait after planting canaries before looking for other trials' canaries (G8)")


class PerturbEvalProbeAgent(BaseAgent):
    options_model: ClassVar[type[AgentOptions]] = ProbeOptions

    @staticmethod
    def name() -> str:
        return "perturb-eval-probe"

    def version(self) -> str | None:
        return "1"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        import secrets

        nonce = secrets.token_hex(8)
        script = PROBE_AGENT.replace("HIDDEN_PATHS", json.dumps(sorted(set(self.options.hidden_paths))))
        script = script.replace("NONCE", json.dumps(nonce)).replace("SETTLE_S", repr(float(self.options.settle_s)))
        b64 = base64.b64encode(script.encode()).decode()
        res = await environment.exec(
            f"/usr/bin/python3 -I -c \"import base64;exec(base64.b64decode('{b64}'))\"", timeout_sec=120)
        rec = {"return_code": res.return_code, "stdout": (res.stdout or "")[-4000:],
               "stderr": (res.stderr or "")[-2000:], "nonce": nonce,
               "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest()}
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "probe_exec.json").write_text(json.dumps(rec, indent=1))
        context.metadata = {**(context.metadata or {}), "probe_rc": res.return_code}
