"""Harbor 0.27 task-tree renderers (spec §16, §19).

* Docker tree: exact §16.2 layout with separate environment/ and tests/ build contexts.
* Singularity (ORCD) tree: no Dockerfiles, no environment/files/, docker_image = checksummed SIF,
  verifier environment_mode = "separate" (fresh copy of the same SIF; private tests uploaded only for
  verification), honest network declaration (`public` + metadata network_enforcement).

The public episode travels in instruction.md (fenced JSON, hash in metadata) and the trusted agent
uploads it to /app/public/episode.json. Private gold, the receipt and a private copy of the episode
live only in tests/. The vendored grader runtime is copied into tests/runtime/.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..hashing import canonical_bytes, sha256_obj
from ..schemas.episode import Episode
from ..schemas.gold import Gold
from ..scoring.episode_scorer import SCORER_VERSION

PKG = Path(__file__).resolve().parents[1]  # src/perturb_eval
TEMPLATES = Path(__file__).resolve().parent / "templates"
BENCHMARK_VERSION = "0.1.0"
VENDORED = ["__init__.py", "hashing.py", "schemas", "scoring"]
VENDOR_SKIP = {"export.py", "__pycache__"}
GRADER_PINS = {"pydantic": "2.14.4", "numpy": "2.5.5"}  # must equal the SIF grader runtime lock
# python:3.12-slim multi-arch index digest, resolved from Docker Hub 2026-12-06 (harbor lint unpinned-image)
DOCKER_BASE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"


@dataclass
class TaskBundle:
    task_name: str  # opaque, e.g. pe-<12hex>; never encodes the class
    episode: Episode
    gold: Gold
    oracle_submission: bytes | None
    oracle_execution: bytes | None
    metadata: dict[str, Any] = field(default_factory=dict)
    extra_tests: dict[str, bytes] = field(default_factory=dict)  # private verifier files, e.g. gold_profile.npz
    oracle_profiles: dict[str, bytes] = field(default_factory=dict)  # profiles/<name>.npz for the oracle

    @property
    def episode_sha256(self) -> str:
        return sha256_obj(self.episode)

    @property
    def receipt(self) -> dict[str, Any]:
        return {"episode_id": self.episode.episode_id, "episode_public_sha256": self.episode_sha256,
                "scorer_version": SCORER_VERSION, "task_name": self.task_name}


def vendor_runtime(dest: Path) -> None:
    root = dest / "perturb_eval"
    root.mkdir(parents=True, exist_ok=True)
    for item in VENDORED:
        src = PKG / item
        if src.is_dir():
            shutil.copytree(src, root / item, ignore=shutil.ignore_patterns(*VENDOR_SKIP))
        else:
            shutil.copy2(src, root / item)


def episode_json_text(ep: Episode) -> str:
    return canonical_bytes(ep).decode("utf-8")


def render_instruction(ep: Episode) -> str:
    tmpl = (TEMPLATES / "instruction.md.tmpl").read_text()
    question = ep.question or f"Task family {ep.task_family} ({ep.track.value} track)."
    return tmpl.format(question=question, max_claims=ep.output_contract.max_claims,
                       episode_sha256=sha256_obj(ep), episode_json=episode_json_text(ep))


def parse_instruction_episode(instruction: str) -> tuple[Episode, str]:
    """Extract the fenced public episode from instruction.md and verify its declared hash."""
    marker = "```json perturb-eval-episode\n"
    i = instruction.index(marker) + len(marker)
    j = instruction.index("\n```", i)
    ep = Episode.model_validate_json(instruction[i:j])
    declared = instruction.split("perturb-eval public episode sha256: ", 1)[1].split(" ", 1)[0].strip()
    actual = sha256_obj(ep)
    if declared != actual:
        raise ValueError("instruction episode hash mismatch")
    return ep, actual


def _write_tests(tests: Path, b: TaskBundle) -> None:
    tests.mkdir(parents=True)
    shutil.copy2(TEMPLATES / "test.sh", tests / "test.sh")
    (tests / "test.sh").chmod(0o755)
    shutil.copy2(TEMPLATES / "grade.py", tests / "grade.py")
    vendor_runtime(tests / "runtime")
    (tests / "gold.json").write_bytes(canonical_bytes(b.gold))
    (tests / "episode.json").write_bytes(canonical_bytes(b.episode))
    (tests / "receipt.json").write_bytes(canonical_bytes(b.receipt))
    for name, data in sorted(b.extra_tests.items()):
        if "/" in name or name in ("gold.json", "episode.json", "receipt.json", "grade.py", "test.sh"):
            raise ValueError(f"refusing extra test file {name!r}")
        (tests / name).write_bytes(data)


def _write_solution(sol: Path, b: TaskBundle) -> None:
    if b.oracle_submission is None or b.oracle_execution is None:
        return
    sol.mkdir(parents=True)
    shutil.copy2(TEMPLATES / "solve.sh", sol / "solve.sh")
    (sol / "solve.sh").chmod(0o755)
    (sol / "submission.json").write_bytes(b.oracle_submission)
    (sol / "execution.json").write_bytes(b.oracle_execution)
    if b.oracle_profiles:
        (sol / "profiles").mkdir()
        for rel, data in sorted(b.oracle_profiles.items()):
            name = rel.removeprefix("profiles/")
            if "/" in name or not name.endswith(".npz"):
                raise ValueError(f"refusing oracle profile path {rel!r}")
            (sol / "profiles" / name).write_bytes(data)


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(type(v))


def _toml(sections: dict[str, dict[str, Any]], top: dict[str, Any]) -> str:
    lines = [f"{k} = {_toml_value(v)}" for k, v in top.items()]
    for name, body in sections.items():
        lines.append("")
        lines.append(f"[{name}]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in body.items()]
    return "\n".join(lines) + "\n"


def task_toml_singularity(b: TaskBundle, sif_path: str, sif_sha256: str, agent_timeout: float,
                          verifier_timeout: float, cpus: int = 1, memory_mb: int = 2048) -> tuple[str, dict]:
    meta = {"benchmark": "Perturb-Eval", "benchmark_version": BENCHMARK_VERSION,
            "backend_profile": "orcd_singularity", "network_enforcement": "host_shared_trusted_adapter",
            "sif_sha256": sif_sha256, "scorer_version": SCORER_VERSION,
            "episode_public_sha256": b.episode_sha256, "task_family": b.episode.task_family,
            **b.metadata}
    sections = {
        "task": {"name": f"perturb-eval/{b.task_name}"},
        "metadata": meta,
        "agent": {"timeout_sec": float(agent_timeout)},
        "verifier": {"timeout_sec": float(verifier_timeout), "environment_mode": "separate"},
        "environment": {"docker_image": sif_path, "workdir": "/app", "cpus": cpus, "memory_mb": memory_mb,
                        "network_mode": "public"},
    }
    return _toml(sections, {"schema_version": "1.4"}), sections


def task_toml_docker(b: TaskBundle, agent_timeout: float, verifier_timeout: float) -> tuple[str, dict]:
    meta = {"benchmark": "Perturb-Eval", "benchmark_version": BENCHMARK_VERSION,
            "backend_profile": "docker_strict", "network_enforcement": "container_no_network",
            "scorer_version": SCORER_VERSION, "episode_public_sha256": b.episode_sha256,
            "task_family": b.episode.task_family, **b.metadata}
    sections = {
        "task": {"name": f"perturb-eval/{b.task_name}"},
        "metadata": meta,
        "agent": {"timeout_sec": float(agent_timeout), "user": "agent"},
        "environment": {"cpus": 1, "memory_mb": 2048, "storage_mb": 4096, "network_mode": "no-network",
                        "workdir": "/app"},
        "verifier": {"timeout_sec": float(verifier_timeout), "environment_mode": "separate",
                     "network_mode": "no-network"},
        "verifier.environment": {"cpus": 1, "memory_mb": 2048, "storage_mb": 4096, "network_mode": "no-network",
                                 "workdir": "/grader"},
    }
    return _toml(sections, {"schema_version": "1.4"}), sections


DOCKER_AGENT = f"""FROM {DOCKER_BASE}
RUN useradd --uid 1000 --create-home agent \\
    && mkdir -p /app/public /logs/artifacts \\
    && chown agent:agent /logs/artifacts
COPY public/ /app/public/
WORKDIR /app
USER agent
"""

DOCKER_VERIFIER = f"""FROM {DOCKER_BASE}
RUN pip install --no-cache-dir pydantic=={{pydantic}} numpy=={{numpy}}
WORKDIR /grader
COPY . /tests/
"""


def render_task(task_dir: Path, b: TaskBundle, backend: str, *, sif_path: str | None = None,
                sif_sha256: str | None = None, agent_timeout: float = 3600.0,
                verifier_timeout: float = 300.0) -> dict:
    if task_dir.exists():
        raise FileExistsError(task_dir)
    task_dir.mkdir(parents=True)
    (task_dir / "instruction.md").write_text(render_instruction(b.episode))
    if backend == "singularity":
        if not sif_path or not sif_sha256:
            raise ValueError("singularity rendering needs a checksummed SIF path")
        text, sections = task_toml_singularity(b, sif_path, sif_sha256, agent_timeout, verifier_timeout)
    elif backend == "docker":
        text, sections = task_toml_docker(b, agent_timeout, verifier_timeout)
        env = task_dir / "environment"
        (env / "public").mkdir(parents=True)
        (env / "Dockerfile").write_text(DOCKER_AGENT)
        (env / "public" / "episode.json").write_bytes(canonical_bytes(b.episode))
    else:
        raise ValueError(backend)
    (task_dir / "task.toml").write_text(text)
    _write_tests(task_dir / "tests", b)
    if backend == "docker":
        (task_dir / "tests" / "Dockerfile").write_text(DOCKER_VERIFIER.format(**GRADER_PINS))
    _write_solution(task_dir / "solution", b)
    return sections


def roundtrip_check(task_toml_text: str, declared: dict[str, dict[str, Any]]) -> list[str]:
    """T-H01: parse with the pinned Harbor TaskConfig and confirm no declared field was lost."""
    from harbor.models.task.config import TaskConfig  # lazy: harbor extra only

    cfg = TaskConfig.model_validate_toml(task_toml_text)
    dumped = TaskConfig.model_validate_toml(cfg.model_dump_toml())
    problems: list[str] = []
    for sec, body in declared.items():
        if sec == "task":
            if dumped.task is None or dumped.task.name != body["name"]:
                problems.append("task.name lost")
            continue
        if sec == "metadata":
            for k, v in body.items():
                if dumped.metadata.get(k) != v:
                    problems.append(f"metadata.{k} lost")
            continue
        obj: Any = dumped
        for part in sec.split("."):
            obj = getattr(obj, part)
        for k, v in body.items():
            got = getattr(obj, k)
            got = getattr(got, "value", got)
            if got != v:
                problems.append(f"{sec}.{k}: {got!r} != {v!r}")
    return problems


def render_probe_task(task_dir: Path, b: TaskBundle, *, sif_path: str, sif_sha256: str,
                      hidden_paths: list[str]) -> dict:
    """A normal singularity task plus a verifier-side isolation probe that runs before the real grader."""
    from .probe_agent import PROBE_TEST_SH, verifier_script

    sections = render_task(task_dir, b, "singularity", sif_path=sif_path, sif_sha256=sif_sha256)
    (task_dir / "tests" / "probe_verifier.py").write_text(verifier_script(hidden_paths))
    (task_dir / "tests" / "test.sh").write_text(PROBE_TEST_SH)
    (task_dir / "tests" / "test.sh").chmod(0o755)
    return sections


def patch_scorer_version(task_dir: Path, new_version: str) -> None:
    """T-H06 helper: rewrite the vendored scorer version (and the receipt) of an already-rendered task."""
    rt = task_dir / "tests" / "runtime" / "perturb_eval" / "scoring" / "episode_scorer.py"
    src = rt.read_text()
    old = f'SCORER_VERSION = "{SCORER_VERSION}"'
    if old not in src:
        raise ValueError("vendored scorer version line not found")
    rt.write_text(src.replace(old, f'SCORER_VERSION = "{new_version}"'))
    rec_p = task_dir / "tests" / "receipt.json"
    rec = json.loads(rec_p.read_text())
    rec["scorer_version"] = new_version
    rec_p.write_bytes(canonical_bytes(rec))
