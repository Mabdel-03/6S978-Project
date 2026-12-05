"""Write BioMirage-survey Harbor task directories (shared by every bm family).

    w = TaskWriter("c2s", access="eval")
    w.add(condition="wt", item_id="immune1:cell123", inputs={...}, gold={"scorer": "choice", ...},
          instruction="...", solution="CD4-positive T cell", payload={"<CELL:ab12>": {...}},
          index={"atlas": "immune1", ...})
    w.close()

Each task: <datasets>/bm-<family>/<condition>/<task_name>/ with task.toml, instruction.md,
environment/inputs.json (agent-visible), tests/{test.sh, score.py, bm_scoring.py, gold.json},
solution/solve.sh. Host-only: _meta/index.jsonl (one row per task) and _meta/payload.jsonl
(handle -> biological input), merged with what is already there so families can be built incrementally.
Task names are HMACs of (family, item, condition), so they reveal neither label nor condition.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from dnaharness import config
from dnaharness.adapters.common import (hmac_hex, reset_dir, sif_path, write_solution, write_task_toml,
                                        write_verifier)

SCORING_PY = Path(__file__).with_name("bm_scoring.py")
SCORE_PY = '''"""Convenience verifier (runs after the agent). Authoritative scores are recomputed on the host."""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from bm_scoring import score  # noqa: E402
gold = json.load(open(os.path.join(here, "gold.json")))
p = "/logs/agent/answer.txt"
answer = open(p).read().strip() if os.path.exists(p) else None
res = score(answer, gold) if answer else {"predicted": None, "mapped": False, "correct": 0}
c = res.get("correct")
os.makedirs("/logs/verifier", exist_ok=True)
json.dump({"correct": float(c or 0), "valid_output": int(bool(answer)), "mapped": int(bool(res.get("mapped")))},
          open("/logs/verifier/reward.json", "w"))
json.dump({"answer": answer, **res}, open("/logs/verifier/prediction.json", "w"))
print(json.dumps(res)[:2000])
'''


def dataset_root(family: str) -> Path:
    return config.path("datasets") / f"bm-{family}"


def bm_root(family: Optional[str] = None) -> Path:
    r = Path(config.path("root")) / "bm"
    return r / family if family else r


def runs_root(family: str) -> Path:
    return Path(config.path("root")) / "bm_runs" / family


def make_handle(kind: str, key: str, *parts: str) -> str:
    return f"<{kind}:{hmac_hex(key, '|'.join(parts), 16)}>"


class TaskWriter:
    def __init__(self, family: str, access: str, out_dir: Optional[Path] = None, sif: Optional[str] = None,
                 overwrite: bool = False, agent_timeout_sec: float = 1800.0, memory_mb: int = 3072):
        self.family, self.access, self.overwrite = family, access, overwrite
        self.out = Path(out_dir or dataset_root(family))
        self.meta = self.out / "_meta"
        self.meta.mkdir(parents=True, exist_ok=True)
        self.key = config.load_secrets(create=True)["handle_hmac_key"]
        self.sif = sif or sif_path()
        self.agent_timeout_sec, self.memory_mb = agent_timeout_sec, memory_mb
        self.index: Dict[str, dict] = self._load(self.meta / "index.jsonl", "task_name")
        self.payload: Dict[str, dict] = self._load(self.meta / "payload.jsonl", "handle")
        self.scoring_py = SCORING_PY.read_text()
        self.n_written = 0

    @staticmethod
    def _load(p: Path, k: str) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    out[d[k]] = d
        return out

    def handle(self, kind: str, item_id: str, role: str, content_id: str) -> str:
        return make_handle(kind, self.key, self.family, item_id, role, content_id)

    def task_name(self, item_id: str, condition: str) -> str:
        return f"bm-{self.family}-{hmac_hex(self.key, f'bm|{self.family}|{item_id}|{condition}', 12)}"

    def add(self, *, condition: str, item_id: str, inputs: dict, gold: dict, instruction: str,
            solution: Optional[str] = None, payload: Optional[Dict[str, dict]] = None,
            index: Optional[dict] = None, split: str = "eval") -> str:
        assert "scorer" in gold, "gold needs a `scorer` (see bm_scoring.py)"
        name = self.task_name(item_id, condition)
        tdir = self.out / condition / name
        for h, p in (payload or {}).items():
            self.payload[h] = {"handle": h, **p}
        self.index[name] = {"task_name": name, "task": f"bm-{self.family}", "family": self.family,
                            "item_id": item_id, "condition": condition, "dataset": condition, "split": split,
                            "gold": gold, **(index or {})}
        if not reset_dir(tdir, self.overwrite):
            return name
        env = tdir / "environment"
        env.mkdir()
        (env / "inputs.json").write_text(json.dumps(inputs))
        (tdir / "instruction.md").write_text(instruction)
        write_task_toml(tdir, name=name, description=f"bm-{self.family} (opaque episode)",
                        metadata={"benchmark": f"bm-{self.family}", "access": self.access, "split": split},
                        sif=self.sif, agent_timeout_sec=self.agent_timeout_sec, memory_mb=self.memory_mb)
        write_verifier(tdir, SCORE_PY, gold)
        (tdir / "tests" / "bm_scoring.py").write_text(self.scoring_py)
        if solution is not None:
            write_solution(tdir, solution)
        self.n_written += 1
        return name

    def close(self) -> dict:
        with open(self.meta / "index.jsonl", "w") as fh:
            for k in sorted(self.index):
                fh.write(json.dumps(self.index[k]) + "\n")
        with open(self.meta / "payload.jsonl", "w") as fh:
            for k in sorted(self.payload):
                fh.write(json.dumps(self.payload[k]) + "\n")
        return {"family": self.family, "out": str(self.out), "tasks_written": self.n_written,
                "index_size": len(self.index), "payload_size": len(self.payload)}
