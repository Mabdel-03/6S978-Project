"""Native-model batch arm over bm Harbor datasets.

The `native` arm is the BioMirage protocol: the released model gets one call in its own released prompt
format, built ONLY from the task's agent-visible inputs (environment/inputs.json) plus the payload behind
the handles in those inputs (what the model's encoder reads). It is the batch equivalent of the `direct`
arm: the same task directories, the same verifier (bm_scoring), no sandbox per item, so 10^4-item sweeps
fit in a few GPU-hours. Harness arms run the same tasks through Harbor proper.

Runner scripts (one per model; each runs inside that model's own environment, so this module imports only
the stdlib) do:

    from dnaharness.bm.runner import iter_tasks, AnswerWriter
    w = AnswerWriter(out_dir / "answers.jsonl")            # resumable: skips task_names already written
    for t in iter_tasks(dataset_dir, skip=w.done):         # t.inputs, t.payload (handle -> entry), t.name
        ...; w.write(t.name, answer=text, raw=full_generation, meta={...})

and are launched as `python -m dnaharness.bm.models.<model> --dataset <dir> [<dir> ...] --out <dir>`.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Set

_HANDLE = re.compile(r"<[A-Z]+:[0-9a-f]{16}>")


@dataclass
class Task:
    name: str
    dataset: str            # condition directory name
    inputs: dict
    payload: Dict[str, dict]
    dir: Path


def load_payload(family_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    p = Path(family_dir) / "_meta" / "payload.jsonl"
    if p.exists():
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[d["handle"]] = d
    return out


def _handles(obj) -> Set[str]:
    return set(_HANDLE.findall(json.dumps(obj)))


def iter_tasks(dataset_dir, skip: Iterable[str] = (), limit: int = 0, shard: str = "") -> Iterator[Task]:
    """Tasks of one condition dir (<family_dir>/<condition>), sorted by name. shard='i/n' keeps every n-th."""
    d = Path(dataset_dir)
    payload_all = load_payload(d.parent)
    skip = set(skip)
    names = sorted(p.name for p in d.iterdir() if (p / "environment" / "inputs.json").exists())
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        names = names[i::n]
    k = 0
    for name in names:
        if name in skip:
            continue
        tdir = d / name
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        pl = {h: payload_all[h] for h in _handles(inputs) if h in payload_all}
        yield Task(name=name, dataset=d.name, inputs=inputs, payload=pl, dir=tdir)
        k += 1
        if limit and k >= limit:
            return


class AnswerWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: Set[str] = set()
        if self.path.exists():
            with open(self.path) as fh:
                for line in fh:
                    try:
                        self.done.add(json.loads(line)["task_name"])
                    except Exception:
                        pass
        self.fh = open(self.path, "a")

    def write(self, task_name: str, answer: Optional[str], raw: Optional[str] = None, meta: Optional[dict] = None):
        self.fh.write(json.dumps({"task_name": task_name, "answer": answer, "raw": raw, "meta": meta or {}}) + "\n")
        self.fh.flush()
        self.done.add(task_name)

    def close(self):
        self.fh.close()


def out_dir_for(family: str, model: str, condition: str, root: Optional[str] = None) -> Path:
    root = root or os.environ.get("DNAH_ROOT", "/orcd/data/lhtsai/001/mabdel03/6S978")
    return Path(root) / "bm_runs" / family / model / condition
