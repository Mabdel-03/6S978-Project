"""Shared task-generation machinery (spec §7, §8.4, §9.3; plan "Task families").

* Opaque IDs: salted sha256 of stable inputs, never of outcomes or partitions; ``pe-`` + 12 hex.
* Sharding: at most ``MAX_QUERIES`` queries per episode, sizes as equal as possible, query order by a salted hash of
  the readout (outcome-blind), so shard membership cannot encode a class.
* Parent episodes: one per (condition, view); every family/profile/shard of that condition shares it, so a profile
  model generates once per parent and reuse across shards is not a repeat.
* Gene annotation: readouts and targets are canonical HGNC IDs; one ``gene_annotation`` evidence item maps every ID
  in the episode to its approved symbol (human-readable names needed to define the task are allowed, §9.3).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

from ..schemas.base import SCHEMA_VERSION

T = TypeVar("T")
MAX_QUERIES = 32
ID_SALT = "perturb-eval/v0.1.0/ids"
PROMPT_VERSION = "perturb-eval-prompt-v1"


def opaque(kind: str, *parts: Any, salt: str = ID_SALT, prefix: str = "pe") -> str:
    h = hashlib.sha256("\x1f".join([salt, kind, *map(str, parts)]).encode()).hexdigest()
    return f"{prefix}-{h[:12]}"


def salted_order(items: Sequence[T], key: Callable[[T], str], salt: str) -> list[T]:
    return sorted(items, key=lambda it: hashlib.sha256(f"{salt}\x1f{key(it)}".encode()).hexdigest())


def balanced_shards(items: Sequence[T], key: Callable[[T], str], salt: str, max_n: int = MAX_QUERIES) -> list[list[T]]:
    """Outcome-blind, near-equal shards of at most ``max_n`` items (e.g. 48 -> 24 + 24, not 32 + 16)."""
    ordered = salted_order(items, key, salt)
    n = len(ordered)
    if n == 0:
        return []
    k = math.ceil(n / max_n)
    base, extra = divmod(n, k)
    out, i = [], 0
    for s in range(k):
        size = base + (1 if s < extra else 0)
        out.append(ordered[i:i + size])
        i += size
    return out


def parent_id(condition_key: str, view: str) -> str:
    return opaque("parent", condition_key, view)


def gene_annotation_evidence(ids: Iterable[str], symbol_of: Callable[[str], str | None],
                             evidence_id: str = "genes") -> dict[str, Any]:
    pairs = []
    for h in sorted(set(ids), key=lambda x: (len(x), x)):
        pairs.append(f"{h}={symbol_of(h) or 'unknown_symbol'}")
    return {"evidence_id": evidence_id, "kind": "gene_annotation", "source": "HGNC complete set (locked)",
            "text": "Approved HGNC symbols for every gene identifier in this episode: " + "; ".join(pairs) + "."}


def output_contract(max_claims: int = 0, claims_required: bool = False, rationale_max_words: int | None = None,
                    max_json_bytes: int = 1 << 20) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "max_claims": max_claims, "max_json_bytes": max_json_bytes,
            "claims_required": claims_required, "rationale_max_words": rationale_max_words}


@dataclass
class TaskRecord:
    """One generated episode: the public JSON, the private gold JSON, and private run/stratification metadata."""

    family: str
    episode: dict[str, Any]
    gold: dict[str, Any] | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def episode_id(self) -> str:
        return self.episode["episode_id"]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    h = hashlib.sha256()
    n = 0
    with open(tmp, "w") as fh:
        for r in rows:
            line = json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
            fh.write(line)
            h.update(line.encode())
            n += 1
    tmp.replace(path)
    return n, h.hexdigest()
