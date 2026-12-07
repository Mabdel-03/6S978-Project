"""Support permissions and train-only fit manifests (spec §8.3, §20.1; T-L04, T-L07).

Every fitted object (baseline, calibrator, retriever, decoder adaptation) declares the parent-condition nodes it was
fitted on in a ``FitManifest``. ``preflight`` refuses to proceed when any of those nodes is not a TRAIN unit of the
split profile the object will be evaluated under, which is the T-L07 "injected held-out lineage makes preflight fail"
contract. Hard lineage components never straddle partitions (T-L01), so a train-only node set is also lineage-clean.

``SupportView`` is the only way a baseline or retriever reads treated outcomes: rows of non-permitted arms raise
``ProhibitedSupport`` even though they are present in the same outcomes file (T-L04).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

PURPOSES = {"fit": ("train",), "retrieve": ("train",), "select": ("train", "dev")}


class ProhibitedSupport(PermissionError):
    """A treated arm outside the permitted partitions was requested for support, retrieval or fitting."""


@dataclass(frozen=True)
class SupportPolicy:
    profile: str
    assignment: Mapping[str, str]  # node -> train | dev | test | excluded

    def permitted(self, node: str, purpose: str) -> bool:
        if purpose not in PURPOSES:
            raise ProhibitedSupport(f"unknown support purpose {purpose!r}")
        return self.assignment.get(node) in PURPOSES[purpose]

    def check(self, nodes: Iterable[str], purpose: str, what: str) -> None:
        bad = sorted({n for n in nodes if not self.permitted(n, purpose)})
        if bad:
            parts = sorted({self.assignment.get(n, "unassigned") for n in bad})
            raise ProhibitedSupport(f"{what} ({self.profile}, purpose={purpose}) uses {len(bad)} non-permitted "
                                    f"arm(s) from partitions {parts}: {bad[:3]}")


@dataclass
class FitManifest:
    model: str
    profile: str
    purpose: str
    nodes: tuple[str, ...]
    extra: dict = field(default_factory=dict)

    def digest(self) -> str:
        body = {"model": self.model, "profile": self.profile, "purpose": self.purpose,
                "nodes": sorted(self.nodes), "extra": self.extra}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def preflight(manifests: Iterable[FitManifest], policies: Mapping[str, SupportPolicy]) -> dict[str, str]:
    """Raise ``ProhibitedSupport`` if any manifest's fit population is not permitted under its profile; otherwise
    return {model/profile: manifest digest}."""
    out = {}
    for m in manifests:
        if m.profile not in policies:
            raise ProhibitedSupport(f"{m.model}: no split policy for profile {m.profile}")
        policies[m.profile].check(m.nodes, m.purpose, m.model)
        out[f"{m.model}/{m.profile}"] = m.digest()
    return out


class SupportView:
    """Permitted rows of one context's outcomes for one profile. ``parents`` maps condition_id -> node."""

    def __init__(self, outcomes, parents: Mapping[str, str], policy: SupportPolicy, purpose: str = "retrieve"):
        self.o, self.policy, self.purpose = outcomes, policy, purpose
        self.node_of = dict(parents)
        self.condition_ids = sorted(c for c, n in self.node_of.items()
                                    if c in outcomes.row and policy.permitted(n, purpose))
        self.rows = np.array([outcomes.row[c] for c in self.condition_ids], dtype=np.int64)

    def nodes(self) -> list[str]:
        return [self.node_of[c] for c in self.condition_ids]

    def _row(self, condition_id: str) -> int:
        node = self.node_of.get(condition_id)
        if node is None or not self.policy.permitted(node, self.purpose):
            raise ProhibitedSupport(f"{condition_id} is not permitted support for {self.policy.profile}/{self.purpose}")
        return int(self.o.row[condition_id])

    def delta(self, condition_id: str) -> np.ndarray:
        return self.o.delta[self._row(condition_id)]

    def se(self, condition_id: str) -> np.ndarray:
        return self.o.se_raw[self._row(condition_id)]

    def delta_matrix(self) -> np.ndarray:
        return self.o.delta[self.rows] if len(self.rows) else np.zeros((0, len(self.o.hgnc_ids)), np.float32)

    def se_matrix(self) -> np.ndarray:
        return self.o.se_raw[self.rows] if len(self.rows) else np.zeros((0, len(self.o.hgnc_ids)), np.float32)

    def manifest(self, model: str, **extra) -> FitManifest:
        return FitManifest(model, self.policy.profile, self.purpose, tuple(self.nodes()), dict(extra))
