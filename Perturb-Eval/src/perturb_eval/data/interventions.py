"""Canonical typed interventions (spec §6.1 step 4; T-L02, T-D04).

A canonical intervention is a sorted tuple of typed components. Each component resolves its target through
HGNC (genetic) or a compound registry (chemical), so aliases and reordered combinations collapse to the same
key and therefore to the same lineage/split group. Modality never collapses: CRISPRi, CRISPRa, knockout,
guide titration and chemical dose of the same target are different keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from ..schemas.enums import InterventionKind
from .hgnc import HGNC

CONTROL_TOKENS = {"non-targeting", "non_targeting", "nontargeting", "control", "ctrl", "nt", "vehicle", "dmso",
                  "negative_control", "negctrl"}


class UnresolvedTarget(ValueError):
    pass


# "+" joins components of a canonical key only where the next component starts with "<kind>:". Compound names may
# contain "+" themselves ("compound:(+)-JQ1", "compound:ENMD-2076 L-(+)-Tartaric acid"), so a bare split on "+"
# would turn one compound into a fake combination (DR-038).
_KEY_SPLIT = re.compile(r"\+(?=(?:%s|control):)" % "|".join(re.escape(k.value) for k in InterventionKind))


def key_parts(key: str) -> list[str]:
    """Component keys of a canonical intervention key (one element for a single intervention)."""
    return _KEY_SPLIT.split(str(key))


def key_modality(key: str) -> str:
    """The single InterventionKind of a key's components, or ``mixed``."""
    kinds = sorted({c.split(":", 1)[0] for c in key_parts(key)})
    return kinds[0] if len(kinds) == 1 else "mixed"


def is_combination(key: str) -> bool:
    return len(key_parts(key)) > 1


@dataclass(frozen=True, order=True)
class Component:
    kind: str  # InterventionKind value
    target: str  # HGNC:#### for genetic, compound:<id> for chemical, cytokine:<name>
    dose_value: float | None = None
    dose_unit: str | None = None
    strength: str | None = None  # guide id for titration series (P09t)

    def key(self) -> str:
        k = f"{self.kind}:{self.target}"
        if self.dose_value is not None:
            k += f"@{self.dose_value:g}{self.dose_unit or ''}"
        if self.strength is not None:
            k += f"#{self.strength}"
        return k


@dataclass(frozen=True)
class CanonicalIntervention:
    components: tuple[Component, ...]

    @property
    def is_control(self) -> bool:
        return not self.components

    @property
    def order(self) -> int:
        return len(self.components)

    def key(self) -> str:
        return "+".join(c.key() for c in self.components) if self.components else "control"

    def targets(self) -> tuple[str, ...]:
        return tuple(sorted({c.target for c in self.components}))

    def modality(self) -> str:
        kinds = sorted({c.kind for c in self.components})
        return kinds[0] if len(kinds) == 1 else "mixed:" + ",".join(kinds)


def canonical(components: Iterable[Component]) -> CanonicalIntervention:
    comps = tuple(sorted(set(components)))
    return CanonicalIntervention(comps)


def genetic(kind: InterventionKind | str, symbols: Iterable[str], hgnc: HGNC, *, ensembl: Iterable[str | None] = (),
            strength: str | None = None) -> CanonicalIntervention:
    kind = InterventionKind(kind).value
    if kind in ("chemical", "cytokine"):
        raise ValueError("genetic() is for genetic modalities")
    syms = list(symbols)
    ens = list(ensembl) or [None] * len(syms)
    comps = []
    for s, e in zip(syms, ens):
        if (s or "").strip().lower() in CONTROL_TOKENS:
            continue
        r = hgnc.resolve_pair(s, e)
        if not r.hgnc_id:
            raise UnresolvedTarget(f"{s!r}/{e!r}: {r.how} {r.candidates}")
        comps.append(Component(kind, r.hgnc_id, strength=strength))
    return canonical(comps)


def chemical(compound_id: str, dose_value: float, dose_unit: str) -> CanonicalIntervention:
    if dose_value is None or dose_unit is None:
        raise ValueError("chemical interventions require an explicit dose and unit")
    if compound_id.strip().lower() in CONTROL_TOKENS:
        return canonical([])
    return canonical([Component("chemical", f"compound:{compound_id}", float(dose_value), dose_unit)])


def split_combo(label: str, seps: str = "_+|") -> list[str]:
    """Split a source combination label ('A_B', 'A+B', 'A|B') into components; order is not meaningful."""
    out = [label]
    for s in seps:
        out = [p for q in out for p in q.split(s)]
    return [p for p in (x.strip() for x in out) if p]
