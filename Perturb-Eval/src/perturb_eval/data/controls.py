"""Matched-control enforcement (spec §6.2, §9.2; plan A3; T-D03).

A treated arm may be contrasted only with controls from the same source file AND the same declared matching
context: cell line / cell type, protocol, and the source's matching keys (sci-Plex3: plate; Parse: donor and
cell type). Controls from an unrelated cell line, batch or file are rejected. At least ``min_control_cells``
suitable control cells are required (sampling-adequacy check, not a power claim).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class UnmatchedControl(ValueError):
    pass


@dataclass(frozen=True)
class Arm:
    arm_id: str
    source_file_sha256: str
    context: dict[str, Any]
    is_control: bool
    n_cells: int
    match_values: dict[str, Any] = field(default_factory=dict)


CONTEXT_KEYS = ("cell_line", "cell_type", "protocol", "species")


def match_controls(treated: Arm, candidates: list[Arm], *, match_keys: tuple[str, ...] = (),
                   min_control_cells: int = 100) -> list[Arm]:
    if treated.is_control:
        raise ValueError("treated arm expected")
    ok, reasons = [], []
    for c in candidates:
        if not c.is_control:
            reasons.append(f"{c.arm_id}: not a control")
            continue
        if c.source_file_sha256 != treated.source_file_sha256:
            reasons.append(f"{c.arm_id}: different source file")
            continue
        bad = [k for k in CONTEXT_KEYS if c.context.get(k) != treated.context.get(k)]
        bad += [k for k in match_keys if c.match_values.get(k) != treated.match_values.get(k)]
        if bad:
            reasons.append(f"{c.arm_id}: context mismatch on {bad}")
            continue
        ok.append(c)
    n = sum(c.n_cells for c in ok)
    if not ok:
        raise UnmatchedControl(f"{treated.arm_id}: no matched control ({'; '.join(reasons) or 'no candidates'})")
    if n < min_control_cells:
        raise UnmatchedControl(f"{treated.arm_id}: {n} matched control cells < {min_control_cells}")
    return ok
