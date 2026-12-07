"""T-D08: measured design coverage. A declared design (field map ``design``) is compared to the measured,
QC-passing arms of the construct table. Nothing is synthesized: a declared-but-unmeasured arm is reported as
missing and blocks every contrast that needs it (``blocked_missing_arms``), never imputed.
"""

from __future__ import annotations

from typing import Any


def _ctx_value(context_key: str, column: str) -> str | None:
    for part in context_key.split("|"):
        k, _, v = part.partition("=")
        if k == column:
            return v
    return None


def arm_label(row) -> str:
    if row.is_control:
        return "control"
    return "+".join(sorted(str(row.hgnc_symbol).split("+"))) if isinstance(row.hgnc_symbol, str) else "unresolved"


def design_coverage(constructs, design: dict[str, Any]) -> dict[str, Any]:
    """design: {context_column, contexts: [...], arms: [[sym, ...], ...]} where [] is the control arm."""
    col = design["context_column"]
    want_ctx = list(design["contexts"])
    want_arms = sorted({"control" if not a else "+".join(sorted(a)) for a in design["arms"]})
    measured: dict[str, dict[str, int]] = {}
    for r in constructs.itertuples(index=False):
        v = _ctx_value(r.context_key, col)
        if r.is_control or r.qc_pass:
            measured.setdefault(v, {})
            lab = arm_label(r)
            measured[v][lab] = measured[v].get(lab, 0) + int(r.n_cells)
    per_ctx = {}
    for c in want_ctx:
        got = measured.get(c, {})
        per_ctx[c] = {"missing": sorted(set(want_arms) - set(got)), "unexpected": sorted(set(got) - set(want_arms)),
                      "cells": dict(sorted(got.items()))}
    extra_ctx = sorted(set(measured) - set(want_ctx))
    n_measured = sum(len(set(v["cells"]) & set(want_arms)) for v in per_ctx.values())
    complete = all(not v["missing"] and not v["unexpected"] for v in per_ctx.values()) and not extra_ctx
    return {"declared_arms": len(want_ctx) * len(want_arms), "measured_declared_arms": n_measured,
            "complete_factorial": complete, "unexpected_contexts": extra_ctx, "per_context": per_ctx,
            "min_cells_per_arm": min((n for v in per_ctx.values() for n in v["cells"].values()), default=0),
            "synthesized_arms": 0}


def replication_scope(constructs, fmt: dict[str, Any]) -> dict[str, Any]:
    """T-D06: inference scope from the declared design, never from cell counts. Only a field map that declares a
    ``biological_replicate`` column (independent donors/cultures, e.g. Parse donors) can reach
    ``replicate_population`` scope, and only with >= 3 units per arm; wells, lanes, gem groups and technical replicates
    of one culture stay ``conditional_screen`` however many cells they hold."""
    col = fmt.get("biological_replicate")
    cells = int(constructs.n_cells.sum()) if len(constructs) else 0
    if not col or col not in constructs.columns:
        return {"inference_scope": "conditional_screen", "n_biological_units": 1, "n_cells": cells,
                "reason": "no declared biological replicate column (one culture per screen)"}
    tr = constructs[~constructs.is_control]
    per_arm = tr.groupby("intervention_key")[col].nunique() if len(tr) else None
    min_units = int(per_arm.min()) if per_arm is not None and len(per_arm) else 0
    scope = "replicate_population" if min_units >= 3 else "conditional_screen"
    return {"inference_scope": scope, "n_biological_units": int(constructs[col].nunique()), "n_cells": cells,
            "min_units_per_arm": min_units, "reason": f"declared biological replicate column {col!r}"}

