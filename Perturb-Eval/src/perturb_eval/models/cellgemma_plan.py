"""CellGemma profile plans: which (measured condition, matched-control asset) pairs to generate (plan "CellGemma").

A plan row is exactly the native input of one profile: the decoder chosen for the store (configs/models/cellgemma.yaml),
the public control asset of the condition's context, and the card-style perturbation text built from the condition's
typed intervention. Rows are read from the label-free construct tables and the built split assignments only (never
outcomes or labels), so a plan can be built before G3 finishes and cannot leak gold.

Purposes
--------
parity       HF-vs-vLLM distributional parity set (G5): conditions that are TRAIN in every built split profile they
             belong to (no dev/test condition is generated or inspected during engine development), stratified by
             decoder, ordered by a salted hash, ``n`` per plan.
calibration  every TRAIN condition (per split profile membership recorded) -> the train-only calibrators (B5).
eval         the conditions of a built task family's public episodes (derived/tasks/<v>/<family>/public).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml

from ..data.interventions import is_combination
from ..paths import CONFIG_DIR


def cellgemma_cfg() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "models" / "cellgemma.yaml").read_text())


GENERATION_ENGINES = {"vllm": "vllm-cellgemma", "hf_batch": "hf-cellgemma"}


def generation_engine(cfg: dict[str, Any] | None = None) -> str:
    """The declared CellGemma generation engine (DR-004): ``vllm`` or ``hf_batch``."""
    e = (cfg or cellgemma_cfg()).get("generation_engine", "vllm")
    if e not in GENERATION_ENGINES:
        raise ValueError(f"unknown CellGemma generation_engine {e!r}")
    return e


def engine_name(cfg: dict[str, Any] | None = None) -> str:
    """Engine name hashed into the system config (``vllm-cellgemma`` | ``hf-cellgemma``)."""
    return GENERATION_ENGINES[generation_engine(cfg)]


def _salted(key: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{key}".encode()).hexdigest()


def measured_conditions(root: Path, only: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Primary QC-passing non-control single arms of every measured store with a CellGemma decoder, with their
    split membership {profile: partition} and the public control asset."""
    import pandas as pd

    from ..data.build import file_specs, store_path
    from ..data.labels import parents_of
    from ..splits.build import load_profiles
    from ..tasks.build import load_assignments
    from ..tasks.measured import intervention_of, modality_of

    cfg = cellgemma_cfg()
    v = load_profiles()["split_version"]
    assign = load_assignments(root, v)
    pa = root / "derived" / "public_assets" / v
    assets = json.loads((pa / "controls" / "index.json").read_text())
    by_ctx = {(a["source_id"], a["store"], a["context_key"], a["control_group"]): a for a in assets.values()}
    out = []
    for sid, fname, _meta, _fmt in file_specs(only):
        stem = store_path(root, sid, fname).name
        dec = (cfg.get("decoders") or {}).get(f"{sid}/{stem}")
        if dec is None:
            continue
        cons = pd.read_parquet(root / "canonical" / sid / "_tables" / f"{stem}.constructs.parquet")
        for r in parents_of(cons, sid, stem).itertuples(index=False):
            if is_combination(r.intervention_key):
                continue  # combinations: P07/P08 composition profiles, planned separately
            asset = by_ctx.get((sid, stem, r.context_key, r.control_group if isinstance(r.control_group, str) else ""))
            if asset is None:
                continue
            mod = modality_of(r.intervention_key)
            member = {p: a[r.node] for p, a in sorted(assign.items()) if r.node in a}
            out.append({"source_id": sid, "store": stem, "condition_id": r.condition_id, "node": r.node,
                        "context_key": r.context_key, "modality": mod, "intervention": intervention_of(r, mod),
                        "handle": asset["handle"], "decoder": dec, "membership": member})
    return out


def select(rows: list[dict[str, Any]], purpose: str, n: int | None = None, salt: str = "pe-cellgemma-parity-v1",
           profiles: Iterable[str] | None = None) -> list[dict[str, Any]]:
    want = set(profiles) if profiles else None

    def train_only(r):
        m = {p: s for p, s in r["membership"].items() if want is None or p in want}
        return bool(m) and all(s == "train" for s in m.values())

    if purpose == "parity":
        pool = [r for r in rows if train_only(r)]
        by_dec = defaultdict(list)
        for r in pool:
            by_dec[r["decoder"]].append(r)
        for d in by_dec:
            by_dec[d].sort(key=lambda r: _salted(r["condition_id"], salt))
        out, k = [], 0
        while n is not None and len(out) < n and any(k < len(v) for v in by_dec.values()):
            for d in sorted(by_dec):  # round-robin over decoders
                if k < len(by_dec[d]) and len(out) < n:
                    out.append(by_dec[d][k])
            k += 1
        return out
    if purpose == "calibration":
        return [r for r in rows if any(s == "train" for p, s in r["membership"].items()
                                       if want is None or p in want)]
    raise ValueError(purpose)
