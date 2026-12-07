"""Public baseline assets: matched-control pseudobulk profiles (spec §9.3 ``baseline_inputs``; plan "Public builders").

One asset per (source file, context[, plate control group]) on the store's mapped HGNC universe, computed from the
canonical store's CONTROL cells only (no treated arm, no outcome file). Native adapters resolve a handle through the
service allowlist; a handle grants exactly this object (§9.3). Arrays: hgnc_ids, symbols, mean_log1p_tp10k,
mean_tp10k, detection, n_cells. Values are identical to the outcomes' m0 by construction (same ContextControls).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..data.outcomes import ContextControls, context_inputs
from .common import opaque


def universe_sha256(hgnc_ids: list[str]) -> str:
    """Same definition as the verifier's ``safeio.gene_universe_sha256`` (sorted IDs), so artifacts match."""
    from ..scoring.safeio import gene_universe_sha256

    return gene_universe_sha256(hgnc_ids)


def control_handle(sid: str, stem: str, context_key: str, group: str = "") -> str:
    return opaque("ctrl", sid, stem, context_key, group, prefix="ctrl")


def build_control_assets(store, constructs, features, fmt: dict[str, Any], sid: str, stem: str, symbol_of,
                         out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for ctx in sorted(constructs.context_key.unique()):
        cons = constructs[constructs.context_key == ctx].reset_index(drop=True)
        if not cons.is_control.any():
            continue
        ids, proj, lib = context_inputs(store, features, fmt)
        cc = ContextControls(store, cons, fmt, proj, lib)
        groups = [""]
        if fmt.get("control_match", {}).get("mode") == "plate_matched":
            groups += sorted({g for g in cons.loc[~cons.is_control, "control_group"].dropna().unique() if g})
        syms = np.array([symbol_of(h) or "" for h in ids])
        for g in groups:
            mask = np.ones(cc.z.shape[0], bool) if not g else np.isin(cc.plate, g.split("+"))
            z = cc.z[mask].astype(np.float64)
            handle = control_handle(sid, stem, ctx, g)
            dest = out_dir / f"{handle}.npz"
            tmp = out_dir / f".{handle}.tmp.npz"
            np.savez(tmp, hgnc_ids=np.array(ids), symbols=syms, mean_log1p_tp10k=z.mean(0).astype(np.float32),
                     mean_tp10k=np.expm1(z).mean(0).astype(np.float32), detection=(z > 0).mean(0).astype(np.float32),
                     n_cells=np.int64(z.shape[0]))
            os.replace(tmp, dest)
            recs.append({"handle": handle, "source_id": sid, "store": stem, "context_key": ctx, "control_group": g,
                         "n_cells": int(z.shape[0]), "n_genes": len(ids), "gene_universe_sha256": universe_sha256(ids),
                         "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "path": dest.name})
    return recs


def write_index(out_dir: Path, recs: list[dict[str, Any]]) -> Path:
    p = out_dir / "index.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update({r["handle"]: r for r in recs})
    p.write_text(json.dumps(old, indent=1, sort_keys=True))
    return p
