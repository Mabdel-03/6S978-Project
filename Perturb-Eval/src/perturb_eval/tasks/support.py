"""Measured TRAINING support observations (spec §7 P06 ``source_supported``, P07/P08 ``single_support``; §9.3).

A support observation is the measured response of an arm that is TRAIN in the episode's split profile. It is exported
from the private outcomes by this step only, through ``SupportPolicy(purpose="retrieve")``: an arm that is dev, test
or unassigned in the profile raises ``ProhibitedSupport`` (a leakage hard stop, T-L06), so a held-out outcome can
never become a public support file. Files live per profile under
``$PE/derived/public_assets/<v>/support/<profile>/<handle>.npz`` with an index recording each handle's node and
partition, re-audited at release assembly.

Arrays: genes (HGNC IDs of the context universe), delta (mean_log1p_tp10k treated − matched control), se (bootstrap
s.e., floored), eligible (control-expression rule), n_cells.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..baselines.support import ProhibitedSupport, SupportPolicy
from ..data.effects import LabelPolicy
from .assets import universe_sha256
from .common import opaque


def support_handle(profile: str, condition_id: str) -> str:
    return opaque("support", profile, condition_id, prefix="sup")


def export_support(outcomes, requests: Iterable[tuple[str, str]], policy: SupportPolicy, out_dir: Path,
                   label_policy: LabelPolicy | None = None) -> list[dict[str, Any]]:
    """``requests``: (condition_id, node) pairs of ONE outcomes context. Every node must be TRAIN in the profile."""
    lp = label_policy or LabelPolicy()
    req = sorted(set(requests))
    policy.check([n for _, n in req], "retrieve", "support export")  # raises before anything is written
    out_dir.mkdir(parents=True, exist_ok=True)
    elig = (outcomes.m0 >= lp.min_control_mean) & (outcomes.det0 >= lp.min_control_detection)
    genes = np.array(outcomes.hgnc_ids)
    recs = []
    for cid, node in req:
        if policy.assignment.get(node) != "train":  # defensive duplicate of the policy check
            raise ProhibitedSupport(f"{cid} is not a training arm in {policy.profile}")
        i = outcomes.row[cid]
        h = support_handle(policy.profile, cid)
        dest, tmp = out_dir / f"{h}.npz", out_dir / f".{h}.tmp.npz"
        np.savez(tmp, genes=genes, delta=outcomes.delta[i].astype(np.float32),
                 se=np.maximum(outcomes.se_raw[i], lp.variance_floor).astype(np.float32), eligible=elig,
                 n_cells=np.int64(outcomes.n_cells[i]))
        os.replace(tmp, dest)
        recs.append({"handle": h, "profile": policy.profile, "condition_id": cid, "node": node,
                     "partition": "train", "n_cells": int(outcomes.n_cells[i]),
                     "gene_universe_sha256": universe_sha256(list(outcomes.hgnc_ids)),
                     "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "path": dest.name})
    return recs


def write_support_index(out_dir: Path, recs: list[dict[str, Any]]) -> Path:
    p = out_dir / "index.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update({r["handle"]: r for r in recs})
    p.write_text(json.dumps(old, indent=1, sort_keys=True))
    return p


def audit_support(index: dict[str, dict[str, Any]], assignments: dict[str, dict[str, str]]) -> list[str]:
    """T-L06 re-audit: every exported handle's node is TRAIN in its profile under the CURRENT split assignment."""
    bad = []
    for h, r in sorted(index.items()):
        if assignments.get(r["profile"], {}).get(r["node"]) != "train":
            bad.append(h)
    return bad
