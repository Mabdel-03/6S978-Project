"""P05 program response gold (spec §6.5, §7 P05; plan "P05").

Programs are FROZEN external gene sets (``configs/programs.yaml``): all MSigDB Hallmark sets plus a rule-pinned
Reactome leaf subset; members resolve through the locked HGNC table and are restricted to the store's mapped universe
(a program with fewer than ``min_members`` measured members is dropped for that store and reported).

Per-cell program activity = mean over members of the control-standardized expression (z_g − μ0_g)/σ0_g, with μ0, σ0
from the context's CONTROL cells (outcome-blind). The program effect of an arm is the difference of mean activities
(treated − matched control); intervals use the same Philox-keyed bootstrap and simultaneous max-t over ALL programs of
the store (``effects.panel_intervals`` on the program matrix). The margin ε_prog is the 95th percentile of |Δ̂_prog|
over size-matched NT pseudo-arms drawn from control cells only (never from treated outcomes), each pseudo-arm with its
own random half-split of the controls (``eps_prog_from_null``, DR-055); sensitivity margins are 0.5× and 2× ε_prog. Program labels are profile-independent; P05 episodes carry profile membership like P04.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .effects import ControlDraws, LabelPolicy, label_from_interval, panel_intervals, philox
from .outcomes import ContextControls, context_inputs, control_context, z_rows

EPS_MULTIPLIERS = (0.5, 1.0, 2.0)


def load_programs(cfg: dict[str, Any], root: Path, resolve) -> dict[str, dict[str, Any]]:
    """name -> {source, members (HGNC ids), n_symbols, n_unresolved}."""
    out: dict[str, dict[str, Any]] = {}
    hm = root / cfg["hallmark"]["path"]
    for line in hm.read_text().splitlines():
        parts = line.split("\t")
        name, genes = parts[0], parts[2:]
        ids = {resolve(g) for g in genes}
        out[name] = {"source": "msigdb_hallmark", "members": sorted(i for i in ids if i),
                     "n_symbols": len(genes), "n_unresolved": sum(1 for g in genes if not resolve(g))}
    rc = cfg.get("reactome")
    if rc:
        z = zipfile.ZipFile(root / rc["path"])
        lines = z.read(z.namelist()[0]).decode().splitlines()
        wanted = set(rc["ids"])
        for line in lines:
            parts = line.split("\t")
            if parts[1] in wanted:
                ids = {resolve(g) for g in parts[2:]}
                out[f"REACTOME:{parts[1]}"] = {"source": "reactome", "title": parts[0],
                                               "members": sorted(i for i in ids if i), "n_symbols": len(parts) - 2,
                                               "n_unresolved": sum(1 for g in parts[2:] if not resolve(g))}
        missing = wanted - {k.split(":", 1)[1] for k in out if k.startswith("REACTOME:")}
        if missing:
            raise ValueError(f"pinned Reactome programs missing from the locked GMT: {sorted(missing)[:5]}")
    return out


def program_matrix(universe: list[str], programs: dict[str, dict[str, Any]], min_members: int = 10):
    """(names, W (U × P) with 1/|members∩universe| weights, member counts, dropped)."""
    pos = {h: i for i, h in enumerate(universe)}
    names, cols, counts, dropped = [], [], [], {}
    for name in sorted(programs):
        idx = [pos[h] for h in programs[name]["members"] if h in pos]
        if len(idx) < min_members:
            dropped[name] = len(idx)
            continue
        names.append(name)
        cols.append(idx)
        counts.append(len(idx))
    W = np.zeros((len(universe), len(names)), dtype=np.float32)
    for j, idx in enumerate(cols):
        W[idx, j] = 1.0 / len(idx)
    return names, W, counts, dropped


def standardizer(z0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = z0.mean(0)
    sd = z0.std(0)
    return mu.astype(np.float32), np.where(sd > 1e-6, sd, 1.0).astype(np.float32)


def project(z: np.ndarray, mu: np.ndarray, sd: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Per-cell program activity = mean over members of (z − μ0)/σ0, in float64.

    BLAS-free (DR-017 amendment 2): members are gathered and reduced with numpy's axis-0 add, which accumulates the
    member rows in a fixed sequential order. The result does not depend on the BLAS kernel or CPU (``zs @ W`` did)."""
    zs = (z - mu) / sd
    out = np.empty((z.shape[0], W.shape[1]), dtype=np.float64)
    for j in range(W.shape[1]):
        idx = np.flatnonzero(W[:, j])
        g = np.ascontiguousarray(zs[:, idx].T, dtype=np.float64)  # (members × cells)
        out[:, j] = np.add.reduce(g, axis=0) / len(idx)
    return out


EPS_NULL_PROCEDURE = "per_pseudo_arm_half_split_v2"


def eps_prog_from_null(p_ctrl: np.ndarray, arm_sizes: list[int], policy: LabelPolicy, source: str, context: str,
                       n_pseudo: int = 200, q: float = 0.95) -> dict[str, Any]:
    """95th percentile, over pseudo-arms and programs, of |pseudo-arm mean − reference-half mean| (control cells only).

    Each pseudo-arm k gets its OWN random half-split of the control cells (Philox key ``__prog_nt_split_<k>__``): a
    size-matched pseudo-arm (capped at the half) is drawn from one half and compared with the other half's mean.
    The 200 values are therefore independent draws of the null.

    v1 (``__prog_nt_split__``) used ONE split for every pseudo-arm. Every value then shared the same calibration-
    versus-pool difference, and when arms approach half the control cells (Adamson D05: arms of 441-574 cells against
    halves of 455-607) the pseudo-arms were near-copies of that one draw. The margin was effectively a single random
    number: thapsigargin 0.0526, above all 40 alternative split keys, and tunicamycin 0.0110, near their 5th
    percentile (audit B2, DR-055)."""
    n = p_ctrl.shape[0]
    half = n // 2
    vals = []
    for k in range(n_pseudo):
        perm = philox(policy.seed, source, context, f"__prog_nt_split_{k}__").permutation(n)
        calib, ref = perm[:half], perm[half:]
        size = min(int(arm_sizes[k % len(arm_sizes)]), half)
        idx = philox(policy.seed, source, context, f"__prog_pseudo_{k}__").choice(half, size, replace=False)
        vals.append(np.abs(p_ctrl[calib[idx]].mean(0) - p_ctrl[ref].mean(0)))
    v = np.concatenate(vals)
    return {"eps_prog": float(np.quantile(v, q)), "n_pseudo": n_pseudo, "quantile": q,
            "null_procedure": EPS_NULL_PROCEDURE, "calibration_cells": int(half), "pool_cells": int(n - half)}


def treated_arm_sizes(constructs, context_key: str) -> list[int]:
    """Design metadata only (cells per primary QC-passing arm): sizes for the size-matched pseudo-arms."""
    cons = constructs[constructs.context_key == context_key]
    par = cons[(~cons.is_control) & cons.qc_pass & cons.primary_construct]
    return [int(n) for n in par.sort_values("condition_id").n_cells] or [100]


def program_space(store, constructs, features, fmt: dict[str, Any], context_key: str,
                  programs: dict[str, dict[str, Any]], min_members: int) -> dict[str, Any]:
    """Everything derived from the context's CONTROL cells: universe, program matrix, standardizer, control
    activities. Shared by the public program asset and the private labels so both use identical numbers."""
    cons = constructs[constructs.context_key == context_key].reset_index(drop=True)
    ids, proj, lib = context_inputs(store, features, fmt)
    names, W, counts, dropped = program_matrix(ids, programs, min_members)
    cc = ContextControls(store, cons, fmt, proj, lib)
    mu, sd = standardizer(cc.z)
    return {"cons": cons, "ids": ids, "proj": proj, "lib": lib, "names": names, "W": W, "counts": counts,
            "dropped": dropped, "cc": cc, "mu": mu, "sd": sd, "p_ctrl": project(cc.z, mu, sd, W)}


def build_program_asset(sid: str, stem: str, context_key: str, store, constructs, features, fmt: dict[str, Any],
                        programs: dict[str, dict[str, Any]], policy: LabelPolicy, out_dir: Path,
                        min_members: int = 10, n_pseudo: int = 200, handle_kind: str = "prog") -> dict[str, Any]:
    """PUBLIC, control-only program definition for one context: member indices into the mapped universe, the control
    mean/SD standardizer and the null margin eps_prog. Never touches a treated cell or an outcome file.
    ``handle_kind`` namespaces the handle (P05 "prog"; the M01/M02 readout set "mechprog")."""
    from ..tasks.assets import universe_sha256
    from ..tasks.common import opaque

    sp = program_space(store, constructs, features, fmt, context_key, programs, min_members)
    eps = eps_prog_from_null(sp["p_ctrl"], treated_arm_sizes(constructs, context_key), policy, sid, context_key,
                             n_pseudo)
    nz = [np.flatnonzero(sp["W"][:, j]) for j in range(len(sp["names"]))]
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in nz])]).astype(np.int64)
    handle = opaque(handle_kind, sid, stem, context_key, prefix="prog")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest, tmp = out_dir / f"{handle}.npz", out_dir / f".{handle}.tmp.npz"
    np.savez(tmp, hgnc_ids=np.array(sp["ids"]), control_mean_log1p_tp10k=sp["mu"], control_sd_log1p_tp10k=sp["sd"],
             program_names=np.array(sp["names"]), member_ptr=ptr,
             member_idx=(np.concatenate(nz) if nz else np.zeros(0)).astype(np.int64),
             eps_prog=np.float64(eps["eps_prog"]))
    os.replace(tmp, dest)
    return {"handle": handle, "source_id": sid, "store": stem, "context_key": context_key, "eps": eps,
            "programs": {n: {"n_members": c, "source": programs[n]["source"], "title": programs[n].get("title")}
                         for n, c in zip(sp["names"], sp["counts"])},
            "members": {n: [sp["ids"][i] for i in idx] for n, idx in zip(sp["names"], nz)},
            "dropped_programs": sp["dropped"], "n_control_cells": int(sp["cc"].z.shape[0]),
            "gene_universe_sha256": universe_sha256(sp["ids"]),
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "path": dest.name}


def build_context_program_labels(sid: str, stem: str, context_key: str, store, constructs, features,
                                 fmt: dict[str, Any], programs: dict[str, dict[str, Any]], policy: LabelPolicy,
                                 out_path: Path, min_members: int = 10, n_pseudo: int = 200) -> dict[str, Any]:
    import pandas as pd

    sp = program_space(store, constructs, features, fmt, context_key, programs, min_members)
    cons, names, counts, cc = sp["cons"], sp["names"], sp["counts"], sp["cc"]
    par = cons[(~cons.is_control) & cons.qc_pass & cons.primary_construct].sort_values(
        ["control_group", "condition_id"]).reset_index(drop=True)
    p_ctrl_all = sp["p_ctrl"]
    eps = eps_prog_from_null(p_ctrl_all, treated_arm_sizes(constructs, context_key), policy, sid, context_key,
                             n_pseudo)
    rows = []
    group, ctrl = None, None
    panel = list(range(len(names)))
    # standardized activities have no expression floor; zero-variance programs stay ineligible (zero_information)
    pol = LabelPolicy(**{**policy.as_dict(), "min_control_mean": -np.inf, "min_control_detection": 0.0,
                         "pairing_fields": tuple(policy.pairing_fields)})
    for r in par.itertuples(index=False):
        g = r.control_group if isinstance(r.control_group, str) else ""
        if g != group or ctrl is None:
            group = g
            mask = np.ones(cc.z.shape[0], bool) if not g else np.isin(cc.plate, g.split("+"))
            ctrl = ControlDraws.build(p_ctrl_all[mask], policy, sid, control_context(context_key, g) + "|programs")
            # programs are never ineligible for low expression: activity is standardized
            ctrl.detection = np.ones(len(names))
            ctrl.mean = ctrl.mean.astype(np.float64)
        zp = project(z_rows(store, int(r.start), int(r.stop), sp["proj"], sp["lib"]), sp["mu"], sp["sd"], sp["W"])
        res = panel_intervals(zp, ctrl, panel, pol, r.condition_id + "|programs", eps=eps["eps_prog"],
                              eligible_base=np.ones(len(names), bool))  # never expression-ineligible
        for j, name in enumerate(names):
            rec = {"condition_id": r.condition_id, "program": name, "n_members": counts[j],
                   "delta": float(res.delta[j]), "se": float(res.se[j]), "lower": float(res.lower[j]),
                   "upper": float(res.upper[j]), "c": res.critical_value, "eligible": bool(res.eligible[j])}
            for mlt in EPS_MULTIPLIERS:
                e = mlt * eps["eps_prog"]
                rec[f"label_x{int(mlt * 100):03d}"] = (label_from_interval(res.lower[j], res.upper[j], e)
                                                       if res.eligible[j] else "ineligible")
            rows.append(rec)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    rep = {"source_id": sid, "store": stem, "context_key": context_key, "n_programs": len(names),
           "dropped_programs": sp["dropped"], "eps": eps, "n_parents": int(len(par)),
           "program_labels_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
           "class_distribution_x100": dict(df["label_x100"].value_counts()) if len(df) else {},
           "programs": dict(zip(names, counts))}
    out_path.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=int))
    return rep
