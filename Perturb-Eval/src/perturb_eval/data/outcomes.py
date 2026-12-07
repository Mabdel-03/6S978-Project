"""Private outcomes for one screen context (spec §6.1 step 8, §6.3; plan A2-A4; G3).

For a field-mapped store and its G2 tables this computes, on the HGNC-mapped feature universe:

* the matched-control pool (all non-targeting cells of the same file/context, A3; unstratified primary) and its
  shared bootstrap draws (`ControlDraws`, Philox keyed by source/context only);
* for every QC-passing treated construct (primary and secondary constructs both, flagged): arm mean, detection,
  Δ̂ = m_p − m_0 on ``mean_log1p_tp10k_delta``, the pointwise bootstrap s.e. (floored), and the self-target Δ̂
  (reported separately; never an input, spec §6.2).

Panel-level simultaneous intervals and labels are computed later from these arrays plus the deterministic
treated-arm bootstrap (same Philox key, restricted to the panel's columns gives identical draws).

Duplicate raw features are summed only when they map unambiguously to the same HGNC gene (spec §6.1 step 3);
unmapped features are excluded from the universe (recorded in the feature table).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .csr_store import CSRStore
from .effects import ControlDraws, LabelPolicy, bootstrap_means, philox
from .normalize import TARGET_SUM


def universe(features) -> tuple[list[str], list[list[int]]]:
    """Sorted HGNC IDs of the mapped universe and, for each, the raw feature columns summed into it."""
    f = features[features.in_mapped_universe]
    cols: dict[str, list[int]] = {}
    for hid, j in zip(f.hgnc_id, f.feature_idx):
        cols.setdefault(hid, []).append(int(j))
    ids = sorted(cols)
    return ids, [sorted(cols[h]) for h in ids]


class UniverseProjector:
    """Raw count rows (n × m) -> mapped-universe count rows (n × U), summing same-gene duplicates."""

    def __init__(self, m: int, cols: list[list[int]]):
        self.m = m
        self.U = len(cols)
        self.first = np.array([c[0] for c in cols], dtype=np.int64)
        self.extra = [(u, c[1:]) for u, c in enumerate(cols) if len(c) > 1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = x[:, self.first].astype(np.float64)
        for u, rest in self.extra:
            out[:, u] += x[:, rest].sum(axis=1)
        return out


def z_rows(store: CSRStore, start: int, stop: int, proj: UniverseProjector, lib: np.ndarray) -> np.ndarray:
    x = proj(store.rows_dense(start, stop, dtype=np.float32))
    return np.log1p(TARGET_SUM * x / lib[start:stop, None]).astype(np.float32)


def _ranges_rows(ranges: list[tuple[int, int]]) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in ranges]) if ranges else np.zeros(0, dtype=np.int64)


def control_context(context_key: str, group: str) -> str:
    """Bootstrap key context for a control pool: the context itself, or the context + its plate-matched group."""
    return context_key if not group else f"{context_key}|control_group={group}"


def _control_cells(store: CSRStore, constructs, fmt: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    """Row indices of the context's control cells (store order) and, under plate matching, each one's plate."""
    ctrl_rows = constructs[constructs.is_control]
    idx = _ranges_rows([(int(a), int(b)) for a, b in zip(ctrl_rows.start, ctrl_rows.stop)])
    cm = fmt.get("control_match", {"mode": "context"})
    if cm["mode"] != "plate_matched":
        return idx, None
    return idx, store.obs[cm["column"]].astype(str).to_numpy()[idx]


class ContextControls:
    """The context's control cells on the mapped universe, in the canonical order (control construct rows in table
    order), plus each cell's plate under plate matching. The ONE place control pools are assembled: outcomes and
    labels both build their bootstrap draws from here, so the shared control draws are bit-identical."""

    def __init__(self, store: CSRStore, constructs, fmt: dict[str, Any], proj: "UniverseProjector",
                 lib: np.ndarray):
        ctrl_rows = constructs[constructs.is_control]
        self.z = np.concatenate([z_rows(store, int(a), int(b), proj, lib)
                                 for a, b in zip(ctrl_rows.start, ctrl_rows.stop)])
        self.idx, self.plate = _control_cells(store, constructs, fmt)
        assert self.z.shape[0] == self.idx.shape[0]

    def draws(self, group: str, policy: LabelPolicy, source_id: str, context_key: str) -> ControlDraws:
        mask = np.ones(self.z.shape[0], bool) if not group else np.isin(self.plate, group.split("+"))
        return ControlDraws.build(self.z[mask], policy, source_id, control_context(context_key, group))


def context_inputs(store: CSRStore, features, fmt: dict[str, Any]):
    """(universe ids, projector, library) for a store and its feature table."""
    ids, cols = universe(features)
    lib = store.obs[fmt["library_size"]["column"]].to_numpy(dtype=np.float64)
    if np.any(lib <= 0):
        raise ValueError("non-positive library sizes")
    return ids, UniverseProjector(store.m, cols), lib


def compute_context(store: CSRStore, constructs, features, fmt: dict[str, Any], policy: LabelPolicy,
                    out_path: Path, *, source_id: str, context_key: str, include_secondary: bool = True,
                    log_every: int = 200) -> dict[str, Any]:
    """Outcomes for one context. Control pools: the whole context (default) or, under ``control_match:
    plate_matched``, the vehicle cells on each arm's own plates (one shared bootstrap per distinct plate group).
    ``m0``/``det0`` are always the context-pooled control (eligibility, panels); per-group control means are
    stored too, and ``delta_pooled_control`` is the sensitivity estimate against the pooled control."""
    if constructs.context_key.nunique() != 1 or constructs.context_key.iloc[0] != context_key:
        raise ValueError("compute_context needs the construct rows of exactly one context (controls are per context)")
    ids, proj, lib = context_inputs(store, features, fmt)
    cc = ContextControls(store, constructs, fmt, proj, lib)
    zc, cplate = cc.z, cc.plate
    m0_pooled = zc.mean(0)
    det0_pooled = (zc > 0).mean(0)
    sel = constructs[(~constructs.is_control) & constructs.qc_pass]
    if not include_secondary:
        sel = sel[sel.primary_construct]
    sel = sel.sort_values(["intervention_key", "construct"]).reset_index(drop=True)
    groups = sorted(set(sel.control_group)) if "control_group" in sel and len(sel) else [""]
    if cplate is None and groups != [""]:
        raise ValueError("control groups present but the format declares no plate matching")
    C, U, G = len(sel), len(ids), len(groups)
    delta = np.zeros((C, U), dtype=np.float32)
    delta_pooled = np.zeros((C, U), dtype=np.float32)
    se_raw = np.zeros((C, U), dtype=np.float32)
    mp = np.zeros((C, U), dtype=np.float32)
    detp = np.zeros((C, U), dtype=np.float32)
    m0g = np.zeros((G, U), dtype=np.float32)
    det0g = np.zeros((G, U), dtype=np.float32)
    n0g = np.zeros(G, dtype=np.int64)
    gidx = np.full(C, -1, dtype=np.int64)
    self_idx = np.full(C, -1, dtype=np.int64)
    hid_pos = {h: i for i, h in enumerate(ids)}
    t_ctrl, t1, done = 0.0, time.time(), 0
    keys = []
    for gi, grp in enumerate(groups):
        t0 = time.time()
        ctrl = cc.draws(grp, policy, source_id, context_key)
        keys.append(ctrl.key)
        m0g[gi], det0g[gi], n0g[gi] = ctrl.mean, ctrl.detection, ctrl.n_cells
        t_ctrl += time.time() - t0
        rows = np.flatnonzero((sel.control_group == grp).to_numpy()) if grp else np.arange(C)
        for i in rows:
            r = sel.iloc[i]
            zp = z_rows(store, int(r.start), int(r.stop), proj, lib)
            # arm draws keyed exactly as panel_intervals keys them (ctrl.context = context or context+plate group),
            # so panel-level labels reproduce these pointwise s.e. for every control-matching mode
            rng = philox(policy.seed, source_id, ctrl.context, r.condition_id)
            boot = bootstrap_means(zp, rng, policy.bootstrap_draws) - ctrl.draws
            m = zp.mean(0)
            mp[i], detp[i] = m, (zp > 0).mean(0)
            delta[i] = m - ctrl.mean
            delta_pooled[i] = m - m0_pooled
            se_raw[i] = boot.std(axis=0, ddof=1)
            gidx[i] = gi
            hid = r.hgnc_id if isinstance(r.hgnc_id, str) else None
            self_idx[i] = hid_pos.get(hid, -1) if hid else -1
            done += 1
            if log_every and done % log_every == 0:
                print(f"[outcomes] {source_id}/{context_key[:40]} {done}/{C} ({time.time() - t1:.0f}s)", flush=True)
        del ctrl
    assert (gidx >= 0).all()
    arrays = {"hgnc_ids": np.array(ids), "m0": m0_pooled.astype(np.float32), "det0": det0_pooled.astype(np.float32),
              "condition_ids": sel.condition_id.to_numpy().astype(str), "delta": delta, "se_raw": se_raw,
              "m_p": mp, "det_p": detp, "n_cells": sel.n_cells.to_numpy(np.int64), "self_idx": self_idx,
              "primary": sel.primary_construct.to_numpy(bool), "control_groups": np.array(groups),
              "control_group_idx": gidx, "m0_group": m0g, "det0_group": det0g, "n0_group": n0g,
              "delta_pooled_control": delta_pooled}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    content_sha = npz_content_sha256(out_path)
    sd = self_idx >= 0
    self_delta = delta[np.arange(C)[sd], self_idx[sd]] if sd.any() else np.zeros(0)
    rep = {"source_id": source_id, "context_key": context_key, "n_conditions": C, "n_universe": U,
           "n_control_cells": int(zc.shape[0]), "policy_sha256": policy.sha256(), "outcomes_sha256": sha,
           "content_sha256": content_sha, "control_match": fmt.get("control_match", {"mode": "context"}), "n_control_groups": G,
           "control_group_cells": {g or "__context__": int(n) for g, n in zip(groups, n0g)},
           "control_draw_keys": keys, "timing_s": {"controls": round(t_ctrl, 1), "arms": round(time.time() - t1, 1)},
           "self_target": {"n_with_target_in_universe": int(sd.sum()),
                           "quantiles_delta": {q: float(np.quantile(self_delta, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
                           if sd.any() else None,
                           "frac_negative": float((self_delta < 0).mean()) if sd.any() else None},
           "eligible_genes_by_control": int(((m0_pooled >= policy.min_control_mean)
                                              & (det0_pooled >= policy.min_control_detection)).sum())}
    if G == 1:
        rep["control_draw_key"] = keys[0]
    out_path.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    return rep


def npz_content_sha256(path: Path) -> str:
    """Digest of the arrays (sorted name, dtype, shape, C-order bytes): the G3 byte-identity criterion. It does not
    depend on the zip container (numpy versions differ in entry timestamps and compression)."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in sorted(z.files):
            a = np.ascontiguousarray(z[name])
            h.update(f"{name}\0{a.dtype.str}\0{a.shape}\0".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def context_tag(context_key: str) -> str:
    return hashlib.sha256(context_key.encode()).hexdigest()[:8]


def outcome_path(root: Path, source_id: str, stem: str, context_key: str, n_contexts: int) -> Path:
    """Single-context files keep ``<stem>.npz``; multi-context files get one ``<stem>.<ctx8>.npz`` per context."""
    d = Path(root) / "derived" / "outcomes" / source_id
    return d / (f"{stem}.npz" if n_contexts == 1 else f"{stem}.{context_tag(context_key)}.npz")


def outcome_index(root: Path, source_id: str) -> dict[str, Path]:
    """context_key -> outcomes npz, read from each npz's sidecar report (never inferred from the file name)."""
    out: dict[str, Path] = {}
    for js in sorted((Path(root) / "derived" / "outcomes" / source_id).glob("*.json")):
        rep = json.loads(js.read_text())
        npz = js.with_suffix(".npz")
        if "context_key" in rep and npz.exists():
            if rep["context_key"] in out:
                raise ValueError(f"two outcome files for context {rep['context_key']!r} in {source_id}")
            out[rep["context_key"]] = npz
    return out


class Outcomes:
    """Read-side accessor for one context's outcome arrays."""

    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.path = Path(path)
        self.hgnc_ids = list(z["hgnc_ids"])
        self.pos = {h: i for i, h in enumerate(self.hgnc_ids)}
        self.condition_ids = list(z["condition_ids"])
        self.row = {c: i for i, c in enumerate(self.condition_ids)}
        for k in ("m0", "det0", "delta", "se_raw", "m_p", "det_p", "n_cells", "self_idx", "primary"):
            setattr(self, k, z[k])
        # older single-pool files (pre plate matching) have one implicit context group
        self.control_groups = list(z["control_groups"]) if "control_groups" in z else [""]
        self.control_group_idx = z["control_group_idx"] if "control_group_idx" in z else np.zeros(len(self.condition_ids), np.int64)

    def value(self, condition_id: str, hgnc_id: str, policy: LabelPolicy | None = None) -> dict | None:
        """One readout. ``None`` when the gene is outside the mapped universe or the condition was not measured, and
        ``eligible=False`` when the control readout is below the detection rules: an unmeasured or unexpressed gene is
        never returned as zero expression, zero effect or a negative class (T-D10)."""
        pol = policy or LabelPolicy()
        i, j = self.row.get(condition_id), self.pos.get(hgnc_id)
        if i is None or j is None:
            return None
        return {"delta": float(self.delta[i, j]), "se_raw": float(self.se_raw[i, j]), "m0": float(self.m0[j]),
                "det0": float(self.det0[j]),
                "eligible": bool(self.m0[j] >= pol.min_control_mean and self.det0[j] >= pol.min_control_detection)}
