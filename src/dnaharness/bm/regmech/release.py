"""Release assembly: release config x condition registry x frozen data -> episodes -> RegMechReleaseWriter.

    build_release("smoke_v1")  ->  datasets/bm-regmech-smoke/smoke_v1/
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .contracts import ContractError
from .episodes import (ATOMIC_RAW_SUBTASKS, BuildData, Episode, build_a_observed, build_a_premise, build_atomic,
                       build_b_missing, build_b_panel, build_b_transport, build_sanity, load_conditions, rng_for,
                       stratified_panel, train_families)

REPO = Path(__file__).resolve().parents[4]
CFG = REPO / "configs" / "regmech" / "release.yaml"


def load_release_cfg(name: str, path: Optional[Path] = None) -> dict:
    import yaml
    d = yaml.safe_load(Path(path or CFG).read_text())
    if name not in d["releases"]:
        raise ContractError(f"unknown release {name}")
    return {"name": name, "build_id": d["build_id"], "split_id": d["split_id"],
            "controlled_corpus": d.get("controlled_corpus"), **d["releases"][name]}


def n_for(cond: dict, rel: dict) -> Optional[int]:
    if rel["tier"] == "smoke":
        return int(rel.get("n_default", 2))
    n = cond.get("n") or {}
    return n.get(rel["tier"])


def _eligible_days(data: BuildData, fid: str, days) -> List[int]:
    el = data.fd[(data.fd["family_id"] == fid) & data.fd["eligible_main"].astype(bool)]
    return [d for d in days if d in set(el["day"].astype(int))]


def episodes_for(rel: dict, conditions: Dict[str, dict], data: BuildData,
                 controlled: Optional[Dict[str, List[Episode]]] = None) -> Iterator[Episode]:
    seed, split, days = rel["seed"], rel["b_split"], list(rel.get("days", [0, 3, 6]))
    panel = stratified_panel(data, split, rel.get("n_b_families"), seed)
    sec_n = int(rel.get("secondary_n") or rel.get("n_default", 2))
    smoke = rel["tier"] == "smoke"
    chosen = list(conditions) if rel.get("conditions") == "all" else list(rel["conditions"])
    for cid in chosen:
        cond = conditions[cid]
        tr = cond["track"]
        n = n_for(cond, rel)
        if tr == "B_missing":
            if cond.get("subset") == "secondary":
                k = n if smoke else sec_n
                for i, fid in enumerate(panel[:k]):
                    ds = _eligible_days(data, fid, days)
                    if ds:
                        ep = build_b_missing(cond, data, fid, ds[i % len(ds)], seed, split)
                        if ep is not None:
                            yield ep
            else:
                for fid in panel:
                    for d in _eligible_days(data, fid, days):
                        ep = build_b_missing(cond, data, fid, d, seed, split)
                        if ep is not None:
                            yield ep
        elif tr == "B_panel":
            k = n if smoke else sec_n
            for i, fid in enumerate(panel[:k]):
                ds = _eligible_days(data, fid, days)
                if ds:
                    yield build_b_panel(cond, data, fid, ds[i % len(ds)], seed, split)
        elif tr == "B_transport":
            k = n if smoke else sec_n
            pairs = [(a, b) for a in days for b in days if a < b] or [(0, 3)]
            for i, fid in enumerate(panel[:k]):
                ds = _eligible_days(data, fid, [0, 3, 6])
                ok = [p for p in [(0, 3), (3, 6), (0, 6)] if p[0] in ds and p[1] in ds]
                if ok:
                    yield build_b_transport(cond, data, fid, ok[i % len(ok)], seed, split)
        elif tr == "A_observed":
            fams = train_families(data, f"{seed}|{cid}", n)
            for i, fid in enumerate(fams):
                rg = rng_for("a_days", seed, cid, i, fid)
                if cond.get("contexts") == 2:
                    t, u = sorted(rg.sample([0, 3, 6], 2))
                    yield build_a_observed(cond, data, fid, (t, u), seed)
                else:
                    yield build_a_observed(cond, data, fid, (rg.choice([0, 3, 6]),), seed)
        elif tr == "A_premise":
            variants = cond.get("variants", ["update", "invariance", "relabel"])
            fams = train_families(data, f"{seed}|{cid}", n)
            for i, fid in enumerate(fams):
                rg = rng_for("p_days", seed, cid, i, fid)
                t, u = rg.sample([0, 3, 6], 2)
                yield build_a_premise(cond, data, fid, (t, u), variants[i % len(variants)], seed)
        elif tr == "atomic":
            subtasks = cond.get("subtasks") or list(ATOMIC_RAW_SUBTASKS)
            fams = train_families(data, f"{seed}|{cid}", n)
            for i, fid in enumerate(fams):
                yield build_atomic(cond, data, fid, subtasks[i % len(subtasks)], seed)
        elif tr == "protocol_sanity":
            for k in range(n):
                yield build_sanity(cond, k, f"{seed}|{cid}")
        elif tr == "C_grounded":
            for ep in (controlled or {}).get(cid, [])[: (n if smoke else None)]:
                yield ep
        else:
            raise ContractError(f"no builder for track {tr}")


def provenance_record(rel: dict, data_build: str) -> dict:
    from .provenance import regmech_root
    from .harbor_export import sha256_file
    root = regmech_root()
    mdir = root / "measure" / data_build
    rep = json.loads((mdir / "measure_report.json").read_text())
    src = json.loads((root / "source" / "source_manifest.json").read_text())
    split_man = json.loads((root / "splits" / rel["split_id"] / "manifest.json").read_text())
    dl = root / "decision_log.jsonl"
    return {"build_id": data_build, "split_id": rel["split_id"], "split_hash": rep.get("split_hash"),
            "split_manifest_sha256": split_man.get("manifest_sha256") or split_man.get("hash"),
            "family_day_sha256": rep.get("family_day_sha256"), "source_manifest_sha256": src.get("manifest_sha256"),
            "bounded_loss_c": rep["bounded_loss"]["c"], "normalization_id": rep.get("normalization_id"),
            "decision_log_sha256": sha256_file(dl) if dl.exists() else None, "seed": rel["seed"],
            "b_split": rel["b_split"], "tier": rel["tier"]}


def pin_sif(src: str) -> Dict[str, str]:
    """Eval releases reference an immutable, content-addressed copy of the sandbox SIF."""
    from .harbor_export import sha256_file
    from .provenance import regmech_root
    sha = sha256_file(Path(src))
    dst = Path(src).parent / "regmech" / f"bio-sandbox-{sha[:12]}.sif"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        shutil.copyfile(src, tmp)
        tmp.rename(dst)
        dst.chmod(0o444)
    if sha256_file(dst) != sha:
        raise ContractError("pinned SIF copy does not match the source SIF")
    return {"sif": str(dst), "sif_sha256": sha}


def build_release(name: str, out_root: Optional[Path] = None, controlled: Optional[Dict[str, List[Episode]]] = None,
                  conditions: Optional[Dict[str, dict]] = None, data: Optional[BuildData] = None) -> dict:
    from dnaharness.adapters.common import sif_path
    from .harbor_export import RegMechReleaseWriter, sha256_file
    rel = load_release_cfg(name)
    conditions = conditions or load_conditions()
    data = data or BuildData.load(rel["build_id"])
    prov = provenance_record(rel, rel["build_id"])
    sif = sif_path()
    if rel.get("pin_sif"):
        pinned = pin_sif(sif)
        sif = pinned["sif"]
        prov["sif_sha256"] = pinned["sif_sha256"]
    chosen = list(conditions) if rel.get("conditions") == "all" else list(rel["conditions"])
    if any(conditions[c]["track"] == "C_grounded" for c in chosen):
        from .controlled_episodes import corpus_provenance
        prov["controlled_corpus"] = corpus_provenance(rel.get("controlled_corpus"))
    if controlled is None:
        controlled = load_controlled_episodes(rel, conditions)
    with RegMechReleaseWriter(rel["family"], name, rel["access"], rel["purpose"], conditions, out_root=out_root,
                              sif=sif, provenance=prov) as w:
        for ep in episodes_for(rel, conditions, data, controlled):
            w.add(ep)
        return w.close()


def load_controlled_episodes(rel: dict, conditions: Dict[str, dict]) -> Dict[str, List[Episode]]:
    """C_grounded episodes from the frozen controlled corpus (controlled.py); empty until it is built."""
    try:
        from .controlled_episodes import episodes_for_release
    except ImportError:
        return {}
    return episodes_for_release(rel, conditions)
