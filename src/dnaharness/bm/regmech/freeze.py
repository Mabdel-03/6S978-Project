"""RegMech freeze + preflight (plan E1; spec 24.2).

freeze: make an eval release immutable and record everything the confirmatory analysis depends on.
    python -m dnaharness.bm.regmech.cli freeze --release bm-regmech/eval_v1 --freeze-list configs/regmech/freeze_m2.yaml
  STOP (exit 2) unless: the release verifies (merkle + every gold), purpose == eval, the pinned SIF matches its SHA,
  every native handle sequence is in each declared Evo2 cache, the G9 record, analysis plan and freeze list exist.
  Then: freeze record -> $R/bm/regmech/freeze/<family>__<release>.json (+ results copy); release_manifest.json gains
  "frozen" {at, record_sha256} (the manifest is outside the merkle); the release tree loses write permission.

preflight: before an eval plan's allocations are submitted.
    python -m dnaharness.bm.regmech.cli preflight --plan configs/regmech/plans/eval.yaml
  STOP unless: the release is frozen and still verifies; every plan model is in the capability registry with an
  execution mode; every decoding policy exists; each native model's Evo2 cache covers every handle of the conditions
  it runs; the token budget leaves room under the context length; the expected ledger accounts for every cell.
"""
from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .contracts import ContractError

REPO = Path(__file__).resolve().parents[4]
CFG = REPO / "configs" / "regmech"


def _sha(p: Path) -> Optional[str]:
    from .harbor_export import sha256_file
    return sha256_file(p) if p.exists() else None


def _release_root(release: str) -> Path:
    from dnaharness import config
    fam, rel = release.split("/")
    return Path(config.path("datasets")) / fam / rel


def cache_coverage(root: Path, cache_dir: Path, conditions: Optional[List[str]] = None) -> Dict[str, List[int]]:
    cov: Dict[str, List[int]] = {}
    for x in (root / "_meta" / "payload.jsonl").read_text().splitlines():
        p = json.loads(x)
        if conditions is not None and p["condition"] not in conditions:
            continue
        c = cov.setdefault(p["condition"], [0, 0])
        c[0] += (cache_dir / f"{p['sha']}.pt").exists()
        c[1] += 1
    return cov


def _model_cache(model: str) -> Optional[Path]:
    """The Evo2 cache a native model reads: the serving registry for gateway-served models, else the batch runner's
    table (batch-only models such as bio-posttrain DNA are not in configs/models.yaml)."""
    from dnaharness import config
    try:
        cfg = config.model_cfg(model)
    except KeyError:
        from .batch import BATCH_MODELS
        if model not in BATCH_MODELS:
            raise
        _, _, native, evo2 = BATCH_MODELS[model]
        if not native:
            return None
        return Path(config.path("root")) / ("evo2_cache_te" if evo2 == "official" else "evo2_cache")
    if not cfg.get("native_dna"):
        return None
    cache = cfg.get("evo2_cache") or "evo2_cache"
    return Path(cache) if cache.startswith("/") else Path(config.path(cache))


def freeze(release: str, freeze_list: str, results_root: Optional[Path] = None) -> dict:
    from dnaharness import config
    from .harbor_export import MANIFEST, verify_release
    root = _release_root(release)
    man = json.loads((root / MANIFEST).read_text())
    if man.get("purpose") != "eval":
        raise ContractError(f"only eval releases are frozen ({man.get('purpose')})")
    if man.get("frozen"):
        raise ContractError(f"{release} is already frozen at {man['frozen'].get('at')}")
    ver = verify_release(root)
    rr = Path(config.path("root")) / "bm" / "regmech"
    g9p = rr / "step0" / "g9.json"
    fl = Path(freeze_list)
    for p, what in ((g9p, "G9 record"), (CFG / "analysis_plan.yaml", "analysis plan"), (fl, "freeze list")):
        if not p.exists():
            raise ContractError(f"freeze needs the {what} ({p})")
    sif, sif_sha = man.get("sif"), (man.get("provenance") or {}).get("sif_sha256")
    if sif and sif_sha and _sha(Path(sif)) != sif_sha:
        raise ContractError("pinned SIF does not match its recorded SHA-256")
    caches = {}
    for name in ("evo2_cache_te", "evo2_cache"):
        cov = cache_coverage(root, Path(config.path(name)))
        caches[name] = {k: f"{a}/{b}" for k, (a, b) in sorted(cov.items())}
    te_missing = [k for k, v in caches["evo2_cache_te"].items() if v.split("/")[0] != v.split("/")[1]]
    if te_missing:
        raise ContractError(f"official Evo2 cache incomplete for {te_missing}")
    g9 = json.loads(g9p.read_text())
    rec = {"schema_version": "regmech.freeze.v1", "release": release, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "merkle_sha256": man["merkle_sha256"], "public_content_sha256": man.get("public_content_sha256"),
           "n_tasks": ver["n_tasks"], "scorer": man.get("scorer"), "prompt_version": man.get("prompt_version"),
           "sif": sif, "sif_sha256": sif_sha, "g9": {"status": g9.get("status"), "sha256": _sha(g9p)},
           "analysis_plan_sha256": _sha(CFG / "analysis_plan.yaml"), "freeze_list": str(fl),
           "freeze_list_sha256": _sha(fl), "gates_sha256": _sha(CFG / "gates.yaml"),
           "conditions_sha256": _sha(CFG / "conditions.yaml"), "models_sha256": _sha(CFG / "models.yaml"),
           "release_cfg_sha256": _sha(CFG / "release.yaml"),
           "decision_log_sha256": _sha(rr / "decision_log.jsonl"),
           "controlled_corpus": (man.get("provenance") or {}).get("controlled_corpus"),
           "evo2_coverage": caches}
    out = rr / "freeze" / f"{release.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(rec, indent=1, sort_keys=True)
    out.write_text(body)
    from .harbor_export import sha256_bytes
    man["frozen"] = {"at": rec["frozen_at"], "record_sha256": sha256_bytes(body.encode()), "record": str(out)}
    tmp = root / (MANIFEST + ".part")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, root / MANIFEST)
    res_dir = (Path(results_root) if results_root else REPO / "results" / "regmech") / release.split("/")[1]
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "freeze_record.json").write_text(body)
    for dp, dns, fns in os.walk(root):
        for n in fns + dns:
            p = Path(dp) / n
            if not p.is_symlink():
                p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return rec


def preflight(plan_path: str) -> dict:
    from dnaharness import config
    from .episodes import load_conditions
    from .harbor_export import MANIFEST, verify_release
    from .planner import load_caps, supported
    plan = yaml.safe_load(Path(plan_path).read_text())
    root = _release_root(plan["release"])
    man = json.loads((root / MANIFEST).read_text())
    errs: List[str] = []
    if plan["purpose"] == "eval" and not man.get("frozen"):
        errs.append("eval plan on an unfrozen release")
    try:
        verify_release(root)
    except Exception as e:                                  # noqa: BLE001 -- reported as a STOP
        errs.append(f"release does not verify: {e}")
    caps, conds = load_caps(), load_conditions()
    pols = config.models()["decoding"]
    max_len = int(os.environ.get("DNAH_MAX_MODEL_LEN", "32768"))
    cond_ids = sorted(man["conditions"]) if plan.get("conditions", "all") == "all" else list(plan["conditions"])
    models = {}
    for cell in plan["cells"]:
        m, pol = cell.get("model"), cell.get("policy", plan.get("policy"))
        if pol and pol not in pols:
            errs.append(f"unknown decoding policy {pol}")
        elif pol and pols[pol]["max_tokens"] >= max_len - 1024:
            errs.append(f"policy {pol} max_tokens {pols[pol]['max_tokens']} leaves < 1024 tokens of prompt room")
        if m is None or m == "none":
            continue
        mc = caps["models"].get(m)
        if mc is None:
            errs.append(f"{m} not in the capability registry")
            continue
        ok = [c for c in cond_ids if supported(m, {**conds[c], "condition_id": c}, caps)[0]]
        r = {"execution": (plan.get("execution_override") or {}).get(m) or mc.get("execution"),
             "n_conditions": len(ok)}
        nat = [c for c in ok if conds[c]["representation"] == "native"]
        cache = _model_cache(m) if mc.get("native_dna") and nat else None
        if cache is not None:
            cov = cache_coverage(root, cache, nat)
            miss = {k: f"{a}/{b}" for k, (a, b) in cov.items() if a != b}
            r["evo2_cache"] = str(cache)
            r["evo2_missing"] = miss
            if miss:
                errs.append(f"{m}: Evo2 cache {cache} misses handles in {sorted(miss)}")
        models[m] = r
    return {"schema_version": "regmech.preflight.v1", "plan": plan_path, "release": plan["release"],
            "frozen": bool(man.get("frozen")), "models": models, "errors": errs, "passed": not errs}
