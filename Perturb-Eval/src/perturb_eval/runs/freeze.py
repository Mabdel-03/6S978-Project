"""Final-test freeze (spec §22 G9, T-H09): final-test execution refuses unresolved versions and unrecorded prompt or
scorer changes.

``perturb-eval run freeze --system S ... --release R ...`` writes ``configs/runs/final_freeze.json`` once (O_EXCL; a
second freeze needs the file moved aside, which is itself a recorded change). It records:

* per system: the registry revision (an adapted fine-tune: its locked files digest; ``UNRESOLVED`` refuses the freeze; a registry-``blocked`` system is listed under
  ``excluded`` with its reason, never frozen), the model manifest hash, and the system config hash for its production
  engine (which already covers serving, decoding, prompt helpers, calibrators and the text protocol);
* globally: the text protocol hash, the scorer version with its locked tree hash, and the sha256 of every config file
  that shapes tasks, labels, splits, exposure, serving or the primary comparisons;
* per release: its merkle hash.

``check(...)`` recomputes every value. ``run predict`` / ``run cellgemma-hf-plan`` call it whenever a plan touches a
test episode, and ``harbor.package`` whenever a subset holds a test task; any difference (or no freeze, or a system or
release absent from it) refuses the run with exit 3. Dev, train and calibration runs are never affected.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

from ..paths import CONFIG_DIR

FREEZE_VERSION = "pe-freeze-1"
FREEZE_PATH = CONFIG_DIR / "runs" / "final_freeze.json"
GLOBAL_CONFIGS = ("labels.yaml", "tasks.yaml", "programs.yaml", "contrasts.yaml", "datasets.yaml", "i02.yaml",
                  "mechanism.yaml", "gx.yaml", "models/systems.yaml", "models/serving.yaml", "models/cellgemma.yaml",
                  "models/parity.yaml", "exposure/checkpoints.yaml", "runs/core_primary_comparisons.yaml",
                  "runs/headline_rules.yaml", "runs/final_g9.yaml")
GLOBAL_DIRS = ("splits", "mechanism_refs", "selections", "review")


class FreezeRefusal(RuntimeError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def config_hashes() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for rel in GLOBAL_CONFIGS:
        p = CONFIG_DIR / rel
        out[rel] = _sha(p) if p.exists() else None
    for d in GLOBAL_DIRS:
        base = CONFIG_DIR / d
        for p in sorted(base.rglob("*")) if base.is_dir() else []:
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(CONFIG_DIR).as_posix()] = _sha(p)
    return out


def scorer_identity() -> dict[str, str]:
    from ..release_build import check_scorer_lock
    from ..scoring.episode_scorer import SCORER_VERSION

    return {"version": SCORER_VERSION, "tree_sha256": check_scorer_lock()}


def system_identity(system: str) -> dict[str, Any]:
    from ..analysis.budget import engine_for
    from ..models.manifest import model_manifest_sha256, registry, system_config_sha256

    reg = registry()["systems"][system]
    if reg.get("blocked"):
        return {"blocked": reg["blocked"]}
    rev = reg.get("revision")
    if rev is None and reg.get("regime") == "adapted":
        # a local train-only fine-tune has no hub revision: its identity is the locked files digest
        # (locks/models/<system>.json `revision`, which the model manifest also covers); no lock -> unresolved
        from ..models.manifest import ManifestError, load_lock

        try:
            rev = load_lock(system).get("revision")
        except ManifestError:
            rev = None
    if rev in (None, "", "UNRESOLVED") and reg.get("class") != "composite":
        raise FreezeRefusal(f"{system}: model revision is unresolved")
    eng = engine_for(system)
    return {"revision": rev, "engine": eng, "model_manifest_sha256": model_manifest_sha256(system),
            "system_config_sha256": system_config_sha256(system, eng)}


def release_identity(root: Path, release: str) -> str:
    m = root / "releases" / release / "manifest.json"
    if not m.exists():
        raise FreezeRefusal(f"release {release} has no manifest")
    return json.loads(m.read_text())["merkle_sha256"]


def build(root: Path, systems: Iterable[str], releases: Iterable[str]) -> dict[str, Any]:
    from ..models.manifest import text_protocol_sha256

    frozen, excluded = {}, {}
    for s in sorted(set(systems)):
        ident = system_identity(s)
        if "blocked" in ident:
            excluded[s] = ident["blocked"]
        else:
            frozen[s] = ident
    return {"version": FREEZE_VERSION, "systems": frozen, "excluded_systems": excluded,
            "text_protocol_sha256": text_protocol_sha256(), "scorer": scorer_identity(),
            "configs": config_hashes(), "releases": {r: release_identity(root, r) for r in sorted(set(releases))}}


def write(root: Path, systems: Iterable[str], releases: Iterable[str], path: Path | None = None) -> dict[str, Any]:
    path = path or FREEZE_PATH
    rec = build(root, systems, releases)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)  # never overwritten in place
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def check(root: Path, systems: Iterable[str], releases: Iterable[str] = (), path: Path | None = None) -> list[str]:
    """Every difference between now and the recorded freeze, for these systems and releases ([] = frozen)."""
    from ..models.manifest import text_protocol_sha256

    path = path or FREEZE_PATH
    if not path.exists():
        return [f"no final freeze recorded ({path.name}): test execution is refused until `run freeze`"]
    fr = json.loads(path.read_text())
    probs: list[str] = []
    if fr.get("version") != FREEZE_VERSION:
        probs.append(f"freeze version {fr.get('version')} != {FREEZE_VERSION}")
    if fr.get("text_protocol_sha256") != text_protocol_sha256():
        probs.append("text protocol (models/prompting.py) changed after the freeze")
    try:
        sc = scorer_identity()
    except Exception as e:  # noqa: BLE001 - an unlocked scorer tree is itself a refusal
        probs.append(f"scorer tree not locked: {e}")
        sc = None
    if sc is not None and fr.get("scorer") != sc:
        probs.append(f"scorer changed after the freeze: {fr.get('scorer')} -> {sc}")
    now = config_hashes()
    for k in sorted(set(now) | set(fr.get("configs") or {})):
        if (fr.get("configs") or {}).get(k) != now.get(k):
            probs.append(f"config {k} changed after the freeze")
    for s in sorted(set(systems)):
        want = (fr.get("systems") or {}).get(s)
        if want is None:
            probs.append(f"system {s} is not in the freeze" + (" (excluded: " + fr["excluded_systems"][s] + ")"
                                                              if s in (fr.get("excluded_systems") or {}) else ""))
            continue
        try:
            have = system_identity(s)
        except FreezeRefusal as e:
            probs.append(str(e))
            continue
        for k in ("revision", "engine", "model_manifest_sha256", "system_config_sha256"):
            if have.get(k) != want.get(k):
                probs.append(f"{s}: {k} changed after the freeze")
    for r in sorted(set(releases)):
        want = (fr.get("releases") or {}).get(r)
        if want is None:
            probs.append(f"release {r} is not in the freeze")
            continue
        try:
            if release_identity(root, r) != want:
                probs.append(f"release {r} merkle changed after the freeze")
        except FreezeRefusal as e:
            probs.append(str(e))
    return probs


def touches_test(metas: Iterable[dict[str, Any]], partitions: Iterable[str] | None) -> bool:
    """A plan is final-test execution when it asks for ``test`` or selects an episode that is test under its only
    profile (``partition``) or under every profile it belongs to (``membership``)."""
    if partitions and "test" in set(partitions):
        return True
    for m in metas:
        if m.get("partition") == "test":
            return True
        mem = m.get("membership")
        if "partition" not in m and mem and set(mem.values()) == {"test"}:
            return True
    return False
