"""Release assembly (spec §20 ``tasks build``) and Harbor rendering of a release (``harbor render``).

A release is an immutable directory ``$PE/releases/<name>/``, published atomically by ``release.AtomicRelease``:

    release.json                           families, counts, file hashes, scorer version and tree hash, provenance
    public/<F>/episodes.jsonl              byte copy of derived/tasks/<v>/<F>/public/episodes.jsonl
    public/assets/index.json               every public asset an episode references: handle -> {path, sha256, ...}
    public/assets/<handle>.npz
    index/<F>/meta.jsonl                   host-side strata (never shown to a model)
    private/<F>/gold.jsonl
    private/<F>/profiles/<episode_id>.npz  P04 vector gold
    checks/oracle.json                     every episode's oracle, graded by the real verifier code

HARD STOPS (``ReleaseHardStop``; the CLI exits 3):
- an episode or gold record fails strict validation, or their ids or query sets disagree;
- a referenced public asset is missing, or its bytes differ from the sha256 the episode declares;
- gold was written by another scorer version;
- the vendored scorer tree differs from ``locks/scorer.lock.json`` for this scorer version;
- an episode with a scorable objective does not score 1.0 under its own oracle through ``scoring.grader.grade``
  (the scorer cannot reproduce gold).

Rendering verifies the release merkle first, then writes Harbor task trees for a selected subset (family x
partition, optional explicit episode ids). Each subset is itself an atomic, immutable directory. Task names are
opaque: ``pe-`` + 12 hex of H(release merkle, episode id).
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .hashing import canonical_bytes, sha256_bytes, sha256_obj
from .paths import CONFIG_DIR
from .release import AtomicRelease, sha256_file, verify_tree
from .schemas.episode import Episode
from .schemas.gold import Gold
from .scoring.episode_scorer import SCORER_VERSION

TASK_VERSION = "v0.1.0"
SCORER_LOCK = CONFIG_DIR.parent / "locks" / "scorer.lock.json"
PROFILE_FAMILIES = {"P04"}


class ReleaseHardStop(RuntimeError):
    """Release integrity failure: halts the release and everything that depends on it."""


# ---------------------------------------------------------------------------------------------------------- scorer
def scorer_tree_files() -> list[Path]:
    """Exactly the files ``harbor.render.vendor_runtime`` copies into every task's tests/runtime."""
    from .harbor.render import PKG, VENDOR_SKIP, VENDORED

    out: list[Path] = []
    for item in VENDORED:
        p = PKG / item
        if p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and not any(s in f.parts for s in VENDOR_SKIP)
                    and f.name not in VENDOR_SKIP and f.suffix != ".pyc"]
        else:
            out.append(p)
    return sorted(out, key=lambda f: f.relative_to(PKG).as_posix())


def scorer_tree_sha256() -> str:
    from .harbor.render import PKG

    h = hashlib.sha256()
    for f in scorer_tree_files():
        h.update(f.relative_to(PKG).as_posix().encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return h.hexdigest()


def check_scorer_lock() -> str:
    """The vendored grader code may change only together with a SCORER_VERSION bump (recorded in the lock)."""
    tree = scorer_tree_sha256()
    lock = json.loads(SCORER_LOCK.read_text()) if SCORER_LOCK.exists() else {}
    want = (lock.get("versions") or {}).get(SCORER_VERSION)
    if want != tree:
        raise ReleaseHardStop(f"scorer tree {tree} != locks/scorer.lock.json[{SCORER_VERSION}]={want}: bump "
                              "SCORER_VERSION, record the new tree hash and rebuild gold")
    return tree


# ---------------------------------------------------------------------------------------------------------- oracle
def _npz_bytes(**arrays: Any) -> bytes:
    import numpy as np

    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def oracle_bundle(ep: Episode, gold: Gold, gold_arrays: dict | None) -> tuple[bytes, bytes, dict[str, bytes]]:
    """(submission bytes, execution envelope bytes, oracle profile files) for one episode."""
    from .tasks.oracle import oracle_profiles, oracle_submission
    from .tasks.smoke import oracle_execution_obj, submission_bytes

    sub = oracle_submission(ep, gold)
    files: dict[str, bytes] = {}
    hashes: list[dict[str, Any]] = []
    if ep.task_family in PROFILE_FAMILIES:
        if gold_arrays is None:
            raise ReleaseHardStop(f"{ep.episode_id}: P04 gold profile missing")
        files = oracle_profiles(gold_arrays)
        universe = next((b.gene_universe_sha256 for b in ep.baseline_inputs), None) or "0" * 64
        kinds = {"profiles/delta_profile.npz": ("delta_profile", "mean_log1p_tp10k_delta"),
                 "profiles/ranked_genes.npz": ("ranked_genes", "signed_rank")}
        by_kind = {q.prediction_kind.value: q for q in ep.queries}
        sub["answers"], sub["profile_artifacts"] = [], []
        for rel, data in sorted(files.items()):
            kind, scale = kinds[rel]
            q = by_kind.get("numeric_delta" if kind == "delta_profile" else "signed_rank")
            if q is None:
                continue
            import numpy as np

            n = int(np.load(io.BytesIO(data), allow_pickle=False)["genes"].shape[0])
            sub["profile_artifacts"].append({"path": rel, "sha256": sha256_bytes(data), "shape": [n],
                                             "gene_universe_sha256": universe, "effect_scale": scale,
                                             "reference_frame": "matched_control", "kind": kind})
            sub["answers"].append({"query_id": q.query_id, "prediction_kind": q.prediction_kind.value,
                                   "effect_scale": q.effect_scale.value})
            hashes.append({"path": rel, "sha256": sha256_bytes(data), "size_bytes": len(data)})
        answered = {a["query_id"] for a in sub["answers"]}
        sub["answers"] += [{"query_id": q.query_id, "prediction_kind": q.prediction_kind.value,
                            "effect_scale": q.effect_scale.value, "abstain": True}
                           for q in ep.queries if q.query_id not in answered]
        files = {rel: data for rel, data in files.items() if any(p["path"] == rel for p in sub["profile_artifacts"])}
    sub_b = submission_bytes(sub)
    env = oracle_execution_obj(sub_b, ep)
    env["profiles"] = hashes
    return sub_b, canonical_bytes(env), files


def grade_oracle(ep: Episode, gold: Gold, gold_profile: bytes | None, work: Path) -> dict[str, Any]:
    """Grade the oracle through the real verifier driver (receipt + envelope + hash checks included)."""
    import numpy as np

    from .scoring.grader import grade

    shutil.rmtree(work, ignore_errors=True)
    tests, art, out = work / "tests", work / "artifacts", work / "out"
    tests.mkdir(parents=True)
    (art / "profiles").mkdir(parents=True)
    (tests / "episode.json").write_bytes(canonical_bytes(ep))
    (tests / "gold.json").write_bytes(canonical_bytes(gold))
    (tests / "receipt.json").write_bytes(canonical_bytes({"episode_id": ep.episode_id,
                                                          "episode_public_sha256": sha256_obj(ep),
                                                          "scorer_version": SCORER_VERSION}))
    arrays = None
    if gold_profile is not None:
        (tests / "gold_profile.npz").write_bytes(gold_profile)
        with np.load(io.BytesIO(gold_profile), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    sub_b, env_b, files = oracle_bundle(ep, gold, arrays)
    (art / "submission.json").write_bytes(sub_b)
    (art / "execution.json").write_bytes(env_b)
    for rel, data in files.items():
        (art / rel).write_bytes(data)
    reward = grade(tests, art, out)
    metrics = json.loads((out / "metrics.json").read_text())
    return {"reward": reward["reward"], "valid_submission": reward["valid_submission"],
            "reward_scope": metrics["reward_scope"], "n_eligible": reward["n_eligible"]}


def oracle_ok(r: dict[str, Any]) -> bool:
    if r["valid_submission"] != 1.0:
        return False
    if r["reward_scope"] == "protocol_only":
        return True  # nothing scorable (controls, judge-only queries): a valid complete submission is the check
    return abs(r["reward"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------------------------------------- assets
def asset_index(root: Path, version: str = TASK_VERSION) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    base = root / "derived" / "public_assets" / version
    for idx in sorted(base.rglob("index.json")):
        for h, rec in json.loads(idx.read_text()).items():
            path = idx.parent / rec["path"]
            entry = {**rec, "abs_path": str(path), "group": idx.parent.relative_to(base).as_posix()}
            if h in out and out[h].get("sha256") != rec.get("sha256"):
                raise ReleaseHardStop(f"asset handle {h} declared twice with different sha256")
            out.setdefault(h, entry)
    return out


def episode_asset_refs(ep: Episode) -> list[tuple[str, str]]:
    refs = [(b.handle, b.sha256) for b in ep.baseline_inputs]
    refs += [(s.handle, s.sha256) for s in ep.support_observations]
    return refs


# ---------------------------------------------------------------------------------------------------------- assembly
def _jsonl(p: Path) -> list[dict[str, Any]]:
    with open(p) as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class FamilyInputs:
    family: str
    episodes: Path
    gold: Path
    meta: Path
    profiles: Path | None


def family_inputs(root: Path, family: str, version: str = TASK_VERSION) -> FamilyInputs:
    d = root / "derived" / "tasks" / version / family
    paths = FamilyInputs(family, d / "public" / "episodes.jsonl", d / "private" / "gold.jsonl",
                         d / "index" / "meta.jsonl",
                         (d / "private" / "profiles") if (d / "private" / "profiles").is_dir() else None)
    for p in (paths.episodes, paths.gold, paths.meta):
        if not p.exists():
            raise ReleaseHardStop(f"{family}: missing {p}")
    return paths


def assemble(root: Path, name: str, families: Iterable[str], *, version: str = TASK_VERSION,
             dry_run: bool = False, log=print, task_sets: dict[str, str] | None = None) -> dict[str, Any]:
    """``task_sets``: family -> task-set version to read that family from instead of ``version`` (paired DGN views,
    e.g. ``{"P03": "v0.1.0-view-metadata_only"}``); public assets always come from ``version``."""
    root = Path(root)
    families = list(dict.fromkeys(families))
    task_sets = dict(task_sets or {})
    if set(task_sets) - set(families):
        raise ReleaseHardStop(f"task-set override for a family not in the release: {sorted(set(task_sets) - set(families))}")
    tree = check_scorer_lock()
    assets = asset_index(root, version)
    final = root / "releases" / name
    plan = {"release": name, "path": str(final), "families": families, "scorer_version": SCORER_VERSION,
            "scorer_tree_sha256": tree}
    if task_sets:
        plan["task_sets"] = dict(sorted(task_sets.items()))
    if dry_run:
        return {"dry_run": True, **plan}
    seen_ids: set[str] = set()
    report: dict[str, Any] = {"families": {}}
    with AtomicRelease(final, manifest_extra={"kind": "perturb_eval_release", "name": name}) as rel, \
            tempfile.TemporaryDirectory(prefix="pe-oracle-") as tmp:
        st = rel.staging
        used_assets: dict[str, dict[str, Any]] = {}
        for fam in families:
            fi = family_inputs(root, fam, task_sets.get(fam, version))
            eps_raw = _jsonl(fi.episodes)
            golds_raw = _jsonl(fi.gold)
            metas = _jsonl(fi.meta)
            gold_by = {g["episode_id"]: g for g in golds_raw}
            meta_ids = {m.get("episode_id") for m in metas}
            if len(gold_by) != len(golds_raw) or set(gold_by) != {e["episode_id"] for e in eps_raw}:
                raise ReleaseHardStop(f"{fam}: episode and gold id sets differ")
            if meta_ids != set(gold_by):
                raise ReleaseHardStop(f"{fam}: index meta ids differ from episode ids")
            counts: dict[str, Any] = {"n_episodes": len(eps_raw), "oracle": {"objective_1.0": 0, "protocol_only": 0,
                                                                              "compatibility_diagnostic_1.0": 0}}
            bad: list[str] = []
            for k, e in enumerate(eps_raw):
                ep = Episode.model_validate(e)
                if ep.task_family != fam:
                    raise ReleaseHardStop(f"{ep.episode_id}: task_family {ep.task_family} in {fam}")
                if ep.episode_id in seen_ids:
                    raise ReleaseHardStop(f"duplicate episode id {ep.episode_id} across families")
                seen_ids.add(ep.episode_id)
                gold = Gold.model_validate(gold_by[ep.episode_id])
                if gold.scorer.version != SCORER_VERSION:
                    raise ReleaseHardStop(f"{fam}: gold scorer version {gold.scorer.version} != {SCORER_VERSION}"
                                          " (rebuild gold)")
                if {q.query_id for q in gold.queries} != {q.query_id for q in ep.queries}:
                    raise ReleaseHardStop(f"{ep.episode_id}: gold and episode query sets differ")
                for h, sha in episode_asset_refs(ep):
                    a = assets.get(h)
                    if a is None:
                        raise ReleaseHardStop(f"{ep.episode_id}: public asset {h} not found")
                    if h not in used_assets:
                        actual = sha256_file(Path(a["abs_path"]))
                        if actual != a.get("sha256"):
                            raise ReleaseHardStop(f"asset {h}: file sha256 {actual} != index {a.get('sha256')}")
                        used_assets[h] = a
                    if sha != used_assets[h]["sha256"]:
                        raise ReleaseHardStop(f"{ep.episode_id}: asset {h} declared {sha} != {used_assets[h]['sha256']}")
                prof = None
                if fam in PROFILE_FAMILIES:
                    pp = (fi.profiles or Path("/nonexistent")) / f"{ep.episode_id}.npz"
                    if not pp.exists():
                        raise ReleaseHardStop(f"{ep.episode_id}: missing P04 gold profile")
                    prof = pp.read_bytes()
                    want = gold.scorer.config.get("gold_profile_sha256")
                    if want and sha256_bytes(prof) != want:
                        raise ReleaseHardStop(f"{ep.episode_id}: gold profile sha256 differs from gold record")
                r = grade_oracle(ep, gold, prof, Path(tmp) / "w")
                if not oracle_ok(r):
                    bad.append(f"{ep.episode_id}:{r}")
                elif r["reward_scope"] == "protocol_only":
                    counts["oracle"]["protocol_only"] += 1
                elif r["reward_scope"] == "compatibility_diagnostic":
                    counts["oracle"]["compatibility_diagnostic_1.0"] += 1
                else:
                    counts["oracle"]["objective_1.0"] += 1
                if (k + 1) % 5000 == 0:
                    log(f"[release] {fam} {k + 1}/{len(eps_raw)} oracle-checked")
            if bad:
                raise ReleaseHardStop(f"{fam}: {len(bad)} oracle failures (scorer cannot reproduce gold): {bad[:3]}")
            for sub, src in (("public", fi.episodes), ("private", fi.gold), ("index", fi.meta)):
                dst = st / sub / fam / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            if fi.profiles is not None:
                shutil.copytree(fi.profiles, st / "private" / fam / "profiles",
                                ignore=shutil.ignore_patterns(".*"))
            counts["files"] = {"episodes_sha256": sha256_file(fi.episodes), "gold_sha256": sha256_file(fi.gold),
                               "meta_sha256": sha256_file(fi.meta)}
            parts: dict[str, int] = {}
            for m in metas:
                parts[str(m.get("partition"))] = parts.get(str(m.get("partition")), 0) + 1
            counts["partitions"] = dict(sorted(parts.items()))
            report["families"][fam] = counts
            log(f"[release] {fam}: {counts['n_episodes']} episodes, oracle {counts['oracle']}")
        adir = st / "public" / "assets"
        adir.mkdir(parents=True, exist_ok=True)
        index = {}
        for h, a in sorted(used_assets.items()):
            src = Path(a["abs_path"])
            shutil.copyfile(src, adir / src.name)
            index[h] = {k: v for k, v in a.items() if k not in ("abs_path",)} | {"path": src.name}
        (adir / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))
        (st / "checks").mkdir()
        (st / "checks" / "oracle.json").write_text(json.dumps(
            {f: c["oracle"] for f, c in report["families"].items()}, indent=1, sort_keys=True))
        # content only: the creation time and code version live in manifest.json (outside the merkle), so an
        # identical re-assembly is a noop and any content change under the same name is a conflict
        info = {**plan, "task_version": version, "n_assets": len(index), "families_detail": report["families"],
                "sources_lock_sha256": _maybe_sha(CONFIG_DIR.parent / "locks" / "sources.lock.json"),
                "labels_config_sha256": _maybe_sha(CONFIG_DIR / "labels.yaml"),
                "tasks_config_sha256": _maybe_sha(CONFIG_DIR / "tasks.yaml")}
        (st / "release.json").write_text(json.dumps(info, indent=1, sort_keys=True))
        res = rel.publish()
    return {**plan, **res, "families": report["families"]}


def _maybe_sha(p: Path) -> str | None:
    return sha256_file(p) if p.exists() else None


# ---------------------------------------------------------------------------------------------------------- render
def partition_label(meta: dict[str, Any]) -> str:
    """``partition`` of a one-profile meta; for a ``membership`` meta (P04/P05) its partitions joined by ``+`` in
    sorted order (``dev+test``: dev under one profile, test under another)."""
    if "partition" in meta or "membership" not in meta:
        return str(meta.get("partition"))
    return "+".join(sorted(set((meta.get("membership") or {}).values()))) or "None"


def task_name(release_merkle: str, episode_id: str) -> str:
    return "pe-" + hashlib.sha256(f"{release_merkle}\0{episode_id}".encode()).hexdigest()[:12]


def render_subset(root: Path, name: str, *, backend: str, families: Iterable[str], partitions: Iterable[str],
                  episode_ids: Iterable[str] | None = None, subset: str | None = None,
                  agent_timeout: float = 3600.0, verifier_timeout: float = 300.0, dry_run: bool = False,
                  log=print) -> dict[str, Any]:
    from .harbor.g1 import sif_from_lock
    from .harbor.render import TaskBundle, render_task, roundtrip_check
    from .runs.predict import in_partitions

    root = Path(root)
    rel = root / "releases" / name
    mk = verify_tree(rel)["merkle_sha256"]
    families, partitions = list(families), set(partitions)
    want = set(episode_ids) if episode_ids is not None else None
    selected: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for fam in families:
        metas = {m["episode_id"]: m for m in _jsonl(rel / "index" / fam / "meta.jsonl")}
        golds = {g["episode_id"]: g for g in _jsonl(rel / "private" / fam / "gold.jsonl")}
        for e in _jsonl(rel / "public" / fam / "episodes.jsonl"):
            m = metas[e["episode_id"]]
            # P04/P05 metas carry a per-profile ``membership`` instead of one ``partition`` (same rule as predict)
            if not (in_partitions(m, partitions) or str(m.get("partition")) in partitions):
                continue
            if want is not None and e["episode_id"] not in want:
                continue
            selected.append((fam, e, golds[e["episode_id"]], m))
    if want is not None and len(selected) != len(want):
        missing = sorted(want - {e["episode_id"] for _, e, _, _ in selected})
        raise ReleaseHardStop(f"{len(missing)} requested episodes not in the selected families/partitions: "
                              f"{missing[:3]}")
    subset = subset or "-".join(families) + "_" + "-".join(sorted(partitions))
    out = root / "harbor" / name / backend / subset
    plan = {"release": name, "release_merkle": mk, "backend": backend, "subset": subset, "path": str(out),
            "n_tasks": len(selected), "partitions": sorted(partitions)}
    if dry_run:
        return {"dry_run": True, **plan}
    sif_path = sif_sha = None
    if backend == "singularity":
        sif_path, sif_sha = sif_from_lock(root)
    tasks: dict[str, str] = {}
    with AtomicRelease(out, manifest_extra={"kind": "perturb_eval_harbor_subset", **plan}) as ar:
        problems: list[str] = []
        for i, (fam, e, g, m) in enumerate(selected):
            ep, gold = Episode.model_validate(e), Gold.model_validate(g)
            prof = None
            arrays = None
            if fam in PROFILE_FAMILIES:
                import numpy as np

                prof = (rel / "private" / fam / "profiles" / f"{ep.episode_id}.npz").read_bytes()
                with np.load(io.BytesIO(prof), allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
            sub_b, env_b, files = oracle_bundle(ep, gold, arrays)
            tn = task_name(mk, ep.episode_id)
            b = TaskBundle(task_name=tn, episode=ep, gold=gold, oracle_submission=sub_b, oracle_execution=env_b,
                           metadata={"release": name, "release_merkle": mk, "partition": partition_label(m)},
                           extra_tests={"gold_profile.npz": prof} if prof is not None else {},
                           oracle_profiles=files)
            sections = render_task(ar.staging / tn, b, backend, sif_path=sif_path, sif_sha256=sif_sha,
                                   agent_timeout=agent_timeout, verifier_timeout=verifier_timeout)
            if i == 0:  # T-H01 round trip on the first task of every subset (identical template for the rest)
                problems += roundtrip_check((ar.staging / tn / "task.toml").read_text(), sections)
            tasks[tn] = ep.episode_id
            if (i + 1) % 1000 == 0:
                log(f"[render] {subset}: {i + 1}/{len(selected)}")
        if problems:
            raise ReleaseHardStop(f"task.toml round trip lost fields: {problems}")
        (ar.staging / "subset.json").write_text(json.dumps({**plan, "tasks": tasks}, indent=1, sort_keys=True))
        res = ar.publish()
    return {**plan, **res}


# ---------------------------------------------------------------------------------------------------------- regold
REGOLD_FAMILIES = ["P01", "P02", "I01", "M04", "M01", "M02", "I02", "S01", "S02", "S03"]


def _strip_version(g: dict[str, Any]) -> dict[str, Any]:
    return {**g, "scorer": {k: v for k, v in g["scorer"].items() if k != "version"}}


def regold_check(root: Path, snapshot: Path, families: Iterable[str] = REGOLD_FAMILIES,
                 version: str = TASK_VERSION) -> dict[str, Any]:
    """After a scorer-version bump, gold must differ from its snapshot ONLY in scorer.version (now SCORER_VERSION)
    and the public episodes must be byte-identical. Anything else is a hard stop."""
    out: dict[str, Any] = {}
    for fam in families:
        fi = family_inputs(root, fam, version)
        old_g, new_g = _jsonl(snapshot / f"{fam}.gold.jsonl"), _jsonl(fi.gold)
        if sha256_file(snapshot / f"{fam}.episodes.jsonl") != sha256_file(fi.episodes):
            raise ReleaseHardStop(f"{fam}: public episodes changed during the gold rebuild")
        if len(old_g) != len(new_g):
            raise ReleaseHardStop(f"{fam}: gold count {len(old_g)} -> {len(new_g)}")
        diff = [n["episode_id"] for o, n in zip(old_g, new_g) if _strip_version(o) != _strip_version(n)]
        wrong = [n["episode_id"] for n in new_g if n["scorer"]["version"] != SCORER_VERSION]
        if diff or wrong:
            raise ReleaseHardStop(f"{fam}: {len(diff)} gold records changed beyond the version, {len(wrong)} not at "
                                  f"{SCORER_VERSION}: {(diff + wrong)[:3]}")
        out[fam] = {"n": len(new_g), "old_versions": sorted({g["scorer"]["version"] for g in old_g}),
                    "new_gold_sha256": sha256_file(fi.gold)}
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["regold-check"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--snapshot", required=True)
    a = ap.parse_args(argv)
    try:
        rep = regold_check(Path(a.root), Path(a.snapshot))
    except ReleaseHardStop as e:
        print(f"HARD STOP {e}", file=sys.stderr)
        return 3
    (Path(a.snapshot) / "regold_check.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
