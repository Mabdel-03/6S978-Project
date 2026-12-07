"""Declared identity of a served system (spec §11.8, §17.3; plan hard stop "served config != declared").

* ``model_manifest(system_id)`` is the lock (``locks/models/<system>.json``) reduced to what identifies the weights:
  repo, full revision and the digest over every file's sha256. Two systems that share weights (Qwen3 think/no-think)
  share a manifest.
* ``system_config(system_id, engine)`` is everything else that changes outputs: the registry entry, the serving
  block (sampling, caps, context length, chat-template switches), the vLLM defaults, the engine name and the sha256
  of the text-protocol module source (prompt wording and the answer parser). Any edit to these produces a new
  ``system_config_sha256`` and therefore new request ids, so a ledger can never be replayed under a changed config.
* ``verify_snapshot(lock)`` re-checks the served snapshot before serving: every locked file is present with the
  locked size and blob, and every file under 64 MiB is re-hashed in full (large LFS blobs are content-addressed
  by their sha256 blob names, which are checked). Any problem is a hard stop.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..hashing import sha256_obj
from ..paths import CONFIG_DIR

LOCK_DIR = CONFIG_DIR.parent / "locks" / "models"
SMALL_FILE_BYTES = 64 * 1024 * 1024


class ManifestError(RuntimeError):
    """Served snapshot or config differs from the declared one (hard stop)."""


def load_lock(system_id: str) -> dict[str, Any]:
    p = LOCK_DIR / f"{system_id}.json"
    if not p.exists():
        raise ManifestError(f"no lock for {system_id} ({p}); run `perturb-eval models resolve`")
    return json.loads(p.read_text())


def composite_block(system_id: str) -> dict[str, Any] | None:
    """The serving.yaml composite block of a composite system (None for any other class)."""
    if system_class(system_id) != "composite":
        return None
    blk = (serving().get("composite_systems") or {}).get(system_id)
    if blk is None:
        raise ManifestError(f"{system_id} has no composite_systems block in configs/models/serving.yaml")
    comps = registry()["systems"][system_id]["components"]
    if sorted(comps) != sorted([blk["chat"], blk["tool"]]):
        raise ManifestError(f"{system_id}: registry components {comps} != serving chat/tool {blk['chat']}/{blk['tool']}")
    return blk


def model_manifest(system_id: str) -> dict[str, Any]:
    blk = composite_block(system_id)
    if blk is not None:  # a composite serves no weights of its own: the identity of both components
        return {"composite": {"chat": {blk["chat"]: model_manifest(blk["chat"])},
                              "tool": {blk["tool"]: model_manifest(blk["tool"])}}}
    lock = load_lock(system_id)
    return {"repo_id": lock["repo_id"], "revision": lock["revision"], "files_digest": lock["files_digest"]}


def model_manifest_sha256(system_id: str) -> str:
    return sha256_obj(model_manifest(system_id))


def registry() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "models" / "systems.yaml").read_text())


def serving() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "models" / "serving.yaml").read_text())


def text_protocol_sha256() -> str:
    from . import prompting

    return hashlib.sha256(Path(prompting.__file__).read_bytes()).hexdigest()


def _src_sha(mod) -> str:
    return hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()


def _dose_shape_sha() -> str:
    """What a dose-shape readout depends on: ``dose_shape``'s source and its two constants. Not the whole
    ``data/dose.py``, whose label builder and summary (2026-12-07 shape_distribution fix) no served system uses."""
    import inspect

    from ..data import dose

    return hashlib.sha256(json.dumps({"src": inspect.getsource(dose.dose_shape), "sign": dose._SIGN,
                                      "order": list(dose.DOSE_ORDER_NM)}, sort_keys=True).encode()).hexdigest()


def system_class(system_id: str) -> str:
    reg = registry()["systems"].get(system_id)
    if reg is None:
        raise ManifestError(f"unknown system {system_id}")
    return reg["class"]


def cellgemma_calibrator_sha256(cfg: dict[str, Any]) -> str | None:
    """The frozen calibrator named in a profile system's config (cellgemma.yaml / serving.yaml profile_systems) (``calibrator: <file under locks/calibrators/>``) or None."""
    name = cfg.get("calibrator")
    if not name:
        return None
    p = LOCK_DIR.parent / "calibrators" / name
    if not p.exists():
        raise ManifestError(f"declared calibrator {p} missing")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def serve_spec(system_id: str) -> dict[str, Any]:
    """What the vLLM server must serve for ``system_id``: path (/v1/models root), max_model_len. Verifies the
    snapshot (and, for CellGemma, the overlay) against the locks; any problem raises ManifestError (hard stop)."""
    blk = composite_block(system_id)
    if blk is not None:  # the chat component is what is served; the tool's decoders are read from its snapshot
        tprobs = verify_snapshot(load_lock(blk["tool"]))
        if tprobs:
            raise ManifestError(f"tool {blk['tool']}: " + "; ".join(tprobs[:10]))
        return serve_spec(blk["chat"])
    lock = load_lock(system_id)
    probs = verify_snapshot(lock)
    if probs:
        raise ManifestError("; ".join(probs[:10]))
    if system_class(system_id) == "cellgemma":
        from . import cellgemma_overlay as ov
        from .cellgemma_plan import cellgemma_cfg

        root = Path(json.loads((LOCK_DIR / f"{system_id}.overlay.json").read_text())["overlay_dir"]).parents[2]
        p2 = ov.verify(root)
        if p2:
            raise ManifestError("overlay: " + "; ".join(p2[:10]))
        return {"path": str(ov.overlay_dir(root)), "max_model_len": int(cellgemma_cfg()["max_model_len"]),
                "kind": "completions"}
    srv = serving()
    if system_class(system_id) == "cellwhisperer":
        w = srv.get("cw_worker")
        if not w:
            raise ManifestError("configs/models/serving.yaml has no cw_worker block")
        if int(w["tokenizer_model_max_length"]) != int(lock["tokenizer_model_max_length"]):
            raise ManifestError(f"declared tokenizer_model_max_length {w['tokenizer_model_max_length']} != lock "
                                f"{lock['tokenizer_model_max_length']} (the released limit is never lifted)")
        return {"path": lock["snapshot"], "max_model_len": int(lock["tokenizer_model_max_length"]), "kind": "cw"}
    if system_id in (srv.get("profile_systems") or {}):
        return {"path": lock["snapshot"], "max_model_len": int(srv["profile_systems"][system_id]["max_model_len"]),
                "kind": "completions"}
    block = srv["chat_systems"].get(system_id)
    if block is None:
        raise ManifestError(f"{system_id} has no serving block in configs/models/serving.yaml")
    return {"path": lock["snapshot"], "max_model_len": int(block["max_model_len"]), "kind": "chat"}


def _cg_engine_name() -> str:
    from .cellgemma_plan import engine_name

    return engine_name()


def system_config(system_id: str, engine: str) -> dict[str, Any]:
    reg = registry()["systems"].get(system_id)
    if reg is None:
        raise ManifestError(f"unknown system {system_id}")
    srv = serving()
    if reg["class"] == "composite":
        from ..services import composite_engine, openai_engine
        from . import composite

        blk = composite_block(system_id)
        return {"system_id": system_id, "registry": reg, "composite": composite.tool_config_record(blk),
                "engine": engine, "chat": system_config(blk["chat"], "vllm-chat"),
                "tool": system_config(blk["tool"], _cg_engine_name()),
                "composite_sha256": {"composite": _src_sha(composite), "engine": _src_sha(composite_engine),
                                     "chat_engine": _src_sha(openai_engine)},
                "serving_schema": srv["schema_version"]}
    if reg["class"] == "cellgemma":
        from ..services import cellgemma_engine
        from . import calibration, cellgemma, composite
        from .cellgemma_plan import cellgemma_cfg

        cfg = cellgemma_cfg()
        out = {"system_id": system_id, "registry": reg, "cellgemma": cfg, "engine": engine,
               "readout_sha256": {"cellgemma": _src_sha(cellgemma), "engine": _src_sha(cellgemma_engine),
                                  "calibration": _src_sha(calibration), "gene_lookup": _src_sha(composite),
                                  "dose_shape": _dose_shape_sha()},
               "calibrator_sha256": cellgemma_calibrator_sha256(cfg), "serving_schema": srv["schema_version"]}
        if engine == "vllm-cellgemma":
            ov = json.loads((LOCK_DIR / f"{system_id}.overlay.json").read_text())
            out.update(vllm_defaults=srv["vllm_defaults"],
                       overlay={k: ov[k] for k in ("base_files_digest", "shard_sha256", "index_sha256",
                                                   "n_placeholders")})
        elif engine == "hf-cellgemma":  # DR-004: the HF reference generator, by file hash (no torch import here)
            gen = Path(__file__).resolve().parent.parent / "engines" / "cellgemma_hf.py"
            out.update(hf_generation={"generator_sha256": hashlib.sha256(gen.read_bytes()).hexdigest(),
                                      **cfg["hf_batch"]})
        else:
            raise ManifestError(f"{system_id}: unknown CellGemma engine {engine!r}")
        return out
    if reg["class"] == "cellwhisperer":
        from ..engines import cw_worker
        from ..services import cw_engine
        from . import cw_prompting, prompting

        track = reg.get("track")
        if track not in (srv.get("cw_tracks") or {}) or not isinstance(reg.get("drop_embedding"), bool):
            raise ManifestError(f"{system_id}: registry needs track in cw_tracks and a boolean drop_embedding")
        return {"system_id": system_id, "registry": reg, "worker": srv["cw_worker"], "track": srv["cw_tracks"][track],
                "engine": engine, "protocol_sha256": {"cw_prompting": _src_sha(cw_prompting),
                                                      "prompting_helpers": _src_sha(prompting),
                                                      "cw_engine": _src_sha(cw_engine),
                                                      "cw_worker": _src_sha(cw_worker)},
                "serving_schema": srv["schema_version"]}
    if system_id in (srv.get("profile_systems") or {}):
        from ..services import c2s_engine, cellgemma_engine
        from . import c2s, calibration, composite

        block = srv["profile_systems"][system_id]
        return {"system_id": system_id, "registry": reg, "serving": block, "vllm_defaults": srv["vllm_defaults"],
                "engine": engine, "readout_sha256": {"c2s": _src_sha(c2s), "engine": _src_sha(c2s_engine),
                                                     "profile_engine": _src_sha(cellgemma_engine),
                                                     "calibration": _src_sha(calibration),
                                                     "gene_lookup": _src_sha(composite),
                                                     "dose_shape": _dose_shape_sha()},
                "calibrator_sha256": cellgemma_calibrator_sha256(block), "serving_schema": srv["schema_version"]}
    block = srv["chat_systems"].get(system_id)
    if block is None:
        raise ManifestError(f"{system_id} has no serving block in configs/models/serving.yaml")
    from ..services import openai_engine

    # readout_sha256 (DR-047 amendment, INCIDENT-2026-12-07-chat-p04-ranked): the chat engine turns the parsed answer
    # into profile artifacts (P04 delta_profile / ranked_genes), so its source is part of the served config, exactly
    # as the profile engines' readouts are.
    return {"system_id": system_id, "registry": reg, "serving": block, "vllm_defaults": srv["vllm_defaults"],
            "engine": engine, "text_protocol_sha256": text_protocol_sha256(),
            "readout_sha256": {"chat_engine": _src_sha(openai_engine)},
            "serving_schema": srv["schema_version"]}


def system_config_sha256(system_id: str, engine: str) -> str:
    return sha256_obj(system_config(system_id, engine))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_snapshot(lock: dict[str, Any], full: bool = False) -> list[str]:
    """-> list of problems (empty = served snapshot equals the lock)."""
    snap = Path(lock["snapshot"])
    problems = []
    if not snap.is_dir():
        return [f"snapshot {snap} missing"]
    present = {str(p.relative_to(snap)) for p in snap.rglob("*") if not p.is_dir()}
    extra = sorted(present - set(lock["files"]))
    if extra:
        problems.append(f"unlocked files in snapshot: {extra[:5]}")
    for rel, rec in sorted(lock["files"].items()):
        p = snap / rel
        if not p.exists():
            problems.append(f"{rel}: missing")
            continue
        real = p.resolve()
        if real.stat().st_size != rec["bytes"]:
            problems.append(f"{rel}: size {real.stat().st_size} != {rec['bytes']}")
            continue
        if rec.get("blob") and p.is_symlink() and real.name != rec["blob"]:
            problems.append(f"{rel}: blob {real.name} != {rec['blob']}")
            continue
        if full or rec["bytes"] <= SMALL_FILE_BYTES:
            if _sha256(real) != rec["sha256"]:
                problems.append(f"{rel}: sha256 differs from the lock")
    digest = hashlib.sha256(json.dumps(lock["files"], sort_keys=True).encode()).hexdigest()
    if digest != lock["files_digest"]:
        # the lock itself must be internally consistent (files_digest recomputes from its per-file hashes)
        problems.append("lock files_digest does not recompute from its per-file sha256")
    return problems
