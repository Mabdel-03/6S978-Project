"""Frozen adapted-C2S recipe and output layout (DR-024)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..paths import CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "training" / "c2s_adapted.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or CONFIG_PATH).read_text())


def config_sha256(path: Path | None = None) -> str:
    return hashlib.sha256(Path(path or CONFIG_PATH).read_bytes()).hexdigest()


def system_cfg(cfg: dict[str, Any], system: str) -> dict[str, Any]:
    if system not in cfg["systems"]:
        raise SystemExit(f"{system} is not an adapted system in {CONFIG_PATH.name}")
    return cfg["systems"][system]


def adapted_root(root: Path) -> Path:
    return Path(root) / "models" / "adapted"


def data_dir(root: Path, profile: str, cfg: dict[str, Any]) -> Path:
    """Example files are per profile (shared by the 410M and 2B systems of that profile)."""
    return adapted_root(root) / "_data" / cfg["data"]["version"] / profile


def system_dir(root: Path, system: str) -> Path:
    return adapted_root(root) / system


def work_dir(root: Path, system: str) -> Path:
    return system_dir(root, system) / "_work"


def final_dir(root: Path, system: str) -> Path:
    return system_dir(root, system) / "final"


def write_json_atomic(path: Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n").encode()
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()
