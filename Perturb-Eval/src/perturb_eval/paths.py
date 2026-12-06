"""Root resolution (spec §20.1): CLI override > supplied config > env PERTURB_EVAL_ROOT > error.

There is no implicit personal filesystem path.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]  # .../Perturb-Eval
CONFIG_DIR = PKG_ROOT / "configs"


class RootNotConfigured(RuntimeError):
    pass


def resolve_root(cli_root: str | None = None, config_path: str | Path | None = None) -> Path:
    if cli_root:
        return Path(cli_root).resolve()
    cfg = Path(config_path) if config_path else CONFIG_DIR / "root.yaml"
    if cfg.exists():
        data = yaml.safe_load(cfg.read_text()) or {}
        if data.get("perturb_eval_root"):
            return Path(data["perturb_eval_root"]).resolve()
    env = os.environ.get("PERTURB_EVAL_ROOT")
    if env:
        return Path(env).resolve()
    raise RootNotConfigured("set --root, configs/root.yaml:perturb_eval_root or PERTURB_EVAL_ROOT")


class Layout:
    def __init__(self, root: Path):
        self.root = root

    def __getattr__(self, name: str) -> Path:  # raw, canonical, derived, releases, harbor, ...
        if name in {"raw", "canonical", "derived", "releases", "harbor", "envs", "sif", "models", "runs",
                    "reports", "logs", "hf_cache", "cache", "tmp"}:
            return self.root / name
        raise AttributeError(name)

    def release(self, rel: str) -> Path:
        return self.root / "releases" / rel

    def public(self, rel: str) -> Path:
        return self.release(rel) / "public"

    def private(self, rel: str) -> Path:
        return self.release(rel) / "private"
