"""`perturb-eval` command line (spec §20). Commands are registered as their work package lands.

Every mutating command supports --dry-run, refuses to overwrite a different immutable artifact, and
prints a machine-readable receipt.
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Optional

import typer

from . import __version__
from .paths import PKG_ROOT, RootNotConfigured, resolve_root

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Perturb-Eval benchmark CLI")
schemas_app = typer.Typer(no_args_is_help=True, help="Typed schema export")
app.add_typer(schemas_app, name="schemas")
sources_app = typer.Typer(no_args_is_help=True, help="Source acquisition, verification, locking, inspection")
app.add_typer(sources_app, name="sources")


def _receipt(obj: dict) -> None:
    typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))


@app.command()
def doctor(root: Optional[str] = typer.Option(None, "--root"), backend: str = typer.Option("singularity")) -> None:
    """Report interpreter, package/Harbor versions, backend executables and optional gaps."""
    rep: dict = {"perturb_eval": __version__, "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        rep["root"] = str(resolve_root(root))
    except RootNotConfigured as e:
        rep["root"] = f"UNRESOLVED: {e}"
    for mod in ("harbor", "pydantic", "numpy", "scipy", "pandas", "pyarrow", "h5py", "anndata", "fastapi",
                "uvicorn", "anthropic", "httpx"):
        try:
            m = importlib.import_module(mod)
            rep[mod] = getattr(m, "__version__", "present")
        except Exception:
            rep[mod] = "MISSING"
    rep["torch_loaded_by_core"] = "torch" in sys.modules or "transformers" in sys.modules
    rep["backend"] = backend
    rep["executables"] = {x: shutil.which(x) for x in ("apptainer", "singularity", "docker", "podman", "sbatch")}
    if sys.version_info < (3, 12):
        rep["warning"] = "orchestration requires Python 3.12 (Harbor 0.27)"
    if rep.get("harbor") not in ("0.27.0",):
        rep["harbor_pin_ok"] = False
    _receipt(rep)


@schemas_app.command("export")
def schemas_export(output: Path = typer.Option(PKG_ROOT / "schemas", "--output"),
                   allow_breaking: bool = typer.Option(False, help="Only with a decision record"),
                   dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    from .schemas.export import build_all, export

    if dry_run:
        _receipt({"would_write": [str(output / f"{k}.schema.json") for k in build_all()]})
        return
    _receipt({"written": export(output, allow_breaking=allow_breaking)})


@sources_app.command("acquire")
def sources_acquire(root: Optional[str] = typer.Option(None, "--root"),
                    only: Optional[list[str]] = typer.Option(None, "--only", help="source ids"),
                    dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Copy/download, verify publisher + prior checksums (mismatch = hard stop), lock read-only."""
    from .data.sources import acquire, load_plan

    r = resolve_root(root)
    if dry_run:
        _receipt({k: [e["name"] for e in v] for k, v in load_plan().items() if not only or k in only})
        return
    res = acquire(r, only=only)
    _receipt({k: {"sha256": v.get("sha256"), "checks": v.get("checks")} for k, v in res.items()})


@sources_app.command("lock")
def sources_lock(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """Merge acquisition receipts into locks/sources.lock.json."""
    from .data.sources import write_lock

    lock = write_lock(resolve_root(root), PKG_ROOT.parent.parent / "locks" / "sources.lock.json")
    _receipt({"entries": len(lock["entries"])})


@sources_app.command("inspect")
def sources_inspect(root: Optional[str] = typer.Option(None, "--root")) -> None:
    """h5py schema inspection of every acquired h5ad (X/raw/layers/obs/var, sampled integrality)."""
    from .data.inspect import inspect_all

    r = resolve_root(root)
    _receipt(inspect_all(r, r / "raw" / "_inspect"))


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
