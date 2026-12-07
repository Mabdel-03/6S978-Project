"""Purpose-scoped data access (spec §20.1) — fails closed.

Every read of benchmark data goes through ``DataAccess.open(path, purpose)``. Policies:
* missing/unknown purpose -> PermissionError;
* ``construct_public`` may never touch ``private/`` trees or held-out outcome stores;
* ``fit_train`` may read only objects whose split partition is train (checked by the caller's
  manifest through ``assert_train_only``);
* fields flagged ``all_lineage_derived`` (author var statistics, ``core_*`` obs columns computed over
  every lineage including test) are forbidden for every purpose except ``aggregate`` reporting.

``forbid_private_reads()`` installs a ``sys.addaudithook`` guard used by T-L05 subprocesses: any
``open`` under a private directory raises, so a public builder cannot peek even by accident.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

from .schemas.enums import Purpose

ALL_LINEAGE_DERIVED_OBS_PREFIXES = ("core_",)
ALL_LINEAGE_DERIVED_OBS_COLUMNS = frozenset({"z_gemgroup_UMI"})  # standardized over all cells of a gem group
ALL_LINEAGE_DERIVED_VAR_COLUMNS = frozenset({"mean", "std", "cv", "fano", "in_matrix", "highly_variable"})

PRIVATE_MARKERS = ("/private/", "/derived/outcomes/", "/derived/gold/", "/derived/labels/", "/derived/repro/",
                   "/derived/baselines/")


def _purpose(p: Purpose | str | None) -> Purpose:
    if p is None:
        raise PermissionError("data access requires an explicit purpose")
    try:
        return p if isinstance(p, Purpose) else Purpose(p)
    except ValueError:
        raise PermissionError(f"unknown data-access purpose {p!r}") from None


# Private objects that hold TRAIN labels only (the profile-model calibration set, plan B5). ``fit_train`` may read
# them; the caller must still ``assert_train_only`` over the rows it uses.
TRAIN_ONLY_PRIVATE_MARKERS = ("/derived/tasks/v0.1.0-calib/",)


def check_path(path: str | Path, purpose: Purpose | str | None) -> Path:
    pur = _purpose(purpose)
    s = str(Path(path).resolve())
    is_private = any(m in s + "/" for m in PRIVATE_MARKERS)
    if is_private and pur is Purpose.fit_train and any(m in s for m in TRAIN_ONLY_PRIVATE_MARKERS):
        return Path(s)
    if is_private and pur in (Purpose.construct_public, Purpose.predict, Purpose.fit_train):
        raise PermissionError(f"purpose {pur.value} may not read private object {s}")
    return Path(s)


def check_fields(fields: Iterable[str], purpose: Purpose | str | None, kind: str) -> None:
    pur = _purpose(purpose)
    if pur is Purpose.aggregate:
        return
    bad = []
    for f in fields:
        if kind == "obs" and (f.startswith(ALL_LINEAGE_DERIVED_OBS_PREFIXES) or f in ALL_LINEAGE_DERIVED_OBS_COLUMNS):
            bad.append(f)
        if kind == "var" and f in ALL_LINEAGE_DERIVED_VAR_COLUMNS:
            bad.append(f)
    if bad:
        raise PermissionError(f"fields {bad} are all_lineage_derived and forbidden for {pur.value}")


def assert_train_only(partitions: Iterable[str], what: str) -> None:
    parts = set(partitions)
    if parts - {"train"}:
        raise PermissionError(f"{what} fit population includes non-train partitions {sorted(parts - {'train'})}")


def forbid_private_reads(private_roots: Iterable[str | Path]) -> None:
    roots = tuple(str(Path(r).resolve()) for r in private_roots)

    def hook(event: str, args: tuple) -> None:
        if event == "open" and args:
            target = args[0]
            if isinstance(target, (str, bytes, Path)):
                t = target.decode() if isinstance(target, bytes) else str(target)
                try:
                    rt = str(Path(t).resolve())
                except OSError:
                    rt = t
                if rt.startswith(roots):
                    raise PermissionError(f"public construction attempted to open private path {rt}")

    sys.addaudithook(hook)
