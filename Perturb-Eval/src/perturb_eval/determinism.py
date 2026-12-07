"""Bitwise-reproducible numerics for data construction (G3 "byte-identical bootstrap re-run"; DR-017 + amendments).

History (2026-12-07): the same label job on two ORCD nodes produced different interval bounds (|Δeps_prog| ~ 4e-9)
and different label hashes, so the programs D03/D05 builds hard-stopped. There were two sources.

1. BLAS. Bootstrap arm means (``w @ z``) and program projections were float32 SGEMMs. A DYNAMIC_ARCH OpenBLAS
   picks its kernels and blocking per CPU, and the first fix tried to pin the kernel with OPENBLAS_CORETYPE=Haswell.
   That failed in two ways:
   * The bits still split by CPU family (Zen3 and Sapphire Rapids vs Zen4 and Zen5).
   * DGEMM segfaulted on a Zen5 node (EPYC 9135; 30x700x300 float64).

   A forced core type is therefore FORBIDDEN. Data construction is instead BLAS-invariant by construction
   (amendment 2):
   * Bootstrap sums are exact on a 2^-S fixed-point grid in float64 (``data.effects.exact_weighted_sums``), so any
     kernel, blocking or FMA order returns the same bits.
   * Program activities are BLAS-free fixed-order reductions (``data.programs.project``).

   A static test forbids any other matrix product under ``data/``. One BLAS thread is still required, so that
   baseline fits (which do use BLAS) are reproducible on a given CPU family.

2. numpy's own SIMD dispatch (amendment 1). numpy 2.x runs float32/64 transcendental ufuncs (log1p among them)
   through X86_V4/AVX-512 kernels where the CPU has them and through X86_V3 (AVX2) elsewhere. The two differ in the
   last ulp (measured: float32 log1p of 2M values hashes differently). log1p is in every log1p-tp10k value, so:
   * ``NPY_DISABLE_CPU_FEATURES`` removes the X86_V4 and AVX-512 targets.
   * The guard checks every ufunc's *current* target through ``numpy.lib.introspect.opt_func_info``.

Verified on Zen3, Zen4, Zen5 and Sapphire Rapids nodes: identical log1p, means, SDs, quantiles, control assets
and exact bootstrap sums (``derived/repro/dispatch_check``).
"""

from __future__ import annotations

import os
from typing import Any

REQUIRED_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}
FORBIDDEN_ENV = ("OPENBLAS_CORETYPE",)  # forcing a core type mis-sizes OpenBLAS blocking: DGEMM segfault on Zen5
FORBIDDEN_DISPATCH = ("X86_V4", "AVX512")


class NondeterministicNumerics(RuntimeError):
    pass


def blas_state() -> dict[str, Any]:
    import numpy  # noqa: F401  (loads OpenBLAS so its kernel and threads are visible)
    from threadpoolctl import threadpool_info

    libs = [{k: i.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
            for i in threadpool_info() if i.get("user_api") == "blas"]
    return {"env": {k: os.environ.get(k) for k in (*REQUIRED_ENV, *FORBIDDEN_ENV)}, "blas": libs,
            "numpy_dispatch": numpy_dispatch()}


def numpy_dispatch() -> dict[str, Any]:
    """Distinct SIMD targets numpy's ufuncs currently use, and the ufunc loops on a forbidden (V4/AVX-512) target."""
    import numpy as np
    from numpy.lib import introspect

    cur = {(f, sig): d.get("current") for f, v in introspect.opt_func_info().items() for sig, d in v.items()}
    bad = sorted(f"{f}[{sig}]={t}" for (f, sig), t in cur.items()
                 if t and any(x in t for x in FORBIDDEN_DISPATCH))
    return {"numpy": np.__version__, "targets": sorted({t for t in cur.values() if t}), "forbidden_in_use": bad[:20],
            "n_forbidden": len(bad)}


def require() -> dict[str, Any]:
    st = blas_state()
    bad_env = {k: v for k, v in st["env"].items() if (v != REQUIRED_ENV[k] if k in REQUIRED_ENV else v is not None)}
    bad_lib = [b for b in st["blas"] if b["internal_api"] != "openblas" or int(b["num_threads"] or 0) != 1]
    if bad_env or bad_lib or not st["blas"] or st["numpy_dispatch"]["n_forbidden"]:
        raise NondeterministicNumerics(
            f"data construction needs {REQUIRED_ENV} and no {FORBIDDEN_ENV} (got env {st['env']}, blas "
            f"{st['blas']}, numpy dispatch {st['numpy_dispatch']}); set them before Python starts (slurm/*.sbatch do)")
    return st
