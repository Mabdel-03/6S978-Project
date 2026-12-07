"""DR-017 guard: data construction runs with one BLAS thread, NO forced OpenBLAS core type, and numpy's X86_V3 dispatch.

Each case runs in a fresh interpreter because the environment must be set before numpy/OpenBLAS load.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from perturb_eval.determinism import FORBIDDEN_ENV, REQUIRED_ENV

PROBE = r"""
import hashlib, json, numpy as np
from perturb_eval.determinism import NondeterministicNumerics, require
try:
    st = require(); ok = True
except NondeterministicNumerics:
    ok = False
    from perturb_eval.determinism import numpy_dispatch; st = {"numpy_dispatch": numpy_dispatch()}
x = np.random.default_rng(0).gamma(0.5, 3.0, 200_000).astype(np.float32)
print(json.dumps({"ok": ok, "targets": st["numpy_dispatch"]["targets"],
                  "log1p": hashlib.sha256(np.log1p(x).tobytes()).hexdigest()}))
"""


def _run(env_over: dict[str, str | None]) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in REQUIRED_ENV and k not in FORBIDDEN_ENV}
    env.update({k: v for k, v in env_over.items() if v is not None})
    out = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_guard_accepts_pinned_environment_and_dispatch():
    r = _run(dict(REQUIRED_ENV))
    assert r["ok"] and not any("X86_V4" in t or "AVX512" in t for t in r["targets"])


def test_guard_refuses_each_missing_pin():
    for k in REQUIRED_ENV:
        assert not _run({**REQUIRED_ENV, k: None})["ok"], k


def test_guard_refuses_a_forced_openblas_core_type():
    # a forced core type mis-sizes OpenBLAS blocking (DGEMM segfault on Zen5, CPU-family-dependent SGEMM bits)
    assert not _run({**REQUIRED_ENV, "OPENBLAS_CORETYPE": "Haswell"})["ok"]


def test_pinned_log1p_matches_unpinned_only_without_avx512():
    pinned, free = _run(dict(REQUIRED_ENV)), _run({})
    if any("X86_V4" in t or "AVX512" in t for t in free["targets"]):
        # on an AVX-512 machine the default dispatch is a different kernel; pinned bits must not depend on it
        assert pinned["log1p"] != free["log1p"] or pinned["targets"] != free["targets"]
    else:
        assert pinned["log1p"] == free["log1p"]
