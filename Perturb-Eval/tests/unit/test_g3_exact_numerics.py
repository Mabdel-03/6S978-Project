"""DR-017 amendment 2: data construction is BLAS-invariant.

Bootstrap arm means are exact (fixed-point grid in float64, so any summation order or kernel gives the same bits) and
program activities are BLAS-free reductions in a fixed order. Measured on ORCD even with OPENBLAS_CORETYPE=Haswell
forced: float32 sgemm gave different bits on Zen3/Sapphire Rapids vs Zen4/Zen5 nodes (and the forced core type made
DGEMM segfault on Zen5, so it is now forbidden).
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

import perturb_eval
from perturb_eval.data.effects import (GRID_MAX_BITS, ControlDraws, LabelPolicy, bootstrap_means, exact_weighted_sums,
                                       grid_bits, panel_intervals, philox)
from perturb_eval.data.programs import program_matrix, project, standardizer


def _z(n: int, g: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.poisson(rng.gamma(0.4, 2.0, (1, g)), (n, g)).astype(np.float64)
    lib = x.sum(1, keepdims=True) + 2000.0
    return np.log1p(1e4 * x / lib).astype(np.float32)


def _w(n: int, draws: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float32)


def test_exact_weighted_sums_equal_integer_reference():
    z, w = _z(300, 64), _w(300, 40, 1)
    s = grid_bits(z, float(w.sum(1).max()))
    zi = np.rint(np.ldexp(z.astype(np.float64), s)).astype(np.int64)
    ref = w.astype(np.int64) @ zi  # integer matmul: numpy's own loop, exact
    assert np.abs(ref).max() < 2**52
    assert np.array_equal(np.ldexp(exact_weighted_sums(w, z), s), ref.astype(np.float64))


def test_exact_weighted_sums_bits_do_not_depend_on_order_or_blocking():
    z, w = _z(700, 300, 2), _w(700, 30, 3)
    perm = np.random.default_rng(4).permutation(700)
    a = exact_weighted_sums(w, z)
    assert a.tobytes() == exact_weighted_sums(w[:, perm], z[perm]).tobytes()
    assert a.tobytes() == exact_weighted_sums(w, z, gene_block=7).tobytes()
    assert a.tobytes() == exact_weighted_sums(w[::-1], z)[::-1].tobytes()


def test_signed_inputs_are_exact_too():
    p = np.random.default_rng(5).normal(0.0, 3.0, (400, 12))
    w = _w(400, 25, 6)
    s = grid_bits(p, float(w.sum(1).max()))
    pi = np.rint(np.ldexp(p, s)).astype(np.int64)
    got = exact_weighted_sums(w, p)
    assert np.array_equal(np.ldexp(got, s), (w.astype(np.int64) @ pi).astype(np.float64))
    perm = np.random.default_rng(7).permutation(400)
    assert got.tobytes() == exact_weighted_sums(w[:, perm], p[perm]).tobytes()


def test_grid_is_a_no_op_for_log1p_values_and_rejects_bad_weights():
    z = _z(500, 100, 8)
    assert grid_bits(z, 500.0) == GRID_MAX_BITS
    q = np.ldexp(np.rint(np.ldexp(z.astype(np.float64), GRID_MAX_BITS)), -GRID_MAX_BITS)
    m = z >= 2.0**-7
    assert np.array_equal(q[m], z[m].astype(np.float64))
    assert np.abs(q - z.astype(np.float64)).max() <= 2.0**-(GRID_MAX_BITS + 1)
    with pytest.raises(ValueError):
        exact_weighted_sums(np.array([[0.5, 1.0]]), z[:2])
    with pytest.raises(ValueError):
        exact_weighted_sums(np.array([[-1.0, 1.0]]), z[:2])


def test_bootstrap_means_close_to_float_reference_and_reproducible():
    z = _z(250, 80, 9)
    a = bootstrap_means(z, philox(1, "s", "c", "arm"), 300)
    b = bootstrap_means(z, philox(1, "s", "c", "arm"), 300, chunk=17)
    assert a.tobytes() == b.tobytes()
    w = np.random.Generator(np.random.Philox(key=philox(1, "s", "c", "arm").bit_generator.state["state"]["key"]))
    ref = (w.multinomial(250, np.full(250, 1 / 250), size=300).astype(np.float64) @ z.astype(np.float64)) / 250
    assert np.allclose(a, ref, rtol=0, atol=1e-8)


def test_project_is_blas_free_mean_and_row_equivariant():
    z = _z(220, 40, 10)
    universe = [f"HGNC:{i}" for i in range(40)]
    progs = {"A": {"members": universe[:12]}, "B": {"members": universe[5:30]}, "C": {"members": universe[::3]}}
    names, W, counts, dropped = program_matrix(universe, progs, min_members=5)
    mu, sd = standardizer(z)
    p = project(z, mu, sd, W)
    zs = ((z - mu) / sd).astype(np.float64)
    ref = np.stack([zs[:, np.flatnonzero(W[:, j])].mean(1) for j in range(len(names))], axis=1)
    assert p.dtype == np.float64 and np.allclose(p, ref, rtol=0, atol=1e-12)
    perm = np.random.default_rng(11).permutation(220)
    assert project(z[perm], mu, sd, W).tobytes() == p[perm].tobytes()


def test_panel_intervals_reproducible_bitwise():
    z0, z1 = _z(600, 50, 12), _z(150, 50, 13)
    pol = LabelPolicy(bootstrap_draws=200)
    r = [panel_intervals(z1, ControlDraws.build(z0, pol, "S", "C"), list(range(50)), pol, "arm") for _ in range(2)]
    assert r[0].lower.tobytes() == r[1].lower.tobytes() and r[0].critical_value == r[1].critical_value


def _matmul_sites(path: Path) -> list[int]:
    lines, prev = [], None
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if tok.type == tokenize.OP and tok.string in ("@", "@="):
            decorator = prev is None or prev.type in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT,
                                                      tokenize.DEDENT)
            if not decorator:
                lines.append(tok.start[0])
        if tok.type not in (tokenize.COMMENT,):
            prev = tok
    return lines


def test_no_blas_products_in_data_construction():
    """Only the exact helper may multiply matrices in data/: everything else that feeds gold must be BLAS-free."""
    data = Path(perturb_eval.__file__).parent / "data"
    offenders = []
    for p in sorted(data.rglob("*.py")):
        src = p.read_text().splitlines()
        for ln in _matmul_sites(p):
            if not (p.name == "effects.py" and src[ln - 1].strip().startswith("out[:, g:g + gene_block] = w64 @ q")):
                offenders.append(f"{p.relative_to(data)}:{ln}: {src[ln - 1].strip()}")
        text = p.read_text()
        for pat in ("np.dot(", "np.matmul(", "np.einsum(", "np.tensordot(", "np.inner(", ".dot("):
            if pat in text:
                offenders.append(f"{p.relative_to(data)}: {pat}")
    assert not offenders, offenders
