"""Feature-alignment evidence beyond matching shapes (spec §5.5, T-D11).

1. **Author metadata**: the matrix's feature IDs equal the author's feature annotation (same IDs, same order),
   e.g. scPerturb v1.4 sci-Plex3 var vs GSM4150378 ``gene.annotations``.
2. **Biological sex check**: Y-linked genes must be expressed in male cell lines and essentially absent in
   female lines measured in the same matrix (A549 male vs MCF7/K562 female for sci-Plex3). A column-annotation
   shift (the known-bad header-handling class of error) destroys this contrast.
3. **Negative control**: the same statistic computed after shifting the feature annotation by one column must
   FAIL, proving the check is sensitive to exactly the error it guards against.
"""

from __future__ import annotations

from typing import Any

import numpy as np

Y_GENES = ["RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY", "UTY", "USP9Y", "ZFY", "NLGN4Y", "TXLNGY"]
CELL_LINE_SEX = {"A549": "M", "MCF7": "F", "K562": "F", "RPE1": "F", "HepG2": "M", "Jurkat": "M"}


def y_contrast(mean_by_line: dict[str, np.ndarray], ycols: list[int], min_ratio: float = 10.0) -> dict[str, Any]:
    """mean_by_line: cell line -> per-feature mean counts per cell. Male mean over Y columns must exceed every
    female line's by ``min_ratio`` (with a 1e-3 floor)."""
    males = [cl for cl in mean_by_line if CELL_LINE_SEX.get(cl) == "M"]
    females = [cl for cl in mean_by_line if CELL_LINE_SEX.get(cl) == "F"]
    if not ycols or not males or not females:
        return {"testable": False, "n_y_features": len(ycols), "males": males, "females": females}
    ys = {cl: float(np.mean(mean_by_line[cl][ycols])) for cl in mean_by_line}
    m = min(ys[cl] for cl in males)
    f = max(ys[cl] for cl in females)
    ratio = m / max(f, 1e-3)
    return {"testable": True, "n_y_features": len(ycols), "y_mean_by_line": ys, "male_over_female": ratio,
            "min_ratio": min_ratio, "passes": bool(ratio >= min_ratio)}


def y_columns(symbols: list[str]) -> list[int]:
    s = set(Y_GENES)
    return [j for j, g in enumerate(symbols) if g in s]


def sex_check(mean_by_line: dict[str, np.ndarray], symbols: list[str]) -> dict[str, Any]:
    """Observed annotation, then the shifted-by-one negative control (must fail if the observed one passes)."""
    obs = y_contrast(mean_by_line, y_columns(symbols))
    shifted = y_contrast(mean_by_line, [j + 1 for j in y_columns(symbols) if j + 1 < len(symbols)])
    return {"observed": obs, "shifted_by_one_negative_control": shifted,
            "passes": bool(obs.get("passes")) and not bool(shifted.get("passes"))}


def author_annotation_match(matrix_ids: list[str], author_ids: list[str]) -> dict[str, Any]:
    strip = lambda x: x.split(".")[0]  # noqa: E731  explicit Ensembl-version rule
    a, b = [strip(x) for x in matrix_ids], [strip(x) for x in author_ids]
    same_order = a == b
    sa, sb = set(a), set(b)
    return {"n_matrix": len(a), "n_author": len(b), "same_order": same_order, "same_set": sa == sb,
            "only_in_matrix": len(sa - sb), "only_in_author": len(sb - sa),
            "position_mismatches": int(sum(x != y for x, y in zip(a, b))) if len(a) == len(b) else None}


def column_means_by_group(indptr: np.ndarray, read_slice, group_codes: np.ndarray, n_groups: int, cols,
                          chunk_rows: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Mean raw count per cell of selected columns, per group of rows, streaming a CSR matrix in row chunks.
    ``read_slice(lo, hi)`` returns (indices, data) for nnz positions [lo, hi). Rows with group code < 0 are
    ignored. Returns (cols sorted, means[n_groups, len(cols)])."""
    cols = np.asarray(sorted(set(int(c) for c in cols)), dtype=np.int64)
    sums = np.zeros((n_groups, len(cols)), dtype=np.float64)
    counts = np.bincount(group_codes[group_codes >= 0], minlength=n_groups).astype(np.float64)
    n = len(indptr) - 1
    for a in range(0, n, chunk_rows):
        b = min(n, a + chunk_rows)
        lo, hi = int(indptr[a]), int(indptr[b])
        if hi == lo:
            continue
        idx, dat = read_slice(lo, hi)
        idx = np.asarray(idx, dtype=np.int64)
        rows = np.repeat(np.arange(a, b), np.diff(np.asarray(indptr[a:b + 1], dtype=np.int64)))
        p = np.minimum(np.searchsorted(cols, idx), len(cols) - 1)
        hit = cols[p] == idx
        g = group_codes[rows[hit]]
        ok = g >= 0
        np.add.at(sums, (g[ok], p[hit][ok]), np.asarray(dat, dtype=np.float64)[hit][ok])
    return cols, sums / np.maximum(counts, 1)[:, None]


def sex_check_matrix(indptr, read_slice, lines: np.ndarray, symbols: list[str],
                     chunk_rows: int = 20000) -> dict[str, Any]:
    """sex_check on a CSR matrix with per-row cell-line labels (None/NaN = unassigned)."""
    lab = np.array(["" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in lines])
    names = sorted(set(lab) - {""})
    code = {n: i for i, n in enumerate(names)}
    gc = np.array([code.get(x, -1) for x in lab], dtype=np.int64)
    yc = y_columns(symbols)
    need = set(yc) | {j + 1 for j in yc if j + 1 < len(symbols)}
    if not need:
        return {"testable": False, "reason": "no Y-linked symbols in the feature annotation", "passes": False}
    cols, means = column_means_by_group(indptr, read_slice, gc, len(names), need, chunk_rows)
    full = {}
    for i, n in enumerate(names):
        v = np.zeros(len(symbols))
        v[cols] = means[i]
        full[n] = v
    out = sex_check(full, symbols)
    out["cells_by_line"] = {n: int((gc == i).sum()) for i, n in enumerate(names)}
    out["y_symbols_found"] = sorted({symbols[j] for j in yc})
    return out
