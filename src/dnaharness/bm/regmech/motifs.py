"""Deterministic PWM motif scanner and pinned motif databases for RegMech (spec 14.1).

Two pinned databases (configs/regmech/motifs.yaml; sha256 verified on EVERY load, mismatch raises):
  jaspar2024  JASPAR 2024 CORE vertebrates non-redundant (CC BY 4.0): solver-facing sequence facts and
              baseline features.
  hocomoco11  HOCOMOCO v11 core HUMAN mono (WTFPL, "treat as CC-BY") plus its pinned annotation table:
              PRIVATE verification that the source's intended motif sites were disrupted. HOCOMOCO v11 ids are
              UniProt entry names (P53_HUMAN.H11MO.0.A is TP53), so load_db sets Motif.name to the HGNC symbol
              from the annotation ("Transcription factor" column).

Pinned scanner definition (SCANNER_ID = "regmech_pwm_v1"; SCANNER_DEFINITION is the machine-readable copy):
  * matrices are (L, 4) probabilities, columns A,C,G,T;
  * log2 odds W = log2(p' / b), p' = (p + 0.001) / (1 + 4 * 0.001), background b = (0.25, 0.25, 0.25, 0.25);
  * every entry of W is rounded to a 0.001 grid (integer units, round half to even). A window score is the
    exact integer sum of rounded entries, reported as a float in bits (K / 1000). Integer arithmetic gives
    exact ties, so the tie rule and hit calls do not depend on float summation order;
  * the threshold for p-value p is the smallest attainable window score s with P(S >= s) <= p, where S is
    the score of an iid-background window. It is computed exactly by dynamic programming over the rounded
    column scores. If even the maximum score has P(S = max) > p, the threshold is max + 0.001, which no
    window can reach (L <= 6 motifs at p = 1e-4 under a uniform background);
  * a hit is score >= threshold. Both strands are scanned and every window is reported (no overlap
    suppression);
  * coordinates are 0-based, half-open, on the FORWARD strand. A '-' hit at [s, e) means
    reverse_complement(seq[s:e]) scores `score` under W (equivalently, seq[s:e] scores under W[::-1, ::-1]);
  * best-hit ties: highest score, then smallest start, then '+' before '-';
  * sequences are case-insensitive ACGT. Any other character raises ValueError.
A scanner hit is computational evidence of a motif-like sequence, not experimental TF binding (spec 14.1).

Import-light: stdlib + numpy at import time. pandas, yaml and dnaharness.config are imported lazily.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

ALPHABET = "ACGT"
UNIFORM = (0.25, 0.25, 0.25, 0.25)
DEFAULT_PSEUDO = 0.001
DEFAULT_RESOLUTION = 0.001
SCANNER_ID = "regmech_pwm_v1"
DB_NAMES = ("jaspar2024", "hocomoco11")
DbName = Literal["jaspar2024", "hocomoco11"]
USER_AGENT = "dnaharness-regmech/0.1 (research data fetch)"

# Relative tolerance on p-value comparisons (P(S >= s) <= p * (1 + _P_RTOL)), so float summation order in the
# DP can never flip a call that is exact in rational arithmetic.
_P_RTOL = 1e-9
# Grid-unit slack when converting a float threshold to integer score units (8.123 / 0.001 = 8122.9999...).
_GRID_EPS = 1e-6
_ROW_SUM_TOL = 0.02          # parsed rows must sum to 1 within this (then renormalised exactly)
_DP_MAX_BINS = 50_000_000    # guard against absurd resolution / pseudo-count choices

SCANNER_DEFINITION = {
    "scanner_id": SCANNER_ID,
    "matrix_columns": ALPHABET,
    "log_base": 2,
    "score": "W = log2(p'/b), p' = (p + pseudo) / (1 + 4 * pseudo); window score = sum of rounded W entries",
    "pseudo": DEFAULT_PSEUDO,
    "background": list(UNIFORM),
    "resolution": DEFAULT_RESOLUTION,
    "rounding": "W rounded to the resolution grid (round half to even); integer window sums",
    "threshold": "smallest attainable score s with P(S >= s) <= p, iid background, exact DP on rounded W; "
                 "max + resolution when P(S = max) > p",
    "hit_rule": "score >= threshold",
    "strands": "both; '-' hit = reverse complement of seq[start:end]",
    "coordinates": "0-based half-open, forward strand",
    "overlaps": "all windows reported, no suppression",
    "tie_rule": "best hit: max score, then smallest start, then '+' before '-'",
    "alphabet": "ACGT, case-insensitive; any other character raises ValueError",
}

_LUT = np.full(256, -1, dtype=np.int8)
for _i, _c in enumerate(ALPHABET):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")


class MotifDBIntegrityError(RuntimeError):
    """Pinned motif-database bytes or contents differ from configs/regmech/motifs.yaml. STOP: re-pin
    deliberately (new sha256 + revision), never silently."""


# ----------------------------------------------------------------------------------------------- data types

@dataclass(frozen=True)
class Motif:
    """A position probability matrix. `probs` is (L, 4) float64 with columns A,C,G,T, every row summing to 1.
    It is stored as a read-only copy. Rows within _ROW_SUM_TOL of 1 are renormalised; anything else raises."""
    motif_id: str
    name: str
    source: str
    revision: str
    probs: np.ndarray

    def __post_init__(self) -> None:
        p = np.array(self.probs, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 4 or p.shape[0] < 1:
            raise ValueError(f"motif {self.motif_id!r}: probs must be (L, 4) with L >= 1, got {p.shape}")
        if not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError(f"motif {self.motif_id!r}: probs must be finite and non-negative")
        s = p.sum(axis=1)
        bad = np.flatnonzero(np.abs(s - 1.0) > _ROW_SUM_TOL)
        if bad.size:
            raise ValueError(f"motif {self.motif_id!r}: row {int(bad[0])} sums to {s[bad[0]]:.6g}, not 1")
        p = p / s[:, None]
        p.setflags(write=False)
        object.__setattr__(self, "probs", p)

    @property
    def length(self) -> int:
        return int(self.probs.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Motif):
            return NotImplemented
        return ((self.motif_id, self.name, self.source, self.revision)
                == (other.motif_id, other.name, other.source, other.revision)
                and np.array_equal(self.probs, other.probs))

    def __hash__(self) -> int:
        return hash((self.motif_id, self.name, self.source, self.revision, self.probs.tobytes()))

    def __repr__(self) -> str:
        return (f"Motif(motif_id={self.motif_id!r}, name={self.name!r}, source={self.source!r}, "
                f"revision={self.revision!r}, L={self.length})")


@dataclass(frozen=True)
class Hit:
    """A scanner hit. [start, end) is 0-based and half-open on the FORWARD strand of the scanned sequence.
    For strand '-', the reverse complement of seq[start:end] is what scores `score`."""
    start: int
    end: int
    strand: str  # '+' / '-'
    score: float


# ----------------------------------------------------------------------------------------------- MEME parser

def _read_text(path_or_text: Union[str, Path, bytes]) -> str:
    if isinstance(path_or_text, Path):
        return path_or_text.read_text()
    if isinstance(path_or_text, (bytes, bytearray)):
        return bytes(path_or_text).decode("utf-8")
    s = str(path_or_text)
    if "\n" in s or s.lstrip().startswith(("MEME version", "MOTIF")):
        return s
    return Path(s).read_text()


def _check_alphabet(line: str, lines: List[str], i: int) -> int:
    rest = line[len("ALPHABET"):].lstrip("= \t").strip()
    if rest.upper() == "ACGT":
        return i
    if "DNA" in rest.upper():  # MEME 5 custom-alphabet block: ALPHABET "DNA" DNA-LIKE ... END ALPHABET
        while i < len(lines) and not lines[i].strip().upper().startswith("END ALPHABET"):
            i += 1
        return i + 1
    raise ValueError(f"MEME: unsupported alphabet {rest!r} (need ACGT)")


_KV_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*(\S+)")


def _read_rows(lines: List[str], i: int, w: Optional[int], alength: int) -> Tuple[List[List[float]], int]:
    rows: List[List[float]] = []
    n = len(lines)
    while i < n and (w is None or len(rows) < w):
        s = lines[i].strip()
        if not s:
            if w is None and rows:
                break
            i += 1
            continue
        try:
            vals = [float(t) for t in s.split()]
        except ValueError:
            if w is None and rows:
                break
            raise ValueError(f"MEME line {i + 1}: expected {alength} numbers, got {s!r}") from None
        if len(vals) != alength:
            raise ValueError(f"MEME line {i + 1}: expected {alength} values, got {len(vals)}")
        rows.append(vals)
        i += 1
    if w is not None and len(rows) != w:
        raise ValueError(f"MEME: matrix truncated ({len(rows)} of {w} rows) before line {i + 1}")
    if not rows:
        raise ValueError(f"MEME: empty matrix before line {i + 1}")
    return rows, i


def load_meme(path_or_text: Union[str, Path, bytes], source: str, revision: str) -> List[Motif]:
    """Parse MEME minimal motif format (JASPAR and HOCOMOCO bundles included) into Motifs, in file order.

    `path_or_text` is a Path, raw bytes, MEME text, or a path string (a str without a newline that doesn't
    start with "MEME version" or "MOTIF"). `name` is the MOTIF line's alternate name, or the id when there
    is none. Only "letter-probability matrix" blocks are used; "log-odds matrix" blocks are skipped. Raises
    ValueError on a non-ACGT alphabet, duplicate ids, a motif without a probability matrix, malformed or
    truncated rows, rows not summing to 1, or no motifs at all."""
    lines = _read_text(path_or_text).splitlines()
    out: List[Motif] = []
    seen: set = set()
    cur: Optional[Tuple[str, str, int]] = None  # (motif_id, name, line number)
    have_matrix = False
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        i += 1
        if not s or s.startswith("#"):
            continue
        if s.startswith("ALPHABET"):
            i = _check_alphabet(s, lines, i)
            continue
        if s.startswith("MOTIF"):
            if cur is not None and not have_matrix:
                raise ValueError(f"MEME: motif {cur[0]!r} (line {cur[2]}) has no letter-probability matrix")
            parts = s.split(None, 2)
            if len(parts) < 2 or parts[0] != "MOTIF":
                raise ValueError(f"MEME line {i}: malformed MOTIF line {s!r}")
            mid = parts[1]
            name = parts[2].strip() if len(parts) > 2 and parts[2].strip() else mid
            if mid in seen:
                raise ValueError(f"MEME: duplicate motif id {mid!r} (line {i})")
            seen.add(mid)
            cur, have_matrix = (mid, name, i), False
            continue
        low = s.lower()
        if low.startswith("letter-probability matrix") or low.startswith("log-odds matrix"):
            kv = {k.lower(): v for k, v in _KV_RE.findall(s.split(":", 1)[1] if ":" in s else "")}
            alength = int(float(kv.get("alength", 4)))
            if alength != 4:
                raise ValueError(f"MEME line {i}: alength={alength}, need 4 (ACGT)")
            w = int(float(kv["w"])) if "w" in kv else None
            rows, i = _read_rows(lines, i, w, alength)
            if low.startswith("letter-probability"):
                if cur is None:
                    raise ValueError(f"MEME line {i}: probability matrix before any MOTIF line")
                if have_matrix:
                    raise ValueError(f"MEME: motif {cur[0]!r} has two probability matrices")
                out.append(Motif(cur[0], cur[1], source, revision, np.asarray(rows, dtype=np.float64)))
                have_matrix = True
        # Anything else (MEME version, strands, background block, URL, nsites lines, ...) is ignored.
    if cur is not None and not have_matrix:
        raise ValueError(f"MEME: motif {cur[0]!r} (line {cur[2]}) has no letter-probability matrix")
    if not out:
        raise ValueError("MEME: no motifs found")
    return out


# ----------------------------------------------------------------------------------------------- pinned databases

def motifs_cfg_path() -> Path:
    from dnaharness import config
    return config.CONFIG_DIR / "regmech" / "motifs.yaml"


def load_motifs_cfg(path: Optional[Path] = None) -> dict:
    import yaml
    return yaml.safe_load(Path(path or motifs_cfg_path()).read_text())


def motif_dir() -> Path:
    """<paths.root>/bm/regmech/motifs (paths.root honours DNAH_ROOT)."""
    from dnaharness import config
    return Path(config.path("root")) / "bm" / "regmech" / "motifs"


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ensure_file(url: str, sha256: str, dest: Path, download: bool = True) -> Path:
    """Download `url` to `dest` only if absent (to <dest>.part, verified, then renamed). Verify the sha256 of
    `dest` on every call and raise MotifDBIntegrityError on a mismatch."""
    dest = Path(dest)
    if not dest.exists():
        if not download:
            raise FileNotFoundError(f"{dest} missing (download disabled)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        got = sha256_file(tmp)
        if got != sha256:
            raise MotifDBIntegrityError(f"download {url}: sha256 {got} != pinned {sha256} (bytes left at {tmp})")
        os.replace(tmp, dest)
    got = sha256_file(dest)
    if got != sha256:
        raise MotifDBIntegrityError(f"{dest}: sha256 {got} != pinned {sha256}")
    return dest


def _read_annotation_symbols(path: Path, id_column: str, symbol_column: str) -> Dict[str, str]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or id_column not in rows[0] or symbol_column not in rows[0]:
        raise MotifDBIntegrityError(f"{path}: missing columns {id_column!r} / {symbol_column!r}")
    out = {r[id_column].strip(): r[symbol_column].strip() for r in rows}
    if len(out) != len(rows):
        raise MotifDBIntegrityError(f"{path}: duplicate {id_column!r} values")
    return out


def load_db(name: DbName, *, cache_dir: Optional[Path] = None, download: bool = True,
            cfg: Optional[dict] = None) -> List[Motif]:
    """Load a pinned motif database ("jaspar2024" | "hocomoco11") from <motif_dir()>/<filename>. Downloads it
    only if absent and verifies the sha256 on every load, plus the motif count. For hocomoco11, the pinned
    annotation TSV (also sha256-verified) supplies Motif.name = HGNC gene symbol."""
    cfg = cfg if cfg is not None else load_motifs_cfg()
    dbs = cfg["databases"]
    if name not in dbs:
        raise KeyError(f"unknown motif database {name!r}; pinned: {sorted(dbs)}")
    d = dbs[name]
    root = Path(cache_dir) if cache_dir is not None else motif_dir()
    p = ensure_file(d["url"], d["sha256"], root / d["filename"], download=download)
    fmt = d.get("format", "meme")
    if fmt != "meme":
        raise ValueError(f"{name}: unsupported format {fmt!r}")
    motifs = load_meme(p, source=name, revision=str(d["revision"]))
    if len(motifs) != int(d["n_motifs"]):
        raise MotifDBIntegrityError(f"{name}: parsed {len(motifs)} motifs, pinned n_motifs={d['n_motifs']}")
    ann = d.get("annotation")
    if ann:
        ap = ensure_file(ann["url"], ann["sha256"], root / ann["filename"], download=download)
        symbols = _read_annotation_symbols(ap, ann.get("id_column", "Model"),
                                           ann.get("symbol_column", "Transcription factor"))
        missing = [m.motif_id for m in motifs if not symbols.get(m.motif_id)]
        if missing:
            raise MotifDBIntegrityError(f"{name}: {len(missing)} motifs lack an annotation symbol, e.g. {missing[:3]}")
        motifs = [replace(m, name=symbols[m.motif_id]) for m in motifs]
    return motifs


def db_record(name: DbName, cfg: Optional[dict] = None) -> dict:
    """The pinned config record of a database (url, filename, sha256, revision, n_motifs, license, ...)."""
    cfg = cfg if cfg is not None else load_motifs_cfg()
    return dict(cfg["databases"][name])


# ----------------------------------------------------------------------------------------------- scoring core

def encode(seq: str) -> np.ndarray:
    """ACGT string (case-insensitive) -> int8 codes 0..3. Raises ValueError on any other character."""
    if not isinstance(seq, str):
        raise TypeError(f"sequence must be str, got {type(seq).__name__}")
    try:
        raw = seq.encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("sequence contains non-ASCII characters (only ACGT allowed)") from None
    codes = _LUT[np.frombuffer(raw, dtype=np.uint8)]
    bad = np.flatnonzero(codes < 0)
    if bad.size:
        j = int(bad[0])
        raise ValueError(f"non-ACGT base {seq[j]!r} at position {j} ({bad.size} invalid characters)")
    return codes


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _background(background: Sequence[float]) -> np.ndarray:
    b = np.asarray(background, dtype=np.float64)
    if b.shape != (4,) or not np.all(np.isfinite(b)) or np.any(b <= 0) or abs(b.sum() - 1.0) > 1e-6:
        raise ValueError(f"background must be 4 positive frequencies (A,C,G,T) summing to 1, got {background!r}")
    return b / b.sum()


def log_odds(motif: Union[Motif, np.ndarray], background: Sequence[float] = UNIFORM,
             pseudo: float = DEFAULT_PSEUDO) -> np.ndarray:
    """Log2-odds PWM (L, 4), columns A,C,G,T. This is part of the pinned scanner definition (regmech_pwm_v1):

        p' = (p + pseudo) / (1 + 4 * pseudo)          (pseudo-probability, NOT a pseudo-count; rows stay summing to 1)
        W[i, j] = log2(p'[i, j] / background[j])     (bits)

    The defaults are uniform background and pseudo = 0.001. A window's score is sum_i W[i, base_i]. Scanning
    functions round W to `resolution` (0.001) before summing (see score_distribution_threshold). `motif` is a
    Motif or a raw (L, 4) probability array."""
    p = motif.probs if isinstance(motif, Motif) else np.asarray(motif, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 4 or p.shape[0] < 1:
        raise ValueError(f"probabilities must be (L, 4), got {p.shape}")
    if pseudo < 0:
        raise ValueError("pseudo must be >= 0")
    b = _background(background)
    with np.errstate(divide="ignore"):
        w = np.log2(((p + pseudo) / (1.0 + 4.0 * pseudo)) / b[None, :])
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite log-odds (zero probability with pseudo=0?)")
    return w


def _as_pwm(pwm: Union[Motif, np.ndarray]) -> np.ndarray:
    return log_odds(pwm) if isinstance(pwm, Motif) else np.asarray(pwm, dtype=np.float64)


def _quantize(pwm: np.ndarray, resolution: float) -> np.ndarray:
    w = np.asarray(pwm, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 4 or w.shape[0] < 1:
        raise ValueError(f"pwm must be (L, 4), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("pwm has non-finite entries")
    if not (resolution > 0 and math.isfinite(resolution)):
        raise ValueError("resolution must be a positive finite number")
    q = np.rint(w / resolution)
    span = float(np.abs(q).max(axis=1).sum())
    return q.astype(np.int32 if span < 2 ** 31 - 1 else np.int64)


def _to_score(k, resolution: float):
    """Integer grid units -> score. K / 1000 (not K * 0.001), so 8123 -> 8.123 exactly as printed."""
    inv = round(1.0 / resolution)
    if inv >= 1 and abs(inv * resolution - 1.0) < 1e-12:
        return k / inv
    return k * resolution


def _threshold_units(threshold: float, resolution: float):
    t = float(threshold)
    if math.isnan(t):
        raise ValueError("threshold is NaN")
    if math.isinf(t):
        return t
    return math.ceil(t / resolution - _GRID_EPS)


def _null_pmf(wq: np.ndarray, bg: np.ndarray) -> Tuple[np.ndarray, int]:
    """pmf[k] = P(K = k + offset) for the integer score K of one iid-background window (exact DP)."""
    mins = wq.min(axis=1).astype(np.int64)
    sh = wq.astype(np.int64) - mins[:, None]
    widths = sh.max(axis=1)
    if int(widths.sum()) + 1 > _DP_MAX_BINS:
        raise ValueError("score range too large for the exact DP; use a coarser resolution")
    pmf = np.ones(1, dtype=np.float64)
    for i in range(wq.shape[0]):
        new = np.zeros(pmf.size + int(widths[i]), dtype=np.float64)
        for j in range(4):
            o = int(sh[i, j])
            new[o:o + pmf.size] += bg[j] * pmf
        pmf = new
    return pmf, int(mins.sum())


def _threshold_k(wq: np.ndarray, bg: np.ndarray, pvalue: float) -> int:
    if not (0.0 < pvalue <= 1.0):
        raise ValueError(f"pvalue must be in (0, 1], got {pvalue}")
    pmf, off = _null_pmf(wq, bg)
    tail = np.cumsum(pmf[::-1])[::-1]
    ok = (tail <= pvalue * (1.0 + _P_RTOL)) & (pmf > 0)
    if not ok.any():
        return off + pmf.size  # one grid step above the maximum: unattainable, no window can hit
    return off + int(np.argmax(ok))


def score_distribution_threshold(pwm: Union[Motif, np.ndarray], pvalue: float,
                                 background: Sequence[float] = UNIFORM,
                                 resolution: float = DEFAULT_RESOLUTION) -> float:
    """Exact p-value threshold for a PWM.

    Each column score is rounded to the nearest multiple of `resolution` (round half to even). The null
    distribution of the window score S, for a window of iid `background` bases, is then computed exactly by
    dynamic programming over integer score units. Returns the smallest ATTAINABLE score s with
    P(S >= s) <= pvalue (compared with relative tolerance 1e-9). If no attainable score qualifies, because
    P(S = max) > pvalue, returns max + resolution, which no window can reach. Scores are in the same units as
    the pwm (bits for log_odds). This matches brute-force enumeration of the rounded matrix, and scan()
    scores windows with the same rounded matrix."""
    wq = _quantize(_as_pwm(pwm), resolution)
    return float(_to_score(_threshold_k(wq, _background(background), float(pvalue)), resolution))


def _window_scores(codes: np.ndarray, wq: np.ndarray) -> np.ndarray:
    """Integer scores of every full-length window: codes (..., n) -> (..., n - L + 1). Requires n >= L."""
    L = wq.shape[0]
    nw = codes.shape[-1] - L + 1
    s = np.take(wq[0], codes[..., 0:nw])
    for i in range(1, L):
        s += np.take(wq[i], codes[..., i:i + nw])
    return s


def _strand_scores(codes: np.ndarray, wq: np.ndarray, both_strands: bool):
    fwd = _window_scores(codes, wq)
    rev = _window_scores(codes, wq[::-1, ::-1]) if both_strands else None
    return fwd, rev


def _best_in_range(fwd: np.ndarray, rev: Optional[np.ndarray], lo: int, hi: int):
    """(K, start, strand) of the best window with start in [lo, hi), leftmost tie rule; None if empty."""
    if hi <= lo:
        return None
    fs = fwd[lo:hi]
    kf, pf = int(fs.max()), int(np.argmax(fs))  # argmax = first occurrence = leftmost
    if rev is not None:
        rs = rev[lo:hi]
        kr, pr = int(rs.max()), int(np.argmax(rs))
        if kr > kf or (kr == kf and pr < pf):
            return kr, lo + pr, "-"
    return kf, lo + pf, "+"


def scan(seq: str, pwm: Union[Motif, np.ndarray], threshold: float, both_strands: bool = True, *,
         resolution: float = DEFAULT_RESOLUTION) -> List[Hit]:
    """All windows with score >= threshold, sorted by (start, strand), '+' before '-'. Coordinates are 0-based
    half-open on the forward strand. A '-' hit means reverse_complement(seq[start:end]) scores `score`. The PWM
    is rounded to `resolution`, as in score_distribution_threshold. Raises ValueError on non-ACGT bases."""
    wq = _quantize(_as_pwm(pwm), resolution)
    codes = encode(seq)
    L = wq.shape[0]
    if codes.size < L:
        return []
    kthr = _threshold_units(threshold, resolution)
    fwd, rev = _strand_scores(codes, wq, both_strands)
    hits: List[Hit] = []
    for strand, s in (("+", fwd), ("-", rev)):
        if s is None:
            continue
        for t in np.flatnonzero(s >= kthr):
            hits.append(Hit(int(t), int(t) + L, strand, float(_to_score(int(s[t]), resolution))))
    hits.sort(key=lambda h: (h.start, h.strand))
    return hits


def best_hit(seq: str, pwm: Union[Motif, np.ndarray], both_strands: bool = True, *,
             resolution: float = DEFAULT_RESOLUTION) -> Optional[Hit]:
    """Highest-scoring window, whatever its score. Ties on score go to the smallest start, then '+' before
    '-'. Returns None when the sequence is shorter than the motif."""
    wq = _quantize(_as_pwm(pwm), resolution)
    codes = encode(seq)
    L = wq.shape[0]
    if codes.size < L:
        return None
    fwd, rev = _strand_scores(codes, wq, both_strands)
    k, start, strand = _best_in_range(fwd, rev, 0, fwd.size)
    return Hit(start, start + L, strand, float(_to_score(k, resolution)))


def relative_best_score(seq: str, pwm: Union[Motif, np.ndarray], *,
                        resolution: float = DEFAULT_RESOLUTION) -> float:
    """(best window score - min possible) / (max possible - min possible), both strands, on the rounded PWM.
    1.0 means the consensus is present. Returns 0.0 if len(seq) < motif length (no partial overlaps) or the
    motif is uninformative (max == min). Used to check that "neutral" synthetic patterns resemble no real
    motif (best < 0.6)."""
    wq = _quantize(_as_pwm(pwm), resolution)
    codes = encode(seq)
    if codes.size < wq.shape[0]:
        return 0.0
    lo, hi = int(wq.min(axis=1).sum()), int(wq.max(axis=1).sum())
    if hi == lo:
        return 0.0
    fwd, rev = _strand_scores(codes, wq, True)
    best = max(int(fwd.max()), int(rev.max()))
    return (best - lo) / (hi - lo)


# ----------------------------------------------------------------------------------------------- batch scanning

def _default_jobs() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux
        n = os.cpu_count() or 1
    return max(1, min(32, n))


_HIT_COLUMNS = ["seq_id", "motif_id", "name", "start", "end", "strand", "score", "threshold"]


def scan_many(seqs: Dict[str, str], motifs: Sequence[Motif], pvalue: float, *,
              background: Sequence[float] = UNIFORM, pseudo: float = DEFAULT_PSEUDO,
              resolution: float = DEFAULT_RESOLUTION, both_strands: bool = True,
              n_jobs: Optional[int] = None) -> "pd.DataFrame":
    """Scan every sequence with every motif at a per-motif p-value threshold. Returns a DataFrame with columns
    [seq_id, motif_id, name, start, end, strand, score, threshold], sorted by (seq_id, motif_id, start,
    strand). Results equal scan(seq, log_odds(m), score_distribution_threshold(...)) for every pair.

    Each motif is vectorised across all sequences of a given length: an (N, Lseq) code matrix, with
    L shifted gathers of the integer PWM, gives (N, Lseq - L + 1) window scores. This is the one-hot x PWM
    product without materialising the one-hot tensor. Motifs run in a thread pool (numpy releases the GIL)."""
    import pandas as pd

    if len({m.motif_id for m in motifs}) != len(motifs):
        raise ValueError("scan_many: duplicate motif ids")
    bg = _background(background)
    ids = list(seqs)
    groups: Dict[int, List[int]] = {}
    enc: List[np.ndarray] = []
    for k, sid in enumerate(ids):
        try:
            c = encode(seqs[sid])
        except (ValueError, TypeError) as e:
            raise ValueError(f"sequence {sid!r}: {e}") from None
        enc.append(c)
        groups.setdefault(int(c.size), []).append(k)
    blocks = [(np.asarray(idx, dtype=np.int64), np.stack([enc[k] for k in idx]))
              for n, idx in sorted(groups.items()) if n > 0]

    def one(mi: int):
        wq = _quantize(log_odds(motifs[mi], bg, pseudo), resolution)
        kthr = _threshold_k(wq, bg, float(pvalue))
        L = wq.shape[0]
        parts = []
        for seq_idx, C in blocks:
            if C.shape[1] < L:
                continue
            fwd, rev = _strand_scores(C, wq, both_strands)
            for code, s in ((0, fwd), (1, rev)):
                if s is None:
                    continue
                r, t = np.nonzero(s >= kthr)
                if r.size:
                    parts.append((seq_idx[r], t.astype(np.int64), np.full(r.size, code, np.int8),
                                  s[r, t].astype(np.int64)))
        return kthr, L, parts

    jobs = n_jobs or _default_jobs()
    if jobs > 1 and len(motifs) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(one, range(len(motifs))))
    else:
        results = [one(mi) for mi in range(len(motifs))]

    cols = {c: [] for c in ("seq", "motif", "start", "strand", "k")}
    for mi, (_, _, parts) in enumerate(results):
        for seq_i, t, code, k in parts:
            cols["seq"].append(seq_i)
            cols["motif"].append(np.full(seq_i.size, mi, np.int64))
            cols["start"].append(t)
            cols["strand"].append(code)
            cols["k"].append(k)
    if not cols["seq"]:
        return pd.DataFrame({"seq_id": pd.Series([], dtype=object), "motif_id": pd.Series([], dtype=object),
                             "name": pd.Series([], dtype=object), "start": pd.Series([], dtype=np.int64),
                             "end": pd.Series([], dtype=np.int64), "strand": pd.Series([], dtype=object),
                             "score": pd.Series([], dtype=np.float64),
                             "threshold": pd.Series([], dtype=np.float64)})[_HIT_COLUMNS]
    seq_i = np.concatenate(cols["seq"])
    mot_i = np.concatenate(cols["motif"])
    start = np.concatenate(cols["start"])
    strand = np.concatenate(cols["strand"])
    k = np.concatenate(cols["k"])
    lengths = np.array([r[1] for r in results], dtype=np.int64)
    thr = np.array([_to_score(r[0], resolution) for r in results], dtype=np.float64)
    df = pd.DataFrame({
        "seq_id": np.asarray(ids, dtype=object)[seq_i],
        "motif_id": np.asarray([m.motif_id for m in motifs], dtype=object)[mot_i],
        "name": np.asarray([m.name for m in motifs], dtype=object)[mot_i],
        "start": start,
        "end": start + lengths[mot_i],
        "strand": np.where(strand == 0, "+", "-").astype(object),
        "score": _to_score(k, resolution).astype(np.float64),
        "threshold": thr[mot_i],
    })
    return df.sort_values(["seq_id", "motif_id", "start", "strand"], kind="mergesort").reset_index(drop=True)


def motif_thresholds(motifs: Sequence[Motif], pvalue: float, *, background: Sequence[float] = UNIFORM,
                     pseudo: float = DEFAULT_PSEUDO, resolution: float = DEFAULT_RESOLUTION) -> "pd.DataFrame":
    """Per-motif table: motif_id, name, length, threshold (at pvalue), max_score, min_score."""
    import pandas as pd
    bg = _background(background)
    rows = []
    for m in motifs:
        wq = _quantize(log_odds(m, bg, pseudo), resolution)
        rows.append({"motif_id": m.motif_id, "name": m.name, "length": m.length,
                     "threshold": float(_to_score(_threshold_k(wq, bg, float(pvalue)), resolution)),
                     "max_score": float(_to_score(int(wq.max(axis=1).sum()), resolution)),
                     "min_score": float(_to_score(int(wq.min(axis=1).sum()), resolution))})
    return pd.DataFrame(rows, columns=["motif_id", "name", "length", "threshold", "max_score", "min_score"])


# ----------------------------------------------------------------------------------------------- source-motif verification

_HOCO_QUALITY = re.compile(r"\.H\d+MO\.(\d+)\.([A-D])$")


def _id_symbol(motif_id: str) -> Optional[str]:
    j = motif_id.find("_HUMAN")
    return motif_id[:j] if j > 0 else None


def _quality_key(motif_id: str):
    m = _HOCO_QUALITY.search(motif_id)
    if m:
        return ("ABCD".index(m.group(2)), int(m.group(1)), motif_id)
    return (4, 0, motif_id)


def match_source_names(names: Iterable[str], motifs: Sequence[Motif]) -> Dict[str, List[str]]:
    """Map source TF gene symbols to motif ids by EXACT, case-sensitive match on either
      (1) the id prefix before "_HUMAN" (TBX21 -> TBX21_HUMAN.H11MO.0.A), or
      (2) Motif.name. load_db("hocomoco11") sets this to the HGNC symbol from the pinned annotation, which
          resolves UniProt-named ids (TP53 -> P53_HUMAN.H11MO.0.A, HOXA1 -> HXA1_HUMAN.H11MO.0.C).
    Returns all matches ordered by HOCOMOCO quality A>B>C>D, then model rank, then id. Ids without a quality
    suffix go last. Unmatched names map to []."""
    by_key: Dict[str, set] = {}
    for m in motifs:
        sym = _id_symbol(m.motif_id)
        if sym:
            by_key.setdefault(sym, set()).add(m.motif_id)
        if m.name:
            by_key.setdefault(m.name, set()).add(m.motif_id)
    out: Dict[str, List[str]] = {}
    for n in names:
        key = str(n).strip()
        out[n] = sorted(by_key.get(key, set()), key=_quality_key) if key else []
    return out


def _match_rule(name: str, motif_ids: List[str]) -> str:
    if not motif_ids:
        return "unmatched"
    return "id_prefix" if any(_id_symbol(m) == name.strip() for m in motif_ids) else "motif_name"


@dataclass(frozen=True, eq=False)
class _Prepared:
    wq: np.ndarray
    kthr: int
    threshold: float

    @property
    def L(self) -> int:
        return int(self.wq.shape[0])


def _overlap_range(n: int, L: int, ws: int, we: int) -> Tuple[int, int]:
    """Window starts t (full windows only) whose [t, t+L) overlaps [ws, we): t in [lo, hi)."""
    return max(0, ws - L + 1), min(n - L + 1, we)


_ROLES = (("A", "motif_a", "win_a_start", "win_a_end", "10"),
          ("B", "motif_b", "win_b_start", "win_b_end", "01"))

VERIFY_COLUMNS = ["family_id", "role", "source_name", "motif_ids_tried", "best_motif_id", "hit_in_window",
                  "wt_best_score_in_window", "disrupted", "double_disrupted", "created_elsewhere", "name_unmatched",
                  "match_rule", "single_state", "win_start", "win_end", "threshold", "wt_best_start",
                  "wt_best_strand", "single_best_score_in_window", "double_best_score_in_window"]


def verify_source_motifs(families: "pd.DataFrame", motifs: Sequence[Motif], pvalue: float = 1e-3, *,
                         background: Sequence[float] = UNIFORM, pseudo: float = DEFAULT_PSEUDO,
                         resolution: float = DEFAULT_RESOLUTION) -> "pd.DataFrame":
    """One row per (family_id, role in {A, B}), checking with the matched motif whether the source's intended
    motif site exists in WT and was disrupted.

    The role's window is [win_a_start, win_a_end) for A and [win_b_start, win_b_end) for B. A hit "in the
    window" is any full motif window [t, t+L) on either strand that overlaps it and scores >= the p-value
    threshold. Of the matched motifs (match_source_names), the one with the highest best WT in-window score
    is used. Ties go to the higher-quality motif.

      hit_in_window             WT (insert_00) has an in-window hit
      wt_best_score_in_window   best WT in-window score, any threshold (NaN if unmatched)
      disrupted                 the single-disruption state (insert_10 for A, insert_01 for B) has NO in-window hit
      double_disrupted          the same check on insert_11
      created_elsewhere         the single state has a hit (start, strand), anywhere, that WT lacks
      name_unmatched            no motif matched the source name; all checks are then False, scores NaN,
                                best_motif_id "", wt_best_start -1
    Extra columns: match_rule (id_prefix | motif_name | unmatched), single_state, win_start/win_end,
    threshold, wt_best_start/wt_best_strand, single/double best in-window scores, and identity_control /
    overlapping_windows when the input has them."""
    import pandas as pd

    need = ["family_id", "motif_a", "motif_b", "insert_00", "insert_10", "insert_01", "insert_11",
            "win_a_start", "win_a_end", "win_b_start", "win_b_end"]
    missing = [c for c in need if c not in families.columns]
    if missing:
        raise KeyError(f"verify_source_motifs: families lacks columns {missing}")
    carry = [c for c in ("identity_control", "overlapping_windows") if c in families.columns]
    bg = _background(background)
    by_id = {m.motif_id: m for m in motifs}
    names = sorted(set(families["motif_a"].astype(str)) | set(families["motif_b"].astype(str)))
    matches = match_source_names(names, motifs)
    prepared: Dict[str, _Prepared] = {}

    def prep(mid: str) -> _Prepared:
        if mid not in prepared:
            wq = _quantize(log_odds(by_id[mid], bg, pseudo), resolution)
            k = _threshold_k(wq, bg, float(pvalue))
            prepared[mid] = _Prepared(wq, k, float(_to_score(k, resolution)))
        return prepared[mid]

    def sc(k):
        return float(_to_score(k, resolution)) if k is not None else math.nan

    rows = []
    for rec in families[need + carry].to_dict("records"):
        codes = {}
        for st in ("00", "10", "01", "11"):
            v = rec[f"insert_{st}"]
            if not isinstance(v, str):
                raise ValueError(f"family {rec['family_id']}: insert_{st} is not a string")
            codes[st] = encode(v)
        for role, ncol, wscol, wecol, single in _ROLES:
            name = str(rec[ncol])
            ws, we = int(rec[wscol]), int(rec[wecol])
            tried = matches.get(name, [])
            row = {"family_id": rec["family_id"], "role": role, "source_name": name,
                   "motif_ids_tried": ";".join(tried), "match_rule": _match_rule(name, tried),
                   "single_state": single, "win_start": ws, "win_end": we}
            for c in carry:
                row[c] = bool(rec[c])
            if not tried:
                row.update(best_motif_id="", hit_in_window=False, wt_best_score_in_window=math.nan,
                           disrupted=False, double_disrupted=False, created_elsewhere=False, name_unmatched=True,
                           threshold=math.nan, wt_best_start=-1, wt_best_strand="",
                           single_best_score_in_window=math.nan, double_best_score_in_window=math.nan)
                rows.append(row)
                continue
            # choose the matched motif with the highest WT in-window score (strict > keeps quality order on ties)
            best_mid, best_k = tried[0], None
            for mid in tried:
                P = prep(mid)
                n = codes["00"].size
                if n < P.L:
                    continue
                fwd, rev = _strand_scores(codes["00"], P.wq, True)
                lo, hi = _overlap_range(n, P.L, ws, we)
                b = _best_in_range(fwd, rev, lo, hi)
                if b is not None and (best_k is None or b[0] > best_k):
                    best_mid, best_k = mid, b[0]
            P = prep(best_mid)

            def state_eval(st: str):
                c = codes[st]
                if c.size < P.L:
                    return None, set()
                f, r = _strand_scores(c, P.wq, True)
                lo, hi = _overlap_range(c.size, P.L, ws, we)
                b = _best_in_range(f, r, lo, hi)
                keys = {(int(t), "+") for t in np.flatnonzero(f >= P.kthr)}
                keys |= {(int(t), "-") for t in np.flatnonzero(r >= P.kthr)}
                return b, keys

            wt_b, wt_keys = state_eval("00")
            s_b, s_keys = state_eval(single)
            d_b, _ = state_eval("11")
            row.update(
                best_motif_id=best_mid,
                hit_in_window=bool(wt_b is not None and wt_b[0] >= P.kthr),
                wt_best_score_in_window=sc(wt_b[0] if wt_b else None),
                disrupted=not (s_b is not None and s_b[0] >= P.kthr),
                double_disrupted=not (d_b is not None and d_b[0] >= P.kthr),
                created_elsewhere=bool(s_keys - wt_keys),
                name_unmatched=False,
                threshold=P.threshold,
                wt_best_start=int(wt_b[1]) if wt_b else -1,
                wt_best_strand=wt_b[2] if wt_b else "",
                single_best_score_in_window=sc(s_b[0] if s_b else None),
                double_best_score_in_window=sc(d_b[0] if d_b else None),
            )
            rows.append(row)
    df = pd.DataFrame(rows, columns=VERIFY_COLUMNS + carry)
    for c in ("hit_in_window", "disrupted", "double_disrupted", "created_elsewhere", "name_unmatched", *carry):
        df[c] = df[c].astype(bool)
    for c in ("win_start", "win_end", "wt_best_start"):
        df[c] = df[c].astype(np.int64)
    return df


def _frac(a: int, b: int) -> Optional[float]:
    return round(a / b, 6) if b else None


def _core_counts(sub: "pd.DataFrame") -> dict:
    matched = sub[~sub["name_unmatched"]]
    hits = matched[matched["hit_in_window"]]
    nd, ndd = int(hits["disrupted"].sum()), int(hits["double_disrupted"].sum())
    nce = int(matched["created_elsewhere"].sum())
    return {"n_rows": int(len(sub)), "n_matched_rows": int(len(matched)), "n_hit_in_window": int(len(hits)),
            "frac_hit_in_window": _frac(len(hits), len(matched)),
            "n_disrupted_among_hits": nd, "frac_disrupted_among_hits": _frac(nd, len(hits)),
            "n_double_disrupted_among_hits": ndd, "frac_double_disrupted_among_hits": _frac(ndd, len(hits)),
            "n_created_elsewhere": nce, "frac_created_elsewhere": _frac(nce, len(matched))}


def summarize_verification(df: "pd.DataFrame") -> dict:
    """Counts and fractions from verify_source_motifs output: overall, by role, excluding identity controls
    (when flagged), and per source name. frac_disrupted_among_hits = disrupted / rows with hit_in_window.
    Unmatched names are listed explicitly."""
    out = {"schema_version": "regmech.motif_verification_summary.v1",
           "n_families": int(df["family_id"].nunique()), **_core_counts(df)}
    names = sorted(df["source_name"].unique())
    unmatched = sorted(df.loc[df["name_unmatched"], "source_name"].unique())
    out.update(n_source_names=len(names), n_unmatched_names=len(unmatched), unmatched_names=unmatched,
               n_name_unmatched_rows=int(df["name_unmatched"].sum()))
    if "match_rule" in df.columns:
        rule_by_name = df.groupby("source_name")["match_rule"].first().to_dict()
        out["names_by_match_rule"] = {r: sorted(n for n, v in rule_by_name.items() if v == r)
                                      for r in sorted(set(rule_by_name.values()))}
    out["by_role"] = {r: _core_counts(df[df["role"] == r]) for r in sorted(df["role"].unique())}
    if "identity_control" in df.columns:
        out["excluding_identity_control"] = _core_counts(df[~df["identity_control"]])
    per = {}
    for name, g in df.groupby("source_name", sort=True):
        d = _core_counts(g)
        d["best_motif_ids"] = sorted(set(g["best_motif_id"]) - {""})
        if "match_rule" in g.columns:
            d["match_rule"] = str(g["match_rule"].iloc[0])
        per[str(name)] = d
    out["per_source_name"] = per
    return out


# ----------------------------------------------------------------------------------------------- build outputs

def _ptag(p: float) -> str:
    """1e-4 -> '1e-4', 5e-4 -> '5e-4' (file/column tags)."""
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{p:.0e}").replace("e+", "e")


def _curated(curated: Union[str, Path]) -> Path:
    p = Path(curated)
    if p.is_dir():
        return p
    from dnaharness import config
    q = Path(config.path("root")) / "bm" / "regmech" / "curated" / str(curated)
    if not q.is_dir():
        raise FileNotFoundError(f"curated build {curated!r} not found")
    return q


def _db_provenance(name: DbName) -> dict:
    d = db_record(name)
    rec = {"db": name, "revision": d["revision"], "sha256": d["sha256"], "url": d["url"], "n_motifs": d["n_motifs"]}
    if d.get("annotation"):
        rec["annotation_sha256"] = d["annotation"]["sha256"]
    return rec


def write_source_verification(curated: Union[str, Path], out_dir: Optional[Path] = None,
                              pvalue: float = 1e-3) -> dict:
    """verify_source_motifs on <curated>/families.parquet with HOCOMOCO v11. Writes
    source_motif_verification.parquet and source_motif_verification_summary.json to out_dir (default
    motif_dir()) and returns the summary. PRIVATE outputs (spec: never solver-facing)."""
    import pandas as pd
    cdir = _curated(curated)
    out = Path(out_dir) if out_dir is not None else motif_dir()
    out.mkdir(parents=True, exist_ok=True)
    fam = pd.read_parquet(cdir / "families.parquet")
    hoco = load_db("hocomoco11")
    t0 = time.time()
    df = verify_source_motifs(fam, hoco, pvalue)
    secs = time.time() - t0
    df.to_parquet(out / "source_motif_verification.parquet", index=False)
    summ = summarize_verification(df)
    summ["provenance"] = {"curated_build": cdir.name, "families_sha256": sha256_file(cdir / "families.parquet"),
                          "pvalue": pvalue, "scanner": SCANNER_DEFINITION, **_db_provenance("hocomoco11"),
                          "visibility": "private", "runtime_seconds": round(secs, 2)}
    (out / "source_motif_verification_summary.json").write_text(json.dumps(summ, indent=2, sort_keys=True) + "\n")
    return summ


def write_jaspar_scan(curated: Union[str, Path], out_dir: Optional[Path] = None, pvalue: float = 1e-4,
                      kinds: Sequence[str] = ("pair_state", "null_mutant"), n_jobs: Optional[int] = None) -> dict:
    """scan_many with JASPAR 2024 over every construct whose construct_kind is in `kinds`, keyed by
    construct_id. Writes jaspar_hits_p<tag>.parquet and jaspar_motifs.parquet (motif_id, name, length,
    threshold_p<tag>, max_score) and returns a run record."""
    import pandas as pd
    cdir = _curated(curated)
    out = Path(out_dir) if out_dir is not None else motif_dir()
    out.mkdir(parents=True, exist_ok=True)
    cons = pd.read_parquet(cdir / "constructs.parquet", columns=["construct_id", "construct_kind", "insert_dna"])
    sub = cons[cons["construct_kind"].isin(list(kinds))].sort_values("construct_id", kind="mergesort")
    if sub["construct_id"].duplicated().any():
        raise ValueError("duplicate construct_id among scanned constructs")
    seqs = dict(zip(sub["construct_id"], sub["insert_dna"]))
    jas = load_db("jaspar2024")
    t0 = time.time()
    hits = scan_many(seqs, jas, pvalue, n_jobs=n_jobs)
    secs = time.time() - t0
    tag = _ptag(pvalue)
    hits.to_parquet(out / f"jaspar_hits_p{tag}.parquet", index=False)
    mt = motif_thresholds(jas, pvalue).rename(columns={"threshold": f"threshold_p{tag}"})
    mt = mt[["motif_id", "name", "length", f"threshold_p{tag}", "max_score"]]
    mt.to_parquet(out / "jaspar_motifs.parquet", index=False)
    return {"n_sequences": len(seqs), "n_motifs": len(jas), "n_hits": int(len(hits)),
            "n_motifs_unattainable": int((mt[f"threshold_p{tag}"] > mt["max_score"]).sum()),
            "n_motifs_with_hits": int(hits["motif_id"].nunique()), "runtime_seconds": round(secs, 2),
            "pvalue": pvalue, "curated_build": cdir.name, **_db_provenance("jaspar2024")}


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m dnaharness.bm.regmech.motifs",
                                 description="RegMech pinned motif databases and scans")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download (if absent) and verify both pinned databases")
    v = sub.add_parser("verify-source", help="HOCOMOCO verification of the source's intended motif sites")
    v.add_argument("--curated", required=True, help="curated build dir or build id")
    v.add_argument("--pvalue", type=float, default=1e-3)
    v.add_argument("--out", type=Path, default=None)
    j = sub.add_parser("scan-jaspar", help="JASPAR scan of pair_state + null_mutant constructs")
    j.add_argument("--curated", required=True, help="curated build dir or build id")
    j.add_argument("--pvalue", type=float, default=1e-4)
    j.add_argument("--out", type=Path, default=None)
    j.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        for name in DB_NAMES:
            print(name, len(load_db(name)), "motifs, sha256 verified")
    elif a.cmd == "verify-source":
        s = write_source_verification(a.curated, a.out, a.pvalue)
        print(json.dumps({k: s[k] for k in ("n_rows", "n_hit_in_window", "frac_disrupted_among_hits",
                                            "n_unmatched_names", "unmatched_names")}, indent=2))
    else:
        print(json.dumps(write_jaspar_scan(a.curated, a.out, a.pvalue, n_jobs=a.jobs), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
