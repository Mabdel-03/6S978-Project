"""RegMech controlled track ``C_grounded`` (spec 10.1-10.2, 20.4, 22.5 T-CTRL-01..06).

A SOFTWARE BENCHMARK, NOT MEASURED BIOLOGY. Every episode carries ``synthetic_data: true``; its label is the exact
execution of an explicit, artificial rule graph over sequence predicates ("atoms") that a reference detector extracts
from synthetic 160 bp DNA. Nothing here is a measured regulatory response, and no record may enter an empirical table.

What a solver sees (public fields): ``constructs`` (1-2 synthetic DNA strings), ``predicate_definitions`` (complete
detector semantics: IUPAC pattern, strand policy, coordinates/params, exact English definition), ``matching_rules``,
``synthetic_context`` (named 0/1 variables gate_1, gate_2) and ``rule_graph`` (typed acyclic graph; ops predicate,
context, and, or, not [literal negation only], threshold, wsum_ge). It must return the 0/1 output.

Matched sets of five (core of the design; all members share predicate definitions and context):
  E0 base; E1 = 1-2 bp edit flipping exactly one atom that is sensitive under E0 (output flips: DNA necessity);
  E2 = same DNA, sibling graph with one literal polarity toggled (output flips: graph necessity);
  E3 = 1-2 bp edit flipping a screened-off atom (output kept); E4 = 1-2 bp irrelevant background edit (output kept).
Every edit is globally rescanned (all library patterns, both strands, every construct) and any unintended predicate
or match change rejects the attempt (T-CTRL-02).

Balance by construction ("balanced twins"): each structure instance (graph, typed leaves, predicate definitions,
context) is emitted twice, once with E0 output 0 and once with output 1, with equal numbers of true atoms and equal
E1/E3 edit directions; the twins share the E2 sibling graph. Graph/context-only and count readers are therefore at
chance by construction, and P(output=1) is exactly 0.5 in every (split, depth[, member]) cell. Within a structure the
twin assignment distribution is chosen by a small LP that minimises the largest single-atom correlation with the base
output; an instance is ``composition_decisive`` when that optimum leaves every single atom at <= 0.6 balanced accuracy
(the atom count is matched by design, i.e. 0.5).

Splits (controlled_structure_holdout_v1): the holdout unit is the NP-canonical truth table (input permutation + input
negation), so held-out classes differ from training classes by more than renaming or literal polarity, and the E2
polarity-toggle sibling always stays in its set's pool. A deterministic catalog samples every (depth, n_leaves) cell
and assigns each class ONE pool (train | dev_holdout | eval_holdout) globally (build_structure_catalog). Dev and eval
each mix sets from their own held-out classes with sets from classes the train split used. Specific
(predicate kind x operator) combinations appear only in eval. Background DNA comes from split-specific RNG streams and
is never shared across splits.

Episode fields: schema_version, synthetic_data, data_provenance, track, target_definition_id, generator_version,
episode_key, set_id, twin_id, member (E0-E4 | ATOM), relation_to_base, split, structure, prior_stratum, constructs,
matching_rules, predicate_definitions, synthetic_context, rule_graph, question_predicate_id, output, answer,
atom_values, node_values, planted, edit (+ graph_change on E2). public_view() returns the solver-visible subset.

CLI:  python -m dnaharness.bm.regmech.controlled build --train-seqs <txt|parquet> --out <dir> [--config ...]
      python -m dnaharness.bm.regmech.controlled audit --corpus <dir>      (GBT check needs scikit-learn)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SCHEMA_EPISODE = "regmech.controlled_episode.v1"
SCHEMA_CONFIG = "regmech.controlled.v1"
SCHEMA_MANIFEST = "regmech.controlled_manifest.v1"
GENERATOR_VERSION = "regmech_controlled_v1.0.0"
SPLIT_ID = "controlled_structure_holdout_v1"
TRACK = "C_grounded"
TARGET_DEFINITION_ID = "controlled_rule_output_v1"
CONSTRUCT_LEN = 160
SPLITS = ("train", "dev", "eval")
MEMBERS = ("E0", "E1", "E2", "E3", "E4")
RELATION = {"E0": None, "E1": "dna_necessity", "E2": "graph_necessity", "E3": "screened_off", "E4": "irrelevant",
            "ATOM": None}
LIBRARY_SEED = 20261205
# Solver-visible episode fields; everything else in an episode dict is private generator/gold metadata.
PUBLIC_FIELDS = ("synthetic_data", "constructs", "matching_rules", "predicate_definitions", "synthetic_context",
                 "rule_graph", "question_predicate_id")
# Field names that belong to empirical measurement records and must never appear in a synthetic episode (T-CTRL-06).
EMPIRICAL_FIELD_NAMES = ("day", "differentiation_day", "days", "log2_ratio", "log2_rna_plasmid_ratio", "measurement",
                         "measurement_id", "observations", "unit", "replicate", "replicates", "barcode", "barcode_ids",
                         "rna_count", "plasmid_count", "y00", "y10", "y01", "y11", "epsilon", "logit", "source_row_refs")

DEFAULT_CONFIG: Dict[str, Any] = {
    "schema_version": SCHEMA_CONFIG,
    "split_id": SPLIT_ID,
    "seed": 1729,
    "construct_length": CONSTRUCT_LEN,
    "markov_order": 3,
    "library_seed": LIBRARY_SEED,
    "depths": [1, 2, 3, 4],
    "n_leaves": [6],
    "n_context": [1, 2],
    "splits": {
        "train": {"matched_sets": 300, "atoms_only": 200, "holdout_fraction": 0.0},
        "dev": {"matched_sets": 300, "atoms_only": 200, "holdout_fraction": 0.5},
        "eval": {"matched_sets": 600, "atoms_only": 400, "holdout_fraction": 0.5},
    },
    "class_pools": {"train": 0.60, "dev_holdout": 0.15, "eval_holdout": 0.25},
    "catalog": {"samples_per_cell": 1500, "max_examples": 6},
    "holdout_kind_op": [["spacing", "threshold"], ["orientation", "or"], ["window", "wsum_ge"], ["count_ge", "not"]],
    "kind_op_target_fraction": {"eval": 0.30},
    "decisive_target_by_depth": {"train": {}, "dev": {"2": 0.5, "3": 0.5, "4": 0.5},
                                 "eval": {"2": 0.5, "3": 0.5, "4": 0.5}},
    "twin_lp": {"cap": 0.25, "decisive_max_abs_corr": 0.2},
    "planting": {"extra_elements": 2, "atoms_only_elements": 3, "min_gap": 2, "p_decoy_h1": 0.65,
                 "p_edit_1bp": 0.65},
    "search": {"max_instance_attempts": 400, "max_realization_attempts": 12},
    "audit_thresholds": {"balance_tolerance": 0.02, "shortcut_max_accuracy": 0.55,
                         "position_reader_max_accuracy": 0.53, "gbt_max_accuracy": 0.70,
                         "composition_decisive_min_eval_fraction": 0.30},
}


# =============================================================================================== small helpers

def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stream(seed: int, *keys: Any) -> np.random.Generator:
    """Independent, reproducible RNG stream for (seed, *keys); used for split-specific streams."""
    ent = [int(seed)] + [int(_sha(str(k))[:8], 16) for k in keys]
    return np.random.default_rng(np.random.SeedSequence(ent))


def _pick(rng: np.random.Generator, seq: Sequence[Any]) -> Any:
    return seq[int(rng.integers(len(seq)))]


def _shuffled(rng: np.random.Generator, seq: Sequence[Any]) -> List[Any]:
    out = list(seq)
    for i in range(len(out) - 1, 0, -1):
        j = int(rng.integers(i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def _bit(v: Any) -> int:
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)) and int(v) in (0, 1):
        return int(v)
    raise ValueError(f"expected a 0/1 value, got {v!r}")


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in (over or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# =============================================================================================== IUPAC patterns

IUPAC: Dict[str, str] = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
                         "K": "GT", "M": "AC", "N": "ACGT"}
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W", "K": "M", "M": "K",
         "N": "N"}
MATCHING_RULES = (
    "Exact IUPAC matching: A, C, G, T match themselves; R = A or G; Y = C or T; S = C or G; W = A or T; K = G or T; "
    "M = A or C; N = any base. Coordinates are 0-based and half-open on the forward strand of each 160 bp construct: "
    "a match of a length-L pattern starting at s occupies [s, s+L). A forward-strand match at s means construct[s:s+L] "
    "matches the pattern; a reverse-strand match at s means construct[s:s+L] matches the pattern's reverse complement. "
    "strand_policy 'forward' counts only forward-strand matches; 'either' counts both strands. Overlapping matches are "
    "allowed and matches are counted by distinct start position (union over the counted strands). Predicate values "
    "and the synthetic context are 0/1; the answer is the 0/1 value of rule_graph.output_node.")


def revcomp(pattern: str) -> str:
    """Reverse complement of a DNA or IUPAC string."""
    return "".join(_COMP[c] for c in reversed(pattern.upper()))


def is_palindromic(pattern: str) -> bool:
    return revcomp(pattern) == pattern.upper()


_RX: Dict[str, "re.Pattern[str]"] = {}


def _rx(pattern: str) -> "re.Pattern[str]":
    r = _RX.get(pattern)
    if r is None:
        bad = [c for c in pattern if c not in IUPAC]
        if bad or not pattern:
            raise ValueError(f"invalid IUPAC pattern {pattern!r}")
        body = "".join(IUPAC[c] if len(IUPAC[c]) == 1 else "[" + IUPAC[c] + "]" for c in pattern)
        r = _RX[pattern] = re.compile("(?=" + body + ")")
    return r


def forward_starts(seq: str, pattern: str) -> List[int]:
    """Start coordinates s with seq[s:s+L] matching the IUPAC pattern (overlaps allowed)."""
    return [m.start() for m in _rx(pattern).finditer(seq)]


def reverse_starts(seq: str, pattern: str) -> List[int]:
    """Start coordinates (forward-strand) s with seq[s:s+L] matching the reverse complement of the pattern."""
    return [m.start() for m in _rx(revcomp(pattern)).finditer(seq)]


def match_starts(seq: str, pattern: str, strand_policy: str = "forward") -> List[int]:
    """Distinct match starts under a strand policy ('forward' | 'either' = union over both strands)."""
    f = forward_starts(seq, pattern)
    if strand_policy == "forward":
        return f
    if strand_policy == "either":
        return sorted(set(f) | set(reverse_starts(seq, pattern)))
    raise ValueError(f"unknown strand_policy {strand_policy!r}")


def iupac_mismatches(window: str, pattern: str) -> int:
    """Number of positions where the concrete window base is not allowed by the IUPAC pattern symbol."""
    if len(window) != len(pattern):
        raise ValueError("window/pattern length mismatch")
    return sum(b not in IUPAC[c] for b, c in zip(window, pattern))


def _disjoint(a: str, b: str) -> bool:
    return not (set(IUPAC[a]) & set(IUPAC[b]))


def iupac_distance(p: str, q: str, both_strands: bool = True) -> int:
    """Minimum Hamming distance between any concrete expansion of p and any concrete expansion of q (or of its reverse
    complement when both_strands), over every placement of the shorter pattern fully inside the longer one. For IUPAC
    strings this equals the number of aligned positions whose base sets are disjoint."""
    best = 10 ** 9
    for qq in ((q, revcomp(q)) if both_strands else (q,)):
        a, b = (p, qq) if len(p) <= len(qq) else (qq, p)
        for off in range(len(b) - len(a) + 1):
            best = min(best, sum(_disjoint(x, y) for x, y in zip(a, b[off:off + len(a)])))
    return best


def _expansions(pattern: str) -> List[str]:
    return ["".join(x) for x in itertools.product(*(IUPAC[c] for c in pattern))]


REAL_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("AP-1", "TGASTCA"), ("CEBP", "TTGCGCAA"), ("KLF", "GGGYGKGG"), ("TEAD", "CATTCCW"),
    ("p63", "RRRCATGYYY"), ("GRHL", "AACCGGTT"), ("ETS", "CCGGAAGT"), ("NFKB", "GGGRNTTYCC"))


def _low_complexity(p: str) -> bool:
    for i in range(len(p) - 3):                       # a run of 4 positions that can all be the same base
        common = set(IUPAC[p[i]])
        for j in range(i + 1, i + 4):
            common &= set(IUPAC[p[j]])
        if common:
            return True
    for i in range(len(p) - 5):                       # dinucleotide tandem repeat of >= 3 units
        w = p[i:i + 6]
        if w[0:2] == w[2:4] == w[4:6]:
            return True
    return len({c for c in p if c in "ACGT"}) < 3


def generate_neutral_patterns(real: Sequence[Tuple[str, str]] = REAL_PATTERNS, seed: int = LIBRARY_SEED,
                              motif_similarity_fn: Optional[Callable[[str], float]] = None,
                              max_similarity: float = 0.6, max_tries: int = 200000) -> List[Dict[str, Any]]:
    """One matched synthetic pattern per real pattern, generated deterministically.

    Matching: same length, same degenerate IUPAC symbols at the same positions, same reverse-complement palindromy,
    concrete G/C count within +-1 of the real pattern. Constraints: IUPAC distance >= 3 (every concrete expansion,
    both strands, every placement) from every real pattern and from every other neutral pattern; non-palindromic
    neutrals are >= 3 from their own reverse complement; low-complexity candidates are rejected; when
    motif_similarity_fn is given, every concrete expansion (both strands) must score < max_similarity."""
    rng = random.Random(int(seed))
    out: List[Dict[str, Any]] = []
    for idx, (name, R) in enumerate(real):
        L = len(R)
        pal = is_palindromic(R)
        free = [i for i, c in enumerate(R) if c in "ACGT"]
        gc_r = sum(R[i] in "GC" for i in free)
        for _ in range(max_tries):
            cand = list(R)
            if pal:
                for i in free:
                    j = L - 1 - i
                    if i < j:
                        b = rng.choice("ACGT")
                        cand[i], cand[j] = b, _COMP[b]
            else:
                for i in free:
                    cand[i] = rng.choice("ACGT")
            N = "".join(cand)
            if N == R or is_palindromic(N) != pal:
                continue
            if abs(sum(N[i] in "GC" for i in free) - gc_r) > 1:
                continue
            if not pal and iupac_distance(N, revcomp(N), both_strands=False) < 3:
                continue
            if _low_complexity(N):
                continue
            if min(iupac_distance(N, r) for _, r in real) < 3:
                continue
            if out and min(iupac_distance(N, o["iupac"]) for o in out) < 3:
                continue
            sim = None
            if motif_similarity_fn is not None:
                sim = max(float(motif_similarity_fn(s)) for s in _expansions(N) + _expansions(revcomp(N)))
                if not sim < max_similarity:
                    continue
            out.append({"pattern_id": f"NEU{idx + 1}", "iupac": N, "kind": "neutral", "tf_family": None,
                        "matched_real": name, "palindromic": pal, "length": L,
                        "gc_concrete": sum(N[i] in "GC" for i in free), "max_motif_similarity": sim})
            break
        else:
            raise RuntimeError(f"could not generate a neutral pattern matched to {name}")
    return out


def build_pattern_library(motif_similarity_fn: Optional[Callable[[str], float]] = None,
                          library_seed: int = LIBRARY_SEED) -> Dict[str, Any]:
    """Real keratinocyte-relevant IUPAC patterns plus 8 matched neutral synthetic patterns."""
    real = []
    for name, p in REAL_PATTERNS:
        free = [i for i, c in enumerate(p) if c in "ACGT"]
        real.append({"pattern_id": name, "iupac": p, "kind": "real", "tf_family": name, "matched_real": None,
                     "palindromic": is_palindromic(p), "length": len(p),
                     "gc_concrete": sum(p[i] in "GC" for i in free), "max_motif_similarity": None})
    neutral = generate_neutral_patterns(seed=library_seed, motif_similarity_fn=motif_similarity_fn)
    pats = real + neutral
    min_d = min(iupac_distance(a["iupac"], b["iupac"]) for a in neutral for b in pats if a is not b)
    return {"patterns": pats, "neutral_similarity_checked": motif_similarity_fn is not None,
            "min_neutral_distance": int(min_d), "library_seed": int(library_seed)}


# =============================================================================================== Markov backgrounds

_BASES = "ACGT"
_BIDX = {b: i for i, b in enumerate(_BASES)}


@dataclass
class MarkovModel:
    """k-th order Markov chain over ACGT with add-one smoothing (init = smoothed k-mer frequencies)."""
    order: int
    init: np.ndarray            # (4**order,) probabilities of the first `order` bases
    trans: np.ndarray           # (4**order, 4) P(next | previous `order` bases)
    n_sequences: int
    n_bases: int
    train_sha256: str

    def summary(self) -> Dict[str, Any]:
        return {"order": self.order, "n_sequences": self.n_sequences, "n_bases": self.n_bases,
                "train_sha256": self.train_sha256, "smoothing": "add-one"}


def fit_markov(seqs: Sequence[str], order: int = 3) -> MarkovModel:
    """Fit an order-k chain on training sequences (non-ACGT characters split a sequence into segments)."""
    S = 4 ** order
    init = np.ones(S)
    trans = np.ones((S, 4))
    n_seq = n_bases = 0
    h = hashlib.sha256()
    for s in seqs:
        s = str(s).upper()
        h.update(s.encode())
        h.update(b"\n")
        n_seq += 1
        for seg in re.split(r"[^ACGT]+", s):
            if len(seg) <= order:
                continue
            n_bases += len(seg)
            codes = [_BIDX[b] for b in seg]
            state = 0
            for i, c in enumerate(codes):
                if i >= order:
                    trans[state, c] += 1
                state = (state * 4 + c) % S
                if i >= order - 1:
                    init[state] += 1
    return MarkovModel(order, init / init.sum(), trans / trans.sum(axis=1, keepdims=True), n_seq, n_bases,
                       h.hexdigest())


def _sample_markov_batch(model: MarkovModel, length: int, n: int, rng: np.random.Generator) -> np.ndarray:
    k = model.order
    S = 4 ** k
    states = rng.choice(S, size=n, p=model.init)
    out = np.empty((n, length), dtype=np.int64)
    for t in range(min(k, length)):
        out[:, t] = (states // 4 ** (k - 1 - t)) % 4
    cum = np.cumsum(model.trans, axis=1)
    for t in range(k, length):
        u = rng.random(n)
        b = np.minimum((u[:, None] > cum[states]).sum(axis=1), 3)
        out[:, t] = b
        states = (states * 4 + b) % S
    return out


def _decode(row: np.ndarray) -> str:
    return "".join(_BASES[int(c)] for c in row)


class KmerScreen:
    """Rejects any sequence containing a library pattern, or a 1-mismatch neighbour of one, on either strand."""

    def __init__(self, patterns: Sequence[str], max_mismatch: int = 1):
        self.tables: Dict[int, np.ndarray] = {}
        for p in patterns:
            for q in {p, revcomp(p)}:
                k = len(q)
                tab = self.tables.setdefault(k, np.zeros(4 ** k, dtype=bool))
                for e in _expansions(q):
                    variants = {e}
                    if max_mismatch >= 1:
                        for i in range(k):
                            for b in _BASES:
                                variants.add(e[:i] + b + e[i + 1:])
                    for w in variants:
                        c = 0
                        for ch in w:
                            c = c * 4 + _BIDX[ch]
                        tab[c] = True

    def bad_rows(self, arr: np.ndarray) -> np.ndarray:
        n, L = arr.shape
        bad = np.zeros(n, dtype=bool)
        for k, tab in self.tables.items():
            if L < k:
                continue
            codes = np.zeros((n, L - k + 1), dtype=np.int64)
            for t in range(k):
                codes = codes * 4 + arr[:, t:t + L - k + 1]
            bad |= tab[codes].any(axis=1)
        return bad

    def contains(self, seq: str) -> bool:
        return bool(self.bad_rows(np.array([[_BIDX[b] for b in seq]], dtype=np.int64))[0])


def sample_background(model: MarkovModel, length: int, rng: np.random.Generator,
                      screen: Optional[KmerScreen] = None, max_batches: int = 2000) -> str:
    """One background from the chain; with a screen, rejection-sample until no library pattern or 1-mismatch
    neighbour occurs on either strand."""
    for _ in range(max_batches):
        arr = _sample_markov_batch(model, length, 64 if screen is not None else 1, rng)
        if screen is None:
            return _decode(arr[0])
        ok = np.flatnonzero(~screen.bad_rows(arr))
        if len(ok):
            return _decode(arr[ok[0]])
    raise RuntimeError("background rejection sampling failed (screen too strict for this Markov model?)")


class BackgroundSampler:
    """Batched rejection sampler for one split's private RNG stream; every draw is unique across the corpus."""

    def __init__(self, model: MarkovModel, screen: KmerScreen, rng: np.random.Generator, length: int,
                 registry: set, batch: int = 512):
        self.model, self.screen, self.rng, self.length, self.registry, self.batch = (model, screen, rng, length,
                                                                                     registry, batch)
        self.buffer: List[str] = []
        self.sampled = 0
        self.accepted = 0

    def draw(self) -> str:
        for _ in range(10000):
            while not self.buffer:
                arr = _sample_markov_batch(self.model, self.length, self.batch, self.rng)
                ok = np.flatnonzero(~self.screen.bad_rows(arr))
                self.sampled += self.batch
                self.accepted += len(ok)
                self.buffer = [_decode(arr[i]) for i in ok][::-1]
            s = self.buffer.pop()
            if s not in self.registry:
                self.registry.add(s)
                return s
        raise RuntimeError("could not draw a unique background")


# =============================================================================================== atoms

ATOM_KINDS = ("presence", "orientation", "order", "window", "spacing", "count_ge", "cross_construct")
TWO_PATTERN_KINDS = ("order", "spacing")


def _strand_text(policy: str) -> str:
    return ("on the forward strand" if policy == "forward"
            else "on either strand (the pattern or its reverse complement)")


def atom_definition_text(d: Mapping[str, Any]) -> str:
    """The exact English definition shipped with every predicate (mirrors extract_atom)."""
    k, pid = d["kind"], d["predicate_id"]
    if k in TWO_PATTERN_KINDS:
        n1, p1, n2, p2 = d["pattern_id_1"], d["pattern_1"], d["pattern_id_2"], d["pattern_2"]
    elif k != "exact_pattern_present":
        name, p = d["pattern_id"], d["pattern"]
    if k == "presence":
        return (f"{pid} = 1 iff construct {d['construct_id']} contains at least one exact match of {name} ({p}) "
                f"{_strand_text(d['strand_policy'])}; otherwise 0.")
    if k == "orientation":
        return (f"{pid} = 1 iff construct {d['construct_id']} contains at least one forward-strand exact match of "
                f"{name} ({p}) and no exact match of its reverse complement ({revcomp(p)}) anywhere in the construct; "
                f"otherwise 0 (also 0 when the pattern is absent).")
    if k == "order":
        return (f"{pid} = 1 iff construct {d['construct_id']} contains at least one match of {n1} ({p1}) and at least "
                f"one match of {n2} ({p2}), both counted {_strand_text(d['strand_policy'])}, and the leftmost {n1} "
                f"match starts at a smaller coordinate than the leftmost {n2} match; otherwise 0 (0 if either "
                f"pattern is absent).")
    if k == "window":
        lo, hi = d["window"]
        return (f"{pid} = 1 iff construct {d['construct_id']} contains an exact match of {name} ({p}) "
                f"{_strand_text(d['strand_policy'])} lying entirely inside [{lo}, {hi}), i.e. start >= {lo} and "
                f"start + {len(p)} <= {hi}; otherwise 0.")
    if k == "spacing":
        lo, hi = d["spacing"]
        # position names p, q: construct ids are s1, s2, so s1/s2 as positions would be ambiguous
        return (f"{pid} = 1 iff construct {d['construct_id']} contains some match of {n1} ({p1}) starting at "
                f"position p and some match of {n2} ({p2}) starting at position q, both counted "
                f"{_strand_text(d['strand_policy'])}, with {lo} <= q - p <= {hi}; otherwise 0.")
    if k == "count_ge":
        return (f"{pid} = 1 iff construct {d['construct_id']} contains at least {d['min_count']} matches of {name} "
                f"({p}) {_strand_text(d['strand_policy'])}, counted by distinct start position (overlaps allowed; a "
                f"start matching on both strands counts once); otherwise 0.")
    if k == "cross_construct":
        c1, c2 = d["construct_ids"]
        if d["relation"] == "first_only":
            return (f"{pid} = 1 iff construct {c1} contains at least one exact match of {name} ({p}) "
                    f"{_strand_text(d['strand_policy'])} and construct {c2} contains none (same strand policy); "
                    f"otherwise 0.")
        return (f"{pid} = 1 iff both construct {c1} and construct {c2} contain at least one exact match of {name} "
                f"({p}) {_strand_text(d['strand_policy'])}; otherwise 0.")
    raise ValueError(f"unknown predicate kind {k!r}")


def _seq_for(constructs: Mapping[str, str], cid: Optional[str]) -> str:
    if cid is None:
        if len(constructs) != 1:
            raise ValueError("a predicate without construct_id requires exactly one construct")
        return next(iter(constructs.values()))
    return constructs[cid]


def extract_atom(atom_def: Mapping[str, Any], constructs: Mapping[str, str], construct_id: Optional[str] = None) -> int:
    """Reference detector: the 0/1 value of one predicate on the given constructs (construct_id -> DNA)."""
    k = atom_def["kind"]
    pol = atom_def.get("strand_policy", "forward")
    if k in ("presence", "exact_pattern_present"):
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        return int(bool(match_starts(s, atom_def["pattern"], pol)))
    if k == "orientation":
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        p = atom_def["pattern"]
        return int(bool(forward_starts(s, p)) and not reverse_starts(s, p))
    if k == "order":
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        a = match_starts(s, atom_def["pattern_1"], pol)
        b = match_starts(s, atom_def["pattern_2"], pol)
        return int(bool(a) and bool(b) and a[0] < b[0])
    if k == "window":
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        lo, hi = atom_def["window"]
        L = len(atom_def["pattern"])
        return int(any(lo <= x and x + L <= hi for x in match_starts(s, atom_def["pattern"], pol)))
    if k == "spacing":
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        lo, hi = atom_def["spacing"]
        a = match_starts(s, atom_def["pattern_1"], pol)
        b = match_starts(s, atom_def["pattern_2"], pol)
        return int(any(lo <= y - x <= hi for x in a for y in b))
    if k == "count_ge":
        s = _seq_for(constructs, atom_def.get("construct_id", construct_id))
        return int(len(match_starts(s, atom_def["pattern"], pol)) >= int(atom_def["min_count"]))
    if k == "cross_construct":
        c1, c2 = atom_def["construct_ids"]
        h1 = bool(match_starts(constructs[c1], atom_def["pattern"], pol))
        h2 = bool(match_starts(constructs[c2], atom_def["pattern"], pol))
        rel = atom_def["relation"]
        if rel == "first_only":
            return int(h1 and not h2)
        if rel == "both":
            return int(h1 and h2)
        raise ValueError(f"unknown cross_construct relation {rel!r}")
    raise ValueError(f"unknown predicate kind {k!r}")


def extract_all(predicate_definitions: Sequence[Mapping[str, Any]], constructs: Mapping[str, str],
                rule_graph: Optional[Mapping[str, Any]] = None) -> Dict[str, int]:
    """All predicate values. A definition without construct_id (spec 20.4 style) takes it from its predicate node."""
    node_cid: Dict[str, str] = {}
    for n in (rule_graph or {}).get("nodes", []):
        if n.get("op") == "predicate" and "construct_id" in n:
            node_cid[n["predicate_id"]] = n["construct_id"]
    return {d["predicate_id"]: extract_atom(d, constructs, node_cid.get(d["predicate_id"]))
            for d in predicate_definitions}


def rescan_edit(predicate_definitions: Sequence[Mapping[str, Any]], before: Mapping[str, str],
                after: Mapping[str, str], intended: Sequence[str] = (),
                library_patterns: Sequence[str] = ()) -> Dict[str, Any]:
    """Global rescan after a targeted edit (T-CTRL-02): re-extract every predicate from the full edited constructs and
    report which predicates changed, which changes were unintended, and (optionally) every library-pattern exact match
    that appeared or disappeared anywhere. ok = no unintended predicate change and every intended predicate flipped."""
    a0 = extract_all(predicate_definitions, before)
    a1 = extract_all(predicate_definitions, after)
    changed = sorted(p for p in a0 if a0[p] != a1[p])
    unintended = sorted(set(changed) - set(intended))
    missing = sorted(set(intended) - set(changed))
    m0, m1 = _match_set(before, library_patterns), _match_set(after, library_patterns)
    return {"changed": changed, "unintended": unintended, "intended_not_changed": missing,
            "matches_gained": sorted(m1 - m0), "matches_lost": sorted(m0 - m1),
            "ok": not unintended and not missing}


def _match_set(constructs: Mapping[str, str], patterns: Sequence[str]) -> set:
    out = set()
    for cid, seq in constructs.items():
        for p in patterns:
            out.update((cid, p, s, "+") for s in forward_starts(seq, p))
            out.update((cid, p, s, "-") for s in reverse_starts(seq, p))
    return out


# =============================================================================================== rule graphs

LEAF_OPS = ("predicate", "context")
GATE_OPS = ("and", "or", "not", "threshold", "wsum_ge")
WSUM_WEIGHTS = (-2, -1, 1, 2)


def _leaf_key(node: Mapping[str, Any]) -> Tuple[str, str]:
    return ("predicate", node["predicate_id"]) if node["op"] == "predicate" else ("context", node["field"])


def execute(rule_graph: Mapping[str, Any], atom_values: Mapping[str, Any],
            context: Mapping[str, Any]) -> Tuple[int, Dict[str, int]]:
    """Reference executor: (output, node_values) for a typed acyclic rule graph listed in topological order."""
    vals: Dict[str, int] = {}
    for node in rule_graph["nodes"]:
        nid, op = node["node_id"], node["op"]
        if nid in vals:
            raise ValueError(f"duplicate node_id {nid!r}")
        if op == "predicate":
            v = _bit(atom_values[node["predicate_id"]])
        elif op == "context":
            v = _bit(context[node["field"]])
        elif op == "const":
            v = _bit(node["value"])
        else:
            args = node["args"]
            for a in args:
                if a not in vals:
                    raise ValueError(f"node {nid!r} references {a!r} before it is defined")
            xs = [vals[a] for a in args]
            if op == "and":
                v = int(all(xs))
            elif op == "or":
                v = int(any(xs))
            elif op == "not":
                if len(xs) != 1:
                    raise ValueError("not takes exactly one argument")
                v = 1 - xs[0]
            elif op == "threshold":
                v = int(sum(xs) >= int(node["m"]))
            elif op == "wsum_ge":
                w = node["weights"]
                if len(w) != len(xs):
                    raise ValueError("wsum_ge weights/args length mismatch")
                v = int(sum(int(a) * b for a, b in zip(w, xs)) >= int(node["k"]))
            else:
                raise ValueError(f"unknown op {op!r}")
        vals[nid] = v
    out = rule_graph["output_node"]
    if out not in vals:
        raise ValueError(f"output_node {out!r} is not a node")
    return vals[out], vals


def validate_rule_graph(rule_graph: Mapping[str, Any], predicate_ids: Optional[Sequence[str]] = None,
                        context_fields: Optional[Sequence[str]] = None, strict: bool = True) -> List[str]:
    """Schema check; strict = the public C_grounded contract (literal negation only, weights in {-2,-1,1,2},
    threshold 1<=m<=n, every node reachable from the output)."""
    errs: List[str] = []
    nodes = rule_graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return ["rule_graph.nodes must be a non-empty list"]
    seen: Dict[str, Mapping[str, Any]] = {}
    for n in nodes:
        nid, op = n.get("node_id"), n.get("op")
        if not isinstance(nid, str) or nid in seen:
            errs.append(f"bad or duplicate node_id {nid!r}")
            continue
        if op == "predicate":
            if predicate_ids is not None and n.get("predicate_id") not in predicate_ids:
                errs.append(f"{nid}: undeclared predicate {n.get('predicate_id')!r}")
        elif op == "context":
            if context_fields is not None and n.get("field") not in context_fields:
                errs.append(f"{nid}: undeclared context field {n.get('field')!r}")
        elif op in GATE_OPS:
            args = n.get("args")
            if not isinstance(args, list) or any(a not in seen for a in args):
                errs.append(f"{nid}: args must reference earlier nodes")
                seen[nid] = n
                continue
            if op == "not":
                if len(args) != 1:
                    errs.append(f"{nid}: not takes one argument")
                elif strict and seen[args[0]].get("op") not in LEAF_OPS:
                    errs.append(f"{nid}: not must apply to a predicate/context leaf (literal negation)")
            elif op in ("and", "or") and len(args) < 2:
                errs.append(f"{nid}: {op} needs >= 2 args")
            elif op == "threshold":
                m = n.get("m")
                if len(args) < 2 or not isinstance(m, int) or not (1 <= m <= len(args)):
                    errs.append(f"{nid}: threshold needs >= 2 args and 1 <= m <= n")
            elif op == "wsum_ge":
                w, k = n.get("weights"), n.get("k")
                if not isinstance(w, list) or len(w) != len(args) or not isinstance(k, int):
                    errs.append(f"{nid}: wsum_ge needs weights (one per arg) and integer k")
                elif strict and any(x not in WSUM_WEIGHTS for x in w):
                    errs.append(f"{nid}: wsum_ge weights must be in {{-2,-1,1,2}}")
        else:
            errs.append(f"{nid}: unknown op {op!r}")
        seen[nid] = n
    out = rule_graph.get("output_node")
    if out not in seen:
        errs.append(f"output_node {out!r} is not a node")
    elif strict and not errs:
        reach, stack = set(), [out]
        while stack:
            x = stack.pop()
            if x in reach:
                continue
            reach.add(x)
            stack.extend(seen[x].get("args", []))
        if reach != set(seen):
            errs.append(f"unreachable nodes {sorted(set(seen) - reach)}")
    return errs


def graph_leaves(rule_graph: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Distinct leaves reachable from the output, in node order."""
    nodes = {n["node_id"]: n for n in rule_graph["nodes"]}
    reach, stack = set(), [rule_graph["output_node"]]
    while stack:
        x = stack.pop()
        if x not in reach:
            reach.add(x)
            stack.extend(nodes[x].get("args", []))
    out: List[Tuple[str, str]] = []
    for n in rule_graph["nodes"]:
        if n["node_id"] in reach and n["op"] in LEAF_OPS and _leaf_key(n) not in out:
            out.append(_leaf_key(n))
    return out


def _eval_vectorized(rule_graph: Mapping[str, Any], arrays: Mapping[Tuple[str, str], np.ndarray], size: int) -> np.ndarray:
    vals: Dict[str, np.ndarray] = {}
    for n in rule_graph["nodes"]:
        op = n["op"]
        if op in LEAF_OPS:
            v = arrays[_leaf_key(n)]
        elif op == "const":
            v = np.full(size, _bit(n["value"]), dtype=np.int64)
        else:
            xs = [vals[a] for a in n["args"]]
            if op == "and":
                v = np.logical_and.reduce(xs).astype(np.int64)
            elif op == "or":
                v = np.logical_or.reduce(xs).astype(np.int64)
            elif op == "not":
                v = 1 - xs[0]
            elif op == "threshold":
                v = (np.sum(xs, axis=0) >= int(n["m"])).astype(np.int64)
            elif op == "wsum_ge":
                v = (np.sum([int(w) * x for w, x in zip(n["weights"], xs)], axis=0) >= int(n["k"])).astype(np.int64)
            else:
                raise ValueError(f"unknown op {op!r}")
        vals[n["node_id"]] = v
    return vals[rule_graph["output_node"]].astype(np.uint8)


def truth_table(rule_graph: Mapping[str, Any],
                leaves: Optional[Sequence[Tuple[str, str]]] = None) -> Tuple[List[Tuple[str, str]], np.ndarray]:
    """(leaves, tt): tt[idx] = output when leaf i has value (idx >> i) & 1."""
    leaves = list(leaves) if leaves is not None else graph_leaves(rule_graph)
    n = len(leaves)
    if n > 16:
        raise ValueError("too many leaves for a truth table")
    idx = np.arange(1 << n)
    arrays = {leaf: ((idx >> i) & 1).astype(np.int64) for i, leaf in enumerate(leaves)}
    return leaves, _eval_vectorized(rule_graph, arrays, 1 << n)


def _support(tt: np.ndarray, n: int) -> Tuple[np.ndarray, List[int]]:
    """Drop variables the function does not depend on; returns (reduced tt, kept variable indices)."""
    keep = []
    idx = np.arange(1 << n)
    for i in range(n):
        if np.any(tt != tt[idx ^ (1 << i)]):
            keep.append(i)
    if len(keep) == n:
        return tt, keep
    m = len(keep)
    new = np.zeros(1 << m, dtype=np.uint8)
    for j in range(1 << m):
        old = sum(((j >> t) & 1) << keep[t] for t in range(m))
        new[j] = tt[old]
    return new, keep


_PERM_MAPS: Dict[int, np.ndarray] = {}
_CANON_CACHE: Dict[Tuple[int, bytes, bool], str] = {}


def _perm_maps(n: int) -> np.ndarray:
    if n not in _PERM_MAPS:
        idx = np.arange(1 << n)
        perms = list(itertools.permutations(range(n)))
        M = np.zeros((len(perms), 1 << n), dtype=np.int64)
        for r, pi in enumerate(perms):
            old = np.zeros(1 << n, dtype=np.int64)
            for t in range(n):
                old |= ((idx >> t) & 1) << pi[t]
            M[r] = old
        _PERM_MAPS[n] = M
    return _PERM_MAPS[n]


def _canonical_tt(tt: np.ndarray, n: int, negations: bool) -> str:
    key = (n, tt.tobytes(), negations)
    hit = _CANON_CACHE.get(key)
    if hit is not None:
        return hit
    if n > (6 if negations else 7):
        raise ValueError(f"canonical signature supports <= {6 if negations else 7} essential leaves")
    if n == 0:
        res = f"{'NP' if negations else 'P'}0:{int(tt[0])}"
        _CANON_CACHE[key] = res
        return res
    M = _perm_maps(n)
    idx = np.arange(1 << n)
    masks = np.arange(1 << n) if negations else np.array([0])
    rows = tt[M[:, idx[None, :] ^ masks[:, None]]]          # (n!, n_masks, 2^n)
    rows = rows.reshape(-1, 1 << n)
    packed = np.packbits(rows, axis=1, bitorder="little")   # (R, nbytes)
    nb = packed.shape[1]
    if nb <= 8:
        pad = np.zeros((packed.shape[0], 8), dtype=np.uint8)
        pad[:, :nb] = packed
        vals = pad.view(">u8").ravel()                       # big-endian: integer order == byte lexicographic
        best = pad[int(np.argmin(vals)), :nb]
    else:
        order = np.lexsort(packed.T[::-1])
        best = packed[order[0]]
    res = f"{'NP' if negations else 'P'}{n}:{best.tobytes().hex()}"
    _CANON_CACHE[key] = res
    return res


def truth_table_signature(rule_graph: Mapping[str, Any]) -> str:
    """Permutation-canonical truth table over the essential leaves ('P<n>:<hex>'). Renamed leaves, reordered or
    associatively regrouped args, duplicated args, double negations and isomorphic graphs share a signature."""
    leaves, tt = truth_table(rule_graph)
    red, keep = _support(tt, len(leaves))
    return _canonical_tt(red, len(keep), negations=False)


def np_signature(rule_graph: Mapping[str, Any]) -> str:
    """Canonical truth table under input permutation AND input negation ('NP<n>:<hex>'): the holdout unit, so
    held-out classes are not literal-polarity variants of training classes."""
    leaves, tt = truth_table(rule_graph)
    red, keep = _support(tt, len(leaves))
    return _canonical_tt(red, len(keep), negations=True)


def essential_leaves(rule_graph: Mapping[str, Any]) -> List[str]:
    """Leaves whose flip changes the output for at least one assignment of the other leaves."""
    leaves, tt = truth_table(rule_graph)
    _, keep = _support(tt, len(leaves))
    return [leaves[i][1] for i in keep]


# ---- simplification -----------------------------------------------------------------------------------------

def _ekey(e: Any) -> str:
    return json.dumps(e, separators=(",", ":"))


def _to_expr(rule_graph: Mapping[str, Any]) -> Any:
    nodes = {n["node_id"]: n for n in rule_graph["nodes"]}
    memo: Dict[str, Any] = {}

    def build(nid: str) -> Any:
        if nid in memo:
            return memo[nid]
        n = nodes[nid]
        op = n["op"]
        if op == "predicate":
            e: Any = ("pred", n["predicate_id"])
        elif op == "context":
            e = ("ctx", n["field"])
        elif op == "const":
            e = ("const", _bit(n["value"]))
        elif op == "not":
            e = ("not", build(n["args"][0]))
        elif op in ("and", "or"):
            e = (op, tuple(build(a) for a in n["args"]))
        elif op == "threshold":
            e = ("threshold", int(n["m"]), tuple(build(a) for a in n["args"]))
        elif op == "wsum_ge":
            e = ("wsum_ge", int(n["k"]), tuple((int(w), build(a)) for w, a in zip(n["weights"], n["args"])))
        else:
            raise ValueError(f"unknown op {op!r}")
        memo[nid] = e
        return e

    return build(rule_graph["output_node"])


def _simp(e: Any) -> Any:
    t = e[0]
    if t in ("pred", "ctx", "const"):
        return e
    if t == "not":
        x = _simp(e[1])
        if x[0] == "const":
            return ("const", 1 - x[1])
        if x[0] == "not":
            return x[1]
        return ("not", x)
    if t in ("and", "or"):
        ident, absorb = (1, 0) if t == "and" else (0, 1)
        flat: List[Any] = []
        for a in e[1]:
            s = _simp(a)
            flat.extend(s[1] if s[0] == t else [s])
        out, seen = [], set()
        for a in flat:
            if a[0] == "const":
                if a[1] == absorb:
                    return ("const", absorb)
                continue
            k = _ekey(a)
            if k not in seen:
                seen.add(k)
                out.append(a)
        for a in out:
            if a[0] == "not" and _ekey(a[1]) in seen:
                return ("const", absorb)                   # x and not x / x or not x
        if not out:
            return ("const", ident)
        if len(out) == 1:
            return out[0]
        return (t, tuple(sorted(out, key=_ekey)))
    if t == "threshold":
        m, args = e[1], []
        for a in e[2]:
            s = _simp(a)
            if s[0] == "const":
                m -= s[1]
            else:
                args.append(s)
        if m <= 0:
            return ("const", 1)
        if m > len(args):
            return ("const", 0)
        if m == 1:
            return _simp(("or", tuple(args)))
        if m == len(args):
            return _simp(("and", tuple(args)))
        return ("threshold", m, tuple(sorted(args, key=_ekey)))
    if t == "wsum_ge":
        k, acc = e[1], {}
        for w, a in e[2]:
            s = _simp(a)
            if s[0] == "const":
                k -= w * s[1]
                continue
            kk = _ekey(s)
            if kk in acc:
                acc[kk][0] += w
            else:
                acc[kk] = [w, s]
        terms = [(w, s) for w, s in acc.values() if w != 0]
        lo = sum(w for w, _ in terms if w < 0)
        hi = sum(w for w, _ in terms if w > 0)
        if lo >= k:
            return ("const", 1)
        if hi < k:
            return ("const", 0)
        if all(w == 1 for w, _ in terms):
            return _simp(("threshold", k, tuple(s for _, s in terms)))
        return ("wsum_ge", k, tuple(sorted(terms, key=lambda ws: (_ekey(ws[1]), ws[0]))))
    raise ValueError(f"unknown expression {t!r}")


def _expr_to_graph(e: Any) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    ids: Dict[str, str] = {}

    def emit(x: Any) -> str:
        k = _ekey(x)
        if k in ids:
            return ids[k]
        t = x[0]
        if t == "pred":
            body: Dict[str, Any] = {"op": "predicate", "predicate_id": x[1]}
        elif t == "ctx":
            body = {"op": "context", "field": x[1]}
        elif t == "const":
            body = {"op": "const", "value": int(x[1])}
        elif t == "not":
            body = {"op": "not", "args": [emit(x[1])]}
        elif t in ("and", "or"):
            body = {"op": t, "args": [emit(a) for a in x[1]]}
        elif t == "threshold":
            body = {"op": "threshold", "args": [emit(a) for a in x[2]], "m": int(x[1])}
        else:
            body = {"op": "wsum_ge", "args": [emit(a) for _, a in x[2]], "weights": [int(w) for w, _ in x[2]],
                    "k": int(x[1])}
        nid = f"s{len(nodes) + 1}"
        nodes.append({"node_id": nid, **body})
        ids[k] = nid
        return nid

    out = emit(e)
    return {"nodes": nodes, "output_node": out}


def simplify(rule_graph: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonical simplified graph: constant folding, double-negation removal, flattening of nested and/or, deduplication
    of identical and/or args, x and not x folding, degenerate threshold/wsum_ge rewriting, canonical arg order and
    hash-consed shared subexpressions. Semantics are preserved exactly."""
    return _expr_to_graph(_simp(_to_expr(rule_graph)))


def _expr_str(e: Any) -> str:
    t = e[0]
    if t in ("pred", "ctx"):
        return e[1]
    if t == "const":
        return str(e[1])
    if t == "not":
        return f"not({_expr_str(e[1])})"
    if t in ("and", "or"):
        return f"{t}({','.join(_expr_str(a) for a in e[1])})"
    if t == "threshold":
        return f"atleast{e[1]}({','.join(_expr_str(a) for a in e[2])})"
    return f"wsum_ge{e[1]}({','.join(f'{w:+d}*{_expr_str(a)}' for w, a in e[2])})"


def expression_string(rule_graph: Mapping[str, Any]) -> str:
    return _expr_str(_to_expr(rule_graph))


def graph_depth(rule_graph: Mapping[str, Any]) -> int:
    """Syntactic depth: leaves 0; a literal negation not(leaf) adds nothing; every other gate adds one level."""
    nodes = {n["node_id"]: n for n in rule_graph["nodes"]}
    memo: Dict[str, int] = {}

    def d(nid: str) -> int:
        if nid in memo:
            return memo[nid]
        n = nodes[nid]
        op = n["op"]
        if op in ("predicate", "context", "const"):
            r = 0
        elif op == "not":
            r = 0 if nodes[n["args"][0]]["op"] in LEAF_OPS else 1 + d(n["args"][0])
        else:
            r = 1 + max(d(a) for a in n["args"])
        memo[nid] = r
        return r

    return d(rule_graph["output_node"])


def operator_counts(rule_graph: Mapping[str, Any]) -> Dict[str, int]:
    c = {op: 0 for op in GATE_OPS}
    for n in rule_graph["nodes"]:
        if n["op"] in c:
            c[n["op"]] += 1
    return c


def structure_summary(rule_graph: Mapping[str, Any]) -> Dict[str, Any]:
    """Structure record: signature, depths, leaves, essential leaves, operators, simplified expression."""
    simp = simplify(rule_graph)
    oc = operator_counts(rule_graph)
    return {"signature": truth_table_signature(rule_graph), "np_signature": np_signature(rule_graph),
            "depth_syntactic": graph_depth(rule_graph), "depth_simplified": graph_depth(simp),
            "n_leaves": len(graph_leaves(rule_graph)), "essential_leaves": essential_leaves(rule_graph),
            "operators": sorted(op for op, v in oc.items() if v), "operator_counts": oc,
            "simplified_expression": expression_string(simp)}


# =============================================================================================== structure generator

def _wsum_ok(w: Sequence[int], kk: int) -> bool:
    xs = np.array(list(itertools.product((0, 1), repeat=len(w))), dtype=np.int64)
    wv = np.array(w, dtype=np.int64)
    f = xs @ wv >= kk
    if f.all() or not f.any():
        return False
    for i in range(len(w)):
        fl = xs.copy()
        fl[:, i] ^= 1
        if np.array_equal(f, fl @ wv >= kk):
            return False                                   # inessential argument
    z = np.where(wv > 0, xs, 1 - xs).sum(axis=1)           # polarity-normalised literal count
    return any(len(set(f[z == c].tolist())) > 1 for c in np.unique(z))   # not a symmetric (threshold) function


def _sample_wsum(k: int, rng: np.random.Generator, tries: int = 300) -> Optional[Tuple[List[int], int]]:
    for _ in range(tries):
        w = [int(_pick(rng, WSUM_WEIGHTS)) for _ in range(k)]
        if len({abs(x) for x in w}) < 2:
            continue
        lo = sum(x for x in w if x < 0)
        hi = sum(x for x in w if x > 0)
        kk = int(rng.integers(lo + 1, hi + 1))
        if _wsum_ok(w, kk):
            return w, kk
    return None


def _gen_tree(depth: int, n_leaves: int, rng: np.random.Generator, parent_op: Optional[str] = None,
              is_root: bool = True, tries: int = 60) -> Optional[Dict[str, Any]]:
    """Read-once gate tree of exact syntactic depth with exactly n_leaves leaves and no cosmetic structure: no and/or
    directly under the same op, threshold 2<=m<=n-1 with n>=3, non-symmetric wsum_ge with every arg essential, a
    depth-1 root is threshold/wsum_ge (a flat and/or cannot host E1, E2 and E3 under the same assignment)."""
    if depth == 0:
        return {"t": "leaf"} if n_leaves == 1 else None
    for _ in range(tries):
        ops = ["threshold", "wsum_ge"] if (depth == 1 and is_root) else ["and", "or", "threshold", "wsum_ge"]
        if parent_op in ("and", "or"):
            ops = [o for o in ops if o != parent_op]
        op = _pick(rng, ops)
        kmin = 3 if op in ("threshold", "wsum_ge") else 2
        if depth == 1:
            k = n_leaves
            if k < kmin:
                continue
            cd = [0] * k
        else:
            kmax = min(4, n_leaves - depth + 1)
            if kmax < kmin:
                continue
            k = int(rng.integers(kmin, kmax + 1))
            cd = [depth - 1] + [int(rng.integers(0, depth)) for _ in range(k - 1)]
        mins = [1 if d == 0 else d + 1 for d in cd]
        extra = n_leaves - sum(mins)
        grow = [i for i, d in enumerate(cd) if d >= 1]
        if extra < 0 or (extra and not grow):
            continue
        alloc = list(mins)
        for _ in range(extra):
            alloc[grow[int(rng.integers(len(grow)))]] += 1
        kids = [_gen_tree(d, nl, rng, op, False) for d, nl in zip(cd, alloc)]
        if any(c is None for c in kids):
            continue
        kids = _shuffled(rng, kids)
        g: Dict[str, Any] = {"t": "gate", "op": op, "children": kids}
        if op == "threshold":
            g["m"] = int(rng.integers(2, k))
        elif op == "wsum_ge":
            par = _sample_wsum(k, rng)
            if par is None:
                continue
            g["weights"], g["k"] = par
        return g
    return None


def _tree_leaves(tree: Dict[str, Any]) -> List[Dict[str, Any]]:
    if tree["t"] == "leaf":
        return [tree]
    return [x for c in tree["children"] for x in _tree_leaves(c)]


def _decorate(tree: Dict[str, Any], n_ctx: int, rng: np.random.Generator) -> Dict[str, Any]:
    """Assign leaf types (n_ctx context leaves), names (a1.. / gate_1..) and random literal polarity."""
    tree = copy.deepcopy(tree)
    leaves = _tree_leaves(tree)
    ctx_pos = set(_shuffled(rng, range(len(leaves)))[:n_ctx])
    atoms = [i for i in range(len(leaves)) if i not in ctx_pos]
    anames = _shuffled(rng, [f"a{j + 1}" for j in range(len(atoms))])
    cnames = _shuffled(rng, [f"gate_{j + 1}" for j in range(n_ctx)])
    ai = ci = 0
    for i, lf in enumerate(leaves):
        if i in ctx_pos:
            lf.update(type="context", name=cnames[ci])
            ci += 1
        else:
            lf.update(type="atom", name=anames[ai])
            ai += 1
        lf["neg"] = bool(rng.random() < 0.5)
    return tree


def _tree_to_graph(tree: Dict[str, Any]) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []

    def emit(x: Dict[str, Any]) -> str:
        if x["t"] == "leaf":
            nid = f"n{len(nodes) + 1}"
            if x["type"] == "atom":
                nodes.append({"node_id": nid, "op": "predicate", "predicate_id": x["name"]})
            else:
                nodes.append({"node_id": nid, "op": "context", "field": x["name"]})
            if x["neg"]:
                nid2 = f"n{len(nodes) + 1}"
                nodes.append({"node_id": nid2, "op": "not", "args": [nid]})
                return nid2
            return nid
        args = [emit(c) for c in x["children"]]
        nid = f"n{len(nodes) + 1}"
        node: Dict[str, Any] = {"node_id": nid, "op": x["op"], "args": args}
        if x["op"] == "threshold":
            node["m"] = int(x["m"])
        elif x["op"] == "wsum_ge":
            node["weights"] = [int(w) for w in x["weights"]]
            node["k"] = int(x["k"])
        nodes.append(node)
        return nid

    out = emit(tree)
    return {"nodes": nodes, "output_node": out}


def _toggle_leaf(tree: Dict[str, Any], name: str) -> Dict[str, Any]:
    t2 = copy.deepcopy(tree)
    for lf in _tree_leaves(t2):
        if lf["name"] == name:
            lf["neg"] = not lf["neg"]
    return t2


def _leaf_parent_ops(tree: Dict[str, Any]) -> Dict[str, Tuple[str, bool]]:
    out: Dict[str, Tuple[str, bool]] = {}

    def walk(x: Dict[str, Any]) -> None:
        for c in x["children"]:
            if c["t"] == "leaf":
                out[c["name"]] = (x["op"], c["neg"])
            else:
                walk(c)

    walk(tree)
    return out


def _kind_op_combos(tree: Dict[str, Any], kinds: Mapping[str, str]) -> List[Tuple[str, str]]:
    combos = set()
    for name, (pop, neg) in _leaf_parent_ops(tree).items():
        if name in kinds:
            combos.add((kinds[name], pop))
            if neg:
                combos.add((kinds[name], "not"))
    return sorted(combos)


# =============================================================================================== twin LP

def _twin_lp(tt: np.ndarray, atom_bits: Sequence[int], ctx_bits: Sequence[int],
             designs: Sequence[Tuple[Tuple[int, ...], str, np.ndarray]], cap: float) -> Optional[Dict[str, Any]]:
    """Distribution over twin configurations for one structure instance.

    A key = (context assignment, E2 toggled leaf, number of true atoms, E1 edit direction, E3 edit direction) is
    shared by the output-0 and output-1 twin of a pair; within a key each twin draws its own atom assignment. The LP
    picks the distribution minimising max_i |P(atom_i=1 | y=1) - P(atom_i=1 | y=0)| subject to: equal key mass for the
    two twins, P(E1 direction = +1) = 0.5 when both directions are feasible, and no configuration holding more than
    `cap` of its side (diversity). designs: [(context assignment, toggled leaf name, sibling truth table)]."""
    n_at = len(atom_bits)
    configs: Dict[int, Dict[Tuple, Dict[Tuple[int, ...], List[Tuple[int, int]]]]] = {0: {}, 1: {}}
    for cv, leaf, sib_tt in designs:
        base = sum(int(v) << b for v, b in zip(cv, ctx_bits))
        for av in itertools.product((0, 1), repeat=n_at):
            idx = base + sum(v << b for v, b in zip(av, atom_bits))
            y = int(tt[idx])
            if int(sib_tt[idx]) == y:
                continue
            e1 = [i for i in range(n_at) if int(tt[idx ^ (1 << atom_bits[i])]) != y]
            e3 = [j for j in range(n_at) if int(tt[idx ^ (1 << atom_bits[j])]) == y]
            for i in e1:
                d1 = 1 if av[i] == 0 else -1
                for j in e3:
                    d3 = 1 if av[j] == 0 else -1
                    configs[y].setdefault((tuple(cv), leaf, sum(av), d1, d3), {}).setdefault(av, []).append((i, j))
    keys = sorted(set(configs[0]) & set(configs[1]))
    if not keys:
        return None
    var = [(y, key, av) for y in (0, 1) for key in keys for av in sorted(configs[y][key])]
    nv = len(var) + 1
    n_side = [sum(1 for v in var if v[0] == y) for y in (0, 1)]
    from scipy.optimize import linprog  # lazy: only the builder needs scipy
    from scipy.sparse import csr_matrix
    c = np.zeros(nv)
    c[-1] = 1.0
    A_ub = np.zeros((2 * n_at, nv))
    for j, (y, _, av) in enumerate(var):
        for i in range(n_at):
            s = av[i] if y == 1 else -av[i]
            A_ub[2 * i, j] = s
            A_ub[2 * i + 1, j] = -s
    A_ub[:, -1] = -1.0
    kidx = {k: i for i, k in enumerate(keys)}
    d1_signs = {k[3] for k in keys}
    n_eq = len(keys) + 1 + (1 if len(d1_signs) == 2 else 0)
    A_eq = np.zeros((n_eq, nv))
    b_eq = np.zeros(n_eq)
    for j, (y, key, _) in enumerate(var):
        A_eq[kidx[key], j] = 1.0 if y == 0 else -1.0
        if y == 0:
            A_eq[len(keys), j] = 1.0
            if len(d1_signs) == 2 and key[3] == 1:
                A_eq[len(keys) + 1, j] = 1.0
    b_eq[len(keys)] = 1.0
    if len(d1_signs) == 2:
        b_eq[len(keys) + 1] = 0.5
    caps = [max(cap, 1.0 / max(1, n_side[y])) for y in (0, 1)]
    bounds = [(0.0, caps[v[0]]) for v in var] + [(0.0, None)]
    res = linprog(c, A_ub=csr_matrix(A_ub), b_ub=np.zeros(2 * n_at), A_eq=csr_matrix(A_eq), b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = np.clip(res.x[:-1], 0.0, None)
    probs = {v: float(p) for v, p in zip(var, x) if p > 1e-9}
    return {"t": float(res.x[-1]), "probs": probs, "configs": configs, "keys": keys}


def _sample_twin(lp: Mapping[str, Any], rng: np.random.Generator,
                 delta1: Optional[int] = None) -> Tuple[Tuple, Dict[int, Tuple]]:
    """Draw (key, {y: (atom assignment, E1 atom index, E3 atom index)}); conditioning on the scheduled E1 direction
    keeps the corpus-level mixture equal to the LP distribution (the LP fixes P(direction=+1)=0.5)."""
    probs = lp["probs"]
    q: Dict[Tuple, float] = {}
    for (y, key, av), p in probs.items():
        if y == 0:
            q[key] = q.get(key, 0.0) + p
    keys = sorted(q)
    if delta1 is not None and any(k[3] == delta1 for k in keys):
        keys = [k for k in keys if k[3] == delta1]
    w = np.array([q[k] for k in keys])
    key = keys[int(rng.choice(len(keys), p=w / w.sum()))]
    out: Dict[int, Tuple] = {}
    for y in (0, 1):
        cands = sorted((av, p) for (yy, kk, av), p in probs.items() if yy == y and kk == key)
        if not cands:                                       # numerical corner: fall back to uniform within the key
            cands = [(av, 1.0) for av in sorted(lp["configs"][y][key])]
        pw = np.array([p for _, p in cands])
        av = cands[int(rng.choice(len(cands), p=pw / pw.sum()))][0]
        opts = lp["configs"][y][key][av]
        i1, i3 = opts[int(rng.integers(len(opts)))]
        out[y] = (av, i1, i3)
    return key, out


# =============================================================================================== DNA realization

def _oriented(p: str, strand: str) -> str:
    return p if strand == "+" else revcomp(p)


class _Lib:
    def __init__(self, library: Mapping[str, Any]):
        self.patterns = list(library["patterns"])
        self.by_iupac = {p["iupac"]: p for p in self.patterns}
        self.by_id = {p["pattern_id"]: p for p in self.patterns}
        self.iupacs = [p["iupac"] for p in self.patterns]
        self.pool = {kind: [p for p in self.patterns if p["kind"] == kind] for kind in ("real", "neutral")}


def _true_seq(p: str, strand: str, rng: np.random.Generator, forbid_other_strand: bool) -> Optional[str]:
    op, other = _oriented(p, strand), _oriented(p, "-" if strand == "+" else "+")
    for _ in range(40):
        s = "".join(IUPAC[c][int(rng.integers(len(IUPAC[c])))] for c in op)
        if forbid_other_strand and iupac_mismatches(s, other) == 0:
            continue
        return s
    return None


def _decoy_seq(p: str, strand: str, h: int, rng: np.random.Generator) -> Optional[Tuple[str, List[int]]]:
    op = _oriented(p, strand)
    cand = [t for t, c in enumerate(op) if c != "N"]
    for _ in range(40):
        s = [IUPAC[c][int(rng.integers(len(IUPAC[c])))] for c in op]
        pos = sorted(int(x) for x in rng.choice(cand, size=h, replace=False))
        for t in pos:
            alt = [b for b in _BASES if b not in IUPAC[op[t]]]
            s[t] = alt[int(rng.integers(len(alt)))]
        s = "".join(s)
        if iupac_mismatches(s, p) == 0 or iupac_mismatches(s, revcomp(p)) == 0:
            continue
        return s, pos
    return None


def _elem(p: str, strand: str, decoy: bool, h: int = 0, cid: str = "s1", atom: Optional[str] = None,
          role: Optional[str] = None, avoid_other: bool = False) -> Dict[str, Any]:
    return {"iupac": p, "strand": strand, "decoy": decoy, "h": h, "construct_id": cid, "atom": atom, "role": role,
            "avoid_other": avoid_other}


def _style_options(d: Mapping[str, Any], value: int, need_flip_to_1: bool,
                   lib: _Lib) -> List[Tuple[str, float, bool]]:
    """(style, weight, flippable 0->1 with a single-construct <=2 bp edit) for an atom value."""
    k = d["kind"]
    if value == 1:
        return [("true", 1.0, True)]
    if k == "presence":
        o = [("decoy", 0.6, True)]
        if d["strand_policy"] == "forward" and not lib.by_iupac[d["pattern"]]["palindromic"]:
            o.append(("wrong_strand", 0.4, False))
    elif k == "orientation":
        o = [("reverse", 0.6, True), ("absent", 0.4, True)]
    elif k == "order":
        o = [("reversed", 0.5, False), ("decoy_first", 0.25, True), ("decoy_second", 0.25, True)]
    elif k == "window":
        o = [("outside", 0.5, False), ("decoy_inside", 0.5, True)]
    elif k == "spacing":
        o = [("wrong_spacing", 0.5, False), ("decoy", 0.5, True)]
    elif k == "count_ge":
        o = [("short", 1.0, True)]
    elif k == "cross_construct":
        if d["relation"] == "first_only":
            o = [("both", 0.4, True), ("neither", 0.3, True), ("second_only", 0.3, False)]
        else:
            o = [("first_only", 0.35, True), ("second_only", 0.35, True), ("neither", 0.3, False)]
    else:
        raise ValueError(k)
    if need_flip_to_1:
        o = [x for x in o if x[2]]
    return o


def _atom_groups(d: Mapping[str, Any], value: int, style: str, flip_target: bool, rng: np.random.Generator,
                 p_h1: float, gap: int) -> List[Dict[str, Any]]:
    """Placement groups (elements + positional constraint) realising one atom value in one style."""
    k, pid = d["kind"], d["predicate_id"]
    pol = d.get("strand_policy", "forward")

    def st() -> str:
        return "+" if pol == "forward" else _pick(rng, ["+", "-"])

    def hD() -> int:
        return 1 if rng.random() < p_h1 else 2

    def G(elems: List[Dict[str, Any]], constraint: Optional[Tuple] = None) -> Dict[str, Any]:
        return {"elems": elems, "constraint": constraint}

    if k == "cross_construct":
        c1, c2 = d["construct_ids"]
        p = d["pattern"]
        T1, T2 = _elem(p, st(), False, cid=c1, atom=pid, role="first"), _elem(p, st(), False, cid=c2, atom=pid,
                                                                              role="second")
        D1, D2 = (_elem(p, st(), True, hD(), cid=c1, atom=pid, role="first"),
                  _elem(p, st(), True, hD(), cid=c2, atom=pid, role="second"))
        rel = d["relation"]
        pick = {("first_only", "true"): (T1, D2), ("first_only", "both"): (T1, T2),
                ("first_only", "neither"): (D1, D2), ("first_only", "second_only"): (D1, T2),
                ("both", "true"): (T1, T2), ("both", "first_only"): (T1, D2), ("both", "second_only"): (D1, T2),
                ("both", "neither"): (D1, D2)}[(rel, style)]
        return [G([pick[0]]), G([pick[1]])]
    cid = d["construct_id"]
    if k == "presence":
        p = d["pattern"]
        if style == "true":
            return [G([_elem(p, st(), False, cid=cid, atom=pid)])]
        if style == "decoy":
            return [G([_elem(p, st(), True, hD(), cid=cid, atom=pid)])]
        return [G([_elem(p, "-", False, cid=cid, atom=pid, avoid_other=True)])]          # wrong_strand
    if k == "orientation":
        p = d["pattern"]
        if style == "true":
            return [G([_elem(p, "+", False, cid=cid, atom=pid, role="fwd", avoid_other=True)]),
                    G([_elem(p, "-", True, hD(), cid=cid, atom=pid, role="rev")])]
        if style == "reverse":
            return [G([_elem(p, "-", False, cid=cid, atom=pid, role="rev", avoid_other=True)]),
                    G([_elem(p, "+", True, 1 if flip_target else hD(), cid=cid, atom=pid, role="fwd")])]
        return [G([_elem(p, "+", True, hD(), cid=cid, atom=pid, role="fwd")]),
                G([_elem(p, "-", True, hD(), cid=cid, atom=pid, role="rev")])]                # absent
    if k == "order":
        p1, p2 = d["pattern_1"], d["pattern_2"]
        a = _elem(p1, st(), style == "decoy_first", hD() if style == "decoy_first" else 0, cid=cid, atom=pid,
                  role="first")
        b = _elem(p2, st(), style == "decoy_second", hD() if style == "decoy_second" else 0, cid=cid, atom=pid,
                  role="second")
        return [G([b, a] if style == "reversed" else [a, b], ("before",))]
    if k == "window":
        p = d["pattern"]
        lo, hi = d["window"]
        if style == "true":
            return [G([_elem(p, st(), False, cid=cid, atom=pid)], ("inside", lo, hi))]
        if style == "decoy_inside":
            return [G([_elem(p, st(), True, hD(), cid=cid, atom=pid)], ("inside", lo, hi))]
        return [G([_elem(p, st(), False, cid=cid, atom=pid)], ("outside", lo, hi))]
    if k == "spacing":
        p1, p2 = d["pattern_1"], d["pattern_2"]
        lo, hi = d["spacing"]
        L1, L2 = len(p1), len(p2)
        if style in ("true", "decoy"):
            dd = int(rng.integers(lo, hi + 1))
            dec = (-1 if style == "true" else int(rng.integers(2)))
            a = _elem(p1, st(), dec == 0, hD() if dec == 0 else 0, cid=cid, atom=pid, role="first")
            b = _elem(p2, st(), dec == 1, hD() if dec == 1 else 0, cid=cid, atom=pid, role="second")
            return [G([a, b], ("offset", dd))]
        cands = [x for x in list(range(lo - 6, lo)) + list(range(hi + 1, hi + 7)) if x >= L1 + gap]
        if rng.random() < 0.3 or not cands:
            dd = -int(rng.integers(max(lo, L2 + gap), max(hi, L2 + gap) + 1))   # second pattern upstream
        else:
            dd = int(_pick(rng, cands))
        return [G([_elem(p1, st(), False, cid=cid, atom=pid, role="first"),
                   _elem(p2, st(), False, cid=cid, atom=pid, role="second")], ("offset", dd))]
    if k == "count_ge":
        p, m = d["pattern"], int(d["min_count"])
        n_true = m if style == "true" else m - 1
        return [G([_elem(p, st(), False, cid=cid, atom=pid, role=f"copy{j}")]) for j in range(n_true)] + \
               ([] if style == "true" else [G([_elem(p, st(), True, hD(), cid=cid, atom=pid, role="copy_decoy")])])
    raise ValueError(k)


def _propose(g: Dict[str, Any], L: int, rng: np.random.Generator) -> Optional[List[int]]:
    els = g["elems"]
    lens = [len(e["seq"]) for e in els]
    con = g["constraint"]
    if con is None:
        return [int(rng.integers(0, L - lens[0] + 1))]
    if con[0] == "inside":
        lo, hi = con[1], con[2]
        if hi - lo < lens[0]:
            return None
        return [int(rng.integers(lo, hi - lens[0] + 1))]
    if con[0] == "outside":
        lo, hi = con[1], con[2]
        n = lens[0]
        if rng.random() < 0.5:
            cands = list(range(0, max(0, lo - n + 1))) + list(range(hi, L - n + 1))
        else:
            cands = [x for x in list(range(lo - n + 1, lo)) + list(range(hi - n + 1, hi)) if 0 <= x <= L - n]
        return [int(_pick(rng, cands))] if cands else None
    if con[0] == "before":
        x = int(rng.integers(0, L - lens[0] + 1))
        y = int(rng.integers(0, L - lens[1] + 1))
        if x + lens[0] > y:
            return None
        return [x, y]
    if con[0] == "offset":
        dd = con[1]
        lo_x, hi_x = max(0, -dd), min(L - lens[0], L - lens[1] - dd)
        if hi_x < lo_x:
            return None
        x = int(rng.integers(lo_x, hi_x + 1))
        return [x, x + dd]
    raise ValueError(con)


def _place(groups: List[Dict[str, Any]], lengths: Mapping[str, int], rng: np.random.Generator,
           gap: int) -> Optional[List[Tuple[Dict[str, Any], int]]]:
    """Non-overlapping placement (>= gap bp apart) honouring each group's constraint; constrained groups first."""
    order = ([g for g in groups if g["constraint"] is not None] + [g for g in groups if g["constraint"] is None])
    for _restart in range(30):
        occ: Dict[str, List[Tuple[int, int]]] = {c: [] for c in lengths}
        placed: List[Tuple[Dict[str, Any], int]] = []
        ok = True
        for g in order:
            cid = g["elems"][0]["construct_id"]
            for _t in range(300):
                pos = _propose(g, lengths[cid], rng)
                if pos is None:
                    continue
                spans = [(x, x + len(e["seq"])) for e, x in zip(g["elems"], pos)]
                if len(spans) == 2 and not (spans[0][1] + gap <= spans[1][0] or spans[1][1] + gap <= spans[0][0]):
                    continue
                if any(not (b + gap <= s or e + gap <= a) for s, e in spans for a, b in occ[cid]):
                    continue
                occ[cid].extend(spans)
                placed.extend(zip(g["elems"], pos))
                break
            else:
                ok = False
                break
        if ok:
            return placed
    return None


def _planted_record(e: Dict[str, Any], start: int, lib: _Lib) -> Dict[str, Any]:
    pat = lib.by_iupac[e["iupac"]]
    return {"construct_id": e["construct_id"], "start": int(start), "end": int(start + len(e["seq"])),
            "strand": e["strand"], "pattern_id": pat["pattern_id"], "iupac": e["iupac"], "decoy": bool(e["decoy"]),
            "mismatch_offsets": list(e.get("mm", [])) if e["decoy"] else [], "predicate_id": e["atom"],
            "role": e["role"]}


def _expected_matches(constructs: Mapping[str, str], planted: Sequence[Mapping[str, Any]]) -> set:
    exp = set()
    for el in planted:
        if el["decoy"]:
            continue
        w = constructs[el["construct_id"]][el["start"]:el["end"]]
        p = el["iupac"]
        if iupac_mismatches(w, p) == 0:
            exp.add((el["construct_id"], p, el["start"], "+"))
        if iupac_mismatches(w, revcomp(p)) == 0:
            exp.add((el["construct_id"], p, el["start"], "-"))
    return exp


def _dna_consistent(constructs: Mapping[str, str], planted: Sequence[Mapping[str, Any]], lib: _Lib,
                    defs: Sequence[Mapping[str, Any]], targets: Mapping[str, int]) -> bool:
    """Global rescan: the exact library-pattern matches anywhere (both strands, all constructs) are exactly the planted
    true elements, every true element matches on its declared strand, and every predicate has its target value."""
    for el in planted:
        w = constructs[el["construct_id"]][el["start"]:el["end"]]
        if el["decoy"]:
            if not 1 <= iupac_mismatches(w, _oriented(el["iupac"], el["strand"])) <= 2:
                return False
        elif iupac_mismatches(w, _oriented(el["iupac"], el["strand"])) != 0:
            return False
    if _match_set(constructs, lib.iupacs) != _expected_matches(constructs, planted):
        return False
    return extract_all(defs, constructs) == dict(targets)


def _write(bg: Mapping[str, str], placed: Sequence[Tuple[Dict[str, Any], int]]) -> Dict[str, str]:
    arr = {c: list(s) for c, s in bg.items()}
    for e, x in placed:
        arr[e["construct_id"]][x:x + len(e["seq"])] = list(e["seq"])
    return {c: "".join(v) for c, v in arr.items()}


def _flip_plans(d: Mapping[str, Any], value: int, style: str, idxs: List[int],
                planted: Sequence[Mapping[str, Any]]) -> List[List[Tuple[int, str]]]:
    """Candidate edit plans [(planted index, 'destroy'|'repair'), ...] that flip one atom with a <=2 bp edit."""
    els = {i: planted[i] for i in idxs}
    T = [i for i, e in els.items() if not e["decoy"]]
    D = [i for i, e in els.items() if e["decoy"]]
    k = d["kind"]
    if value == 1:
        if k == "orientation":
            return [[(i, "destroy")] for i in T] + [[(i, "repair")] for i in D]
        if k == "cross_construct" and d["relation"] == "first_only":
            return ([[(i, "destroy")] for i in T if els[i]["role"] == "first"] +
                    [[(i, "repair")] for i in D if els[i]["role"] == "second"])
        return [[(i, "destroy")] for i in T]
    if k == "orientation" and style == "reverse":
        return [[(T[0], "destroy1"), (D[0], "repair")]] if T and D and len(els[D[0]]["mismatch_offsets"]) == 1 else []
    if k == "cross_construct" and d["relation"] == "first_only" and style == "both":
        return [[(i, "destroy")] for i in T if els[i]["role"] == "second"]
    if k == "orientation":
        return [[(i, "repair")] for i in D if els[i]["role"] == "fwd"]
    return [[(i, "repair")] for i in D]


def _apply_plan(constructs: Mapping[str, str], planted: Sequence[Mapping[str, Any]], plan: List[Tuple[int, str]],
                rng: np.random.Generator, p_1bp: float) -> Optional[Tuple[Dict[str, str], List[Dict[str, Any]], Dict]]:
    seqs = {c: list(s) for c, s in constructs.items()}
    newp = [dict(e) for e in planted]
    changes: List[Tuple[str, int, str, str]] = []
    for i, op in plan:
        el = newp[i]
        opat = _oriented(el["iupac"], el["strand"])
        cid, s0 = el["construct_id"], el["start"]
        if op == "repair":
            for t in el["mismatch_offsets"]:
                allowed = IUPAC[opat[t]]
                b = allowed[int(rng.integers(len(allowed)))]
                changes.append((cid, s0 + t, seqs[cid][s0 + t], b))
                seqs[cid][s0 + t] = b
            el["decoy"], el["mismatch_offsets"] = False, []
        else:
            h = 1 if (op == "destroy1" or rng.random() < p_1bp) else 2
            cand = [t for t, c in enumerate(opat) if c != "N"]
            pos = sorted(int(x) for x in rng.choice(cand, size=h, replace=False))
            for t in pos:
                alt = [b for b in _BASES if b not in IUPAC[opat[t]]]
                b = alt[int(rng.integers(len(alt)))]
                changes.append((cid, s0 + t, seqs[cid][s0 + t], b))
                seqs[cid][s0 + t] = b
            el["decoy"], el["mismatch_offsets"] = True, pos
    if len({c[0] for c in changes}) != 1 or not 1 <= len(changes) <= 2:
        return None
    changes.sort(key=lambda c: c[1])
    edit = {"construct_id": changes[0][0], "positions": [c[1] for c in changes],
            "from_bases": [c[2] for c in changes], "to_bases": [c[3] for c in changes]}
    return {c: "".join(v) for c, v in seqs.items()}, newp, edit


def _background_edit(constructs: Mapping[str, str], planted: Sequence[Mapping[str, Any]], lib: _Lib,
                     defs: Sequence[Mapping[str, Any]], targets: Mapping[str, int], rng: np.random.Generator,
                     p_1bp: float) -> Optional[Tuple[Dict[str, str], Dict[str, Any]]]:
    before = _match_set(constructs, lib.iupacs)
    cids = sorted(constructs)
    for _ in range(80):
        cid = _pick(rng, cids)
        L = len(constructs[cid])
        busy = set()
        for el in planted:
            if el["construct_id"] == cid:
                busy.update(range(el["start"], el["end"]))
        free = [x for x in range(L) if x not in busy]
        h = 1 if rng.random() < p_1bp else 2
        pos = sorted(int(x) for x in rng.choice(free, size=h, replace=False))
        s = list(constructs[cid])
        fr, to = [], []
        for x in pos:
            alt = [b for b in _BASES if b != s[x]]
            b = alt[int(rng.integers(len(alt)))]
            fr.append(s[x])
            to.append(b)
            s[x] = b
        new = dict(constructs)
        new[cid] = "".join(s)
        if _match_set(new, lib.iupacs) == before and extract_all(defs, new) == dict(targets):
            return new, {"construct_id": cid, "positions": pos, "from_bases": fr, "to_bases": to}
    return None


# =============================================================================================== predicates

def _make_predicate_def(pid: str, kind: str, pats: Sequence[Mapping[str, Any]], cids: Sequence[str],
                        rng: np.random.Generator, display: Mapping[str, str], min_count: int = 2,
                        L: int = CONSTRUCT_LEN, gap: int = 2) -> Dict[str, Any]:
    pol = _pick(rng, ["forward", "either"])
    if kind == "cross_construct":
        p = pats[0]
        d: Dict[str, Any] = {"predicate_id": pid, "kind": kind, "construct_ids": [cids[0], cids[1]],
                             "relation": _pick(rng, ["first_only", "both"]), "pattern_id": display[p["pattern_id"]],
                             "pattern": p["iupac"], "strand_policy": pol, "overlap_policy": "allow"}
    else:
        d = {"predicate_id": pid, "kind": kind, "construct_id": _pick(rng, list(cids))}
        if kind in TWO_PATTERN_KINDS:
            d.update(pattern_id_1=display[pats[0]["pattern_id"]], pattern_1=pats[0]["iupac"],
                     pattern_id_2=display[pats[1]["pattern_id"]], pattern_2=pats[1]["iupac"])
        else:
            d.update(pattern_id=display[pats[0]["pattern_id"]], pattern=pats[0]["iupac"])
        if kind != "orientation":
            d["strand_policy"] = pol
        d["overlap_policy"] = "allow"
        if kind == "window":
            W = int(rng.integers(40, 71))
            lo = int(rng.integers(0, L - W + 1))
            d["window"] = [lo, lo + W]
        elif kind == "spacing":
            L1 = len(pats[0]["iupac"])
            lo = int(rng.integers(L1 + gap + 1, L1 + 26))
            d["spacing"] = [lo, lo + int(rng.integers(3, 11))]
        elif kind == "count_ge":
            d["min_count"] = int(min_count)
    d["definition"] = atom_definition_text(d)
    return d


def _assign_kinds(atom_names: Sequence[str], n_planted: int, tree: Optional[Dict[str, Any]], rng: np.random.Generator,
                  forbid: Sequence[Tuple[str, str]], require: Sequence[Tuple[str, str]], max_two_pattern: int = 3,
                  n_nonpal: int = 4, tries: int = 300) -> Optional[Tuple[Dict[str, str], Dict[str, int]]]:
    """Predicate kind per atom leaf under the planted-element budget and the kind x operator holdout constraints."""
    forbid_s, req_s = set(map(tuple, forbid)), set(map(tuple, require))
    for _ in range(tries):
        kinds: Dict[str, str] = {}
        counts: Dict[str, int] = {}
        budget = n_planted
        pats_needed = 0
        names = _shuffled(rng, atom_names)
        ok = True
        for j, nm in enumerate(names):
            remaining = len(names) - j - 1
            feas = []
            for k in ATOM_KINDS:
                need = {"presence": 1, "window": 1, "count_ge": 2}.get(k, 2)
                if need > budget - remaining:
                    continue
                if k == "cross_construct" and "cross_construct" in kinds.values():
                    continue
                if k == "orientation" and sum(v == "orientation" for v in kinds.values()) >= n_nonpal:
                    continue
                if pats_needed + (2 if k in TWO_PATTERN_KINDS else 1) > 8 - remaining:
                    continue
                if k in TWO_PATTERN_KINDS and sum(v in TWO_PATTERN_KINDS for v in kinds.values()) >= max_two_pattern:
                    continue
                feas.append(k)
            if not feas:
                ok = False
                break
            k = _pick(rng, feas)
            kinds[nm] = k
            if k == "count_ge":
                c3 = 3 if (budget - remaining >= 3 and rng.random() < 0.4) else 2
                counts[nm] = c3
                budget -= c3
            else:
                budget -= {"presence": 1, "window": 1}.get(k, 2)
            pats_needed += 2 if k in TWO_PATTERN_KINDS else 1
        if not ok:
            continue
        if tree is not None:
            combos = set(_kind_op_combos(tree, kinds))
            if combos & forbid_s:
                continue
            if req_s and not combos & req_s:
                continue
        return kinds, counts
    return None


def _assign_patterns(kinds: Mapping[str, str], pool: Sequence[Mapping[str, Any]],
                     rng: np.random.Generator) -> Optional[Dict[str, List[Mapping[str, Any]]]]:
    nonpal = _shuffled(rng, [p for p in pool if not p["palindromic"]])
    used: set = set()
    out: Dict[str, List[Mapping[str, Any]]] = {}
    for nm in sorted(kinds, key=lambda n: (kinds[n] != "orientation", n)):
        k = kinds[nm]
        if k == "orientation":
            cands = [p for p in nonpal if p["pattern_id"] not in used]
            if not cands:
                return None
            sel = [cands[0]]
        else:
            free = _shuffled(rng, [p for p in pool if p["pattern_id"] not in used])
            need = 2 if k in TWO_PATTERN_KINDS else 1
            if len(free) < need:
                return None
            sel = free[:need]
        used.update(p["pattern_id"] for p in sel)
        out[nm] = sel
    return out


def _display_names(defs_order: Sequence[str], assigned: Mapping[str, List[Mapping[str, Any]]],
                   naming: str) -> Dict[str, str]:
    disp: Dict[str, str] = {}
    j = 0
    for nm in defs_order:
        for p in assigned[nm]:
            if p["pattern_id"] in disp:
                continue
            if naming == "named":
                disp[p["pattern_id"]] = p["tf_family"]
            else:
                j += 1
                disp[p["pattern_id"]] = f"P{j}"
    return disp


# =============================================================================================== set generation

def _class_hash(np_sig: str, seed: int) -> float:
    return int(_sha(f"{SPLIT_ID}|{seed}|{np_sig}")[:12], 16) / 16 ** 12


_CATALOG_CACHE: Dict[Tuple, Dict[str, Any]] = {}
POOLS = ("train", "dev_holdout", "eval_holdout")


def _pool_targets(n: int, fractions: Mapping[str, float]) -> Dict[str, int]:
    if n >= 3:
        dv = max(1, int(round(n * float(fractions["dev_holdout"]))))
        ev = max(1, int(round(n * float(fractions["eval_holdout"]))))
        while n - dv - ev < 1:
            if ev >= dv and ev > 1:
                ev -= 1
            else:
                dv -= 1
        return {"train": n - dv - ev, "dev_holdout": dv, "eval_holdout": ev}
    return {"train": 1 if n >= 1 else 0, "dev_holdout": 0, "eval_holdout": 1 if n == 2 else 0}


def build_structure_catalog(depths: Sequence[int], n_leaves: Sequence[int], seed: int, samples_per_cell: int,
                            fractions: Mapping[str, float], max_examples: int = 6) -> Dict[str, Any]:
    """Deterministic catalog of structure classes (NP-canonical truth tables) per (depth, n_leaves) cell.

    Each cell is sampled with its own RNG stream from the structure generator; a sample is kept only if it has no
    cosmetic depth (simplified depth == syntactic depth) and every leaf is essential. A class can be realised at
    several depths (wsum_ge/threshold re-express nested and/or), so its pool (train | dev_holdout | eval_holdout) is
    assigned once, globally: cells are processed from the smallest up and each unassigned class (stable hash order)
    goes to the pool furthest below its target count for that cell (targets from `fractions`, >= 1 class per pool when
    the cell has >= 3 classes; a 2-class cell gets train + eval_holdout). Held-out classes therefore never meet another
    split at any depth. A cell whose pool is empty is reported in catalog_summary; generation then falls back to the
    other leaf count for that depth."""
    key = (tuple(depths), tuple(n_leaves), int(seed), int(samples_per_cell), _canonical_json(dict(fractions)),
           int(max_examples))
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    classes: Dict[str, Dict[str, Any]] = {}
    for d in sorted(int(x) for x in depths):
        for nl in sorted(int(x) for x in n_leaves):
            rng = _stream(seed, "catalog", d, nl)
            for _ in range(int(samples_per_cell)):
                bt = _gen_tree(d, nl, rng)
                if bt is None:
                    continue
                tree = copy.deepcopy(bt)
                for i, lf in enumerate(_tree_leaves(tree)):
                    lf.update(type="atom", name=f"a{i + 1}", neg=False)
                g = _tree_to_graph(tree)
                leaves, tt = truth_table(g)
                _, keep = _support(tt, len(leaves))
                if len(keep) != nl or len(leaves) != nl or graph_depth(g) != d:
                    continue
                sig = _canonical_tt(tt, nl, negations=True)
                c = classes.setdefault(sig, {"np_signature": sig, "n_leaves": nl, "freq": {}, "examples": {}})
                ex = c["examples"].setdefault(d, [])
                if len(ex) < max_examples:
                    if graph_depth(simplify(g)) != d:
                        continue
                    ex.append(bt)
                c["freq"][d] = c["freq"].get(d, 0) + 1
    cells: Dict[Tuple[int, int], Dict[str, List[str]]] = {}
    for sig, c in classes.items():
        c["examples"] = {d: ex for d, ex in c["examples"].items() if ex}
        for d in c["examples"]:
            cells.setdefault((d, c["n_leaves"]), {"all": []})["all"].append(sig)
    for cell in cells.values():
        cell["all"].sort(key=lambda s: (_class_hash(s, seed), s))
    pool_of: Dict[str, str] = {}
    for ck in sorted(cells, key=lambda k: (len(cells[k]["all"]), k)):
        sigs = cells[ck]["all"]
        tgt = _pool_targets(len(sigs), fractions)
        cur = {p: sum(1 for s in sigs if pool_of.get(s) == p) for p in POOLS}
        for s in sigs:
            if s not in pool_of:
                p = max(("eval_holdout", "dev_holdout", "train"), key=lambda q: tgt[q] - cur[q])
                pool_of[s] = p
                cur[p] += 1
    for sig, c in classes.items():
        c["pool"] = pool_of.get(sig)
    for cell in cells.values():
        for p in POOLS:
            cell[p] = [s for s in cell["all"] if pool_of[s] == p]
    cat = {"classes": classes, "cells": cells, "samples_per_cell": int(samples_per_cell), "pool_of": pool_of}
    _CATALOG_CACHE[key] = cat
    return cat


def _tree_depth(tree: Mapping[str, Any]) -> int:
    if tree["t"] == "leaf":
        return 0
    return 1 + max(_tree_depth(c) for c in tree["children"])


def catalog_summary(cat: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for (d, nl), cell in sorted(cat["cells"].items()):
        out[f"depth{d}_leaves{nl}"] = {p: len(cell[p]) for p in ("all", "train", "dev_holdout", "eval_holdout")}
    multi = sum(1 for c in cat["classes"].values() if len(c["examples"]) > 1)
    return {"cells": out, "n_classes": len(cat["classes"]), "classes_seen_at_several_depths": multi,
            "samples_per_cell": cat["samples_per_cell"]}


def _structure_ok(graph: Mapping[str, Any], depth: int, n_leaves: int) -> bool:
    if graph_depth(graph) != depth or graph_depth(simplify(graph)) != depth:
        return False
    return len(essential_leaves(graph)) == n_leaves == len(graph_leaves(graph))


def _instance_leaves(tree: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    lv = _tree_leaves(tree)
    atoms = sorted((x["name"] for x in lv if x["type"] == "atom"), key=lambda s: int(s[1:]))
    ctxs = sorted((x["name"] for x in lv if x["type"] == "context"), key=lambda s: int(s.split("_")[1]))
    return atoms, ctxs


def _choose_design(tree: Dict[str, Any], graph: Mapping[str, Any], kinds: Mapping[str, str], split: str,
                   forbid: Sequence[Tuple[str, str]], delta1_pref: int, need_decisive: bool, cfg: Mapping[str, Any],
                   rng: np.random.Generator, strict_delta1: bool = False) -> Optional[Dict[str, Any]]:
    atoms, ctxs = _instance_leaves(tree)
    leaves = [("predicate", a) for a in atoms] + [("context", c) for c in ctxs]
    _, tt = truth_table(graph, leaves)
    nA = len(atoms)
    atom_bits = list(range(nA))
    ctx_bits = list(range(nA, nA + len(ctxs)))
    allidx = np.arange(1 << nA)

    def nonforcing(t: np.ndarray, cv: Sequence[int]) -> bool:
        base = sum(int(v) << b for v, b in zip(cv, ctx_bits))
        vals = t[base + allidx]
        return bool(vals.min() != vals.max())

    cvs = [cv for cv in itertools.product((0, 1), repeat=len(ctxs)) if nonforcing(tt, cv)]
    forbid_s = set(map(tuple, forbid))
    lpcfg = cfg["twin_lp"]
    sibs: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]] = {}
    for nm in atoms + ctxs:
        sib_tree = _toggle_leaf(tree, nm)
        if forbid_s and set(_kind_op_combos(sib_tree, kinds)) & forbid_s:      # E2 must respect the slot too
            continue
        sib = _tree_to_graph(sib_tree)
        sibs[nm] = (sib_tree, sib, truth_table(sib, leaves)[1])
    designs = [(tuple(cv), nm, sibs[nm][2]) for cv in cvs for nm in sibs if nonforcing(sibs[nm][2], cv)]
    if not designs:
        return None
    lp = _twin_lp(tt, atom_bits, ctx_bits, designs, lpcfg["cap"])
    if lp is None:
        return None
    dec = lp["t"] <= lpcfg["decisive_max_abs_corr"] + 1e-7
    if need_decisive and not dec:
        return None
    if strict_delta1 and not any(y == 0 and k[3] == delta1_pref for (y, k, _), p in lp["probs"].items()):
        return None
    key, twin = _sample_twin(lp, rng, delta1_pref)
    cv, nm = key[0], key[1]
    return {"cv": tuple(int(v) for v in cv), "toggle": nm, "sib_tree": sibs[nm][0], "sib_graph": sibs[nm][1],
            "lp": lp, "key": key, "twin": twin, "delta1": key[3], "decisive": bool(dec), "atoms": atoms,
            "ctxs": ctxs}


def _realize_twin(inst: Mapping[str, Any], design: Mapping[str, Any], cfgt: Tuple, y0: int,
                  sampler: BackgroundSampler, lib: _Lib, cfg: Mapping[str, Any],
                  rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    """DNA for one twin: E0 constructs and the E1/E3/E4 edits, every step globally rescanned."""
    av, i1, i3 = cfgt
    atoms = design["atoms"]
    defs = inst["defs"]
    dmap = {d["predicate_id"]: d for d in defs}
    targets = {a: int(v) for a, v in zip(atoms, av)}
    e1, e3 = atoms[i1], atoms[i3]
    pl = cfg["planting"]
    gap, p_h1, p_1bp = int(pl["min_gap"]), float(pl["p_decoy_h1"]), float(pl["p_edit_1bp"])
    n_planted = inst["n_planted"]
    cids = inst["construct_ids"]
    lengths = {c: int(cfg["construct_length"]) for c in cids}
    for _attempt in range(int(cfg["search"]["max_realization_attempts"])):
        bg = {c: sampler.draw() for c in cids}
        for _placement in range(6):
            styles: Dict[str, str] = {}
            groups: List[Dict[str, Any]] = []
            for a in atoms:
                d = dmap[a]
                is_target = a in (e1, e3)
                opts = _style_options(d, targets[a], is_target and targets[a] == 0, lib)
                w = np.array([o[1] for o in opts])
                styles[a] = opts[int(rng.choice(len(opts), p=w / w.sum()))][0]
                groups.extend(_atom_groups(d, targets[a], styles[a], is_target, rng, p_h1, gap))
            n_el = sum(len(g["elems"]) for g in groups)
            if n_el > n_planted:
                break
            pool = inst["pattern_pool"]
            for _ in range(n_planted - n_el):
                p = _pick(rng, pool)["iupac"]
                groups.append({"elems": [_elem(p, _pick(rng, ["+", "-"]), True, 1 if rng.random() < p_h1 else 2,
                                               cid=_pick(rng, cids))], "constraint": None})
            ok = True
            for g in groups:
                for e in g["elems"]:
                    if e["decoy"]:
                        r = _decoy_seq(e["iupac"], e["strand"], e["h"], rng)
                        if r is None:
                            ok = False
                            break
                        e["seq"], e["mm"] = r
                    else:
                        s = _true_seq(e["iupac"], e["strand"], rng, e["avoid_other"])
                        if s is None:
                            ok = False
                            break
                        e["seq"] = s
                if not ok:
                    break
            if not ok:
                continue
            placed = _place(groups, lengths, rng, gap)
            if placed is None:
                continue
            cons0 = _write(bg, placed)
            planted0 = [_planted_record(e, x, lib) for e, x in placed]
            planted0.sort(key=lambda r: (r["construct_id"], r["start"]))
            if not _dna_consistent(cons0, planted0, lib, defs, targets):
                continue
            out = {"E0": (cons0, planted0, None)}
            for member, tgt in (("E1", e1), ("E3", e3)):
                d = dmap[tgt]
                idxs = [i for i, r in enumerate(planted0) if r["predicate_id"] == tgt]
                plans = _flip_plans(d, targets[tgt], styles[tgt], idxs, planted0)
                new_t = dict(targets)
                new_t[tgt] = 1 - targets[tgt]
                done = None
                for plan in _shuffled(rng, plans) * 3:
                    r = _apply_plan(cons0, planted0, plan, rng, p_1bp)
                    if r is None:
                        continue
                    cons1, planted1, edit = r
                    if _dna_consistent(cons1, planted1, lib, defs, new_t):
                        done = (cons1, planted1, edit)
                        break
                if done is None:
                    break
                out[member] = done
            if "E3" not in out:
                continue
            r4 = _background_edit(cons0, planted0, lib, defs, targets, rng, p_1bp)
            if r4 is None:
                continue
            out["E4"] = (r4[0], planted0, r4[1])
            out["styles"] = styles
            out["targets"] = targets
            out["e1"], out["e3"] = e1, e3
            return out
    return None


def _episode(base: Mapping[str, Any], member: str, constructs: Mapping[str, str], graph: Optional[Mapping[str, Any]],
             atoms: Mapping[str, int], planted: Sequence[Mapping[str, Any]], edit: Optional[Mapping[str, Any]],
             structure: Mapping[str, Any], extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    ctx = dict(base["synthetic_context"])
    if graph is not None:
        out, nv = execute(graph, atoms, ctx)
    else:
        out, nv = int(atoms[base["question_predicate_id"]]), {}
    ep = {
        "schema_version": SCHEMA_EPISODE,
        "synthetic_data": True,
        "data_provenance": "synthetic_controlled_generator",
        "track": TRACK,
        "target_definition_id": TARGET_DEFINITION_ID,
        "generator_version": GENERATOR_VERSION,
        "episode_key": _sha(f"{base['config_hash']}|{base['set_id']}|{member}")[:20],
        "set_id": base["set_id"],
        "twin_id": base["twin_id"],
        "member": member,
        "relation_to_base": RELATION[member],
        "split": base["split"],
        "structure": dict(structure),
        "prior_stratum": dict(base["prior_stratum"]),
        "constructs": [{"construct_id": c, "dna": constructs[c]} for c in sorted(constructs)],
        "matching_rules": MATCHING_RULES,
        "predicate_definitions": copy.deepcopy(base["predicate_definitions"]),
        "synthetic_context": ctx,
        "rule_graph": copy.deepcopy(graph) if graph is not None else None,
        "question_predicate_id": base.get("question_predicate_id"),
        "output": int(out),
        "answer": int(out) if member == "ATOM" else None,
        "atom_values": {k: int(v) for k, v in atoms.items()},
        "node_values": {k: int(v) for k, v in nv.items()},
        "planted": [dict(p) for p in planted],
        "edit": dict(edit) if edit else None,
    }
    if extra:
        ep.update(extra)
    return ep


def _alloc(ns: Sequence[int], frac: float, rng: np.random.Generator) -> List[int]:
    """Integer allocation of round_half_up(frac * sum(ns)) across strata (largest remainder, random tie-break),
    so small splits still get their share (per-stratum rounding of 0.5 would give 0 everywhere)."""
    raw = [n * frac for n in ns]
    base = [int(np.floor(r + 1e-9)) for r in raw]
    target = int(np.floor(sum(raw) + 0.5 + 1e-9))
    tie = rng.permutation(len(ns))
    order = sorted(range(len(ns)), key=lambda i: (-(raw[i] - base[i]), int(tie[i])))
    for i in order[:max(0, target - sum(base))]:
        base[i] += 1
    return [min(b, n) for b, n in zip(base, ns)]


def _schedule(n: int, values: Sequence[Any], rng: np.random.Generator) -> List[Any]:
    reps = (n + len(values) - 1) // max(1, len(values))
    return _shuffled(rng, (list(values) * reps)[:n])


# =============================================================================================== corpus

def _normalize_config(cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    c = deep_merge(DEFAULT_CONFIG, cfg or {})
    if c.get("schema_version") != SCHEMA_CONFIG:
        raise ValueError(f"config schema_version must be {SCHEMA_CONFIG!r}")
    for s in SPLITS:
        if int(c["splits"][s]["matched_sets"]) % 2 or int(c["splits"][s]["atoms_only"]) % 2:
            raise ValueError(f"{s}: matched_sets and atoms_only must be even (balanced twins)")
    return c


def config_hash(cfg: Mapping[str, Any]) -> str:
    return _sha(_canonical_json({"generator_version": GENERATOR_VERSION, "config": cfg}))


def build_corpus(cfg: Optional[Mapping[str, Any]], train_sequences: Sequence[str], seed: int = 1729,
                 motif_similarity_fn: Optional[Callable[[str], float]] = None, run_audit: bool = True,
                 progress: bool = False) -> Dict[str, Any]:
    """Build the controlled corpus: {"manifest": {...}, "episodes": [episode dicts]} (deterministic per seed/config)."""
    t0 = time.time()
    c = _normalize_config(cfg)
    c["seed"] = int(seed)
    chash = config_hash(c)
    library = build_pattern_library(motif_similarity_fn, int(c["library_seed"]))
    lib = _Lib(library)
    model = fit_markov(train_sequences, order=int(c["markov_order"]))
    screen = KmerScreen(lib.iupacs, max_mismatch=1)
    registry: set = set()
    forbid = [tuple(x) for x in c["holdout_kind_op"]]
    pools = c["class_pools"]
    episodes: List[Dict[str, Any]] = []
    depths = [int(d) for d in c["depths"]]
    nleaves = [int(x) for x in c["n_leaves"]]
    cat = build_structure_catalog(depths, nleaves, seed, int(c["catalog"]["samples_per_cell"]), pools,
                                  int(c["catalog"]["max_examples"]))
    train_used: Dict[Tuple[int, int], List[str]] = {}
    train_np: set = set()
    split_np: Dict[str, set] = {s: set() for s in SPLITS}
    stats: Dict[str, Any] = {}
    gap = int(c["planting"]["min_gap"])
    L = int(c["construct_length"])
    for split in SPLITS:
        sc = c["splits"][split]
        rs = _stream(seed, split, "schedule")
        rstruct = _stream(seed, split, "structure")
        rdna = _stream(seed, split, "dna")
        sampler = BackgroundSampler(model, screen, _stream(seed, split, "background"), L, registry)
        st = {"instance_attempts": 0, "rejected_pool": 0, "rejected_structure": 0, "rejected_kinds": 0,
              "rejected_design": 0, "rejected_realization": 0, "decisive_shortfall": 0, "kind_op_shortfall": 0,
              "delta1_shortfall": 0, "n_leaves_fallback": 0}
        n_pairs = int(sc["matched_sets"]) // 2
        per_depth = {d: n_pairs // len(depths) + (1 if i < n_pairs % len(depths) else 0) for i, d in enumerate(depths)}
        n_hold_d = dict(zip(depths, _alloc([per_depth[d] for d in depths], float(sc.get("holdout_fraction", 0.0)),
                                           rs)))
        slots = []
        for d in depths:
            n = per_depth[d]
            n_hold = n_hold_d[d]
            n_dec = int(np.floor(n * float(c["decisive_target_by_depth"].get(split, {}).get(str(d), 0.0)) + 0.5))
            n_ko = int(np.floor(n * float(c["kind_op_target_fraction"].get(split, 0.0)) + 0.5))
            hold = _schedule(n, [True] * n_hold + [False] * (n - n_hold), rs) if n else []
            dec = _schedule(n, [True] * n_dec + [False] * (n - n_dec), rs)
            ko = _schedule(n, [True] * n_ko + [False] * (n - n_ko), rs)
            # (naming cell, E1 direction) jointly: twins get opposite prior directions, so balancing the E1
            # direction within each naming cell balances P(y=1) within each prior stratum
            cd1 = _schedule(n, [(cl, d1) for cl in ("real_named", "real_anonymous", "neutral_anonymous")
                                for d1 in (1, -1)], rs)
            nlv = _schedule(n, nleaves, rs)
            nctx = _schedule(n, [int(x) for x in c["n_context"]], rs)
            for j in range(n):
                slots.append({"depth": d, "holdout": hold[j], "decisive": dec[j], "kind_op": ko[j],
                              "cell": cd1[j][0], "n_leaves": nlv[j], "n_ctx": nctx[j], "delta1": cd1[j][1]})
        for pi, slot in enumerate(slots):
            ok = self_ok = None
            need_dec = bool(slot["decisive"])
            need_ko = bool(slot["kind_op"]) and split == "eval"
            max_att = int(c["search"]["max_instance_attempts"])
            result = None
            for att in range(max_att):
                st["instance_attempts"] += 1
                # relaxation order (each only after persistent failure): decisive target, kind-op target, E1
                # direction; switching leaf count (configs with several n_leaves) comes last unless the pool is empty
                relax_dec = need_dec and att >= max_att * 0.5
                relax_ko = need_ko and att >= max_att * 0.7
                strict_d1 = att < max_att * 0.8
                d = slot["depth"]
                seen_slot = split != "train" and not slot["holdout"]
                want = "train" if (split == "train" or seen_slot) else f"{split}_holdout"

                def cands(nl_: int) -> List[str]:
                    if seen_slot:                       # classes actually used by the train split in this cell
                        return train_used.get((d, nl_), [])
                    return cat["cells"].get((d, nl_), {}).get(want, [])

                nl = slot["n_leaves"]
                lst = cands(nl)
                alt = [x for x in nleaves if x != nl]
                if alt and cands(alt[0]) and (not lst or (att >= max_att * 0.9 and att % 2 == 1)):
                    nl = alt[0]                         # empty pool cell (or persistent failure): other leaf count
                    lst = cands(nl)
                if not lst:
                    st["rejected_pool"] += 1
                    continue
                sig = _pick(rstruct, lst)
                tree = _decorate(_pick(rstruct, cat["classes"][sig]["examples"][d]), slot["n_ctx"], rstruct)
                graph = _tree_to_graph(tree)
                if not _structure_ok(graph, d, nl):
                    st["rejected_structure"] += 1
                    continue
                nps = np_signature(graph)
                pool = cat["pool_of"].get(nps)
                if nps != sig or pool != want:
                    raise AssertionError(f"structure catalog inconsistency: {sig} -> {nps} ({pool} != {want})")
                atoms, ctxs = _instance_leaves(tree)
                n_planted = nl + int(c["planting"]["extra_elements"])
                # held-out kind x op combos: required in eval kind-op slots, forbidden everywhere else (train, dev
                # and the other eval slots), so eval holds a controlled kind-op-holdout subset
                slot_forbid = [] if need_ko else forbid
                ka = _assign_kinds(atoms, n_planted, tree, rstruct, slot_forbid,
                                   forbid if (need_ko and not relax_ko) else [])
                if ka is None:
                    st["rejected_kinds"] += 1
                    continue
                kinds, counts = ka
                pk = "real" if slot["cell"].startswith("real") else "neutral"
                naming = "named" if slot["cell"] == "real_named" else "anonymous"
                assigned = _assign_patterns(kinds, lib.pool[pk], rstruct)
                if assigned is None:
                    st["rejected_kinds"] += 1
                    continue
                cids = ["s1", "s2"] if "cross_construct" in kinds.values() else ["s1"]
                disp = _display_names(atoms, assigned, naming)
                defs = [_make_predicate_def(a, kinds[a], assigned[a], cids, rstruct, disp, counts.get(a, 2), L, gap)
                        for a in atoms]
                design = _choose_design(tree, graph, kinds, split, slot_forbid, slot["delta1"],
                                        need_dec and not relax_dec, c, rstruct, strict_delta1=strict_d1)
                if design is None:
                    st["rejected_design"] += 1
                    continue
                twin = design["twin"]
                inst = {"defs": defs, "construct_ids": cids, "n_planted": n_planted, "pattern_pool": lib.pool[pk]}
                real = {}
                for y in (0, 1):
                    r = _realize_twin(inst, design, twin[y], y, sampler, lib, c, rdna)
                    if r is None:
                        break
                    real[y] = r
                if len(real) < 2:
                    st["rejected_realization"] += 1
                    continue
                if need_dec and not design["decisive"]:
                    st["decisive_shortfall"] += 1
                combos = _kind_op_combos(tree, kinds)
                ko_flag = bool(set(combos) & set(forbid))
                if need_ko and not ko_flag:
                    st["kind_op_shortfall"] += 1
                if design["delta1"] != slot["delta1"]:
                    st["delta1_shortfall"] += 1
                result = (tree, graph, design, kinds, defs, naming, pk, real, nps, pool, combos, ko_flag)
                break
            if result is None:
                raise RuntimeError(f"{split}: could not generate twin pair {pi} (slot {slot}); stats {st}")
            tree, graph, design, kinds, defs, naming, pk, real, nps, pool, combos, ko_flag = result
            nl_used = len(_tree_leaves(tree))
            if nl_used != slot["n_leaves"]:
                st["n_leaves_fallback"] += 1
            if split == "train":
                used = train_used.setdefault((slot["depth"], nl_used), [])
                if nps not in used:
                    used.append(nps)
                train_np.add(nps)
            split_np[split].add(nps)
            ctx_vals = {nm: int(v) for nm, v in zip(design["ctxs"], design["cv"])}
            s0 = structure_summary(graph)
            s2 = structure_summary(design["sib_graph"])
            set_flags = {"holdout_class": bool(split != "train" and slot["holdout"]), "class_pool": pool,
                         "composition_decisive": design["decisive"],
                         "lp_max_abs_atom_corr": round(design["lp"]["t"], 6),
                         "max_single_atom_balanced_acc": round(0.5 + design["lp"]["t"] / 2, 6),
                         "n_context_leaves": len(design["ctxs"]), "n_atom_leaves": len(design["atoms"]),
                         "predicate_kinds": [kinds[a] for a in design["atoms"]]}
            twin_id = f"{split}-t{pi:04d}"
            letters = _shuffled(rstruct, ["a", "b"])
            for y in (0, 1):
                r = real[y]
                av_t = r["targets"]
                # prior direction: does the decisive (E1) atom move the output the way an activator prior predicts?
                prior_dir = "none" if pk == "neutral" else ("pro" if av_t[r["e1"]] == y else "counter")
                base = {"config_hash": chash, "set_id": f"{twin_id}{letters[y]}", "twin_id": twin_id, "split": split,
                        "synthetic_context": ctx_vals, "predicate_definitions": defs,
                        "prior_stratum": {"pattern_kind": pk, "naming": naming, "prior_direction": prior_dir}}
                sflags = dict(set_flags, decisive_atom=r["e1"], screened_off_atom=r["e3"],
                              e2_toggled_leaf=design["toggle"],
                              e2_toggled_leaf_type="context" if design["toggle"] in design["ctxs"] else "atom",
                              kind_op_combos=[list(x) for x in combos])
                st0 = dict(s0, **sflags, holdout_kind_op=ko_flag)
                combos2 = _kind_op_combos(design["sib_tree"], kinds)
                ko2 = bool(set(combos2) & set(forbid))
                st2 = dict(s2, **dict(sflags, kind_op_combos=[list(x) for x in combos2]), holdout_kind_op=ko2)
                t1 = dict(av_t)
                t1[r["e1"]] = 1 - t1[r["e1"]]
                t3 = dict(av_t)
                t3[r["e3"]] = 1 - t3[r["e3"]]
                c0, p0, _ = r["E0"]
                eps = [
                    _episode(base, "E0", c0, graph, av_t, p0, None, st0),
                    _episode(base, "E1", r["E1"][0], graph, t1, r["E1"][1], r["E1"][2], st0),
                    _episode(base, "E2", c0, design["sib_graph"], av_t, p0, None, st2,
                             {"graph_change": {"kind": "literal_polarity_toggle", "leaf": design["toggle"]}}),
                    _episode(base, "E3", r["E3"][0], graph, t3, r["E3"][1], r["E3"][2], st0),
                    _episode(base, "E4", r["E4"][0], graph, av_t, p0, r["E4"][2], st0),
                ]
                outs = [e["output"] for e in eps]
                if outs != [y, 1 - y, 1 - y, y, y]:
                    raise AssertionError(f"matched-set invariant violated in {base['set_id']}: {outs}")
                episodes.extend(eps)
            if progress and (pi + 1) % 25 == 0:
                print(f"[controlled] {split}: {pi + 1}/{len(slots)} twin pairs ({time.time() - t0:.0f}s)",
                      file=sys.stderr, flush=True)
        # ------------------------------------------------------------------------------- atoms-only twins
        n_ap = int(sc["atoms_only"]) // 2
        kinds_sched = _schedule(n_ap, list(ATOM_KINDS), rs)
        cells_a = _schedule(n_ap, ["real_named", "real_anonymous", "neutral_anonymous"], rs)
        for ai in range(n_ap):
            kind = kinds_sched[ai]
            pk = "real" if cells_a[ai].startswith("real") else "neutral"
            naming = "named" if cells_a[ai] == "real_named" else "anonymous"
            for att in range(int(c["search"]["max_instance_attempts"])):
                assigned = _assign_patterns({"a1": kind}, lib.pool[pk], rstruct)
                cids = ["s1", "s2"] if kind == "cross_construct" else ["s1"]
                disp = _display_names(["a1"], assigned, naming)
                mc = 3 if (kind == "count_ge" and rstruct.random() < 0.4) else 2
                d = _make_predicate_def("a1", kind, assigned["a1"], cids, rstruct, disp, mc, L, gap)
                design = {"atoms": ["a1"]}
                inst = {"defs": [d], "construct_ids": cids, "n_planted": int(c["planting"]["atoms_only_elements"]),
                        "pattern_pool": lib.pool[pk]}
                reals = {}
                for v in (0, 1):
                    r = _realize_atom(inst, v, sampler, lib, c, rdna)
                    if r is None:
                        break
                    reals[v] = r
                if len(reals) == 2:
                    break
            else:
                raise RuntimeError(f"{split}: could not generate atoms-only pair {ai}")
            twin_id = f"{split}-atom{ai:04d}"
            letters = _shuffled(rstruct, ["a", "b"])
            for v in (0, 1):
                cons, planted = reals[v]
                base = {"config_hash": chash, "set_id": f"{twin_id}{letters[v]}", "twin_id": twin_id, "split": split,
                        "synthetic_context": {}, "predicate_definitions": [d], "question_predicate_id": "a1",
                        "prior_stratum": {"pattern_kind": pk, "naming": naming, "prior_direction": "none"}}
                stx = {"signature": None, "np_signature": None, "depth_syntactic": 0, "depth_simplified": 0,
                       "n_leaves": 1, "essential_leaves": ["a1"], "operators": [], "operator_counts": {},
                       "simplified_expression": "a1", "holdout_class": False, "holdout_kind_op": False,
                       "composition_decisive": False, "atom_kind": kind, "class_pool": None}
                episodes.append(_episode(base, "ATOM", cons, None, {"a1": v}, planted, None, stx))
        st["background_acceptance"] = round(sampler.accepted / max(1, sampler.sampled), 5)
        stats[split] = st
    manifest = {
        "schema_version": SCHEMA_MANIFEST,
        "split_id": SPLIT_ID,
        "generator_version": GENERATOR_VERSION,
        "synthetic_data": True,
        "data_provenance": "synthetic_controlled_generator (software benchmark; labels are rule executions, not "
                           "measured regulatory responses)",
        "config_hash": chash,
        "config": c,
        "seed": int(seed),
        "conventions": {"matching_rules": MATCHING_RULES, "coordinates": "0-based half-open, forward strand",
                        "construct_length": L, "depth": "literal negation adds no depth; other gates add one level",
                        "signature": "P-canonical truth table over essential leaves",
                        "holdout_unit": "NP-canonical truth table (input permutation + input negation)",
                        "prior_direction": "real-pattern sets: pro iff the decisive (E1-flipped) atom's value equals "
                                           "the base output (feature present <-> ON), else counter; neutral: none",
                        "composition_decisive": "LP-optimised twin distribution leaves every single atom at <= 0.6 "
                                                "balanced accuracy for the base output (atom count matched => 0.5)"},
        "pattern_library": library["patterns"],
        "neutral_similarity_checked": library["neutral_similarity_checked"],
        "min_neutral_pattern_distance": library["min_neutral_distance"],
        "markov": model.summary(),
        "class_pools": {"fractions": pools, "np_classes_by_split": {s: len(v) for s, v in split_np.items()},
                        "dev_classes": "dev = its own dev_holdout classes (holdout_fraction of sets) + classes "
                                       "used by train (the rest); eval likewise with eval_holdout classes"},
        "structure_catalog": catalog_summary(cat),
        "holdout_kind_op": [list(x) for x in forbid],
        "holdout_kind_op_policy": "a held-out (predicate kind x parent operator) combo is required in the base graph of "
                                  "kind_op_target_fraction of eval sets and forbidden in every other set (train, dev, "
                                  "other eval sets; base graph and E2 sibling alike); 'not' = negated literal",
        "generation_stats": stats,
        "counts": corpus_counts(episodes),
    }
    corpus = {"manifest": manifest, "episodes": episodes}
    if run_audit:
        manifest["audits"] = audit_corpus(corpus)
    manifest["runtime_s"] = round(time.time() - t0, 2)
    return corpus


def _realize_atom(inst: Mapping[str, Any], value: int, sampler: BackgroundSampler, lib: _Lib,
                  cfg: Mapping[str, Any], rng: np.random.Generator) -> Optional[Tuple[Dict[str, str], List[Dict]]]:
    d = inst["defs"][0]
    pl = cfg["planting"]
    gap, p_h1 = int(pl["min_gap"]), float(pl["p_decoy_h1"])
    cids = inst["construct_ids"]
    lengths = {c_: int(cfg["construct_length"]) for c_ in cids}
    for _ in range(int(cfg["search"]["max_realization_attempts"])):
        bg = {c_: sampler.draw() for c_ in cids}
        for _p in range(6):
            opts = _style_options(d, value, False, lib)
            w = np.array([o[1] for o in opts])
            style = opts[int(rng.choice(len(opts), p=w / w.sum()))][0]
            groups = _atom_groups(d, value, style, False, rng, p_h1, gap)
            n_el = sum(len(g["elems"]) for g in groups)
            for _k in range(max(0, inst["n_planted"] - n_el)):
                p = _pick(rng, inst["pattern_pool"])["iupac"]
                groups.append({"elems": [_elem(p, _pick(rng, ["+", "-"]), True, 1 if rng.random() < p_h1 else 2,
                                               cid=_pick(rng, cids))], "constraint": None})
            ok = True
            for g in groups:
                for e in g["elems"]:
                    if e["decoy"]:
                        r = _decoy_seq(e["iupac"], e["strand"], e["h"], rng)
                        if r is None:
                            ok = False
                            break
                        e["seq"], e["mm"] = r
                    else:
                        s = _true_seq(e["iupac"], e["strand"], rng, e["avoid_other"])
                        if s is None:
                            ok = False
                            break
                        e["seq"] = s
            if not ok:
                continue
            placed = _place(groups, lengths, rng, gap)
            if placed is None:
                continue
            cons = _write(bg, placed)
            planted = sorted((_planted_record(e, x, lib) for e, x in placed),
                             key=lambda r: (r["construct_id"], r["start"]))
            if _dna_consistent(cons, planted, lib, [d], {"a1": value}):
                return cons, planted
    return None


def corpus_counts(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for s in SPLITS:
        eps = [e for e in episodes if e["split"] == s]
        rule = [e for e in eps if e["member"] != "ATOM"]
        e0 = [e for e in rule if e["member"] == "E0"]
        atom = [e for e in eps if e["member"] == "ATOM"]

        def cnt(rows: Sequence[Mapping[str, Any]], f: Callable[[Mapping[str, Any]], Any]) -> Dict[str, int]:
            c: Dict[str, int] = {}
            for r in rows:
                k = str(f(r))
                c[k] = c.get(k, 0) + 1
            return dict(sorted(c.items()))

        out[s] = {
            "episodes": len(eps), "matched_set_episodes": len(rule), "matched_sets": len(e0),
            "twin_pairs": len({e["twin_id"] for e in e0}), "atoms_only": len(atom),
            "by_member": cnt(eps, lambda e: e["member"]),
            "sets_by_depth": cnt(e0, lambda e: e["structure"]["depth_syntactic"]),
            "sets_by_n_leaves": cnt(e0, lambda e: e["structure"]["n_leaves"]),
            "sets_holdout_class": cnt(e0, lambda e: e["structure"]["holdout_class"]),
            "sets_composition_decisive": cnt(e0, lambda e: e["structure"]["composition_decisive"]),
            "sets_holdout_kind_op": cnt(e0, lambda e: e["structure"]["holdout_kind_op"]),
            "sets_by_prior_stratum": cnt(e0, lambda e: "/".join(e["prior_stratum"][k] for k in
                                                                 ("pattern_kind", "naming", "prior_direction"))),
            "sets_by_e2_toggle_type": cnt(e0, lambda e: e["structure"]["e2_toggled_leaf_type"]),
            "sets_by_constructs": cnt(e0, lambda e: len(e["constructs"])),
            "atoms_only_by_kind": cnt(atom, lambda e: e["structure"]["atom_kind"]),
            "positive_rate": round(float(np.mean([e["output"] for e in eps])) if eps else 0.0, 4),
        }
    return out


# =============================================================================================== verification

def _find_keys(obj: Any, names: set, where: str = "$") -> List[str]:
    hits = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in names:
                hits.append(f"{where}.{k}")
            hits.extend(_find_keys(v, names, f"{where}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_keys(v, names, f"{where}[{i}]"))
    return hits


def verify_episode(ep: Mapping[str, Any]) -> List[str]:
    """Scorer-side gold check (T-CTRL-01): re-extract every predicate from the episode's DNA with the reference detector
    and the public definitions, re-execute the rule graph, and check planted/edit metadata. [] means OK."""
    errs: List[str] = []
    if ep.get("schema_version") != SCHEMA_EPISODE:
        errs.append(f"schema_version {ep.get('schema_version')!r} != {SCHEMA_EPISODE!r}")
    if ep.get("synthetic_data") is not True:
        errs.append("synthetic_data must be True")
    bad = _find_keys(ep, set(EMPIRICAL_FIELD_NAMES))
    if bad:
        errs.append(f"empirical field names present: {bad}")
    try:
        constructs = {c["construct_id"]: c["dna"] for c in ep["constructs"]}
    except Exception as e:  # pragma: no cover - malformed record
        return errs + [f"bad constructs: {e}"]
    if not 1 <= len(constructs) <= 2:
        errs.append("an episode has 1 or 2 constructs")
    for cid, s in constructs.items():
        if not re.fullmatch(r"[ACGT]+", s or ""):
            errs.append(f"construct {cid}: DNA must be uppercase ACGT")
    defs = ep.get("predicate_definitions") or []
    pids = [d["predicate_id"] for d in defs]
    if len(set(pids)) != len(pids):
        errs.append("duplicate predicate ids")
    for d in defs:
        try:
            if d.get("definition") != atom_definition_text(d):
                errs.append(f"{d['predicate_id']}: definition text does not match its machine fields")
        except Exception as e:
            errs.append(f"{d.get('predicate_id')}: bad definition ({e})")
    try:
        atoms = extract_all(defs, constructs, ep.get("rule_graph"))
    except Exception as e:
        return errs + [f"atom extraction failed: {e}"]
    if atoms != ep.get("atom_values"):
        errs.append(f"atom_values {ep.get('atom_values')} != re-extracted {atoms}")
    if ep.get("member") == "ATOM":
        q = ep.get("question_predicate_id")
        if q not in atoms or atoms[q] != ep.get("answer") or ep.get("output") != ep.get("answer"):
            errs.append("atoms-only answer/output disagree with the re-extracted predicate")
    else:
        g = ep.get("rule_graph")
        if not isinstance(g, Mapping):
            return errs + ["missing rule_graph"]
        verr = validate_rule_graph(g, pids, list((ep.get("synthetic_context") or {}).keys()), strict=True)
        errs.extend(verr)
        if not verr:
            out, nv = execute(g, atoms, ep["synthetic_context"])
            if out != ep.get("output"):
                errs.append(f"output {ep.get('output')} != re-executed {out}")
            if nv != ep.get("node_values"):
                errs.append("node_values disagree with re-execution")
    for el in ep.get("planted") or []:
        w = constructs.get(el["construct_id"], "")[el["start"]:el["end"]]
        mm = iupac_mismatches(w, _oriented(el["iupac"], el["strand"])) if len(w) == len(el["iupac"]) else -1
        if el["decoy"] and not 1 <= mm <= 2:
            errs.append(f"planted decoy at {el['construct_id']}:{el['start']} has {mm} mismatches")
        if not el["decoy"] and mm != 0:
            errs.append(f"planted true element at {el['construct_id']}:{el['start']} does not match")
    planted = ep.get("planted")
    if planted is not None:
        pats = sorted({d[k] for d in defs for k in ("pattern", "pattern_1", "pattern_2") if k in d} |
                      {el["iupac"] for el in planted})
        try:
            if _match_set(constructs, pats) != _expected_matches(constructs, planted):
                errs.append("exact pattern matches in the DNA differ from the planted true elements (global rescan)")
        except (KeyError, ValueError) as e:
            errs.append(f"global rescan failed: {e}")
    ed = ep.get("edit")
    if ed:
        s = constructs.get(ed["construct_id"], "")
        if not 1 <= len(ed["positions"]) <= 2 or any(s[p] != b for p, b in zip(ed["positions"], ed["to_bases"])):
            errs.append("edit metadata inconsistent with the DNA")
    return errs


def public_view(ep: Mapping[str, Any]) -> Dict[str, Any]:
    """Solver-visible part of an episode (PUBLIC_FIELDS). Gold and generator metadata (output, atom/node values,
    planted elements, edits, structure flags, prior strata, split) are never part of it."""
    return {k: copy.deepcopy(ep[k]) for k in PUBLIC_FIELDS if k in ep}


# =============================================================================================== audits

def _rule_eps(episodes: Sequence[Mapping[str, Any]], split: str) -> List[Mapping[str, Any]]:
    return [e for e in episodes if e["split"] == split and e["member"] != "ATOM"]


def _graph_features(e: Mapping[str, Any]) -> List[float]:
    g = e["rule_graph"]
    oc = operator_counts(g)
    nodes = g["nodes"]
    thr = [n for n in nodes if n["op"] == "threshold"]
    ws = [n for n in nodes if n["op"] == "wsum_ge"]
    kinds = [d["kind"] for d in e["predicate_definitions"]]
    ctx = e["synthetic_context"]
    root = next(n for n in nodes if n["node_id"] == g["output_node"])["op"]
    return ([e["structure"]["depth_syntactic"], e["structure"]["n_leaves"], len(ctx), len(kinds)] +
            [oc[o] for o in GATE_OPS] +
            [sum(n["m"] for n in thr), sum(len(n["args"]) for n in thr),
             sum(w for n in ws for w in n["weights"] if w > 0), sum(w for n in ws for w in n["weights"] if w < 0),
             sum(n["k"] for n in ws)] +
            [kinds.count(k) for k in ATOM_KINDS] +
            [sum(d.get("strand_policy") == "either" for d in e["predicate_definitions"]), len(e["constructs"]),
             sum(ctx.values()), ctx.get("gate_1", -1), ctx.get("gate_2", -1),
             int(e["prior_stratum"]["pattern_kind"] == "real"), int(e["prior_stratum"]["naming"] == "named")] +
            [int(root == o) for o in ("and", "or", "threshold", "wsum_ge")])


def _allowed_matrix(pattern: str) -> np.ndarray:
    """(L, 4) bool: allowed[j, b] = base b (ACGT order) matches IUPAC symbol pattern[j]."""
    return np.array([[b in IUPAC[ch] for b in _BASES] for ch in pattern], dtype=bool)


def _mismatch_counts(X: np.ndarray, pattern: str) -> np.ndarray:
    """X: (N, L) base codes -> (N, L-P+1) IUPAC mismatch count of every window against the pattern."""
    A = _allowed_matrix(pattern)
    P = len(pattern)
    W = X.shape[1] - P + 1
    mm = np.zeros((X.shape[0], W), dtype=np.int16)
    for j in range(P):
        mm += ~A[j][X[:, j:j + W]]
    return mm


def dna_feature_matrix(eps: Sequence[Mapping[str, Any]], lib_iupacs: Sequence[str]) -> np.ndarray:
    """Flat DNA features per episode (vectorised): 1/2/3-mer frequencies (84), GC, distinct exact library-pattern
    starts per pattern (either strand), total starts, 1-mismatch near-miss windows (both strands), number of
    constructs, first/last/mean exact-start position (/160; -1 when none)."""
    rows: List[np.ndarray] = []
    owner: List[int] = []
    for i, e in enumerate(eps):
        for c in e["constructs"]:
            rows.append(np.frombuffer(c["dna"].encode(), dtype=np.uint8))
            owner.append(i)
    n_ep = len(eps)
    nH = len(lib_iupacs)
    out = np.zeros((n_ep, 84 + 1 + nH + 3 + 3), dtype=float)
    if not rows:
        return out
    lut = np.full(256, 255, dtype=np.uint8)
    for b, k in _BIDX.items():
        lut[ord(b)] = k
    lens = {len(r) for r in rows}
    if len(lens) != 1:
        raise ValueError("dna_feature_matrix expects equal-length constructs")
    X = lut[np.stack(rows)].astype(np.int64)
    if (X == 255).any():
        raise ValueError("non-ACGT base in construct")
    own = np.array(owner)
    L = X.shape[1]
    tot = np.bincount(own, minlength=n_ep) * L
    col = 0
    for k in (1, 2, 3):
        code = np.zeros((X.shape[0], L - k + 1), dtype=np.int64)
        for j in range(k):
            code = code * 4 + X[:, j:L - k + 1 + j]
        cnt = np.zeros((n_ep, 4 ** k))
        np.add.at(cnt, (np.repeat(own, L - k + 1), code.ravel()), 1.0)
        out[:, col:col + 4 ** k] = cnt / np.maximum(1, tot)[:, None]
        col += 4 ** k
    gc = ((X == 1) | (X == 2)).sum(1).astype(float)
    out[:, col] = np.bincount(own, weights=gc, minlength=n_ep) / np.maximum(1, tot)
    col += 1
    n_starts = np.zeros(n_ep)
    sum_pos = np.zeros(n_ep)
    min_pos = np.full(n_ep, np.inf)
    max_pos = np.full(n_ep, -np.inf)
    near = np.zeros(n_ep)
    for h, pat in enumerate(lib_iupacs):
        f = _mismatch_counts(X, pat)
        r = _mismatch_counts(X, revcomp(pat))
        hit = (f == 0) | (r == 0)
        near += np.bincount(own, weights=((f == 1).sum(1) + (r == 1).sum(1)).astype(float), minlength=n_ep)
        per = hit.sum(1).astype(float)
        out[:, col + h] = np.bincount(own, weights=per, minlength=n_ep)
        n_starts += out[:, col + h]
        pos = np.arange(hit.shape[1])[None, :]
        sum_pos += np.bincount(own, weights=(hit * pos).sum(1).astype(float), minlength=n_ep)
        mn = np.where(hit, pos, np.iinfo(np.int64).max).min(1)
        mx = np.where(hit, pos, -1).max(1)
        np.minimum.at(min_pos, own, np.where(mn == np.iinfo(np.int64).max, np.inf, mn))
        np.maximum.at(max_pos, own, np.where(mx < 0, -np.inf, mx))
    col += nH
    out[:, col] = n_starts
    out[:, col + 1] = near
    out[:, col + 2] = np.bincount(own, minlength=n_ep)
    col += 3
    has = n_starts > 0
    out[:, col] = np.where(has, min_pos / CONSTRUCT_LEN, -1.0)
    out[:, col + 1] = np.where(has, max_pos / CONSTRUCT_LEN, -1.0)
    out[:, col + 2] = np.where(has, sum_pos / np.maximum(1, n_starts) / CONSTRUCT_LEN, -1.0)
    return out


def _true_literals(e: Mapping[str, Any]) -> int:
    g = e["rule_graph"]
    nodes = {n["node_id"]: n for n in g["nodes"]}
    neg = {nodes[n["args"][0]]["node_id"] for n in g["nodes"] if n["op"] == "not"}
    tot = 0
    for n in g["nodes"]:
        if n["op"] in LEAF_OPS:
            v = e["atom_values"][n["predicate_id"]] if n["op"] == "predicate" else e["synthetic_context"][n["field"]]
            tot += (1 - v) if n["node_id"] in neg else v
    return tot


class _Lookup:
    """Majority-label lookup table with back-off keys (most specific first) and a global-majority fallback."""

    def __init__(self, keyfns: Sequence[Callable[[Mapping[str, Any]], Any]]):
        self.keyfns = keyfns
        self.tabs: List[Dict[Any, List[int]]] = []
        self.glob = 0

    def fit(self, eps: Sequence[Mapping[str, Any]]) -> "_Lookup":
        ys = [e["output"] for e in eps]
        self.glob = int(np.mean(ys) >= 0.5)
        for f in self.keyfns:
            t: Dict[Any, List[int]] = {}
            for e in eps:
                c = t.setdefault(f(e), [0, 0])
                c[e["output"]] += 1
            self.tabs.append(t)
        return self

    def predict(self, eps: Sequence[Mapping[str, Any]]) -> np.ndarray:
        out = []
        for e in eps:
            p = self.glob
            for f, t in zip(self.keyfns, self.tabs):
                c = t.get(f(e))
                if c and c[0] != c[1]:
                    p = int(c[1] > c[0])
                    break
            out.append(p)
        return np.array(out)


def _logreg(Xtr: np.ndarray, ytr: np.ndarray, lam: float = 1.0, iters: int = 30):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]
    w = np.zeros(Z.shape[1])
    reg = lam * np.eye(Z.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + reg
        g = Z.T @ (ytr - p) - reg @ w
        w = w + np.linalg.solve(H, g)

    def predict(X: np.ndarray) -> np.ndarray:
        return (np.c_[np.ones(len(X)), (X - mu) / sd] @ w > 0).astype(int)

    return predict


def _acc(pred: np.ndarray, eps: Sequence[Mapping[str, Any]]) -> float:
    return float(np.mean(pred == np.array([e["output"] for e in eps]))) if len(eps) else float("nan")


def _paired(pred: np.ndarray, eps: Sequence[Mapping[str, Any]], a: str, b: str) -> float:
    by: Dict[str, Dict[str, int]] = {}
    for p, e in zip(pred, eps):
        by.setdefault(e["set_id"], {})[e["member"]] = int(p == e["output"])
    vals = [d[a] and d[b] for d in by.values() if a in d and b in d]
    return float(np.mean(vals)) if vals else float("nan")


def audit_corpus(corpus: Mapping[str, Any], use_sklearn: Optional[bool] = None) -> Dict[str, Any]:
    """G8 audit inputs on the emitted corpus: balance cells, shortcut readers (train on train, test on eval and on
    held-out-class eval), flat GBT (needs scikit-learn; else 'skipped'), composition-decisive fraction, holdout
    integrity, matched-set invariants and per-episode verification. Each check: {value, threshold, pass}."""
    t0 = time.time()
    eps = corpus["episodes"]
    man = corpus.get("manifest", {})
    th = deep_merge(DEFAULT_CONFIG["audit_thresholds"], (man.get("config") or {}).get("audit_thresholds", {}))
    lib_iupacs = [p["iupac"] for p in man.get("pattern_library", [])] or [p for _, p in REAL_PATTERNS]
    checks: Dict[str, Any] = {}
    info: Dict[str, Any] = {}

    def chk(name: str, value: Any, threshold: Any, ok: Optional[bool], **kw: Any) -> None:
        checks[name] = {"value": value, "threshold": threshold, "pass": ok, **kw}

    # ---------------------------------------------------------------------------------------- verification
    nfail = 0
    first_fail = None
    for e in eps:
        er = verify_episode(e)
        if er:
            nfail += 1
            first_fail = first_fail or {"episode_key": e["episode_key"], "errors": er[:3]}
    chk("verify_episode_failures", nfail, 0, nfail == 0, example=first_fail)
    nscan = 0
    for e in eps:                                   # full-library global scan (verify_episode sees the episode's own)
        cons = {c["construct_id"]: c["dna"] for c in e["constructs"]}
        if _match_set(cons, lib_iupacs) != _expected_matches(cons, e["planted"]):
            nscan += 1
    chk("library_matches_equal_planted_true_elements", nscan, 0, nscan == 0)
    # ---------------------------------------------------------------------------------------- balance
    cells: Dict[str, Dict[Tuple, List[int]]] = {"split_depth": {}, "split_depth_member": {}, "split_atom_kind": {},
                                                "split_prior_stratum": {}, "split_holdout_class": {},
                                                "split_decisive": {}, "split_n_leaves": {}}
    for e in eps:
        y = e["output"]
        if e["member"] == "ATOM":
            cells["split_atom_kind"].setdefault((e["split"], e["structure"]["atom_kind"]), []).append(y)
            continue
        s, dpt = e["split"], e["structure"]["depth_syntactic"]
        cells["split_depth"].setdefault((s, dpt), []).append(y)
        cells["split_depth_member"].setdefault((s, dpt, e["member"]), []).append(y)
        ps = e["prior_stratum"]
        cells["split_prior_stratum"].setdefault((s, ps["pattern_kind"], ps["naming"], ps["prior_direction"]),
                                                []).append(y)
        cells["split_holdout_class"].setdefault((s, e["structure"]["holdout_class"]), []).append(y)
        cells["split_decisive"].setdefault((s, e["structure"]["composition_decisive"]), []).append(y)
        cells["split_n_leaves"].setdefault((s, e["structure"]["n_leaves"]), []).append(y)
    tol = th["balance_tolerance"]
    for name, cd in cells.items():
        devs = {"/".join(map(str, k)): round(float(np.mean(v)) - 0.5, 4) for k, v in cd.items()}
        worst = max((abs(v) for v in devs.values()), default=0.0)
        gate = name in ("split_depth", "split_depth_member", "split_atom_kind")
        chk(f"balance_{name}", round(worst, 4), tol, (worst <= tol) if gate else None,
            gated=gate, n_cells=len(devs), worst_cells=sorted(devs.items(), key=lambda kv: -abs(kv[1]))[:4])
    # ---------------------------------------------------------------------------------------- readers
    tr = _rule_eps(eps, "train")
    ev = _rule_eps(eps, "eval")
    evh = [e for e in ev if e["structure"]["holdout_class"]]
    readers: Dict[str, Any] = {}
    if tr and ev:
        def pred_val(e: Mapping[str, Any], j: int, order: str) -> int:
            if order == "defs":
                ids = [d["predicate_id"] for d in e["predicate_definitions"]]
            else:
                ids = [n["predicate_id"] for n in e["rule_graph"]["nodes"] if n["op"] == "predicate"]
            return e["atom_values"][ids[j]] if j < len(ids) else 0

        rl: Dict[str, Tuple[str, Callable[[Sequence[Mapping[str, Any]]], np.ndarray], float]] = {}
        maj = int(np.mean([e["output"] for e in tr]) >= 0.5)
        rl["constant_majority"] = ("shortcut", lambda E: np.full(len(E), maj), th["shortcut_max_accuracy"])
        for order in ("defs", "graph"):
            for j in range(6):
                lk = _Lookup([lambda e, j=j, o=order: pred_val(e, j, o)]).fit(tr)
                rl[f"single_atom_{order}_{j}"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        for j, nm in enumerate(("gate_1", "gate_2")):
            lk = _Lookup([lambda e, nm=nm: e["synthetic_context"].get(nm, -1)]).fit(tr)
            rl[f"single_context_{nm}"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        lk = _Lookup([lambda e: sum(e["atom_values"].values())]).fit(tr)
        rl["count_true_atoms"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        lk = _Lookup([lambda e: sum(e["atom_values"].values()) + sum(e["synthetic_context"].values())]).fit(tr)
        rl["count_true_leaves"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        lk = _Lookup([lambda e: len(e["planted"])]).fit(tr)
        rl["planted_element_count"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        lk = _Lookup([lambda e: (e["structure"]["depth_syntactic"], e["structure"]["n_leaves"],
                                 _canonical_json(e["structure"]["operator_counts"]), len(e["synthetic_context"]),
                                 tuple(sorted(e["synthetic_context"].items()))),
                      lambda e: (e["structure"]["depth_syntactic"], e["structure"]["n_leaves"]),
                      lambda e: e["structure"]["depth_syntactic"]]).fit(tr)
        rl["graph_context_lookup"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        Gtr = np.array([_graph_features(e) for e in tr], float)
        Gev = np.array([_graph_features(e) for e in ev], float)
        Dtr = dna_feature_matrix(tr, lib_iupacs)
        Dev = dna_feature_matrix(ev, lib_iupacs)
        gp = _logreg(Gtr, np.array([e["output"] for e in tr]), lam=1.0)
        dp = _logreg(Dtr, np.array([e["output"] for e in tr]), lam=3.0)
        evidx = {id(e): i for i, e in enumerate(ev)}
        rl["graph_context_logreg"] = ("shortcut", lambda E: gp(Gev[[evidx[id(e)] for e in E]]),
                                      th["shortcut_max_accuracy"])
        rl["dna_logreg_kmer_gc_hits_positions"] = ("shortcut", lambda E: dp(Dev[[evidx[id(e)] for e in E]]),
                                                   th["shortcut_max_accuracy"])
        nH = len(lib_iupacs)
        hits_col = 84 + 1 + nH                               # total exact hits
        pos_cols = (84 + 1 + nH + 3, 84 + 1 + nH + 4, 84 + 1 + nH + 5)
        trD = {id(e): i for i, e in enumerate(tr)}
        lk = _Lookup([lambda e: Dtr[trD[id(e)], hits_col] if id(e) in trD else Dev[evidx[id(e)], hits_col]]).fit(tr)
        rl["dna_total_pattern_hits"] = ("shortcut", lk.predict, th["shortcut_max_accuracy"])
        for nm, col in zip(("first_hit_position", "last_hit_position", "mean_hit_position"), pos_cols):
            def bucket(e: Mapping[str, Any], col: int = col) -> int:
                v = Dtr[trD[id(e)], col] if id(e) in trD else Dev[evidx[id(e)], col]
                return -1 if v < 0 else int(v * 10)
            lk = _Lookup([bucket]).fit(tr)
            rl[f"position_{nm}_decile"] = ("position", lk.predict, th["position_reader_max_accuracy"])

        def leftmost_true(e: Mapping[str, Any]) -> int:
            pl = sorted(e["planted"], key=lambda r: (r["construct_id"], r["start"]))
            return int(not pl[0]["decoy"]) if pl else -1
        lk = _Lookup([leftmost_true]).fit(tr)
        rl["position_leftmost_planted_is_true"] = ("position", lk.predict, th["position_reader_max_accuracy"])
        lib_ids = {p["iupac"]: p["pattern_id"] for p in man.get("pattern_library", [])} or {p: p for p in lib_iupacs}
        hit_order: Dict[int, List[Tuple[str, str]]] = {}
        for e in tr + ev:                           # exact library hits in DNA order: (pattern, strand)
            cons = {c_["construct_id"]: c_["dna"] for c_ in e["constructs"]}
            hits = sorted(_match_set(cons, lib_iupacs), key=lambda h: (h[0], h[2], h[3]))
            hit_order[id(e)] = [(lib_ids.get(h[1], h[1]), h[3]) for h in hits]
        lk = _Lookup([lambda e: tuple(p for p, _ in hit_order[id(e)][:2]),
                      lambda e: tuple(p for p, _ in hit_order[id(e)][:1])]).fit(tr)
        rl["order_leftmost_two_hit_patterns"] = ("position", lk.predict, th["position_reader_max_accuracy"])
        lk = _Lookup([lambda e: tuple(x for _, x in hit_order[id(e)][:3]),
                      lambda e: tuple(x for _, x in hit_order[id(e)][:1])]).fit(tr)
        rl["order_leftmost_three_hit_strands"] = ("position", lk.predict, th["position_reader_max_accuracy"])
        lk = _Lookup([lambda e: (_true_literals(e), e["structure"]["n_leaves"])]).fit(tr)
        rl["info_true_literal_count"] = ("info", lk.predict, None)
        for name, (kind, fn, thr) in rl.items():
            a_all = _acc(fn(ev), ev)
            a_h = _acc(fn(evh), evh) if evh else float("nan")
            p01 = _paired(fn(ev), ev, "E0", "E1")
            p02 = _paired(fn(ev), ev, "E0", "E2")
            worst = max(a_all, a_h if evh else a_all)
            readers[name] = {"kind": kind, "eval_acc": round(a_all, 4), "eval_holdout_acc": round(a_h, 4),
                             "paired_E0E1_both_correct": round(p01, 4), "paired_E0E2_both_correct": round(p02, 4),
                             "threshold": thr, "pass": None if thr is None else bool(worst <= thr)}
        sh = [(k, max(v["eval_acc"], v["eval_holdout_acc"])) for k, v in readers.items() if v["kind"] == "shortcut"]
        po = [(k, max(v["eval_acc"], v["eval_holdout_acc"])) for k, v in readers.items() if v["kind"] == "position"]
        wk, wv = max(sh, key=lambda kv: kv[1])
        chk("shortcut_readers_max_acc", round(wv, 4), th["shortcut_max_accuracy"],
            wv <= th["shortcut_max_accuracy"], worst_reader=wk)
        wk, wv = max(po, key=lambda kv: kv[1])
        chk("order_position_readers_max_acc", round(wv, 4), th["position_reader_max_accuracy"],
            wv <= th["position_reader_max_accuracy"], worst_reader=wk)
        # ------------------------------------------------------------------------------------ flat GBT
        have = use_sklearn
        if have is None:
            try:
                import sklearn  # noqa: F401
                have = True
            except Exception:
                have = False
        if have:
            from sklearn.ensemble import GradientBoostingClassifier  # lazy: optional dependency
            ytr = np.array([e["output"] for e in tr])
            res = {}
            for nm, Xa, Xb, thr in (("graph_plus_dna", np.c_[Gtr, Dtr], np.c_[Gev, Dev], th["gbt_max_accuracy"]),
                                    ("graph_context_only", Gtr, Gev, th["shortcut_max_accuracy"]),
                                    ("dna_only", Dtr, Dev, th["shortcut_max_accuracy"])):
                m = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                               random_state=0).fit(Xa, ytr)
                pe = m.predict(Xb)
                hmask = np.array([e["structure"]["holdout_class"] for e in ev])
                res[nm] = {"train_acc": round(float(np.mean(m.predict(Xa) == ytr)), 4),
                           "eval_acc": round(_acc(pe, ev), 4),
                           "eval_holdout_acc": round(float(np.mean(pe[hmask] == np.array(
                               [e["output"] for e in ev])[hmask])) if hmask.any() else float("nan"), 4),
                           "threshold": thr}
                res[nm]["pass"] = bool(max(res[nm]["eval_acc"], res[nm]["eval_holdout_acc"]) <= thr)
            info["gbt"] = res
            chk("gbt_flat_graph_plus_dna_holdout_acc", res["graph_plus_dna"]["eval_holdout_acc"],
                th["gbt_max_accuracy"], res["graph_plus_dna"]["eval_holdout_acc"] <= th["gbt_max_accuracy"],
                eval_acc_all=res["graph_plus_dna"]["eval_acc"])
            chk("gbt_graph_context_only_acc", max(res["graph_context_only"]["eval_acc"],
                                                  res["graph_context_only"]["eval_holdout_acc"]),
                th["shortcut_max_accuracy"], res["graph_context_only"]["pass"])
            chk("gbt_dna_only_acc", max(res["dna_only"]["eval_acc"], res["dna_only"]["eval_holdout_acc"]),
                th["shortcut_max_accuracy"], res["dna_only"]["pass"])
        else:
            chk("gbt_flat_graph_plus_dna_holdout_acc", None, th["gbt_max_accuracy"], None,
                status="skipped: scikit-learn not installed in this environment")
    info["readers"] = readers
    # ---------------------------------------------------------------------------------------- structure checks
    e0 = [e for e in eps if e["member"] == "E0"]
    ev0 = [e for e in e0 if e["split"] == "eval"]
    if ev0:
        frac = float(np.mean([e["structure"]["composition_decisive"] for e in ev0]))
        chk("composition_decisive_eval_fraction", round(frac, 4), th["composition_decisive_min_eval_fraction"],
            frac >= th["composition_decisive_min_eval_fraction"],
            by_depth={str(d): round(float(np.mean([e["structure"]["composition_decisive"] for e in ev0
                                                   if e["structure"]["depth_syntactic"] == d])), 4)
                      for d in sorted({e["structure"]["depth_syntactic"] for e in ev0})})
    nps = {s: {e["structure"]["np_signature"] for e in e0 if e["split"] == s} for s in SPLITS}
    held = {s: {e["structure"]["np_signature"] for e in e0 if e["split"] == s and e["structure"]["holdout_class"]}
            for s in SPLITS}
    leak_eval = len(held["eval"] & (nps["train"] | nps["dev"]))
    leak_dev = len(held["dev"] & (nps["train"] | nps["eval"]))
    seen_bad = len({e["structure"]["np_signature"] for e in e0 if e["split"] != "train"
                    and not e["structure"]["holdout_class"]} - nps["train"])
    chk("holdout_classes_unseen_in_train_dev", leak_eval + leak_dev + seen_bad, 0, leak_eval + leak_dev + seen_bad == 0,
        eval_holdout_np_classes=len(held["eval"]), dev_holdout_np_classes=len(held["dev"]),
        train_np_classes=len(nps["train"]))
    forbid = {tuple(x) for x in (man.get("holdout_kind_op") or DEFAULT_CONFIG["holdout_kind_op"])}
    ko_leak = sum(1 for e in eps if e["split"] != "eval" and e["member"] != "ATOM"
                  and e["structure"].get("holdout_kind_op"))
    ko_eval = float(np.mean([e["structure"]["holdout_kind_op"] for e in ev0])) if ev0 else 0.0
    chk("holdout_kind_op_absent_from_train_dev", ko_leak, 0, ko_leak == 0, eval_set_fraction=round(ko_eval, 4),
        combos=sorted(map(list, forbid)))
    by_split_dna: Dict[str, set] = {s: set() for s in SPLITS}
    for e in eps:
        for c_ in e["constructs"]:
            by_split_dna[e["split"]].add(c_["dna"])
    shared = len((by_split_dna["train"] & by_split_dna["dev"]) | (by_split_dna["train"] & by_split_dna["eval"]) |
                 (by_split_dna["dev"] & by_split_dna["eval"]))
    chk("backgrounds_disjoint_across_splits", shared, 0, shared == 0)
    nbad_depth = sum(1 for e in e0 if e["structure"]["depth_simplified"] != e["structure"]["depth_syntactic"]
                     or len(e["structure"]["essential_leaves"]) != e["structure"]["n_leaves"])
    chk("no_cosmetic_depth_or_inessential_leaves", nbad_depth, 0, nbad_depth == 0)
    chk("matched_set_invariant_violations", matched_set_violations(eps), 0, None)
    checks["matched_set_invariant_violations"]["pass"] = checks["matched_set_invariant_violations"]["value"] == 0
    gated = [v["pass"] for k, v in checks.items() if v.get("pass") is not None]
    return {"schema_version": "regmech.controlled_audit.v1", "all_pass": bool(all(gated)), "checks": checks,
            "info": info, "runtime_s": round(time.time() - t0, 2)}


def matched_set_violations(episodes: Sequence[Mapping[str, Any]]) -> int:
    """T-CTRL-02/03/04 on emitted sets: E0/E1 same graph+context, 1-2 bp single-construct DNA change, exactly the
    decisive atom changed, output flips; E0/E2 same DNA, different graph, output flips; E3 one screened-off atom
    changed, output kept; E4 no atom changed, edit outside planted elements, output kept."""
    sets: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for e in episodes:
        if e["member"] in MEMBERS:
            sets.setdefault(e["set_id"], {})[e["member"]] = e
    bad = 0

    def dna(e: Mapping[str, Any]) -> Dict[str, str]:
        return {c["construct_id"]: c["dna"] for c in e["constructs"]}

    def diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> List[Tuple[str, int]]:
        da, db = dna(a), dna(b)
        return [(c, i) for c in da for i, (x, y) in enumerate(zip(da[c], db[c])) if x != y]

    for sid, m in sets.items():
        if set(m) != set(MEMBERS):
            bad += 1
            continue
        E0, E1, E2, E3, E4 = (m[k] for k in MEMBERS)
        same = all(E0[f] == X[f] for X in (E1, E3, E4) for f in ("rule_graph", "synthetic_context",
                                                                  "predicate_definitions"))
        ch1 = [p for p in E0["atom_values"] if E0["atom_values"][p] != E1["atom_values"][p]]
        ch3 = [p for p in E0["atom_values"] if E0["atom_values"][p] != E3["atom_values"][p]]
        d1, d3, d4 = diff(E0, E1), diff(E0, E3), diff(E0, E4)
        busy = {(r["construct_id"], i) for r in E0["planted"] for i in range(r["start"], r["end"])}
        ok = (same and E0["output"] != E1["output"] and E0["output"] != E2["output"]
              and E0["output"] == E3["output"] == E4["output"]
              and ch1 == [E0["structure"]["decisive_atom"]] and ch3 == [E0["structure"]["screened_off_atom"]]
              and E0["atom_values"] == E4["atom_values"] == E2["atom_values"]
              and 1 <= len(d1) <= 2 and 1 <= len(d3) <= 2 and 1 <= len(d4) <= 2
              and len({c for c, _ in d1}) == len({c for c, _ in d3}) == len({c for c, _ in d4}) == 1
              and not any(x in busy for x in d4)
              and dna(E0) == dna(E2) and E0["rule_graph"] != E2["rule_graph"]
              and E0["synthetic_context"] == E2["synthetic_context"])
        bad += int(not ok)
    return bad


# =============================================================================================== I/O and CLI

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    import yaml
    p = Path(path) if path else _repo_root() / "configs" / "regmech" / "controlled_v1.yaml"
    if not p.exists() and not p.is_absolute():
        p = _repo_root() / p
    return yaml.safe_load(p.read_text())


def read_train_sequences(path: str, column: str = "insert_00") -> List[str]:
    p = Path(path)
    if p.suffix == ".parquet":
        import pandas as pd
        df = pd.read_parquet(p, columns=[column])
        return [str(s).upper() for s in df[column].dropna().tolist()]
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith(">"):
            out.append(line.upper())
    return out


def _json_safe(obj: Any) -> Any:
    """Strict-JSON copy: NaN/inf -> None, numpy scalars -> Python, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_corpus(corpus: Mapping[str, Any], out_dir: str) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for s in SPLITS:
        p = out / f"{s}.jsonl"
        with p.open("w") as fh:
            for e in corpus["episodes"]:
                if e["split"] == s:
                    fh.write(_canonical_json(e) + "\n")
        paths[s] = str(p)
    mp = out / "manifest.json"
    mp.write_text(json.dumps(_json_safe(corpus["manifest"]), indent=2, sort_keys=True, allow_nan=False) + "\n")
    paths["manifest"] = str(mp)
    return paths


def load_corpus(corpus_dir: str) -> Dict[str, Any]:
    d = Path(corpus_dir)
    man = json.loads((d / "manifest.json").read_text())
    eps = []
    for s in SPLITS:
        p = d / f"{s}.jsonl"
        if p.exists():
            eps.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    return {"manifest": man, "episodes": eps}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="dnaharness.bm.regmech.controlled", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate, verify and audit the controlled corpus")
    b.add_argument("--train-seqs", required=True, help="txt (one sequence per line) or parquet")
    b.add_argument("--column", default="insert_00", help="parquet column holding training sequences")
    b.add_argument("--out", required=True)
    b.add_argument("--config", default=None)
    b.add_argument("--seed", type=int, default=None)
    b.add_argument("--no-audit", action="store_true")
    a = sub.add_parser("audit", help="recompute audits for a written corpus (GBT needs scikit-learn)")
    a.add_argument("--corpus", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        cfg = load_config(args.config)
        seed = int(args.seed if args.seed is not None else cfg.get("seed", 1729))
        seqs = read_train_sequences(args.train_seqs, args.column)
        corpus = build_corpus(cfg, seqs, seed=seed, run_audit=not args.no_audit, progress=True)
        corpus["manifest"]["train_sequences_source"] = {"path": str(Path(args.train_seqs).resolve()),
                                                        "column": args.column, "n": len(seqs)}
        paths = write_corpus(corpus, args.out)
        aud = corpus["manifest"].get("audits", {})
        print(json.dumps({"paths": paths, "counts": {s: corpus["manifest"]["counts"][s]["episodes"] for s in SPLITS},
                          "all_pass": aud.get("all_pass"), "runtime_s": corpus["manifest"]["runtime_s"]}, indent=2))
        return 0
    corpus = load_corpus(args.corpus)
    aud = audit_corpus(corpus)
    corpus["manifest"]["audits"] = aud
    Path(args.corpus, "audit.json").write_text(json.dumps(_json_safe(aud), indent=2, sort_keys=True) + "\n")
    Path(args.corpus, "manifest.json").write_text(json.dumps(_json_safe(corpus["manifest"]), indent=2,
                                                             sort_keys=True) + "\n")
    print(json.dumps({k: {kk: v[kk] for kk in ("value", "threshold", "pass") if kk in v}
                      for k, v in aud["checks"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
