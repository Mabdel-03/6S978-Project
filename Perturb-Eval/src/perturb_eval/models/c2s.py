"""Cell2Sentence native protocol (plan "C2S"; DR-006 frozen perturbation completion is exploratory). numpy only.

Ported from bio_reasoning ``harbor/agents/c2s.py`` and ``tasks/perturbation_response/cell_sentences.py`` (study
c2s_bench, which follows ``vandijklab/cell2sentence`` @6599c9d5 tutorial 10):

* prompt: tutorial 10's template verbatim; ``{perturbation}`` is a plain phrase ("CRISPRi knockdown of MYC",
  "Belinostat at 1000 nM"); drug targets/pathways are not added, as in the tutorial;
* control sentence: the control profile's ``TOP_GENES`` most expressed genes (descending; ties by symbol, a fixed
  rule), the length C2S was trained on (1,000 genes by raw count per cell). DEVIATION (DR-006): our public control
  input is the matched-control pseudobulk (mean tp10k), not one cell;
* decoding: greedy (upstream ``generate`` without sampling settings), generation limit ``4 x num_genes + 32`` capped
  by the context, no stop strings;
* answer: the first non-empty line, final period removed (``clean_completion``);
* readout: every sentence is read back to expression with the C2S rank model
  ``value = intercept + slope * log10(1 + rank)`` (rank 0-based among distinct genes, 0 for an absent gene), fit by
  least squares on the control profile's own top genes (public input; no outcome is used). Δ̂_g = value in the
  predicted sentence - value in the control sentence; copying the control gives Δ̂ = 0 everywhere. A gene absent
  from both sentences has Δ̂ = 0 and is not ``listed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

TEMPLATE_T10 = (
    "Given the following cell sentence of {num_genes} expressed genes representing a cell's "
    "basal state, predict the cell sentence after applying the perturbation: {perturbation}.\n"
    "Control cell sentence: {control_cell_sentence}.\n\nPerturbed cell sentence:"
)
TOP_GENES = 1000
TOKENS_PER_GENE_LIMIT = 4
EXTRA_TOKENS = 32
MIN_NEW_TOKENS = 16
DECODING = {"temperature": 0.0}


@dataclass
class Universe:
    genes: list[str]  # upper-case symbols, index = position in Δ̂
    order: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if not self.order:
            self.order = {g: i for i, g in enumerate(self.genes)}


def control_sentence(symbols: Sequence[str], values: np.ndarray, top_k: int = TOP_GENES) -> list[str]:
    """Most expressed genes, highest first; ties by upper-case symbol; only values > 0; duplicates kept once."""
    v = np.asarray(values, np.float64)
    syms = [str(s).upper() if s else "" for s in symbols]
    idx = [i for i in np.flatnonzero(v > 0) if syms[i]]
    idx.sort(key=lambda i: (-v[i], syms[i]))
    out, seen = [], set()
    for i in idx:
        if syms[i] not in seen:
            seen.add(syms[i])
            out.append(syms[i])
        if len(out) == top_k:
            break
    return out


def _fmt_dose(value: float, unit: str) -> str:
    x = float(value)
    s = f"{x:.6g}"
    return f"{s} {unit}"


def perturbation_phrase(interventions: Iterable[Any], symbol_of: Mapping[str, str]) -> tuple[str, dict[str, Any]]:
    parts, notes = [], {"unsupported": []}
    for it in interventions:
        kind = it.kind.value if hasattr(it.kind, "value") else str(it.kind)
        if kind in ("crispri", "crispra"):
            word = "CRISPRi knockdown" if kind == "crispri" else "CRISPRa activation"
            syms = [symbol_of.get(t, t.split(":", 1)[-1] if t.startswith("symbol:") else t).upper()
                    for t in it.targets]
            parts.append(f"{word} of {' and '.join(syms)}")
        elif kind == "chemical":
            name = (it.compound.name if it.compound else None) or it.targets[0]
            parts.append(f"{name} at {_fmt_dose(it.dose.value, it.dose.unit)}" if it.dose is not None else name)
        else:
            notes["unsupported"].append(kind)
    return " and ".join(parts), notes


def build_prompt(perturbation: str, sentence: Sequence[str]) -> str:
    return TEMPLATE_T10.format(num_genes=len(sentence), perturbation=perturbation,
                               control_cell_sentence=" ".join(sentence))


def max_new_tokens(n_genes: int, prompt_tokens: int, max_model_len: int) -> int:
    return min(TOKENS_PER_GENE_LIMIT * n_genes + EXTRA_TOKENS, max_model_len - prompt_tokens)


def clean_completion(text: str) -> str:
    return text.lstrip().split("\n", 1)[0].strip().rstrip(".").strip()


@dataclass
class RankModel:
    slope: float
    intercept: float
    r_squared: float
    n_points: int
    floor: float = 0.0

    def value(self, rank) -> np.ndarray:
        return np.maximum(self.intercept + self.slope * np.log10(1.0 + np.asarray(rank, np.float64)), self.floor)

    def to_dict(self) -> dict[str, Any]:
        return {"slope": self.slope, "intercept": self.intercept, "r_squared": self.r_squared,
                "n_points": self.n_points, "floor": self.floor,
                "formula": "log1p(mean tp10k) = intercept + slope * log10(1 + rank), rank 0-based"}


def fit_rank_model(values_log1p: np.ndarray) -> RankModel:
    """OLS of the sorted (descending) positive log1p values on log10(1 + rank)."""
    y = np.sort(np.asarray(values_log1p, np.float64)[np.asarray(values_log1p) > 0])[::-1]
    x = np.log10(1.0 + np.arange(len(y)))
    if len(y) < 3:
        return RankModel(0.0, float(y.mean()) if len(y) else 0.0, float("nan"), int(len(y)))
    A = np.stack([np.ones_like(x), x], 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss if ss > 0 else float("nan")
    return RankModel(float(coef[1]), float(coef[0]), r2, int(len(y)))


@dataclass
class ParsedSentence:
    genes: list[str]  # distinct in-universe genes, first occurrence order
    n_tokens: int
    n_unknown: int
    n_repeats: int
    ranked: list[tuple[str, int]] = field(default_factory=list)  # (gene, +1 up / -1 down) by |Δ̂| desc
    up: list[str] = field(default_factory=list)
    down: list[str] = field(default_factory=list)


def parse_sentence(text: str, universe: Universe) -> ParsedSentence:
    words = clean_completion(text).split()
    genes, seen, unk, rep = [], set(), 0, 0
    for w in words:
        g = w.strip(",;").upper()
        if g not in universe.order:
            unk += 1
        elif g in seen:
            rep += 1
        else:
            seen.add(g)
            genes.append(g)
    return ParsedSentence(genes, len(words), unk, rep)


def readout(parsed: ParsedSentence, control: Sequence[str], universe: Universe, model: RankModel) -> np.ndarray:
    """Δ̂ over ``universe`` (rank-model values: predicted sentence - control sentence); fills parsed.ranked/up/down
    with the genes the model moved, ordered by |Δ̂| (ties by universe order)."""
    pred = np.zeros(len(universe.genes))
    ctrl = np.zeros(len(universe.genes))
    for r, g in enumerate(parsed.genes):
        pred[universe.order[g]] = model.value(r)
    for r, g in enumerate(control):
        if g in universe.order:
            ctrl[universe.order[g]] = model.value(r)
    d = pred - ctrl
    nz = np.flatnonzero(np.abs(d) > 0)
    nz = nz[np.lexsort((nz, -np.abs(d[nz])))]
    parsed.ranked = [(universe.genes[i], 1 if d[i] > 0 else -1) for i in nz]
    parsed.up = [g for g, s in parsed.ranked if s > 0]
    parsed.down = [g for g, s in parsed.ranked if s < 0]
    return d


def log1p_values(mean_tp10k: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(mean_tp10k, np.float64), 0.0))


__all__ = ["TEMPLATE_T10", "TOP_GENES", "Universe", "control_sentence", "perturbation_phrase", "build_prompt",
           "max_new_tokens", "clean_completion", "RankModel", "fit_rank_model", "ParsedSentence", "parse_sentence",
           "readout", "log1p_values"]
