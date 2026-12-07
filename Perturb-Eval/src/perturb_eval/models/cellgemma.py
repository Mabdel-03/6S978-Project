"""CellGemma native protocol (``google/cellgemma-e4b`` @6212145e; model card "Getting Started" / "Best Practices").

Ported from bio_reasoning ``src/bioreason/systems/cellgemma/core.py`` + ``prep.py`` @8aac22f (same author, same
pinned snapshot), vectorized with numpy and changed as the plan states (decision record DR-016):

* **Source cell = control pseudocell.** The card feeds ONE control cell, library-normalized to the decoder's target
  sum then log1p. Perturb-Eval gives every system the same public input, the matched-control pseudobulk, so the
  adapter feeds its single-cell analogue: the control mean of library-normalized expression (``mean_tp10k`` of the
  public control asset), restricted to the decoder's gene universe, rescaled to the decoder's target sum, log1p.
  Target sums: the released K562 control cells (``controls_sample.json``, all 12,142 after expm1); decoders without
  released cells use the matched controls' median library size from the public asset index.
* **Perturbation text** (card "Best Practices"): ``Gene knockdown: <KG sentence>`` per CRISPRi target (bare symbol
  when the gene has no sentence; counted); combinations are entries one after another; small molecules are
  ``Drug name:`` / ``Drug SMILES:`` (omitted when the episode has none; recorded) / ``Concentration: <x> uM``.
  CRISPRa has NO documented prefix: ``Gene activation: <KG sentence>`` is used and the system's CRISPRa results are
  ``exploratory`` (DR-016).
* **Decoding** = card: temperature 0.7 with the checkpoint's generation_config top_k 64 / top_p 0.95, 8,192 new
  tokens, stop at ``<turn|>`` (id 106) or ``<eos>`` (id 1). A truncated list is a complete native artifact (DR-005).
* **Output** ``+GENE`` / ``-GENE`` tokens; non-universe tokens dropped and counted; a gene's first place kept.
* **Reconstruction** (card ``reconstruct``): x̂ = baseline + decoder(residual features) for listed genes, baseline
  elsewhere; Δ̂ = x̂ − x_ctrl with baseline = max(0, x_ctrl + mean_delta_global). Ties in ``top_genes`` are broken
  by the decoder's gene order (the card's ``np.argsort`` is unstable and defines none).

Pure numpy + stdlib (py3.10-valid); no torch. Decoder weights are read with a minimal safetensors reader.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TURN_OPEN = "<bos><|turn>user\n"
TURN_CLOSE = "<turn|>\n<|turn>model\n"
EOT_ID, EOS_ID = 106, 1
TOP_K_GENES = 1000
TASK_ONE_HOT = (0.0,) * 7 + (1.0,)  # "mean_global residual" task of the card
EPS = 1e-6
MAX_EXP_ARG = 88.0
SAMPLING = {"temperature": 0.7, "top_k": 64, "top_p": 0.95}
MAX_NEW_TOKENS = 8192
CONTEXT = 16384

_DT = {"F32": "<f4", "F64": "<f8", "F16": "<f2", "I64": "<i8", "I32": "<i4"}


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    out = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        if meta["dtype"] not in _DT:
            raise ValueError(f"unsupported dtype {meta['dtype']} for {k}")
        a, b = meta["data_offsets"]
        out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], dtype=_DT[meta["dtype"]]).reshape(meta["shape"])
    return out


@dataclass
class Decoder:
    name: str
    genes: list[str]  # upper-case symbols, decoder order
    mean_delta: np.ndarray
    bn: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # weight, bias, running_mean, running_var
    layers: list[tuple[np.ndarray, np.ndarray]]
    target_sum: float | None
    order: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, snapshot: Path, name: str) -> "Decoder":
        root = Path(snapshot) / "decoders" / name
        md = json.loads((root / "mean_delta_global.json").read_text())
        genes = [g.upper() for g in md]
        if len(set(genes)) != len(genes):
            raise ValueError(f"decoder {name}: duplicate upper-case symbols")
        cfg = json.loads((root / "config.json").read_text())
        w = load_safetensors(root / "model.safetensors")
        n_lin = len(cfg["hidden_dims"]) + 1
        idx = sorted({int(k.split(".")[1]) for k in w if k.startswith("mlp.") and k.endswith(".weight")
                      and w[k].ndim == 2})
        if len(idx) != n_lin:
            raise ValueError(f"decoder {name}: {len(idx)} linear layers, config says {n_lin}")
        layers = [(w[f"mlp.{i}.weight"].astype(np.float64), w[f"mlp.{i}.bias"].astype(np.float64)) for i in idx]
        bn = tuple(w[f"bn0.{k}"].astype(np.float64) for k in ("weight", "bias", "running_mean", "running_var"))
        if bn[0].shape[0] != cfg["input_dim"] + 1:
            raise ValueError(f"decoder {name}: batch-norm width {bn[0].shape[0]} != input_dim + 1")
        return cls(name, genes, np.array([float(v) for v in md.values()], np.float64), bn, layers,
                   released_target_sum(snapshot, name), {g: i for i, g in enumerate(genes)})

    def raw(self, feats: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        w, b, m, v = self.bn
        x = np.concatenate([feats, ctrl[:, None]], axis=1)
        x = (x - m) / np.sqrt(v + 1e-5) * w + b
        for i, (W, bb) in enumerate(self.layers):
            x = x @ W.T + bb
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return x[:, 0]

    def delta(self, feats: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        x = self.raw(feats, ctrl)
        ctrl_safe = ctrl - np.where(x >= 0, EPS, -EPS)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            exp_term = np.minimum(x / ctrl_safe, MAX_EXP_ARG)
            neg = ctrl_safe * (np.exp(exp_term) - 1.0)
        return np.where(x > 0, x, neg) + EPS


def released_target_sum(snapshot: Path, name: str) -> float | None:
    p = Path(snapshot) / "controls_sample.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    if name not in c:
        return None
    sums = {round(float(np.expm1(np.asarray(x["expression"], np.float64)).sum())) for x in c[name]["cells"]}
    if len(sums) != 1:
        raise ValueError(f"{name}: released control cells have different library sums")
    return float(sums.pop())


def pseudocell(decoder: Decoder, asset_symbols: Sequence[str], mean_tp10k: np.ndarray,
               target_sum: float) -> tuple[np.ndarray, dict[str, int]]:
    """log1p(target_sum * share) over the decoder universe; genes the asset does not measure are 0 (absent)."""
    x = np.zeros(len(decoder.genes), np.float64)
    seen = 0
    for s, v in zip(asset_symbols, mean_tp10k):
        i = decoder.order.get(str(s).upper())
        if i is not None and s:
            x[i] += float(v)
            seen += 1
    tot = x.sum()
    if tot <= 0:
        raise ValueError("control asset has no expression on the decoder universe")
    return np.log1p(x * (target_sum / tot)), {"universe": len(decoder.genes), "measured_in_universe": seen}


def top_genes(values: np.ndarray, decoder: Decoder, k: int = TOP_K_GENES) -> str:
    idx = np.flatnonzero(values > 0)
    order = idx[np.lexsort((idx, -values[idx]))]  # value desc, then decoder order
    return " ".join(decoder.genes[i] for i in order[:k])


def build_prompt(perturbation_text: str, ctrl: np.ndarray, base: np.ndarray, decoder: Decoder) -> str:
    body = (f"{PREAMBLE}\n\n{perturbation_text}\n\n"
            f"Source: {top_genes(ctrl, decoder)}\n\n"
            f"Mean Global prediction: {top_genes(base, decoder)}\n"
            "Target: ")
    return f"{TURN_OPEN}{body}{TURN_CLOSE}"


def _fmt_uM(value: float, unit: str) -> str:
    f = {"nM": 1e-3, "uM": 1.0, "µM": 1.0, "mM": 1e3, "M": 1e6}[unit]
    return f"{value * f:g} uM"


def perturbation_text(interventions: Iterable[Any], kg: Mapping[str, str],
                      symbol_of: Mapping[str, str]) -> tuple[str, dict[str, Any]]:
    """-> (text, notes). ``interventions`` are schema objects (kind, targets, dose, compound)."""
    parts, notes = [], {"missing_kg": [], "crispra_undocumented_prefix": False, "smiles_omitted": False,
                        "unsupported": []}
    for it in interventions:
        kind = it.kind.value if hasattr(it.kind, "value") else str(it.kind)
        if kind in ("crispri", "crispra", "crispr_ko"):
            prefix = {"crispri": "Gene knockdown", "crispra": "Gene activation", "crispr_ko": "Gene knockout"}[kind]
            if kind == "crispra":
                notes["crispra_undocumented_prefix"] = True
            elif kind == "crispr_ko":
                notes["unsupported"].append(kind)
            for t in it.targets:
                sym = symbol_of.get(t, t.split(":", 1)[-1] if t.startswith("symbol:") else t).upper()
                s = kg.get(sym)
                if not s:
                    notes["missing_kg"].append(sym)
                parts.append(f"{prefix}: {s.strip() if s else sym}")
        elif kind == "chemical":
            name = (it.compound.name if it.compound else None) or it.targets[0]
            lines = [f"Drug name: {name}"]
            if it.compound and it.compound.smiles:
                lines.append(f"Drug SMILES: {it.compound.smiles}")
            else:
                notes["smiles_omitted"] = True
            if it.dose is not None:
                lines.append(f"Concentration: {_fmt_uM(float(it.dose.value), it.dose.unit)}")
            parts.append("\n".join(lines))
        else:
            notes["unsupported"].append(kind)
    return "\n".join(parts), notes


@dataclass
class Parsed:
    up: list[str]  # first-place, de-duplicated (rank endpoint, "listed" feature)
    down: list[str]
    ranked: list[tuple[str, int]]  # (gene, +1/-1) in output order, first place only
    n_tokens: int
    n_unknown: int
    n_repeats: int
    n_other: int
    card_up: list[str] = field(default_factory=list)  # the card's parse_genes lists: in-universe, repeats KEPT
    card_down: list[str] = field(default_factory=list)


def parse_output(text: str, decoder: Decoder) -> Parsed:
    up, down, ranked, seen = [], [], [], set()
    card_up, card_down = [], []
    toks = text.split()
    unk = rep = oth = 0
    for t in toks:
        if len(t) < 2 or t[0] not in "+-":
            oth += 1
            continue
        g = t[1:].upper()
        if g in decoder.order:
            (card_up if t[0] == "+" else card_down).append(g)
        if g not in decoder.order:
            unk += 1
        elif g in seen:
            rep += 1
        else:
            seen.add(g)
            (up if t[0] == "+" else down).append(g)
            ranked.append((g, 1 if t[0] == "+" else -1))
    return Parsed(up, down, ranked, len(toks), unk, rep, oth, card_up, card_down)


def reconstruct(parsed: Parsed, ctrl: np.ndarray, base: np.ndarray, decoder: Decoder) -> np.ndarray:
    """Δ̂ over the decoder universe = baseline + residual - control, with the card's exact list semantics:
    features come from the card's parse_genes lists (repeats kept: they shift later ranks and the list lengths),
    up rows before down rows, and a gene listed more than once takes the delta of its LAST row (the card's
    ``residual_vec[idxs] = deltas``; assigned explicitly here so it does not rely on numpy's duplicate-index order)."""
    resid = np.zeros_like(base)
    n_up, n_dn = float(len(parsed.card_up)), float(len(parsed.card_down))
    rows, idx = [], []
    for is_up, gl in ((1.0, parsed.card_up), (0.0, parsed.card_down)):
        for r, g in enumerate(gl):
            rows.append([is_up, float(r), n_up, n_dn, *TASK_ONE_HOT])
            idx.append(decoder.order[g])
    if rows:
        ii = np.array(idx)
        d = decoder.delta(np.array(rows, np.float64), base[ii])
        for i, v in zip(idx, d):
            resid[i] = v
    return base + resid - ctrl


def baseline(ctrl: np.ndarray, decoder: Decoder) -> np.ndarray:
    return np.maximum(0.0, ctrl + decoder.mean_delta)


def load_kg(snapshot: Path) -> dict[str, str]:
    return {k.upper(): v for k, v in json.loads((Path(snapshot) / "kg_sentences.json").read_text()).items()}


def change_to_p(kind: str, change: float) -> float:
    """Legacy monotone score (bio_reasoning R-CELL): |Δ|/(1+|Δ|) for DE, logistic for direction (uncalibrated)."""
    if kind == "de":
        return abs(change) / (1.0 + abs(change))
    return 1.0 / (1.0 + math.exp(-change)) if change >= 0 else math.exp(change) / (1.0 + math.exp(change))
