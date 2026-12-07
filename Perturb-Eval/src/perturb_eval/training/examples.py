"""Deterministic training examples in the benchmark's C2S inference protocol (DR-024; models/c2s.py, DR-006).

One example = (perturbation phrase, control sentence, perturbed sentence):

* phrase: ``models.c2s.perturbation_phrase`` on the intervention exactly as the task builders write it
  (``tasks.measured.intervention_of``: sorted HGNC targets; compound name + dose in nM) with the HGNC approved symbol
  that the episode's gene-annotation evidence carries;
* control sentence: ``models.c2s.control_sentence`` (top 1,000 genes, ties by symbol) of the pseudobulk mean TP10k
  of a random subset of the arm's MATCHED control cells (same file, context and, for sci-Plex3, plates), computed
  with the same arithmetic as the public control assets (``tasks.assets``: z = float32 log1p TP10k per cell,
  mean_tp10k = mean(expm1(float64 z)) cast to float32, then ``c2s.log1p_values``);
* perturbed sentence: the same rule on a random subset of the arm's cells.

Draws are keyed by SHA-256(seed salt, profile, node, resample) through a Philox generator, so the example list is a
pure function of the selection and the canonical stores. Prompt = ``c2s.build_prompt`` (TEMPLATE_T10 verbatim, the
exact string the C2S engine sends); response = ``" ".join(genes) + "."`` (tutorial-10 answer template) + EOS.
"""

from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..models import c2s
from .select import ArmRef


# ----------------------------------------------------------------------------------------------- phrase

def intervention_ns(arm: ArmRef) -> SimpleNamespace:
    """The arm's intervention with the attributes ``c2s.perturbation_phrase`` reads (= tasks.measured.intervention_of)."""
    if arm.modality == "chemical":
        name = str(arm.compound_id).split(":", 1)[1]
        return SimpleNamespace(kind="chemical", targets=[name], dose=SimpleNamespace(value=float(arm.dose_value),
                                                                                    unit="nM"),
                               compound=SimpleNamespace(name=name))
    return SimpleNamespace(kind=arm.modality, targets=sorted(arm.targets), dose=None, compound=None)


def phrase_for(arm: ArmRef, symbol_of) -> str | None:
    """None when the engine would refuse the intervention (``unsupported``) or the phrase is empty."""
    it = intervention_ns(arm)
    sym = {t: (symbol_of(t) or "unknown_symbol") for t in it.targets if str(t).startswith("HGNC:")}
    text, notes = c2s.perturbation_phrase([it], sym)
    if notes["unsupported"] or not text:
        return None
    return text


# ----------------------------------------------------------------------------------------------- draws

def draw_key(salt: str, profile: str, node: str, resample: int) -> bytes:
    return hashlib.sha256("\x1f".join([salt, profile, node, str(resample)]).encode()).digest()


def rng_for(salt: str, profile: str, node: str, resample: int) -> tuple[np.random.Generator, str]:
    h = draw_key(salt, profile, node, resample)
    key = np.frombuffer(h[:16], dtype=np.uint64)
    return np.random.Generator(np.random.Philox(key=key)), h[:8].hex()


def subset_sizes(n_ctrl: int, n_arm: int, control_cells: int, perturbed_fraction: float) -> tuple[int, int]:
    return min(n_ctrl, control_cells), max(1, min(n_arm, math.ceil(perturbed_fraction * n_arm)))


def draw_subsets(rng: np.random.Generator, n_ctrl: int, n_arm: int, control_cells: int,
                 perturbed_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Sorted control-pool and arm-cell indices (no replacement). Control first, then arm: fixed draw order."""
    kc, kp = subset_sizes(n_ctrl, n_arm, control_cells, perturbed_fraction)
    c = np.sort(rng.choice(n_ctrl, size=kc, replace=False)) if kc < n_ctrl else np.arange(n_ctrl)
    p = np.sort(rng.choice(n_arm, size=kp, replace=False)) if kp < n_arm else np.arange(n_arm)
    return c.astype(np.int64), p.astype(np.int64)


def pseudobulk_mean_tp10k(z: np.ndarray) -> np.ndarray:
    """Exactly the public control asset's ``mean_tp10k`` arithmetic (tasks.assets.build_control_assets)."""
    return np.expm1(np.asarray(z).astype(np.float64)).mean(0).astype(np.float32)


def sentence(symbols: Sequence[str], mean_tp10k: np.ndarray, top_k: int = c2s.TOP_GENES) -> list[str]:
    """The C2S engine's sentence rule on a mean-TP10k profile (services.c2s_engine.C2SRuntime.control)."""
    return c2s.control_sentence([str(s) for s in symbols], c2s.log1p_values(mean_tp10k), top_k)


# ----------------------------------------------------------------------------------------------- records

def example_id(profile: str, node: str, resample: int, partition: str) -> str:
    return hashlib.sha256(f"pe-c2s-adapt\x1f{profile}\x1f{partition}\x1f{node}\x1f{resample}".encode()).hexdigest()[:20]


def make_record(profile: str, partition: str, arm: ArmRef, resample: int, seed_hex: str, phrase: str,
                control_genes: list[str], target_genes: list[str], n_ctrl_pool: int, n_ctrl: int, n_pert: int,
                handle: str) -> dict[str, Any]:
    return {"example_id": example_id(profile, arm.node, resample, partition), "profile": profile,
            "partition": partition, "node": arm.node, "condition_id": arm.condition_id, "source_id": arm.source_id,
            "store": arm.stem, "context_key": arm.context_key, "control_group": arm.control_group,
            "control_handle": handle, "resample": resample, "seed": seed_hex, "phrase": phrase,
            "n_control_pool": int(n_ctrl_pool), "n_control_cells": int(n_ctrl), "n_arm_cells": int(arm.n_cells),
            "n_perturbed_cells": int(n_pert), "control_genes": " ".join(control_genes),
            "target_genes": " ".join(target_genes)}


def canonical_line(rec: Mapping[str, Any]) -> bytes:
    return (json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def canonical_bytes(recs: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_line(r) for r in sorted(recs, key=lambda r: r["example_id"]))


def examples_sha256(recs: Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_bytes(recs)).hexdigest()


# ----------------------------------------------------------------------------------------------- prompt / tokens

def prompt_of(rec: Mapping[str, Any]) -> str:
    """The exact string the C2S engine sends for this (phrase, control sentence): TEMPLATE_T10 verbatim."""
    return c2s.build_prompt(rec["phrase"], rec["control_genes"].split())


def response_of(genes: Sequence[str]) -> str:
    return " ".join(genes) + "."  # tutorial-10 answer_template "{perturbed_cell_sentence}."


def tokenize_example(tok, rec: Mapping[str, Any], max_model_len: int, response_special_tokens: bool = False
                     ) -> dict[str, Any]:
    """Prompt ids (tokenizer defaults, as vLLM's completions endpoint), response ids (+ EOS) within the inference
    generation budget ``c2s.max_new_tokens``. A response over budget drops whole trailing genes (recorded)."""
    prompt = prompt_of(rec)
    p_ids = list(tok(prompt)["input_ids"])
    n_ctrl = len(rec["control_genes"].split())
    budget = c2s.max_new_tokens(n_ctrl, len(p_ids), max_model_len)
    genes = rec["target_genes"].split()
    eos = tok.eos_token_id

    def resp(k: int) -> list[int]:
        return list(tok(response_of(genes[:k]), add_special_tokens=response_special_tokens)["input_ids"]) + [eos]

    r_ids = resp(len(genes))
    k = len(genes)
    if len(r_ids) > budget:
        lo, hi = 0, len(genes)  # largest k with len(resp(k)) <= budget
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(resp(mid)) <= budget:
                lo = mid
            else:
                hi = mid - 1
        k = lo
        r_ids = resp(k)
    if budget < c2s.MIN_NEW_TOKENS or len(r_ids) > budget or len(p_ids) + len(r_ids) > max_model_len:
        return {"prompt_ids": p_ids, "response_ids": [], "budget": budget, "genes_kept": 0, "skipped": True}
    return {"prompt_ids": p_ids, "response_ids": r_ids, "budget": budget, "genes_kept": k,
            "genes_dropped": len(genes) - k, "skipped": False}
