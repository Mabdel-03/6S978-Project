"""Embedding-reading skills for the REPL arms (`skills` / `skills_cv` interfaces).

Unlike `seqtools`, these expose what Evo2-1B (BioReason's frozen DNA encoder) computes from the supplied
DNA, so an agent can read the biological representation numerically instead of only forwarding opaque
handles. Every value is precomputed on the host from the exact DNA in this task's condition (wt,
scramble, revert_ref, swap_pair, ...) and shipped in `inputs.json["dna_skills"]`; nothing here runs a
model and nothing reveals the queried row's gold label.

Two regimes (reported separately; `dna_skills["regime"]`):
  free  label-free only: Evo2 likelihood change and embedding-change profile, with percentiles against
        the unlabeled reference distribution of all cohort wt pairs.
  cv    free + label-trained readouts fitted INSIDE the cohort with the queried DNA pair (and any swap
        donor's pair) held out: a linear probe on Evo2 embeddings and nearest held-in pairs. This is the
        same transductive protocol as the 0.73 Evo2-probe baseline (analysis/evo2_probe.py, regime A).

Schema of `dna_skills` (written by dnaharness.skills.build):
  regime, variant_effect{...}, embedding_delta{...}, probe[{label, p}] (cv), neighbors[{label, sim}] (cv)
"""
from __future__ import annotations

import difflib
from typing import Callable, Dict, List, Optional

from .prompts import KEGG_LABELS

_NO_DNA = "No DNA was supplied for this task, so no embedding-derived evidence is available."


def _fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


BASE_TOOLS = ("variant_effect", "embedding_delta", "normalize_label")
CV_TOOLS = ("embedding_probe", "similar_variants")


def _is_cv(dna_skills: Optional[dict]) -> bool:
    return str((dna_skills or {}).get("regime", "")).startswith("cv")      # cv, cv_group


def tool_names(dna_skills: Optional[dict]) -> List[str]:
    """Tools this task exposes, in prompt order (`hide` lists ablated ones)."""
    hide = set((dna_skills or {}).get("hide", ()))
    return [t for t in BASE_TOOLS + (CV_TOOLS if _is_cv(dna_skills) else ()) if t not in hide]


def make_tools(dna_skills: Optional[dict]) -> Dict[str, dict]:
    """Return rlms custom_tools entries {name: {"tool": fn, "description": str}} for this task."""
    cv = _is_cv(dna_skills)
    # no_dna tasks carry only {"regime": ...}: the same tools exist (matched tool set across conditions)
    # but report that no DNA evidence is available.
    s = dna_skills if (dna_skills or {}).get("variant_effect") else {}

    def variant_effect() -> dict:
        """Evo2 log-likelihood change from reference to variant."""
        if not s:
            return {"note": _NO_DNA}
        out = dict(s["variant_effect"])
        out["how_to_read"] = (
            "delta_ll = log P(variant) - log P(reference) under Evo2 (summed over the window). Negative means "
            "Evo2 finds the variant less likely than the reference, the standard zero-shot signal that a variant is "
            "disruptive. site_delta is the same comparison at the edited base(s) only. percentile ranks delta_ll "
            "among all cohort reference/variant pairs (0 = most disruptive). Exactly 0 means the two sequences are "
            "identical.")
        return out

    def embedding_delta() -> dict:
        """Where and how strongly Evo2's internal representation changes between reference and variant."""
        if not s:
            return {"note": _NO_DNA}
        out = dict(s["embedding_delta"])
        out["how_to_read"] = (
            "Evo2 reads left to right, so its per-position embeddings (layer blocks.20.mlp.l3, the input to "
            "BioReason's DNA projection) are identical before the first edited base. peak = largest per-position "
            "L2 change, peak_offset = where (0-based in the window), span = positions whose change exceeds 10% of "
            "the peak, cosine_mean = cosine similarity of the mean reference and variant embeddings, profile = "
            "mean change in 16 equal bins along the window. percentile ranks peak among cohort pairs "
            "(100 = largest change).")
        return out

    def embedding_probe(k: int = 5) -> list:
        """Top-k disease probabilities from a linear probe on Evo2 embeddings (cv regime)."""
        if not s:
            return [{"note": _NO_DNA}]
        return list(s.get("probe", []))[: max(1, int(k))]

    def similar_variants(k: int = 5) -> list:
        """The k most similar held-in DNA pairs in Evo2 embedding space, with their disease labels (cv)."""
        if not s:
            return [{"note": _NO_DNA}]
        return list(s.get("neighbors", []))[: max(1, int(k))]

    def normalize_label(text: str, n: int = 3) -> list:
        """Closest disease names from the closed answer list for a free-text guess."""
        t = (text or "").strip().lower()
        exact = [l for l in KEGG_LABELS if l == t]
        if exact:
            return exact
        contains = [l for l in KEGG_LABELS if t and (t in l or l in t)]
        close = difflib.get_close_matches(t, KEGG_LABELS, n=n, cutoff=0.0)
        seen, out = set(), []
        for l in contains + close:
            if l not in seen:
                seen.add(l)
                out.append(l)
        return out[:n]

    tools: Dict[str, dict] = {
        "variant_effect": {"tool": variant_effect, "description":
            "variant_effect() -> dict: Evo2 log-likelihood change reference->variant (delta_ll, site_delta, "
            "percentile; negative = variant less likely, i.e. predicted disruptive)"},
        "embedding_delta": {"tool": embedding_delta, "description":
            "embedding_delta() -> dict: where and how much Evo2's per-position embedding changes "
            "(peak, peak_offset, span, cosine_mean, 16-bin profile, percentile)"},
        "normalize_label": {"tool": normalize_label, "description":
            "normalize_label(text, n=3) -> list[str]: closest names in the closed disease list "
            "(use it before submitting so the answer is copied verbatim)"},
    }
    if cv:
        tools["embedding_probe"] = {"tool": embedding_probe, "description":
            "embedding_probe(k=5) -> list[{label, p}]: disease probabilities from a linear probe on Evo2 "
            "embeddings, trained on OTHER cohort DNA pairs (this pair held out). Strong but fallible evidence."}
        tools["similar_variants"] = {"tool": similar_variants, "description":
            "similar_variants(k=5) -> list[{label, sim, same_question}]: most similar OTHER DNA pairs in Evo2 "
            "embedding space and their disease labels (cosine similarity of variant-minus-reference embeddings)"}
    return {k: v for k, v in tools.items() if k in tool_names(dna_skills)}


def readouts_text(dna_skills: Optional[dict]) -> str:
    """Everything the skill tools would return, as one JSON block (single-call `direct:skills` control)."""
    import json
    t = make_tools(dna_skills)
    out = {name: t[name]["tool"]() for name in tool_names(dna_skills) if name != "normalize_label"}
    return json.dumps(out, indent=1)


SKILLS_PROMPT = """
Embedding skills: the functions `variant_effect()`, `embedding_delta()` and `normalize_label(text)` (and, when listed, `embedding_probe()` and `similar_variants()`) read what Evo2, a DNA language model, computes from THIS task's reference and variant DNA. They are evidence about the DNA itself; weigh them against the question text, and say in your reasoning which evidence decided the answer. Always pass your final choice through `normalize_label` and submit one of the names it returns.
"""
