"""In-sandbox copy of bio-mirage `input_use/metrics/dna.py` label extraction (verbatim logic).

Used only by the convenience verifier (tests/score.py). Authoritative scores are recomputed on the
host from /logs/agent/answer.txt with the imported bio-mirage module (dnaharness.data.labels);
tests/test_scoring.py asserts this copy and bio-mirage agree.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Tuple


def normalize_label_text(text) -> str:
    if text is None:
        return ""
    n = text.strip().lower().replace("\n", " ")
    n = re.sub(r"[^\w\s\-'/]", " ", n)
    n = re.sub(r"\s+", " ", n)
    return n.strip()


def extract_predicted_label(generation: str, labels: Iterable[str]) -> Tuple[Optional[str], str]:
    full = generation or ""
    seg = full
    if "<|im_start|>assistant" in seg:
        seg = seg.rsplit("<|im_start|>assistant", 1)[-1]
    if "Answer:" in seg:
        seg = seg.rsplit("Answer:", 1)[-1]
    if "<|im_end|>" in seg:
        seg = seg.split("<|im_end|>", 1)[0]
    seg = seg.strip()
    na, nf = normalize_label_text(seg), normalize_label_text(full)
    norm = sorted(((normalize_label_text(l), l) for l in labels if normalize_label_text(l)),
                  key=lambda x: len(x[0]), reverse=True)
    for n, raw in norm:
        if n in na:
            return raw, seg
    for n, raw in norm:
        if n in nf:
            return raw, seg
    return None, seg


def canonical_gold(gold: str) -> str:
    return normalize_label_text((gold or "").split(";")[0].strip())


def score(answer_text: Optional[str], gold: str, labels) -> dict:
    text = answer_text or ""
    gen = text if "Answer:" in text else f"Answer: {text}"
    pred, seg = extract_predicted_label(gen, labels)
    correct = pred is not None and normalize_label_text(pred) == canonical_gold(gold)
    return {"predicted_label": pred, "correct": bool(correct), "mapped": pred is not None,
            "segment": seg}


# ------------------------------------------------------------------ strict binary scoring (task_kind "vep")
# The KEGG matcher above takes the LONGEST contained label and falls back to the whole generation, which is
# unsafe for a binary vocabulary ("not pathogenic" / "likely pathogenic" would map to "pathogenic", and any
# mention in the reasoning would count). Here the final answer must be exactly one of the two words.

BINARY_LABELS = ("benign", "pathogenic")


def extract_binary_label(answer_text):
    """(label or None, segment). Segment = text after the last 'Answer:' (whole text if absent), first
    non-empty line, stripped of markdown/quotes/trailing punctuation, lower-cased. Exact match only."""
    seg = answer_text or ""
    if "<|im_start|>assistant" in seg:
        seg = seg.rsplit("<|im_start|>assistant", 1)[-1]
    if "Answer:" in seg:
        seg = seg.rsplit("Answer:", 1)[-1]
    if "<|im_end|>" in seg:
        seg = seg.split("<|im_end|>", 1)[0]
    lines = [l for l in seg.strip().splitlines() if l.strip()]
    seg = lines[0] if lines else ""
    norm = re.sub(r"^[\s*_`'\"\[\(]+|[\s*_`'\"\]\).!:;,]+$", "", seg).strip().lower()
    return (norm if norm in BINARY_LABELS else None), seg.strip()


def score_binary(answer_text, gold: str) -> dict:
    pred, seg = extract_binary_label(answer_text)
    g = (gold or "").strip().lower()
    if g not in BINARY_LABELS:
        raise ValueError(f"binary gold must be one of {BINARY_LABELS}, got {gold!r}")
    return {"predicted_label": pred, "correct": pred == g, "mapped": pred is not None, "segment": seg}


# ------------------------------------------------------------------ panel scoring (task_kind "vep_panel")
# A panel lists K variants with ids v01..vK; the answer is the set of ids judged pathogenic. Valid answers are
# exactly "none" or ids separated by commas / whitespace (brackets and quotes around a Python list are
# tolerated). Any other token, or an id not in the panel, makes the answer invalid (strict, like score_binary).

_PANEL_ID = re.compile(r"v\d{2}")


def extract_panel_ids(answer_text, ids):
    """(frozenset of ids, segment), or (None, segment) when the answer is not a valid id list."""
    seg = answer_text or ""
    if "<|im_start|>assistant" in seg:
        seg = seg.rsplit("<|im_start|>assistant", 1)[-1]
    if "Answer:" in seg:
        seg = seg.rsplit("Answer:", 1)[-1]
    if "<|im_end|>" in seg:
        seg = seg.split("<|im_end|>", 1)[0]
    lines = [l for l in seg.strip().splitlines() if l.strip()]
    seg = lines[0].strip() if lines else ""
    body = re.sub(r"^[\s*_`\[\(\{]+|[\s*_`\]\)\}.!:;]+$", "", seg).strip()
    if body.lower().strip("'\"") == "none":
        return frozenset(), seg
    toks = [t.strip("'\"").lower() for t in re.split(r"[\s,;]+", body) if t.strip("'\"")]
    if not toks or not all(_PANEL_ID.fullmatch(t) for t in toks) or not set(toks) <= set(ids):
        return None, seg
    return frozenset(toks), seg


def score_panel(answer_text, gold_pathogenic, ids) -> dict:
    """Set metrics of one panel answer. Invalid answers score every variant as wrong (n_correct = 0)."""
    pred, seg = extract_panel_ids(answer_text, ids)
    gold = set(gold_pathogenic)
    if pred is None:
        return {"valid": False, "predicted": None, "tp": 0, "fp": 0, "fn": len(gold), "f1": 0.0,
                "n_correct": 0, "n": len(ids), "exact": False, "segment": seg}
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    f1 = 1.0 if not (tp or fp or fn) else 2 * tp / (2 * tp + fp + fn)
    n_correct = sum((i in pred) == (i in gold) for i in ids)
    return {"valid": True, "predicted": sorted(pred), "tp": tp, "fp": fp, "fn": fn, "f1": f1,
            "n_correct": n_correct, "n": len(ids), "exact": pred == gold, "segment": seg}
