"""Deterministic, model-blind canonicalization of answers before judging (DR-001; no LLM rewriting).

* Typed claims are rendered into one fixed table, in submission order (claim_index = row number).
* The rationale loses ``<think>`` blocks (closed, or an unclosed leading block), markdown emphasis/headers/code
  fences, and runs of whitespace; self-identifying strings (model, product, lab names) become ``[ID]``; it is then
  capped at ``answer_word_cap`` words with an explicit ``[truncated]`` marker.
* Every transformation is recorded so a reviewer can audit what the judge saw.

``scan_for_identity`` is the prompt-scan test: no system id, run id, served-model name or redaction term may
appear in a judge request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_LEADING_UNCLOSED = re.compile(r"^.*?</think>", re.S | re.I)
_THINK_OPEN_TAIL = re.compile(r"<think>.*$", re.S | re.I)
_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n?|```")
_HEADER = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_EMPH = re.compile(r"(?<![A-Za-z0-9])(\*\*|__|\*|_|`)(?=\S)(.+?)(?<=\S)\1(?![A-Za-z0-9])", re.S)
_BULLET = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Canonical:
    claims_table: str
    rationale: str
    n_claims: int
    transforms: dict[str, Any] = field(default_factory=dict)

    def as_block(self, item_id: str) -> str:
        return (f"ANSWER item_id={item_id}\n\nCLAIMS ({self.n_claims})\n{self.claims_table}\n\n"
                f"RATIONALE\n{self.rationale or '(none)'}")


def _redactor(terms: Iterable[str]) -> re.Pattern | None:
    ts = sorted({t for t in terms if t}, key=len, reverse=True)
    if not ts:
        return None
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(t) for t in ts) + r")(?![A-Za-z0-9])", re.I)


def strip_think(text: str) -> tuple[str, int]:
    n = len(_THINK_CLOSED.findall(text))
    out = _THINK_CLOSED.sub(" ", text)
    if "</think>" in out.lower():  # chat templates that pre-open <think> leave only the closing tag
        out = _THINK_LEADING_UNCLOSED.sub(" ", out, count=1)
        n += 1
    if "<think>" in out.lower():  # a block that never closed (length-limited): drop it to the end
        out = _THINK_OPEN_TAIL.sub(" ", out)
        n += 1
    return out, n


def normalize_markdown(text: str) -> str:
    text = _FENCE.sub(" ", text)
    text = _HEADER.sub("", text)
    text = _BULLET.sub("", text)
    prev = None
    while prev != text:  # nested emphasis
        prev, text = text, _EMPH.sub(r"\2", text)
    return _WS.sub(" ", text).strip()


def redact(text: str, terms: Iterable[str]) -> tuple[str, int]:
    rx = _redactor(terms)
    if rx is None:
        return text, 0
    out, n = rx.subn("[ID]", text)
    return out, n


def cap_words(text: str, cap: int) -> tuple[str, bool, int]:
    words = text.split(" ") if text else []
    if len(words) <= cap:
        return text, False, len(words)
    return " ".join(words[:cap]) + " [truncated]", True, len(words)


def _cell(x: Any) -> str:
    s = "" if x is None else str(x)
    return _WS.sub(" ", s.replace("|", "/")).strip()


def claims_table(claims: list[dict], terms: Iterable[str]) -> tuple[str, int]:
    head = ("| # | subject | relation | object | molecular_layer | context_scope | evidence_ids | confidence | "
            "assumption | diagnostic_prediction |\n|---|---|---|---|---|---|---|---|---|---|")
    rows, n_red = [], 0
    for i, c in enumerate(claims):
        dp = c.get("diagnostic_prediction")
        dps = f"{dp['arm_id']}: {dp['predicted_label']}" if dp else ""
        cells = [str(i), c.get("subject"), c.get("relation"), c.get("object"), c.get("molecular_layer"),
                 c.get("context_scope"), ", ".join(c.get("evidence_ids") or []), f"{float(c.get('confidence', 0)):.2f}",
                 "yes" if c.get("assumption") else "no", dps]
        out = []
        for x in cells:
            t, k = redact(_cell(x), terms)
            n_red += k
            out.append(t)
        rows.append("| " + " | ".join(out) + " |")
    return head + ("\n" + "\n".join(rows) if rows else "\n(no claims)"), n_red


def canonicalize(submission: dict, *, terms: Iterable[str], word_cap: int) -> Canonical:
    terms = list(terms)
    claims = list(submission.get("claims") or [])
    table, red_t = claims_table(claims, terms)
    raw = submission.get("rationale") or ""
    t, n_think = strip_think(raw)
    t = normalize_markdown(t)
    t, red_r = redact(t, terms)
    t, truncated, n_words = cap_words(t, word_cap)
    return Canonical(claims_table=table, rationale=t, n_claims=len(claims),
                     transforms={"think_blocks_removed": n_think, "redactions_table": red_t,
                                 "redactions_rationale": red_r, "rationale_words_before_cap": n_words,
                                 "truncated": truncated, "word_cap": word_cap})


def scan_for_identity(request: dict, forbidden: Iterable[str]) -> list[str]:
    """Return every forbidden token found anywhere in a serialized request (empty list = blind)."""
    import json

    blob = json.dumps(request, ensure_ascii=False).lower()
    hits = []
    for f in forbidden:
        if not f:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(f.lower()) + r"(?![a-z0-9])", blob):
            hits.append(f)
    return sorted(set(hits))
