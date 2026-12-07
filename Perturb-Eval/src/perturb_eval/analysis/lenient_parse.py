"""Registered lenient-parse SENSITIVITY for chat systems (DR-032). Never the primary result.

Primary scoring stays strict (DR-025: malformed JSON is a model failure, counted in every denominator). The G6 pilot
showed two malformations that are unambiguous to repair without guessing any value:

* ``stray_quote_after_number``: a double quote glued to a numeric literal in VALUE position, before ``,`` ``}`` or
  ``]`` (``{"up": 0.2, "down": 0.8"}``). The scan tracks JSON string state, so only a quote OUTSIDE every string is
  dropped: ``"q01"`` or ``"x: 3"`` are never altered. The number keeps its exact text.
* ``complete_object_then_trailing``: a complete, valid JSON object with an ``answers`` key followed by stray closers
  or text (``{...}}`` / ``{...}]}``). The strict extractor scans backwards from the last ``}``, so a stray closer
  hides an otherwise complete answer. Here the object is found by a forward decode instead.

Nothing else is repaired: a list split into several lists, an unescaped quote inside a string, truncation, or a
missing key stay invalid exactly as in the primary scoring. The repaired text then goes through the SAME strict
``prompting.parse`` (duplicate keys, non-finite literals, DR-025 tolerances, per-query rules), so a repair can only
turn an ``unparseable_json`` request into one that the primary parser would have accepted had the JSON been
well-formed. A request that parses strictly is never re-parsed: its lenient result IS its strict result.

The module is outside ``models/prompting.py`` on purpose: the text protocol (and so every chat system-config hash
and request id) is unchanged, and the sensitivity is computed host-side from the ledger's raw native outputs, with no
regeneration.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import prompting

LENIENT_VERSION = "pe-lenient-parse-1"
CHAT_ENGINE_PREFIX = "vllm-chat:"
_NUM_VALUE_TAIL = re.compile(r":\s*-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")
_CLOSER_AHEAD = re.compile(r"\s*[,}\]]")
REPAIRS = ("stray_quote_after_number", "complete_object_then_trailing")
_FENCE = re.compile(r"```(?:json)?")


def _body(text: str) -> str:
    """The same view of the output the strict extractor sees: reasoning removed, fences removed."""
    body = prompting.THINK_RE.sub("", text)
    if "</think>" in body:
        body = body.rsplit("</think>", 1)[1]
    return _FENCE.sub("", body)


def strip_stray_number_quotes(body: str) -> tuple[str, int]:
    """Drop a ``"`` that sits OUTSIDE any string, glued to a numeric object value (``:<number>"``) and followed by
    ``,`` ``}`` or ``]``. String state is tracked (escapes included) from the first ``{``, so a quote that closes a
    string such as ``"x: 3"`` is never touched. -> (text, number of quotes dropped)."""
    start = body.find("{")
    if start < 0:
        return body, 0
    out: list[str] = list(body[:start])
    in_str = esc = False
    n = 0
    for i in range(start, len(body)):
        ch = body[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            if _NUM_VALUE_TAIL.search("".join(out[-48:])) and _CLOSER_AHEAD.match(body, i + 1):
                n += 1
                continue
            in_str = True
        out.append(ch)
    return "".join(out), n


def _strict_loads(s: str) -> Any:
    return json.loads(s, object_pairs_hook=prompting._no_dupes,
                      parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite literal {c}")))


def _complete_answers_object(body: str) -> str | None:
    """Forward decode from every ``{``; among complete dicts with an ``answers`` key, the one that ENDS last (the
    final answer, as in the strict rule), outermost on ties. Returns its exact source text."""
    dec = json.JSONDecoder(object_pairs_hook=prompting._no_dupes,
                           parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite literal {c}")))
    best: tuple[int, int] | None = None
    for m in re.finditer(r"\{", body):
        try:
            obj, end = dec.raw_decode(body, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and "answers" in obj:
            if best is None or end > best[1] or (end == best[1] and m.start() < best[0]):
                best = (m.start(), end)
    return None if best is None else body[best[0]:best[1]]


def _extracts(body: str) -> bool:
    try:
        prompting._final_json(body)
        return True
    except ValueError:
        return False


def repair(text: str) -> tuple[str | None, list[str]]:
    """-> (repaired JSON text the strict parser accepts at the JSON level, repairs applied) or (None, attempted).
    Candidates in a fixed order, first success wins: (1) numeric stray quotes only; (2) complete object in the
    original body; (3) both."""
    body = _body(text)
    fixed, n = strip_stray_number_quotes(body)
    if n and _extracts(fixed):
        return fixed, ["stray_quote_after_number"]
    obj = _complete_answers_object(body)
    if obj is not None:
        return obj, ["complete_object_then_trailing"]
    if n:
        obj = _complete_answers_object(fixed)
        if obj is not None:
            return obj, ["stray_quote_after_number", "complete_object_then_trailing"]
    return None, (["stray_quote_after_number"] if n else [])


@dataclass
class LenientResult:
    submission: dict[str, Any] | None
    status: str                   # status under the lenient parse
    code: str | None
    strict_status: str
    strict_code: str | None
    repairs: list[str] = field(default_factory=list)
    repaired: bool = False        # True only if a repair changed the outcome
    has_profiles: bool = False    # numeric/rank answers need profile artifacts: not host-scorable here


def lenient_parse(text: str, ep) -> LenientResult:
    sub, specs, rep = prompting.parse(text, ep)
    strict_status = rep.status if sub is not None and rep.n_answered > 0 else "invalid_output"
    strict_code = rep.code if sub is None else (None if rep.n_answered > 0 else "no_valid_answers")
    base = LenientResult(sub if strict_status != "invalid_output" else None, strict_status, strict_code,
                         strict_status, strict_code, has_profiles=bool(specs))
    if sub is not None or rep.code != "unparseable_json":
        return base
    fixed, repairs = repair(text)
    base.repairs = repairs
    if fixed is None:
        return base
    sub2, specs2, rep2 = prompting.parse(fixed, ep)
    if sub2 is None or rep2.n_answered == 0:
        base.code = rep2.code if sub2 is None else "no_valid_answers"
        return base
    return LenientResult(sub2, rep2.status, rep2.code, strict_status, strict_code, repairs, True, bool(specs2))


class LedgerIndex:
    """request_id -> (engine, raw native output path) for one run, loaded lazily per system."""

    def __init__(self, root: Path):
        self.root = root
        self._idx: dict[tuple[str, str], dict[str, tuple[str, str | None]]] = {}

    def get(self, run_id: str, system: str, request_id: str) -> tuple[str, Path | None] | None:
        key = (run_id, system)
        if key not in self._idx:
            d: dict[str, tuple[str, str | None]] = {}
            for p in sorted((self.root / "runs" / run_id / "ledger" / system).glob("*.jsonl")):
                for line in p.read_text().splitlines():
                    if line.strip():
                        j = json.loads(line)
                        d[j["request_id"]] = (j.get("engine", ""), (j.get("response") or {}).get("native_output_ref"))
            self._idx[key] = d
        hit = self._idx[key].get(request_id)
        if hit is None:
            return None
        eng, ref = hit
        return eng, (self.root / "runs" / run_id / ref) if ref else None
