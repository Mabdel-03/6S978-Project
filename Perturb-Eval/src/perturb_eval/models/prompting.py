"""Shared text protocol for language systems (Qwen3, Mistral, Gemma-4-it, composite): public episode -> prompt, and
model text -> Submission (spec §9.5-§9.7, §11.2, §17).

Rendering uses ONLY the public episode plus the allowlisted public assets its handles name (matched-control
pseudobulk, training support observations, program definitions), read through ``PublicAssets`` from
``$PE/derived/public_assets/<v>``. Numeric context is rendered for the queried genes only (control mean, detection,
supplied measured support), never for genes the model is not asked about, so prompt size is bounded and the same
public inputs reach every system. A set readout has no per-gene rows: P04 ``mapped_universe`` asks about every
universe gene, and a legacy P01/P02 K562-Set cluster names a gene set whose membership is not public (D4). Its
baseline is the universe size plus the ``P04_BASELINE_GENES`` genes with the highest control mean, by approved
symbol, highest first, grouped in ``P04_BIN``-wide control-mean bins (text protocol 3, DR-042; the same top-1,000
control genes CellGemma's native ``Source`` sentence carries). Protocol 2 rendered an empty list for both.

Answer contract (stated in the prompt): one JSON object ``{"answers": [...]}`` after any reasoning. Per query:
* closed classes -> ``probabilities`` over exactly the listed classes (the scorer derives the label by argmax; we
  never ask for a separate label, so a label/probability contradiction cannot be produced by the adapter);
* numeric (synthetic_value) -> ``value``; optional ``predicted_effect`` for direction queries;
* P04 vector queries -> ``genes``: up to ``P04_MAX_GENES`` objects {gene, delta} (the adapter writes the
  delta_profile and the signed ranked list; in numeric_delta an unlisted eligible gene is scored as a predicted
  change of exactly 0, and the prompt says so (DR-028)). A gene is named by approved HGNC symbol or HGNC ID; the
  engine maps symbols with the locked HGNC table and counts unmapped names (DR-042);
* free_explanation -> ``summary`` (the scored text; I01) per query, and at top level, when the output contract allows
  them, typed ``claims`` (<= max_claims; required when claims_required; M01) and a ``rationale`` (<= the word cap).
  Claims are validated one by one against the Submission ``Claim`` model; an invalid claim is dropped and recorded,
  a claim list over the cap is dropped whole (never truncated), and the judge-side prechecks see what survived.

Parsing is strict but per-query: the final JSON object after ``</think>`` is parsed with duplicate-key rejection;
probabilities must be finite and non-negative over the declared classes (options a model leaves out carry zero mass
and are recorded as ``zero_filled``; an unknown key invalidates the answer), and are renormalized only when
their sum is within the rounding tolerance of 1 (``renorm_tol``: max(RENORM_TOL, K x 0.005) for K options, i.e. every
probability rounded to two decimals); anything else makes THAT answer absent (scored as missing, never silently
fixed). The parse report is returned alongside for the ledger.
"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schemas.base import SCHEMA_VERSION
from ..schemas.enums import ClaimRelation, MolecularLayer

RENORM_TOL = 0.02
ROUNDING_PER_OPTION = 0.005  # two-decimal rounding of each probability


def renorm_tol(n_options: int) -> float:
    """Largest |sum - 1| explained by rounding every probability to two decimals (at least RENORM_TOL)."""
    return max(RENORM_TOL, n_options * ROUNDING_PER_OPTION)
P04_MAX_GENES = 200
P04_BASELINE_GENES = 1000  # DR-042: = the top-1,000 control genes of CellGemma's native Source sentence
P04_BIN = 0.25  # control-mean bin width (log1p(counts per 10,000)) of the P04 universe listing
THINK_RE = re.compile(r"<think>.*?</think>", re.S)

SYSTEM_PROMPT = (
    "You are an expert in molecular and cellular biology answering structured questions about measured "
    "perturbation experiments or explicitly specified synthetic systems. Use only the information given and your "
    "own knowledge. When you are uncertain, express it through the probabilities. After any reasoning, output "
    "exactly one JSON object in the required format and nothing after it.")


class PublicAssets:
    """Read-only access to public assets by handle (the service allowlist)."""

    def __init__(self, root: Path | None):
        self.root = Path(root) if root else None
        self._idx: dict[str, Path] = {}
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.root and self.root.exists():
            for idx in self.root.rglob("index.json"):
                for h, rec in json.loads(idx.read_text()).items():
                    self._idx[h] = idx.parent / rec["path"]

    def get(self, handle: str) -> dict[str, Any] | None:
        if handle not in self._idx:
            return None
        with self._lock:  # engines call this from request threads
            hit = self._cache.get(handle)
            if hit is None:
                import numpy as np

                z = np.load(self._idx[handle], allow_pickle=False)
                hit = self._cache[handle] = {k: z[k] for k in z.files}
                if len(self._cache) > 64:
                    self._cache.pop(next(iter(self._cache)))
            return hit


def _symbols(ep) -> dict[str, str]:
    out = {}
    for e in ep.evidence:
        if e.kind == "gene_annotation":
            for m in re.finditer(r"(HGNC:\d+)=([^;.\s]+)", e.text):
                out[m.group(1)] = m.group(2)
    return out


def _readout_name(r, sym: dict[str, str]) -> str:
    if r.kind == "gene":
        if r.id.startswith("HGNC:"):
            return f"{sym.get(r.id, 'unknown_symbol')} ({r.id})"
        if r.id.startswith("symbol:"):
            return f"{r.id.split(':', 1)[1]} (legacy symbol, not HGNC-resolved)"
    return f"{r.kind} {r.id}"


def _ctx_text(c) -> str:
    parts = [f"species {c.species}"]
    for k in ("cell_line", "cell_type", "state", "donor", "protocol"):
        v = getattr(c, k)
        if v:
            parts.append(f"{k.replace('_', ' ')}: {v}")
    if c.time_value is not None:
        parts.append(f"time: {c.time_value:g} {c.time_unit}")
    return "; ".join(parts)


def _inter_text(i, sym: dict[str, str]) -> str:
    tg = ", ".join(f"{sym.get(t, t)} ({t})" if t.startswith("HGNC:") else t for t in i.targets)
    s = f"{i.intervention_id}: {i.kind.value} of {tg}"
    if i.dose is not None:
        s += f" at {i.dose.value:g} {i.dose.unit}"
    if getattr(i, "context_id", None):
        s += f" in {i.context_id}"
    if i.value is not None:
        s += f", set to value {i.value:g}"
    return s


def _gene_ids(ep) -> list[str]:
    return [q.readout.id for q in ep.queries if q.readout.kind == "gene" and q.readout.id.startswith("HGNC:")]


def _has_set_readout(ep) -> bool:
    return any(q.readout.kind == "set" for q in ep.queries)


def _universe_text(b, a: dict[str, Any]) -> str:
    """P04 baseline (DR-042): universe size + the top ``P04_BASELINE_GENES`` genes by control mean (ties by HGNC
    id), named by approved symbol (HGNC id when the asset has none), grouped in ``P04_BIN``-wide bins, highest
    first."""
    ids, mu = a["hgnc_ids"], a["mean_log1p_tp10k"]
    syms = a["symbols"] if "symbols" in a else None
    n = len(ids)
    top = sorted(range(n), key=lambda i: (-float(mu[i]), str(ids[i])))[:P04_BASELINE_GENES]
    groups: list[tuple[int, list[str]]] = []
    for i in top:
        k = math.floor(float(mu[i]) / P04_BIN)
        name = (str(syms[i]) if syms is not None else "") or str(ids[i])
        if groups and groups[-1][0] == k:
            groups[-1][1].append(name)
        else:
            groups.append((k, [name]))
    rows = "\n".join(f"  [{k * P04_BIN:.2f}, {(k + 1) * P04_BIN:.2f}): " + ", ".join(g) for k, g in groups)
    if len(top) == n:
        head = f"The mapped universe is these {n} genes, highest control mean first"
    else:
        head = (f"The mapped universe has {n} genes; listed are the {len(top)} with the highest control mean, "
                f"highest first (every other universe gene has a control mean of at most "
                f"{float(mu[top[-1]]):.2f})")
    return (f"- {b.representation} over {b.n_cells} matched control cells. {head}, grouped by control mean "
            f"(mean log1p(counts per 10,000); [lower, upper)):\n" + rows)


MEMBER_CAP = 60  # program members listed per program (top by control expression); activities use every member


def _programs(ep, assets: PublicAssets) -> tuple[dict[str, Any], list[tuple[str, list[int]]]] | None:
    """The episode's program_definition asset and its QUERIED programs [(name, member indices)], in query order.
    None when the episode has no program readout or the asset is not available."""
    names = list(dict.fromkeys(q.readout.id for q in ep.queries if q.readout.kind == "program"))
    if not names:
        return None
    for b in ep.baseline_inputs:
        if b.kind == "program_definition":
            a = assets.get(b.handle)
            if a is None:
                return None
            ptr, idx = a["member_ptr"], a["member_idx"]
            at = {str(n): j for j, n in enumerate(a["program_names"].tolist())}
            return a, [(n, [int(i) for i in idx[ptr[at[n]]:ptr[at[n] + 1]]]) for n in names if n in at]
    return None


def _member_order(prog: dict[str, Any], members: list[int]) -> list[int]:
    """Members by descending control mean (ties by gene id), capped at MEMBER_CAP."""
    mu, ids = prog["control_mean_log1p_tp10k"], prog["hgnc_ids"]
    return sorted(members, key=lambda i: (-float(mu[i]), str(ids[i])))[:MEMBER_CAP]


def _cap_note(n: int) -> str:
    return f" (top {MEMBER_CAP} of {n} members by control expression)" if n > MEMBER_CAP else ""


def _baseline_text(ep, assets: PublicAssets, sym: dict[str, str]) -> list[str]:
    lines = []
    genes = list(dict.fromkeys(_gene_ids(ep)))
    pg = None if genes else _programs(ep, assets)
    for b in ep.baseline_inputs:
        a = assets.get(b.handle)
        if a is None:
            lines.append(f"- {b.representation}: not available to this adapter (handle {b.handle}).")
            continue
        if b.kind == "program_definition":
            lines.append(f"- Program standardization uses control statistics from {b.n_cells} matched control cells; "
                         "a program's activity is the mean over its measured members of (expression - control mean) "
                         "/ control s.d., so matched controls have activity 0.")
            continue
        if not genes and pg is None and b.kind == "profile" and _has_set_readout(ep):
            lines.append(_universe_text(b, a))  # P04 mapped_universe; P01/P02 K562-Set clusters (DR-042)
            continue
        pos = {h: i for i, h in enumerate(a["hgnc_ids"].tolist())}
        if pg is not None:  # program readouts: the control profile of each queried program's members
            prog, progs = pg
            rows = []
            for name, members in progs:
                cells = []
                for i in _member_order(prog, members):
                    g = str(prog["hgnc_ids"][i])
                    if g in pos:
                        k = pos[g]
                        cells.append(f"{sym.get(g) or _asset_symbol(a, k) or g} {float(a['mean_log1p_tp10k'][k]):.3f} "
                                     f"({100 * float(a['detection'][k]):.0f}%)")
                rows.append(f"  {name}{_cap_note(len(members))}: " + ", ".join(cells))
            lines.append(f"- {b.representation} over {b.n_cells} matched control cells, per program member (mean "
                         "log1p(counts per 10,000), % of cells detected):\n" + "\n".join(rows))
            continue
        rows = []
        for g in genes:
            if g in pos:
                i = pos[g]
                rows.append(f"{sym.get(g, g)}: mean {float(a['mean_log1p_tp10k'][i]):.3f}, "
                            f"detected in {100 * float(a['detection'][i]):.0f}% of cells")
            else:
                rows.append(f"{sym.get(g, g)}: not measured")
        lines.append(f"- {b.representation} over {b.n_cells} matched control cells (mean log1p(counts per 10,000) "
                     f"per query gene): " + "; ".join(rows) + ".")
    return lines


def _asset_symbol(a: dict[str, Any], k: int) -> str | None:
    return str(a["symbols"][k]) if "symbols" in a else None


def _program_symbols(ep, assets: PublicAssets) -> dict[str, str]:
    """HGNC id -> symbol for program members, from the episode's matched-control asset (public)."""
    for b in ep.baseline_inputs:
        if b.kind == "profile":
            a = assets.get(b.handle)
            if a is not None and "symbols" in a:
                return dict(zip(a["hgnc_ids"].tolist(), a["symbols"].tolist()))
    return {}


def _support_text(ep, assets: PublicAssets, sym: dict[str, str]) -> list[str]:
    lines = []
    genes = list(dict.fromkeys(_gene_ids(ep)))
    pg = None if genes else _programs(ep, assets)
    psym = _program_symbols(ep, assets) if pg is not None else {}
    for o in ep.support_observations:
        a = assets.get(o.handle)
        desc = "; ".join(_inter_text(i, sym) for i in o.interventions)
        if a is None:
            lines.append(f"- {o.observation_id} ({desc}): measured support not available to this adapter.")
            continue
        pos = {h: i for i, h in enumerate(a["genes"].tolist())}
        if pg is not None:  # program readouts: exact activity change of each queried program + its members' deltas
            prog, progs = pg
            ids, sd = prog["hgnc_ids"], prog["control_sd_log1p_tp10k"]
            acts, rows = [], []
            for name, members in progs:
                ks = [pos.get(str(ids[i])) for i in members]
                if not members or any(k is None for k in ks):
                    acts.append(f"{name} not available")
                else:  # linear in arm means: mean over members of delta_g / control sd_g (all members, as labeled)
                    v = sum(float(a["delta"][k]) / float(sd[i]) for i, k in zip(members, ks)) / len(members)
                    acts.append(f"{name} {v:+.4f}")
                cells = []
                for i in _member_order(prog, members):
                    g = str(ids[i])
                    k = pos.get(g)
                    s = sym.get(g) or psym.get(g) or g
                    cells.append(f"{s} {float(a['delta'][k]):+.3f} ({float(a['se'][k]):.3f})"
                                 if k is not None and bool(a["eligible"][k]) else f"{s} n/a")
                rows.append(f"  {name}{_cap_note(len(members))}: " + ", ".join(cells))
            lines.append(f"- {o.observation_id} = measured response to {desc} ({int(a['n_cells'])} cells). Program "
                         "activity change versus matched control (same scale as the query margins): " + "; ".join(acts)
                         + ". Member genes (change in mean log1p(counts per 10,000), s.e.; n/a = too lowly expressed "
                         "to estimate):\n" + "\n".join(rows))
            continue
        vals = []
        for g in genes:
            if g in pos and bool(a["eligible"][pos[g]]):
                i = pos[g]
                vals.append(f"{sym.get(g, g)} {float(a['delta'][i]):+.3f} (s.e. {float(a['se'][i]):.3f})")
            else:
                vals.append(f"{sym.get(g, g)} not available")
        lines.append(f"- {o.observation_id} = measured response to {desc} ({int(a['n_cells'])} cells; mean "
                     f"log1p(counts per 10,000) treated minus matched control): " + "; ".join(vals) + ".")
    return lines


def _query_line(q, sym: dict[str, str]) -> str:
    tgt = q.condition_id if q.condition_id else f"{q.contrast.kind}({', '.join(q.contrast.condition_ids)})"
    s = f"{q.query_id} | {_readout_name(q.readout, sym)} | {tgt} | {q.prediction_kind.value}"
    if q.classes:
        s += f" | classes: {', '.join(q.classes)}"
    if q.candidates:
        s += f" | candidates: {', '.join(q.candidates)}"
    if q.equivalence_margin is not None:
        s += f" | margin {q.equivalence_margin:g}"
    if q.question:
        s += f" | {q.question}"
    return s


_ANSWER_KEY = {"numeric_delta": "genes", "signed_rank": "ranked", "synthetic_value": "value",
               "free_explanation": "summary"}  # every other prediction kind answers with "probabilities"


def answer_key(q) -> str:
    return _ANSWER_KEY.get(q.prediction_kind.value, "probabilities")


def _example(q) -> str:
    k = answer_key(q)
    if k == "genes":
        return f'{{"query_id": "{q.query_id}", "genes": [{{"gene": "SYMBOL", "delta": -0.42}}, ...]}}'
    if k == "ranked":
        return f'{{"query_id": "{q.query_id}", "ranked": [{{"gene": "SYMBOL", "sign": -1}}, ...]}}'
    if k == "value":
        return f'{{"query_id": "{q.query_id}", "value": 1.5}}'
    if k == "summary":
        return f'{{"query_id": "{q.query_id}", "summary": "<your answer text>"}}'
    opts = q.candidates or q.classes or []
    probs = ", ".join(f'"{c}": {round(1 / len(opts), 2) if opts else 0}' for c in opts)
    return f'{{"query_id": "{q.query_id}", "probabilities": {{{probs}}}}}'


def _format_block(ep) -> str:
    """The answer contract. Examples: the first two queries, then the first query of every answer key not yet shown
    (DR-034: an episode mixing kinds must show every key it needs, e.g. S01 value + direction3 probabilities)."""
    kinds = {q.prediction_kind.value for q in ep.queries}
    ex = [_example(q) for q in ep.queries[:2]]
    shown = {answer_key(q) for q in ep.queries[:2]}
    for q in ep.queries[2:]:
        k = answer_key(q)
        if k not in shown and k != "summary":  # free_explanation examples are added below, one per such query
            ex.append(_example(q))
            shown.add(k)
    rules = ["Answer EVERY query_id exactly once.",
             "For class queries give \"probabilities\" for exactly the listed classes (or candidates), "
             "non-negative, summing to 1; the highest probability is your answer."]
    if "synthetic_value" in kinds:
        rules.append("For synthetic_value queries give the exact numeric value as \"value\".")
    if "direction3" in kinds:
        rules.append("For direction queries you may add \"predicted_effect\" (a number: your predicted effect) next to "
                     "\"probabilities\" in that query's entry, e.g. {\"query_id\": \"q01\", \"probabilities\": {...}, "
                     "\"predicted_effect\": -0.3}; never put it inside \"probabilities\".")
    if "numeric_delta" in kinds or "signed_rank" in kinds:
        rules.append(f"Name genes by approved HGNC symbol (as in the baseline list) or HGNC ID; any gene of the "
                     "mapped universe may be named, listed or not, and a name that is not a universe gene is ignored. "
                     f"For numeric_delta list up to {P04_MAX_GENES} genes with your predicted change; every universe "
                     "gene you do not list is scored as a predicted change of exactly 0 (no change). For signed_rank "
                     f"list up to {P04_MAX_GENES} genes from most to least affected with sign +1 or -1; only the "
                     "genes you list are ranked.")
    free = [q for q in ep.queries if q.prediction_kind.value == "free_explanation"]
    for q in free:
        if q not in ep.queries[:2]:
            ex.append(f'{{"query_id": "{q.query_id}", "summary": "<your answer text>"}}')
    if free:
        rules.append("For free_explanation queries give your answer text as \"summary\".")
    oc = ep.output_contract
    top = ""
    if oc.max_claims > 0:
        ev_ids = ", ".join(e.evidence_id for e in ep.evidence)
        rules.append(
            f"{'Include' if oc.claims_required else 'You may include'} a top-level \"claims\" list of at most "
            f"{oc.max_claims} typed causal claims (more than {oc.max_claims} invalidates all claims). Each claim: "
            "{\"claim_id\": \"c1\", \"query_ids\": [query ids it bears on], \"subject\": str, \"relation\": one of "
            f"[{', '.join(r.value for r in ClaimRelation)}], \"object\": str, \"molecular_layer\": one of "
            f"[{', '.join(m.value for m in MolecularLayer)}], \"context_scope\": str, \"evidence_ids\": [ids from: "
            f"{ev_ids}], \"confidence\": number in [0, 1], \"assumption\": true if it is an assumption rather than "
            "a supported statement, optional \"diagnostic_prediction\": {\"arm_id\": a query_id, "
            "\"predicted_label\": one of that query's classes}}.")
        top += ', "claims": [ ... ]'
    if oc.rationale_max_words:
        rules.append(f"Include a top-level \"rationale\" string of at most {oc.rationale_max_words} words.")
        top += ', "rationale": "..."'
    return ("Output format: one JSON object {\"answers\": [ ... ]" + top + "} with entries like\n"
            + "\n".join(ex) + "\n" + "\n".join(f"- {r}" for r in rules))


def render(ep, assets: PublicAssets | None = None, include_numeric_inputs: bool = True,
           tool_blocks: list[str] | None = None) -> list[dict[str, str]]:
    """Chat messages for one public episode (deterministic). ``tool_blocks`` (composite systems only) are inserted
    verbatim after the measured inputs and before the queries; without them the prompt is unchanged."""
    assets = assets or PublicAssets(None)
    sym = _symbols(ep)
    parts = []
    if ep.question:
        parts.append(ep.question)
    parts.append("Context: " + _ctx_text(ep.context) + ".")
    for k, c in sorted(ep.contexts.items()):
        parts.append(f"{k}: " + _ctx_text(c) + ".")
    if ep.interventions:
        parts.append("Interventions:\n" + "\n".join("- " + _inter_text(i, sym) for i in ep.interventions))
    # gene annotations are inlined as symbols; they are listed as items only where claims may cite evidence ids
    ev = [e for e in ep.evidence if e.kind != "gene_annotation" or ep.output_contract.max_claims > 0]
    if ev:
        parts.append("Evidence:\n" + "\n".join(f"- [{e.evidence_id}] {e.text}" for e in ev))
    if include_numeric_inputs:
        bl = _baseline_text(ep, assets, sym)
        if bl:
            parts.append("Baseline measurements:\n" + "\n".join(bl))
        sp = _support_text(ep, assets, sym)
        if sp:
            parts.append("Supplied measured support:\n" + "\n".join(sp))
    for tb in tool_blocks or []:
        parts.append(tb)
    parts.append("Queries (query_id | readout | condition | kind | options):\n"
                 + "\n".join(_query_line(q, sym) for q in ep.queries))
    parts.append(_format_block(ep))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


# ------------------------------------------------------------------------------------------------ parsing
@dataclass
class ParseReport:
    status: str  # ok | invalid_output
    code: str | None = None
    detail: str | None = None
    n_answered: int = 0
    dropped: dict[str, str] = field(default_factory=dict)
    renormalized: list[str] = field(default_factory=list)
    n_claims: int = 0
    claims_dropped: dict[str, str] = field(default_factory=dict)  # claim index -> reason
    rationale: str | None = None  # None | ok | not_a_string | too_long
    aliased: list[str] = field(default_factory=list)  # free_explanation answers given as "label", not "summary"
    zero_filled: list[str] = field(default_factory=list)  # class answers listing only a subset of the options


def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _final_json(text: str) -> Any:
    body = THINK_RE.sub("", text)
    if "</think>" in body:
        body = body.rsplit("</think>", 1)[1]
    body = re.sub(r"```(?:json)?", "", body)
    end = body.rfind("}")
    while end >= 0:
        depth, start = 0, None
        for i in range(end, -1, -1):
            ch = body[i]
            if ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    start = i
                    break
        if start is None:
            break
        cand = body[start:end + 1]
        try:
            obj = json.loads(cand, object_pairs_hook=_no_dupes, parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"non-finite literal {c}")))
            if isinstance(obj, dict) and "answers" in obj:
                return obj
        except ValueError:
            pass
        end = body.rfind("}", 0, start)
    raise ValueError("no JSON object with an 'answers' key after the reasoning")


def _num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def parse(text: str, ep) -> tuple[dict[str, Any] | None, list[dict[str, Any]], ParseReport]:
    """-> (submission dict or None, P04 profile specs, report). Profile specs: {name, genes, values, kind}."""
    try:
        obj = _final_json(text)
    except ValueError as e:
        return None, [], ParseReport("invalid_output", "unparseable_json", str(e)[:500])
    raw = obj.get("answers")
    if not isinstance(raw, list):
        return None, [], ParseReport("invalid_output", "answers_not_a_list", None)
    rep = ParseReport("ok")
    qby = {q.query_id: q for q in ep.queries}
    seen: dict[str, dict] = {}
    dup: set[str] = set()
    for a in raw:
        if not isinstance(a, dict) or not isinstance(a.get("query_id"), str):
            continue
        qid = a["query_id"]
        if qid not in qby:
            rep.dropped[qid] = "unknown_query_id"
            continue
        if qid in seen or qid in dup:
            dup.add(qid)  # an answered-twice query is ambiguous: neither copy is used
            seen.pop(qid, None)
            rep.dropped[qid] = "duplicate_answer"
            continue
        seen[qid] = a
    answers, profiles = [], []
    for qid, a in seen.items():
        q = qby[qid]
        pk = q.prediction_kind.value
        ans: dict[str, Any] = {"query_id": qid, "prediction_kind": pk, "effect_scale": q.effect_scale.value,
                               "reference_frame": q.reference_frame.value if q.reference_frame else None}
        if pk == "numeric_delta":
            gl = a.get("genes")
            if not isinstance(gl, list):
                rep.dropped[qid] = "genes_not_a_list"
                continue
            genes, vals = [], []
            for x in gl[:P04_MAX_GENES]:
                if isinstance(x, dict) and isinstance(x.get("gene"), str) and _num(x.get("delta")) is not None \
                        and x["gene"] not in genes:
                    genes.append(x["gene"])
                    vals.append(_num(x["delta"]))
            profiles.append({"name": "delta_profile", "genes": genes, "values": vals, "kind": "delta_profile",
                             "effect_scale": "mean_log1p_tp10k_delta", "query_id": qid})
            answers.append(ans)
            continue
        if pk == "signed_rank":
            gl = a.get("ranked")
            if not isinstance(gl, list):
                rep.dropped[qid] = "ranked_not_a_list"
                continue
            genes, vals = [], []
            for x in gl[:P04_MAX_GENES]:
                if isinstance(x, dict) and isinstance(x.get("gene"), str) and x.get("sign") in (1, -1, 0) \
                        and x["gene"] not in genes:
                    genes.append(x["gene"])
                    vals.append(float(x["sign"]))
            profiles.append({"name": "ranked_genes", "genes": genes, "values": vals, "kind": "ranked_genes",
                             "effect_scale": "signed_rank", "query_id": qid})
            answers.append(ans)
            continue
        if pk == "free_explanation":
            txt = a.get("summary")
            if (not isinstance(txt, str) or not txt.strip()) and isinstance(a.get("label"), str) \
                    and a["label"].strip():
                # the episode question may name the native submission field ("label"); accept it, recorded
                txt = a["label"]
                rep.aliased.append(qid)
            if not isinstance(txt, str) or not txt.strip():
                rep.dropped[qid] = "summary_missing"
                continue
            answers.append({**ans, "label": txt.strip()})
            continue
        if pk == "synthetic_value":
            v = _num(a.get("value"))
            if v is None:
                rep.dropped[qid] = "value_missing_or_nonfinite"
                continue
            answers.append({**ans, "predicted_effect": v})
            continue
        opts = list(q.candidates or q.classes or [])
        pr = a.get("probabilities")
        if not isinstance(pr, dict) or not pr or not set(pr) <= set(opts):
            rep.dropped[qid] = "probability_keys_mismatch"
            continue
        if set(pr) != set(opts):  # omitted options carry zero mass (unambiguous); recorded, then the sum rule applies
            rep.zero_filled.append(qid)
            pr = {**{o: 0.0 for o in opts}, **pr}
        vals = {k: _num(v) for k, v in pr.items()}
        if any(v is None or v < 0 for v in vals.values()):
            rep.dropped[qid] = "probability_invalid"
            continue
        s = sum(vals.values())
        if s <= 0 or abs(s - 1.0) > renorm_tol(len(opts)):
            rep.dropped[qid] = f"probabilities_sum_{s:.4f}"
            continue
        if abs(s - 1.0) > 1e-9:
            vals = {k: v / s for k, v in vals.items()}
            rep.renormalized.append(qid)
        ans["probabilities"] = vals
        pe = _num(a.get("predicted_effect"))
        if pe is not None:
            ans["predicted_effect"] = pe
        answers.append(ans)
    rep.n_answered = len(answers)
    claims = _parse_claims(obj.get("claims"), ep, rep)
    sub = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": claims,
           "profile_artifacts": []}
    rat = obj.get("rationale")
    if rat is not None and ep.output_contract.rationale_max_words:
        if not isinstance(rat, str):
            rep.rationale = "not_a_string"
        elif len(rat) > 20000:
            rep.rationale = "too_long"
        else:
            sub["rationale"], rep.rationale = rat, "ok"
    return sub, profiles, rep


def _parse_claims(raw: Any, ep, rep: ParseReport) -> list[dict[str, Any]]:
    from pydantic import ValidationError

    from ..schemas.submission import Claim

    cap = ep.output_contract.max_claims
    if raw is None or cap == 0:
        if raw is not None:
            rep.claims_dropped["*"] = "claims_not_allowed"
        return []
    if not isinstance(raw, list):
        rep.claims_dropped["*"] = "claims_not_a_list"
        return []
    if len(raw) > cap:
        rep.claims_dropped["*"] = f"over_cap_{len(raw)}>{cap}"
        return []
    qids, out, seen = {q.query_id for q in ep.queries}, [], set()
    for k, c in enumerate(raw):
        try:
            cl = Claim.model_validate(c)
        except ValidationError as e:
            rep.claims_dropped[str(k)] = "invalid:" + ",".join(sorted({str(x["loc"][0]) for x in e.errors()}))[:200]
            continue
        if cl.claim_id in seen:
            rep.claims_dropped[str(k)] = "duplicate_claim_id"
            continue
        if not set(cl.query_ids) <= qids:
            rep.claims_dropped[str(k)] = "unknown_query_id"
            continue
        seen.add(cl.claim_id)
        out.append(cl.model_dump(mode="json"))
    rep.n_claims = len(out)
    return out
