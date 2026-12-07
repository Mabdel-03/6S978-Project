"""Shared text protocol for language systems (Qwen3, Mistral, Gemma-4-it, composite): public episode -> prompt, and
model text -> Submission (spec §9.5-§9.7, §11.2, §17).

Rendering uses ONLY the public episode plus the allowlisted public assets its handles name (matched-control
pseudobulk, training support observations, program definitions), read through ``PublicAssets`` from
``$PE/derived/public_assets/<v>``. Numeric context is rendered for the queried genes only (control mean, detection,
supplied measured support), never for genes the model is not asked about, so prompt size is bounded and the same
public inputs reach every system.

Answer contract (stated in the prompt): one JSON object ``{"answers": [...]}`` after any reasoning. Per query:
* closed classes -> ``probabilities`` over exactly the listed classes (the scorer derives the label by argmax; we
  never ask for a separate label, so a label/probability contradiction cannot be produced by the adapter);
* numeric (synthetic_value) -> ``value``; optional ``predicted_effect`` for direction queries;
* P04 vector queries -> ``genes``: up to ``P04_MAX_GENES`` objects {gene, delta} (the adapter writes the
  delta_profile and the signed ranked list; genes not listed are MISSING, never zero).

Parsing is strict but per-query: the final JSON object after ``</think>`` is parsed with duplicate-key rejection;
probabilities must be finite and non-negative over exactly the declared classes, and are renormalized only when
their sum is within ``RENORM_TOL`` of 1 (rounding); anything else makes THAT answer absent (scored as missing, never
silently fixed). The parse report is returned alongside for the ledger.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schemas.base import SCHEMA_VERSION

RENORM_TOL = 0.02
P04_MAX_GENES = 200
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
        if self.root and self.root.exists():
            for idx in self.root.rglob("index.json"):
                for h, rec in json.loads(idx.read_text()).items():
                    self._idx[h] = idx.parent / rec["path"]

    def get(self, handle: str) -> dict[str, Any] | None:
        if handle not in self._idx:
            return None
        if handle not in self._cache:
            import numpy as np

            z = np.load(self._idx[handle], allow_pickle=False)
            self._cache[handle] = {k: z[k] for k in z.files}
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[handle]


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


def _baseline_text(ep, assets: PublicAssets, sym: dict[str, str]) -> list[str]:
    lines = []
    genes = list(dict.fromkeys(_gene_ids(ep)))
    for b in ep.baseline_inputs:
        a = assets.get(b.handle)
        if a is None:
            lines.append(f"- {b.representation}: not available to this adapter (handle {b.handle}).")
            continue
        if b.kind == "program_definition":
            lines.append(f"- Program standardization uses control statistics from {b.n_cells} matched control cells.")
            continue
        pos = {h: i for i, h in enumerate(a["hgnc_ids"].tolist())}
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


def _support_text(ep, assets: PublicAssets, sym: dict[str, str]) -> list[str]:
    lines = []
    genes = list(dict.fromkeys(_gene_ids(ep)))
    for o in ep.support_observations:
        a = assets.get(o.handle)
        desc = "; ".join(_inter_text(i, sym) for i in o.interventions)
        if a is None:
            lines.append(f"- {o.observation_id} ({desc}): measured support not available to this adapter.")
            continue
        pos = {h: i for i, h in enumerate(a["genes"].tolist())}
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


def _format_block(ep) -> str:
    kinds = {q.prediction_kind.value for q in ep.queries}
    ex = []
    for q in ep.queries[:2]:
        if q.prediction_kind.value == "numeric_delta":
            ex.append(f'{{"query_id": "{q.query_id}", "genes": [{{"gene": "HGNC:1234", "delta": -0.42}}, ...]}}')
        elif q.prediction_kind.value == "signed_rank":
            ex.append(f'{{"query_id": "{q.query_id}", "ranked": [{{"gene": "HGNC:1234", "sign": -1}}, ...]}}')
        elif q.prediction_kind.value == "synthetic_value":
            ex.append(f'{{"query_id": "{q.query_id}", "value": 1.5}}')
        else:
            opts = q.candidates or q.classes or []
            probs = ", ".join(f'"{c}": {round(1 / len(opts), 2) if opts else 0}' for c in opts)
            ex.append(f'{{"query_id": "{q.query_id}", "probabilities": {{{probs}}}}}')
    rules = ["Answer EVERY query_id exactly once.",
             "For class queries give probabilities for exactly the listed classes (or candidates), non-negative, "
             "summing to 1; the highest probability is your answer."]
    if "synthetic_value" in kinds:
        rules.append("For synthetic_value queries give the exact numeric value as \"value\".")
    if "direction3" in kinds:
        rules.append("You may add \"predicted_effect\" (a number on the stated scale) to direction queries.")
    if "numeric_delta" in kinds or "signed_rank" in kinds:
        rules.append(f"For numeric_delta list up to {P04_MAX_GENES} genes by HGNC ID with your predicted change; "
                     "for signed_rank list genes from most to least affected with sign +1 or -1. Unlisted genes count "
                     "as not predicted.")
    return ("Output format: one JSON object {\"answers\": [ ... ]} with entries like\n" + "\n".join(ex) + "\n"
            + "\n".join(f"- {r}" for r in rules))


def render(ep, assets: PublicAssets | None = None, include_numeric_inputs: bool = True) -> list[dict[str, str]]:
    """Chat messages for one public episode (deterministic)."""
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
    ev = [e for e in ep.evidence if e.kind != "gene_annotation"]
    if ev:
        parts.append("Evidence:\n" + "\n".join(f"- [{e.evidence_id}] {e.text}" for e in ev))
    if include_numeric_inputs:
        bl = _baseline_text(ep, assets, sym)
        if bl:
            parts.append("Baseline measurements:\n" + "\n".join(bl))
        sp = _support_text(ep, assets, sym)
        if sp:
            parts.append("Supplied measured support:\n" + "\n".join(sp))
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
        if pk == "synthetic_value":
            v = _num(a.get("value"))
            if v is None:
                rep.dropped[qid] = "value_missing_or_nonfinite"
                continue
            answers.append({**ans, "predicted_effect": v})
            continue
        opts = list(q.candidates or q.classes or [])
        pr = a.get("probabilities")
        if not isinstance(pr, dict) or set(pr) != set(opts):
            rep.dropped[qid] = "probability_keys_mismatch"
            continue
        vals = {k: _num(v) for k, v in pr.items()}
        if any(v is None or v < 0 for v in vals.values()):
            rep.dropped[qid] = "probability_invalid"
            continue
        s = sum(vals.values())
        if s <= 0 or abs(s - 1.0) > RENORM_TOL:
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
    sub = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": [],
           "profile_artifacts": []}
    return sub, profiles, rep
