"""CellWhisperer protocol (systems ``cellwhisperer_v1*``; spec §11.5): public episode -> Z_CW input, compact prompt,
strict line parser, closed-class log-likelihood items.

Everything here is a pure function of the PUBLIC episode and the public matched-control asset its baseline handle
names (labels/gold never reach this module). The worker (``engines/cw_worker.py``) adds CellWhisperer's own
``mistral_instruct`` template and the "question\\n<image>" layout; this module owns only the user text.

Z_CW input (one per episode): the episode's single ``profile`` baseline input -> the public control asset
(hgnc_ids, mean_tp10k, ...) -> HGNC -> Ensembl through the locked HGNC table -> (ensembl ids, mean_tp10k) pseudobulk.
Geneformer ranks genes by value / gene median after scaling to 10,000 counts, so the mean of per-cell tp10k values
is used as the pseudobulk (the public asset carries no raw counts; the ranking is invariant to the total). Genes
without an Ensembl id are dropped and counted; a second HGNC id on the same Ensembl id is dropped and counted.

Prompt (protocol 3, deterministic, compact; identical text for the Z and the embedding-dropped variants): ONE
CONVERSATION PER ANSWERABLE QUERY. Each conversation holds the shared header (the episode question, context,
interventions, non-annotation evidence), exactly one query line ``q03 GENE (HGNC:123)`` (plus condition/contrast and
options only where they differ from the format line), the answer format for that query, and the assistant turn
prefilled with that query's id and a colon (``qNN:``; CellWhisperer's own evaluation prefills an answer prefix). The
parser reads prefix + generated text. The engine merges the per-query answers into one submission. CellWhisperer was
trained on short single-question conversations with a 2,048-token limit, so no numeric control values are listed (the
transcriptome enters as Z_CW), and each conversation is checked against that limit on its own.
History: protocol 1 put every query in one prompt with a concrete example answer (the no-Z model copied it);
protocol 2 used placeholders and prefilled only the first query id, and the model answered only that query (a
protocol artifact, not a model property); protocol 3 asks one query per conversation (DR-020).

Generated answers (strict, per line): ``q01: de`` or, with a stated probability for that answer, ``q01: de (0.80)``.
The format line uses placeholders only ("qNN: <answer>").
* One line per query; the label must equal one of the query's options (case-insensitive, surrounding quotes /
  backticks / ``**`` and one leading list marker tolerated, a trailing period tolerated). Anything else on a line
  that names a query makes THAT answer absent (scored missing, never guessed); duplicates void both.
* No stated probability -> label-only answer (``probabilities`` is null: the schema's form for "no probabilities
  stated"; the scorer scores the label and excludes it from probability metrics). Never filled with a one-hot.
* A stated probability on a two-class query -> {label: p, other: 1 - p}, exactly as stated (a p < 0.5 contradicts the
  label; it is kept so the scorer reports it as ``internally_inconsistent``, and the parse report flags it). On a
  query with more than two options a single stated p is not a distribution -> label-only, flagged.
* ``synthetic_value`` -> ``q01: 1.5`` (a finite number).

Log-likelihood track (separate systems ``*_loglik*``; never mixed with generated answers, T-M10): per closed-class
query, the same conversation prompt as the generate track, assistant prefix ``qNN:``, candidates = the query's options;
teacher-forced per-token mean log P(option) -> softmax over options -> probabilities (candidate likelihood).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..schemas.base import SCHEMA_VERSION
from .prompting import _ctx_text, _inter_text, _readout_name, _symbols

CW_PROTOCOL_VERSION = "pe-cw-protocol-3"
CLOSED_KINDS = {"binary_de", "binary_direction", "direction3", "context_change", "combination_direction3",
                "interaction_sign", "dose_shape", "class_choice", "synthetic_choice"}  # = scorer DISCRETE
NUMERIC_KINDS = {"synthetic_value"}
UNSUPPORTED_KINDS = {"numeric_delta", "signed_rank", "free_explanation", "program_activation"}
# conservative prompt-size guard used by the tests: Mistral's sentencepiece (byte fallback) never emits more tokens
# than UTF-8 bytes, plus the template's fixed pieces; the worker's tokenizer remains the authority (HTTP 422).
TEMPLATE_OVERHEAD_TOKENS = 16

_QID_LINE = re.compile(r"^(q\d{1,4})\s*:\s*(.*?)\s*$", re.I)
_LIST_MARK = re.compile(r"^(?:[-*•]\s+|\d{1,3}[.)]\s+)")
_PROB_TAIL = re.compile(r"^(.*?)\s*\(\s*(?:p\s*=\s*)?([0-9]*\.?[0-9]+(?:e-?\d+)?)\s*\)\s*\.?$", re.I)
_NUM = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")


def options(q) -> list[str]:
    return list(q.candidates or q.classes or [])


def query_supported(q, track: str) -> bool:
    pk = q.prediction_kind.value
    if pk in CLOSED_KINDS and options(q):
        return True
    return track == "generate" and pk in NUMERIC_KINDS


# ------------------------------------------------------------------------------------------------ Z_CW input
@dataclass
class PseudobulkInput:
    ensembl_ids: list[str]
    values: list[float]
    coverage: dict[str, Any]


def pseudobulk_from_asset(asset: dict[str, Any], hgnc) -> PseudobulkInput:
    """Public control asset -> (Ensembl ids, mean_tp10k) with HGNC->Ensembl coverage (deterministic order)."""
    import numpy as np

    ids = [str(x) for x in asset["hgnc_ids"].tolist()]
    vals = np.asarray(asset["mean_tp10k"], dtype=np.float64)
    if len(ids) != len(vals) or not np.all(np.isfinite(vals)) or (vals < 0).any():
        raise ValueError("control asset mean_tp10k is misaligned, non-finite or negative")
    ens, out_v, seen = [], [], set()
    n_unknown_id = n_no_ensembl = n_dup = 0
    for h, v in zip(ids, vals):
        rec = hgnc.by_id.get(h)
        if rec is None:
            n_unknown_id += 1
            continue
        e = (rec.get("ensembl_gene_id") or "").strip()
        if not e:
            n_no_ensembl += 1
            continue
        if e in seen:
            n_dup += 1
            continue
        seen.add(e)
        ens.append(e)
        out_v.append(float(v))
    cov = {"n_asset_genes": len(ids), "n_mapped_ensembl": len(ens), "n_unknown_hgnc_id": n_unknown_id,
           "n_without_ensembl": n_no_ensembl, "n_duplicate_ensembl": n_dup,
           "n_nonzero_mapped": int(sum(1 for v in out_v if v > 0)),
           "frac_mean_tp10k_mapped": float(sum(out_v) / vals.sum()) if vals.sum() > 0 else 0.0,
           "representation": "mean_tp10k (mean of per-cell counts per 10,000) of the matched control cells"}
    return PseudobulkInput(ens, out_v, cov)


def profile_handle(ep) -> tuple[str | None, str | None]:
    """-> (handle, reason if unusable). CellWhisperer takes exactly one transcriptome per prompt."""
    profs = [b for b in ep.baseline_inputs if b.kind == "profile"]
    if not profs:
        return None, "no control profile in this view (CellWhisperer needs a transcriptome)"
    if len({b.handle for b in profs}) > 1:
        return None, f"{len(profs)} control profiles; CellWhisperer takes one transcriptome per prompt"
    return profs[0].handle, None


# ------------------------------------------------------------------------------------------------ rendering
def _condition_text(q, default_cond: str | None) -> str:
    if q.condition_id:
        return "" if q.condition_id == default_cond else f" | condition {q.condition_id}"
    return f" | {q.contrast.kind}({', '.join(q.contrast.condition_ids)})"


def _query_text(q, sym: dict[str, str], default_cond: str | None, common: list[str] | None) -> str:
    s = f"{q.query_id} {_readout_name(q.readout, sym)}" + _condition_text(q, default_cond)
    opts = options(q)
    if opts and opts != common:
        s += f" | options: {', '.join(opts)}"
    if q.equivalence_margin is not None:
        s += f" | margin {q.equivalence_margin:g}"
    if q.question:
        s += f" | {q.question}"
    return s


def _format_text(qs, common: list[str] | None) -> str:
    """Answer format with placeholders only: a concrete example answer is copied verbatim by the embedding-dropped
    model (smoke smoke-cw-20261207, protocol 1: every no-Z reply was the example line), which would enter scoring as
    a fabricated confident prediction; a copied placeholder is simply invalid."""
    kinds = {q.prediction_kind.value for q in qs}
    if kinds <= NUMERIC_KINDS:
        return ("Reply with exactly one line per query and nothing else. Each line is the query id, a colon and the "
                'exact value, e.g. "qNN: <value>".')
    s = ("Reply with exactly one line per query and nothing else. Each line is the query id, a colon and your answer, "
         "optionally followed by your probability for that answer in parentheses, e.g. "
         '"qNN: <answer>" or "qNN: <answer> (<probability>)".')
    if common:
        s += f" Allowed answers: {', '.join(common)}."
    else:
        s += " Allowed answers: the options listed for each query."
    if kinds & NUMERIC_KINDS:
        s += ' For synthetic_value queries give the exact value, e.g. "qNN: <value>".'
    return s


def _header(ep, sym: dict[str, str]) -> list[str]:
    parts = []
    if ep.question:
        parts.append(ep.question)
    parts.append("Context: " + _ctx_text(ep.context) + ".")
    for k, c in sorted(ep.contexts.items()):
        parts.append(f"{k}: " + _ctx_text(c) + ".")
    for i in ep.interventions:
        parts.append("Intervention " + _inter_text(i, sym) + ".")
    for e in ep.evidence:
        if e.kind != "gene_annotation":
            parts.append(f"Evidence [{e.evidence_id}]: {e.text}")
    return parts


def _default_condition(ep) -> str | None:
    conds = {q.condition_id for q in ep.queries if q.condition_id}
    if len(conds) == 1 and len(ep.interventions) == 1 and next(iter(conds)) == ep.interventions[0].intervention_id:
        return next(iter(conds))
    return None


def conversations(ep, track: str = "generate") -> list[dict[str, Any]]:
    """Protocol 3: one conversation per query the track can answer -> [{"query_id", "prompt", "prefix", "options"}].

    Every conversation has the same header, exactly one query line, the format line for that query and the assistant
    prefill ``qNN:``. Deterministic; public fields only. The log-likelihood track scores the same prompts."""
    sym = _symbols(ep)
    dc = _default_condition(ep)
    head = _header(ep, sym)
    out = []
    for q in ep.queries:
        if not query_supported(q, track):
            continue
        opts = options(q)
        text = "\n".join(head + ["Query:\n" + _query_text(q, sym, dc, opts), _format_text([q], opts)])
        out.append({"query_id": q.query_id, "prompt": text, "prefix": f"{q.query_id}:", "options": opts})
    return out


def loglik_items(ep) -> list[dict[str, Any]]:
    """Per closed-class query: {"query_id", "prompt", "prefix", "continuations"} (the protocol-3 conversation)."""
    return [{"query_id": c["query_id"], "prompt": c["prompt"], "prefix": c["prefix"], "continuations": c["options"]}
            for c in conversations(ep, "loglik")]


def prompt_size_bound(text: str) -> int:
    """Upper bound on the tokenized length of the templated prompt (without the image): bytes + fixed overhead."""
    return len(text.encode("utf-8")) + TEMPLATE_OVERHEAD_TOKENS


# ------------------------------------------------------------------------------------------------ parsing
@dataclass
class CWParseReport:
    status: str  # ok | invalid_output
    code: str | None = None
    detail: str | None = None
    n_answered: int = 0
    n_asked: int = 0
    dropped: dict[str, str] = field(default_factory=dict)
    label_only: list[str] = field(default_factory=list)
    stated_probability: list[str] = field(default_factory=list)
    contradicts_label: list[str] = field(default_factory=list)
    unknown_query_ids: list[str] = field(default_factory=list)
    foreign_query_ids: list[str] = field(default_factory=list)  # episode queries not asked in this conversation
    n_other_lines: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "code": self.code, "n_answered": self.n_answered, "n_asked": self.n_asked,
                "dropped": self.dropped, "label_only": self.label_only, "stated_probability": self.stated_probability,
                "contradicts_label": self.contradicts_label, "unknown_query_ids": self.unknown_query_ids,
                "foreign_query_ids": self.foreign_query_ids, "n_other_lines": self.n_other_lines}


def _clean_line(line: str) -> str:
    s = line.strip()
    s = _LIST_MARK.sub("", s, count=1)
    for w in ("**", "`"):
        if s.startswith(w) and s.endswith(w) and len(s) > 2 * len(w):
            s = s[len(w):-len(w)].strip()
    return s


def _clean_value(v: str) -> str:
    v = v.strip()
    for w in ("**", "`", '"', "'"):
        if v.startswith(w) and v.endswith(w) and len(v) > 2 * len(w):
            v = v[len(w):-len(w)].strip()
    return v


def _answer_base(q) -> dict[str, Any]:
    return {"query_id": q.query_id, "prediction_kind": q.prediction_kind.value, "effect_scale": q.effect_scale.value,
            "reference_frame": q.reference_frame.value if q.reference_frame else None}


def parse(text: str, ep, asked: list[str]) -> tuple[dict[str, Any] | None, CWParseReport]:
    """Strict line parser -> (submission or None, report). Only queries in ``asked`` can be answered."""
    rep = CWParseReport("ok", n_asked=len(asked))
    qby = {q.query_id: q for q in ep.queries if q.query_id in set(asked)}
    lower = {k.lower(): k for k in qby}
    all_ids = {q.query_id.lower() for q in ep.queries}
    lines: dict[str, str] = {}
    dup: set[str] = set()
    for raw in text.splitlines():
        s = _clean_line(raw)
        if not s:
            continue
        m = _QID_LINE.match(s)
        if not m:
            rep.n_other_lines += 1
            continue
        qid_l = m.group(1).lower()
        if qid_l not in lower:
            (rep.foreign_query_ids if qid_l in all_ids else rep.unknown_query_ids).append(m.group(1))
            continue
        qid = lower[qid_l]
        if qid in lines or qid in dup:
            dup.add(qid)
            lines.pop(qid, None)
            rep.dropped[qid] = "duplicate_answer"
            continue
        lines[qid] = m.group(2)
    answers = []
    for qid in asked:  # submission order = query order
        if qid not in lines:
            continue
        q = qby[qid]
        val = _clean_value(lines[qid])
        base = _answer_base(q)
        if q.prediction_kind.value in NUMERIC_KINDS:
            v = val.rstrip(".")
            if not _NUM.match(v) or not math.isfinite(float(v)):
                rep.dropped[qid] = "value_not_a_number"
                continue
            answers.append({**base, "predicted_effect": float(v)})
            continue
        p = None
        m = _PROB_TAIL.match(val)
        if m:
            val, p = _clean_value(m.group(1)), float(m.group(2))
        val = val.rstrip(".").strip()
        opts = options(q)
        hit = [o for o in opts if o.lower() == val.lower()]
        if len(hit) != 1:
            rep.dropped[qid] = "label_not_in_options"
            continue
        label = hit[0]
        if p is None:
            answers.append({**base, "label": label})
            rep.label_only.append(qid)
            continue
        if not (0.0 <= p <= 1.0) or not math.isfinite(p):
            rep.dropped[qid] = "probability_out_of_range"
            continue
        if len(opts) != 2:
            answers.append({**base, "label": label})
            rep.label_only.append(qid)
            rep.dropped.setdefault(f"{qid}:probability", "single_probability_not_a_distribution")
            continue
        other = opts[1] if label == opts[0] else opts[0]
        answers.append({**base, "label": label, "probabilities": {label: p, other: 1.0 - p}})
        rep.stated_probability.append(qid)
        if p < 0.5:
            rep.contradicts_label.append(qid)
    rep.n_answered = len(answers)
    if not answers:
        rep.status, rep.code = "invalid_output", "no_valid_answers"
        return None, rep
    sub = {"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": [],
           "profile_artifacts": []}
    return sub, rep


LENGTH_CODES = ("context_overflow", "max_new_tokens")


def merge(ep, parts: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Protocol 3: merge the per-query conversations of one episode -> (submission or None, merged report).

    ``parts`` (query order): {"query_id", "status": ok | invalid_output | length_limit, "code", "answers": [...],
    "report": CWParseReport | None}. A conversation contributes only answers to its own query. The episode is ``ok``
    when at least one query is answered (the others are scored missing, never guessed). With no answer it is
    ``length_limit`` when every conversation ended at a length limit (code ``context_overflow`` if any conversation
    was refused, else ``max_new_tokens``), otherwise ``invalid_output`` / ``no_valid_answers``."""
    order = {q.query_id: i for i, q in enumerate(ep.queries)}
    answers: list[dict[str, Any]] = []
    rep: dict[str, Any] = {"n_conversations": len(parts), "n_asked": len(parts), "conversation_status": {},
                           "dropped": {}, "label_only": [], "stated_probability": [], "contradicts_label": [],
                           "unknown_query_ids": [], "foreign_query_ids": [], "n_other_lines": 0}
    for pt in sorted(parts, key=lambda x: order[x["query_id"]]):
        qid = pt["query_id"]
        key = pt["status"] if pt["status"] == "ok" else f"{pt['status']}:{pt['code']}"
        rep["conversation_status"][key] = rep["conversation_status"].get(key, 0) + 1
        own = [a for a in pt.get("answers") or [] if a["query_id"] == qid]
        answers.extend(own[:1])
        r = pt.get("report")
        if pt["status"] == "length_limit":
            rep["dropped"][qid] = pt["code"]
        if r is not None:
            for k, v in r.dropped.items():
                rep["dropped"][k] = v
            for k in ("label_only", "stated_probability", "contradicts_label", "unknown_query_ids",
                      "foreign_query_ids"):
                rep[k].extend(getattr(r, k))
            rep["n_other_lines"] += r.n_other_lines
            if r.status != "ok" and qid not in rep["dropped"]:
                rep["dropped"][qid] = "no_answer_line"
    rep["n_answered"] = len(answers)
    if answers:
        rep.update(status="ok", code=None)
        return ({"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": [],
                 "profile_artifacts": []}, rep)
    if parts and all(p["status"] == "length_limit" for p in parts):
        code = "context_overflow" if any(p["code"] == "context_overflow" for p in parts) else "max_new_tokens"
        rep.update(status="length_limit", code=code)
    else:
        rep.update(status="invalid_output", code="no_valid_answers")
    return None, rep


def loglik_submission(ep, items: list[dict[str, Any]], scores: list[list[dict[str, Any]]]
                      ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Per-token mean log-likelihoods -> softmax probabilities per query (no label; the scorer takes the argmax)."""
    qby = {q.query_id: q for q in ep.queries}
    answers, detail = [], {}
    for it, sc in zip(items, scores):
        q = qby[it["query_id"]]
        lm = [float(s["logp_mean"]) for s in sc]
        if not all(math.isfinite(v) for v in lm):
            detail[q.query_id] = {"dropped": "non_finite_logp"}
            continue
        mx = max(lm)
        ex = [math.exp(v - mx) for v in lm]
        z = sum(ex)
        probs = {c: e / z for c, e in zip(it["continuations"], ex)}
        answers.append({**_answer_base(q), "probabilities": probs})
        detail[q.query_id] = {"logp_mean": lm, "n_tokens": [int(s["n_tokens"]) for s in sc],
                              "prefix_ok": [bool(s["prefix_ok"]) for s in sc]}
    if not answers:
        return None, detail
    return ({"schema_version": SCHEMA_VERSION, "episode_id": ep.episode_id, "answers": answers, "claims": [],
             "profile_artifacts": []}, detail)
