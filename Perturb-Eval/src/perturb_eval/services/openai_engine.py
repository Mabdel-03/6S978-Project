"""Chat engine for text systems served by a local vLLM OpenAI-compatible server (Qwen3, Mistral, Gemma-4-it).

The front-end (``services.app.FrontEnd``) owns the contract checks, ledger and artifact hashing; this engine only
turns one public episode into one chat completion and back (``models.prompting``):

* messages = ``prompting.render(episode, PublicAssets)``; for templates without a system role the system text is
  prepended to the first user turn (declared in ``configs/models/serving.yaml``);
* one ``/v1/chat/completions`` call with the declared sampling, ``seed = request.seed`` (derived from episode and
  draw, never batch position) and ``max_tokens = min(declared cap, request budget)``;
* ``finish_reason == "length"`` -> ``length_limit`` (truncated output is a model failure, raw kept); a request the
  server rejects because prompt + cap exceed the context -> ``length_limit`` / ``context_overflow``; transport or
  5xx errors -> infrastructure (raised, never a scored zero);
* the final JSON after ``</think>`` is parsed per query (strict); P04 gene lists become a ``delta_profile`` and a
  ``ranked_genes`` profile keyed by HGNC ID (approved symbols are mapped through the frozen HGNC table; anything
  else is dropped and counted, never guessed);
* usage counts prompt and completion tokens from the server and the thinking span separately (``/tokenize``);
  ``input_transform_sha256`` hashes the exact request body, so a changed prompt or sampling is visible in the ledger.

Sampled decoding on a batching server is not bit-reproducible, so ``deterministic = False``: live-vs-ledger audits
compare distributions, not bytes (plan: predict-then-package).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from ..hashing import sha256_obj
from ..models.prompting import PublicAssets, parse, render
from ..schemas.service import ServiceRequest
from .engine import EngineCrashed, EngineOutput, EngineProfile, EngineUnavailable

HGNC_RE = re.compile(r"^HGNC:\d+$")
CONTEXT_RE = re.compile(r"maximum context length|context length|too long|exceeds the model|max_model_len", re.I)
TEXT_FAMILIES = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10", "I01", "I02", "M01", "M02",
                 "M04", "S01", "S02", "S03"]


def _post(url: str, body: dict[str, Any], api_key: str, timeout: float) -> tuple[int, dict[str, Any] | str]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "authorization": f"Bearer {api_key}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback only; never a proxy
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")[:4000]
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, txt
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise EngineUnavailable(f"{type(e).__name__}: {e}") from e


def _err_text(payload: dict[str, Any] | str) -> str:
    if isinstance(payload, dict):
        e = payload.get("error", payload)
        if isinstance(e, dict):
            return str(e.get("message") or e)
        return str(e)
    return str(payload)


def split_thinking(text: str) -> tuple[str, str]:
    """-> (thinking span, visible answer). An unterminated ``<think>`` means no answer was produced."""
    if "</think>" in text:
        head, tail = text.rsplit("</think>", 1)
        return head.replace("<think>", "", 1), tail
    if "<think>" in text:
        return text.split("<think>", 1)[1], ""
    return "", text


class ChatEngine:
    deterministic = False

    def __init__(self, system_id: str, base_url: str, api_key: str, served_model: str, serving: dict[str, Any],
                 assets: PublicAssets, gene_id_of: Callable[[str], str | None] | None = None,
                 report_path: Path | None = None, request_timeout_s: float = 1800.0, hardware: str | None = None):
        self.system_id = system_id
        self.name = f"vllm-chat:{system_id}"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.served_model = served_model
        self.serving = serving
        self.assets = assets
        self.gene_id_of = gene_id_of or (lambda g: g if HGNC_RE.match(g) else None)
        self.report_path = Path(report_path) if report_path else None
        self.timeout = request_timeout_s
        self.hardware = hardware

    def capabilities(self) -> dict[str, Any]:
        return {"engine": self.name, "deterministic": False, "families": TEXT_FAMILIES,
                "served_model": self.served_model, "max_model_len": self.serving["max_model_len"],
                "max_new_tokens": self.serving["max_new_tokens"], "sampling": self.serving["sampling"],
                "chat_template_kwargs": self.serving.get("chat_template_kwargs") or {}}

    # ------------------------------------------------------------------ request
    def messages(self, ep, tool_blocks: list[str] | None = None) -> list[dict[str, str]]:
        msgs = render(ep, self.assets, tool_blocks=tool_blocks)
        if self.serving.get("system_role") == "merge_into_first_user":
            sys_txt = msgs[0]["content"]
            msgs = [{"role": "user", "content": sys_txt + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        return msgs

    def body(self, req: ServiceRequest, tool_blocks: list[str] | None = None) -> dict[str, Any]:
        s = self.serving
        cap = min(int(s["max_new_tokens"]), int(req.budget.max_generated_tokens))
        b: dict[str, Any] = {"model": self.served_model, "messages": self.messages(req.episode, tool_blocks),
                             "max_tokens": cap,
                             "n": 1, "seed": int(req.seed) % (2 ** 31), "stream": False}
        b.update(s["sampling"])
        if s.get("chat_template_kwargs"):
            b["chat_template_kwargs"] = dict(s["chat_template_kwargs"])
        return b

    def _count_tokens(self, text: str) -> int | None:
        if not text:
            return 0
        try:
            code, j = _post(f"{self.base_url}/tokenize", {"model": self.served_model, "prompt": text,
                                                           "add_special_tokens": False}, self.api_key, 120.0)
        except EngineUnavailable:
            return None
        if code == 200 and isinstance(j, dict) and isinstance(j.get("count"), int):
            return j["count"]
        return None

    def _report(self, rec: dict[str, Any]) -> None:
        if self.report_path is None:
            return
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.report_path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def _profiles(self, specs: list[dict[str, Any]]) -> tuple[list[EngineProfile], dict[str, int]]:
        import numpy as np

        out, stats = [], {"listed": 0, "mapped": 0, "unmapped": 0, "duplicate_after_mapping": 0}
        # One artifact per kind (the submission schema rejects a second one). A P04 episode asks numeric_delta (q01,
        # ``genes``) AND signed_rank (q02, ``ranked``): the ranked_genes artifact is then the model's own q02 list.
        # The |delta|-ordered list derived from q01 is written only when no explicit ranked list was answered (the
        # scorer reads ranked_genes only for an answered signed_rank query, so the derived list never scores).
        explicit_ranked = any(sp["kind"] != "delta_profile" for sp in specs)
        for sp in specs:
            genes, vals = [], []
            for g, v in zip(sp["genes"], sp["values"]):
                stats["listed"] += 1
                h = self.gene_id_of(g)
                if h is None:
                    stats["unmapped"] += 1
                    continue
                if h in genes:
                    stats["duplicate_after_mapping"] += 1
                    continue
                stats["mapped"] += 1
                genes.append(h)
                vals.append(v)
            if sp["kind"] == "delta_profile":
                out.append(EngineProfile("delta_profile", np.array(genes, dtype="U"), np.array(vals, np.float32),
                                         "mean_log1p_tp10k_delta", "matched_control", "delta_profile"))
                if explicit_ranked:
                    continue
                order = sorted(range(len(genes)), key=lambda i: -abs(vals[i]))
                out.append(EngineProfile("ranked_genes", np.array([genes[i] for i in order], dtype="U"),
                                         np.array([float(np.sign(vals[i])) for i in order], np.float32),
                                         "signed_rank", "matched_control", "ranked_genes"))
            else:
                out.append(EngineProfile("ranked_genes", np.array(genes, dtype="U"), np.array(vals, np.float32),
                                         "signed_rank", "matched_control", "ranked_genes"))
        return out, stats

    # ------------------------------------------------------------------ predict
    def tool(self, req: ServiceRequest) -> tuple[list[str] | None, dict[str, Any] | None]:
        """Extra prompt sections from tools (composite systems override; plain chat systems have none)."""
        return None, None

    def predict(self, req: ServiceRequest) -> EngineOutput:
        ep = req.episode
        blocks, tool_meta = self.tool(req)
        body = self.body(req, blocks)
        xform = sha256_obj({"endpoint": "/v1/chat/completions", "body": body})
        t0 = time.monotonic()
        code, j = _post(f"{self.base_url}/v1/chat/completions", body, self.api_key, self.timeout)
        wall = round(time.monotonic() - t0, 3)
        usage: dict[str, Any] = {"prompt_tokens": None, "generated_tokens": None, "reasoning_tokens": None,
                                 "n_calls": 1, "native_profile_draws": None, "wall_time_s": wall,
                                 "peak_memory_mb": None, "hardware": self.hardware, "backend": "vllm",
                                 "truncated": False}
        if code == 400 and CONTEXT_RE.search(_err_text(j)):
            self._report({"request_id": req.request_id, "status": "length_limit", "code": "context_overflow",
                          **({"tool": tool_meta} if tool_meta is not None else {})})
            return EngineOutput("length_limit", None, "", usage, "context_overflow", xform,
                                failure_code="context_overflow", failure_detail=_err_text(j)[:1000])
        if code != 200 or not isinstance(j, dict) or not j.get("choices"):
            raise EngineCrashed(f"vLLM HTTP {code}: {_err_text(j)[:500]}")
        ch = j["choices"][0]
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        if msg.get("reasoning_content"):  # a server-side reasoning parser, if one was enabled, is folded back
            text = f"<think>{msg['reasoning_content']}</think>{text}"
        finish = ch.get("finish_reason")
        u = j.get("usage") or {}
        usage.update(prompt_tokens=u.get("prompt_tokens"), generated_tokens=u.get("completion_tokens"))
        think, _ = split_thinking(text)
        usage["reasoning_tokens"] = self._count_tokens(think) if think.strip() else 0  # None if uncountable
        if finish == "length":
            usage["truncated"] = True
            self._report({"request_id": req.request_id, "status": "length_limit", "code": "max_new_tokens",
                          "thinking_open": "<think>" in text and "</think>" not in text,
                          **({"tool": tool_meta} if tool_meta is not None else {})})
            return EngineOutput("length_limit", None, text, usage, finish, xform, failure_code="max_new_tokens",
                                failure_detail=f"generation hit the {body['max_tokens']}-token cap")
        sub, specs, rep = parse(text, ep)
        rec = {"request_id": req.request_id, "status": rep.status, "code": rep.code, "n_answered": rep.n_answered,
               "n_queries": len(ep.queries), "dropped": rep.dropped, "renormalized": rep.renormalized,
               "n_claims": rep.n_claims, "claims_dropped": rep.claims_dropped, "rationale": rep.rationale,
               "aliased": rep.aliased, "zero_filled": rep.zero_filled}
        if tool_meta is not None:
            rec["tool"] = tool_meta
        if sub is None:
            self._report(rec)
            return EngineOutput("invalid_output", None, text, usage, finish, xform, failure_code=rep.code,
                                failure_detail=rep.detail or "")
        if rep.n_answered == 0:
            self._report({**rec, "status": "invalid_output", "code": "no_valid_answers"})
            return EngineOutput("invalid_output", None, text, usage, finish, xform, failure_code="no_valid_answers",
                                failure_detail=json.dumps(dict(list(rep.dropped.items())[:20]))[:2000])
        profiles, pstats = self._profiles(specs) if specs else ([], {})
        if specs:
            rec["profile_genes"] = pstats
        self._report(rec)
        return EngineOutput("ok", sub, text, usage, finish, xform, profiles=profiles)
