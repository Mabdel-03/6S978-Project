"""Claude models behind the gateway (root controller for the RLM / coding arms, or a direct arm).

The sandbox only ever talks to the gateway's OpenAI-style route; the gateway, which holds the API key,
calls the Messages API with the official SDK and returns an OpenAI-shaped completion, so the in-sandbox
`rlms` loop is unchanged and the key never enters a sandbox. Budgets, call logs and the handle policy
are the gateway's (Claude reads no native DNA: handles reaching it are neutralized; a handle the root
puts in an `llm_query` prompt still resolves natively on a BioReason child route).

Decoding is NOT the vLLM policy: current Claude models reject temperature/top_p/top_k and have no seed,
so Claude trials are sampled at the API's defaults and are not seed-reproducible (logged per call).
Thinking is adaptive (summaries kept for the call log), effort is fixed per job.

Server-side refusal fallbacks are OFF by default on purpose: a fallback silently swaps the controller
model mid-trial, which would confound a model comparison. A refusal is returned as an empty answer and
logged with its stop_details; `--claude-fallbacks` turns fallbacks on (served-by model is logged).
"""
from __future__ import annotations

import asyncio
import os
from typing import List, Optional, Tuple

API_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")


def is_api_model(name: str) -> bool:
    return name.startswith("claude-")


def to_messages(parts_messages: List[dict]) -> Tuple[str, List[dict]]:
    """Gateway Resolved.messages ({"role", "parts": [("text", s) | ("dna", sha)]}) -> (system, messages).

    System turns are joined into `system`; consecutive same-role turns are merged (the API requires
    alternation); a leading assistant turn gets an empty user turn before it."""
    system, msgs = [], []
    for m in parts_messages:
        if any(kind == "dna" for kind, _ in m["parts"]):
            raise ValueError("a native DNA span reached a Claude model (handle policy must neutralize it)")
        text = "".join(t for _, t in m["parts"])
        role = m.get("role", "user")
        if role == "system":
            system.append(text)
            continue
        role = "assistant" if role == "assistant" else "user"
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + text
        else:
            msgs.append({"role": role, "content": text})
    if not msgs or msgs[0]["role"] != "user":
        msgs.insert(0, {"role": "user", "content": "(begin)"})
    if msgs[-1]["role"] == "assistant":      # no prefill on current models
        msgs.append({"role": "user", "content": "Continue."})
    for m in msgs:
        if not m["content"].strip():
            m["content"] = "(empty)"
    return "\n\n".join(system), msgs


class ClaudeBackend:
    def __init__(self, model: str, effort: str = "medium", fallbacks: bool = False):
        import anthropic
        self.model, self.effort, self.fallbacks = model, effort, fallbacks
        self.stream_retries, self.retry_base_s = 3, 5.0
        # retries: the SDK retries 408/409/429/5xx + connection errors; a slow trial is bounded by the
        # sandbox client's 1500 s timeout and the Harbor agent timeout, not here.
        self.client = anthropic.AsyncAnthropic(max_retries=4, timeout=1200.0)

    async def _stream(self, kw: dict):
        if self.fallbacks:
            async with self.client.beta.messages.stream(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw) as s:
                return await s.get_final_message()
        async with self.client.messages.stream(**kw) as s:
            return await s.get_final_message()

    async def complete(self, parts_messages: List[dict], max_tokens: int) -> dict:
        import anthropic
        system, messages = to_messages(parts_messages)
        kw = dict(model=self.model, max_tokens=int(max_tokens), messages=messages,
                  thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": self.effort},
                  # the RLM loop resends a growing history every turn: cache the prefix automatically
                  cache_control={"type": "ephemeral"})
        if system:
            kw["system"] = system
        msg, last = None, None
        for attempt in range(self.stream_retries + 1):
            try:
                msg = await self._stream(kw)
                break
            except anthropic.BadRequestError as e:
                return {"error": 400, "message": e.message}
            except anthropic.RateLimitError as e:
                # API rate limit (the SDK already backed off): retry here too, and never surface it as 429,
                # which the sandbox reads as the TRIAL's token budget running out
                last = f"429 rate limit: {e.message}"
            except anthropic.APIStatusError as e:
                # >=500, or an error event mid-stream (arrives on an HTTP 200 stream, so the SDK's own
                # retries never see it): an infrastructure failure, not a model outcome -> retry
                if e.status_code < 500 and e.status_code != 200:
                    return {"error": 502, "message": f"{e.status_code}: {e.message}"}
                last = f"{e.status_code}: {e.message}"
            except anthropic.APIConnectionError as e:
                last = f"connection: {e}"
            if attempt < self.stream_retries:
                await asyncio.sleep(min(60.0, self.retry_base_s * 2 ** attempt))
        if msg is None:
            return {"error": 502, "message": f"after {self.stream_retries + 1} attempts: {last}"}
        text = "".join(b.text for b in msg.content if b.type == "text")
        reasoning = "\n".join(b.thinking for b in msg.content if b.type == "thinking" and b.thinking)
        u = msg.usage
        stop_details = getattr(msg, "stop_details", None)
        return {
            "content": "" if msg.stop_reason == "refusal" else text,
            "reasoning": reasoning,
            "stop_reason": msg.stop_reason,
            "stop_details": stop_details.to_dict() if stop_details is not None else None,
            "served_by": msg.model,
            "request_id": getattr(msg, "_request_id", None),
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,            # thinking included (billed as output)
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        }


def finish_reason(stop_reason: Optional[str]) -> str:
    return {"max_tokens": "length", "refusal": "content_filter"}.get(stop_reason or "", "stop")


def check_credentials() -> None:
    """Fail at gateway start, not on the first trial."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("[gateway] a Claude model is configured but neither ANTHROPIC_API_KEY nor "
                         "ANTHROPIC_AUTH_TOKEN is set in the gateway's environment")
