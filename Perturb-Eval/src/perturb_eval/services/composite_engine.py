"""Composite engine: a chat model answering with CellGemma's predictions as a labeled tool block (DR-026).

``CompositeEngine`` is ``ChatEngine`` (same server, sampling, caps, parser and failure semantics as the chat component,
e.g. ``qwen3_8b_think``) plus one prompt section from ``models.composite.ToolBlockBuilder`` over a CACHE-ONLY CellGemma
runtime (``CellGemmaRuntime(base_url=None)`` pointed at a finished ``cellgemma_e4b`` run's profile cache):

* composite draw d reads CellGemma draw d of the same profile (``draw_map: same_draw``); a profile that should exist
  but is not cached raises ``EngineUnavailable`` -> infrastructure error (no reward), never a degraded prompt;
* the live audit (``bypass_ledger``) regenerates the chat completion only; the tool block always comes from the
  ledgered CellGemma generation, because the composite never samples CellGemma itself;
* synthetic-track episodes (S01-S03) are ``unsupported_interface``: CellGemma has no input for an abstract SCM, and the
  registry declares the composite S support as unsupported (configs/tasks.yaml);
* tool provenance per condition (profile key, draw, decoder, finish reason, text hash, or the unavailability reason)
  goes to the parse report; the tool text itself is inside the request body, so ``input_transform_sha256`` covers it.
"""

from __future__ import annotations

from typing import Any

from ..hashing import sha256_obj
from ..models.composite import ToolBlockBuilder
from ..models.prompting import _symbols
from ..schemas.service import ServiceRequest
from .engine import EngineOutput
from .openai_engine import TEXT_FAMILIES, ChatEngine

COMPOSITE_FAMILIES = [f for f in TEXT_FAMILIES if not f.startswith("S")]


class CompositeEngine(ChatEngine):
    def __init__(self, system_id: str, base_url: str, api_key: str, served_model: str, serving: dict[str, Any],
                 assets, tool_runtime: Any, composite: dict[str, Any], **kw):
        super().__init__(system_id, base_url, api_key, served_model, serving, assets, **kw)
        self.name = f"vllm-composite:{system_id}"
        self.composite = composite
        self.builder = ToolBlockBuilder(tool_runtime, composite["tool_mode"], composite["top_k"],
                                        composite["top_k_profile"])

    def capabilities(self) -> dict[str, Any]:
        cap = super().capabilities()
        cap.update(engine=self.name, families=COMPOSITE_FAMILIES, unsupported=["S01", "S02", "S03"],
                   tool={k: self.composite[k] for k in ("tool", "tool_mode", "top_k", "top_k_profile", "draw_map")})
        return cap

    def tool(self, req: ServiceRequest) -> tuple[list[str] | None, dict[str, Any] | None]:
        res = self.builder.build(req.episode, _symbols(req.episode), req.draw_index)
        return res.blocks, res.meta

    def predict(self, req: ServiceRequest) -> EngineOutput:
        ep = req.episode
        if ep.task_family.startswith("S"):
            usage = {"prompt_tokens": None, "generated_tokens": None, "reasoning_tokens": None, "n_calls": 0,
                     "native_profile_draws": None, "wall_time_s": None, "peak_memory_mb": None,
                     "hardware": self.hardware, "backend": "vllm", "truncated": False}
            return EngineOutput("unsupported_interface", None, None, usage, None,
                                sha256_obj({"engine": self.name, "unsupported": "synthetic_track"}),
                                failure_detail="composite: CellGemma has no input for synthetic systems")
        return super().predict(req)
