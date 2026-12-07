"""Shared batched GPU generation helper supporting both vLLM and Transformers (`evo2-30869827.sif`)."""
from __future__ import annotations

import importlib.util
import inspect


def resolve_backend(backend: str = "auto") -> str:
    if backend != "auto":
        return backend
    try:
        import vllm  # noqa: F401
        return "vllm"
    except ImportError:
        return "transformers"


def render_chat_prompt(tok, user_content: str, think: bool) -> str:
    """Apply chat template safely across Qwen3 (supports enable_thinking) and non-Qwen tokenizers."""
    msgs = [{"role": "user", "content": user_content}]
    return render_chat_messages(tok, msgs, think=think)


def render_chat_messages(tok, messages: list[dict], think: bool) -> str:
    """Apply chat template safely to multi-turn messages across Qwen3 and non-Qwen tokenizers."""
    if not getattr(tok, "chat_template", None):
        return "\n".join(m["content"] for m in messages) + "\n"
    sig = inspect.signature(tok.apply_chat_template)
    tpl = str(getattr(tok, "chat_template", ""))
    kw: dict = {"tokenize": False, "add_generation_prompt": True}
    if "enable_thinking" in sig.parameters or "enable_thinking" in tpl:
        try:
            return tok.apply_chat_template(messages, enable_thinking=think, **kw)
        except TypeError:
            pass
    return tok.apply_chat_template(messages, **kw)


class BatchedGenerator:
    """Unified batched generator wrapping either vLLM or HuggingFace Transformers."""

    def __init__(
        self,
        model: str,
        backend: str = "auto",
        tp: int = 1,
        max_model_len: int = 16384,
        gpu_mem: float = 0.90,
        batch_size: int = 16,
    ):
        self.model_name = model
        self.backend = resolve_backend(backend)
        self.batch_size = batch_size
        if self.backend == "vllm":
            from vllm import LLM
            self.llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_model_len,
                           gpu_memory_utilization=gpu_mem, seed=0, trust_remote_code=False)
            self.tok = self.llm.get_tokenizer()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model)
            self.tok.padding_side = "left"
            if self.tok.pad_token_id is None:
                self.tok.pad_token_id = self.tok.eos_token_id
            load_kw = {"torch_dtype": torch.bfloat16}
            if importlib.util.find_spec("accelerate") is not None:
                load_kw["device_map"] = "auto"
            self.hf_model = AutoModelForCausalLM.from_pretrained(model, **load_kw)
            if "device_map" not in load_kw and torch.cuda.is_available():
                self.hf_model = self.hf_model.to("cuda")
            self.hf_model.eval()

    def generate(
        self,
        prompts: list[str],
        n: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int | None = None,
        max_tokens: int = 8192,
    ) -> list[list[tuple[str, str]]]:
        """Return list (per prompt) of list (n samples) of (text, finish_reason)."""
        if self.backend == "vllm":
            from vllm import SamplingParams
            kw = {"n": n, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, "seed": 0}
            if top_k is not None:
                kw["top_k"] = top_k
            res = self.llm.generate(prompts, SamplingParams(**kw))
            return [[(o.text, o.finish_reason) for o in r.outputs] for r in res]

        import torch
        all_out: list[list[tuple[str, str]]] = [[] for _ in prompts]
        do_sample = temperature > 0.0
        for sample_idx in range(n):
            for start in range(0, len(prompts), self.batch_size):
                batch_p = prompts[start:start + self.batch_size]
                enc = self.tok(batch_p, return_tensors="pt", padding=True, add_generation_prompt=False).to(
                    self.hf_model.device
                )
                in_len = enc["input_ids"].shape[1]
                gen_kw = {
                    "max_new_tokens": max_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": self.tok.pad_token_id,
                    "eos_token_id": self.tok.eos_token_id,
                }
                if do_sample:
                    gen_kw["temperature"] = temperature
                    gen_kw["top_p"] = top_p
                    if top_k is not None:
                        gen_kw["top_k"] = top_k
                torch.manual_seed(sample_idx * 10000 + start)
                with torch.no_grad():
                    gen = self.hf_model.generate(**enc, **gen_kw)
                for i, seq in enumerate(gen):
                    out_ids = seq[in_len:]
                    # Strip trailing pad tokens for accurate length check
                    non_pad = (out_ids != self.tok.pad_token_id).nonzero(as_tuple=True)[0]
                    n_tok = int(non_pad[-1].item()) + 1 if len(non_pad) else 0
                    txt = self.tok.decode(out_ids[:n_tok], skip_special_tokens=True)
                    finish = "length" if n_tok >= max_tokens else "stop"
                    all_out[start + i].append((txt, finish))
        return all_out
