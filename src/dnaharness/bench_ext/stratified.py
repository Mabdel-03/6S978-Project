"""Perturbation-stratified subset builder and cross-family runner (vLLM + API).

Unlike random item subsampling (which breaks per-perturbation pairing for ES, RD, SU, DS, MR, MS,
MD, GL, and drops `name_only` entries needed for `knows_other` in LR), `build` selects whole
perturbations stratified across (source, class) and automatically includes:
  - every requested condition for every selected perturbation, AND
  - the `name_only` item for every `other` perturbation referenced in `name_conflict` items,
so `dnaharness.bench.score` computes exact, unbiased paired metrics and bootstrap CIs.

`run-vllm` runs any open-weights model on ORCD (Qwen3 with/without thinking, Llama, Gemma,
DeepSeek-R1-Distill, Mistral, etc.) with chunked checkpointing + resume and safe chat-template
handling (only passes `enable_thinking` when supported by the tokenizer).

`run-api` runs OpenAI-compatible API models with budget cap, resume, and reasoning preservation.

Usage:
  python -m dnaharness.bench_ext.stratified build --items <bench>/v1/items.jsonl \\
      --out-dir <bench>/v1_ext/crossfamily --per-class 5
  python -m dnaharness.bench_ext.stratified run-vllm --items <bench>/v1_ext/crossfamily/items.jsonl \\
      --model meta-llama/Llama-3.3-70B-Instruct --out <bench>/v1_ext/crossfamily/preds/Llama-3.3-70B-Instruct.jsonl --tp 2
  python -m dnaharness.bench_ext.stratified run-api --items <bench>/v1_ext/crossfamily/items.jsonl \\
      --model anthropic/claude-sonnet-4 --out <bench>/v1_ext/crossfamily/preds/claude-sonnet-4.jsonl --budget-usd 10
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from dnaharness.bench_ext._backend import BatchedGenerator, render_chat_prompt

CORE_AND_CAUSAL = [
    "hidden_real", "hidden_scramble", "hidden_hallmark",
    "name_only", "name_real", "name_conflict",
    "retr_hidden", "retr_conflict", "retr_wrong", "retr_wrong_truesim",
    "retr_hidden_badshared", "retr_wrong_fakeshared", "retr_crosscell",
    "hidden_flip", "marker_ablate", "random_ablate",
    "marker_inject", "marker_inject_flip", "marker_conflict",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stratified(
    items_path: Path,
    out_dir: Path,
    per_class: int = 5,
    sources: list[str] | None = None,
    conditions: list[str] | None = None,
    only_knn_correct: bool = True,
    seed: int = 0,
) -> Path:
    """Select whole perturbations stratified by (source, class) and preserve all paired conditions."""
    cond_set = set(conditions or CORE_AND_CAUSAL)
    all_items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    if sources:
        src_set = set(sources)
        all_items = [it for it in all_items if it["source"] in src_set]

    by_sp: dict[tuple[str, str], list[dict]] = defaultdict(list)
    name_only_idx: dict[tuple[str, str], dict] = {}
    for it in all_items:
        by_sp[(it["source"], it["pert"])].append(it)
        if it["condition"] == "name_only":
            name_only_idx[(it["source"], it["pert"])] = it

    by_sc: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (src, pert), group in sorted(by_sp.items()):
        if only_knn_correct and not group[0].get("knn_correct", True):
            continue
        by_sc[(src, group[0]["cls"])].append(pert)

    rng = random.Random(seed)
    selected_sp: set[tuple[str, str]] = set()
    picked_meta: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for (src, cls), perts in sorted(by_sc.items()):
        pool = sorted(perts)
        rng.shuffle(pool)
        chosen = sorted(pool[:per_class])
        picked_meta[src][cls] = chosen
        for p in chosen:
            selected_sp.add((src, p))

    out_items: list[dict] = []
    seen_ids: set[str] = set()
    needed_other_name_only: set[tuple[str, str]] = set()

    for sp in sorted(selected_sp):
        for it in by_sp[sp]:
            if it["condition"] not in cond_set:
                continue
            out_items.append(it)
            seen_ids.add(it["id"])
            if it["condition"] == "name_conflict" and "other" in it:
                needed_other_name_only.add((it["source"], it["other"]))

    # Ensure `knows_other` in bench.score.LR has `name_only` coverage for every false name `other`.
    added_extra_name_only = 0
    if "name_only" in cond_set or "name_conflict" in cond_set:
        for sp in sorted(needed_other_name_only):
            it = name_only_idx.get(sp)
            if it and it["id"] not in seen_ids:
                out_items.append(it)
                seen_ids.add(it["id"])
                added_extra_name_only += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    out_items_path = out_dir / "items.jsonl"
    with out_items_path.open("w", encoding="utf-8") as f:
        for it in out_items:
            f.write(json.dumps(it) + "\n")

    manifest = {
        "source_items": str(items_path),
        "source_sha256": _sha256(items_path),
        "per_class": per_class,
        "only_knn_correct": only_knn_correct,
        "seed": seed,
        "n_selected_perturbations": len(selected_sp),
        "n_extra_other_name_only": added_extra_name_only,
        "n_items": len(out_items),
        "conditions": sorted({it["condition"] for it in out_items}),
        "selected_by_source_class": {s: dict(c) for s, c in picked_meta.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(out_items)} stratified items ({len(selected_sp)} perturbations + "
          f"{added_extra_name_only} extra name_only for LR) -> {out_items_path}")
    return out_items_path


def run_vllm(
    items_path: Path,
    model: str,
    out_path: Path,
    tp: int = 1,
    n: int = 2,
    think: bool = True,
    max_tokens: int = 8192,
    max_model_len: int = 16384,
    temperature: float = 0.6,
    top_p: float = 0.95,
    chunk_size: int = 256,
    gpu_mem: float = 0.90,
    backend: str = "auto",
    batch_size: int = 16,
) -> None:
    """Run an open-weights model with chunked checkpointing and resume (vLLM or Transformers)."""
    items = [json.loads(l) for l in open(items_path, encoding="utf-8") if l.strip()]
    done: set[tuple[str, int]] = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["id"], int(r["sample"])))

    pending_items = [it for it in items if any((it["id"], s) not in done for s in range(n))]
    if not pending_items:
        print(f"All {len(items) * n} generations already exist in {out_path}")
        return

    gen = BatchedGenerator(model, backend=backend, tp=tp, max_model_len=max_model_len,
                           gpu_mem=gpu_mem, batch_size=batch_size)
    print(f"[{model}] backend={gen.backend} think={think} tp={tp} n={n}: "
          f"{len(pending_items)}/{len(items)} items pending -> {out_path}", flush=True)
    top_k = 20 if "qwen" in model.lower() else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    written = 0
    with out_path.open("a", encoding="utf-8") as f:
        for start in range(0, len(pending_items), chunk_size):
            batch = pending_items[start:start + chunk_size]
            prompts = [render_chat_prompt(gen.tok, it["prompt"], think=think) for it in batch]
            res = gen.generate(prompts, n=n, temperature=temperature, top_p=top_p,
                               top_k=top_k, max_tokens=max_tokens)
            for it, samples in zip(batch, res):
                for j, (txt, finish) in enumerate(samples):
                    if (it["id"], j) in done:
                        continue
                    rec = {"id": it["id"], "sample": j, "model": model, "think": think,
                           "text": txt, "finish": finish}
                    f.write(json.dumps(rec) + "\n")
                    done.add((it["id"], j))
                    written += 1
            f.flush()
            el = (time.time() - t0) / 60
            print(f"  chunk {min(start + chunk_size, len(pending_items))}/{len(pending_items)} "
                  f"({written} new outputs, {el:.1f} min)", flush=True)
    print(f"Done: {written} new outputs -> {out_path}", flush=True)


async def _run_api_async(a) -> None:
    from openai import AsyncOpenAI, OpenAI

    if a.api_key_env and os.environ.get(a.api_key_env):
        key = os.environ[a.api_key_env].strip()
    else:
        key = a.key_file.read_text(encoding="utf-8").strip()

    p_in, p_out = a.price_in, a.price_out
    if p_in is None or p_out is None:
        sync_client = OpenAI(base_url=a.base_url, api_key=key)
        p_in, p_out = 0.0, 0.0
        try:
            for m in sync_client.models.list().data:
                if m.id == a.model:
                    pr = getattr(m, "pricing", None) or (getattr(m, "model_extra", None) or {}).get("pricing") or {}
                    p_in = float(pr.get("input_usd_per_mtok") or pr.get("prompt") or 0)
                    p_out = float(pr.get("output_usd_per_mtok") or pr.get("completion") or 0)
                    break
        except Exception:  # noqa: BLE001
            pass

    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    done, spent = set(), 0.0
    if a.out.exists():
        for line in open(a.out, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["id"], int(r["sample"])))
                spent += float(r.get("cost_usd", 0.0))

    todo = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done]
    print(f"[{a.model}] ${p_in}/${p_out} per Mtok, {len(todo)} calls pending, "
          f"${spent:.2f} spent, budget ${a.budget_usd:.2f}", flush=True)

    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=a.timeout, max_retries=0)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    state = {"spent": spent, "n": 0, "err": 0, "stopped": False, "t0": time.time()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f = a.out.open("a", encoding="utf-8")

    async def one(it, s):
        async with sem:
            if state["stopped"] or state["spent"] >= a.budget_usd:
                state["stopped"] = True
                return
            kw: dict = {"max_tokens": a.max_tokens}
            if a.reasoning_effort:
                kw["reasoning_effort"] = a.reasoning_effort
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(
                        model=a.model, messages=[{"role": "user", "content": it["prompt"]}], **kw)
                    if not getattr(r, "choices", None):
                        raise RuntimeError("API returned empty choices")
                    break
                except Exception as e:  # noqa: BLE001
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 403, 404):
                        state["err"] += 1
                        print(f"  {it['id']}: HTTP {code} {str(e)[:200]}", flush=True)
                        if code in (401, 403):
                            state["stopped"] = True
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            else:
                state["err"] += 1
                return
            ch = r.choices[0]
            msg = ch.message
            extra = getattr(msg, "model_extra", None) or {}
            reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
            if isinstance(reasoning, list):
                reasoning = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in reasoning)
            content = msg.content or ""
            u = r.usage
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            cost = pt / 1e6 * p_in + ct / 1e6 * p_out
            rec = {
                "id": it["id"], "model": a.model, "sample": s,
                "think": bool(reasoning or (a.reasoning_effort and a.reasoning_effort.lower() != "none")),
                "text": (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + content,
                "finish": ch.finish_reason, "prompt_tokens": pt, "completion_tokens": ct,
                "has_reasoning_text": bool(reasoning), "cost_usd": cost,
            }
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                state["spent"] += cost
                state["n"] += 1
                if state["n"] % 50 == 0:
                    print(f"  {state['n']}/{len(todo)} done, ${state['spent']:.2f}, {state['err']} err, "
                          f"{(time.time() - state['t0']) / 60:.1f} min", flush=True)

    await asyncio.gather(*(one(it, s) for it, s in todo))
    f.close()
    print(f"[{a.model}] {state['n']} new, {state['err']} err, total ${state['spent']:.2f}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build a perturbation-stratified subset preserving paired conditions")
    b.add_argument("--items", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--per-class", type=int, default=5)
    b.add_argument("--sources", nargs="*", default=None)
    b.add_argument("--conditions", nargs="*", default=None)
    b.add_argument("--include-knn-wrong", action="store_true")
    b.add_argument("--seed", type=int, default=0)

    rv = sub.add_parser("run-vllm", help="Run an open-weights model via vLLM with resume")
    rv.add_argument("--items", type=Path, required=True)
    rv.add_argument("--model", required=True)
    rv.add_argument("--out", type=Path, required=True)
    rv.add_argument("--tp", type=int, default=1)
    rv.add_argument("--n", type=int, default=2)
    rv.add_argument("--no-think", action="store_true")
    rv.add_argument("--max-tokens", type=int, default=8192)
    rv.add_argument("--max-model-len", type=int, default=16384)
    rv.add_argument("--temperature", type=float, default=0.6)
    rv.add_argument("--chunk-size", type=int, default=256)
    rv.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    rv.add_argument("--batch-size", type=int, default=16)

    ra = sub.add_parser("run-api", help="Run an OpenAI-compatible API model on a stratified subset")
    ra.add_argument("--items", type=Path, required=True)
    ra.add_argument("--model", required=True)
    ra.add_argument("--out", type=Path, required=True)
    ra.add_argument("--budget-usd", type=float, required=True)
    ra.add_argument("--n", type=int, default=1)
    ra.add_argument("--max-tokens", type=int, default=8192)
    ra.add_argument("--reasoning-effort", default=None)
    ra.add_argument("--concurrency", type=int, default=12)
    ra.add_argument("--timeout", type=float, default=600)
    ra.add_argument("--base-url", default="https://api.pinference.ai/api/v1")
    ra.add_argument("--key-file", type=Path, default=Path.home() / ".config" / "prime" / "api_key")
    ra.add_argument("--api-key-env", default=None)
    ra.add_argument("--price-in", type=float, default=None)
    ra.add_argument("--price-out", type=float, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_stratified(a.items, a.out_dir, a.per_class, a.sources, a.conditions,
                         only_knn_correct=not a.include_knn_wrong, seed=a.seed)
    elif a.cmd == "run-vllm":
        run_vllm(a.items, a.model, a.out, a.tp, a.n, not a.no_think,
                 a.max_tokens, a.max_model_len, a.temperature, chunk_size=a.chunk_size,
                 backend=a.backend, batch_size=a.batch_size)
    else:
        asyncio.run(_run_api_async(a))


if __name__ == "__main__":
    main()
