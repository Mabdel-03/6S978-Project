"""Run the benchmark on API models through an OpenAI-compatible gateway (default: Prime Inference).

Writes the same prediction format as moa_pilot.run (one JSON line per item x sample) to <bench>/preds/, so
score.py / judge.py pick it up unchanged. Reasoning text, when the API returns it, is kept as
"<think>...</think>" before the answer. Every line also records token usage and cost.

Safety: the API key is read from a file (default ~/.config/prime/api_key) and never printed. A hard budget
(--budget-usd) stops new requests once the running cost, from the catalog's prices and the reported usage,
reaches it. Re-running resumes: (id, sample) pairs already in --out are skipped.

    python -m dnaharness.bench.api_run --bench <bench>/v1 --model anthropic/claude-sonnet-5.5 \\
        --out <bench>/v1/preds/claude-sonnet-5.5.jsonl --budget-usd 5 [--limit 100] [--n 1]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

BASE_URL = "https://api.pinference.ai/api/v1"
KEY_FILE = Path.home() / ".config" / "prime" / "api_key"


def _key(path: Path) -> str:
    return path.read_text().strip()


def prices(client_sync, model: str) -> tuple[float, float]:
    for m in client_sync.models.list().data:
        if m.id == model:
            p = getattr(m, "pricing", None) or (m.model_extra or {}).get("pricing") or {}
            if p.get("input_usd_per_mtok") is None and p.get("prompt") is not None:   # OpenRouter: USD per token
                return float(p["prompt"]) * 1e6, float(p.get("completion") or 0) * 1e6
            return float(p.get("input_usd_per_mtok") or 0), float(p.get("output_usd_per_mtok") or 0)
    raise SystemExit(f"model {model} not in the catalog")


def select(items: list, limit: int | None, seed: int = 0) -> list:
    if not limit:
        return items
    r = random.Random(seed)
    items = items[:]
    r.shuffle(items)
    return items[:limit]


async def main_async(a) -> None:
    from openai import AsyncOpenAI, OpenAI
    key = _key(a.key_file)
    p_in, p_out = prices(OpenAI(base_url=a.base_url, api_key=key), a.model)
    items = [json.loads(l) for l in open(a.bench / a.items)]
    items = select(items, a.limit)
    done, spent = set(), 0.0
    if a.out.exists():
        for l in open(a.out):
            r = json.loads(l)
            done.add((r["id"], r["sample"]))
            spent += r.get("cost_usd", 0.0)
    todo = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done]
    print(f"{a.model}: ${p_in}/${p_out} per Mtok, {len(todo)} calls to make, ${spent:.2f} already spent, "
          f"budget ${a.budget_usd:.2f}", flush=True)
    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=a.timeout, max_retries=0)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    state = {"spent": spent, "n": 0, "err": 0, "stopped": False, "t0": time.time()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f = open(a.out, "a")

    async def one(it, s):
        async with sem:
            if state["stopped"] or state["spent"] >= a.budget_usd:
                state["stopped"] = True
                return
            kw = {"max_tokens": a.max_tokens}
            if a.reasoning_effort:
                kw["reasoning_effort"] = a.reasoning_effort
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(
                        model=a.model, messages=[{"role": "user", "content": it["prompt"]}], **kw)
                    if not r.choices:                      # gateway occasionally returns an empty response
                        raise RuntimeError("empty choices")
                    break
                except Exception as e:                                     # noqa: BLE001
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
            extra = msg.model_extra or {}
            reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
            if isinstance(reasoning, list):
                reasoning = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in reasoning)
            content = msg.content or ""
            u = r.usage
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None) if u else None
            cost = pt / 1e6 * p_in + ct / 1e6 * p_out
            rec = {"id": it["id"], "model": a.model, "sample": s, "think": True,
                   "text": (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + content,
                   "finish": ch.finish_reason, "prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt,
                   "has_reasoning_text": bool(reasoning), "cost_usd": cost}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                state["spent"] += cost
                state["n"] += 1
                if state["n"] % 50 == 0:
                    el = time.time() - state["t0"]
                    print(f"  {state['n']}/{len(todo)} done, ${state['spent']:.2f} spent, {state['err']} errors, "
                          f"{el / 60:.1f} min", flush=True)

    async def safe(it, s):
        try:
            await one(it, s)
        except Exception as e:                                             # noqa: BLE001
            state["err"] += 1
            print(f"  {it['id']}: {type(e).__name__} {str(e)[:200]}", flush=True)
    await asyncio.gather(*(safe(it, s) for it, s in todo))
    f.close()
    print(f"{a.model}: {state['n']} new answers, {state['err']} errors, total spent ${state['spent']:.2f}"
          + ("  [STOPPED: budget reached or auth error]" if state["stopped"] else ""), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--items", default="items.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None, help="random subset of items (seeded), for pilots")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--key-file", type=Path, default=KEY_FILE)
    a = ap.parse_args(argv)
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
