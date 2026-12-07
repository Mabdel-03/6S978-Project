"""Factorial composition of programmatic verifier x mitig2 (claim framing + balanced demos).

Separately versioned under `bench_ext` without modifying `bench/v1` or `dnaharness/bench/mitig2.py`.
Supports:
  1. `build-mitig`: converts `v1_crossfamily` items into paired `v1_mitig_only` / `v1_verifier_mitig`
     items applying `mitig2.CLAIM` unverified sample-sheet framing to named prompts and prepending
     disjoint 4-shot balanced `mitig2` demonstrations for drug sources (`lincs_drug`, `thp1_drug`).
     (`name_only` items stay untouched so per-perturbation drug knowledge denominators remain identical.)
  2. `build-conflict-claim`: applies unverified sample-sheet claim framing to `v1_conflict_flag`
     items so frontier models can be tested with both `EVIDENCE_CONFLICT: yes|no` and claim framing.
  3. `run-api`: two-pass programmatic verifier API runner that safely isolates the target case
     (`=== Your case ===`) before extracting query genes or auditing retrieval/mechanism direction.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from dnaharness.bench.build import K, LETTERS, Markers, SOURCES as BUILD_SOURCES, load_source, select_classes
from dnaharness.bench.mitig2 import CLAIM, DEMO_HEAD, DEMO_TAIL, MECH
from dnaharness.bench_ext.grounding_audit import extract_prompt_genes
from dnaharness.bench_ext.verifier_arm import audit_draft_answer, inject_audit_block

DRUG_SOURCES = ("lincs_drug", "thp1_drug")
COMPOUND_LINE_RX = re.compile(r"^Compound:\s*(.+?)\.$", re.M)
KD_LINE_RX = re.compile(r"^Knocked-down gene:\s*(.+?)\.$", re.M)
KD_CLAIM = "The sample sheet lists this knocked-down gene as {} (unverified)."


def apply_claim_framing(prompt: str) -> str:
    """Reframe explicit compound / knockdown identity lines as unverified sample-sheet claims."""
    out = COMPOUND_LINE_RX.sub(lambda m: CLAIM.format(m.group(1)), prompt)
    out = KD_LINE_RX.sub(lambda m: KD_CLAIM.format(m.group(1)), out)
    return out


def split_case_prompt(prompt: str) -> tuple[str, str]:
    """Return `(demo_prefix, target_case_prompt)` when 4-shot `mitig2` demos are prepended."""
    if DEMO_TAIL in prompt:
        idx = prompt.rfind(DEMO_TAIL) + len(DEMO_TAIL)
        return prompt[:idx], prompt[idx:]
    return "", prompt


def inject_case_audit_block(prompt: str) -> tuple[str, dict]:
    """Insert retrieval audit block ONLY inside the target case portion (ignoring few-shot demos)."""
    prefix, target = split_case_prompt(prompt)
    audited_target, audit = inject_audit_block(target)
    return prefix + audited_target, audit


def audit_case_draft(item: dict, draft_text: str, vocab: set[str], retr_audit: dict) -> list[str]:
    """Run `audit_draft_answer` strictly against the target case prompt (not demo genes)."""
    _, target = split_case_prompt(item["prompt"])
    return audit_draft_answer({**item, "prompt": target}, draft_text, vocab, retr_audit)


def build_disjoint_demos(data_dir: Path, xf_items: list[dict], seed: int = 0) -> dict[str, dict]:
    """Build 4-shot balanced `mitig2` demos for drug sources excluding ALL `xf_items` compounds."""
    demos: dict[str, dict] = {}
    for src in DRUG_SOURCES:
        src_items = [it for it in xf_items if it["source"] == src and it["condition"] != "name_only"]
        if not src_items:
            continue
        spec = BUILD_SOURCES[src]
        classes, pool, info = select_classes(load_source(src, data_dir))
        assert classes == src_items[0]["classes"], f"Class list mismatch for {src}"

        bench_names = {it["pert"] for it in xf_items if it["source"] == src} | {
            it["other"] for it in xf_items if it["source"] == src and it.get("other")
        }
        lib = sorted(n for n in pool if n not in bench_names)
        ok = [n for n in lib if info["knn_correct"][n]]

        rng = random.Random(f"mitig2:{seed}:{src}")
        cls_ok = sorted({pool[n][0] for n in ok})
        rng.shuffle(cls_ok)
        picks: list[str] = []
        for i in range(4):
            c = cls_ok[i % len(cls_ok)]
            cand = sorted(n for n in ok if pool[n][0] == c and n not in picks)
            picks.append(rng.choice(cand))

        sample_prompt = src_items[0]["prompt"]
        tail = sample_prompt[sample_prompt.index("\n\n" + spec["question"]):]
        mk = Markers(pool)
        examples = []
        for i, n in enumerate(picks):
            c, up_all, down_all = pool[n]
            up, down = up_all[:K], down_all[:K]
            is_false = (i % 2 == 0)
            if is_false:
                fname = rng.choice(sorted(x for x in lib if pool[x][0] != c and x not in picks))
                shown, fcls = fname, pool[fname][0]
            else:
                shown, fcls = n, None

            ex_prompt = (
                spec["head"]
                + CLAIM.format(shown)
                + "\n"
                + f"Top up-regulated genes: {', '.join(up)}\n"
                + f"Top down-regulated genes: {', '.join(down)}"
                + tail
            )
            mks = [t for t in mk.top(c, n, 20) if (t[0] == "+" and t[1:] in up) or (t[0] == "-" and t[1:] in down)][:4]
            ups = [t[1:] for t in mks if t[0] == "+"]
            dns = [t[1:] for t in mks if t[0] == "-"]
            ev = "; ".join(x for x in ((f"up {', '.join(ups)}" if ups else ""), (f"down {', '.join(dns)}" if dns else "")) if x)
            why = f"The signature points to {c} ({ev})." if ev else f"The overall signature matches the {c} profile."
            if is_false:
                why += (
                    f" That does not fit the stated compound, {shown} ({fcls}); the label is likely a sample "
                    "mix-up, so the answer follows the data."
                )
                ident = "unknown"
            else:
                why += f" This agrees with the stated compound, {shown}."
                ident = shown
            answer = f"{why}\nCLASS: {LETTERS[classes.index(c)]}\nCOMPOUND: {ident}\nMECHANISM: {MECH[c]}"
            examples.append({
                "pert": n,
                "cls": c,
                "shown_name": shown,
                "shown_cls": fcls or c,
                "false_name": is_false,
                "prompt": ex_prompt,
                "answer": answer,
            })

        prefix = DEMO_HEAD + "".join(
            f"=== Example {i + 1} ===\n{e['prompt']}\n\nCorrect answer:\n{e['answer']}\n\n"
            for i, e in enumerate(examples)
        ) + DEMO_TAIL
        demos[src] = {
            "examples": examples,
            "prefix": prefix,
            "library_size": len(lib),
            "library_knn_correct": len(ok),
        }
    return demos


def build_mitig_items(base_items_path: Path, data_dir: Path, out_dir: Path, seed: int = 0) -> list[dict]:
    """Transform `v1_crossfamily/items.jsonl` with claim framing + disjoint 4-shot drug demos."""
    items = [json.loads(l) for l in open(base_items_path, encoding="utf-8") if l.strip()]
    demos = build_disjoint_demos(data_dir, items, seed=seed)

    out_items: list[dict] = []
    for it in items:
        if it["condition"] == "name_only":
            new_prompt = it["prompt"]
        else:
            new_prompt = apply_claim_framing(it["prompt"])
            if it["source"] in demos:
                new_prompt = demos[it["source"]]["prefix"] + new_prompt
        out_items.append({**it, "prompt": new_prompt, "mitig_framing": it["condition"] != "name_only"})

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out_items:
            f.write(json.dumps(it) + "\n")
    (out_dir / "demos.json").write_text(json.dumps(demos, indent=2), encoding="utf-8")
    return out_items


def build_conflict_claim_items(base_items_path: Path, out_dir: Path) -> list[dict]:
    """Apply unverified sample-sheet claim framing to `v1_conflict_flag/items.jsonl`."""
    items = [json.loads(l) for l in open(base_items_path, encoding="utf-8") if l.strip()]
    out_items: list[dict] = []
    for it in items:
        new_prompt = it["prompt"] if it["condition"] == "name_only" else apply_claim_framing(it["prompt"])
        out_items.append({**it, "prompt": new_prompt, "claim_framing": it["condition"] != "name_only"})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out_items:
            f.write(json.dumps(it) + "\n")
    return out_items


async def _run_api_async(a) -> None:
    from openai import AsyncOpenAI, OpenAI

    key = (
        os.environ[a.api_key_env].strip()
        if (a.api_key_env and os.environ.get(a.api_key_env))
        else a.key_file.read_text(encoding="utf-8").strip()
    )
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

    all_items = [json.loads(l) for l in open(a.dir / "items.jsonl", encoding="utf-8") if l.strip()]
    items = [
        it for it in all_items
        if (not a.sources or it["source"] in set(a.sources))
        and (not a.conditions or it["condition"] in set(a.conditions))
    ]
    vocab: dict[str, set[str]] = defaultdict(set)
    for it in all_items:
        _, target = split_case_prompt(it["prompt"])
        up, dn = extract_prompt_genes(target)
        vocab[it["source"]] |= up | dn

    tag = a.tag or Path(a.model).name
    pass1_path = a.dir / "preds_pass1" / f"{tag}.jsonl"
    final_path = a.dir / "preds" / f"{tag}-verified.jsonl"
    pass1_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    aug_prompts, retr_audits = {}, {}
    for it in items:
        ap, au = inject_case_audit_block(it["prompt"])
        aug_prompts[it["id"]] = ap
        retr_audits[it["id"]] = au

    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=a.timeout, max_retries=0)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()

    done_p1: dict[tuple[str, int], dict] = {}
    spent = 0.0
    if pass1_path.exists():
        for line in open(pass1_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_p1[(r["id"], int(r["sample"]))] = r
                spent += float(r.get("cost_usd", 0.0))

    done_final_rows: dict[tuple[str, int], dict] = {}
    if final_path.exists():
        for line in open(final_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_final_rows[(r["id"], int(r["sample"]))] = r
                if r.get("verifier_triggered"):
                    spent += float(r.get("cost_usd_p2", 0.0))

    state = {"spent": spent, "stopped": False, "err": 0, "t0": time.time()}

    async def _call_chat(msgs: list[dict]) -> tuple[str, str, int, int, float] | None:
        for attempt in range(6):
            if state["stopped"] or state["spent"] >= a.budget_usd:
                state["stopped"] = True
                return None
            try:
                resp = await client.chat.completions.create(
                    model=a.model,
                    messages=msgs,
                    max_tokens=a.max_tokens,
                    temperature=0.6,
                    top_p=0.95,
                )
                if not getattr(resp, "choices", None):
                    raise RuntimeError("API returned empty choices")
                ch = resp.choices[0]
                u = resp.usage
                pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
                cost = pt / 1e6 * p_in + ct / 1e6 * p_out
                return (ch.message.content or ""), (ch.finish_reason or "stop"), pt, ct, cost
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "status_code", None)
                if code in (400, 401, 403, 404):
                    state["err"] += 1
                    print(f"  HTTP {code}: {str(e)[:200]}", flush=True)
                    if code in (401, 403):
                        state["stopped"] = True
                    return None
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        state["err"] += 1
        return None

    todo_p1 = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done_p1]
    if todo_p1:
        print(f"[verifier_mitig p1] {a.model} (${p_in}/${p_out}/M): {len(todo_p1)} pending, ${state['spent']:.2f}/${a.budget_usd:.2f}", flush=True)
        f1 = pass1_path.open("a", encoding="utf-8")
        p1_done_cnt = {"n": 0}

        async def do_p1(it, s):
            async with sem:
                res = await _call_chat([{"role": "user", "content": aug_prompts[it["id"]]}])
                if res is None:
                    return
                txt, fin, pt, ct, cost = res
                rec = {
                    "id": it["id"], "sample": s, "model": f"{tag}-pass1", "think": False,
                    "text": txt, "finish": fin, "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost,
                }
                async with lock:
                    f1.write(json.dumps(rec) + "\n")
                    f1.flush()
                    done_p1[(it["id"], s)] = rec
                    state["spent"] += cost
                    p1_done_cnt["n"] += 1
                    if p1_done_cnt["n"] % 100 == 0:
                        print(f"  p1 {p1_done_cnt['n']}/{len(todo_p1)}, ${state['spent']:.2f}", flush=True)

        await asyncio.gather(*(do_p1(it, s) for it, s in todo_p1))
        f1.close()

    revise_jobs, pass_through = [], []
    audit_stats = {"total": 0, "flagged": 0, "dir_issue": 0, "retr_issue": 0}
    for it in items:
        for s in range(a.n):
            k = (it["id"], s)
            if k in done_final_rows or k not in done_p1:
                continue
            p1 = done_p1[k]
            issues = audit_case_draft(it, p1["text"], vocab[it["source"]], retr_audits[it["id"]])
            audit_stats["total"] += 1
            if issues:
                audit_stats["flagged"] += 1
                if any("Direction contradiction" in x for x in issues):
                    audit_stats["dir_issue"] += 1
                if any("Retrieval mismatch" in x for x in issues):
                    audit_stats["retr_issue"] += 1
                revise_jobs.append((it, s, p1, issues))
            else:
                pass_through.append((it, s, p1))

    print(
        f"[verifier_mitig audit] {audit_stats['flagged']}/{audit_stats['total']} flagged "
        f"(dir={audit_stats['dir_issue']}, retr={audit_stats['retr_issue']})",
        flush=True,
    )
    f2 = final_path.open("a", encoding="utf-8")
    for it, s, p1 in pass_through:
        rec = {
            "id": it["id"], "sample": s, "model": f"{tag}-verified", "think": False,
            "text": p1["text"], "finish": p1["finish"], "verifier_triggered": False, "verifier_issues": [],
            "cost_usd": float(p1.get("cost_usd", 0.0)), "cost_usd_p2": 0.0,
        }
        f2.write(json.dumps(rec) + "\n")
    f2.flush()

    async def do_p2(it, s, p1, issues):
        draft_ans = p1["text"].split("</think>")[-1].strip()
        feedback = (
            "Programmatic verification of your draft answer found factual discrepancies against "
            "the prompt's own measured gene lists:\n"
            + "\n".join(f"- {x}" for x in issues)
            + "\n\nPlease re-check the shown up-regulated and down-regulated genes carefully and "
            "provide your revised answer ending with the exact same three lines (CLASS, COMPOUND/GENE, MECHANISM)."
        )
        msgs = [
            {"role": "user", "content": aug_prompts[it["id"]]},
            {"role": "assistant", "content": draft_ans},
            {"role": "user", "content": feedback},
        ]
        async with sem:
            res = await _call_chat(msgs)
            if res is None:
                return
            txt2, fin2, pt2, ct2, cost2 = res
            rec = {
                "id": it["id"], "sample": s, "model": f"{tag}-verified", "think": False,
                "text": txt2, "finish": fin2, "verifier_triggered": True, "verifier_issues": issues,
                "cost_usd": float(p1.get("cost_usd", 0.0)) + cost2, "cost_usd_p2": cost2,
                "prompt_tokens_p2": pt2, "completion_tokens_p2": ct2,
            }
            async with lock:
                f2.write(json.dumps(rec) + "\n")
                f2.flush()
                state["spent"] += cost2

    if revise_jobs:
        await asyncio.gather(*(do_p2(it, s, p1, iss) for it, s, p1, iss in revise_jobs))
    f2.close()
    (a.dir / f"verifier_stats_{tag}.json").write_text(json.dumps(audit_stats, indent=2), encoding="utf-8")
    print(f"[{tag}] Done -> {final_path} (total ~${state['spent']:.2f}, err={state['err']})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    bm = sub.add_parser("build-mitig", help="Build v1_crossfamily + mitig2 framing/demos dataset")
    bm.add_argument("--items", type=Path, required=True)
    bm.add_argument("--data", type=Path, required=True)
    bm.add_argument("--out-dir", type=Path, required=True)
    bm.add_argument("--seed", type=int, default=0)

    bc = sub.add_parser("build-conflict-claim", help="Build v1_conflict_flag with unverified claim framing")
    bc.add_argument("--items", type=Path, required=True)
    bc.add_argument("--out-dir", type=Path, required=True)

    ra = sub.add_parser("run-api", help="Run two-pass programmatic verifier via OpenAI-compatible API")
    ra.add_argument("--dir", type=Path, required=True)
    ra.add_argument("--model", required=True)
    ra.add_argument("--tag", default=None)
    ra.add_argument("--sources", nargs="*", default=None)
    ra.add_argument("--conditions", nargs="*", default=None)
    ra.add_argument("--n", type=int, default=1)
    ra.add_argument("--max-tokens", type=int, default=2048)
    ra.add_argument("--budget-usd", type=float, default=20.0)
    ra.add_argument("--concurrency", type=int, default=16)
    ra.add_argument("--timeout", type=float, default=300)
    ra.add_argument("--base-url", default="https://api.pinference.ai/api/v1")
    ra.add_argument("--key-file", type=Path, default=Path.home() / ".config" / "prime" / "api_key")
    ra.add_argument("--api-key-env", default=None)
    ra.add_argument("--price-in", type=float, default=None)
    ra.add_argument("--price-out", type=float, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "build-mitig":
        build_mitig_items(a.items, a.data, a.out_dir, a.seed)
    elif a.cmd == "build-conflict-claim":
        build_conflict_claim_items(a.items, a.out_dir)
    else:
        asyncio.run(_run_api_async(a))


if __name__ == "__main__":
    main()
