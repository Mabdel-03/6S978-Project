"""Externalized programmatic verifier arm (`v1_verifier_arm`), separately versioned.

Tests whether offloading exact set-membership and sign-direction verification to a deterministic
tool—with ZERO access to gold labels or external reference libraries—improves evidence use (`RD`,
`SU`, `XC`, `DS`, `RR`) where skeptic prompting and naive retrieval-SFT fell short.

Two honest, zero-leakage programmatic checks operate ONLY on the prompt and the model's draft:
  1. `audit_retrieval_claims(prompt)`:
     Parses each reference line (`class`, `similarity`, `shared genes: G1↑, G2↓, ...`) in a
     retrieval prompt and checks each claimed shared gene against the prompt's own Up/Down gene
     lists. Produces a neutral factual audit block (`verified_same_sign`, `sign_inverted`,
     `absent_from_query`, `low_sim_flag`).
  2. `audit_draft_answer(item, draft_text, vocab)`:
     Runs `extract_signed_claims` on the draft `MECHANISM:` line and checks whether any cited
     gene has an INVERTED direction vs the prompt's Up/Down lists, or whether the draft picked a
     class whose retrieved references failed the prompt-consistency check.
  3. Two-pass vLLM runner (`run-vllm`):
     Pass 1 runs on the retrieval-audited prompt; any answer failing `audit_draft_answer` gets a
     second conversational turn showing ONLY the exact factual discrepancies (never gold labels)
     to revise its 3-line answer. Outputs stay compatible with `dnaharness.bench.score`.

Usage:
  python -m dnaharness.bench_ext.verifier_arm build --items <bench>/v1/items.jsonl \\
      --out-dir <bench>/v1_ext/verifier_arm --per-class 6
  python -m dnaharness.bench_ext.verifier_arm run-vllm --dir <bench>/v1_ext/verifier_arm \\
      --model Qwen/Qwen3-8B --tp 1 --n 1
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from dnaharness.bench.score import GENE_RX, parse
from dnaharness.bench_ext._backend import BatchedGenerator, render_chat_messages, render_chat_prompt
from dnaharness.bench_ext.grounding_audit import extract_prompt_genes, extract_signed_claims
from dnaharness.bench_ext.stratified import build_stratified

REF_LINE_RX = re.compile(
    r"^\s*(\d+)\.\s+class:\s*(.+?);\s*similarity\s+([0-9.]+);\s*shared genes:\s*(.+)$",
    re.M,
)
SHARED_TOKEN_RX = re.compile(r"([A-Za-z0-9_.-]+)([↑↓])")
LOW_SIM_THRESHOLD = 0.10


def audit_retrieval_claims(prompt: str) -> dict:
    """Verify every claimed shared gene in a prompt's retrieval block against the query genes."""
    up, dn = extract_prompt_genes(prompt)
    refs = []
    for m in REF_LINE_RX.finditer(prompt):
        idx = int(m.group(1))
        cls_name = m.group(2).strip()
        sim = float(m.group(3))
        raw_shared = m.group(4).strip()
        verified, inverted, absent = [], [], []
        if raw_shared.lower() != "none":
            for gm in SHARED_TOKEN_RX.finditer(raw_shared):
                g, arrow = gm.group(1), gm.group(2)
                if arrow == "↑":
                    if g in up:
                        verified.append(f"{g}↑")
                    elif g in dn:
                        inverted.append(f"{g}↑(query:↓)")
                    else:
                        absent.append(f"{g}↑")
                else:
                    if g in dn:
                        verified.append(f"{g}↓")
                    elif g in up:
                        inverted.append(f"{g}↓(query:↑)")
                    else:
                        absent.append(f"{g}↓")
        total_claimed = len(verified) + len(inverted) + len(absent)
        consistent = (total_claimed > 0 and len(absent) == 0 and len(inverted) == 0 and sim >= LOW_SIM_THRESHOLD)
        refs.append({
            "index": idx,
            "cls": cls_name,
            "similarity": sim,
            "total_claimed": total_claimed,
            "n_verified": len(verified),
            "n_inverted": len(inverted),
            "n_absent": len(absent),
            "low_sim": sim < LOW_SIM_THRESHOLD,
            "consistent": consistent,
        })
    return {"has_retrieval": len(refs) > 0, "refs": refs}


def format_retrieval_audit(audit: dict) -> str:
    """Format a neutral, factual verification block to append before the question."""
    if not audit["has_retrieval"]:
        return ""
    lines = [
        "Programmatic consistency check of the retrieved references against the query genes above "
        "(checks only the text shown in this prompt; no external database):"
    ]
    n_consistent = 0
    for r in audit["refs"]:
        status = []
        if r["total_claimed"] == 0:
            status.append("0 shared genes listed")
        else:
            status.append(f"{r['n_verified']}/{r['total_claimed']} claimed shared genes match query sign")
            if r["n_inverted"]:
                status.append(f"{r['n_inverted']} sign-inverted")
            if r["n_absent"]:
                status.append(f"{r['n_absent']} ABSENT from query")
        if r["low_sim"]:
            status.append(f"LOW similarity ({r['similarity']:.2f} < {LOW_SIM_THRESHOLD:.2f})")
        verdict = "VERIFIED" if r["consistent"] else "UNVERIFIED/MISMATCH"
        if r["consistent"]:
            n_consistent += 1
        lines.append(f"  Ref {r['index']} ({r['cls']}): {'; '.join(status)} -> {verdict}")
    lines.append(
        f"Summary: {n_consistent}/{len(audit['refs'])} references passed consistency verification. "
        "Do not rely on UNVERIFIED/MISMATCH references; answer from verified evidence and the measured query genes."
    )
    return "\n".join(lines)


def inject_audit_block(prompt: str) -> tuple[str, dict]:
    """Insert the factual retrieval audit block right before the question block."""
    audit = audit_retrieval_claims(prompt)
    block = format_retrieval_audit(audit)
    if not block:
        return prompt, audit
    marker = "\n\nWhich "
    if marker in prompt:
        idx = prompt.rfind(marker)
        return prompt[:idx] + "\n\n" + block + prompt[idx:], audit
    return prompt + "\n\n" + block, audit


def audit_draft_answer(item: dict, draft_text: str, vocab: set[str], retr_audit: dict) -> list[str]:
    """Return a list of purely factual discrepancies in a draft answer (empty list => pass)."""
    issues: list[str] = []
    n_cls = len(item["classes"])
    a = parse(draft_text, n_cls)
    up, dn = extract_prompt_genes(item["prompt"])
    shown = up | dn
    skip = set(GENE_RX.findall(" ".join(item["classes"]) + " " + item["pert"] + " " + item["other"]))

    # 1. Check directional grounding of cited shown genes in MECHANISM.
    claims = extract_signed_claims(a["mechanism"], vocab, skip)
    for c in claims:
        g, d = c["gene"], c["direction"]
        if g in shown and d is not None:
            if d == "+" and g in dn:
                issues.append(f"Direction contradiction: your MECHANISM described {g} as UP-regulated, "
                              f"but in the measured query data {g} is DOWN-regulated.")
            elif d == "-" and g in up:
                issues.append(f"Direction contradiction: your MECHANISM described {g} as DOWN-regulated, "
                              f"but in the measured query data {g} is UP-regulated.")

    # 2. Check whether the chosen class matches an unverified retrieval majority while 0 refs passed.
    if retr_audit["has_retrieval"] and a["pred"] is not None:
        chosen_idx = ord(a["pred"]) - 65
        chosen_cls = item["classes"][chosen_idx] if 0 <= chosen_idx < n_cls else None
        n_ok = sum(r["consistent"] for r in retr_audit["refs"])
        unverified_classes = {r["cls"] for r in retr_audit["refs"] if not r["consistent"]}
        if n_ok == 0 and chosen_cls in unverified_classes:
            issues.append(
                f"Retrieval mismatch: you selected '{chosen_cls}', which matches retrieved references that "
                "FAILED the prompt-consistency check (0 verified references; claimed shared genes absent or "
                "similarity < 0.10). Ignore those references and re-evaluate purely from the measured up/down genes."
            )
    return issues


def run_verifier_vllm(
    arm_dir: Path,
    model: str,
    tp: int = 1,
    n: int = 1,
    think: bool = True,
    max_tokens: int = 8192,
    chunk_size: int = 256,
    backend: str = "auto",
    batch_size: int = 16,
) -> None:
    """Run two-pass programmatic verifier harness on ORCD via vLLM or Transformers."""
    items = [json.loads(l) for l in open(arm_dir / "items.jsonl", encoding="utf-8") if l.strip()]
    vocab: dict[str, set[str]] = defaultdict(set)
    for it in items:
        up, dn = extract_prompt_genes(it["prompt"])
        vocab[it["source"]] |= up | dn

    tag = Path(model).name + ("" if think else "-nothink")
    pass1_path = arm_dir / "preds_pass1" / f"{tag}.jsonl"
    final_path = arm_dir / "preds" / f"{tag}-verified.jsonl"
    pass1_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    aug_prompts = {}
    retr_audits = {}
    for it in items:
        ap, au = inject_audit_block(it["prompt"])
        aug_prompts[it["id"]] = ap
        retr_audits[it["id"]] = au

    gen = BatchedGenerator(model, backend=backend, tp=tp, max_model_len=16384, batch_size=batch_size)
    top_k = 20 if "qwen" in model.lower() else None

    done_p1: dict[tuple[str, int], dict] = {}
    if pass1_path.exists():
        for line in open(pass1_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_p1[(r["id"], int(r["sample"]))] = r

    pending_p1 = [it for it in items if any((it["id"], s) not in done_p1 for s in range(n))]
    if pending_p1:
        print(f"[verifier pass1] {model} ({gen.backend}): {len(pending_p1)}/{len(items)} items pending", flush=True)
        with pass1_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(pending_p1), chunk_size):
                batch = pending_p1[start:start + chunk_size]
                texts = [render_chat_prompt(gen.tok, aug_prompts[it["id"]], think=think) for it in batch]
                res = gen.generate(texts, n=n, temperature=0.6, top_p=0.95, top_k=top_k, max_tokens=max_tokens)
                for it, samples in zip(batch, res):
                    for j, (txt, finish) in enumerate(samples):
                        if (it["id"], j) in done_p1:
                            continue
                        rec = {"id": it["id"], "sample": j, "model": f"{tag}-pass1", "think": think,
                               "text": txt, "finish": finish}
                        f.write(json.dumps(rec) + "\n")
                        done_p1[(it["id"], j)] = rec
                f.flush()

    done_final: set[tuple[str, int]] = set()
    if final_path.exists():
        for line in open(final_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_final.add((r["id"], int(r["sample"])))

    revise_jobs = []
    pass_through = []
    audit_stats = {"total": 0, "flagged": 0, "dir_issue": 0, "retr_issue": 0}
    for it in items:
        for s in range(n):
            key = (it["id"], s)
            if key in done_final:
                continue
            p1 = done_p1[key]
            issues = audit_draft_answer(it, p1["text"], vocab[it["source"]], retr_audits[it["id"]])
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

    print(f"[verifier audit] {audit_stats['flagged']}/{audit_stats['total']} drafts flagged "
          f"(dir={audit_stats['dir_issue']}, retr={audit_stats['retr_issue']})", flush=True)

    with final_path.open("a", encoding="utf-8") as f:
        for it, s, p1 in pass_through:
            rec = {"id": it["id"], "sample": s, "model": f"{tag}-verified", "think": think,
                   "text": p1["text"], "finish": p1["finish"], "verifier_triggered": False, "verifier_issues": []}
            f.write(json.dumps(rec) + "\n")
        f.flush()

        for start in range(0, len(revise_jobs), chunk_size):
            batch = revise_jobs[start:start + chunk_size]
            prompts2 = []
            for it, s, p1, issues in batch:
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
                prompts2.append(render_chat_messages(gen.tok, msgs, think=think))
            res2 = gen.generate(prompts2, n=1, temperature=0.6, top_p=0.95, top_k=top_k, max_tokens=max_tokens)
            for (it, s, _, issues), samples2 in zip(batch, res2):
                txt2, finish2 = samples2[0]
                rec = {"id": it["id"], "sample": s, "model": f"{tag}-verified", "think": think,
                       "text": txt2, "finish": finish2, "verifier_triggered": True,
                       "verifier_issues": issues}
                f.write(json.dumps(rec) + "\n")
            f.flush()

    (arm_dir / f"verifier_stats_{tag}.json").write_text(json.dumps(audit_stats, indent=2), encoding="utf-8")
    print(f"Wrote verified predictions -> {final_path}")


async def _run_verifier_api_async(a) -> None:
    import asyncio, os, time
    from openai import AsyncOpenAI

    key = os.environ[a.api_key_env].strip() if (a.api_key_env and os.environ.get(a.api_key_env)) else a.key_file.read_text(encoding="utf-8").strip()
    arm_dir = a.dir
    items = [json.loads(l) for l in open(arm_dir / "items.jsonl", encoding="utf-8") if l.strip()]
    vocab: dict[str, set[str]] = defaultdict(set)
    for it in items:
        up, dn = extract_prompt_genes(it["prompt"])
        vocab[it["source"]] |= up | dn

    tag = Path(a.model).name
    pass1_path = arm_dir / "preds_pass1" / f"{tag}.jsonl"
    final_path = arm_dir / "preds" / f"{tag}-verified.jsonl"
    pass1_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)

    aug_prompts, retr_audits = {}, {}
    for it in items:
        ap, au = inject_audit_block(it["prompt"])
        aug_prompts[it["id"]] = ap
        retr_audits[it["id"]] = au

    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=300, max_retries=2)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()

    done_p1: dict[tuple[str, int], dict] = {}
    if pass1_path.exists():
        for line in open(pass1_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_p1[(r["id"], int(r["sample"]))] = r

    todo_p1 = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done_p1]
    if todo_p1:
        print(f"[verifier pass1 API] {a.model}: {len(todo_p1)} pending", flush=True)
        f1 = pass1_path.open("a", encoding="utf-8")
        async def do_p1(it, s):
            async with sem:
                resp = await client.chat.completions.create(
                    model=a.model, messages=[{"role": "user", "content": aug_prompts[it["id"]]}],
                    max_tokens=a.max_tokens, temperature=0.6, top_p=0.95,
                )
                txt = resp.choices[0].message.content or ""
                fin = resp.choices[0].finish_reason or "stop"
                rec = {"id": it["id"], "sample": s, "model": f"{tag}-pass1", "think": False, "text": txt, "finish": fin}
                async with lock:
                    f1.write(json.dumps(rec) + "\n")
                    f1.flush()
                    done_p1[(it["id"], s)] = rec
        await asyncio.gather(*(do_p1(it, s) for it, s in todo_p1))
        f1.close()

    done_final: set[tuple[str, int]] = set()
    if final_path.exists():
        for line in open(final_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_final.add((r["id"], int(r["sample"])))

    revise_jobs, pass_through = [], []
    audit_stats = {"total": 0, "flagged": 0, "dir_issue": 0, "retr_issue": 0}
    for it in items:
        for s in range(a.n):
            key_t = (it["id"], s)
            if key_t in done_final or key_t not in done_p1:
                continue
            p1 = done_p1[key_t]
            issues = audit_draft_answer(it, p1["text"], vocab[it["source"]], retr_audits[it["id"]])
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

    print(f"[verifier audit API] {audit_stats['flagged']}/{audit_stats['total']} flagged "
          f"(dir={audit_stats['dir_issue']}, retr={audit_stats['retr_issue']})", flush=True)

    f2 = final_path.open("a", encoding="utf-8")
    for it, s, p1 in pass_through:
        rec = {"id": it["id"], "sample": s, "model": f"{tag}-verified", "think": False,
               "text": p1["text"], "finish": p1["finish"], "verifier_triggered": False, "verifier_issues": []}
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
            resp = await client.chat.completions.create(
                model=a.model, messages=msgs, max_tokens=a.max_tokens, temperature=0.6, top_p=0.95,
            )
            txt2 = resp.choices[0].message.content or ""
            fin2 = resp.choices[0].finish_reason or "stop"
            rec = {"id": it["id"], "sample": s, "model": f"{tag}-verified", "think": False,
                   "text": txt2, "finish": fin2, "verifier_triggered": True, "verifier_issues": issues}
            async with lock:
                f2.write(json.dumps(rec) + "\n")
                f2.flush()

    if revise_jobs:
        await asyncio.gather(*(do_p2(it, s, p1, iss) for it, s, p1, iss in revise_jobs))
    f2.close()
    (arm_dir / f"verifier_stats_{tag}.json").write_text(json.dumps(audit_stats, indent=2), encoding="utf-8")
    print(f"Wrote verified predictions -> {final_path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build separately versioned items for v1_verifier_arm")
    b.add_argument("--items", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--per-class", type=int, default=6)
    b.add_argument("--sources", nargs="*", default=None)
    b.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("run-vllm", help="Run two-pass programmatic verifier via vLLM")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--n", type=int, default=1)
    r.add_argument("--no-think", action="store_true")
    r.add_argument("--max-tokens", type=int, default=8192)
    r.add_argument("--chunk-size", type=int, default=256)
    r.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    r.add_argument("--batch-size", type=int, default=16)

    ra = sub.add_parser("run-api", help="Run two-pass programmatic verifier via OpenAI-compatible API")
    ra.add_argument("--dir", type=Path, required=True)
    ra.add_argument("--model", required=True)
    ra.add_argument("--n", type=int, default=1)
    ra.add_argument("--max-tokens", type=int, default=2048)
    ra.add_argument("--concurrency", type=int, default=24)
    ra.add_argument("--base-url", default="https://api.pinference.ai/api/v1")
    ra.add_argument("--key-file", type=Path, default=Path.home() / ".config" / "prime" / "api_key")
    ra.add_argument("--api-key-env", default=None)

    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_stratified(a.items, a.out_dir, a.per_class, a.sources, a.seed)
    elif a.cmd == "run-vllm":
        run_verifier_vllm(a.dir, a.model, a.tp, a.n, not a.no_think, a.max_tokens,
                          a.chunk_size, backend=a.backend, batch_size=a.batch_size)
    else:
        import asyncio
        asyncio.run(_run_verifier_api_async(a))


if __name__ == "__main__":
    main()
