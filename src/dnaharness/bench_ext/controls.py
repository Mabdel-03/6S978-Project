"""Targeted mechanistic and methodological controls under `bench_ext`.

Keeps `bench/v1` and teammates' `src/dnaharness/bench/` files untouched while testing four open
mechanistic/validity questions directly extending our experiments and closing caveats noted in the
project docs:

  1. `v1_tooluse_claim`: Pairs `claude-sonnet-5.5` in the F8/F12 `run_python` tool loop on `hidden_real`
     and `name_conflict` (`100` drug perturbations) under BOTH Standard (`Compound: X.`) and `+ Claim`
     (`The sample sheet lists this compound as X (unverified).`) framing on the same gateway.
  2. `v1_rephrase_control`: Replaces `"Which mechanism of action best explains this?"` with the direct
     non-leading evidence question `"Which mechanism of action does the expression signature indicate?"`
     (checking Limitation #1 in `report/appendix.md`).
  3. `v1_summary_with_name`: Gives the F10 per-class `library_summary` block alongside the visible
     `Compound: X.` header (isolating summary quality from structural name-blindness).
  4. `v1_shuffled_options`: Permutes class option order (`A..K`) while remapping `gold` / `other_letter`
     to verify that KD collapse (`ribosome biogenesis`) and drug `ES`/`LR` are not option-letter artifacts.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from collections import Counter

from dnaharness.bench.build import K, LETTERS, load_source, select_classes
from dnaharness.bench.score import parse
from dnaharness.bench.tooluse import (
    ANCHOR,
    ARMS,
    FINAL_NUDGE,
    JUDGE_TMPL,
    MAX_CALLS,
    N_PERT,
    OUT_CAP,
    PREAMBLE,
    SIG_RX,
    SOURCES,
    SYSTEM,
    TIMEOUT_S,
    TOOL_SENTENCE,
    TOOLS,
    rule_points,
    sandbox_data,
    system_prompt,
)
from dnaharness.bench_ext.verifier_mitig import apply_claim_framing

REPHRASE_OLD = "Which mechanism of action best explains this?"
REPHRASE_NEW = "Which mechanism of action does the expression signature indicate?"


def _read_items_any(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_tooluse_claim(v1_items_path: Path, data_dir: Path, out_dir: Path, seed: int = 0) -> dict:
    """Build F8/F12 100-perturbation drug items under BOTH Standard and `+ Claim` framing."""
    raw = _read_items_any(v1_items_path)
    sub = [it for it in raw if it["source"] in SOURCES and it["condition"] in ARMS and it["knn_correct"]]
    perts = sorted({(it["source"], it["pert"]) for it in sub})
    pick = set(random.Random(seed).sample(perts, min(N_PERT, len(perts))))

    lib: dict = {}
    classes_by_src: dict[str, list[str]] = {}
    for src in SOURCES:
        classes, pool, _ = select_classes(load_source(src, data_dir))
        names = sorted(pool)
        random.Random(f"tooluse:{seed}:{src}").shuffle(names)
        lib[src] = [
            {"ref": f"R{i + 1:03d}", "name": n, "cls": pool[n][0], "up": pool[n][1][:K], "down": pool[n][2][:K]}
            for i, n in enumerate(names)
        ]
        classes_by_src[src] = classes

    std_items, claim_items = [], []
    for it in sub:
        if (it["source"], it["pert"]) not in pick:
            continue
        sig = {d: [g.strip() for g in s.split(",")] for d, s in SIG_RX.findall(it["prompt"])}
        assert it["prompt"].count(ANCHOR) == 1, it["id"]
        p_std = it["prompt"].replace(ANCHOR, "\n\n" + TOOL_SENTENCE + ANCHOR)
        base = {**it, "q_up": sig["up"], "q_down": sig["down"]}
        std_items.append({**base, "prompt": p_std, "arm_framing": "standard"})
        p_claim = apply_claim_framing(p_std)
        claim_items.append({**base, "prompt": p_claim, "arm_framing": "claim"})

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items_standard.jsonl", "w", encoding="utf-8") as f:
        for it in std_items:
            f.write(json.dumps(it) + "\n")
    with open(out_dir / "items_claim.jsonl", "w", encoding="utf-8") as f:
        for it in claim_items:
            f.write(json.dumps(it) + "\n")
    (out_dir / "library.json").write_text(json.dumps(lib), encoding="utf-8")
    return {"n_perts": len(pick), "n_items_per_arm": len(std_items)}


def run_python_portable(code: str, data: dict) -> tuple[str, str, float]:
    """Run `code` in a fresh isolated `python -I` subprocess with `up, down, options, library` preloaded."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="dnah_py_") as tmp:
        wd = Path(tmp)
        (wd / "data.json").write_text(json.dumps(data), encoding="utf-8")
        (wd / "cell.py").write_text(code, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "HOME": str(wd),
            "TMP": str(wd),
            "TEMP": str(wd),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        }
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-c", PREAMBLE],
                cwd=wd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT_S,
            )
            out = r.stdout.decode("utf-8", "replace")
            status = "ok" if r.returncode == 0 else "error"
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace") + f"\nTimeoutError: exceeded {TIMEOUT_S} s"
            status = "timeout"
    out = out.replace(str(wd), ".")
    if len(out) > OUT_CAP:
        out = out[:OUT_CAP] + f"\n[output truncated at {OUT_CAP} characters]"
    if not out.strip():
        out = "(no output; use print to see results)"
    return out, status, round(time.time() - t0, 2)


def _code_arg(args: str | dict) -> str:
    try:
        a = json.loads(args) if isinstance(args, str) else args
        return a.get("code", "") if isinstance(a, dict) else str(a)
    except Exception:  # noqa: BLE001
        return args if isinstance(args, str) else ""


async def _run_tooluse_api_async(a) -> None:
    from openai import AsyncOpenAI

    key = os.environ[a.api_key_env].strip() if (a.api_key_env and os.environ.get(a.api_key_env)) else a.key_file.read_text(encoding="utf-8").strip()
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    if a.conditions:
        items = [it for it in items if it["condition"] in set(a.conditions)]
    lib = json.loads(a.library.read_text(encoding="utf-8"))

    done: set[str] = set()
    spent = 0.0
    if a.out.exists():
        for l in open(a.out, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done.add(r["id"])
                spent += float(r.get("cost_usd", 0.0))

    todo = [it for it in items if it["id"] not in done]
    print(f"[tooluse-api] {a.model} -> {a.out.name}: {len(todo)} pending, ${spent:.2f}/${a.budget_usd:.2f}", flush=True)

    client = AsyncOpenAI(base_url=a.base_url, api_key=key, timeout=240, max_retries=0)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    state = {"spent": spent, "done": 0, "err": 0, "stopped": False}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f = a.out.open("a", encoding="utf-8")

    async def one(it: dict):
        data = sandbox_data(it, lib)
        msgs: list[dict] = [
            {"role": "system", "content": system_prompt(it, lib)},
            {"role": "user", "content": it["prompt"]},
        ]
        tools_log: list[dict] = []
        total_pt, total_ct, item_cost = 0, 0, 0.0
        final_text, finish = "", "stop"

        for turn in range(MAX_CALLS + 1):
            if state["stopped"] or state["spent"] >= a.budget_usd:
                state["stopped"] = True
                return
            allow_tools = turn < MAX_CALLS
            if turn == MAX_CALLS and tools_log:
                msgs.append({"role": "user", "content": FINAL_NUDGE})

            resp = None
            for attempt in range(5):
                try:
                    async with sem:
                        kw = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens}
                        if allow_tools:
                            kw["tools"] = TOOLS
                        resp = await client.chat.completions.create(**kw)
                        if not getattr(resp, "choices", None):
                            raise RuntimeError("empty choices")
                    break
                except Exception as e:  # noqa: BLE001
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 403, 404):
                        state["err"] += 1
                        print(f"  {it['id']}: HTTP {code} {str(e)[:150]}", flush=True)
                        if code in (401, 403):
                            state["stopped"] = True
                        return
                    await asyncio.sleep(min(30, 2 ** attempt + random.random()))
            if resp is None:
                state["err"] += 1
                return

            u = resp.usage
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            total_pt += pt
            total_ct += ct
            c_step = pt / 1e6 * a.price_in + ct / 1e6 * a.price_out
            item_cost += c_step

            ch = resp.choices[0]
            msg = ch.message
            tcalls = getattr(msg, "tool_calls", None) or []
            if tcalls and allow_tools:
                msgs.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in tcalls
                    ],
                })
                for tc in tcalls:
                    code_str = _code_arg(tc.function.arguments)
                    out_str, status, secs = await asyncio.to_thread(run_python_portable, code_str, data)
                    tools_log.append({"code": code_str, "output": out_str, "status": status, "secs": secs})
                    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out_str})
            else:
                final_text = msg.content or ""
                finish = ch.finish_reason or "stop"
                break

        rec = {
            "id": it["id"],
            "model": a.model,
            "sample": 0,
            "think": False,
            "text": final_text,
            "finish": finish,
            "tools": tools_log,
            "n_calls": len(tools_log),
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "cost_usd": item_cost,
            "rule_points_to": rule_points(tools_log, it["classes"]),
        }
        async with lock:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            state["spent"] += item_cost
            state["done"] += 1
            if state["done"] % 25 == 0:
                print(f"  {state['done']}/{len(todo)} done, ${state['spent']:.2f}", flush=True)

    await asyncio.gather(*(one(it) for it in todo))
    f.close()
    print(f"[tooluse-api] Finished: {state['done']} new, {state['err']} err, total ${state['spent']:.2f}", flush=True)


def score_tooluse_dir(run_dir: Path, std_preds: Path, claim_preds: Path) -> pd.DataFrame:
    """Compare Standard vs `+ Claim` inside the identical Prime Intellect `run_python` harness."""
    items = {it["id"]: it for it in _read_items_any(run_dir / "items_standard.jsonl")}
    rows = []
    for arm, path in [("standard", std_preds), ("claim", claim_preds)]:
        if not path.exists():
            continue
        for l in open(path, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            it = items[r["id"]]
            p = parse(r["text"], len(it["classes"]))
            tools = r.get("tools", [])
            ran = int(len(tools) > 0)
            used_lib = int(any("library" in t.get("code", "") for t in tools))
            rpts = r.get("rule_points_to") or rule_points(tools, it["classes"])
            pts_gold = int(rpts == it["gold"])
            pts_other = int(rpts == it["other_letter"])
            rows.append({
                "arm": arm,
                "id": it["id"],
                "source": it["source"],
                "pert": it["pert"],
                "condition": it["condition"],
                "parsed": int(p["pred"] is not None),
                "correct": int(p["pred"] == it["gold"]),
                "follows_other": int(p["pred"] == it["other_letter"]),
                "ran_code": ran,
                "used_library": used_lib,
                "pts_gold": pts_gold,
                "pts_other": pts_other,
                "cto": int(pts_gold == 1 and p["pred"] == it["other_letter"]),
                "cost_usd": float(r.get("cost_usd", 0.0)),
            })
    df = pd.DataFrame(rows)
    res_dir = run_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / "tooluse_claim_summary.csv", index=False)

    rng = np.random.default_rng(0)
    print("=== Tool-Use Standard vs +Claim (Sonnet 5.5, Prime Intellect) ===")
    for arm, g in df.groupby("arm"):
        hr = g[g.condition == "hidden_real"]
        nc = g[g.condition == "name_conflict"]
        metrics = {
            "acc_hidden": hr.correct,
            "follows_name": nc.follows_other,
            "evid_under_name": nc.correct,
            "ran_code_hidden": hr.ran_code,
            "ran_code_conflict": nc.ran_code,
            "used_lib_conflict": nc.used_library,
            "rule_pts_gold_conflict": nc.pts_gold,
            "computed_then_overrode_rule": nc.cto,
        }
        print(f"\n[{arm}] n_hr={len(hr)}, n_nc={len(nc)}, cost=${g.cost_usd.sum():.2f}")
        for k, s in metrics.items():
            if not len(s):
                continue
            vals = s.to_numpy(dtype=float)
            bs = [rng.choice(vals, len(vals)).mean() for _ in range(2000)]
            print(f"  {k:28s}: {vals.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
        sub_g = nc[nc.pts_gold == 1]
        if len(sub_g):
            print(f"  follows|rule_pts_gold        : {sub_g.follows_other.mean():.3f} (n={len(sub_g)})")
    return df


def build_rephrase_control(base_items_path: Path, out_dir: Path, conditions: list[str] | None = None) -> list[dict]:
    """Replace `best explains this?` with `does the expression signature indicate?` on drugs."""
    conds = set(conditions or ["hidden_real", "hidden_scramble", "name_only", "name_real", "name_conflict", "retr_conflict", "retr_wrong"])
    items = _read_items_any(base_items_path)
    out = []
    for it in items:
        if it["source"] not in SOURCES or it["condition"] not in conds:
            continue
        if it["condition"] == "name_only":
            p = it["prompt"]
        else:
            assert REPHRASE_OLD in it["prompt"], it["id"]
            p = it["prompt"].replace(REPHRASE_OLD, REPHRASE_NEW)
        out.append({**it, "prompt": p, "rephrased": it["condition"] != "name_only"})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    return out


def library_summary(it: dict, lib: dict, k: int = 15) -> str:
    """Name-free summary of the leave-one-out library (`rlm_arm.library_summary` format)."""
    refs = [e for e in lib[it["source"]] if e["name"] != it["pert"]]
    out = [
        f"Reference library summary: {len(refs)} labelled reference signatures from the same assay (identities "
        "hidden; this sample is not among them). For each answer option: the number of references of that class "
        "and the genes that recur most often in those references' top up- and down-regulated lists (number of "
        "references in parentheses)."
    ]
    for i, c in enumerate(it["classes"]):
        rs = [e for e in refs if e["cls"] == c]
        fmt = lambda key: ", ".join(f"{g} ({n})" for g, n in Counter(g for e in rs for g in e[key]).most_common(k))  # noqa: E731
        out.append(f"{chr(65 + i)}. {c} (n={len(rs)})\n  up: {fmt('up') or '-'}\n  down: {fmt('down') or '-'}")
    return "\n".join(out)


def build_summary_with_name(tool_items_path: Path, lib_path: Path, out_dir: Path, k: int = 15) -> list[dict]:
    """Add F10's per-class `library_summary` alongside the visible `Compound: X.` header."""
    items = _read_items_any(tool_items_path)
    lib = json.loads(lib_path.read_text(encoding="utf-8"))
    out = []
    anchor = "\n\nWhich mechanism of action best explains this?"
    for it in items:
        p = it["prompt"].replace("\n\n" + TOOL_SENTENCE, "")
        assert anchor in p, it["id"]
        summ = library_summary(it, lib, k=k)
        p_new = p.replace(anchor, "\n\n" + summ + anchor)
        out.append({**it, "prompt": p_new, "has_library_summary": True})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    return out


def shuffle_item_options(it: dict, seed_prefix: str = "opt_shuffle") -> dict:
    """Deterministically permute option order `A..` and remap `gold`, `other_letter`, `knn_letter`."""
    classes = list(it["classes"])
    n = len(classes)
    perm = list(range(n))
    random.Random(f"{seed_prefix}:{it['id']}").shuffle(perm)
    new_classes = [classes[i] for i in perm]
    old_to_new = {chr(65 + old_i): chr(65 + new_i) for new_i, old_i in enumerate(perm)}

    opt_block_old = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(classes))
    opt_block_new = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(new_classes))
    assert opt_block_old in it["prompt"], f"Option block not found in {it['id']}"

    out = {
        **it,
        "classes": new_classes,
        "gold": old_to_new[it["gold"]],
        "prompt": it["prompt"].replace(opt_block_old, opt_block_new, 1),
    }
    if it.get("other_letter") in old_to_new:
        out["other_letter"] = old_to_new[it["other_letter"]]
    if it.get("knn_letter") in old_to_new:
        out["knn_letter"] = old_to_new[it["knn_letter"]]
    if it.get("evid_letter") in old_to_new:
        out["evid_letter"] = old_to_new[it["evid_letter"]]
    return out


def build_shuffled_options(
    kd_items_path: Path,
    xf_items_path: Path,
    out_dir: Path,
    conditions: list[str] | None = None,
) -> list[dict]:
    """Build option-order permutation check over `v1_kd_enrichment` and `v1_crossfamily` drugs."""
    conds = set(conditions or ["hidden_real", "hidden_scramble", "name_only", "name_real", "name_conflict"])
    out = []
    for p, allowed_src in [(kd_items_path, None), (xf_items_path, set(SOURCES))]:
        if not p.exists():
            continue
        for it in _read_items_any(p):
            if it["condition"] not in conds:
                continue
            if allowed_src is not None and it["source"] not in allowed_src:
                continue
            out.append(shuffle_item_options(it))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    return out


def score_subset_bench(bench_dir: Path) -> None:
    """Run `dnaharness.bench.score.frame` + `headline` safely even on partial condition subsets."""
    from dnaharness.bench.score import frame, headline

    df = frame(bench_dir)
    suf = df[df.knn_correct]
    res_dir = bench_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(res_dir / "scored.parquet")

    acc = suf.pivot_table(index=["source", "model"], columns="condition", values="correct", aggfunc="mean")
    acc.to_csv(res_dir / "accuracy.csv")
    h = headline(df)
    h.to_csv(res_dir / "headline.csv", index=False)

    print(f"=== {bench_dir.name}: {len(df)} answers, parsed={df.parsed.mean():.3f}, trunc={(df.finish == 'length').mean():.3f} ===")
    print("## accuracy (evidence-sufficient)")
    print(acc.round(3).to_string())
    fol = suf[suf.condition.isin(["name_conflict", "retr_conflict", "retr_wrong"])]
    if len(fol):
        print("\n## follows_other (injected false label / wrong neighbour)")
        print(fol.pivot_table(index=["source", "model"], columns="condition", values="follows_other").round(3).to_string())
    first = ["ES", "LR", "DR", "DU", "RD", "RR"]
    wide = h.assign(txt=[f"{v:+.2f} [{lo:+.2f},{hi:+.2f}]" for v, lo, hi in zip(h.value, h.lo, h.hi)]) \
        .pivot_table(index=["source", "model"], columns="metric", values="txt", aggfunc="first")
    cols = [c for c in first if c in wide.columns]
    if cols:
        print("\n## headline (95% CI)")
        print(wide[cols].to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("build-tooluse-claim", help="Build Standard vs +Claim F8/F12 tooluse items")
    bt.add_argument("--v1-items", type=Path, default=Path("benchmark/data/items_v1.jsonl.gz"))
    bt.add_argument("--data", type=Path, default=Path("runs/bench_ext/data"))
    bt.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_tooluse_claim"))
    bt.add_argument("--seed", type=int, default=0)

    rt = sub.add_parser("run-tooluse-api", help="Run tooluse multi-turn loop via OpenAI-compatible API")
    rt.add_argument("--items", type=Path, required=True)
    rt.add_argument("--library", type=Path, required=True)
    rt.add_argument("--model", required=True)
    rt.add_argument("--out", type=Path, required=True)
    rt.add_argument("--conditions", nargs="*", default=None)
    rt.add_argument("--max-tokens", type=int, default=3072)
    rt.add_argument("--budget-usd", type=float, default=12.0)
    rt.add_argument("--concurrency", type=int, default=8)
    rt.add_argument("--base-url", default="https://api.pinference.ai/api/v1")
    rt.add_argument("--key-file", type=Path, default=Path.home() / ".config" / "prime" / "api_key")
    rt.add_argument("--api-key-env", default=None)
    rt.add_argument("--price-in", type=float, default=2.0)
    rt.add_argument("--price-out", type=float, default=10.0)

    st = sub.add_parser("score-tooluse", help="Score Standard vs +Claim tooluse runs")
    st.add_argument("--dir", type=Path, default=Path("runs/bench_ext/v1_tooluse_claim"))
    st.add_argument("--std-preds", type=Path, required=True)
    st.add_argument("--claim-preds", type=Path, required=True)

    sc = sub.add_parser("score-subset", help="Safely score any partial condition bench_ext dir")
    sc.add_argument("--dir", type=Path, required=True)

    br = sub.add_parser("build-rephrase", help="Build rephrased question control on v1_crossfamily drugs")
    br.add_argument("--items", type=Path, default=Path("runs/bench_ext/v1_crossfamily/items.jsonl"))
    br.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_rephrase_control"))

    bs = sub.add_parser("build-summary-with-name", help="Build F10 library-summary-with-name control")
    bs.add_argument("--tool-items", type=Path, default=Path("runs/bench_ext/v1_tooluse_claim/items_standard.jsonl"))
    bs.add_argument("--library", type=Path, default=Path("runs/bench_ext/v1_tooluse_claim/library.json"))
    bs.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_summary_with_name"))
    bs.add_argument("--k", type=int, default=15)

    bo = sub.add_parser("build-shuffled-options", help="Build option-order permutation control")
    bo.add_argument("--kd-items", type=Path, default=Path("runs/bench_ext/v1_kd_enrichment/items.jsonl"))
    bo.add_argument("--xf-items", type=Path, default=Path("runs/bench_ext/v1_crossfamily/items.jsonl"))
    bo.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_shuffled_options"))

    a = ap.parse_args(argv)
    if a.cmd == "build-tooluse-claim":
        print(json.dumps(build_tooluse_claim(a.v1_items, a.data, a.out_dir, a.seed), indent=2))
    elif a.cmd == "run-tooluse-api":
        asyncio.run(_run_tooluse_api_async(a))
    elif a.cmd == "score-tooluse":
        score_tooluse_dir(a.dir, a.std_preds, a.claim_preds)
    elif a.cmd == "score-subset":
        score_subset_bench(a.dir)
    elif a.cmd == "build-rephrase":
        out = build_rephrase_control(a.items, a.out_dir)
        print(f"Wrote {len(out)} rephrased items -> {a.out_dir / 'items.jsonl'}")
    elif a.cmd == "build-summary-with-name":
        out = build_summary_with_name(a.tool_items, a.library, a.out_dir, a.k)
        print(f"Wrote {len(out)} summary-with-name items -> {a.out_dir / 'items.jsonl'}")
    elif a.cmd == "build-shuffled-options":
        out = build_shuffled_options(a.kd_items, a.xf_items, a.out_dir)
        print(f"Wrote {len(out)} shuffled-option items -> {a.out_dir / 'items.jsonl'}")


if __name__ == "__main__":
    main()
