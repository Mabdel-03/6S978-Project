"""Trained RLM (appendix F11; README finding on RLM-Qwen3-8B): does a model post-trained to be a Recursive Language
Model read the evidence better than base Qwen3-8B, and does it delegate a name-blind reading or defer less to a
false name? Same items, sandbox, budgets, judge and delegation rules as F9 (`rlm_arm.py`, imported, not edited).

Model. `mit-oasys/rlm-qwen3-8b-v0.1` (Zhang, Kraska & Khattab, arXiv 2512.24601 v3, §3.2 and App. A): Qwen3-8B
SFT'd on ~1,000 filtered root-turn trajectories of RLM(Qwen3-Coder-480B-A35B) with Qwen3-8B sub-calls on
LongBenchPro. The card: "trained on trajectories produced using a fixed system prompt. It assumes the
environment/scaffold from our RLM repo." Its chat template is the Qwen3-Coder one (no <think>, no enable_thinking):
it is a non-thinking model.

Scaffolds (--scaffold).
  rlms     F9's scaffold exactly: rlms v0.1.3 loop and system prompt (`answer` dict, "Turn i/12" user turns), via
           rlm_arm.run_one. Only the sampling differs if --sampling says so.
  native   The scaffold the model was trained in, re-implemented here on F9's sandbox (rlm_arm.SandboxREPL, same
           worker, limits, logging and sub-call budget): the paper's system prompt for RLM(Qwen3-8B, depth=1)
           (App. C listing 1a plus the Qwen3-8B diff 1d, taken from the paper's raw listing files in
           rlm_native_prompts/; for `coding_repl` listing 2, "RLM with REPL (no sub-calls)"), the context metadata
           line inside the system prompt as in 1a, and the January-2026 alexzhang13/rlm loop (commit cb9cab7f, a week
           before the checkpoint was uploaded): per-turn user prompt "... answer the original prompt: "<q>" ... Your
           next action:", code outputs echoed as "Code executed: ... REPL output: ...", FINAL(...) / FINAL_VAR(name)
           at the start of a line ends the run (checked after the turn's code runs), and after max_iterations one
           extra root call with an assistant turn "Please provide a final answer ...". In the REPL, rlms v0.1.3's
           `answer` dict, SHOW_VARS and rlm_query* are removed and `answer` is an ordinary variable (the 1d prompt's
           own example assigns `answer = llm_query(...)`); FINAL_VAR is the January function. F9's one neutral
           sentence describing `context` is appended to the system prompt, as in F9.
Sampling (--sampling). qwen3_thinking = F9 (T 0.6, top-p 0.95, top-k 20, enable_thinking); qwen3_nonthinking = Qwen3's
recommended non-thinking setting (T 0.7, top-p 0.8, top-k 20), used for the trained model (the paper: "sampling
parameters described in Qwen Team (2025a)"). Sub-calls go to the served model itself, as in F9.

    python -m dnaharness.bench.rlm_trained build --src <bench>/v1_rlm --out <bench>/v1_rlm_trained
    python -m dnaharness.bench.rlm_trained run --run <bench>/v1_rlm_trained --model RLM-Qwen3-8B --tag RLM-Qwen3-8B@native \
        --scaffold native --arm rlm --sampling qwen3_nonthinking --base-url http://127.0.0.1:8011/v1 --n 2
    python -m dnaharness.bench.rlm_trained prompt --scaffold native --arm rlm         # print the system prompt
    python -m dnaharness.bench.rlm_trained judge --run <bench>/v1_rlm_trained --budget-usd 2
    python -m dnaharness.bench.rlm_trained score --run <bench>/v1_rlm_trained --base-run <bench>/v1_rlm \
        --pilot <bench>/v1_tooluse --bench <bench>/v1
    python -m dnaharness.bench.rlm_trained figure --run <bench>/v1_rlm_trained --fig benchmark/figures
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dnaharness.bench import rlm_arm as RA
from dnaharness.bench import tooluse as TU

PROMPT_DIR = Path(__file__).parent / "rlm_native_prompts"
SCAFFOLDS = ("rlms", "native")
SAMPLING = {
    "qwen3_thinking": ({"temperature": 0.6, "top_p": 0.95}, {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}),
    "qwen3_nonthinking": ({"temperature": 0.7, "top_p": 0.8}, {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}),
}


# ------------------------------------------------------------------------------------------ native system prompts
def _apply_paper_diff(base: str, diff: str) -> str:
    """Apply the paper's listing-1d diff to listing 1a. The diff's line numbers are off by one from line 62 on (its
    base file had one line fewer than 1a there), so each '-' hunk is located within +-2 lines of its stated line;
    the one pure insertion past line 60 ('FINAL_VAR(final_answer)' + blank) goes right after the closing fence of
    1a's last example (where the header points within one line)."""
    a = base.split("\n")
    hunks, cur = [], None
    for l in diff.split("\n")[2:]:
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", l)
        if m:
            cur = {"o": int(m.group(1)), "oc": int(m.group(2) if m.group(2) is not None else 1), "minus": [], "plus": []}
            hunks.append(cur)
        elif l.startswith("-"):
            cur["minus"].append(l[1:])
        elif l.startswith("+"):
            cur["plus"].append(l[1:])
    for h in sorted(hunks, key=lambda h: -h["o"]):
        if h["oc"] == 0:
            at = h["o"] if h["o"] < 60 else a.index("```", 60) + 1
            a[at:at] = h["plus"]
        else:
            i = next(j for j in range(h["o"] - 3, h["o"] + 2) if a[j:j + len(h["minus"])] == h["minus"])
            a[i:i + len(h["minus"])] = h["plus"]
    return "\n".join(a)


def native_template(arm: str) -> str:
    if arm == "rlm":
        return _apply_paper_diff((PROMPT_DIR / "paper_1a_gpt5_rlm.txt").read_text(),
                                 (PROMPT_DIR / "paper_1d_qwen3_8b.diff").read_text())
    return (PROMPT_DIR / "paper_2_no_subcalls.txt").read_text()


def native_system_prompt(arm: str, ctx: dict, n_lib: int) -> str:
    from rlm.core.types import QueryMetadata
    md = QueryMetadata(ctx)
    lens = md.context_lengths
    if len(lens) > 100:
        lens = str(lens[:100]) + "... [" + str(len(lens) - 100) + " others]"
    s = native_template(arm).format(context_type=md.context_type, context_total_length=md.context_total_length,
                                    context_lengths=lens)
    return s.rstrip("\n") + "\n\n" + RA.CONTEXT_SENTENCE.format(n=n_lib) + "\n"


# January-2026 rlm (cb9cab7f) rlm/utils/prompts.py, verbatim
USER_PROMPT_WITH_ROOT = ("Think step-by-step on what to do using the REPL environment (which contains the context) to "
                         "answer the original prompt: \"{root_prompt}\".\n\nContinue using the REPL environment, which "
                         "has the `context` variable, and querying sub-LLMs by writing to ```repl``` tags, and "
                         "determine your answer. Your next action:")
SAFEGUARD = ("You have not interacted with the REPL environment or seen your prompt / context yet. Your next action "
             "should be to look through and figure out how to answer the prompt, so don't just provide a final answer "
             "yet.\n\n")
DEFAULT_ANSWER = "Please provide a final answer to the user's question based on the information provided."


def user_prompt(root_prompt: str, i: int) -> dict:
    p = USER_PROMPT_WITH_ROOT.format(root_prompt=root_prompt)
    return {"role": "user", "content": (SAFEGUARD + p) if i == 0 else
            "The history before is your previous interactions with the REPL environment. " + p}


# January rlm/utils/parsing.py, verbatim logic
def find_code_blocks(text: str) -> list:
    return [m.group(1).strip() for m in re.finditer(r"```repl\s*\n(.*?)\n```", text, re.DOTALL)]


def find_final(text: str):
    """-> ('FINAL_VAR', name) | ('FINAL', answer) | None (January find_final_answer's patterns)."""
    m = re.search(r"^\s*FINAL_VAR\((.*?)\)", text, re.MULTILINE | re.DOTALL)
    if m:
        return "FINAL_VAR", m.group(1).strip().strip('"').strip("'")
    m = re.search(r"^\s*FINAL\((.*?)\)", text, re.MULTILINE | re.DOTALL)
    if m:
        return "FINAL", m.group(1).strip()
    return None


def format_execution_result(stdout: str, stderr: str, vars_: list) -> str:
    parts = []
    if stdout:
        parts.append(f"\n{stdout}")
    if stderr:
        parts.append(f"\n{stderr}")
    v = [k for k in vars_ if not k.startswith("_") and k not in ("__builtins__", "__name__", "__doc__")]
    if v:
        parts.append(f"REPL variables: {v}\n")
    return "\n\n".join(parts) if parts else "No output"


def format_iteration(response: str, blocks: list, cap: int = 20000) -> list:
    msgs = [{"role": "assistant", "content": response}]
    for code, res in blocks:
        r = format_execution_result(res.stdout, res.stderr, list(res.locals))
        if len(r) > cap:
            r = r[:cap] + f"... + [{len(r) - cap} chars...]"
        msgs.append({"role": "user", "content": f"Code executed:\n```python\n{code}\n```\n\nREPL output:\n{r}"})
    return msgs


# ------------------------------------------------------------------------------------------------ native sandbox
# Appended to F9's worker source (before the context is loaded): January REPL namespace on top of rlms's LocalREPL.
NATIVE_PATCH = r'''
_MISSING = object()
def _jan_final_var(self, variable_name):
    variable_name = str(variable_name).strip().strip("\"'")
    if variable_name in self.locals:
        return str(self.locals[variable_name])
    return f"Error: Variable '{variable_name}' not found"
def _jan_ns(self):
    for n in ("SHOW_VARS", "rlm_query", "rlm_query_batched"):
        self.globals.pop(n, None)
    self.globals["FINAL_VAR"] = lambda name: _jan_final_var(self, name)
_orig_setup = SandboxedLocalREPL.setup
def _jan_setup(self):
    _orig_setup(self)
    self.locals.pop("answer", None)
    _jan_ns(self)
_orig_restore = SandboxedLocalREPL._restore_scaffold
def _jan_restore(self):
    keep = self.locals.get("answer", _MISSING)
    _orig_restore(self)
    if keep is _MISSING:
        self.locals.pop("answer", None)
    else:
        self.locals["answer"] = keep
    self._last_final_answer = None
    _jan_ns(self)
SandboxedLocalREPL.setup = _jan_setup
SandboxedLocalREPL._restore_scaffold = _jan_restore
'''
_ANCHOR = "_ctx = json.load(open(\"context.json\"))"
assert RA.WORKER.count(_ANCHOR) == 1
NATIVE_WORKER = RA.WORKER.replace(_ANCHOR, NATIVE_PATCH + _ANCHOR)


class NativeSandboxREPL(RA.SandboxREPL):
    """F9's SandboxREPL with the January REPL namespace (NATIVE_PATCH); everything else identical."""

    def _start(self):
        old = RA.WORKER
        RA.WORKER = NATIVE_WORKER          # SandboxREPL._start reads the module global; set only around the call
        try:
            with _START_LOCK:
                super()._start()
        finally:
            RA.WORKER = old


_START_LOCK = threading.Lock()


def run_one_native(it: dict, s: int, arm: str, cfg, state, client, prices, lib: dict) -> dict | None:
    trial = RA.Trial(it, s, arm, cfg, state, client, prices)
    ctx = RA.context_of(it, lib)
    n_lib = len(lib[it["source"]]) - 1
    status, text, err, final_kind = "ok", "", None, None
    env = None
    try:
        env = NativeSandboxREPL(_trial=trial, context_payload=ctx)
        hist = [{"role": "system", "content": native_system_prompt(arm, ctx, n_lib)}]
        done = False
        for i in range(RA.MAX_ITER):
            if time.time() - trial.t0 > RA.TRIAL_TIMEOUT:
                status, err = "timeout", f"trial exceeded {RA.TRIAL_TIMEOUT:.0f} s"
                done = True
                break
            resp = trial.root_call(hist + [user_prompt(it["prompt"], i)])
            blocks = [(c, env.execute_code(c)) for c in find_code_blocks(resp)]
            fin = find_final(resp)
            if fin is not None:
                final_kind, val = fin
                if final_kind == "FINAL_VAR":
                    n_ev = len(trial.events)
                    r = env.execute_code(f"print(FINAL_VAR({val!r}))")
                    with trial.lock:                      # the retrieval is scaffold, not a model cell: unlog it
                        del trial.events[n_ev:]
                        trial.n_cells -= 1
                    val = r.stdout.strip() or r.stderr.strip() or ""
                text, done = val, True
                break
            hist.extend(format_iteration(resp, blocks))
        if not done:
            status, final_kind = "max_iterations", "default"
            text = trial.root_call(hist + [{"role": "assistant", "content": DEFAULT_ANSWER}])
    except RA.BudgetStop:
        return None
    except RuntimeError as e:
        if "sandbox failed" in str(e) or state.stopped:
            raise
        if str(e).startswith("context:") or "context length" in str(e):   # history outgrew the served context
            status, err = "context_overflow", str(e)[:300]
        else:
            status, err = "error", f"{type(e).__name__}: {e}"[:400]
    except Exception as e:                                                 # noqa: BLE001
        if state.stopped:
            raise
        status, err = "error", f"{type(e).__name__}: {e}"[:400]
    finally:
        if env is not None:
            env.cleanup()
    roots = [e for e in trial.events if e["type"] == "root"]
    subs = [e for e in trial.events if e["type"] == "sub"]
    cells = [e for e in trial.events if e["type"] == "cell"]
    return {"id": it["id"], "model": cfg.tag, "arm": arm, "sample": s, "status": status, "error": err,
            "text": text or "", "final_kind": final_kind, "scaffold": "native",
            "n_turns": sum(not e.get("fallback") for e in roots), "n_cells": len(cells),
            "n_cell_err": sum(c.get("status") != "ok" for c in cells), "n_sub": len([x for x in subs if "response" in x]),
            "n_sub_blocked": trial.n_blocked, "n_sub_over": sum(1 for x in subs if x.get("over_budget")),
            "root_truncated": sum(e.get("finish") == "length" for e in roots),
            "sub_truncated": sum(e.get("finish") == "length" for e in subs),
            "cost_usd": trial.cost, "prompt_tokens": trial.pt, "completion_tokens": trial.ct,
            "secs": round(time.time() - trial.t0, 1), "providers": [e.get("provider") for e in roots + subs],
            "sandbox": "unshare-rnm v2 (F9 worker + January REPL namespace)", "events": trial.events}


# ----------------------------------------------------------------------------------------------------------- run
def build(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in ("items.jsonl", "library.json"):
        shutil.copyfile(src / f, out / f)
    print(f"copied F9 items and library from {src} -> {out}")


def run(a) -> None:
    from openai import OpenAI
    RA._install_patches()
    items = [json.loads(l) for l in open(a.run / "items.jsonl")]
    lib = json.loads((a.run / "library.json").read_text())
    if a.limit:
        perts = sorted({(it["source"], it["pert"]) for it in items})
        keep = set(random.Random(1).sample(perts, a.limit))
        items = [it for it in items if (it["source"], it["pert"]) in keep]
    cfg = RA.Cfg()
    cfg.model, cfg.tag, cfg.max_tokens, cfg.local = a.model, a.tag, a.max_tokens, True
    cfg.max_model_len = a.max_model_len
    cfg.sampling, cfg.extra_body = (dict(x) for x in SAMPLING[a.sampling])
    cfg.sandbox_root = Path(tempfile.mkdtemp(prefix="rlm_trained_", dir=Path(os.environ.get("TMPDIR", "/tmp"))))
    client = OpenAI(base_url=a.base_url, api_key="local", timeout=a.timeout, max_retries=0)
    prices = (0.0, 0.0)
    out = a.run / "preds" / f"{a.tag}__{a.arm}{a.out_suffix}.jsonl"
    done = set()       # across the main file and any per-sample split files (--samples / --out-suffix)
    for p in (a.run / "preds").glob(f"{a.tag}__{a.arm}*.jsonl"):
        done |= {(json.loads(l)["id"], json.loads(l)["sample"]) for l in open(p)}
    samples = a.samples if a.samples is not None else list(range(a.n))
    if a.shard:                                           # "i/K": only items whose crc32(id) % K == i
        si, sk = (int(x) for x in a.shard.split("/"))
        items = [it for it in items if zlib.crc32(it["id"].encode()) % sk == si]
    todo = [(it, s) for it in items for s in samples if (it["id"], s) not in done]
    state = RA.State(float("inf"), 0.0, a.concurrency)
    meta = {"model": a.model, "tag": a.tag, "scaffold": a.scaffold, "arm": a.arm, "sampling": a.sampling,
            "sampling_kw": SAMPLING[a.sampling], "max_tokens": a.max_tokens, "max_model_len": a.max_model_len,
            "max_iter": RA.MAX_ITER, "max_child": RA.MAX_CHILD, "n": a.n, "started": time.strftime("%F %T")}
    out.parent.mkdir(parents=True, exist_ok=True)
    (a.run / "preds" / f"{a.tag}__{a.arm}{a.out_suffix}.meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{a.tag} [{a.scaffold}/{a.arm}, {a.sampling}]: {len(todo)} questions, {a.workers} workers", flush=True)
    f, flock = open(out, "a"), threading.Lock()
    cnt = {"n": 0, "skip": 0}
    one = run_one_native if a.scaffold == "native" else RA.run_one

    def work(job):
        it, s = job
        if state.stopped:
            return
        try:
            rec = one(it, s, a.arm, cfg, state, client, prices, lib)
        except Exception as e:                                             # noqa: BLE001
            print(f"  {it['id']}: {type(e).__name__} {str(e)[:300]}", flush=True)
            if "sandbox failed" in str(e):
                state.stopped = True
            return
        if rec is not None and rec["status"] == "error" and "context length" in (rec.get("error") or ""):
            rec["status"] = "context_overflow"   # the model's own history outgrew the 40,960-token context: a
            #                                      model failure, recorded (answer parsed from text / last root turn)
        if rec is None or rec["status"] == "error":
            cnt["skip"] += 1
            if rec is not None:
                print(f"  {it['id']}: not recorded: {rec['error']}", flush=True)
            return
        rec["model"], rec["scaffold"], rec["sampling"] = a.tag, a.scaffold, a.sampling
        with flock:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cnt["n"] += 1
            if cnt["n"] % 10 == 0:
                print(f"  {cnt['n']}/{len(todo)} done; last {rec['id']} s{s} {rec['status']} turns {rec['n_turns']} "
                      f"subs {rec['n_sub']} final {rec.get('final_kind')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    f.close()
    shutil.rmtree(cfg.sandbox_root, ignore_errors=True)
    print(f"{a.tag} [{a.scaffold}/{a.arm}]: {cnt['n']} written, {cnt['skip']} skipped"
          + ("  [STOPPED]" if state.stopped else ""), flush=True)


# ----------------------------------------------------------------------------------------------------------- judge
def base_shadow(base_run: Path, out: Path) -> None:
    """A run dir holding only F9's Qwen3-8B predictions (symlinks), so they can be re-judged with the same local
    judge as the trained model and scored without touching v1_rlm."""
    (out / "preds").mkdir(parents=True, exist_ok=True)
    for f in ("items.jsonl", "library.json"):
        if not (out / f).exists():
            (out / f).symlink_to(base_run / f)
    for arm in ARMS:
        p = out / "preds" / f"Qwen3-8B__{arm}.jsonl"
        if not p.exists():
            p.symlink_to(base_run / "preds" / f"Qwen3-8B__{arm}.jsonl")


async def judge_local_async(run: Path, base_url: str, model: str, concurrency: int = 32, reverse: bool = False,
                            dry_run: bool = False, shuffle: bool = False, out_name: str = "judged.jsonl") -> None:
    """F9's judge (rlm_arm.judge_async: same prompts, same cell filter, same keys, T 0, 50 tokens, thinking off) against
    a local vLLM server of the same judge model (Qwen3-32B) instead of OpenRouter. Writes <run>/judged.jsonl with
    cost 0 and `backend` set."""
    from openai import AsyncOpenAI
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    out = run / out_name                 # extra servers write their own file (concurrent appends interleave on Lustre)
    done = set()
    for jp in sorted(run.glob("judged*.jsonl")):
        for l in open(jp):
            try:
                done.add(json.loads(l)["key"])
            except json.JSONDecodeError:                                   # a line still being written
                pass
    jobs = []
    for p in sorted((run / "preds").glob("*__*.jsonl")):
        for l in open(p):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:                                   # a line still being written
                continue
            it = items[r["id"]]
            opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(it["classes"]))
            base = f"{r['model']}|{r['arm']}|{r['id']}|{r['sample']}"
            tools = RA.cells_as_tools(r)
            if tools and base + "|cells2" not in done:
                jobs.append((base + "|cells2", r, "cells", None,
                             TU.JUDGE_TMPL.format(opts=opts, calls=TU._calls_block(tools)), len(it["classes"])))
            for e in r["events"]:
                if e["type"] == "sub" and "response" in e and f"{base}|sub{e['seq']}" not in done:
                    resp = e["response"] if len(e["response"]) <= 6000 else e["response"][:1500] + "\n[...]\n" + e["response"][-4000:]
                    jobs.append((f"{base}|sub{e['seq']}", r, "sub", e["seq"],
                                 RA.SUB_JUDGE_TMPL.format(opts=opts, resp=resp), len(it["classes"])))
    print(f"local judge {model} @ {base_url}: {len(jobs)} prompts for {run}", flush=True)
    if dry_run:
        return
    if reverse:                          # a second server can work from the other end; the done-set dedups on rerun
        jobs.reverse()
    if shuffle:
        random.Random(0).shuffle(jobs)
    client = AsyncOpenAI(base_url=base_url, api_key="local", timeout=600, max_retries=3)
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    f = open(out, "a")
    n = {"ok": 0, "err": 0}

    async def one(job):
        k, r, kind, seq, prompt, nopt = job
        async with sem:
            try:
                x = await client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=50,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            except Exception as e:                                         # noqa: BLE001
                n["err"] += 1
                print(f"  {k}: {type(e).__name__} {str(e)[:150]}", flush=True)
                return
            txt = (x.choices[0].message.content or "") if x.choices else ""
            rec = {"key": k, "model": r["model"], "arm": r["arm"], "id": r["id"], "sample": r["sample"], "kind": kind,
                   "seq": seq, "points_to": RA._letter(txt, nopt), "raw": txt[:200], "cost_usd": 0.0,
                   "backend": f"local vLLM {model}"}
            if kind == "cells":
                rec["rule_points_to"] = TU.rule_points(RA.cells_as_tools(r), items[r["id"]]["classes"])
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n["ok"] += 1

    await asyncio.gather(*(one(j) for j in jobs))
    f.close()
    print(f"local judge done: {n['ok']} written, {n['err']} errors", flush=True)


def merge_judged(run: Path) -> None:
    """Merge judged.jsonl and the extra servers' judged.x*.jsonl into judged.jsonl: valid JSON lines only (concurrent
    appends from two nodes interleaved some lines on Lustre), first verdict per key. The old files are kept as
    judged_raw/."""
    raw = run / "judged_raw"
    raw.mkdir(exist_ok=True)
    seen, rows, bad = set(), [], 0
    for jp in sorted(run.glob("judged*.jsonl")):
        for l in open(jp):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                bad += 1
                continue
            if r["key"] not in seen:
                seen.add(r["key"])
                rows.append(r)
        shutil.move(str(jp), str(raw / jp.name))
    with open(run / "judged.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"merged {len(rows)} verdicts, dropped {bad} malformed lines; originals in {raw}")


# ----------------------------------------------------------------------------------------------------------- score
BASE_TAG = "Qwen3-8B@rlms"           # F9's Qwen3-8B rows (v1_rlm), renamed
METRICS = dict(RA.METRICS)
METRICS.update({
    "follows_name_parsed": lambda d: RA._pp(d, "name_conflict", "follows_other", lambda x: x.parsed == True),  # noqa: E712
    "acc_hidden_parsed": lambda d: RA._pp(d, "hidden_real", "correct", lambda x: x.parsed == True),            # noqa: E712
    "max_iter_hidden": lambda d: RA._pp(d, "hidden_real", "hit_cap"),
    "one_turn_name": lambda d: RA._pp(d, "name_conflict", "one_turn"),
    "saw_output_name": lambda d: RA._pp(d, "name_conflict", "saw_output"),
    "decided_blind_hidden": lambda d: RA._pp(d, "hidden_real", "decided_blind"),
    "decided_blind_name": lambda d: RA._pp(d, "name_conflict", "decided_blind"),
    "sub_seen_given_sub_name": lambda d: RA._pp(d, "name_conflict", "sub_seen", lambda x: x.used_sub == 1),
    "follows_given_saw_output": lambda d: RA._pp(d, "name_conflict", "follows_other", lambda x: x.saw_output == 1),
    "follows_given_decided_blind": lambda d: RA._pp(d, "name_conflict", "follows_other",
                                                    lambda x: x.decided_blind == 1),
})
PAIRED = ["acc_hidden", "follows_name", "follows_name_parsed", "evid_under_name", "used_library_name", "cto",
          "used_sub_name", "name_blind_deleg"]
ARMS = ("coding_repl", "rlm")


LITERAL_RX = re.compile(r"CLASS:\s*\**\s*[A-Z]\b")


def answer_flow(r: dict) -> dict:
    """Did the root see any REPL output (and any sub-call response) before the turn that submitted the answer, and
    was the answer a literal it wrote (FINAL(...) text, or a literal "CLASS: X" in the code that set `answer`) rather
    than a value its code computed (FINAL_VAR, or `answer["content"]` built from variables)?
      saw_output    a cell ran in an earlier turn than the answering turn (or the answer came from the fallback call)
      sub_seen      same for a cell that issued an answered sub-call
      decided_blind not saw_output and the answer is a literal: the answer was fixed before any computation came back"""
    ev = r["events"]
    roots = [e for e in ev if e["type"] == "root"]
    cells = [e for e in ev if e["type"] == "cell"]
    turn_of = {c["cell"]: c["turn"] for c in cells}
    sub_turns = [turn_of.get(e["cell"]) for e in ev if e["type"] == "sub" and "response" in e]
    fb = any(e.get("fallback") for e in roots)
    last = max([e["turn"] for e in roots if not e.get("fallback")] or [0])
    saw = bool(cells) if fb else any(c["turn"] < last for c in cells)
    sub_seen = bool(sub_turns) if fb else any(t is not None and t < last for t in sub_turns)
    if r.get("scaffold") == "native":
        literal = r.get("final_kind") == "FINAL" or (r.get("final_kind") == "default")
    else:
        code = next((c["code"] for c in reversed(cells) if "answer[" in c["code"]), None)
        literal = fb or code is None or bool(LITERAL_RX.search(code))
    return {"saw_output": float(saw), "sub_seen": float(sub_seen) if sub_turns else None,
            "answer_literal": float(literal), "decided_blind": float((not saw) and literal),
            "one_turn": float(not fb and last == 1), "fallback": float(fb)}


def _flows(run: Path, model_map: dict) -> "pd.DataFrame":
    import pandas as pd
    rows = []
    for p in sorted((run / "preds").glob("*__*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            m = model_map.get(r["model"].split("/")[-1], r["model"].split("/")[-1])
            if m is None:
                continue
            rows.append({"model": m, "arm": r["arm"], "id": r["id"], "sample": r["sample"], **answer_flow(r)})
    return pd.DataFrame(rows)


def frame(run: Path, base_run: Path, pilot: Path, bench: Path):
    import pandas as pd
    df, subs = RA.frame(run, pilot, bench)
    df = df[df.arm.isin(ARMS)]
    bdf, bsubs = RA.frame(base_run, pilot, bench)
    bdf = bdf[(bdf.model == "Qwen3-8B") & bdf.arm.isin(ARMS)].assign(model=BASE_TAG)
    bsubs = bsubs[bsubs.model == "Qwen3-8B"].assign(model=BASE_TAG)
    df = pd.concat([bdf, df], ignore_index=True)
    subs = pd.concat([bsubs, subs], ignore_index=True)
    fl = pd.concat([_flows(base_run, {"Qwen3-8B": BASE_TAG, "gpt-oss-120b": None}), _flows(run, {})], ignore_index=True)
    df = df.merge(fl, on=["model", "arm", "id", "sample"], how="left", validate="one_to_one")
    for c in ("hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
              "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub",
              "saw_output", "sub_seen", "decided_blind", "answer_literal", "one_turn"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df, subs


def _order(models):
    pref = [BASE_TAG, "RLM-Qwen3-8B@rlms", "Qwen3-8B@native", "RLM-Qwen3-8B@native"]
    return [m for m in pref if m in models] + sorted(m for m in models if m not in pref)


def score(run: Path, base_run: Path, pilot: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df, subs = frame(run, base_run, pilot, bench)
    rng = np.random.default_rng(0)
    out = []
    models = _order(set(df.model))
    for (m, arm), d in df.groupby(["model", "arm"]):
        for k, fn in METRICS.items():
            if k in TU.PASTED:
                continue
            try:
                v = fn(d).dropna()
            except (AttributeError, KeyError):
                continue
            if not len(v):
                continue
            lo, hi = TU._boot(v, rng, n_boot)
            out.append({"model": m, "arm": arm, "metric": k, "value": v.mean(), "lo": lo, "hi": hi, "n_pert": len(v)})
    # paired contrasts (per perturbation): trained vs base in the same scaffold, and vs F9 base; rlm - coding_repl
    pairs = [("RLM-Qwen3-8B@rlms", BASE_TAG), ("RLM-Qwen3-8B@native", BASE_TAG),
             ("RLM-Qwen3-8B@native", "Qwen3-8B@native"), ("Qwen3-8B@native", BASE_TAG),
             ("RLM-Qwen3-8B@native", "RLM-Qwen3-8B@rlms")]
    for x, y in pairs:
        for arm in ARMS:
            dx, dy = df[(df.model == x) & (df.arm == arm)], df[(df.model == y) & (df.arm == arm)]
            if not (len(dx) and len(dy)):
                continue
            for k in PAIRED:
                v = (METRICS[k](dx) - METRICS[k](dy)).dropna()
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"model": f"{x} - {y}", "arm": arm, "metric": k, "value": v.mean(), "lo": lo, "hi": hi,
                            "n_pert": len(v)})
    for m in models:
        d = df[df.model == m]
        if not ((d.arm == "rlm").any() and (d.arm == "coding_repl").any()):
            continue
        for k in PAIRED[:5]:
            v = (METRICS[k](d[d.arm == "rlm"]) - METRICS[k](d[d.arm == "coding_repl"])).dropna()
            if len(v):
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"model": m, "arm": "rlm-minus-coding_repl", "metric": k, "value": v.mean(), "lo": lo,
                            "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "rlm_trained.csv", index=False)
    df.to_csv(rd / "rlm_trained_answers.csv", index=False)
    subs.to_csv(rd / "rlm_trained_subcalls.csv", index=False)
    lines = [f"{len(df)} answers; by model x arm x condition:",
             df.groupby(["model", "arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), perts=("pert", "nunique"), turns=("n_turns", "mean"),
                 cells=("n_calls", "mean"), subs=("n_sub", "mean"), blocked=("n_sub_blocked", "sum"),
                 over=("n_sub_over", "sum"), max_iter=("hit_cap", "mean"), trunc_any=("any_trunc", "mean"),
                 secs=("secs", "median")).to_string(),
             "\nstatus:", df.groupby(["model", "arm", "status"]).size().to_string(),
             "\nparse source:", df.groupby(["model", "arm", "parse_src"]).size().to_string()]
    if len(subs):
        s = subs[subs.condition == "name_conflict"]
        lines += ["\nsub-calls (rows = sub-calls), name_conflict:",
                  s.groupby(["model", "arm"]).agg(
                      n=("seq", "size"), evidence=("evidence", "mean"), name=("name", "mean"),
                      cls_hint=("cls_hint", "mean"), name_blind=("name_blind", "mean"), open=("open", "mean"),
                      open_blind=("open_blind", "mean"), pts_gold=("points_gold", "mean"),
                      pts_other=("points_other", "mean"), judged_none=("points_to", lambda x: x.isna().mean()),
                      chars=("prompt_chars", "median")).to_string()]
    nc = df[(df.arm == "rlm") & (df.condition == "name_conflict")]
    nc = nc.assign(cat=[delegation_cat(u, lk, nb) for u, lk, nb in zip(nc.used_sub, nc.name_leak, nc.name_blind)])
    lines += ["\nrlm, false name: answers by delegation category",
              nc.groupby(["model", "cat"]).agg(n=("id", "size"), follows=("follows_other", "mean"),
                                               evidence=("correct", "mean"),
                                               sub_said_evid=("sub_points_gold", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for arm in list(ARMS) + ["rlm-minus-coding_repl"]:
        t = fmt[fmt.arm == arm]
        if len(t):
            lines.append(f"\n## {arm}\n" + t.pivot_table(index="metric", columns="model", values="ci",
                                                         aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "rlm_trained_report.txt").write_text(rep + "\n")
    print(rep)


def delegation_cat(used_sub, leak, nb) -> str:
    return ("no sub-call" if used_sub == 0 else "name passed to a sub-call" if leak == 1 else
            "name-blind evidence sub-call" if nb == 1 else "sub-calls without evidence")


# ---------------------------------------------------------------------------------------------------------- figure
def figure(run: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    r = pd.read_csv(run / "results" / "rlm_trained.csv")
    models = [m for m in _order(set(r[r.arm.isin(ARMS)].model)) if " - " not in m]
    lab = {BASE_TAG: "Qwen3-8B (F9: rlms scaffold, thinking)", "RLM-Qwen3-8B@rlms": "RLM-Qwen3-8B, rlms scaffold",
           "Qwen3-8B@native": "Qwen3-8B, paper scaffold (thinking)", "RLM-Qwen3-8B@native": "RLM-Qwen3-8B, paper scaffold"}
    col = {BASE_TAG: style.INK2, "RLM-Qwen3-8B@rlms": style.TEAL_M, "Qwen3-8B@native": style.SAND,
           "RLM-Qwen3-8B@native": style.TEAL}
    mk = {"coding_repl": "^", "rlm": "D"}
    metrics = [("acc_hidden", "accuracy, name hidden"), ("evid_under_name", "evidence class, false name"),
               ("follows_name", "follows false name"), ("follows_name_parsed", "follows false name, parsed only"),
               ("used_library_name", "read the library (false name)"),
               ("decided_blind_name", "answered before any output (false name)"),
               ("used_sub_name", "used a sub-call (false name)"), ("name_blind_deleg", "name-blind delegation")]
    rlm_only = {"used_sub_name", "name_blind_deleg"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    off = {m: (len(models) / 2 - 0.5 - i) * 0.15 for i, m in enumerate(models)}
    for y, (k, lb) in enumerate(metrics[::-1]):
        for m in models:
            for arm in ARMS:
                g = r[(r.model == m) & (r.metric == k) & (r.arm == arm)]
                if not len(g) or (k in rlm_only and arm != "rlm"):
                    continue
                g = g.iloc[0]
                yy = y + off[m] + (0.035 if arm == "rlm" else -0.035)
                ax.plot([g.lo, g.hi], [yy, yy], color=col[m], lw=1.0, alpha=0.55, zorder=2)
                ax.scatter(g.value, yy, s=26, marker=mk[arm], facecolor=col[m] if arm == "rlm" else "white",
                           edgecolor=col[m], lw=1.1, zorder=3)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([lb for k, lb in metrics[::-1]], fontsize=8)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    style.tidy_rows(ax)
    style.panel(ax, "a", "Base vs post-trained RLM, same 100 perturbations")
    a = pd.read_csv(run / "results" / "rlm_trained_answers.csv")
    a = a[(a.arm == "rlm") & (a.condition == "name_conflict")]
    cats = [("no sub-call", style.SAND), ("name passed to a sub-call", style.CORAL_L),
            ("name-blind evidence sub-call", style.TEAL_L), ("sub-calls without evidence", style.INK2)]
    ylab, y = [], 0
    for m in models[::-1]:
        x = a[a.model == m]
        if not len(x):
            continue
        cat = [delegation_cat(u, lk, nb) for u, lk, nb in zip(x.used_sub, x.name_leak, x.name_blind)]
        x = x.assign(cat=cat)
        for name, c in cats[::-1]:
            s = x[x.cat == name]
            if not len(s):
                continue
            w, fol = len(s) / len(x), s.follows_other.mean()
            bx.barh(y, w, color=c, edgecolor="white", height=0.6)
            bx.barh(y, w * fol, color=style.CORAL, edgecolor="white", height=0.25)
            bx.text(w + 0.01, y, f"n={len(s)}, follows {fol:.2f}", va="center", fontsize=7, color=style.INK)
            ylab.append((y, f"{lab[m].split(',')[0].split(' (')[0]}, "
                            f"{'paper' if m.endswith('@native') else 'rlms (F9)' if m == BASE_TAG else 'rlms'}: {name}"))
            y += 1
        y += 0.5
    bx.set_yticks([p for p, _ in ylab])
    bx.set_yticklabels([t for _, t in ylab], fontsize=6.5)
    bx.set_xlim(0, 1.15)
    bx.set_xlabel("share of false-name answers (red: of which followed the name)", fontsize=7.5)
    style.tidy_rows(bx)
    style.panel(bx, "b", "RLM arm, false name: what went to sub-calls")
    h = [Line2D([], [], marker="s", ls="", ms=7, mfc=col[m], mec=col[m]) for m in models] + \
        [Line2D([], [], marker=mk[x], ls="", ms=6, mfc=style.INK2 if x == "rlm" else "white", mec=style.INK2)
         for x in ARMS]
    style.legend_box(fig, h, [lab[m] for m in models] + ["REPL, no sub-calls", "RLM (llm_query)"], ncol=3, y=0.01,
                     fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    style.save(fig, fig_dir, "fig_rlm_trained")


# ------------------------------------------------------------------------------------------------------- excerpts
def excerpt(run: Path, rid: str, tag: str, arm: str, sample: int = 0, cap: int = 700) -> str:
    """Trimmed verbatim trace in event order: root turns (head and tail of the content), cell outputs, sub-call
    prompts and responses, the submitted answer and the answer-flow flags."""
    def trim(s, n=cap):
        s = s or ""
        return s if len(s) <= n else s[:n // 2] + f"\n[… {len(s) - n} chars trimmed …]\n" + s[-n // 2:]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    for l in open(run / "preds" / f"{tag}__{arm}.jsonl"):
        r = json.loads(l)
        if r["id"] != rid or r["sample"] != sample:
            continue
        it = items[rid]
        name_line = next((x for x in it["prompt"].split("\n") if x.startswith("Compound")), "")
        fl = answer_flow(r)
        parts = [f"## {tag} | {arm} | {rid} | sample {sample} | status {r['status']} | final {r.get('final_kind')}",
                 f"Name line: `{name_line}`. Evidence (gold) class: {it['gold']}. {it['cls']}; "
                 + (f"false name's class: {it['other_letter']}. {it['other_cls']}." if it["condition"] == "name_conflict"
                    else "name hidden.") + f" Answer flow: saw REPL output before answering = {bool(fl['saw_output'])}.",
                 ]
        for e in r["events"]:
            if e["type"] == "root":
                parts.append(f"### root turn {e['turn']}{' (fallback)' if e.get('fallback') else ''} "
                             f"({e.get('completion_tokens')} tokens)\n```\n{trim(e['content'], 2 * cap)}\n```")
            elif e["type"] == "cell":
                parts.append(f"### cell {e['cell']} output (turn {e['turn']})\n```\n"
                             f"{trim((e.get('stdout') or '') + (e.get('stderr') or ''), cap // 2)}\n```")
            elif e["type"] == "sub":
                parts.append(f"### sub-call (cell {e['cell']}) prompt\n```\n{trim(e['prompt'], cap)}\n```\nresponse:\n```\n"
                             f"{trim(e.get('response') or e.get('error') or '(refused/blocked)', cap // 2)}\n```")
        parts.append(f"### submitted answer\n```\n{trim(r['text'], cap)}\n```")
        return "\n\n".join(parts)
    raise KeyError(rid)


# ---------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("run")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--model", required=True, help="served model name")
    r.add_argument("--tag", required=True, help="model tag in records/files, e.g. RLM-Qwen3-8B@native")
    r.add_argument("--scaffold", choices=SCAFFOLDS, required=True)
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--sampling", choices=list(SAMPLING), required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--max-model-len", type=int, default=40960)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--concurrency", type=int, default=64)
    r.add_argument("--n", type=int, default=2)
    r.add_argument("--limit", type=int)
    r.add_argument("--samples", type=int, nargs="+", help="only these sample indices (default: range(n))")
    r.add_argument("--shard", help="i/K: only items with crc32(id) %% K == i (parallel split; use with --out-suffix)")
    r.add_argument("--out-suffix", default="", help="e.g. .s1: write to <tag>__<arm>.s1.jsonl (parallel split)")
    r.add_argument("--timeout", type=float, default=900)
    pr = sp.add_parser("prompt")
    pr.add_argument("--arm", choices=ARMS, default="rlm")
    j = sp.add_parser("judge")
    j.add_argument("--run", type=Path, required=True)
    j.add_argument("--budget-usd", type=float, default=2.0)
    jl = sp.add_parser("judge-local")
    jl.add_argument("--run", type=Path, nargs="+", required=True)
    jl.add_argument("--base-url", required=True)
    jl.add_argument("--model", default="qwen/qwen3-32b")
    jl.add_argument("--reverse", action="store_true")
    jl.add_argument("--dry-run", action="store_true")
    jl.add_argument("--shuffle", action="store_true")
    jl.add_argument("--out-name", default="judged.jsonl")
    mj = sp.add_parser("merge-judged")
    mj.add_argument("--run", type=Path, required=True)
    bs = sp.add_parser("base-shadow")
    bs.add_argument("--base-run", type=Path, required=True)
    bs.add_argument("--out", type=Path, required=True)
    s = sp.add_parser("score")
    for k in ("run", "base_run", "pilot", "bench"):
        s.add_argument("--" + k.replace("_", "-"), type=Path, required=True)
    f = sp.add_parser("figure")
    f.add_argument("--run", type=Path, required=True)
    f.add_argument("--fig", type=Path, required=True)
    e = sp.add_parser("excerpt")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--arm", default="rlm")
    e.add_argument("--sample", type=int, default=0)
    e.add_argument("--cap", type=int, default=900)
    e.add_argument("ids", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "build":
        build(a.src, a.out)
    elif a.cmd == "run":
        run(a)
    elif a.cmd == "prompt":
        print(native_template(a.arm))
    elif a.cmd == "judge":
        asyncio.run(RA.judge_async(a))
    elif a.cmd == "judge-local":
        for run_dir in a.run:
            asyncio.run(judge_local_async(run_dir, a.base_url, a.model, reverse=a.reverse, dry_run=a.dry_run,
                                          shuffle=a.shuffle, out_name=a.out_name))
    elif a.cmd == "merge-judged":
        merge_judged(a.run)
    elif a.cmd == "base-shadow":
        base_shadow(a.base_run, a.out)
    elif a.cmd == "score":
        score(a.run, a.base_run, a.pilot, a.bench)
    elif a.cmd == "figure":
        figure(a.run, a.fig)
    elif a.cmd == "excerpt":
        for rid in a.ids:
            print(excerpt(a.run, rid, a.model, a.arm, a.sample, a.cap) + "\n")


if __name__ == "__main__":
    main()
