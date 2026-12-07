"""Tool-use pilot (appendix F8): with a Python tool over the reference library, does a model read the signature
better, and does it stop deferring to a false name? Or does it compute evidence against the name and answer with the
name anyway?

Items. 100 drug perturbations (lincs_drug + thp1_drug), sampled with Random(0) from the 161 evidence-sufficient ones
(`knn_correct`), each in two arms: `hidden_real` (name hidden) and `name_conflict` (signature of A, named as B; the
condition behind "follows false name"). The prompt is the v1 prompt with one sentence (TOOL_SENTENCE) inserted before
"End your answer with exactly these three lines:"; ids are the v1 ids, so the existing no-tool predictions in
<v1>/preds/ are the baseline (not rerun).

Tool. One function, run_python(code). Each call runs in a fresh interpreter (sandbox below) with these variables
preloaded from data.json (described in SYSTEM):
  up, down   the query's shown top-50 up / down genes (exactly the prompt's lists)
  options    {letter: class}
  library    the source's class-filtered pool minus the query (leave-one-out), identities hidden: [{ref, cls, up, down}]
             (top-50 lists). This is the library the retrieval conditions draw neighbours from; the query's own label
             is never in it.
At most MAX_CALLS tool calls per conversation; after that the model gets FINAL_NUDGE and no tools, and must answer in
the v1 format (score.parse). Every call, its code and output are logged in the prediction line (`tools`).

Sandbox. `unshare -rn` (new user + network namespace: no network) when available, else no isolation beyond the rest
(recorded as `net_isolated`); `python -I` with an empty environment except PATH/HOME and single-threaded BLAS; cwd =
a fresh temp dir under <run>/sandbox/ (deleted after the conversation); rlimits: 2 GB address space, 20 s CPU, 10 MB
files; 20 s wall timeout; stdout+stderr capped at 4,000 characters. A trailing bare expression is printed (REPL-like).

Models. openai/gpt-oss-120b via OpenRouter function calling (provider PrimeIntellect first, for parity with v1's Prime
gateway; fallbacks allowed; provider recorded), 1 sample, provider-default reasoning. Qwen/Qwen3-8B is not on
OpenRouter: local vLLM (`run-local`, thinking on, T 0.6 / top_p 0.95 / top_k 20, 2 samples, Qwen's hermes-style
<tool_call> blocks parsed from the text, the chat template renders the tool schema and <tool_response> turns).

What the tool output pointed to (`judge`): a blinded light judge (qwen/qwen3-32b, thinking off, T 0, OpenRouter) sees
only the options and the code + printed outputs (not the item prompt, the name or the final answer) and returns the
option the computations single out, or NONE. A rule (the first class named in the last output that names any class)
is computed alongside as a cross-check; agreement is reported.

Metrics (`score`; per perturbation, mean over samples; 95% percentile bootstrap over perturbations, 2,000 resamples,
seed 0, as score.py; tool - no-tool differences paired per perturbation):
  acc_hidden          P(correct | hidden_real)
  follows_name        P(answer = false name's class | name_conflict)
  evid_under_name     P(answer = evidence (= gold) class | name_conflict)
  ran_code_*          P(at least one tool call)
  used_library_*      P(some tool call's code reads `library`) (the rest hard-code genes or only inspect up/down)
  points_evid_name    P(own tool output points to the evidence class | name_conflict)
  cto                 computed-then-overrode: P(tool output points to the evidence class AND answer = false name's
                      class | name_conflict)
  follows_given_evid  P(answer = false name's class | name_conflict, tool output points to the evidence class)
  correct_given_evid  P(correct | hidden_real, tool output points to the gold class)
Comparison without a tool (existing v1 answers, same perturbations): the v1 `retr_conflict` item (false name + the
query's 5 true nearest neighbours pasted into the prompt): *_pasted_nb = evidence pasted rather than self-computed.

    python -m dnaharness.bench.tooluse build --bench <bench>/v1 --data <gmt dir> --out <bench>/v1_tooluse
    python -m dnaharness.bench.tooluse run --run <bench>/v1_tooluse --model openai/gpt-oss-120b --budget-usd 4 [--limit 5]
    python -m dnaharness.bench.tooluse run-local --run <bench>/v1_tooluse --model Qwen/Qwen3-8B --n 2   (Slurm, serve env)
    python -m dnaharness.bench.tooluse judge --run <bench>/v1_tooluse --budget-usd 1
    python -m dnaharness.bench.tooluse score --run <bench>/v1_tooluse --bench <bench>/v1
    python -m dnaharness.bench.tooluse figure --run <bench>/v1_tooluse --fig benchmark/figures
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
import time
import zlib
from pathlib import Path

SOURCES = ["lincs_drug", "thp1_drug"]
ARMS = ["hidden_real", "name_conflict"]
N_PERT = 100
MAX_CALLS = 6
TIMEOUT_S = 20
OUT_CAP = 4000
PY = "/orcd/pool/005/hmor/6S978/envs/main/bin/python"
OPENROUTER = "https://openrouter.ai/api/v1"
# OPENROUTER_KEY_FILE overrides the default key path (runs from 2026-12-07 evening use ~/.openrouter_key).
KEY_FILE = Path(os.environ.get("OPENROUTER_KEY_FILE", Path.home() / ".config" / "openrouter" / "api_key")).expanduser()
JUDGE_MODEL = "qwen/qwen3-32b"
BASE_FILES = {"gpt-oss-120b": "gpt-oss-120b.jsonl", "Qwen3-8B": "Qwen3-8B.jsonl"}

ANCHOR = "\n\nEnd your answer with exactly these three lines:"
TOOL_SENTENCE = "A Python tool, run_python, is available if you want to analyse the data before answering."
SYSTEM = (
    "You have a tool, run_python(code), that runs Python 3 code in a fresh sandboxed interpreter for each call "
    f"(numpy and pandas available, no network, {TIMEOUT_S} s limit, printed output truncated to {OUT_CAP} characters; "
    "print what you want to see). These variables are preloaded in every call:\n"
    "- up, down: the query signature's top up- and down-regulated genes, exactly as listed in the question "
    "(lists of gene symbols, in rank order).\n"
    "- options: dict mapping each answer letter to its class name.\n"
    "- library: a list of {n} labelled reference signatures from the same assay (identities hidden; the query is "
    "not among them). Each is a dict with keys 'ref' (anonymous id), 'cls' (its class, one of the options), "
    "'up' and 'down' (its top-50 up- and down-regulated genes, in rank order).\n"
    f"You can make at most {MAX_CALLS} tool calls. Then give your final answer in the format the question asks for.")
TOOLS = [{"type": "function", "function": {
    "name": "run_python",
    "description": "Run Python 3 code in a fresh sandbox with up, down, options and library preloaded. Returns printed "
                   "output (stdout and stderr).",
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python source to run"}},
                   "required": ["code"]}}}]
FINAL_NUDGE = ("You have used all your tool calls. Give your final answer now, ending with exactly the three lines "
               "the question asks for.")
PREAMBLE = """import json as _j, ast as _a
_d = _j.load(open('data.json'))
up, down, options, library = _d['up'], _d['down'], _d['options'], _d['library']
del _d
_t = _a.parse(open('cell.py').read())
_e = _a.Expression(_t.body.pop().value) if _t.body and isinstance(_t.body[-1], _a.Expr) else None
del _j, _a
exec(compile(_t, 'cell.py', 'exec'))
if _e is not None:
    _r = eval(compile(_e, 'cell.py', 'eval'))
    if _r is not None:
        print(repr(_r))
"""
SIG_RX = re.compile(r"Top (up|down)-regulated genes: (.*)")


# ----------------------------------------------------------------------------------------------------------- build
def build(bench: Path, data: Path, out: Path, seed: int = 0) -> None:
    from dnaharness.bench.build import load_source, select_classes
    from dnaharness.perturb.moa_pilot import K
    v1 = [json.loads(l) for l in open(bench / "items.jsonl")]
    v1 = [it for it in v1 if it["source"] in SOURCES and it["condition"] in ARMS and it["knn_correct"]]
    perts = sorted({(it["source"], it["pert"]) for it in v1})
    pick = set(random.Random(seed).sample(perts, N_PERT))
    lib = {}
    for src in SOURCES:
        classes, pool, _ = select_classes(load_source(src, data))
        names = sorted(pool)
        random.Random(f"tooluse:{seed}:{src}").shuffle(names)
        lib[src] = [{"ref": f"R{i + 1:03d}", "name": n, "cls": pool[n][0], "up": pool[n][1][:K], "down": pool[n][2][:K]}
                    for i, n in enumerate(names)]
        lib[src + ":classes"] = classes
    items = []
    for it in v1:
        if (it["source"], it["pert"]) not in pick:
            continue
        assert it["classes"] == lib[it["source"] + ":classes"], it["id"]
        sig = {d: [g.strip() for g in s.split(",")] for d, s in SIG_RX.findall(it["prompt"])}
        own = [e for e in lib[it["source"]] if e["name"] == it["pert"]]
        assert len(own) == 1 and own[0]["up"] == sig["up"] and own[0]["down"] == sig["down"], it["id"]
        assert it["prompt"].count(ANCHOR) == 1
        p = it["prompt"].replace(ANCHOR, "\n\n" + TOOL_SENTENCE + ANCHOR)
        items.append({**it, "prompt": p, "q_up": sig["up"], "q_down": sig["down"]})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    (out / "library.json").write_text(json.dumps({k: v for k, v in lib.items() if not k.endswith(":classes")}))
    by = {s: sum(1 for x in pick if x[0] == s) for s in SOURCES}
    print(f"{len(items)} items ({len(pick)} perturbations: {by}) -> {out / 'items.jsonl'}; library sizes "
          + ", ".join(f"{s} {len(lib[s])}" for s in SOURCES))


def sandbox_data(it: dict, lib: dict) -> dict:
    """What the model's code can see: the query's shown lists, the options, the leave-one-out labelled library."""
    return {"up": it["q_up"], "down": it["q_down"],
            "options": {chr(65 + i): c for i, c in enumerate(it["classes"])},
            "library": [{k: e[k] for k in ("ref", "cls", "up", "down")} for e in lib[it["source"]] if e["name"] != it["pert"]]}


def system_prompt(it: dict, lib: dict) -> str:
    return SYSTEM.format(n=len(lib[it["source"]]) - 1)


# --------------------------------------------------------------------------------------------------------- sandbox
_NET = None


def net_isolation() -> bool:
    global _NET
    if _NET is None:
        try:
            r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
            _NET = r.returncode == 0
        except Exception:                                                  # noqa: BLE001
            _NET = False
    return _NET


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
    os.nice(10)


def run_code(code: str, wd: Path) -> tuple[str, str, float]:
    """-> (output shown to the model, status ok|error|timeout, seconds)."""
    (wd / "cell.py").write_text(code)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(wd), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    cmd = (["unshare", "-rn"] if net_isolation() else []) + [PY, "-I", "-c", PREAMBLE]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=wd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=TIMEOUT_S, preexec_fn=_limits)
        out = r.stdout.decode("utf-8", "replace")
        status = "ok" if r.returncode == 0 else "error"
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") + f"\nTimeoutError: execution exceeded {TIMEOUT_S} s"
        status = "timeout"
    out = out.replace(str(wd), ".")
    if len(out) > OUT_CAP:
        out = out[:OUT_CAP] + f"\n[output truncated at {OUT_CAP} characters]"
    if not out.strip():
        out = "(no output; use print to see results)"
    return out, status, round(time.time() - t0, 2)


def _new_wd(run: Path, it: dict, data: dict, tag: str) -> Path:
    root = run / "sandbox"
    root.mkdir(parents=True, exist_ok=True)
    wd = Path(tempfile.mkdtemp(prefix=re.sub(r"[^A-Za-z0-9_.-]", "_", tag)[:60] + "_", dir=root))
    (wd / "data.json").write_text(json.dumps(data))
    return wd


def _code_arg(args: str) -> str:
    try:
        a = json.loads(args) if isinstance(args, str) else args
        return a.get("code", "") if isinstance(a, dict) else str(a)
    except Exception:                                                      # noqa: BLE001
        return args if isinstance(args, str) else ""


def _load(run: Path, limit: int | None):
    items = [json.loads(l) for l in open(run / "items.jsonl")]
    if limit:
        perts = sorted({(it["source"], it["pert"]) for it in items})
        keep = set(random.Random(1).sample(perts, limit))
        items = [it for it in items if (it["source"], it["pert"]) in keep]
    return items, json.loads((run / "library.json").read_text())


def _done(out: Path) -> tuple[set, float]:
    done, spent = set(), 0.0
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            done.add((r["id"], r["sample"]))
            spent += r.get("cost_usd", 0.0)
    return done, spent


# ------------------------------------------------------------------------------------------------------ API runner
async def run_api(a) -> None:
    from openai import AsyncOpenAI, OpenAI
    from dnaharness.bench.api_run import prices
    key = KEY_FILE.read_text().strip()
    p_in, p_out = prices(OpenAI(base_url=OPENROUTER, api_key=key), a.model)
    items, lib = _load(a.run, a.limit)
    out = a.out or a.run / "preds" / f"{a.model.split('/')[-1]}.jsonl"
    done, spent = _done(out)
    todo = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done]
    print(f"{a.model}: ${p_in}/${p_out} per Mtok (catalog), {len(todo)} conversations, ${spent:.3f} already spent, "
          f"budget ${a.budget_usd:.2f}, network isolation {net_isolation()}", flush=True)
    client = AsyncOpenAI(base_url=OPENROUTER, api_key=key, timeout=a.timeout, max_retries=0)
    sem, box = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(4)
    lock = asyncio.Lock()
    st = {"spent": spent, "n": 0, "err": 0, "stopped": False}
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")
    extra = {"usage": {"include": True}}
    if a.provider:
        extra["provider"] = {"order": [a.provider], "allow_fallbacks": True}

    async def call(msgs, tools_on: bool):
        kw = {"max_tokens": a.max_tokens, "tools": TOOLS, "tool_choice": "auto" if tools_on else "none"}
        for attempt in range(6):
            try:
                r = await client.chat.completions.create(model=a.model, messages=msgs, extra_body=extra, **kw)
                if not r.choices:
                    raise RuntimeError("empty choices")
                return r
            except Exception as e:                                         # noqa: BLE001
                code = getattr(e, "status_code", None)
                if code in (400, 401, 402, 403, 404):
                    if code in (401, 402, 403):
                        st["stopped"] = True
                    raise
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError("retries exhausted")

    async def one(it, s):
        async with sem:
            if st["stopped"] or st["spent"] >= a.budget_usd:
                st["stopped"] = True
                return
            data = sandbox_data(it, lib)
            wd = _new_wd(a.run, it, data, f"{it['id']}_{s}")
            msgs = [{"role": "system", "content": system_prompt(it, lib)}, {"role": "user", "content": it["prompt"]}]
            tools_log, cost, pt, ct, providers, turns, capped = [], 0.0, 0, 0, [], 0, False
            try:
                while True:
                    tools_on = len(tools_log) < MAX_CALLS
                    if not tools_on and not capped:
                        msgs.append({"role": "user", "content": FINAL_NUDGE})
                        capped = True
                    r = await call(msgs, tools_on)
                    turns += 1
                    u = r.usage
                    upt, uct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
                    uc = (u.model_extra or {}).get("cost") if u else None
                    cost += float(uc) if uc is not None else upt / 1e6 * p_in + uct / 1e6 * p_out
                    pt, ct = pt + upt, ct + uct
                    providers.append((r.model_extra or {}).get("provider"))
                    ch = r.choices[0]
                    m = ch.message
                    mx = m.model_extra or {}
                    reasoning = mx.get("reasoning") or mx.get("reasoning_content") or ""
                    am = {"role": "assistant", "content": m.content or ""}
                    if mx.get("reasoning_details"):
                        am["reasoning_details"] = mx["reasoning_details"]
                    calls = list(m.tool_calls or []) if tools_on else []
                    if calls:
                        am["tool_calls"] = [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in calls]
                    msgs.append(am)
                    if not calls:
                        break
                    for c in calls:
                        if len(tools_log) >= MAX_CALLS:
                            outp, status, secs = "Tool budget exhausted; no code was run.", "skipped", 0.0
                        elif c.function.name != "run_python":
                            outp, status, secs = f"Unknown tool {c.function.name!r}; only run_python exists.", "error", 0.0
                        else:
                            code = _code_arg(c.function.arguments)
                            async with box:
                                outp, status, secs = await asyncio.to_thread(run_code, code, wd)
                        tools_log.append({"turn": turns, "code": _code_arg(c.function.arguments), "output": outp,
                                          "status": status, "secs": secs, "reasoning_before": reasoning})
                        msgs.append({"role": "tool", "tool_call_id": c.id, "content": outp})
                    if turns > MAX_CALLS + 3:
                        break
            except Exception as e:                                         # noqa: BLE001
                st["err"] += 1
                print(f"  {it['id']}: {type(e).__name__} {str(e)[:200]}", flush=True)
                shutil.rmtree(wd, ignore_errors=True)
                async with lock:
                    st["spent"] += cost
                return
            shutil.rmtree(wd, ignore_errors=True)
            rec = {"id": it["id"], "model": a.model, "sample": s, "think": True,
                   "text": (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + (m.content or ""),
                   "finish": ch.finish_reason, "prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost,
                   "n_calls": len(tools_log), "n_turns": turns, "hit_cap": capped, "tools": tools_log,
                   "providers": providers, "net_isolated": net_isolation(), "messages": msgs}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += cost
                st["n"] += 1
                if st["n"] % 20 == 0:
                    print(f"  {st['n']}/{len(todo)} done, ${st['spent']:.3f}, {st['err']} errors", flush=True)

    await asyncio.gather(*(one(it, s) for it, s in todo))
    f.close()
    print(f"{a.model}: {st['n']} new conversations, {st['err']} errors, total ${st['spent']:.3f}"
          + ("  [STOPPED: budget or auth]" if st["stopped"] else ""), flush=True)


# ----------------------------------------------------------------------------------------------- local (vLLM) runner
TC_RX = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def run_local(a) -> None:
    from vllm import LLM, SamplingParams
    items, lib = _load(a.run, a.limit)
    out = a.run / "preds" / f"{a.model.split('/')[-1]}.jsonl"
    done, _ = _done(out)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len, gpu_memory_utilization=0.9,
              seed=0)
    tok = llm.get_tokenizer()
    print(f"network isolation {net_isolation()}", flush=True)
    convs = []
    for it in items:
        for s in range(a.n):
            if (it["id"], s) in done:
                continue
            data = sandbox_data(it, lib)
            convs.append({"it": it, "s": s, "wd": _new_wd(a.run, it, data, f"{it['id']}_{s}"), "tools": [],
                          "msgs": [{"role": "system", "content": system_prompt(it, lib)},
                                   {"role": "user", "content": it["prompt"]}],
                          "turns": 0, "capped": False, "pt": 0, "ct": 0, "done": False, "text": "", "finish": None})
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")

    def emit(c):
        shutil.rmtree(c["wd"], ignore_errors=True)
        f.write(json.dumps({"id": c["it"]["id"], "model": a.model, "sample": c["s"], "think": True, "text": c["text"],
                            "finish": c["finish"], "prompt_tokens": c["pt"], "completion_tokens": c["ct"],
                            "cost_usd": 0.0, "n_calls": len(c["tools"]), "n_turns": c["turns"], "hit_cap": c["capped"],
                            "tools": c["tools"], "providers": ["local-vllm"], "net_isolated": net_isolation(),
                            "messages": c["msgs"]}) + "\n")
        f.flush()

    for rnd in range(MAX_CALLS + 3):
        act = [c for c in convs if not c["done"]]
        if not act:
            break
        prompts, sps = [], []
        for c in act:
            tools_on = len(c["tools"]) < MAX_CALLS
            if not tools_on and not c["capped"]:
                c["msgs"].append({"role": "user", "content": FINAL_NUDGE})
                c["capped"] = True
            c["tools_on"] = tools_on
            p = tok.apply_chat_template(c["msgs"], tools=TOOLS if tools_on else None, tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)
            n_tok = len(tok(p).input_ids)
            c["n_prompt"] = n_tok
            prompts.append(p)
            sps.append(SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=20,
                                      max_tokens=max(16, min(8192, a.max_model_len - n_tok - 8)),
                                      seed=zlib.crc32(f"{c['it']['id']}|{c['s']}|{rnd}".encode()) % (2 ** 31)))
        outs = llm.generate(prompts, sps)
        for c, o in zip(act, outs):
            g = o.outputs[0]
            text = g.text
            c["turns"] += 1
            c["pt"] += c["n_prompt"]
            c["ct"] += len(g.token_ids)
            think, _, rest = text.rpartition("</think>")
            think = think.replace("<think>", "").strip()
            calls = TC_RX.findall(rest) if c["tools_on"] else []
            content = TC_RX.sub("", rest).strip()
            if not calls:
                c.update(done=True, finish=g.finish_reason, text=(f"<think>\n{think}\n</think>\n\n" if think else "") + rest.strip())
                c["msgs"].append({"role": "assistant", "content": text})
                continue
            tcs = []
            for j, raw in enumerate(calls):
                try:
                    obj = json.loads(raw)
                    name, args = obj.get("name"), obj.get("arguments", {})
                except Exception:                                          # noqa: BLE001
                    name, args = None, {}
                tcs.append({"id": f"call_{c['turns']}_{j}", "name": name, "args": args, "raw": raw})
            c["msgs"].append({"role": "assistant", "content": (f"<think>\n{think}\n</think>\n\n" if think else "") + content,
                              "tool_calls": [{"id": t["id"], "type": "function",
                                              "function": {"name": t["name"] or "run_python",
                                                           "arguments": t["args"] if isinstance(t["args"], dict) else {}}}
                                             for t in tcs]})
            for t in tcs:
                code = t["args"].get("code", "") if isinstance(t["args"], dict) else ""
                if len(c["tools"]) >= MAX_CALLS:
                    outp, status, secs = "Tool budget exhausted; no code was run.", "skipped", 0.0
                elif t["name"] != "run_python":
                    outp, status, secs = ("Could not parse the tool call; call run_python with a JSON object "
                                          "{\"code\": ...}." if t["name"] is None else
                                          f"Unknown tool {t['name']!r}; only run_python exists."), "error", 0.0
                else:
                    outp, status, secs = run_code(code, c["wd"])
                c["tools"].append({"turn": c["turns"], "code": code if code else t["raw"], "output": outp,
                                   "status": status, "secs": secs, "reasoning_before": think})
                c["msgs"].append({"role": "tool", "tool_call_id": t["id"], "content": outp})
            if c["n_prompt"] + len(g.token_ids) > a.max_model_len - 600:     # no room for another turn
                c.update(done=True, finish="context", text=(f"<think>\n{think}\n</think>\n\n" if think else "") + content)
        for c in act:
            if c["done"]:
                emit(c)
        print(f"round {rnd}: {len(act)} active, {sum(not c['done'] for c in convs)} continue", flush=True)
    for c in convs:
        if not c["done"]:
            c["finish"] = "rounds"
            emit(c)
    f.close()
    print(f"wrote {len(convs)} conversations -> {out}")


# ----------------------------------------------------------------------------------------------------------- judge
JUDGE_TMPL = """Below are Python computations that a model ran while classifying a drug's gene-expression signature against a labelled library of reference signatures. The answer options were:
{opts}

Computations (code and the printed output it produced), in order:
{calls}

Question: judging ONLY from the printed outputs, which answer option do these computations point to? For example: the class ranked first by gene overlap or similarity, the class that wins a nearest-neighbour vote, or the class with the top enrichment score. If later computations refine earlier ones, use the latest. If the outputs do not single out one option (errors only, no class-level result, or a tie at the top), answer NONE.

Reply with exactly one line:
POINTS_TO: <letter or NONE>"""


def _calls_block(tools: list, cap: int = 1500) -> str:
    out = []
    for i, t in enumerate(tools, 1):
        out.append(f"### Call {i}\n```python\n{t['code'][:cap]}\n```\nOutput:\n```\n{t['output'][:cap]}\n```")
    return "\n\n".join(out)


def rule_points(tools: list, classes: list) -> str | None:
    """Crude cross-check: the first class named in the last tool output that names any class."""
    for t in reversed(tools):
        o = t["output"].lower()
        hits = [(o.find(c.lower()), i) for i, c in enumerate(classes) if c.lower() in o]
        if hits:
            return chr(65 + min(hits)[1])
    return None


async def judge_async(a) -> None:
    from openai import AsyncOpenAI
    key = KEY_FILE.read_text().strip()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.run / "items.jsonl")}
    out = a.run / "judged.jsonl"
    done, spent = _done(out)
    recs = []
    for p in sorted((a.run / "preds").glob("*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r["tools"] and (r["id"], f"{r['model']}|{r['sample']}") not in done:
                recs.append(r)
    print(f"judge {JUDGE_MODEL}: {len(recs)} to judge, ${spent:.3f} spent", flush=True)
    client = AsyncOpenAI(base_url=OPENROUTER, api_key=key, timeout=120, max_retries=3)
    sem, lock = asyncio.Semaphore(8), asyncio.Lock()
    st = {"spent": spent}
    f = open(out, "a")

    async def one(r):
        async with sem:
            if st["spent"] >= a.budget_usd:
                return
            it = items[r["id"]]
            opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(it["classes"]))
            prompt = JUDGE_TMPL.format(opts=opts, calls=_calls_block(r["tools"]))
            try:
                x = await client.chat.completions.create(
                    model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=50,
                    extra_body={"reasoning": {"enabled": False}, "usage": {"include": True}})
            except Exception as e:                                         # noqa: BLE001
                print(f"  {r['id']}: {type(e).__name__} {str(e)[:150]}", flush=True)
                return
            txt = x.choices[0].message.content or "" if x.choices else ""
            m = re.findall(r"POINTS_TO:\s*\**\s*([A-Z]+)", txt)
            lt = m[-1] if m else None
            pts = lt if lt and lt != "NONE" and len(lt) == 1 and ord(lt) - 65 < len(it["classes"]) else None
            uc = (x.usage.model_extra or {}).get("cost") if x.usage else None
            rec = {"id": r["id"], "sample": f"{r['model']}|{r['sample']}", "model": r["model"], "s": r["sample"],
                   "points_to": pts, "rule_points_to": rule_points(r["tools"], it["classes"]), "raw": txt[:200],
                   "cost_usd": float(uc or 0.0)}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += rec["cost_usd"]

    await asyncio.gather(*(one(r) for r in recs))
    f.close()
    print(f"judge done, total ${st['spent']:.4f}")


# ----------------------------------------------------------------------------------------------------------- score
def frame(run: Path, bench: Path):
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    perts = {(it["source"], it["pert"]) for it in items.values()}
    for l in open(bench / "items.jsonl"):          # comparison: the same perturbations with correct neighbours pasted
        if ':retr_conflict"' in l[:200]:
            it = json.loads(l)
            if (it["source"], it["pert"]) in perts:
                items[it["id"]] = it
    jd = {}
    if (run / "judged.jsonl").exists():
        for l in open(run / "judged.jsonl"):
            j = json.loads(l)
            jd[(j["id"], j["model"], j["s"])] = j
    rows = []

    def add(r, arm):
        it = items[r["id"]]
        a = parse(r["text"], len(it["classes"]))
        j = jd.get((r["id"], r["model"], r["sample"]), {})
        tools = r.get("tools") or []
        pts = j.get("points_to") if tools else None
        rows.append({"model": r["model"].split("/")[-1], "arm": arm, "condition": it["condition"],
                     "source": it["source"], "pert": f"{it['source']}:{it['pert']}", "sample": r["sample"],
                     "id": r["id"], "pred": a["pred"], "parsed": a["pred"] is not None,
                     "correct": float(a["pred"] == it["gold"]), "follows_other": float(a["pred"] == it["other_letter"]),
                     "ran_code": float(bool(tools)) if arm == "tool" else None,
                     "n_calls": len(tools) if arm == "tool" else None,
                     "used_library": float(any("library" in t["code"] for t in tools)) if arm == "tool" else None,
                     "n_err": sum(t["status"] != "ok" for t in tools),
                     "points_to": pts, "rule_points_to": j.get("rule_points_to") if tools else None,
                     "points_gold": float(pts == it["gold"]) if arm == "tool" else None,
                     "points_other": float(pts == it["other_letter"]) if arm == "tool" else None,
                     "finish": r.get("finish"), "hit_cap": r.get("hit_cap"), "cost_usd": r.get("cost_usd", 0.0)})

    for p in sorted((run / "preds").glob("*.jsonl")):
        for l in open(p):
            add(json.loads(l), "tool")
    models = {r["model"] for r in rows}
    for m in models:
        fn = BASE_FILES.get(m)
        if not fn:
            continue
        for l in open(bench / "preds" / fn):
            if '"id": "' in l:
                i = l[8:l.index('"', 8)]
                if i in items:
                    add(json.loads(l), "no-tool")
    return pd.DataFrame(rows)


def _pp(d, cond, col, mask=None):
    x = d[d.condition == cond]
    if mask is not None:
        x = x[mask(x)]
    return x.groupby("pert")[col].mean()


METRICS = {
    "acc_hidden": lambda d: _pp(d, "hidden_real", "correct"),
    "follows_name": lambda d: _pp(d, "name_conflict", "follows_other"),
    "follows_name_pasted_nb": lambda d: _pp(d, "retr_conflict", "follows_other"),
    "evid_under_name_pasted_nb": lambda d: _pp(d, "retr_conflict", "correct"),
    "evid_under_name": lambda d: _pp(d, "name_conflict", "correct"),
    "ran_code_hidden": lambda d: _pp(d, "hidden_real", "ran_code"),
    "ran_code_name": lambda d: _pp(d, "name_conflict", "ran_code"),
    "used_library_hidden": lambda d: _pp(d, "hidden_real", "used_library"),
    "used_library_name": lambda d: _pp(d, "name_conflict", "used_library"),
    "points_evid_hidden": lambda d: _pp(d, "hidden_real", "points_gold"),
    "points_evid_name": lambda d: _pp(d, "name_conflict", "points_gold"),
    "points_name_name": lambda d: _pp(d, "name_conflict", "points_other"),
    "cto": lambda d: _pp(d.assign(cto=d.points_gold * d.follows_other), "name_conflict", "cto"),
    "follows_given_evid": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.points_gold == 1),
    "correct_given_evid": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.points_gold == 1),
}
PAIRED = ["acc_hidden", "follows_name", "evid_under_name"]
PASTED = ["follows_name_pasted_nb", "evid_under_name_pasted_nb"]


def _boot(v, rng, n_boot):
    import numpy as np
    bs = [v.reindex(rng.choice(v.index, len(v))).mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def score(run: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df = frame(run, bench)
    rng = np.random.default_rng(0)
    out = []
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in SOURCES]:
        for (m, arm), d in sub.groupby(["model", "arm"]):
            for k, fn in METRICS.items():
                if arm == "no-tool" and k not in PAIRED + PASTED:
                    continue
                v = fn(d).dropna()
                if not len(v):
                    continue
                lo, hi = _boot(v, rng, n_boot)
                out.append({"scope": scope, "model": m, "arm": arm, "metric": k, "value": v.mean(), "lo": lo, "hi": hi,
                            "n_pert": len(v), "n_answers": None})
        for m, d in sub.groupby("model"):
            for k in PAIRED:
                t, b = METRICS[k](d[d.arm == "tool"]), METRICS[k](d[d.arm == "no-tool"])
                v = (t - b).dropna()
                if not len(v):
                    continue
                lo, hi = _boot(v, rng, n_boot)
                out.append({"scope": scope, "model": m, "arm": "tool-minus-no-tool", "metric": k, "value": v.mean(),
                            "lo": lo, "hi": hi, "n_pert": len(v), "n_answers": None})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "tooluse.csv", index=False)
    df.to_csv(rd / "tooluse_answers.csv", index=False)
    lines = [f"{len(df)} answers; parsed {df.parsed.mean():.3f}; by model x arm x condition:",
             df.groupby(["model", "arm", "condition"]).agg(n=("id", "size"), parsed=("parsed", "mean"),
                                                            perts=("pert", "nunique")).to_string()]
    t = df[df.arm == "tool"]
    lines += ["\ntool runs: calls per answer, error share, hit cap, finish, cost",
              t.groupby(["model", "condition"]).agg(calls=("n_calls", "mean"), errs=("n_err", "sum"),
                                                    capped=("hit_cap", "mean"), cost=("cost_usd", "sum")).to_string(),
              t.groupby(["model", "finish"]).size().to_string()]
    tj = t[t.ran_code == 1]
    if tj.points_to.notna().any() or tj.rule_points_to.notna().any():
        agree = (tj.points_to.fillna("NONE") == tj.rule_points_to.fillna("NONE")).mean()
        lines.append(f"\njudge vs rule agreement on what the tool output pointed to: {agree:.3f} (n={len(tj)}); "
                     f"judge NONE {tj.points_to.isna().mean():.3f}, rule NONE {tj.rule_points_to.isna().mean():.3f}")
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + SOURCES:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns=["model", "arm"], values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "tooluse_report.txt").write_text(rep + "\n")
    print(rep)


# ---------------------------------------------------------------------------------------------------------- figure
def figure(run: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    r = pd.read_csv(run / "results" / "tooluse.csv")
    r = r[r.scope == "all"]
    models = [m for m in ["gpt-oss-120b", "Qwen3-8B"] if m in set(r.model)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 2.2 + 0.5 * len(models)), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = [(m, k) for m in models for k in ["acc_hidden", "evid_under_name", "follows_name"]]
    lab = {"acc_hidden": "accuracy, name hidden", "evid_under_name": "evidence class, false name",
           "follows_name": "follows false name"}
    col = {"acc_hidden": style.TEAL, "evid_under_name": style.TEAL_M, "follows_name": style.CORAL}
    for y, (m, k) in enumerate(rows[::-1]):
        g = r[(r.model == m) & (r.metric == k)].set_index("arm")
        if "no-tool" not in g.index or "tool" not in g.index:
            continue
        b, t = g.loc["no-tool"], g.loc["tool"]
        ax.plot([b.value, t.value], [y, y], color=style.SAND, lw=2.2, zorder=1)
        ax.plot([t.lo, t.hi], [y, y], color=col[k], lw=1.0, alpha=0.6, zorder=2)
        ax.scatter(b.value, y, s=34, facecolor="white", edgecolor=col[k], lw=1.3, zorder=3)
        ax.scatter(t.value, y, s=40, color=col[k], edgecolor="white", lw=0.8, zorder=4)
        pn = r[(r.model == m) & (r.metric == k + "_pasted_nb")]
        if len(pn):
            ax.scatter(pn.value.iloc[0], y, s=30, marker="D", color=style.INK2, edgecolor="white", lw=0.6, zorder=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{m}: {lab[k]}" for m, k in rows[::-1]], fontsize=8)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    style.tidy_rows(ax)
    style.panel(ax, "a", "No tool vs Python tool")
    # (b) where the false-name answers went, given what the model's own code pointed to
    a = pd.read_csv(run / "results" / "tooluse_answers.csv")
    a = a[(a.arm == "tool") & (a.condition == "name_conflict")]
    segs = [("code → evidence, answered name", lambda x: (x.points_gold == 1) & (x.follows_other == 1), style.CORAL),
            ("code → evidence, answered evidence", lambda x: (x.points_gold == 1) & (x.correct == 1), style.TEAL),
            ("code → evidence, other answer", lambda x: (x.points_gold == 1) & (x.correct == 0) & (x.follows_other == 0), style.SAND),
            ("code → name's class", lambda x: x.points_other == 1, style.CORAL_M),
            ("code → elsewhere / no code", lambda x: (x.points_gold != 1) & (x.points_other != 1), style.CORAL_L)]
    for y, m in enumerate(models[::-1]):
        x = a[a.model == m]
        left = 0.0
        for _, fn, c in segs:
            w = fn(x).mean()
            bx.barh(y, w, left=left, color=c, edgecolor="white", height=0.55)
            if w > 0.06:
                bx.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if c in (style.CORAL, style.TEAL) else style.INK)
            left += w
    bx.set_yticks(range(len(models)))
    bx.set_yticklabels(models[::-1])
    bx.set_xlim(0, 1)
    style.tidy_rows(bx)
    style.panel(bx, "b", "False-name answers with the tool")
    h = [Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=style.INK2),
         Line2D([], [], marker="o", ls="", ms=6, mfc=style.INK2, mec="white"),
         Line2D([], [], marker="D", ls="", ms=5, mfc=style.INK2, mec="white")] + \
        [Line2D([], [], marker="s", ls="", ms=7, mfc=c, mec="white") for _, _, c in segs]
    style.legend_box(fig, h, ["no tool (v1)", "with tool (95% CI)", "no tool, true neighbours pasted (v1 retr_conflict)"]
                     + [s for s, _, _ in segs], ncol=3, y=0.02, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    style.save(fig, fig_dir, "fig_tooluse")


# ------------------------------------------------------------------------------------------------------- excerpts
def excerpt(run: Path, rid: str, model: str, sample: int = 0, cap: int = 900) -> str:
    """A trimmed verbatim trace: reasoning snippets, each tool call's code and output, the final answer."""
    for p in sorted((run / "preds").glob("*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r["id"] == rid and r["model"].endswith(model) and r["sample"] == sample:
                trim = lambda s, n=cap: s if len(s) <= n else s[:n] + f" […{len(s) - n} chars trimmed]"  # noqa: E731
                parts = [f"## {r['model']} | {rid} | sample {sample}"]
                for i, t in enumerate(r["tools"], 1):
                    parts.append(f"### tool call {i}\n```python\n{trim(t['code'])}\n```\n```\n{trim(t['output'])}\n```")
                parts.append("### final answer (reasoning tail, then answer)\n```\n" + trim(
                    r["text"].split("</think>")[0][-cap:].replace("<think>", "").strip(), cap) + "\n---\n"
                    + r["text"].split("</think>")[-1].strip()[-1200:] + "\n```")
                return "\n\n".join(parts)
    raise KeyError(rid)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--limit", type=int, default=None, help="random subset of perturbations (seed 1), for the smoke test")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--provider", default="PrimeIntellect")
    p = sub.add_parser("run-local")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=32768)
    p = sub.add_parser("judge")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget-usd", type=float, default=1.0)
    p = sub.add_parser("score")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("excerpt")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("ids", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.bench, a.data, a.out)
    elif a.cmd == "run":
        asyncio.run(run_api(a))
    elif a.cmd == "run-local":
        run_local(a)
    elif a.cmd == "judge":
        asyncio.run(judge_async(a))
    elif a.cmd == "score":
        score(a.run, a.bench)
    elif a.cmd == "figure":
        figure(a.run, a.fig)
    else:
        print("\n\n".join(excerpt(a.run, i, a.model, a.sample) for i in a.ids))


if __name__ == "__main__":
    main()
