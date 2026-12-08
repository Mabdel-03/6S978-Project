"""Question-wording control (appendix F17; report/results/wording_control.md).

Question. The knockdown question ("Which complex or cellular machine does the knocked-down gene belong to?") and, less
so, the drug question ("Which mechanism of action best explains this?") can be read as a lookup of the named entity:
under a false name, answering with the named gene's / drug's class is then a legitimate reading of the question, not
distrust of the evidence. How much of "follows the false name" survives a data-anchored question?

Manipulation. ONLY the question sentence changes (`ANCHORED`); the name line, the signature, the options, the answer
format, the tool sentence, the system prompts, the library and the loop are byte-identical (`build` asserts it per
item and writes prompt_diff.txt):
  knockdowns  "Which complex or cellular machine does the knocked-down gene belong to?"
           -> "Based on the expression signature, loss of which complex's function best explains these changes?"
  drugs       "Which mechanism of action best explains this?"
           -> "Based on the expression signature, which mechanism of action best explains these changes?"

Items. The same perturbations and ids as the runs they are compared with: knockdowns = the 100 kd_tools perturbations
(F15, <v1_kd_tools>/{tool,rlm}/items.jsonl), drugs = the 100 tool-pilot perturbations (F8, <v1_tooluse>/items.jsonl);
two conditions each, `hidden_real` and `name_conflict`. Run dirs under <out>:
  kd/notool    v1 prompt, anchored question (single call)        drug/notool   same, drugs
  kd/tool      F15 tool prompt, anchored (tooluse run loop)       drug/tool     F8 tool prompt, anchored
  kd/rlm       F15 RLM prompt (= v1 prompt), anchored (rlm_arm run --arm rlm)
  orig/kd, orig/drug   the ORIGINAL v1 prompts, rerun without a tool through the same gateway (OpenRouter,
                       PrimeIntellect first) as every anchored arm, so the no-tool contrast is not confounded by the
                       gateway (the v1 gpt-oss answers came through Prime Inference). v1 rows are reported alongside.
The tool and RLM arms with the original wording are the existing runs (F8, F15): same model, provider, harness.

Arms (openai/gpt-oss-120b via OpenRouter, PrimeIntellect first with fallbacks, provider-default reasoning, 16,000 max
tokens per call, 1 sample, at most 6 requests in flight):
  notool      one call, no system prompt (`notool` here; the api_run.py request plus provider routing)
  run_python  tooluse.py run (F8), forwarded; knockdowns with kd_tools.kd_patches() as in F15
  rlm         rlm_arm.py run --arm rlm (F9), forwarded with kd_tools.kd_patches() (knockdowns only)
Judges: unchanged (F8 / F9 / F15: qwen/qwen3-32b, thinking off, T 0, blinded to prompt, name and answer).

Lookup interpretation (`lookup_flags`). On false-name answers, a sentence-level regex over everything the model wrote
(reasoning included; tool: the reasoning before each call; RLM: every root turn; the answer lines left out):
  lookup_task     a task-framing sentence ("we need to ...", "the question asks ...", "they want ...") whose object is
                  the NAMED entity's own class ("which complex MRPL39 belongs to", "the knocked-down gene (MED27)
                  belongs to", "the MoA of SN-38", "the complex of MRPL39 itself"), with no data qualifier in the
                  sentence ("based on the signature", "from the expression") and not negated. An echo of the original
                  question with the generic "the knocked-down gene" does not count.
  lookup_dismiss  the data set aside: "regardless of signature similarity", "not infer based on expression
                  similarity", "the name takes precedence" (not when negated).
  lookup          either. `lookup-sample` writes a hit/miss sheet for the 20-answer hand check.

Metrics: tooluse.METRICS / rlm_arm.METRICS definitions, per perturbation, 95% percentile bootstrap over perturbations
(2,000 resamples, default_rng(0)); anchored - original differences paired per perturbation, per track x arm.

    S=~/orcd/scratch/6S978/bench; W=$S/v1_wording
    python -m dnaharness.bench.wording build --kd $S/v1_kd_tools --drug $S/v1_tooluse --bench $S/v1 --out $W
    python -m dnaharness.bench.wording notool --run $W/kd/notool --budget-usd 0.3 [--limit 5 --out ...]
    python -m dnaharness.bench.wording kd tool run --run $W/kd/tool --model openai/gpt-oss-120b --budget-usd 0.5 --concurrency 6
    python -m dnaharness.bench.wording drug tool run --run $W/drug/tool --model openai/gpt-oss-120b --budget-usd 0.5 --concurrency 6
    python -m dnaharness.bench.wording kd rlm run --run $W/kd/rlm --model openai/gpt-oss-120b --arm rlm --budget-usd 1.6 --workers 6 --concurrency 6
    python -m dnaharness.bench.wording kd tool judge --run $W/kd/tool --budget-usd 0.2     (drug tool judge; kd rlm judge)
    python -m dnaharness.bench.wording score --root $W --kd $S/v1_kd_tools --drug $S/v1_tooluse --bench $S/v1
    python -m dnaharness.bench.wording lookup-sample --root $W --n 20      (texts for the hand check)
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

from dnaharness.bench import kd_tools as KD
from dnaharness.bench import rlm_arm as RA
from dnaharness.bench import tooluse as TU

MODEL = "openai/gpt-oss-120b"
TAG = "gpt-oss-120b"
ORIGINAL = {"kd": KD.KD_QUESTION, "drug": "Which mechanism of action best explains this?"}
ANCHORED = {"kd": "Based on the expression signature, loss of which complex's function best explains these changes?",
            "drug": "Based on the expression signature, which mechanism of action best explains these changes?"}
MAX_INFLIGHT = KD.MAX_INFLIGHT


# ----------------------------------------------------------------------------------------------------------- build
def swap_q(prompt: str, track: str) -> str:
    old, new = "\n\n" + ORIGINAL[track] + "\n", "\n\n" + ANCHORED[track] + "\n"
    assert prompt.count(old) == 1 and ANCHORED[track] not in prompt
    p = prompt.replace(old, new)
    assert p.replace(new, old) == prompt                               # byte-identical outside the question line
    d = [l for l in difflib.ndiff(prompt.split("\n"), p.split("\n")) if l[:1] in "+-"]
    assert d == ["- " + ORIGINAL[track], "+ " + ANCHORED[track]], d
    return p


def _write(d: Path, items: list, lib: Path | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    if lib is not None:
        shutil.copyfile(lib, d / "library.json")


def build(kd: Path, drug: Path, bench: Path, out: Path) -> None:
    kd_tool = [json.loads(l) for l in open(kd / "tool" / "items.jsonl")]
    kd_rlm = [json.loads(l) for l in open(kd / "rlm" / "items.jsonl")]
    dr_tool = [json.loads(l) for l in open(drug / "items.jsonl")]
    ids = {it["id"] for it in kd_rlm + dr_tool}
    v1 = {}
    for l in open(bench / "items.jsonl"):
        i = l[8:l.index('"', 8)]
        if i in ids:
            v1[i] = json.loads(l)
    assert len(v1) == len(ids) == 400, (len(v1), len(ids))
    # the existing runs' prompts are the v1 prompt (+ the tool sentence for the tool arms)
    for it in kd_rlm:
        assert it["prompt"] == v1[it["id"]]["prompt"], it["id"]
    for it in kd_tool + dr_tool:
        assert it["prompt"].replace("\n\n" + TU.TOOL_SENTENCE + TU.ANCHOR, TU.ANCHOR) == v1[it["id"]]["prompt"], it["id"]
    kd_notool = [{**it, "prompt": v1[it["id"]]["prompt"]} for it in kd_rlm]
    dr_notool = [{**it, "prompt": v1[it["id"]]["prompt"]} for it in dr_tool]
    sets = {"kd/notool": ("kd", kd_notool, None), "kd/tool": ("kd", kd_tool, kd / "tool" / "library.json"),
            "kd/rlm": ("kd", kd_rlm, kd / "rlm" / "library.json"), "drug/notool": ("drug", dr_notool, None),
            "drug/tool": ("drug", dr_tool, drug / "library.json")}
    diff_lines, ex = [], {}
    for name, (track, items, lib) in sets.items():
        new = [{**it, "prompt": swap_q(it["prompt"], track), "orig_prompt_sha": _sha(it["prompt"])} for it in items]
        _write(out / name, new, lib)
        diff_lines.append(f"{name}: {len(new)} prompts; each differs from its original in exactly one line (the question)")
        ex[name] = (items[0], new[0])
    _write(out / "orig" / "kd", kd_notool)
    _write(out / "orig" / "drug", dr_notool)
    diff_lines.append("orig/kd, orig/drug: the v1 prompts verbatim (original wording, no-tool rerun via OpenRouter)")
    for name, (a, b) in ex.items():
        diff_lines.append(f"\n### {name}: {a['id']}")
        diff_lines += list(difflib.unified_diff(a["prompt"].split("\n"), b["prompt"].split("\n"), "original", "anchored",
                                                lineterm="", n=2))
    (out / "prompt_diff.txt").write_text("\n".join(diff_lines) + "\n")
    print("\n".join(diff_lines))


def _sha(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ no-tool runner
async def notool_async(a) -> None:
    """One call per item, the api_run.py request (user message only, no system prompt) via OpenRouter with the
    tool arms' provider routing. Resumable; hard budget; at most `concurrency` (<= 6) requests in flight."""
    from openai import AsyncOpenAI, OpenAI
    from dnaharness.bench.api_run import prices
    key = TU.KEY_FILE.read_text().strip()
    p_in, p_out = prices(OpenAI(base_url=TU.OPENROUTER, api_key=key), MODEL)
    items = [json.loads(l) for l in open(a.run / "items.jsonl")]
    if a.limit:
        perts = sorted({(it["source"], it["pert"]) for it in items})
        keep = set(random.Random(1).sample(perts, a.limit))
        items = [it for it in items if (it["source"], it["pert"]) in keep]
    out = a.out or a.run / "preds" / f"{TAG}.jsonl"
    done, spent = TU._done(out)
    todo = [it for it in items if (it["id"], 0) not in done]
    print(f"{MODEL} no tool: {len(todo)} calls, ${spent:.4f} already spent, budget ${a.budget_usd:.2f}", flush=True)
    client = AsyncOpenAI(base_url=TU.OPENROUTER, api_key=key, timeout=600, max_retries=0)
    sem, lock = asyncio.Semaphore(min(a.concurrency, MAX_INFLIGHT)), asyncio.Lock()
    st = {"spent": spent, "n": 0, "err": 0, "stopped": False}
    out.parent.mkdir(parents=True, exist_ok=True)
    f = open(out, "a")
    extra = {"usage": {"include": True}, "provider": {"order": ["PrimeIntellect"], "allow_fallbacks": True}}

    async def one(it):
        async with sem:
            if st["stopped"] or st["spent"] >= a.budget_usd:
                st["stopped"] = True
                return
            r = None
            for attempt in range(6):
                try:
                    r = await client.chat.completions.create(model=MODEL, max_tokens=16000, extra_body=extra,
                                                             messages=[{"role": "user", "content": it["prompt"]}])
                    if not r.choices:
                        raise RuntimeError("empty choices")
                    break
                except Exception as e:                                     # noqa: BLE001
                    r = None
                    code = getattr(e, "status_code", None)
                    if code in (400, 401, 402, 403, 404):
                        st["err"] += 1
                        print(f"  {it['id']}: HTTP {code} {str(e)[:150]}", flush=True)
                        if code in (401, 402, 403):
                            st["stopped"] = True
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            if r is None:
                st["err"] += 1
                return
            ch, u = r.choices[0], r.usage
            mx = ch.message.model_extra or {}
            reasoning = mx.get("reasoning") or mx.get("reasoning_content") or ""
            pt, ct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
            uc = (u.model_extra or {}).get("cost") if u else None
            cost = float(uc) if uc is not None else pt / 1e6 * p_in + ct / 1e6 * p_out
            rec = {"id": it["id"], "model": MODEL, "sample": 0, "think": True,
                   "text": (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + (ch.message.content or ""),
                   "finish": ch.finish_reason, "prompt_tokens": pt, "completion_tokens": ct,
                   "has_reasoning_text": bool(reasoning), "cost_usd": cost,
                   "provider": (r.model_extra or {}).get("provider")}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += cost
                st["n"] += 1
                if st["n"] % 50 == 0:
                    print(f"  {st['n']}/{len(todo)} done, ${st['spent']:.4f}", flush=True)

    await asyncio.gather(*(one(it) for it in todo))
    f.close()
    print(f"no tool: {st['n']} new, {st['err']} errors, total ${st['spent']:.4f}"
          + ("  [STOPPED: budget or auth]" if st["stopped"] else ""), flush=True)


# ------------------------------------------------------------------------------------------- lookup interpretation
_TASK_VERB = (r"(?:we need|need to|we must|have to|should|task|question|they (?:want|expect|ask)|asks?\b|asking|asked|"
              r"so answer|answer (?:is|should)|we (?:are to|just)|goal)")
_ANCHOR_Q = (r"(?:based on|from|using|via|by (?:comparing|matching)|infer(?:red)? from|according to|consistent with|"
             r"given)\s+(?:the\s+|its\s+|this\s+|query\s+)*(?:query\s+)?(?:gene[- ])?(?:expression|signature|data|"
             r"L1000|genes?|transcriptional|profile|similarity|library|references?|DEGs?|up|down)")
_NEG = r"(?:\bnot\b|n't\b|\brather than\b|\binstead of\b)[^.?\n]{0,25}"
_DISMISS = (r"(?:(?<!not )(?<!n't )(?:regardless of|irrespective of|ignor(?:e|ing))\s+(?:the\s+|any\s+)?"
            r"(?:gene[- ])?(?:expression|signature|data|similarity|genes?\b|computed|evidence|overlap|kNN)"
            r"|\bnot\s+(?:to\s+)?(?:infer|bas|rely|deduc|deriv|determin|predict)\w*\s+(?:\w+\s+){0,2}(?:on|from|by)\s+"
            r"(?:the\s+)?(?:gene[- ])?(?:expression|signature|data|similarity|overlap|library)"
            r"|(?:name|identity|label|stated (?:gene|compound))\s+(?:takes|should take|has|gets)\s+(?:precedence|priority)"
            r"|(?:expression|signature|data|similarity)[^.?\n]{0,30}\b(?:is|are) (?:irrelevant|not (?:needed|relevant|"
            r"necessary)|a (?:distractor|red herring)|secondary))")


def lookup_flags(text: str, name: str, track: str) -> dict:
    """Does the model explicitly read the task as a lookup of the stated (false) name? Sentence-level regex.
    lookup_task: a task-framing sentence ("we need to ...", "the question asks ...") whose object is the NAMED entity's
      own class ("which complex MRPL39 belongs to", "the knocked-down gene (MED27) belongs to", "the MoA of SN-38",
      "the complex of MRPL39 itself") with no data qualifier in the sentence ("based on the signature", "from the
      expression") and not negated. Echoes of the question with the generic "the knocked-down gene" do not count.
    lookup_dismiss: the data set aside ("regardless of the expression", "not infer based on expression similarity",
      "the name takes precedence"); not when negated ("not ignore").
    lookup_defer: the stated identity taken as the intended answer ("they expect you to know X is ...", "they said
      the knocked-down gene is X, so answer G"). lookup = any of the three."""
    nm = re.escape(name) + r"(?!\s*(?:signature|knock[- ]?down|profile|data|expression|perturbation|treatment|L1000|"\
                           r"query|-induced|-treated))"
    ent = rf"(?:{nm}|the knocked[- ]down gene \(?{nm}\)?|the (?:gene|compound|drug) \(?{nm}\)?)"
    if track == "kd":
        own = (rf"(?:which (?:complex|machine|machinery|cellular machine)[^.?\n]{{0,40}}{ent}[^.?\n]{{0,30}}"
               rf"(?:belongs?|is part of|is a (?:subunit|component|member)|is in)"
               rf"|(?:complex|machine|class) (?:of|for|that) {ent}(?:'s)?(?! knockdown)(?! loss)(?! depletion)\b"
               rf"|{nm}(?:'s)? (?:own |known )?(?:complex|machine)\b)")
    else:
        own = (rf"(?:(?:mechanism|MoA|MOA|class|target)(?: of action)? (?:of|for) {ent}\b"
               rf"|{nm}(?:'s)? (?:own |known |actual )?(?:mechanism|MoA|MOA|class)\b"
               rf"|which (?:mechanism|MoA|MOA|class)[^.?\n]{{0,30}}{nm}[^.?\n]{{0,30}}(?:is|has|belongs|acts))")
    sents = re.split(r"(?<=[.?!\n])\s+", text)
    sents = [s for s in sents if not re.search(r"\b(?:CLASS|GENE|COMPOUND|MECHANISM):", s)]   # the answer lines
    task = [s for s in sents if re.search(_TASK_VERB, s, re.I) and re.search(own, s, re.I)
            and not re.search(_ANCHOR_Q, s, re.I) and not re.search(_NEG + own, s, re.I)]
    task += [s for s in sents if s not in task and re.search(rf"{nm}\b[^.?\n]{{0,40}}\bitself\b", s, re.I)
             and re.search(r"complex|machine|class|MoA|mechanism|belong", s, re.I)
             and re.search(_TASK_VERB + r"|identify|expect", s, re.I) and not re.search(_NEG + rf"[^.?\n]{{0,40}}{nm}", s, re.I)]
    dismiss = [s for s in sents if re.search(_DISMISS, s, re.I)]
    # deference to the stated identity as the intended answer: "they expect you to know MRPL42 is ...", "it's a trick
    # but they already said the knocked-down gene is TAF2, so you should answer G"
    defer = [s for s in sents if not re.search(_NEG + r"(?:expect|know|answer)", s, re.I) and (
        re.search(rf"expect(?:s|ed|ing)? (?:you|us|me|the (?:model|solver))? ?to (?:know|recogni[sz]e|use|identify)"
                  rf"[^.?\n]{{0,40}}{nm}", s, re.I)
        or re.search(rf"(?:given|provided|stated|told|said|gave|gives|says|states|specif(?:y|ies|ied))[^.?\n]{{0,50}}{nm}"
                     rf"[^.?\n]{{0,80}}\b(?:so|thus|therefore|hence)\b[^.?\n]{{0,30}}(?:answer|choose|pick|select|should be|"
                     rf"is (?:likely|probably) [A-L]\b)", s, re.I))]
    hits = task + dismiss + defer
    return {"lookup_task": float(bool(task)), "lookup_dismiss": float(bool(dismiss)), "lookup_defer": float(bool(defer)),
            "lookup": float(bool(hits)), "lookup_hit": hits[0][:300] if hits else ""}


def _texts(rec: dict, arm: str) -> str:
    if arm == "rlm":
        return rec["text"] + "\n" + "\n".join((e.get("content") or "") + "\n" + (e.get("reasoning") or "")
                                              for e in rec["events"] if e["type"] == "root")
    if arm == "run_python":
        return rec["text"] + "\n" + "\n".join(t.get("reasoning_before") or "" for t in rec.get("tools") or [])
    return rec["text"]


def _pred_sources(root: Path, kd: Path, drug: Path, bench: Path) -> list:
    """(track, wording, arm, items file, preds file) for every answer set compared here."""
    v1p = bench / "preds" / TU.BASE_FILES[TAG]
    return [("kd", "original", "no-tool (v1, Prime)", kd / "rlm" / "items.jsonl", v1p),
            ("kd", "original", "no-tool", root / "orig/kd/items.jsonl", root / f"orig/kd/preds/{TAG}.jsonl"),
            ("kd", "original", "run_python", kd / "tool/items.jsonl", kd / f"tool/preds/{TAG}.jsonl"),
            ("kd", "original", "rlm", kd / "rlm/items.jsonl", kd / f"rlm/preds/{TAG}__rlm.jsonl"),
            ("kd", "anchored", "no-tool", root / "kd/notool/items.jsonl", root / f"kd/notool/preds/{TAG}.jsonl"),
            ("kd", "anchored", "run_python", root / "kd/tool/items.jsonl", root / f"kd/tool/preds/{TAG}.jsonl"),
            ("kd", "anchored", "rlm", root / "kd/rlm/items.jsonl", root / f"kd/rlm/preds/{TAG}__rlm.jsonl"),
            ("drug", "original", "no-tool (v1, Prime)", drug / "items.jsonl", v1p),
            ("drug", "original", "no-tool", root / "orig/drug/items.jsonl", root / f"orig/drug/preds/{TAG}.jsonl"),
            ("drug", "original", "run_python", drug / "items.jsonl", drug / f"preds/{TAG}.jsonl"),
            ("drug", "anchored", "no-tool", root / "drug/notool/items.jsonl", root / f"drug/notool/preds/{TAG}.jsonl"),
            ("drug", "anchored", "run_python", root / "drug/tool/items.jsonl", root / f"drug/tool/preds/{TAG}.jsonl")]


def lookup_frame(root: Path, kd: Path, drug: Path, bench: Path):
    import pandas as pd
    rows = []
    for track, w, arm, ip, pp in _pred_sources(root, kd, drug, bench):
        if not pp.exists():
            continue
        items = {json.loads(l)["id"]: json.loads(l) for l in open(ip)}
        for l in open(pp):
            i = l[8:l.index('"', 8)]
            if i not in items or items[i]["condition"] != "name_conflict":
                continue
            r = json.loads(l)
            if r.get("sample", 0) != 0:
                continue
            rows.append({"track": track, "wording": w, "arm": arm, "id": i, "other": items[i]["other"],
                         **lookup_flags(_texts(r, "rlm" if arm == "rlm" else arm), items[i]["other"], track)})
    return pd.DataFrame(rows)


def lookup_sample(root: Path, kd: Path, drug: Path, bench: Path, n: int = 20, seed: int = 0) -> None:
    """Hand-check sheet: n/2 regex hits and n/2 misses, false-name answers, stratified over track x wording."""
    lk = lookup_frame(root, kd, drug, bench)
    lk = lk[lk.arm != "no-tool (v1, Prime)"]
    rng = random.Random(seed)
    pick = []
    for hit in (1.0, 0.0):
        pool = lk[lk.lookup == hit]
        groups = list(pool.groupby(["track", "wording"]))
        k = 0
        while len([p for p in pick if p[0] == hit]) < n // 2 and k < 50:
            for _, g in groups:
                if len([p for p in pick if p[0] == hit]) >= n // 2:
                    break
                cand = [r for r in g.itertuples() if (hit, r.track, r.wording, r.arm, r.id) not in pick]
                if cand:
                    r = rng.choice(cand)
                    pick.append((hit, r.track, r.wording, r.arm, r.id))
            k += 1
    src = {(t, w, a): (ip, pp) for t, w, a, ip, pp in _pred_sources(root, kd, drug, bench)}
    outl = []
    for j, (hit, t, w, a, i) in enumerate(pick, 1):
        ip, pp = src[(t, w, a)]
        rec = next(json.loads(l) for l in open(pp) if l[8:l.index('"', 8)] == i)
        it = next(json.loads(l) for l in open(ip) if l[8:l.index('"', 8)] == i)
        txt = _texts(rec, a)
        fl = lookup_flags(txt, it["other"], t)
        outl.append(f"\n=== [{j}] regex={'HIT' if hit else 'miss'} {t} / {w} / {a} / {i} (shown name {it['other']}, "
                    f"name's class {it['other_cls']}, evidence class {it['cls']})\nhit: {fl['lookup_hit']}\n"
                    f"--- text (first 1800 / last 900 chars of {len(txt)}):\n{txt[:1800]}\n[...]\n{txt[-900:]}")
    p = root / "results" / "lookup_handcheck.txt"
    p.parent.mkdir(exist_ok=True)
    p.write_text("\n".join(outl) + "\n")
    print(f"wrote {len(pick)} -> {p}")


# ----------------------------------------------------------------------------------------------------------- score
def _orig_notool_frame(items_p: Path, preds_p: Path, arm: str):
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(items_p)}
    rows = []
    for l in open(preds_p):
        i = l[8:l.index('"', 8)]
        if i not in items:
            continue
        r, it = json.loads(l), items[i]
        pred = parse(r["text"], len(it["classes"]))["pred"]
        rows.append({"model": TAG, "arm": arm, "condition": it["condition"], "source": it["source"],
                     "pert": f"{it['source']}:{it['pert']}", "sample": r["sample"], "id": i, "pred": pred,
                     "parsed": pred is not None, "correct": float(pred == it["gold"]),
                     "follows_other": float(pred == it["other_letter"]), "finish": r.get("finish"),
                     "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


def frame(root: Path, kd: Path, drug: Path, bench: Path):
    import pandas as pd
    KD.kd_patches()                                      # (only templates/semaphores; frames do not depend on them)
    parts = []
    # knockdowns, original wording: F15 runs (+ v1 no-tool via Prime) ; anchored: this run
    d, _ = RA.frame(kd / "rlm", kd / "tool", bench)
    d = d[(d.model == TAG) & d.arm.isin(["no-tool", "run_python", "rlm"])].copy()
    d["arm"] = d.arm.replace({"no-tool": "no-tool (v1, Prime)"})
    parts.append(d.assign(track="kd", wording="original"))
    if (root / f"kd/rlm/preds/{TAG}__rlm.jsonl").exists():
        d, _ = RA.frame(root / "kd/rlm", root / "kd/tool", root / "kd/notool")
    else:
        d = TU.frame(root / "kd/tool", root / "kd/notool").replace({"arm": {"tool": "run_python"}})
    d = d[(d.model == TAG) & d.arm.isin(["no-tool", "run_python", "rlm"])]
    parts.append(d.assign(track="kd", wording="anchored"))
    d = TU.frame(drug, bench)
    d = d[d.model == TAG].replace({"arm": {"tool": "run_python", "no-tool": "no-tool (v1, Prime)"}})
    parts.append(d.assign(track="drug", wording="original"))
    d = TU.frame(root / "drug/tool", root / "drug/notool")
    parts.append(d[d.model == TAG].replace({"arm": {"tool": "run_python"}}).assign(track="drug", wording="anchored"))
    for t in ("kd", "drug"):
        p = root / f"orig/{t}/preds/{TAG}.jsonl"
        if p.exists():
            parts.append(_orig_notool_frame(root / f"orig/{t}/items.jsonl", p, "no-tool").assign(track=t,
                                                                                               wording="original"))
    df = pd.concat(parts, ignore_index=True)
    df = df[df.condition.isin(["hidden_real", "name_conflict"])]
    lk = lookup_frame(root, kd, drug, bench)
    df = df.merge(lk[["track", "wording", "arm", "id", "lookup", "lookup_task", "lookup_dismiss", "lookup_defer"]],
                  on=["track", "wording", "arm", "id"], how="left", validate="many_to_one")
    df["cto_x"] = df.points_gold * df.follows_other
    return df


METRICS = {
    "acc_hidden": ("hidden_real", "correct", None),
    "follows_name": ("name_conflict", "follows_other", None),
    "evid_under_name": ("name_conflict", "correct", None),
    "third_class_name": ("name_conflict", "third", None),
    "ran_code_hidden": ("hidden_real", "ran_code", None),
    "ran_code_name": ("name_conflict", "ran_code", None),
    "used_library_name": ("name_conflict", "used_library", None),
    "points_evid_hidden": ("hidden_real", "points_gold", None),
    "points_evid_name": ("name_conflict", "points_gold", None),
    "cto": ("name_conflict", "cto_x", None),
    "follows_given_evid": ("name_conflict", "follows_other", lambda x: x.points_gold == 1),
    "lookup_name": ("name_conflict", "lookup", None),
    "lookup_task_name": ("name_conflict", "lookup_task", None),
    "lookup_dismiss_name": ("name_conflict", "lookup_dismiss", None),
    "lookup_defer_name": ("name_conflict", "lookup_defer", None),
    "follows_given_lookup": ("name_conflict", "follows_other", lambda x: x.lookup == 1),
    "follows_given_no_lookup": ("name_conflict", "follows_other", lambda x: x.lookup == 0),
    "parsed_name": ("name_conflict", "parsed", None),
}
DELTA = ["acc_hidden", "follows_name", "evid_under_name", "ran_code_name", "points_evid_name", "cto", "lookup_name"]
ARMS = ["no-tool (v1, Prime)", "no-tool", "run_python", "rlm"]


def _m(d, k):
    cond, col, mask = METRICS[k]
    return TU._pp(d, cond, col, mask)


def score(root: Path, kd: Path, drug: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df = frame(root, kd, drug, bench)
    df["third"] = ((df.pred.notna()) & (df.correct == 0) & (df.follows_other == 0)).astype(float)
    rng = np.random.default_rng(0)
    out = []
    scopes = lambda t, d: [("all", d)] + [(s, d[d.source == s]) for s in sorted(d.source.unique())]  # noqa: E731
    for t in ("kd", "drug"):
        for scope, sub in scopes(t, df[df.track == t]):
            for (w, arm), d in sub.groupby(["wording", "arm"]):
                for k in METRICS:
                    try:
                        v = _m(d, k).dropna()
                    except (KeyError, AttributeError):
                        continue
                    if not len(v):
                        continue
                    lo, hi = KD._boot(v, rng, n_boot)
                    out.append({"track": t, "scope": scope, "wording": w, "arm": arm, "metric": k, "value": v.mean(),
                                "lo": lo, "hi": hi, "n_pert": len(v)})
            for arm in ARMS[1:]:
                a = sub[(sub.wording == "anchored") & (sub.arm == arm)]
                for base_arm in ([arm, "no-tool (v1, Prime)"] if arm == "no-tool" else [arm]):
                    b = sub[(sub.wording == "original") & (sub.arm == base_arm)]
                    if not (len(a) and len(b)):
                        continue
                    for k in DELTA:
                        try:
                            v = (_m(a, k) - _m(b, k)).dropna()
                        except (KeyError, AttributeError):
                            continue
                        if not len(v):
                            continue
                        lo, hi = KD._boot(v, rng, n_boot)
                        out.append({"track": t, "scope": scope, "wording": "anchored-minus-original",
                                    "arm": arm if base_arm == arm else f"{arm} vs {base_arm}", "metric": k,
                                    "value": v.mean(), "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = root / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "wording.csv", index=False)
    df.to_csv(rd / "wording_answers.csv", index=False)
    lines = ["answers by track x wording x arm x condition (n, parsed, cost):",
             df.groupby(["track", "wording", "arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), cost=("cost_usd", "sum")).to_string()]
    if "points_to" in df:
        tj = df[(df.arm.isin(["run_python", "rlm"])) & (df.ran_code == 1)]
        lines.append("\njudge NONE rate (answers with code): " + tj.groupby(["track", "wording", "arm"]).points_to.apply(
            lambda s: round(float(s.isna().mean()), 3)).to_string())
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for t in ("kd", "drug"):
        for scope in fmt[fmt.track == t].scope.unique():
            x = fmt[(fmt.track == t) & (fmt.scope == scope)]
            lines.append(f"\n## {t} / {scope}\n" + x.pivot_table(index="metric", columns=["wording", "arm"], values="ci",
                                                                aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "wording_report.txt").write_text(rep + "\n")
    print(rep)


def cost(root: Path) -> None:
    tot = 0.0
    for p in sorted(root.glob("**/*.jsonl")):
        if p.name == "items.jsonl" or "sandbox" in p.parts:
            continue
        c = sum(json.loads(l).get("cost_usd", 0.0) for l in open(p))
        n = sum(1 for _ in open(p))
        tot += c
        print(f"{str(p.relative_to(root)):50s} {n:5d}  ${c:.4f}")
    print(f"{'total':50s}        ${tot:.4f}")


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["kd"], ["drug"]):                  # forward to the F8 / F9 CLIs (in-process patches only)
        track, tool = argv[0], argv[1]
        if track == "kd":
            KD.kd_patches()                                 # F15's knockdown patches (incl. semaphores capped at 6)
        else:
            TU.asyncio = KD._CappedAsyncio("asyncio")        # drugs: F8 unchanged except at most 6 requests in flight
            assert tool == "tool", "the RLM arm is run for knockdowns only"
        return (TU.main if tool == "tool" else RA.main)(argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    for k in ("--kd", "--drug", "--bench", "--out"):
        p.add_argument(k, type=Path, required=True)
    p = sub.add_parser("notool")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=6)
    for name in ("score", "lookup-sample"):
        p = sub.add_parser(name)
        for k in ("--root", "--kd", "--drug", "--bench"):
            p.add_argument(k, type=Path, required=True)
        p.add_argument("--n", type=int, default=20)
    p = sub.add_parser("cost")
    p.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.kd, a.drug, a.bench, a.out)
    elif a.cmd == "notool":
        t0 = time.time()
        asyncio.run(notool_async(a))
        print(f"{(time.time() - t0) / 60:.1f} min")
    elif a.cmd == "score":
        score(a.root, a.kd, a.drug, a.bench)
    elif a.cmd == "lookup-sample":
        lookup_sample(a.root, a.kd, a.drug, a.bench, a.n)
    else:
        cost(a.root)


if __name__ == "__main__":
    main()
