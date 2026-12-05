"""Teacher Harbor jobs -> matched SFT datasets (coding-trajectory, RLM-trajectory, task-answer control).

Pipeline (RLM paper v3 recipe, adapted):
  1. success filter: correct (incl. protocol requirement, e.g. a real child call), status ok, >1 turn
  2. keep only tasks solved by BOTH teachers (removes the selection bias of the RLM teacher with a weak
     child succeeding mostly on easy tasks); one trajectory (lowest attempt) per task and arm
  3. one SFT sample per ROOT turn: prompt = the exact request messages the root saw (history already
     without earlier thinking, as at inference), completion = "<think>{reasoning}</think>\\n\\n{content}"
     of that turn; samples whose prompt exceeds --max-prompt-chars are dropped
  4. match the coding and RLM sets on unique tasks (by construction) and on total completion tokens
     (random drop from the larger set, seeded, to within --token-tol)
  5. task-answer control on the SAME tasks: question + serialized inputs -> final answer only
Requires the teacher jobs to be run with `serve.log_messages: true`.

VEP recursion study (2026-11-24) options:
  --panel-f1 F       a vep_panel trial succeeds when its answer is valid and its set F1 >= F (exact set match is
                     ~1% even for the 32B teacher, so the strict `correct` would keep almost nothing)
  --rlm-require / --coding-require child_dna|child_format|fm|any
                     the kept trajectory must show the behaviour being taught: >= 1 helper call carrying DNA
                     handles (child_dna) or >= 1 evo2_score() call (fm). child_format additionally requires EVERY
                     helper call to be the helper's trained format: exactly two handles followed by one of the
                     task's own per-variant questions (Stage 6: ~30% of the 32B root's helper calls paraphrased the
                     question, and the narrowly trained helper then answers "pathogenic" 69-100% of the time)
  --match-on item    match the two teachers on the underlying item (panel_id, else row_id) instead of the
                     task name, so the coding teacher can run the raw interface and the RLM teacher native_raw
  --max-tokens N     drop samples whose chat-rendered prompt + completion exceeds N tokens (the student's
                     max_length; TRL would otherwise truncate the completion)

    python -m dnaharness.sft.export --coding <jobs>/sft_teacher_coding --rlm <jobs>/sft_teacher_rlm \
        --student bioreason-1.7b --out <root>/sft_data/bioreason-1.7b
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dnaharness import config
from dnaharness.analysis.collect import collect_job, load_gateway_calls


def _calls_by_trial(job: Path) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = defaultdict(list)
    for c in load_gateway_calls(job):
        if c.get("route") == "root" and c.get("status") == 200:
            out[c["trial"]].append(c)
    for v in out.values():
        v.sort(key=lambda c: c["call_idx"])
    return out


_HANDLE = re.compile(r"<DNA:[0-9a-f]{16}>")


def _text(content) -> str:
    if isinstance(content, list):            # OpenAI content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def child_format_ok(job: Path, rows: pd.DataFrame) -> set:
    """Trial names (of `rows`, collected from `job`) whose every helper call is the trained format: two DNA handles
    followed by one of the task's own questions (vep_panel: any variant's question; vep: the task question)."""
    calls: Dict[str, List[dict]] = defaultdict(list)
    for c in load_gateway_calls(job):
        if c.get("route") == "child" and str(c.get("status")) == "200":
            calls[c["trial"]].append(c)
    ok = set()
    for _, r in rows.iterrows():
        tdir = job / r["trial_name"]
        try:
            key = json.loads((tdir / "agent" / "gateway_usage.json").read_text())["key"]
            task = Path(json.loads((tdir / "result.json").read_text())["config"]["task"]["path"])
            inputs = json.loads((task / "environment" / "inputs.json").read_text())
        except (OSError, KeyError, ValueError):
            continue
        qs = {v["question"].strip() for v in inputs.get("variants") or []} or {inputs["question"].strip()}
        cs = calls.get(key, [])
        if not cs:
            continue
        good = True
        for c in cs:
            msgs = c.get("messages")
            if not msgs:
                raise RuntimeError("teacher job ran without serve.log_messages: true")
            text = _text(msgs[-1].get("content"))
            if len(_HANDLE.findall(text)) != 2 or _HANDLE.sub("", text).strip() not in qs:
                good = False
                break
        if good:
            ok.add(r["trial_name"])
    return ok


def _col(df: pd.DataFrame, c: str, fill=0):
    return df[c] if c in df else pd.Series(fill, index=df.index)


def successes(df: pd.DataFrame, panel_f1: float = 0.5, require: str = "any", dedup: bool = True) -> pd.DataFrame:
    ok = df["correct"].fillna(False).astype(bool)
    if "correct_with_protocol" in df:
        ok &= df["correct_with_protocol"].fillna(df["correct"]).fillna(False).astype(bool)
    if "task" in df:
        panel = df["task"].eq("vep_panel")
        f1 = pd.to_numeric(_col(df, "panel_f1", None), errors="coerce").fillna(0)
        ok = ok.where(~panel, _col(df, "panel_valid", False).fillna(False).astype(bool) & (f1 >= panel_f1))
    if require in ("child_dna", "child_format"):      # child_format: + the per-call check in child_format_ok()
        ok &= pd.to_numeric(_col(df, "child_calls_with_dna"), errors="coerce").fillna(0) > 0
    elif require == "fm":
        ok &= pd.to_numeric(_col(df, "fm_calls"), errors="coerce").fillna(0) > 0
    elif require != "any":
        raise ValueError(f"require={require!r}")
    ok &= df["status"].eq("ok") & (pd.to_numeric(df["n_iterations"], errors="coerce").fillna(0) > 1)
    out = df[ok].sort_values(["task_name", "attempt"])
    return out.drop_duplicates("task_name") if dedup else out


def item_key(df: pd.DataFrame) -> pd.Series:
    """The underlying item of a task: its panel (vep_panel) or manifest row, so raw and native_raw tasks of the
    same item match."""
    pid = _col(df, "panel_id", None)
    rid = _col(df, "row_id", None)
    return pid.where(pid.notna(), rid).fillna(df["task_name"]).astype(str)


def trajectory_samples(job: Path, rows: pd.DataFrame, max_prompt_chars: int) -> List[dict]:
    calls = _calls_by_trial(job)
    out = []
    for _, r in rows.iterrows():
        usage_p = job / r["trial_name"] / "agent" / "gateway_usage.json"
        if not usage_p.exists():
            continue
        key = json.loads(usage_p.read_text())["key"]
        for c in calls.get(key, []):
            msgs = c.get("messages")
            if not msgs:
                raise RuntimeError("teacher job ran without serve.log_messages: true")
            if len(json.dumps(msgs)) > max_prompt_chars:
                continue
            target = f"<think>\n{(c.get('reasoning') or '').strip()}\n</think>\n\n{c.get('content') or ''}"
            out.append({"prompt": msgs, "completion": [{"role": "assistant", "content": target}],
                        "task_name": r["task_name"], "type": r.get("type"), "turn": c["call_idx"]})
    return out


def _ntok(s: List[dict], tok) -> int:
    return sum(len(tok(x["completion"][0]["content"], add_special_tokens=False)["input_ids"]) for x in s)


def _trim(s: List[dict], target: int, tok, tol: float, rng: random.Random) -> List[dict]:
    s = s[:]
    rng.shuffle(s)
    total = _ntok(s, tok)
    while s and total > target * (1 + tol):
        total -= _ntok([s.pop()], tok)
    return s


def match_tokens(a: List[dict], b: List[dict], tok, tol: float, seed: int) -> tuple:
    """Drop random samples from whichever set has more completion tokens until within tol."""
    rng = random.Random(seed)
    ta, tb = _ntok(a, tok), _ntok(b, tok)
    if ta > tb:
        a = _trim(a, tb, tok, tol, rng)
    elif tb > ta:
        b = _trim(b, ta, tok, tol, rng)
    return a, b


def answer_samples(task_rows: pd.DataFrame, max_chars: int = 0) -> List[dict]:
    out = []
    for _, r in task_rows.iterrows():
        tdir = Path(r["task_path"])
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        gold = json.loads((tdir / "tests" / "gold.json").read_text())
        ans = gold.get("answer")
        ans = json.dumps(ans) if isinstance(ans, dict) else str(ans)
        q = inputs.pop("question")
        inputs.pop("task_kind", None)
        user = f"{q}\n\nInputs (JSON):\n{json.dumps(inputs)}\n\nReply with the final answer only."
        if max_chars and len(user) > max_chars:      # e.g. a whole panel's raw DNA: no answer-only sample
            continue
        out.append({"prompt": [{"role": "user", "content": user}],
                    "completion": [{"role": "assistant", "content": f"<think>\n\n</think>\n\n{ans}"}],
                    "task_name": r["task_name"]})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding", required=True, nargs="+", help="coding-teacher job dir(s) (chunks)")
    ap.add_argument("--rlm", required=True, nargs="+", help="RLM-teacher job dir(s) (chunks)")
    ap.add_argument("--student", required=True, help="served name of the student (tokenizer for token matching)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-prompt-chars", type=int, default=100_000)
    ap.add_argument("--token-tol", type=float, default=0.02)
    ap.add_argument("--no-intersection", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--panel-f1", type=float, default=0.5)
    ap.add_argument("--rlm-require", default="any", choices=["any", "child_dna", "child_format", "fm"])
    ap.add_argument("--coding-require", default="any", choices=["any", "child_dna", "child_format", "fm"])
    ap.add_argument("--match-on", default="task", choices=["task", "item"])
    ap.add_argument("--max-tokens", type=int, default=0)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(config.path("ckpts") / "qwen3-1.7b"))

    jcs, jrs = [Path(x) for x in a.coding], [Path(x) for x in a.rlm]

    filt = {}

    def _succ(jobs, require, name):   # successes over all chunks, one trajectory per item (lowest attempt), with its job
        df = pd.concat([collect_job(j).assign(_job=str(j)) for j in jobs], ignore_index=True)
        s = successes(df, a.panel_f1, require, dedup=False)     # every successful attempt, before the format check
        filt[name] = {"trials": len(df), "successful_trials": len(s)}
        if require == "child_format":
            fmt = set().union(*[child_format_ok(Path(j), g) for j, g in s.groupby("_job")]) if len(s) else set()
            filt[name]["in_format_trials"] = int(s.trial_name.isin(fmt).sum())
            s = s[s.trial_name.isin(fmt)]
        s = s.assign(_key=item_key(s) if a.match_on == "item" else s["task_name"])
        s = s.sort_values(["_key", "attempt"]).drop_duplicates("_key")
        filt[name]["items"] = len(s)
        return s

    dc, dr = _succ(jcs, a.coding_require, "coding"), _succ(jrs, a.rlm_require, "rlm")
    keep = set(dc._key) | set(dr._key) if a.no_intersection else set(dc._key) & set(dr._key)
    dc, dr = dc[dc._key.isin(keep)], dr[dr._key.isin(keep)]
    sc = [x for j, g in dc.groupby("_job") for x in trajectory_samples(Path(j), g, a.max_prompt_chars)]
    sr = [x for j, g in dr.groupby("_job") for x in trajectory_samples(Path(j), g, a.max_prompt_chars)]
    dropped = {}

    def _fits(x):   # render to text, then tokenize (apply_chat_template(tokenize=True) returns a dict in
        # transformers 5.x, whose len() is 2: the first version of this filter therefore kept everything)
        text = tok.apply_chat_template(x["prompt"] + x["completion"], tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"]) <= a.max_tokens

    if a.max_tokens:
        for name, s in (("coding", sc), ("rlm", sr)):
            kept = [x for x in s if _fits(x)]
            dropped[name] = len(s) - len(kept)
            s[:] = kept
    sc, sr = match_tokens(sc, sr, tok, a.token_tol, a.seed)

    # task paths for the answer control (from the teacher jobs' trial configs)
    paths = {}
    for rp in [rp for j in jcs + jrs for rp in j.glob("*/result.json")]:
        r = json.loads(rp.read_text())
        p = Path((r.get("config") or {}).get("task", {}).get("path", ""))
        paths[p.name] = str(p)
    # one answer-only sample per kept item, from the coding teacher's task (raw interface when matching on items)
    ans_rows = pd.DataFrame({"task_name": sorted(keep) if a.match_on == "task" else sorted(dc.task_name)})
    ans_rows["task_path"] = ans_rows.task_name.map(paths)
    sa = answer_samples(ans_rows.dropna(), max_chars=a.max_prompt_chars)
    if a.max_tokens:                    # e.g. a whole panel's raw DNA as JSON: longer than the student's max_length
        n0 = len(sa)
        sa = [x for x in sa if _fits(x)]
        dropped["answer"] = n0 - len(sa)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, s in (("coding", sc), ("rlm", sr), ("answer", sa)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for x in s:
                fh.write(json.dumps(x) + "\n")
        stats[name] = {"samples": len(s), "tasks": len({x["task_name"] for x in s}),
                       "completion_tokens": _ntok(s, tok)}
    stats["kept_tasks"] = len(keep)
    stats["intersection"] = not a.no_intersection
    stats["options"] = {"panel_f1": a.panel_f1, "rlm_require": a.rlm_require, "coding_require": a.coding_require,
                        "match_on": a.match_on, "max_tokens": a.max_tokens, "dropped_over_max_tokens": dropped}
    stats["filter"] = filt
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
