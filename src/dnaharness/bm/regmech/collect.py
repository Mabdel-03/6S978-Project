"""RegMech collector (spec 15-16, REQ-COLLECT-001..004): expected ledger x Harbor trial dirs (x batch answer shards)
-> regmech.trial.v1 records with host rescoring.

Every expected row ends as exactly one record: completed | timeout | server_error | environment_error | missing.
Host rescoring recomputes the score record from the stored answer bytes with the release's gold and compares it
with the sandbox's prediction.json / reward.json (host_sandbox_agree). A completed answer -- right or wrong -- is
never retried; only infrastructure failures are eligible (`regmech retry --infra-only`, archive-then-resume).

    collect_run(run_id) -> {"trials": [...], "summary": {...}}  (also written to $R/regmech/runs/<run_id>/)
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from dnaharness import config

from . import scoring as S
from .contracts import Trial
from .planner import runs_root

SHA_KEYS = ("answer_sha256", "gold_sha256", "scorer_sha256")



def claims_summary(ev: Optional[dict]) -> Optional[dict]:
    """Aggregate claim rates plus per-kind counts (n, schema-valid, factual, supported, epistemic-ok); the per-kind
    counts give the report its unsupported-causal-claim rate (hypothesis claims not labelled as hypotheses, or citing
    evidence that does not exist)."""
    if not ev:
        return None
    out = {k: ev.get(k) for k in ("n_claims", "factual_rate", "support_rate", "relevance_rate", "epistemic_rate",
                                  "cites_hidden_target")}
    kinds: Dict[str, Dict[str, int]] = {}
    for c in ev.get("claims") or []:
        d = kinds.setdefault(str(c.get("kind")), {"n": 0, "schema_valid": 0, "factual": 0, "supported": 0,
                                                  "epistemic_ok": 0})
        d["n"] += 1
        for k in ("schema_valid", "factual", "supported", "epistemic_ok"):
            d[k] += bool(c.get(k))
    out["by_kind"] = kinds
    return out

def _label_of(cfg_agent: dict) -> Tuple[str, str]:
    """-> (arm, label) from a trial's stored agent config."""
    kw = cfg_agent.get("kwargs") or {}
    ip = cfg_agent.get("import_path") or ""
    name = cfg_agent.get("name") or ""
    if ip.endswith(":RegMechDirectAgent"):
        return "regmech_direct", kw.get("label") or f"regmech_direct:{cfg_agent.get('model_name')}:a{kw.get('attempt_index', 0)}"
    if ip.endswith(":RegMechProbeAgent"):
        return "regmech_probe", f"regmech_probe:{(cfg_agent.get('model_name') or '-').split('/')[-1]}:a0"
    if name in ("oracle", "nop"):
        return name, f"{name}:-:a0"
    return name or ip, kw.get("label") or (name or ip)


def _exec_status(result: dict, run_meta: Optional[dict]) -> Tuple[str, Optional[str], Optional[str]]:
    exc = result.get("exception_info")
    if run_meta and run_meta.get("status") in ("server_error", "timeout"):
        return run_meta["status"], run_meta["status"], (run_meta.get("error") or "")[:200]
    if not exc:
        return "completed", None, None
    et = exc.get("exception_type") or ""
    msg = (exc.get("exception_message") or "")[:200]
    if "Timeout" in et and "Agent" in et:
        return "timeout", et, msg
    if any(k in et for k in ("Environment", "AddTestsDir", "FileNotFound", "Upload")):
        return "environment_error", et, msg
    return "server_error", et, msg


def iter_trials(job_dir: Path) -> Iterable[Tuple[Path, dict]]:
    for t in sorted(Path(job_dir).glob("*__*")):
        rp = t / "result.json"
        if t.is_dir() and rp.exists():
            yield t, json.loads(rp.read_text())


def _read(p: Path, binary: bool = False):
    try:
        return p.read_bytes() if binary else p.read_text()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _prefetch(t: Path) -> Optional[dict]:
    """Every file the collector reads for one trial, in one pass (network-FS latency dominates collect)."""
    res = _read(t / "result.json")
    if res is None:
        return None
    return {"result": json.loads(res), "run_meta": _read(t / "agent" / "regmech_run.json"),
            "answer": _read(t / "agent" / "answer.txt", True), "prediction": _read(t / "verifier" / "prediction.json"),
            "reward": _read(t / "verifier" / "reward.json"), "has_response": (t / "agent" / "response.json").exists()}


def iter_trials_prefetched(job_dir: Path, workers: int = 0) -> Iterable[Tuple[Path, dict]]:
    """iter_trials, same order, with each trial's files read ahead by a thread pool. Yields (trial_dir, files)."""
    dirs = sorted(Path(job_dir).glob("*__*"))
    workers = workers or int(os.environ.get("REGMECH_COLLECT_WORKERS", "32"))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for t, pre in zip(dirs, ex.map(_prefetch, dirs)):
            if pre is not None:
                yield t, pre


def rescore(trial_dir: Path, gold: dict, pre: Optional[dict] = None) -> dict:
    ans_p = trial_dir / "agent" / "answer.txt"
    ans = pre["answer"] if pre is not None else (ans_p.read_bytes() if ans_p.exists() else None)
    host = S.score_record(ans, gold)
    out = {"host": host, "answer_sha256": hashlib.sha256(ans).hexdigest() if ans is not None else None,
           "answer_path": str(ans_p) if ans is not None else None, "agree": None, "sandbox_reward": None}
    pp, rp = trial_dir / "verifier" / "prediction.json", trial_dir / "verifier" / "reward.json"
    if pre is not None:
        pp_txt, rp_txt = pre["prediction"], pre["reward"]
    else:
        pp_txt = pp.read_text() if pp.exists() else None
        rp_txt = rp.read_text() if rp.exists() else None
    if pp_txt is not None and rp_txt is not None:
        sb = json.loads(pp_txt)
        rw = json.loads(rp_txt)
        sb_cmp = {k: v for k, v in sb.items() if k not in SHA_KEYS}
        out["sandbox_reward"] = rw
        out["agree"] = (S.canonical(sb_cmp) == S.canonical(host)) and rw == S.reward_fields(host) and \
            sb.get("answer_sha256") == out["answer_sha256"]
    return out


def collect_run(run_id: str, write: bool = True) -> dict:
    rdir = runs_root() / run_id
    man = json.loads((rdir / "run_manifest.json").read_text())
    family, rel = man["release"].split("/")
    rroot = Path(config.path("datasets")) / family / rel
    index = {json.loads(x)["task_name"]: json.loads(x) for x in (rroot / "_meta" / "index.jsonl").read_text().splitlines()}
    relman = json.loads((rroot / "release_manifest.json").read_text())
    ledger = [json.loads(x) for x in (rdir / "expected_ledger.jsonl").read_text().splitlines()]
    expected = {(r["job"], r["label"], r["task_name"]): r for r in ledger if r["expected"]}
    from .retry import retry_links
    links = retry_links(run_id)
    seen: Dict[tuple, dict] = {}
    extras: Dict[tuple, dict] = {}
    for job in man["jobs"]:
        if job.get("execution") == "batch":
            _collect_batch(run_id, man, rdir, job, index, relman, expected, seen)
            continue
        for tdir, pre in iter_trials_prefetched(Path(job["job_dir"])):
            res = pre["result"]
            task = res["task_name"].split("/")[-1]
            arm, label = _label_of(res.get("config", {}).get("agent", {}))
            key = (job["job"], label, task)
            if key not in expected:
                extras[key] = {"trial_dir": str(tdir), "reason": "not_in_ledger"}
                continue
            if key in seen:                       # a resumed job can leave an older copy: keep the latest
                if res.get("finished_at", "") <= seen[key]["_finished"]:
                    continue
            row = index[task]
            run_meta = json.loads(pre["run_meta"]) if pre["run_meta"] is not None else None
            status, ecat, emsg = _exec_status(res, run_meta)
            rs = rescore(tdir, row["gold"], pre)
            host = rs["host"]
            usage = (run_meta or {}).get("gateway_usage") or {}
            blk = (run_meta or {}).get("dnaharness") or {}
            meta = row["meta"]
            rec = Trial(
                run_id=run_id, run_fingerprint=man["plan_sha256"], task_name=task, episode_id=row["episode_id"],
                query_id=row["query_id"], family_id=meta.get("family_id"), component_id=meta.get("component_id"),
                split=row.get("split") or "n/a", track=row["track"], profile=meta.get("profile", ""),
                condition_id=row["condition"], model_id=(expected[key]["model"] or arm), model_revision=None,
                adapter_id=arm, adapter_revision=None, prompt_hash=blk.get("prompt_fingerprint"),
                attempt_index=int(expected[key]["attempt_index"]),
                requested_seed=None, effective_seed=blk.get("seed"), retry_index=len(links.get(key, [])),
                retry_of=(links.get(key) or [None])[-1], compatibility_status="supported",
                execution_status=status, parse_status=host["parse_status"], answer_path=rs["answer_path"],
                answer_sha256=rs["answer_sha256"], raw_response_path=str(tdir / "agent" / "response.json")
                if pre["has_response"] else None,
                prediction_records=[{"target_id": k, **v} for k, v in host["predictions"].items()],
                component_scores={"loss": host["loss"], "prediction_status": host["prediction_status"],
                                  "details": host["details"], "valid_output": host["valid_output"],
                                  "evidence": (host["evidence"] or {}).get("coverage") if host["evidence"] else None,
                                  "claims": claims_summary(host["evidence"]),
                                  "serving_checks": (run_meta or {}).get("serving_checks"),
                                  "serving_mismatch": (run_meta or {}).get("serving_mismatch"),
                                  "finish_reason": ((run_meta or {}).get("response") or {}).get("finish_reason"),
                                  "truncated_in_think": blk.get("truncated_in_think")},
                reward=float(host["reward"]),
                wall_time_sec=((run_meta or {}).get("t_end", 0) - (run_meta or {}).get("t_start", 0)) or None,
                input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                encoder_tokens_or_rows=usage.get("dna_positions"), tool_calls=0,
                child_calls=(usage.get("n_calls") or {}).get("child", 0), gpu_seconds_if_measured=None,
                exception_category=ecat, exception_message_redacted=emsg,
                source_manifest_hash=relman["provenance"].get("source_manifest_sha256"),
                split_hash=relman["provenance"].get("split_hash"),
                target_hash=hashlib.sha256(S.canonical(row["gold"]["targets"]).encode()).hexdigest(),
                scorer_hash=relman["scorer"]["sha256"], execution_mode="harbor", host_sandbox_agree=rs["agree"],
            ).to_dict()
            rec["_finished"] = res.get("finished_at", "")
            rec["agent_label"] = label
            rec["trial_dir"] = str(tdir)
            rec["job"] = job["job"]
            seen[key] = rec
    trials = []
    for key, er in expected.items():
        if key in seen:
            r = dict(seen[key])
            r.pop("_finished", None)
            trials.append(r)
        else:
            trials.append({"schema_version": Trial.SCHEMA, "run_id": run_id, "job": er["job"],
                           "task_name": er["task_name"], "retry_index": len(links.get(key, [])),
                           "episode_id": er["episode_id"], "condition_id": er["condition"], "track": er["track"],
                           "model_id": er["model"], "adapter_id": er["arm"], "agent_label": er["label"],
                           "attempt_index": er["attempt_index"], "execution_status": "missing",
                           "parse_status": "absent", "reward": 0.0, "host_sandbox_agree": None})
    summary = summarize(trials, extras, ledger)
    if write:
        with open(rdir / "trials.jsonl", "w") as fh:
            for t in sorted(trials, key=lambda r: (r.get("agent_label") or "", r["task_name"])):
                fh.write(json.dumps(t, sort_keys=True, default=str) + "\n")
        (rdir / "collect_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return {"trials": trials, "summary": summary}


def _collect_batch(run_id, man, rdir, job, index, relman, expected, seen) -> None:
    """Batch answer shards (bm.regmech.batch) -> trial records; host scoring only (no sandbox exists)."""
    labels = {k[1] for k in expected if k[0] == job["job"]}
    for label in labels:
        p = rdir / "batch" / label / "answers.jsonl"
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            key = (job["job"], label, b["task_name"])
            if key not in expected:
                continue
            row = index[b["task_name"]]
            ans = b.get("answer")
            ans_b = ans.encode("utf-8") if ans is not None else None
            host = S.score_record(ans_b, row["gold"])
            blk = b.get("dnaharness") or {}
            meta = row["meta"]
            status = "completed" if b["status"] == "completed" else "server_error"
            rec = Trial(
                run_id=run_id, run_fingerprint=man["plan_sha256"], task_name=b["task_name"],
                episode_id=row["episode_id"], query_id=row["query_id"], family_id=meta.get("family_id"),
                component_id=meta.get("component_id"), split=row.get("split") or "n/a", track=row["track"],
                profile=meta.get("profile", ""), condition_id=row["condition"], model_id=b["model"],
                model_revision=None, adapter_id="regmech_batch", adapter_revision=None,
                prompt_hash=blk.get("prompt_fingerprint"), attempt_index=int(b["attempt_index"]),
                requested_seed=None, effective_seed=blk.get("seed"), retry_index=0, compatibility_status="supported",
                execution_status=status, parse_status=host["parse_status"], answer_path=str(p),
                answer_sha256=hashlib.sha256(ans_b).hexdigest() if ans_b is not None else None,
                raw_response_path=None,
                prediction_records=[{"target_id": k, **v} for k, v in host["predictions"].items()],
                component_scores={"loss": host["loss"], "prediction_status": host["prediction_status"],
                                  "details": host["details"], "valid_output": host["valid_output"],
                                  "evidence": (host["evidence"] or {}).get("coverage") if host["evidence"] else None,
                                  "claims": claims_summary(host["evidence"]),
                                  "serving_checks": {"batch": True}, "serving_mismatch": False,
                                  "finish_reason": blk.get("finish_reason"),
                                  "truncated_in_think": blk.get("truncated_in_think")},
                reward=float(host["reward"]), wall_time_sec=None, input_tokens=blk.get("n_prompt"),
                output_tokens=blk.get("completion_tokens"), encoder_tokens_or_rows=blk.get("n_dna"), tool_calls=0,
                child_calls=0, gpu_seconds_if_measured=None, exception_category=None,
                exception_message_redacted=None,
                source_manifest_hash=relman["provenance"].get("source_manifest_sha256"),
                split_hash=relman["provenance"].get("split_hash"),
                target_hash=hashlib.sha256(S.canonical(row["gold"]["targets"]).encode()).hexdigest(),
                scorer_hash=relman["scorer"]["sha256"], execution_mode="native_batch", host_sandbox_agree=None,
            ).to_dict()
            rec["_finished"] = str(b.get("t", ""))
            rec["agent_label"] = label
            rec["trial_dir"] = None
            rec["job"] = job["job"]
            rec["render_sha256"] = b.get("render_sha256")
            rec["decoding"] = blk.get("decoding")
            seen[key] = rec


def summarize(trials: List[dict], extras: dict, ledger: List[dict]) -> dict:
    from collections import Counter
    by = Counter((t.get("agent_label"), t["execution_status"]) for t in trials)
    agree = Counter(str(t.get("host_sandbox_agree")) for t in trials)
    return {"n_expected": len(trials), "n_unsupported": sum(1 for r in ledger if not r["expected"]),
            "by_label_status": {f"{k[0]}|{k[1]}": v for k, v in sorted(by.items(), key=lambda x: str(x))},
            "host_sandbox_agree": dict(agree), "n_not_in_ledger": len(extras),
            "n_missing": sum(1 for t in trials if t["execution_status"] == "missing")}
