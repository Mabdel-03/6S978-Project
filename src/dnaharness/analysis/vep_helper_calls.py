"""Recursion study: how faithfully does a root call the native VEP helper? (Stage 6 finding, 2026-11-24.)

The helper (bioreason-1.7b-vep-dna-te-v2) was trained on one format only: [ref handle][var handle] + the variant's
own question. Per (model, arm), over every successful helper call logged by the gateway:
  in_format          the call is exactly two handles + one of the task's own questions (needs `log_messages: true`;
                     otherwise the proxy "text_prompt_tokens equals the task's in-format count" is used and flagged)
  pathogenic rate    of the helper's replies, in format vs not (the helper drifts to "pathogenic" when paraphrased)
  unparsed           replies without a final benign / pathogenic

    python -m dnaharness.analysis.vep_helper_calls <job dirs...> --out results/report_vep_helper_calls
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dnaharness.analysis.collect import collect_job, load_gateway_calls
from dnaharness.sft.export import _HANDLE, _text

PROXY_TOKENS = {27, 28}      # chr-level single-variant question, as rendered for the helper (Stage 6 logs)


def _label(content: str):
    tail = (content or "").split("Answer:")[-1].lower()
    return "pathogenic" if "pathogenic" in tail else "benign" if "benign" in tail else None


def _questions(job: Path, trial: str) -> set:
    try:
        task = Path(json.loads((job / trial / "result.json").read_text())["config"]["task"]["path"])
        inputs = json.loads((task / "environment" / "inputs.json").read_text())
    except (OSError, KeyError, ValueError):
        return set()
    return {v["question"].strip() for v in inputs.get("variants") or []} or {inputs.get("question", "").strip()}


def helper_calls(job: Path) -> pd.DataFrame:
    trials = collect_job(job)
    calls: Dict[str, List[dict]] = defaultdict(list)
    for c in load_gateway_calls(job):
        if c.get("route") == "child" and str(c.get("status")) == "200":
            calls[c["trial"]].append(c)
    rows = []
    for t in trials.itertuples(index=False):
        up = job / t.trial_name / "agent" / "gateway_usage.json"
        if not up.exists():
            continue
        key = json.loads(up.read_text())["key"]
        qs = None
        for c in calls.get(key, []):
            msgs = c.get("messages")
            if msgs:
                qs = qs if qs is not None else _questions(job, t.trial_name)
                text = _text(msgs[-1].get("content"))
                fmt = len(_HANDLE.findall(text)) == 2 and _HANDLE.sub("", text).strip() in qs
                proxy = False
            else:
                fmt = int(c.get("text_prompt_tokens") or -1) in PROXY_TOKENS
                proxy = True
            rows.append({"job": job.name, "model": t.model, "arm": t.arm, "task": getattr(t, "task", None),
                         "source": getattr(t, "source", None), "trial": t.trial_name, "in_format": fmt,
                         "proxy": proxy, "reply": _label(c.get("content"))})
    return pd.DataFrame(rows)


def summarize(c: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, arm, task, src), g in c.groupby(["model", "arm", "task", "source"], dropna=False):
        f, nf = g[g.in_format], g[~g.in_format]
        out.append({"model": model, "arm": arm, "task": task, "source": src, "helper_calls": len(g),
                    "trials": g.trial.nunique(), "in_format": round(float(g.in_format.mean()), 3),
                    "proxy": bool(g.proxy.any()),
                    "pathogenic_in_format": round(float((f.reply == "pathogenic").mean()), 3) if len(f) else None,
                    "pathogenic_off_format": round(float((nf.reply == "pathogenic").mean()), 3) if len(nf) else None,
                    "unparsed": round(float(g.reply.isna().mean()), 3)})
    return pd.DataFrame(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    c = pd.concat([helper_calls(Path(j)) for j in a.jobs], ignore_index=True)
    s = summarize(c)
    a.out.mkdir(parents=True, exist_ok=True)
    c.to_parquet(a.out / "calls.parquet", index=False)
    s.to_csv(a.out / "summary.csv", index=False)
    md = s.to_markdown(index=False)
    (a.out / "report.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
