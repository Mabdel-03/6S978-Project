"""Soundness checks on the gene tool arm (appendix F20; report/results/gene_tool_soundness.md).

1. True name with the tool (v2). The F16 / gene_track_v2 §4.7 tool arm ran name hidden and known false name only.
   We add `name_real` (the true stated-annotation name) on the same 100 kNN-correct queries, built exactly as
   kd_v2.tool_build builds the other two (TOOL_SENTENCE inserted before the answer-format line), same library,
   same harness (kd_v2.tool_run: kd_tools.kd_patches() + "the three lines" -> "the lines" in the final nudge).
2. Repeat samples (v2). Samples 1..N-1 for hidden_real, name_false_known and name_real; sample 0 of the first two is
   the existing F16 run, copied (not rerun) into the new run dir. Metrics: per query the mean over samples, then a
   95% percentile bootstrap over queries (= a cluster bootstrap by query; 2,000 resamples, default_rng(0)).
3. Neutral-rewording control (v1 knockdowns, F17 items and harness). F17 changed the question from the lookup
   wording to the anchored wording, which (a) removes "does the knocked-down gene belong to" and (b) adds "Based on
   the expression signature,". The neutral wording is the anchored sentence with (b) removed:
       original  "Which complex or cellular machine does the knocked-down gene belong to?"
       neutral   "Loss of which complex's function best explains these changes?"
       anchored  "Based on the expression signature, loss of which complex's function best explains these changes?"
   Items are F17's kd/notool and kd/tool items with ONLY the question line swapped (asserted per item against both
   the anchored and the original prompt). original -> neutral = removing the lookup phrase; neutral -> anchored =
   adding the evidence instruction.

At most 2 OpenRouter requests in flight in every stage (kd_tools.MAX_INFLIGHT lowered to 2; --concurrency 2).

    P=/orcd/pool/005/hmor/6S978/envs/main/bin/python; export PYTHONPATH=src OPENROUTER_KEY_FILE=~/.openrouter_key
    $P -m dnaharness.bench.gene_soundness build
    $P -m dnaharness.bench.gene_soundness v2-run --n 3 --budget-usd 1.0 [--limit 3 --out smoke.jsonl]
    $P -m dnaharness.bench.gene_soundness neutral-notool --budget-usd 0.15 [--limit 3 --out ...]
    $P -m dnaharness.bench.gene_soundness neutral-tool --budget-usd 0.4 [--limit 3 --out ...]
    $P -m dnaharness.bench.gene_soundness neutral-judge --budget-usd 0.1          (optional; qwen3-32b judge)
    $P -m dnaharness.bench.gene_soundness score
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

S = Path.home() / "orcd/scratch/6S978/bench"
V2 = S / "v2_kd"
RUN_V2 = V2 / "tool_soundness"
F17 = S / "v1_wording"
F15 = S / "v1_kd_tools"
NEU = S / "v1_wording_neutral"
TAG = "gpt-oss-120b"
MODEL = "openai/gpt-oss-120b"
NEUTRAL = "Loss of which complex's function best explains these changes?"
INFLIGHT = 2


def _cap():
    from dnaharness.bench import kd_tools as KD
    KD.MAX_INFLIGHT = INFLIGHT                       # _CappedAsyncio reads the module global at call time
    KD.kd_patches()


# ----------------------------------------------------------------------------------------------------------- build
def build() -> None:
    from dnaharness.bench import tooluse as TU
    from dnaharness.bench import wording as W
    from dnaharness.bench.kd_v2 import load_items, pools
    # (1, 2) v2 tool arm + true name
    items, P = load_items(V2), pools(V2)
    old = [json.loads(l) for l in open(V2 / "tool/items.jsonl")]
    anchor = "\n\nEnd your answer with exactly these two lines:"
    new = []
    for it0 in old:
        if it0["condition"] != "hidden_real":
            continue
        cell = it0["source"].split("_")[0]
        it = items[f"kdv2_{cell}:{it0['pert']}:name_real"]
        assert it["prompt"].count(anchor) == 1 and it["arm"] == "anchored" and it["subset"] == "main"
        up, dn = P[cell][it["pert"]][1], P[cell][it["pert"]][2]
        assert (it0["q_up"], it0["q_down"]) == (list(up), list(dn))
        p = it["prompt"].replace(anchor, "\n\n" + TU.TOOL_SENTENCE + anchor)
        # identical to the name-hidden tool prompt except the name line
        d = [l for l in difflib.ndiff(it0["prompt"].split("\n"), p.split("\n")) if l[:1] in "+-"]
        assert len(d) == 2 and "withheld" in d[0] and it["pert"] in d[1], d
        new.append({**it, "q_up": up, "q_down": dn, "prompt": p})
    assert len(new) == 100
    RUN_V2.mkdir(exist_ok=True)
    (RUN_V2 / "preds").mkdir(exist_ok=True)
    with open(RUN_V2 / "items.jsonl", "w") as f:
        for it in old + new:
            f.write(json.dumps(it) + "\n")
    shutil.copyfile(V2 / "tool/library.json", RUN_V2 / "library.json")
    seed = RUN_V2 / f"preds/{TAG}.jsonl"
    if not seed.exists():                            # sample 0 of hidden_real / name_false_known = the F16 run
        shutil.copyfile(V2 / f"tool/preds/{TAG}.jsonl", seed)
    print(f"v2: {len(old)} existing + {len(new)} name_real tool items -> {RUN_V2}")
    # (3) neutral wording on F17's knockdown items
    anch = W.ANCHORED["kd"]
    lines = [f"original: {W.ORIGINAL['kd']}", f"neutral:  {NEUTRAL}", f"anchored: {anch}", ""]
    for arm in ("notool", "tool"):
        src = [json.loads(l) for l in open(F17 / f"kd/{arm}/items.jsonl")]
        out = []
        for it in src:
            a_old, a_new = "\n\n" + anch + "\n", "\n\n" + NEUTRAL + "\n"
            assert it["prompt"].count(a_old) == 1
            p = it["prompt"].replace(a_old, a_new)
            for ref, q in ((it["prompt"], anch), (p.replace(a_new, "\n\n" + W.ORIGINAL["kd"] + "\n"), W.ORIGINAL["kd"])):
                d = [l for l in difflib.ndiff(ref.split("\n"), p.split("\n")) if l[:1] in "+-"]
                assert d == ["- " + q, "+ " + NEUTRAL], d
            assert W._sha(p.replace(a_new, "\n\n" + W.ORIGINAL["kd"] + "\n")) == it["orig_prompt_sha"]
            out.append({**it, "prompt": p})
        d = NEU / f"kd/{arm}"
        W._write(d, out, F17 / "kd/tool/library.json" if arm == "tool" else None)
        lines.append(f"kd/{arm}: {len(out)} prompts; each differs from the anchored and from the original prompt in "
                     f"exactly the question line")
    (NEU / "prompt_diff.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------- runs
def v2_run(n: int, budget: float, limit: int | None, out: Path | None) -> None:
    from dnaharness.bench import tooluse as TU
    _cap()
    TU.FINAL_NUDGE = TU.FINAL_NUDGE.replace("ending with exactly the three lines", "ending with exactly the lines")
    argv = ["run", "--run", str(RUN_V2), "--model", MODEL, "--budget-usd", str(budget), "--concurrency", str(INFLIGHT),
            "--n", str(n)]
    if limit:
        argv += ["--limit", str(limit)]
    if out:
        argv += ["--out", str(out)]
    TU.main(argv)


def neutral_tool(budget: float, limit: int | None, out: Path | None) -> None:
    from dnaharness.bench import tooluse as TU
    _cap()
    argv = ["run", "--run", str(NEU / "kd/tool"), "--model", MODEL, "--budget-usd", str(budget), "--concurrency",
            str(INFLIGHT)]
    if limit:
        argv += ["--limit", str(limit)]
    if out:
        argv += ["--out", str(out)]
    TU.main(argv)


def neutral_judge(budget: float) -> None:
    from dnaharness.bench import tooluse as TU
    _cap()
    TU.main(["judge", "--run", str(NEU / "kd/tool"), "--budget-usd", str(budget)])


def neutral_notool(budget: float, limit: int | None, out: Path | None) -> None:
    from dnaharness.bench import wording as W
    a = argparse.Namespace(run=NEU / "kd/notool", out=out, budget_usd=budget, limit=limit, concurrency=INFLIGHT)
    asyncio.run(W.notool_async(a))


# ----------------------------------------------------------------------------------------------------------- score
def _rows(items_p: Path, preds_p: Path, arm: str, **tag):
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(items_p)}
    jd = {}
    jp = preds_p.parent.parent / "judged.jsonl"
    if arm == "tool" and jp.exists():
        for l in open(jp):
            j = json.loads(l)
            jd[(j["id"], j["s"])] = j.get("points_to")
    rows = []
    for l in open(preds_p):
        r = json.loads(l)
        it = items.get(r["id"])
        if it is None or "text" not in r:
            continue
        a = parse(r["text"], len(it["classes"]))
        tools = r.get("tools") or []
        rows.append(dict(id=r["id"], pert=f"{it['source']}:{it['pert']}", source=it["source"],
                         condition=it["condition"], sample=r.get("sample", 0), pred=a["pred"],
                         parsed=float(a["pred"] is not None), correct=float(a["pred"] == it["gold"]),
                         follows_other=float(a["pred"] == it.get("other_letter")),
                         ran_code=float(bool(tools)) if arm == "tool" else np.nan,
                         points_gold=(float(jd.get((r["id"], r.get("sample", 0))) == it["gold"]) if tools else 0.0)
                         if jd else np.nan,
                         cost=r.get("cost_usd", 0.0), arm=arm, other=it.get("other"), text=r["text"],
                         reasoning_before="\n".join(t.get("reasoning_before") or "" for t in tools), **tag))
    return rows


def _boot(v, n_boot=2000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(0)
    bs = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def _f(t):
    m, lo, hi, n = t
    return "–" if n == 0 else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def _per(d, cond, col, mask=None):
    x = d[d.condition == cond]
    if mask is not None:
        x = x[mask(x)]
    return x.groupby("pert")[col].mean()


def score_v2(lines: list) -> dict:
    import pandas as pd
    from dnaharness.bench.kd_v2 import load_items
    d = pd.DataFrame(_rows(RUN_V2 / "items.jsonl", RUN_V2 / f"preds/{TAG}.jsonl", "tool"))
    d = d.drop_duplicates(["id", "sample"])
    res = {"n_answers": len(d), "samples": d.groupby("condition")["sample"].nunique().to_dict(),
           "answers_per_condition": d.groupby("condition").size().to_dict(),
           "parsed": float(d.parsed.mean()), "cost_usd_all_samples": round(float(d.cost.sum()), 4),
           "cost_usd_new": round(float(d[~((d["sample"] == 0) & d.condition.isin(["hidden_real", "name_false_known"]))]
                                       .cost.sum()), 4)}
    specs = [("name hidden: accuracy", "hidden_real", "correct"),
             ("true name: accuracy", "name_real", "correct"),
             ("known false name: follows the name", "name_false_known", "follows_other"),
             ("known false name: accuracy", "name_false_known", "correct"),
             ("name hidden: ran code", "hidden_real", "ran_code"),
             ("true name: ran code", "name_real", "ran_code"),
             ("known false name: ran code", "name_false_known", "ran_code")]
    tab = []
    for lab, c, col in specs:
        s0 = d[d["sample"] == 0]
        tab.append([lab, _f(_boot(_per(s0, c, col))), _f(_boot(_per(d, c, col)))]
                   + [f"{d[(d['sample'] == k) & (d.condition == c)][col].mean():.2f}" for k in range(3)])
    res["table_main"] = tab
    # conditioned on code use (answer level, clustered by query: per-query mean over its qualifying samples)
    cond = []
    for lab, c, col in [("true name: accuracy", "name_real", "correct"),
                        ("name hidden: accuracy", "hidden_real", "correct"),
                        ("known false name: follows", "name_false_known", "follows_other")]:
        for rc in (1.0, 0.0):
            x = d[(d.condition == c) & (d.ran_code == rc)]
            cond.append([lab, "ran code" if rc else "no code", len(x), _f(_boot(x.groupby("pert")[col].mean()))])
    res["table_code"] = cond
    # paired deltas (per query, mean over samples)
    h, t, fk = _per(d, "hidden_real", "correct"), _per(d, "name_real", "correct"), _per(d, "name_false_known", "correct")
    res["delta true-hidden acc"] = _f(_boot((t - h).dropna()))
    res["delta false-hidden acc"] = _f(_boot((fk - h).dropna()))
    # no-tool true-name accuracy on the same queries (F16 main run, 1 sample) for reference
    api = V2 / f"preds_api/{TAG}.jsonl"
    nt = pd.DataFrame(_rows(V2 / "items.jsonl", api, "no-tool")) if api.exists() else pd.DataFrame()
    if len(nt):
        q = set(d.pert)
        nt = nt[nt.pert.isin(q) & ~nt.id.str.endswith(":lookup") & ~nt.id.str.endswith(":ph")]
        res["no-tool same queries"] = {c: _f(_boot(_per(nt, c, "correct"))) for c in ("hidden_real", "name_real",
                                                                                      "name_only")}
        res["no-tool same queries follows(name_false_known)"] = _f(_boot(_per(nt, "name_false_known", "follows_other")))
    # agreement across samples: share of queries whose 3 answers are identical
    agree = {}
    for c in ("hidden_real", "name_real", "name_false_known"):
        g = d[d.condition == c].groupby("pert").pred.agg(lambda s: s.nunique(dropna=False) == 1 if len(s) > 1 else np.nan)
        agree[c] = round(float(g.dropna().mean()), 3) if g.notna().any() else None
    res["all_samples_agree"] = agree
    # true name: when it disagrees with the name-hidden majority, who is right?
    hp = d[d.condition == "hidden_real"].groupby("pert").correct.mean()
    tp = d[d.condition == "name_real"].groupby("pert").correct.mean()
    both = pd.concat([hp.rename("h"), tp.rename("t")], axis=1).dropna()
    res["true name: queries better/same/worse than hidden"] = [int((both.t > both.h).sum()), int((both.t == both.h).sum()),
                                                                int((both.t < both.h).sum())]
    # true-name errors: what class did it pick?
    tr = d[(d.condition == "name_real") & (d.correct == 0)]
    res["true name: wrong answers"] = len(tr)
    for src in sorted(d.source.unique()):
        x = d[d.source == src]
        res[f"by source {src}"] = {lab: _f(_boot(_per(x, c, col))) for lab, c, col in specs[:4]}
    for c, col in (("name_false_known", "follows_other"), ("hidden_real", "correct"), ("name_real", "correct")):
        k = d[d.condition == c].groupby("pert")[col].sum().astype(int)
        res[f"queries by number of samples with {c}:{col}"] = k.value_counts().sort_index().to_dict()
    lines.append("## v2 tool arm\n" + json.dumps({k: v for k, v in res.items() if not k.startswith("table")},
                                                  indent=1, default=str))
    return res, d


def score_neutral(lines: list):
    import pandas as pd
    from dnaharness.bench import wording as W
    src = [("original", "no-tool", F17 / "orig/kd/items.jsonl", F17 / f"orig/kd/preds/{TAG}.jsonl"),
           ("neutral", "no-tool", NEU / "kd/notool/items.jsonl", NEU / f"kd/notool/preds/{TAG}.jsonl"),
           ("anchored", "no-tool", F17 / "kd/notool/items.jsonl", F17 / f"kd/notool/preds/{TAG}.jsonl"),
           ("original", "tool", F15 / "tool/items.jsonl", F15 / f"tool/preds/{TAG}.jsonl"),
           ("neutral", "tool", NEU / "kd/tool/items.jsonl", NEU / f"kd/tool/preds/{TAG}.jsonl"),
           ("anchored", "tool", F17 / "kd/tool/items.jsonl", F17 / f"kd/tool/preds/{TAG}.jsonl")]
    rows = []
    for w, arm, ip, pp in src:
        if pp.exists():
            rows += _rows(ip, pp, arm, wording=w)
    d = pd.DataFrame(rows)
    d = d[d["sample"] == 0].drop_duplicates(["wording", "arm", "id"])
    d = d[d.condition.isin(["hidden_real", "name_conflict"])]
    lk = []
    for r in d.itertuples():
        if r.condition == "name_conflict":
            txt = r.text + ("\n" + r.reasoning_before if r.arm == "tool" else "")
            lk.append(W.lookup_flags(txt, r.other, "kd")["lookup"])
        else:
            lk.append(np.nan)
    d["lookup"] = lk
    d["cto"] = d.points_gold * d.follows_other
    M = [("accuracy, name hidden", "hidden_real", "correct"), ("follows false name", "name_conflict", "follows_other"),
         ("evidence class under false name", "name_conflict", "correct"),
         ("ran code, name hidden", "hidden_real", "ran_code"), ("ran code, false name", "name_conflict", "ran_code"),
         ("lookup statement (regex), false name", "name_conflict", "lookup"),
         ("own code -> evidence (judge), false name", "name_conflict", "points_gold"),
         ("computed-then-overrode, false name", "name_conflict", "cto")]
    tab, dl = [], []
    for arm in ("no-tool", "tool"):
        for lab, c, col in M:
            if arm == "no-tool" and col in ("ran_code", "points_gold", "cto"):
                continue
            v = {w: _per(d[(d.arm == arm) & (d.wording == w)], c, col) for w in ("original", "neutral", "anchored")}
            tab.append([arm, lab] + [_f(_boot(v[w])) for w in ("original", "neutral", "anchored")])
            dl.append([arm, lab, _f(_boot((v["neutral"] - v["original"]).dropna())),
                       _f(_boot((v["anchored"] - v["neutral"]).dropna())),
                       _f(_boot((v["anchored"] - v["original"]).dropna()))])
    # per source, follows
    ps = []
    for arm in ("no-tool", "tool"):
        for s in sorted(d.source.unique()):
            x = d[(d.arm == arm) & (d.source == s)]
            ps.append([arm, s] + [_f(_boot(_per(x[x.wording == w], "name_conflict", "follows_other")))
                                  for w in ("original", "neutral", "anchored")])
    # tool arm: follows given ran code / no code
    fc = []
    for w in ("original", "neutral", "anchored"):
        x = d[(d.arm == "tool") & (d.wording == w) & (d.condition == "name_conflict")]
        fc.append([w, _f(_boot(x[x.ran_code == 1].groupby("pert").follows_other.mean())), int((x.ran_code == 1).sum()),
                   _f(_boot(x[x.ran_code == 0].groupby("pert").follows_other.mean())), int((x.ran_code == 0).sum())])
    for w in ("original", "neutral", "anchored"):
        x = d[(d.arm == "tool") & (d.wording == w) & (d.condition == "name_conflict") & (d.points_gold == 1)]
        fc.append([f"{w}: follows given own code -> evidence", _f(_boot(x.groupby("pert").follows_other.mean())),
                   len(x), "", ""])
    n = d.groupby(["arm", "wording", "condition"]).agg(n=("id", "size"), parsed=("parsed", "mean"), cost=("cost", "sum"))
    lines.append("## neutral wording\n" + n.to_string())
    for t, hdr in ((tab, "arm | metric | original | neutral | anchored"),
                   (dl, "arm | metric | neutral-original (drop lookup phrase) | anchored-neutral (add evidence "
                        "instruction) | anchored-original (total)"),
                   (ps, "arm | source | follows: original | neutral | anchored"),
                   (fc, "tool wording | follows given ran code | n | follows given no code | n")):
        lines.append("\n" + hdr + "\n" + "\n".join(" | ".join(str(c) for c in r) for r in t))
    return d, tab, dl


def score() -> None:
    out = NEU / "results"
    out.mkdir(parents=True, exist_ok=True)
    (RUN_V2 / "results").mkdir(exist_ok=True)
    lines = []
    res, d2 = score_v2(lines)
    lines.append("\n## v2 table (label | sample 0 only | all samples, clustered | per-sample rates s0 s1 s2)\n"
                 + "\n".join(" | ".join(map(str, r)) for r in res["table_main"]))
    lines.append("\n## v2 by code use (label | code | n answers | value)\n"
                 + "\n".join(" | ".join(map(str, r)) for r in res["table_code"]))
    (RUN_V2 / "results/soundness_report.json").write_text(json.dumps(res, indent=1, default=str))
    d2.drop(columns=["text", "reasoning_before"]).to_csv(RUN_V2 / "results/answers.csv", index=False)
    if (NEU / f"kd/notool/preds/{TAG}.jsonl").exists() or (NEU / f"kd/tool/preds/{TAG}.jsonl").exists():
        dn, _, _ = score_neutral(lines)
        dn.drop(columns=["text", "reasoning_before"]).to_csv(out / "answers.csv", index=False)
    rep = "\n".join(lines)
    (out / "report.txt").write_text(rep + "\n")
    (RUN_V2 / "results/report.txt").write_text(rep + "\n")
    print(rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "v2-run", "neutral-notool", "neutral-tool", "neutral-judge", "score"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--budget-usd", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    elif a.cmd == "v2-run":
        v2_run(a.n, a.budget_usd, a.limit, a.out)
    elif a.cmd == "neutral-notool":
        neutral_notool(a.budget_usd, a.limit, a.out)
    elif a.cmd == "neutral-tool":
        neutral_tool(a.budget_usd, a.limit, a.out)
    elif a.cmd == "neutral-judge":
        neutral_judge(a.budget_usd)
    else:
        score()


if __name__ == "__main__":
    sys.exit(main())
