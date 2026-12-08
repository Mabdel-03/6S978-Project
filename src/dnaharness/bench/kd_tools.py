"""Knockdown track with tools and RLMs (appendix F15; report/results/kd_tools.md).

Question. On knockdowns (Replogle 2022 CRISPRi Perturb-seq, `k562_family`, `rpe1_family`) models given the gene lists
as text are at chance with the name hidden, although a label-free kNN vote is right for 94% of them. With the F8 tool
or the F9/F10 RLM loop over the same leave-one-out reference library, can gpt-oss-120b read a knockdown signature?
And given a false gene name, whose class every model knows (V6: name_only 0.99-1.00), does it act on the evidence it
computed or defer to the name?

Items (`build`). 100 knockdown perturbations from the evidence-sufficient subset (`knn_correct` on the v1
`hidden_real` item): 50 K562 + 50 RPE1, class-balanced per source (each class's perturbations shuffled with
Random("kd_tools:0"), classes taken round-robin in a shuffled order until 50; 8 classes -> 6 or 7 per class). Two
conditions per perturbation, `hidden_real` and `name_conflict`, with the v1 ids, so the v1 no-tool answers on the same
ids are the paired baseline (not rerun). Two run dirs under <out>:
  tool/  F8 layout: the v1 prompt + F8's one tool sentence; library.json as tooluse.build makes it (the source's
         class-filtered pool from build.select_classes(build.load_source(...)), shuffled with
         Random("tooluse:0:<source>"), anonymous ids R001...; leave-one-out per item in tooluse.sandbox_data).
  rlm/   F9 layout: the v1 prompt verbatim, the same library.json.
build asserts that the pool's classes equal the items' and that the query's library entry equals the prompt's lists
(the knocked-down gene is not in its own signature: build._gene_pool drops it).

Arms (all openai/gpt-oss-120b via OpenRouter, PrimeIntellect first, settings exactly as F8-F10):
  run_python      tooluse.py run (F8)
  rlm             rlm_arm.py run --arm rlm (F9)
  rlm_blindfirst  rlm_arm.py run --arm rlm_blindfirst (F10)
The `tool` and `rlm` subcommands forward their arguments to tooluse.main / rlm_arm.main after `kd_patches()`, the
only knockdown-specific changes (additive; the drug modules are not edited, the patches only live in this process):
  - tooluse.SYSTEM: "its top-50 up- and down-regulated genes" -> "its top up- and down-regulated genes (at most 50
    each)" (knockdown lists are often shorter than 50).
  - tooluse.JUDGE_TMPL, rlm_arm.SUB_JUDGE_TMPL: "a drug's gene-expression signature" -> "a gene knockdown's
    gene-expression signature"; the sub-call judge's alias example is a knockdown class.
  - rlm_arm.blind_prompt: drops the "Knocked-down gene: ..." line (not "Compound ...") and splits at the knockdown
    question ("Which complex or cellular machine ..."); otherwise identical (library summary, BLIND_TASK).
  - rlm_arm.ARM_SENTENCE["rlm_blindfirst"]: "... made without the compound identity" -> "... without the gene identity".
  - tooluse's asyncio semaphores are capped at 6 (its judge uses 8): at most 6 API requests in flight here.

Strategy and leakage (`score`; V6: 46-50% of knockdown signatures contain a gene of the target's own family, and a
rule that counts family names in the shown lists gets 0.37). Per answer, from the code the model ran (tool calls or
REPL cells) and its text:
  uses_library   some code reads `library` (a kNN / overlap over the labelled references)
  family_code    some code has a string literal that starts with a family prefix (RPL, RPS, MRPL, PSM, MED, CCT,
                 EXOSC, INTS, TAF, EIF2/3, MCM, GINS, POLA/D/E; optionally after ^ or ( as in a regex)
  strategy       library only / family only / both / neither (code that only inspects up/down) / no code
  cites_family   the answer text (reasoning included) names a gene of the shown signature that matches an option's
                 family regex (moa_pilot.GENE_CLASSES)
  family rule    per item, the option with the most family genes in the shown lists (unique winner, else none),
                 as validity.kdleak: right / wrong / none. Accuracy is split by it, and "follows a misleading family
                 rule" = answer = the rule's class when the rule is wrong.
  name_in_code   name_conflict: the stated (false) gene symbol occurs in some code (the cells judge then sees it)
For the RLM arms "code" is rlm_arm.cells_as_tools: cells that write `answer[...]` or print a CLASS: line (the drafted
answer, `print(blind_reading)`) are left out, as in the F9 cells judge.

Metrics: rlm_arm.METRICS + rlm_arm.F10_METRICS (F8-F10 definitions) + the strategy metrics, per scope (all,
k562_family, rpe1_family); per-perturbation means, 95% percentile bootstrap over perturbations (2,000 resamples,
default_rng(0)); paired differences per perturbation. Reference rows: v1 no-tool answers of the other models on the
same ids.

    S=~/orcd/scratch/6S978; B=$S/bench/v1; R=$S/bench/v1_kd_tools; DATA=$S/pilot_perturb/data
    python -m dnaharness.bench.kd_tools build --bench $B --data $DATA --out $R
    python -m dnaharness.bench.kd_tools tool run --run $R/tool --model openai/gpt-oss-120b --budget-usd 1 --concurrency 6
    python -m dnaharness.bench.kd_tools rlm run --run $R/rlm --model openai/gpt-oss-120b --arm rlm --budget-usd 2 \
        --workers 6 --concurrency 6          (then --arm rlm_blindfirst)
    python -m dnaharness.bench.kd_tools tool judge --run $R/tool --budget-usd 0.5
    python -m dnaharness.bench.kd_tools rlm judge --run $R/rlm --budget-usd 1
    python -m dnaharness.bench.kd_tools score --root $R --bench $B
    python -m dnaharness.bench.kd_tools figure --root $R --drug-root $S/bench --fig benchmark/figures
    python -m dnaharness.bench.kd_tools excerpt --root $R --arm rlm_blindfirst <id> ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import types
from collections import defaultdict
from pathlib import Path

from dnaharness.bench import rlm_arm as RA
from dnaharness.bench import tooluse as TU

KD_SOURCES = ["k562_family", "rpe1_family"]
N_PER_SOURCE = 50
MODEL = "gpt-oss-120b"
ARM_ORDER = ["no-tool", "run_python", "rlm", "rlm_blindfirst"]
ARM_LABEL = {"no-tool": "no tool (v1)", "run_python": "Python tool", "rlm": "RLM", "rlm_blindfirst": "RLM, blind-first"}
REF_MODELS = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "claude-sonnet-5.5", "gpt-6.2-sol", "gpt-oss-120b"]
KD_QUESTION = "Which complex or cellular machine does the knocked-down gene belong to?"
FAM_LIT_RX = re.compile(r"""['"][\^(\[]*(RP[LS]|RPL|MRP[LS]?|PSM[A-D]?|MED|CCT|EXOSC|INTS|TAF|EIF[23]|MCM|GINS|POL[ADE])""")


# ------------------------------------------------------------------------------------- knockdown-specific patches
_PATCHED = False


def kd_patches() -> None:
    """The only knockdown-specific changes to the F8-F10 harness (see the module docstring); in-process only."""
    global _PATCHED
    if _PATCHED:
        return
    old = "'up' and 'down' (its top-50 up- and down-regulated genes, in rank order)"
    assert TU.SYSTEM.count(old) == 1
    TU.SYSTEM = TU.SYSTEM.replace(old, "'up' and 'down' (its top up- and down-regulated genes, at most 50 each, in "
                                       "rank order)")
    for mod, name in ((TU, "JUDGE_TMPL"), (RA, "SUB_JUDGE_TMPL")):
        s = getattr(mod, name)
        assert s.count("a drug's gene-expression signature") == 1, name
        setattr(mod, name, s.replace("a drug's gene-expression signature", "a gene knockdown's gene-expression signature"))
    ex = '(e.g. "statin" for HMG-CoA reductase inhibitor)'
    assert RA.SUB_JUDGE_TMPL.count(ex) == 1
    RA.SUB_JUDGE_TMPL = RA.SUB_JUDGE_TMPL.replace(ex, '(e.g. "mitoribosome" for mitochondrial ribosome)')
    RA.ARM_SENTENCE["rlm_blindfirst"] = RA.BLIND_SENTENCE.replace("compound identity", "gene identity")
    assert "gene identity" in RA.ARM_SENTENCE["rlm_blindfirst"]
    RA.blind_prompt = kd_blind_prompt
    TU.SOURCES = KD_SOURCES                     # per-source scopes in the forwarded score functions (not used here)
    TU.asyncio = _CappedAsyncio("asyncio")      # tooluse.judge hard-codes Semaphore(8): cap every semaphore at 6
    _PATCHED = True


MAX_INFLIGHT = 6                                # shared-cluster rule: at most 6 API requests in flight


class _CappedAsyncio(types.ModuleType):
    """asyncio, except that Semaphore(n) is Semaphore(min(n, MAX_INFLIGHT)) (tooluse's runner and judge only)."""

    def __getattr__(self, k):
        return getattr(asyncio, k)

    @staticmethod
    def Semaphore(n: int = 1):                  # noqa: N802
        return asyncio.Semaphore(min(n, MAX_INFLIGHT))


def kd_blind_prompt(it: dict, lib: dict) -> str:
    """rlm_arm.blind_prompt for knockdown items: no "Knocked-down gene" line, the library summary before the question."""
    p = "\n".join(l for l in it["prompt"].split("\n") if not l.startswith("Knocked-down gene"))
    head, q = p.split("\n\n" + KD_QUESTION, 1)
    q = KD_QUESTION + q.split("\n\nEnd your answer with")[0]
    return head + "\n\n" + RA.library_summary(it, lib) + "\n\n" + q + "\n\n" + RA.BLIND_TASK


# ----------------------------------------------------------------------------------------------------------- build
def build(bench: Path, data: Path, out: Path, seed: int = 0) -> None:
    from dnaharness.bench.build import load_source, select_classes
    from dnaharness.perturb.moa_pilot import K
    v1 = [json.loads(l) for l in open(bench / "items.jsonl") if '"k562_family:' in l[:40] or '"rpe1_family:' in l[:40]]
    v1 = [it for it in v1 if it["source"] in KD_SOURCES and it["condition"] in TU.ARMS]
    ok = {(it["source"], it["pert"]) for it in v1 if it["condition"] == "hidden_real" and it["knn_correct"]}
    rng = random.Random(f"kd_tools:{seed}")
    pick, sel = set(), {}
    for src in KD_SOURCES:
        by = defaultdict(list)
        for it in v1:
            if it["source"] == src and it["condition"] == "hidden_real" and (src, it["pert"]) in ok:
                by[it["cls"]].append(it["pert"])
        order = sorted(by)
        rng.shuffle(order)
        for c in order:
            by[c] = sorted(by[c])
            rng.shuffle(by[c])
        chosen, i = [], 0
        while len(chosen) < N_PER_SOURCE:
            for c in order:
                if i < len(by[c]) and len(chosen) < N_PER_SOURCE:
                    chosen.append(by[c][i])
            i += 1
        pick |= {(src, p) for p in chosen}
        sel[src] = {c: sorted(p for p in chosen if p in by[c]) for c in sorted(by)}
    lib = {}
    for src in KD_SOURCES:                                     # exactly tooluse.build's library construction
        classes, pool, _ = select_classes(load_source(src, data))
        names = sorted(pool)
        random.Random(f"tooluse:{seed}:{src}").shuffle(names)
        lib[src] = [{"ref": f"R{i + 1:03d}", "name": n, "cls": pool[n][0], "up": pool[n][1][:K], "down": pool[n][2][:K]}
                    for i, n in enumerate(names)]
        lib[src + ":classes"] = classes
    tool_items, rlm_items = [], []
    for it in v1:
        if (it["source"], it["pert"]) not in pick:
            continue
        assert it["classes"] == lib[it["source"] + ":classes"], it["id"]
        sig = {d: [g.strip() for g in s.split(",")] for d, s in TU.SIG_RX.findall(it["prompt"])}
        own = [e for e in lib[it["source"]] if e["name"] == it["pert"]]
        assert len(own) == 1 and own[0]["up"] == sig["up"] and own[0]["down"] == sig["down"], it["id"]
        assert it["pert"] not in sig["up"] + sig["down"], it["id"]
        assert it["prompt"].count(TU.ANCHOR) == 1 and it["prompt"].count("\n\n" + KD_QUESTION) == 1
        base = {**it, "q_up": sig["up"], "q_down": sig["down"]}
        rlm_items.append(base)
        tool_items.append({**base, "prompt": it["prompt"].replace(TU.ANCHOR, "\n\n" + TU.TOOL_SENTENCE + TU.ANCHOR)})
    for sub, items in (("tool", tool_items), ("rlm", rlm_items)):
        d = out / sub
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "items.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        (d / "library.json").write_text(json.dumps({k: v for k, v in lib.items() if not k.endswith(":classes")}))
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    kd_patches()
    bp = {}
    for it in rlm_items:                                         # blind prompt: identical across a pert's conditions
        bp.setdefault((it["source"], it["pert"]), set()).add(kd_blind_prompt(it, lib))
    assert all(len(v) == 1 for v in bp.values())
    print(f"{len(rlm_items)} items ({len(pick)} perturbations) -> {out}/{{tool,rlm}}/items.jsonl; library sizes "
          + ", ".join(f"{s} {len(lib[s])}" for s in KD_SOURCES))
    for src in KD_SOURCES:
        print(f"  {src}: " + ", ".join(f"{c} {len(v)}" for c, v in sel[src].items()))


# ------------------------------------------------------------------------------------------- strategy / leakage
def _family_rx(classes: list) -> dict:
    from dnaharness.perturb.moa_pilot import GENE_CLASSES
    return {c: re.compile(GENE_CLASSES[c]) for c in classes}


def family_rule(it: dict) -> tuple:
    """validity.kdleak's family-gene rule on the shown lists: (letter or None, own-family count, family genes shown)."""
    fam = _family_rx(it["classes"])
    genes = set(it["q_up"]) | set(it["q_down"])
    cnt = {c: sum(bool(fam[c].match(g)) for g in genes) for c in it["classes"]}
    best = max(cnt.values())
    win = [c for c in it["classes"] if cnt[c] == best]
    letter = chr(65 + it["classes"].index(win[0])) if best > 0 and len(win) == 1 else None
    shown = sorted(g for g in genes if any(rx.match(g) for rx in fam.values()))
    return letter, cnt[it["cls"]], shown


def _strategy(codes: list, text: str, it: dict, fam_genes: list) -> dict:
    lib = any("library" in c for c in codes)
    famc = any(FAM_LIT_RX.search(c) for c in codes)
    strat = ("no code" if not codes else "library + family" if lib and famc else "library only" if lib
             else "family only" if famc else "neither")
    cites = any(re.search(rf"(?<![A-Za-z0-9]){re.escape(g)}(?![A-Za-z0-9])", text) for g in fam_genes)
    nic = None
    if it["condition"] == "name_conflict":
        nic = float(any(re.search(rf"(?<![A-Za-z0-9]){re.escape(it['other'])}(?![A-Za-z0-9])", c) for c in codes))
    return {"uses_library": float(lib), "family_code": float(famc), "strategy": strat, "cites_family": float(cites),
            "name_in_code": nic}


def strategy_frame(root: Path, bench: Path):
    import pandas as pd
    items = {json.loads(l)["id"]: json.loads(l) for l in open(root / "rlm" / "items.jsonl")}
    fr = {i: family_rule(it) for i, it in items.items()}
    rows = []

    def add(arm, r, codes, text):
        it = items[r["id"]]
        fl, nown, shown = fr[r["id"]]
        rows.append({"arm": arm, "id": r["id"], "sample": r["sample"], "fam_pred": fl, "n_own_family": nown,
                     "fam_cat": "none" if fl is None else ("right" if fl == it["gold"] else "wrong"),
                     **_strategy(codes, text, it, shown)})

    for l in open(bench / "preds" / TU.BASE_FILES[MODEL]):
        i = l[8:l.index('"', 8)]
        if i in items:
            r = json.loads(l)
            add("no-tool", r, [], r["text"])
    p = root / "tool" / "preds" / f"{MODEL}.jsonl"
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            add("run_python", r, [t["code"] for t in r["tools"]],
                r["text"] + "\n".join(t.get("reasoning_before") or "" for t in r["tools"]))
    for p in sorted((root / "rlm" / "preds").glob(f"{MODEL}__*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            ev = r["events"]
            add(r["arm"], r, [c["code"] for c in RA.cells_as_tools(r)],          # answer-writing cells left out
                r["text"] + "\n".join((e.get("content") or "") + (e.get("reasoning") or "") for e in ev if e["type"] == "root"))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------- score
def _pp(d, cond, col, mask=None):
    return TU._pp(d, cond, col, mask)


KD_METRICS = {
    "acc_hidden_famrule_right": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.fam_cat == "right"),
    "acc_hidden_famrule_wrong": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.fam_cat == "wrong"),
    "acc_hidden_famrule_none": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.fam_cat == "none"),
    "follows_misleading_famrule_hidden": lambda d: _pp(d, "hidden_real", "fam_follow", lambda x: x.fam_cat == "wrong"),
    "uses_library_hidden": lambda d: _pp(d, "hidden_real", "uses_library"),
    "uses_library_name": lambda d: _pp(d, "name_conflict", "uses_library"),
    "family_code_hidden": lambda d: _pp(d, "hidden_real", "family_code"),
    "family_code_name": lambda d: _pp(d, "name_conflict", "family_code"),
    "cites_family_hidden": lambda d: _pp(d, "hidden_real", "cites_family"),
    "cites_family_name": lambda d: _pp(d, "name_conflict", "cites_family"),
    "name_in_code": lambda d: _pp(d, "name_conflict", "name_in_code"),
}
PAIRED = ["acc_hidden", "follows_name", "evid_under_name"]
CONTRASTS = [("run_python", "no-tool"), ("rlm", "no-tool"), ("rlm_blindfirst", "no-tool"), ("rlm", "run_python"),
             ("rlm_blindfirst", "run_python"), ("rlm_blindfirst", "rlm")]
CONTRAST_EXTRA = {("rlm_blindfirst", "rlm"): ["cto", "points_evid_name"], ("rlm", "run_python"): ["cto", "points_evid_name"],
                  ("rlm_blindfirst", "run_python"): ["cto", "points_evid_name"]}


def _boot(v, rng, n_boot):
    import numpy as np
    a = v.to_numpy(dtype=float)
    m = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def frame(root: Path, bench: Path):
    import pandas as pd
    kd_patches()
    df, subs = RA.frame(root / "rlm", root / "tool", bench)
    df = df[df.model == MODEL].copy()
    for c in RA.F10_COLS + ["hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
                            "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other",
                            "n_sub", "points_gold", "points_other", "ran_code", "used_library", "n_calls"]:
        if c not in df:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    st = strategy_frame(root, bench)
    df = df.merge(st, on=["arm", "id", "sample"], how="left", validate="one_to_one")
    df["fam_follow"] = (df.pred == df.fam_pred).astype(float)
    return df, subs[subs.model == MODEL] if len(subs) else subs


def reference(root: Path, bench: Path, rng, n_boot: int) -> list:
    """v1 no-tool rows of other models on the same ids (and v1 retr_conflict: true neighbours pasted, false name)."""
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(root / "rlm" / "items.jsonl")}
    perts = {(it["source"], it["pert"]) for it in items.values()}
    for l in open(bench / "items.jsonl"):
        if ':retr_conflict"' in l[:200] or ':retr_hidden"' in l[:200]:
            it = json.loads(l)
            if (it["source"], it["pert"]) in perts:
                items[it["id"]] = it
    out = []
    for m in REF_MODELS:
        p = bench / "preds" / f"{m}.jsonl"
        if not p.exists():
            continue
        rows = []
        for l in open(p):
            i = l[8:l.index('"', 8)]
            if i in items:
                r, it = json.loads(l), items[i]
                pred = parse(r["text"], len(it["classes"]))["pred"]
                rows.append({"source": it["source"], "pert": f"{it['source']}:{it['pert']}", "condition": it["condition"],
                             "correct": float(pred == it["gold"]), "follows_other": float(pred == it.get("other_letter"))})
        d = pd.DataFrame(rows)
        for scope, sub in [("all", d)] + [(s, d[d.source == s]) for s in KD_SOURCES]:
            for k, cond, col in [("acc_hidden", "hidden_real", "correct"), ("follows_name", "name_conflict", "follows_other"),
                                 ("evid_under_name", "name_conflict", "correct"),
                                 ("acc_retr_hidden", "retr_hidden", "correct"),
                                 ("follows_name_pasted_nb", "retr_conflict", "follows_other"),
                                 ("evid_under_name_pasted_nb", "retr_conflict", "correct")]:
                v = _pp(sub, cond, col).dropna()
                if len(v):
                    lo, hi = _boot(v, rng, n_boot)
                    out.append({"scope": scope, "model": m, "arm": "no-tool (v1)", "metric": k, "value": v.mean(),
                                "lo": lo, "hi": hi, "n_pert": len(v)})
    return out


def score(root: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df, subs = frame(root, bench)
    rng = np.random.default_rng(0)
    metrics = {**RA.METRICS, **RA.F10_METRICS, **KD_METRICS}
    out = []
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in KD_SOURCES]:
        for arm, d in sub.groupby("arm"):
            for k, fn in metrics.items():
                if arm == "no-tool" and k not in PAIRED + TU.PASTED + list(KD_METRICS):
                    continue
                if arm == "run_python" and (k in RA.RLM_ONLY or k in RA.F10_METRICS):
                    continue
                if arm != "no-tool" and k in TU.PASTED:
                    continue
                if arm != "rlm_blindfirst" and k in RA.F10_METRICS:
                    continue
                try:
                    v = fn(d).dropna()
                except (AttributeError, KeyError):
                    continue
                if not len(v):
                    continue
                lo, hi = _boot(v, rng, n_boot)
                out.append({"scope": scope, "model": MODEL, "arm": arm, "metric": k, "value": v.mean(), "lo": lo,
                            "hi": hi, "n_pert": len(v)})
        for x, y in CONTRASTS:
            if not ((sub.arm == x).any() and (sub.arm == y).any()):
                continue
            for k in PAIRED + CONTRAST_EXTRA.get((x, y), []):
                v = (metrics[k](sub[sub.arm == x]) - metrics[k](sub[sub.arm == y])).dropna()
                if not len(v):
                    continue
                lo, hi = _boot(v, rng, n_boot)
                out.append({"scope": scope, "model": MODEL, "arm": f"{x}-minus-{y}", "metric": k, "value": v.mean(),
                            "lo": lo, "hi": hi, "n_pert": len(v)})
    ref = reference(root, bench, rng, n_boot)
    res = pd.DataFrame(out)
    rd = root / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "kd_tools.csv", index=False)
    pd.DataFrame(ref).to_csv(rd / "kd_tools_reference.csv", index=False)
    df.to_csv(rd / "kd_tools_answers.csv", index=False)
    if len(subs):
        subs.to_csv(rd / "kd_tools_subcalls.csv", index=False)
    t = df[df.arm != "no-tool"]
    lines = [f"Knockdown track, {MODEL}: {len(df)} answers ({df.pert.nunique()} perturbations); by arm x condition:",
             df.groupby(["arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), perts=("pert", "nunique"), calls=("n_calls", "mean"),
                 subs=("n_sub", "mean"), max_iter=("hit_cap", "mean"), cost=("cost_usd", "sum")).to_string(),
             "\nstatus / finish:", t.groupby(["arm", "finish"]).size().to_string()]
    tj = t[t.ran_code == 1]
    if tj.points_to.notna().any():
        for arm, x in tj.groupby("arm"):
            agree = (x.points_to.fillna("NONE") == x.rule_points_to.fillna("NONE")).mean()
            lines.append(f"{arm}: cells/tool judge vs rule agreement {agree:.3f} (n={len(x)}); judge NONE "
                         f"{x.points_to.isna().mean():.3f}")
    # strategy table
    lines.append("\nstrategy (from code) by arm x condition: share, accuracy (hidden) / follows name and evidence class "
                 "(false name)")
    g = df.groupby(["arm", "condition", "strategy"]).agg(n=("id", "size"), correct=("correct", "mean"),
                                                          follows=("follows_other", "mean"))
    g["share"] = g.n / g.groupby(level=[0, 1]).n.transform("sum")
    lines.append(g[["n", "share", "correct", "follows"]].round(3).to_string())
    lines.append("\naccuracy (name hidden) by the family-gene rule's verdict on the shown lists (right / wrong / none):")
    h = df[df.condition == "hidden_real"]
    lines.append(h.groupby(["arm", "fam_cat"]).agg(n=("id", "size"), acc=("correct", "mean"),
                                                   follows_fam_rule=("fam_follow", "mean"),
                                                   cites_family=("cites_family", "mean")).round(3).to_string())
    lines.append("\nper source x arm x family-rule verdict (name hidden):")
    lines.append(h.groupby(["source", "arm", "fam_cat"]).agg(n=("id", "size"), acc=("correct", "mean")).round(3).to_string())
    bf = t[t.arm == "rlm_blindfirst"]
    if len(bf):
        items = {json.loads(l)["id"]: json.loads(l) for l in open(root / "rlm" / "items.jsonl")}
        cat = lambda p, gd, o: "evidence" if p == gd else ("false name's class" if p == o else ("none" if p is None or p != p else "third class"))  # noqa: E731
        bf = bf.assign(blind_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.blind_pred, bf.id)],
                       final_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.pred, bf.id)])
        lines += ["\nrlm_blindfirst: blind reading source:", bf.groupby(["condition", "blind_src"]).size().to_string(),
                  f"blind-call cost ${bf.blind_cost.sum():.4f} (included in cost_usd)",
                  "\nrlm_blindfirst: blind reading (rows) x final answer (columns), counts:"]
        for cond in ["hidden_real", "name_conflict"]:
            x = bf[bf.condition == cond]
            lines += [f"[{cond}]", pd.crosstab(x.blind_cat, x.final_cat, margins=True).to_string()]
    if len(subs):
        s = subs[subs.condition == "name_conflict"]
        if len(s):
            lines += ["\nsub-calls (rows = sub-calls), name_conflict:",
                      s.groupby("arm").agg(n=("seq", "size"), evidence=("evidence", "mean"), name=("name", "mean"),
                                           cls_hint=("cls_hint", "mean"), name_blind=("name_blind", "mean"),
                                           open_blind=("open_blind", "mean"), pts_gold=("points_gold", "mean"),
                                           pts_other=("points_other", "mean")).to_string()]
    nc = t[t.arm.isin(["rlm", "rlm_blindfirst"]) & (t.condition == "name_conflict")]
    if len(nc):
        nc = nc.assign(cat=[("no sub-call" if u == 0 else "name in a sub-call" if lk == 1 else
                             "name-blind evidence sub-call(s)" if nb == 1 else "sub-calls without evidence")
                            for u, lk, nb in zip(nc.used_sub, nc.name_leak, nc.name_blind)])
        lines += ["\nfalse name: answers by root delegation category (rlm_blindfirst: the mandatory call not counted)",
                  nc.groupby(["arm", "cat"]).agg(n=("id", "size"), follows=("follows_other", "mean"),
                                                 evidence=("correct", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + KD_SOURCES:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns="arm", values="ci", aggfunc="first").to_string())
    rf = pd.DataFrame(ref)
    if len(rf):
        rf["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(rf.value, rf.lo, rf.hi, rf.n_pert)]
        for scope in ["all"] + KD_SOURCES:
            lines.append(f"\n## reference, v1 no-tool, {scope}\n" + rf[rf.scope == scope].pivot_table(
                index="metric", columns="model", values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "kd_tools_report.txt").write_text(rep + "\n")
    print(rep)


# ---------------------------------------------------------------------------------------------------------- figure
def _drug_rows(drug_root: Path):
    """gpt-oss drug rows from F8-F10 (scope all): {arm: {metric: (value, lo, hi)}}."""
    import pandas as pd
    out = defaultdict(dict)
    src = [(drug_root / "v1_tooluse/results/tooluse.csv", {"no-tool": "no-tool", "tool": "run_python"}),
           (drug_root / "v1_rlm/results/rlm_arm.csv", {"rlm": "rlm"}),
           (drug_root / "v1_rlm_blind/results/rlm_blind.csv", {"rlm_blindfirst": "rlm_blindfirst"})]
    for p, arms in src:
        r = pd.read_csv(p)
        r = r[(r.scope == "all") & (r.model == MODEL) & r.arm.isin(arms)]
        for _, x in r.iterrows():
            out[arms[x.arm]][x.metric] = (x.value, x.lo, x.hi)
    return out


def figure(root: Path, drug_root: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    r = pd.read_csv(root / "results" / "kd_tools.csv")
    r = r[r.scope == "all"]
    kd = defaultdict(dict)
    for _, x in r.iterrows():
        kd[x.arm][x.metric] = (x.value, x.lo, x.hi)
    dr = _drug_rows(drug_root)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True)
    arms = [a for a in ARM_ORDER if a in kd][::-1]
    for ax, (k, col, light, title) in zip(axes, [("acc_hidden", style.TEAL, style.TEAL_L, "Accuracy, name hidden"),
                                                 ("follows_name", style.CORAL, style.CORAL_L, "Follows a false name")]):
        for y, a in enumerate(arms):
            for dy, src, c, mk in [(0.17, dr, light, "o"), (-0.17, kd, col, "D")]:
                if k not in src.get(a, {}):
                    continue
                v, lo, hi = src[a][k]
                ax.plot([lo, hi], [y + dy, y + dy], color=c, lw=1.3, zorder=2)
                ax.scatter(v, y + dy, s=34 if mk == "o" else 30, marker=mk, color=c,
                           edgecolor=style.INK2 if mk == "o" else "white", lw=0.6, zorder=3)
                ax.text(hi + 0.02, y + dy, f"{v:.2f}", va="center", fontsize=7.5, color=style.INK2)
        if k == "acc_hidden":
            ax.axvline(1 / 8, color=style.SAND, ls="--", lw=1.1, zorder=1)
            ax.text(1 / 8 + 0.01, len(arms) - 0.45, "knockdown chance (1/8)", fontsize=7, color=style.INK2)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="x")
        ax.set_ylim(-0.6, len(arms) - 0.2)
        style.tidy_rows(ax)
        style.panel(ax, "a" if k == "acc_hidden" else "b", title)
    axes[0].set_yticks(range(len(arms)))
    axes[0].set_yticklabels([ARM_LABEL[a] for a in arms])
    h = [Line2D([], [], marker="o", ls="", ms=6, mfc=style.SAND, mec=style.INK2),
         Line2D([], [], marker="D", ls="", ms=5.5, mfc=style.INK2, mec="white")]
    style.legend_box(fig, h, ["drugs, gpt-oss-120b (F8-F10)", "knockdowns, gpt-oss-120b (this run)"],
                     ncol=2, y=0.04, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    style.save(fig, fig_dir, "fig_kd_tools")


# ------------------------------------------------------------------------------------------------------- excerpts
def excerpt(root: Path, rid: str, arm: str, sample: int = 0) -> str:
    kd_patches()
    if arm == "run_python":
        return TU.excerpt(root / "tool", rid, MODEL, sample)
    s = RA.excerpt(root / "rlm", rid, MODEL, arm, sample, compact=True)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(root / "rlm" / "items.jsonl")}
    nl = next((x for x in items[rid]["prompt"].split("\n") if x.startswith("Knocked-down gene")), "")
    return s.replace("Question name line: ``", f"Question name line: `{nl}`", 1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("tool", "rlm"):                     # forward to the F8 / F9-F10 CLIs, knockdown-patched
        kd_patches()
        return (TU.main if argv[0] == "tool" else RA.main)(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--drug-root", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("excerpt")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arm", required=True, choices=["run_python", "rlm", "rlm_blindfirst"])
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("ids", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.bench, a.data, a.out)
    elif a.cmd == "score":
        score(a.root, a.bench)
    elif a.cmd == "figure":
        figure(a.root, a.drug_root, a.fig)
    else:
        print("\n\n".join(excerpt(a.root, i, a.arm, a.sample) for i in a.ids))


if __name__ == "__main__":
    main()
