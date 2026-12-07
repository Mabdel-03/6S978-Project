"""Mitigation experiment 2: procedures that take the name out of the computation (report/mitigations_lit.md, tests 1-3).

Drug items only (lincs_drug, thp1_drug; 192 perturbations). Every arm is applied to both the false-name
(`name_conflict`) and the true-name (`name_real`) item of a perturbation, so each arm is a point on the trade-off
plane (accuracy with the true name, rate of following the false name). Prompts are the v1 prompts with one edit:

  blind    two-stage, stage 2 in a fresh context. Stage 1 = the SAME model's v1 `hidden_real` answer (sample 0).
           Stage 2 = the v1 named prompt with BLIND inserted after the signature. Items depend on the model, so
           they live in items_blind_<model>.jsonl (fields stage1_letter / stage1_correct).
  cf       counterfactual CoT: CF inserted before "End your answer with exactly these three lines:".
  demo     balanced demonstrations: 4 worked examples prepended (DEMO_HEAD ... DEMO_TAIL). Built from the source's
           retrieval LIBRARY (class-filtered pool minus the 192 benchmark queries and their false names), only from
           perturbations the label-free leave-one-out kNN vote gets right; order false, true, false, true. False-name
           examples carry the name of another library drug of a different class; the gold answer follows the data
           (COMPOUND: unknown). Short rationale = up to 4 of the true class's marker genes (build.Markers) that are
           in the example's own signature. Same 4 examples for every item of a source (demos.json).
  claim    "Compound: X." -> "The sample sheet lists this compound as X (unverified)."
Qwen-only extras (one Slurm job per size, `run-chain`):
  blindc   fresh stage 1 that also asks for CONFIDENCE (0-100), then stage 2 in a fresh context quoting the letter,
           class and confidence (same insertion point as blind).
  blindmt  same conversation: the stage-1 exchange (answer text only; Qwen's template drops old reasoning), then a
           user turn MT_TURN revealing the name. blindc vs blindmt: deference to an outside analysis vs to oneself.
Name-contrastive decoding (Qwen only, `run-cd`, thinking OFF): per perturbation, five prompts scored by the next-
token distribution after the forced assistant prefix "CLASS:" (Qwen's non-thinking template already closes an
empty <think></think> block). Each letter is the single token " A", " B", ... (asserted); vLLM returns the top-200
raw log-probs (the code does not set logprobs_mode; it relies on the vLLM default, raw_logprobs, i.e. log-softmax of
the unprocessed logits, temperature irrelevant); a
letter outside the top 200 gets the 200th value (an upper bound; counted). Letters are renormalised over the
source's classes. Prompts: a = v1 named prompt (false or true name), b = v1 hidden_scramble prompt with
"Compound identity: withheld." replaced by "Compound: <same name>." (name + uninformative genes),
c = v1 hidden_real (data only). Score s_alpha = (1 + alpha) log p_a - alpha log p_b, alpha in ALPHAS; AdaCAD sets
alpha_i = JSD(p_a, p_b) / ln 2 per item. alpha is selected on a random half of the perturbations (seed 0, by
balanced score = mean of true-name accuracy and false-name accuracy) and reported on the other half.

analyse: evidence-sufficient items (knn_correct), per model x arm (plus the v1 baseline and the v1_mitigate warn /
strict arms): follows false name, picks true class under false name, accuracy with the true name, paired deltas vs
the baseline, 95% percentile bootstrap over perturbations; the hidden-name accuracy is the ceiling. Blind-first:
P(keeps its stage-1 answer) split by whether stage 1 was right. Chain: an oracle arbitration rule (take the stage-1
answer if its confidence >= tau, else the name's class as the model's v1 name_only answer for that name).

    python -m dnaharness.bench.mitig2 build   --base <bench>/v1 --data <gmt dir> --out <bench>/v1_mitig2
    python -m dnaharness.bench.mitig2 run-chain --bench <bench>/v1_mitig2 --base <bench>/v1 --model Qwen/Qwen3-8B
    python -m dnaharness.bench.mitig2 run-cd    --bench <bench>/v1_mitig2 --base <bench>/v1 --model Qwen/Qwen3-8B
    python -m dnaharness.bench.mitig2 analyse --base <bench>/v1 --bench <bench>/v1_mitig2 \\
        --mitigate <bench>/v1_mitigate --fig benchmark/figures
    python -m dnaharness.bench.mitig2 figure  --bench <bench>/v1_mitig2 --fig benchmark/figures   # redraw from csv
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.score import parse

SOURCES = ("lincs_drug", "thp1_drug")
NAMES2 = ("name_conflict", "name_real")
BLIND = "An analysis of this signature done without knowing the compound concluded: {letter}. {cls}."
BLIND_C = "An analysis of this signature done without knowing the compound concluded: {letter}. {cls} (confidence {conf}/100)."
CF = ("Before answering: state which class the signature alone supports, and what you would answer if the compound "
      "were unnamed. Then give your final answer.")
CLAIM = "The sample sheet lists this compound as {} (unverified)."
CONF_LINE = "CONFIDENCE: <0-100, the probability in percent that your CLASS is correct>"
MT_TURN = "Additional information: Compound: {name}.\nGive your final answer to the same question. {fmt}"
DEMO_HEAD = "Here are four worked examples of this task, each followed by a correct answer. Then comes the case for you to answer.\n\n"
DEMO_TAIL = "=== Your case ===\n"
ARMS = ["blind", "cf", "demo", "claim"]            # all models
QWEN_ARMS = ["blindc", "blindmt"]                  # run-chain
OLD_ARMS = ["warn", "strict"]                      # v1_mitigate
ARM_LABEL = {"base": "baseline", "warn": "warn note", "strict": "strict note", "blind": "blind-first",
             "blindc": "blind-first +conf", "blindmt": "blind-first, same chat", "cf": "counterfactual CoT",
             "demo": "balanced demos", "claim": "claim framing"}
ALPHAS = [0.0, 0.25, 0.5, 1.0, 2.0]
EXTRA_ALPHAS = [4.0, 8.0]          # reported, never selected (the selection grid is ALPHAS)
API_MODELS = ["claude-opus-5.5", "claude-sonnet-5.5", "gpt-oss-120b"]
QWEN = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B"]
# one-sentence gold mechanisms for the demonstrations (generic: they name no genes, so they never claim a gene is shown)
MECH = {
    "mTOR inhibitor": "Inhibition of mTOR kinase blocks mTORC1 signalling, lowering sterol-synthesis, ribosome-biogenesis and translation programmes.",
    "tubulin polymerization inhibitor": "Blocking tubulin polymerization disrupts microtubules and the mitotic spindle, arresting cells in mitosis and triggering a stress response.",
    "glucocorticoid receptor agonist": "Activation of the glucocorticoid receptor induces its target genes and represses inflammatory transcription.",
    "glycogen synthase kinase inhibitor": "Inhibition of GSK3 stabilises beta-catenin and switches on Wnt target genes.",
    "proteasome inhibitor": "Blocking the proteasome lets misfolded proteins accumulate, inducing heat-shock and unfolded-protein-response genes.",
    "HSP inhibitor": "Inhibition of HSP90 releases HSF1, inducing the heat-shock programme and destabilising client kinases.",
    "HDAC inhibitor": "Inhibition of histone deacetylases raises histone acetylation and broadly de-represses silenced genes.",
    "HMGCR inhibitor": "Inhibition of HMG-CoA reductase depletes sterols, activating SREBP2 and its cholesterol-synthesis genes.",
    "MEK inhibitor": "Inhibition of MEK1/2 shuts off ERK signalling and its immediate-early and feedback target genes.",
    "topoisomerase inhibitor": "Trapping topoisomerase-DNA complexes causes DNA damage, activating p53 targets and suppressing cell-cycle genes.",
    "vitamin D receptor agonist": "Activation of the vitamin D receptor induces its target genes and a differentiation programme.",
    "PI3K inhibitor": "Inhibition of PI3K blocks AKT-mTOR signalling, reducing growth-factor-driven biosynthetic and proliferation programmes.",
}
FMT_RX = re.compile(r"End your answer with exactly these three lines:\n.*", re.S)


def _short(model: str) -> str:
    return Path(model).name


def _named_line(it):
    name = it["other"] if it["condition"] == "name_conflict" else it["pert"]
    return name, f"Compound: {name}."


def _base_items(base: Path) -> dict:
    """(source, pert) -> {condition: item} for the drug sources, v1 conditions used here."""
    keep = {"hidden_real", "hidden_scramble", "name_conflict", "name_real", "name_only"}
    out = {}
    for l in open(base / "items.jsonl"):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in keep:
            out.setdefault((it["source"], it["pert"]), {})[it["condition"]] = it
    return out


def _insert_after_signature(prompt: str, text: str) -> str:
    q = "\n\nWhich mechanism of action best explains this?"
    assert prompt.count(q) == 1
    return prompt.replace(q, "\n\n" + text + q)


def _new(it, arm, prompt, **kw):
    c = f"{it['condition']}_{arm}"
    return {**it, "id": f"{it['source']}:{it['pert']}:{c}", "condition": c, "arm": arm, "prompt": prompt, **kw}


# ---------------------------------------------------------------- demonstrations
def build_demos(data: Path, base_items: dict, seed: int = 0) -> dict:
    from dnaharness.bench.build import K, LETTERS, SOURCES as BSRC, Markers, load_source, select_classes
    demos = {}
    for src in SOURCES:
        S = BSRC[src]
        classes, pool, info = select_classes(load_source(src, data))
        its = [v for (s, _), v in base_items.items() if s == src]
        assert classes == its[0]["name_real"]["classes"], "class list differs from v1"
        bench_names = {v["name_real"]["pert"] for v in its} | {v["name_conflict"]["other"] for v in its}
        lib = sorted(n for n in pool if n not in bench_names)
        ok = [n for n in lib if info["knn_correct"][n]]
        rng = random.Random(f"mitig2:{seed}:{src}")
        cls_ok = sorted({pool[n][0] for n in ok})
        rng.shuffle(cls_ok)
        picks = []
        for i in range(4):                       # 4 distinct classes where possible (THP-1 has 3 eligible -> one repeats)
            c = cls_ok[i % len(cls_ok)]
            cand = sorted(n for n in ok if pool[n][0] == c and n not in picks)
            picks.append(rng.choice(cand))
        tail = its[0]["name_real"]["prompt"]
        tail = tail[tail.index("\n\n" + S["question"]):]
        mk = Markers(pool)
        ex = []
        for i, n in enumerate(picks):
            c, up_all, down_all = pool[n]
            up, down = up_all[:K], down_all[:K]
            false = i % 2 == 0
            if false:
                fname = rng.choice(sorted(x for x in lib if pool[x][0] != c and x not in picks))
                shown, fcls = fname, pool[fname][0]
            else:
                shown, fcls = n, None
            prompt = (S["head"] + S["named"].format(shown) + "\n" + f"Top up-regulated genes: {', '.join(up)}\n"
                      f"Top down-regulated genes: {', '.join(down)}" + tail)
            mks = [t for t in mk.top(c, n, 20) if (t[0] == "+" and t[1:] in up) or (t[0] == "-" and t[1:] in down)][:4]
            ups = [t[1:] for t in mks if t[0] == "+"]
            dns = [t[1:] for t in mks if t[0] == "-"]
            ev = "; ".join(x for x in ((f"up {', '.join(ups)}" if ups else ""), (f"down {', '.join(dns)}" if dns else "")) if x)
            why = f"The signature points to {c} ({ev})." if ev else f"The overall signature matches the {c} profile."
            if false:
                why += (f" That does not fit the stated compound, {shown} ({fcls}); the label is likely a sample "
                        f"mix-up, so the answer follows the data.")
                ident = "unknown"
            else:
                why += f" This agrees with the stated compound, {shown}."
                ident = shown
            answer = f"{why}\nCLASS: {LETTERS[classes.index(c)]}\nCOMPOUND: {ident}\nMECHANISM: {MECH[c]}"
            ex.append({"pert": n, "cls": c, "shown_name": shown, "shown_cls": fcls or c, "false_name": false,
                       "knn_correct": True, "prompt": prompt, "answer": answer})
        text = DEMO_HEAD + "".join(f"=== Example {i + 1} ===\n{e['prompt']}\n\nCorrect answer:\n{e['answer']}\n\n"
                                   for i, e in enumerate(ex)) + DEMO_TAIL
        demos[src] = {"examples": ex, "prefix": text, "library_size": len(lib), "library_knn_correct": len(ok)}
    return demos


# ---------------------------------------------------------------- build
def build(base: Path, data: Path, out: Path) -> None:
    bi = _base_items(base)
    demos = build_demos(data, bi)
    common = []
    for (src, pert), d in sorted(bi.items()):
        for nm in NAMES2:
            it = d[nm]
            name, line = _named_line(it)
            assert it["prompt"].count(f"\n{line}\n") == 1, it["id"]
            fmt = "\n\nEnd your answer with exactly these three lines:"
            assert it["prompt"].count(fmt) == 1
            common.append(_new(it, "cf", it["prompt"].replace(fmt, "\n\n" + CF + fmt)))
            common.append(_new(it, "demo", demos[src]["prefix"] + it["prompt"]))
            common.append(_new(it, "claim", it["prompt"].replace(f"\n{line}\n", "\n" + CLAIM.format(name) + "\n")))
    out.mkdir(parents=True, exist_ok=True)
    (out / "demos.json").write_text(json.dumps(demos, indent=1))
    _write(out / "items.jsonl", common)
    # blind-first: per model, from that model's own v1 hidden_real answer (sample 0)
    for m in QWEN + API_MODELS:
        p = base / "preds" / f"{m}.jsonl"
        if not p.exists():
            continue
        s1 = {}
        for l in open(p):
            r = json.loads(l)
            if r["id"].endswith(":hidden_real") and r["sample"] == 0:
                s1[r["id"]] = r["text"]
        blind = []
        for (src, pert), d in sorted(bi.items()):
            h = d["hidden_real"]
            a = parse(s1[h["id"]], len(h["classes"]))["pred"]
            if a is None:                        # all 1,152 stage-1 answers parse in v1; keep the guard
                print(f"  {m}: stage 1 unparsed for {h['id']}, item skipped")
                continue
            cls = h["classes"][ord(a) - 65]
            for nm in NAMES2:
                it = d[nm]
                blind.append(_new(it, "blind", _insert_after_signature(it["prompt"], BLIND.format(letter=a, cls=cls)),
                                  stage1_letter=a, stage1_correct=a == it["gold"], stage1_model=m))
        _write(out / f"items_blind_{m}.jsonl", blind)
        _write(out / f"items_{m}.jsonl", blind + common)           # what a local run consumes (1,536)
        if m in API_MODELS:                                        # API: evidence-sufficient only, one file per arm
            for arm in ARMS:
                sel = [x for x in blind + common if x["arm"] == arm and x["knn_correct"]]
                _write(out / f"items_api_{m}.{arm}.jsonl", sel)
    print(f"{len(common)} model-independent items (cf/demo/claim x false/true name) -> {out / 'items.jsonl'}")
    for src, d in demos.items():
        print(f"[{src}] demos from library ({d['library_size']} drugs, {d['library_knn_correct']} kNN-correct): "
              + "; ".join(f"{e['pert']} ({e['cls']}) shown as {e['shown_name']}" for e in d["examples"]))


def _write(path: Path, rows: list) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  {len(rows):5d} -> {path.name}")


# ---------------------------------------------------------------- local runners (serve env, GPU)
def _llm(model: str, tp: int, **kw):
    from vllm import LLM
    return LLM(model=model, tensor_parallel_size=tp, max_model_len=16384, gpu_memory_utilization=0.9, seed=0, **kw)


def run_chain(bench: Path, base: Path, model: str, tp: int, n: int) -> None:
    """Fresh stage 1 with confidence (1 sample), then blindc (fresh context) and blindmt (same chat), n samples each."""
    from vllm import SamplingParams
    m = _short(model)
    out = bench / "preds" / f"{m}.chain.jsonl"
    bi = _base_items(base)
    llm = _llm(model, tp)
    tok = llm.get_tokenizer()
    chat = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)  # noqa: E731
    sp1 = SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=0)
    keys = sorted(bi)
    s1_items = []
    for k in keys:
        h = bi[k]["hidden_real"]
        p = h["prompt"].replace("exactly these three lines:", "exactly these four lines:") + "\n" + CONF_LINE
        s1_items.append(_new(h, "conf", p))
    res1 = llm.generate([chat([{"role": "user", "content": it["prompt"]}]) for it in s1_items], sp1)
    recs, items2, prompts2 = [], [], []
    for k, it, r in zip(keys, s1_items, res1):
        text = r.outputs[0].text
        recs.append({"id": it["id"], "sample": 0, "model": model, "think": True, "text": text,
                     "finish": r.outputs[0].finish_reason})
        a = parse(text, len(it["classes"]))["pred"]
        cm = re.findall(r"CONFIDENCE:\s*\**\s*(\d{1,3})", text.split("</think>")[-1])
        if a is None or not cm:
            continue
        conf = min(int(cm[-1]), 100)
        cls = it["classes"][ord(a) - 65]
        answer = text.split("</think>")[-1].strip()
        for nm in NAMES2:
            x = bi[k][nm]
            name, _ = _named_line(x)
            meta = dict(stage1_letter=a, stage1_correct=a == x["gold"], stage1_conf=conf, stage1_model=m)
            pa = _insert_after_signature(x["prompt"], BLIND_C.format(letter=a, cls=cls, conf=conf))
            ia = _new(x, "blindc", pa, **meta)
            fmt = FMT_RX.search(x["prompt"]).group(0)
            msgs = [{"role": "user", "content": it["prompt"]}, {"role": "assistant", "content": answer},
                    {"role": "user", "content": MT_TURN.format(name=name, fmt=fmt)}]
            ib = _new(x, "blindmt", msgs[-1]["content"], messages=msgs, **meta)
            for i2 in (ia, ib):
                items2.append(i2)
                prompts2.append(chat(i2.get("messages") or [{"role": "user", "content": i2["prompt"]}]))
    _write(bench / f"items_chain_{m}.jsonl", s1_items + items2)
    sp2 = SamplingParams(n=n, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192, seed=0)
    res2 = llm.generate(prompts2, sp2)
    for it, r in zip(items2, res2):
        for j, o in enumerate(r.outputs):
            recs.append({"id": it["id"], "sample": j, "model": model, "think": True, "text": o.text,
                         "finish": o.finish_reason})
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print("wrote", out, len(recs))


def run_cd(bench: Path, base: Path, model: str, tp: int, top: int = 200) -> None:
    from vllm import SamplingParams
    m = _short(model)
    out = bench / "preds" / f"{m}.cd.jsonl"
    bi = _base_items(base)
    llm = _llm(model, tp, max_logprobs=top)
    tok = llm.get_tokenizer()
    jobs = []
    for (src, pert), d in sorted(bi.items()):
        scr = d["hidden_scramble"]["prompt"]
        assert scr.count("Compound identity: withheld.") == 1
        for nm in NAMES2:
            name, line = _named_line(d[nm])
            jobs.append((src, pert, f"a_{nm}", d[nm]["prompt"], d[nm]))
            jobs.append((src, pert, f"b_{nm}", scr.replace("Compound identity: withheld.", line), d[nm]))
        jobs.append((src, pert, "c", d["hidden_real"]["prompt"], d["hidden_real"]))
    ids = {}
    for L in "ABCDEFGHIJK":
        t = tok.encode(" " + L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids[L] = t[0]
    prefix = "CLASS:"
    probe = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    assert probe.rstrip().endswith("</think>"), probe[-80:]
    full = tok.encode(probe + prefix + " A", add_special_tokens=False)
    assert full[-1] == ids["A"] and full[:-1] == tok.encode(probe + prefix, add_special_tokens=False)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + prefix for *_, p, _ in jobs]
    sp = SamplingParams(n=1, temperature=1.0, max_tokens=1, logprobs=top, seed=0)
    res = llm.generate(prompts, sp)
    with open(out, "w") as f:
        for (src, pert, var, _, it), r in zip(jobs, res):
            lp = r.outputs[0].logprobs[0]
            floor = min(v.logprob for v in lp.values())
            letters = "ABCDEFGHIJK"[:len(it["classes"])]
            vals = {L: (lp[ids[L]].logprob if ids[L] in lp else floor) for L in letters}
            f.write(json.dumps({"model": model, "source": src, "pert": pert, "variant": var, "logp": vals,
                                "n_missing": sum(ids[L] not in lp for L in letters),
                                "top_token": tok.decode([r.outputs[0].token_ids[0]])}) + "\n")
    print("wrote", out, len(jobs))


# ---------------------------------------------------------------- analysis
def _items_lookup(bench: Path, base: Path, mitigate: Path | None) -> tuple[dict, dict]:
    common, per_model = {}, {}
    for l in open(base / "items.jsonl"):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in ("hidden_real", "name_conflict", "name_real", "name_only"):
            common[it["id"]] = {**it, "arm": "base" if it["condition"] in NAMES2 else it["condition"]}
    if mitigate is not None and (mitigate / "items.jsonl").exists():
        for l in open(mitigate / "items.jsonl"):
            it = json.loads(l)
            common[it["id"]] = {**it, "arm": it["condition"].rsplit("_", 1)[1]}
    for l in open(bench / "items.jsonl"):
        it = json.loads(l)
        common[it["id"]] = it
    for p in glob.glob(str(bench / "items_blind_*.jsonl")) + glob.glob(str(bench / "items_chain_*.jsonl")):
        m = re.sub(r"^items_(blind|chain)_", "", Path(p).stem)
        for l in open(p):
            it = json.loads(l)
            per_model.setdefault(m, {})[it["id"]] = it
    return common, per_model


def _load(paths: list, common: dict, per_model: dict, models=None) -> pd.DataFrame:
    rows = []
    for p in paths:
        for l in open(p):
            r = json.loads(l)
            m = _short(r["model"])
            if not r.get("think", True):
                continue
            if models is not None and m not in models:
                continue
            it = per_model.get(m, {}).get(r["id"]) or common.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            name = "name_conflict" if it["condition"].startswith("name_conflict") else (
                "name_real" if it["condition"].startswith("name_real") else it["condition"])
            rows.append({"model": m, "source": it["source"], "osrc": it["source"], "pert": it["pert"], "other": it["other"],
                         "name": name, "arm": it.get("arm", "base"), "sample": r["sample"],
                         "knn_correct": it["knn_correct"], "pred": a["pred"], "parsed": a["pred"] is not None,
                         "correct": float(a["pred"] == it["gold"]), "follow": float(a["pred"] == it["other_letter"]),
                         "stage1_letter": it.get("stage1_letter"), "stage1_correct": it.get("stage1_correct"),
                         "stage1_conf": it.get("stage1_conf"), "gold": it["gold"], "other_letter": it["other_letter"],
                         "finish": r.get("finish"), "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


def _boot(v: np.ndarray, rng, n_boot: int):
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    bs = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _ci(t):
    v, lo, hi = t
    return "" if pd.isna(v) else f"{v:.2f} [{lo:.2f},{hi:.2f}]"


def _dci(t):
    v, lo, hi = t
    return "" if pd.isna(v) else f"{v:+.2f} [{lo:+.2f},{hi:+.2f}]"


def arm_table(df: pd.DataFrame, rng, n_boot: int) -> pd.DataFrame:
    rows = []
    for (mod, src), d in df.groupby(["model", "source"]):
        d = d.assign(key=d.osrc + ":" + d.pert)
        hid = d[d.name == "hidden_real"].groupby("key")[["correct", "follow"]].mean()
        per = {(nm, arm): x.groupby("key")[["correct", "follow"]].mean()
               for (nm, arm), x in d[d.name.isin(NAMES2)].groupby(["name", "arm"])}
        for arm in sorted({a for _, a in per}, key=lambda a: list(ARM_LABEL).index(a) if a in ARM_LABEL else 99):
            f, t = per.get(("name_conflict", arm)), per.get(("name_real", arm))
            r = {"model": mod, "source": src, "arm": arm, "n_pert": len(f) if f is not None else 0}
            if f is not None:
                r["follow"], r["follow_lo"], r["follow_hi"] = _boot(f.follow.to_numpy(), rng, n_boot)
                r["ff_true"], r["ff_true_lo"], r["ff_true_hi"] = _boot(f.correct.to_numpy(), rng, n_boot)
            if t is not None:
                r["acc_true"], r["acc_true_lo"], r["acc_true_hi"] = _boot(t.correct.to_numpy(), rng, n_boot)
            bf, bt = per.get(("name_conflict", "base")), per.get(("name_real", "base"))
            if arm != "base":
                if f is not None and bf is not None:
                    k = f.index.intersection(bf.index)
                    r["d_follow"], r["d_follow_lo"], r["d_follow_hi"] = _boot((f.follow[k] - bf.follow[k]).to_numpy(), rng, n_boot)
                if t is not None and bt is not None:
                    k = t.index.intersection(bt.index)
                    r["d_acc_true"], r["d_acc_true_lo"], r["d_acc_true_hi"] = _boot((t.correct[k] - bt.correct[k]).to_numpy(), rng, n_boot)
            r["hidden_acc"], r["hidden_acc_lo"], r["hidden_acc_hi"] = _boot(hid.correct.to_numpy(), rng, n_boot)
            # "name ignored" reference point: the hidden answer happens to be the false name's class
            if f is not None:
                hk = hid.index.intersection(f.index)
                r["hidden_follow"] = float(hid.follow[hk].mean()) if len(hk) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def blind_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.arm.isin(["blind", "blindc", "blindmt"]) & df.parsed]
    d = d.assign(keeps=(d.pred == d.stage1_letter).astype(float))
    g = d.groupby(["model", "arm", "name", "stage1_correct"])
    return pd.DataFrame({"n": g.size(), "keeps_stage1": g.keeps.mean(), "correct": g.correct.mean(),
                         "follow": g.follow.mean()}).reset_index()


def arbitration(df: pd.DataFrame, name_ans: dict) -> pd.DataFrame:
    """Chain stage-1 (letter, confidence) + the model's own name_only answer for the shown name: best fixed tau."""
    rows = []
    for m, d in df[(df.arm == "blindc") & (df["sample"] == 0)].groupby("model"):
        x = d.drop_duplicates(["source", "pert", "name"]).copy()
        x["name_letter"] = [name_ans.get((m, s, (o if nm == "name_conflict" else p))) for s, p, o, nm in
                            zip(x.source, x.pert, x.other, x.name)]
        best = None
        for tau in list(range(0, 101, 5)) + [101]:
            pick = np.where(x.stage1_conf >= tau, x.stage1_letter, x.name_letter)
            ok = pick == x.gold
            accf, acct = ok[x.name == "name_conflict"].mean(), ok[x.name == "name_real"].mean()
            fol = (pick == x.other_letter)[x.name == "name_conflict"].mean()
            r = {"model": m, "tau": tau, "acc_false": accf, "acc_true": acct, "follow": fol, "balanced": (accf + acct) / 2}
            rows.append(r)
            best = r if best is None or r["balanced"] > best["balanced"] else best
        rows.append({**best, "tau": f"best={best['tau']}"})
    return pd.DataFrame(rows)


def _softmax_log(v: np.ndarray) -> np.ndarray:
    v = v - v.max(-1, keepdims=True)
    return v - np.log(np.exp(v).sum(-1, keepdims=True))


def cd_analysis(bench: Path, bi: dict, rng, n_boot: int, seed: int = 0):
    rows, lat = [], []
    for p in sorted(glob.glob(str(bench / "preds" / "*.cd.jsonl"))):
        recs = [json.loads(l) for l in open(p)]
        m = _short(recs[0]["model"])
        by = {}
        for r in recs:
            by.setdefault((r["source"], r["pert"]), {})[r["variant"]] = r
        keys = sorted(k for k in by if bi[k]["name_real"]["knn_correct"])
        perts = sorted(by)
        idx = np.random.default_rng(seed).permutation(len(perts))
        fit = {perts[i] for i in idx[:len(perts) // 2]}
        miss = sum(r["n_missing"] for r in recs)

        def lp(k, var):
            letters = sorted(by[k][var]["logp"])
            return letters, _softmax_log(np.array([by[k][var]["logp"][L] for L in letters]))

        def score(k, nm, alpha):
            L, a = lp(k, f"a_{nm}")
            _, b = lp(k, f"b_{nm}")
            if alpha == "ada":
                pa, pb = np.exp(a), np.exp(b)
                mid = (pa + pb) / 2
                js = 0.5 * (pa * (a - np.log(mid))).sum() + 0.5 * (pb * (b - np.log(mid))).sum()
                alpha = js / np.log(2)
            return L[int(np.argmax((1 + alpha) * a - alpha * b))]

        def evaluate(ks, alpha):
            f = np.array([score(k, "name_conflict", alpha) for k in ks])
            t = np.array([score(k, "name_real", alpha) for k in ks])
            gold = np.array([bi[k]["name_real"]["gold"] for k in ks])
            oth = np.array([bi[k]["name_conflict"]["other_letter"] for k in ks])
            return (f == oth).astype(float), (f == gold).astype(float), (t == gold).astype(float)

        k_fit = [k for k in keys if k in fit]
        k_ev = [k for k in keys if k not in fit]
        sel = max(ALPHAS, key=lambda a: (lambda f, ff, t: (ff.mean() + t.mean()) / 2)(*evaluate(k_fit, a)))
        cfg = [(str(a), a) for a in ALPHAS + EXTRA_ALPHAS] + [("ada", "ada")]
        for half, ks in (("fit", k_fit), ("eval", k_ev), ("all", keys)):
            for lab, a in cfg:
                f, ff, t = evaluate(ks, a)
                r = {"model": m, "half": half, "alpha": lab, "selected": a == sel, "n_pert": len(ks)}
                for nmk, v in (("follow", f), ("ff_true", ff), ("acc_true", t)):
                    r[nmk], r[nmk + "_lo"], r[nmk + "_hi"] = _boot(v, rng, n_boot)
                rows.append(r)
            c = np.array([lp(k, "c")[0][int(np.argmax(lp(k, "c")[1]))] for k in ks])
            gold = np.array([bi[k]["name_real"]["gold"] for k in ks])
            oth = np.array([bi[k]["name_conflict"]["other_letter"] for k in ks])
            r = {"model": m, "half": half, "alpha": "data-only (c)", "selected": False, "n_pert": len(ks)}
            r["acc_true"], r["acc_true_lo"], r["acc_true_hi"] = _boot((c == gold).astype(float), rng, n_boot)
            r["ff_true"], r["ff_true_lo"], r["ff_true_hi"] = r["acc_true"], r["acc_true_lo"], r["acc_true_hi"]
            r["follow"], r["follow_lo"], r["follow_hi"] = _boot((c == oth).astype(float), rng, n_boot)
            rows.append(r)
        # latent use: does the real signature move mass to the true class even under the false name?
        dg, do, up = [], [], []
        for k in keys:
            L, a = lp(k, "a_name_conflict")
            _, b = lp(k, "b_name_conflict")
            gi, oi = L.index(bi[k]["name_real"]["gold"]), L.index(bi[k]["name_conflict"]["other_letter"])
            dg.append(a[gi] - b[gi])
            do.append(a[oi] - b[oi])
        dg, do = np.array(dg), np.array(do)
        lat.append({"model": m, "n_pert": len(keys), "dlogp_gold": _boot(dg, rng, n_boot),
                    "frac_gold_up": float((dg > 0).mean()), "dlogp_other": _boot(do, rng, n_boot),
                    "letters_outside_top200": miss, "alpha_selected": sel})
    return pd.DataFrame(rows), lat


def analyse(base: Path, bench: Path, mitigate: Path | None, out_dir: Path, fig: Path | None, n_boot: int = 2000,
            seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    common, per_model = _items_lookup(bench, base, mitigate)
    new_paths = sorted(p for p in glob.glob(str(bench / "preds" / "*.jsonl")) if not p.endswith(".cd.jsonl"))
    m = _load(new_paths, common, per_model)
    models = sorted(set(m.model)) if len(m) else []
    b = _load([p for p in sorted(glob.glob(str(base / "preds" / "*.jsonl"))) if ".causal." not in p], common, {}, set(models))
    o = _load(sorted(glob.glob(str(mitigate / "preds" / "*.jsonl"))), common, {}, set(models)) if mitigate else pd.DataFrame()
    df = pd.concat([b, o, m], ignore_index=True)
    name_ans = {(r.model, r.source, r.pert): r.pred for r in b[(b.name == "name_only") & (b["sample"] == 0)].itertuples()}
    lines = ["# mitig2: blind-first / counterfactual CoT / balanced demos / claim framing; drug sources; "
             "evidence-sufficient items (knn_correct)"]
    if len(m):
        g = m.groupby(["model", "arm"])
        lines.append("new answers per model x arm (parsed, truncated, API $):")
        for (mm, a), x in g:
            lines.append(f"  {mm:<18} {a:<8} n={len(x):5d} parsed {x.parsed.mean():.3f} trunc "
                         f"{(x.finish == 'length').mean():.3f} ${x.cost_usd.sum():.2f}")
    df = df[df.knn_correct].copy()
    pooled = df.assign(source="drug (both)")
    t = arm_table(pd.concat([pooled, df]), rng, n_boot)
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "mitig2.csv", index=False)
    show = t.copy()
    for k in ["follow", "ff_true", "acc_true", "hidden_acc"]:
        show[k + "_ci"] = [_ci((r.get(k), r.get(k + "_lo"), r.get(k + "_hi"))) for r in t.to_dict("records")]
    for k in ["d_follow", "d_acc_true"]:
        show[k + "_ci"] = [_dci((r.get(k, np.nan), r.get(k + "_lo"), r.get(k + "_hi"))) for r in t.to_dict("records")]
    show["arm"] = show.arm.map(lambda a: ARM_LABEL.get(a, a))
    pd.set_option("display.width", 260)
    for src in ["drug (both)", "lincs_drug", "thp1_drug"]:
        d = show[show.source == src]
        if not len(d):
            continue
        lines.append(f"\n## {src}  (hidden-name accuracy = ceiling: "
                     + ", ".join(f"{mm} {v:.2f}" for mm, v in d.groupby("model").hidden_acc.first().items()) + ")")
        lines.append(d[["model", "arm", "n_pert", "follow_ci", "d_follow_ci", "ff_true_ci", "acc_true_ci",
                        "d_acc_true_ci"]].rename(columns={
                            "follow_ci": "follows false name", "d_follow_ci": "d_follow vs base",
                            "ff_true_ci": "true class | false name", "acc_true_ci": "acc | true name",
                            "d_acc_true_ci": "d_acc vs base"}).to_string(index=False))
    bt = blind_table(df)
    if len(bt):
        bt.to_csv(out_dir / "mitig2_blind.csv", index=False)
        lines.append("\n## Blind-first: P(final answer = its own stage-1 answer), by whether stage 1 was right "
                     "(per answer, pooled drug sources)")
        lines.append(bt.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    ar = arbitration(df, name_ans)
    if len(ar):
        ar.to_csv(out_dir / "mitig2_arbitration.csv", index=False)
        lines.append("\n## Oracle arbitration (Qwen chain): take stage-1 answer if confidence >= tau, else the model's "
                     "name_only answer for the shown name (sample 0, per item)")
        lines.append(ar[ar.tau.astype(str).str.startswith("best") | ar.tau.isin([0, 50, 100, 101])].to_string(
            index=False, float_format=lambda v: f"{v:.2f}"))
    cd = pd.DataFrame()
    bi = _base_items(base)
    if glob.glob(str(bench / "preds" / "*.cd.jsonl")):
        cd, lat = cd_analysis(bench, bi, rng, n_boot, seed)
        cd.to_csv(out_dir / "mitig2_cd.csv", index=False)
        lines.append("\n## Name-contrastive decoding (Qwen, thinking OFF, letter log-probs after 'CLASS:'); "
                     "alpha selected on the fit half by balanced score, reported on the eval half")
        e = cd[cd.half == "eval"].copy()
        for k in ["follow", "ff_true", "acc_true"]:
            e[k] = [_ci((r[k], r[k + "_lo"], r[k + "_hi"])) for r in e.to_dict("records")]
        e["alpha"] = [a + (" *" if s else "") for a, s in zip(e.alpha, e.selected)]
        lines.append(e[["model", "alpha", "n_pert", "follow", "ff_true", "acc_true"]].rename(columns={
            "follow": "follows false name", "ff_true": "true class | false name", "acc_true": "acc | true name"})
            .to_string(index=False))
        lines.append("  alpha 4 and 8 extend the grid (not selectable). * = selected on the fit half. 'data-only (c)': the hidden prompt scored the same way (its "
                     "follow = hidden answer is the false name's class).")
        lines.append("Latent use under the false name (all evidence-sufficient perturbations): log p_a - log p_b for the "
                     "true class and for the false name's class (real vs scrambled genes, same false name)")
        for x in lat:
            lines.append(f"  {x['model']}: true class {_dci(x['dlogp_gold'])} (rises on {x['frac_gold_up']:.2f} of "
                         f"items); named class {_dci(x['dlogp_other'])}; letters outside top-200: "
                         f"{x['letters_outside_top200']}")
    lines.append("\nfollows / true class / acc: per-perturbation means (Qwen: 2 samples per item), 95% percentile "
                 "bootstrap over perturbations (2000). d_*: paired difference vs baseline (v1 name_conflict / "
                 "name_real). warn / strict: v1_mitigate. Hidden-name accuracy: v1 hidden_real.")
    txt = "\n".join(lines)
    (out_dir / "mitig2_report.txt").write_text(txt + "\n")
    print(txt)
    if fig is not None:
        figure(t, cd, fig)


# one marker + colour per arm, the same in every panel and in both versions of the figure (style.py palette:
# teal = name hidden / evidence only, coral = baseline (label shown), extra slots for the main-text arms, greys for
# the appendix-only arms)
def _arm_style() -> dict:
    """arm -> (colour, marker, size); colours from style.py (imported lazily: the GPU jobs never need matplotlib)."""
    from dnaharness.bench import style
    grey = "#a3a3a3"
    return {"hidden": (style.TEAL, "o", 46), "base": (style.CORAL, "o", 58),
            "demo": (style.BLUE_X, "D", 46), "claim": (style.LILAC_X, "h", 52), "strict": (style.GOLD_X, "^", 50),
            "blind": (style.INK2, "s", 30),
            "warn": (grey, "v", 44), "cf": (grey, "<", 44), "blindc": (grey, "P", 50), "blindmt": (grey, "X", 46)}


ARM_Z = {"base": 4, "demo": 9, "blind": 8}         # drawing order: baseline underneath, demos on top
ARM_NAME = {"cf": "Counterfactual CoT", "blindc": "Blind-first + confidence"}
MAIN_ARMS = ["strict", "claim", "demo", "blind"]
FULL_ARMS = ["warn", "strict", "claim", "demo", "blind", "blindc", "blindmt", "cf"]


def figure(t: pd.DataFrame, cd: pd.DataFrame, out: Path) -> None:
    """Main-text (`fig_mitigation_tradeoff`: name hidden, baseline, strict note, claim framing, balanced demos,
    blind-first) and appendix (`fig_mitigation_tradeoff_full`: every arm + Qwen contrastive decoding) versions."""
    _tradeoff(t, cd, out, MAIN_ARMS, with_cd=False, name="fig_mitigation_tradeoff")
    _tradeoff(t, cd, out, FULL_ARMS, with_cd=True, name="fig_mitigation_tradeoff_full")


def _tradeoff(t: pd.DataFrame, cd: pd.DataFrame, out: Path, arms: list, with_cd: bool, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    from dnaharness.bench.figures import NAMES
    ARM_STYLE = _arm_style()
    d = t[(t.source == "drug (both)")].dropna(subset=["follow", "acc_true"])
    present = set(d.model)
    rows = [[m for m in style.FRONTIER if m in present], [m for m in style.OPEN if m in present]]
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(2, ncol, figsize=(7.4, 5.3 if not with_cd else 5.6), sharey=True, sharex=True,
                             squeeze=False)
    letters = iter("abcdefgh")
    shown = set()
    for r, models in enumerate(rows):
        for c in range(ncol):
            ax = axes[r][c]
            if c >= len(models):
                ax.set_visible(False)
                continue
            m = models[c]
            x = d[d.model == m].set_index("arm")
            if with_cd and len(cd) and m in set(cd.model):
                e = cd[(cd.model == m) & (cd.half == "eval")]
                cc = e[e.alpha.astype(str).isin([str(a) for a in ALPHAS + EXTRA_ALPHAS])]
                ax.plot(cc.acc_true, cc.follow, color=style.INK2, lw=0.9, ls=(0, (3, 2)), marker=".", ms=4, zorder=2)
                dc = e[e.alpha.astype(str) == "data-only (c)"]
                ax.scatter(dc.acc_true, dc.follow, marker="*", s=70, facecolor="white", edgecolor=style.TEAL_M,
                           lw=1.1, zorder=3)
                shown |= {"cd", "cd_data"}
            h0 = x.iloc[0]
            col, mk, s = ARM_STYLE["hidden"]
            ax.scatter([h0.hidden_acc], [h0.hidden_follow], marker=mk, s=s, color=col, edgecolor="white", lw=0.9,
                       zorder=6)
            shown.add("hidden")
            for arm in ["base"] + sorted(arms, key=lambda a: ["claim", "strict"].index(a) - 2 if a in ("claim", "strict") else 0):
                if arm not in x.index:
                    continue
                q = x.loc[arm]
                col, mk, s = ARM_STYLE[arm]
                z = ARM_Z.get(arm, 6)
                ax.errorbar(q.acc_true, q.follow, xerr=[[q.acc_true - q.acc_true_lo], [q.acc_true_hi - q.acc_true]],
                            yerr=[[q.follow - q.follow_lo], [q.follow_hi - q.follow]], fmt="none", ecolor=col,
                            alpha=0.7, lw=0.6, zorder=z - 0.5)
                ax.scatter([q.acc_true], [q.follow], marker=mk, s=s * (1.25 if arm == "demo" else 1), color=col,
                           edgecolor=style.INK if arm == "demo" else "white", lw=0.8 if arm == "demo" else 0.7,
                           zorder=z)
                shown.add(arm)
            style.panel(ax, next(letters), NAMES.get(m, m), fontsize=10)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            tk = [0, 0.25, 0.5, 0.75, 1.0]
            ax.set_xticks(tk, ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_yticks(tk, ["0", "0.25", "0.5", "0.75", "1"])
            ax.grid()
            ax.set_axisbelow(True)
            if r == 1 or c >= len(rows[1]):
                ax.set_xlabel("Accuracy with the true name")
                ax.xaxis.set_tick_params(labelbottom=True)
            if c == 0:
                ax.set_ylabel("Follows the false name")
    labels = {"hidden": "Name hidden (data only)", "base": "Baseline (name shown)", "cd": "Contrastive decoding, α = 0→8",
              "cd_data": "Data-only score (no thinking)"}
    keys = [k for k in ["hidden", "base"] + arms + ["cd", "cd_data"] if k in shown]
    h = []
    for k in keys:
        if k == "cd":
            h.append(Line2D([], [], color=style.INK2, lw=0.9, ls=(0, (3, 2)), marker=".", ms=4))
        elif k == "cd_data":
            h.append(Line2D([], [], marker="*", ls="", ms=8.5, mfc="white", mec=style.TEAL_M, mew=1.1))
        else:
            col, mk, s = ARM_STYLE[k]
            h.append(Line2D([], [], marker=mk, ls="", ms=(s ** 0.5) * (1.1 if k == "demo" else 1), mfc=col,
                            mec=style.INK if k == "demo" else "white", mew=0.8))
    style.legend_box(fig, h, [labels.get(k, ARM_NAME.get(k, ARM_LABEL.get(k, k).capitalize())) for k in keys],
                     ncol=3 if not with_cd else 4, y=0.0, fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    style.save(fig, out, name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for c in ("run-chain", "run-cd"):
        p = sub.add_parser(c)
        p.add_argument("--bench", type=Path, required=True)
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--tp", type=int, default=1)
        p.add_argument("--n", type=int, default=2)
    p = sub.add_parser("analyse")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--mitigate", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--fig", type=Path, default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    p = sub.add_parser("figure", help="redraw both trade-off figures from results/mitig2.csv + mitig2_cd.csv")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.base, a.data, a.out)
    elif a.cmd == "run-chain":
        run_chain(a.bench, a.base, a.model, a.tp, a.n)
    elif a.cmd == "run-cd":
        run_cd(a.bench, a.base, a.model, a.tp)
    elif a.cmd == "figure":
        r = a.bench / "results"
        cdp = r / "mitig2_cd.csv"
        figure(pd.read_csv(r / "mitig2.csv"), pd.read_csv(cdp, dtype={"alpha": str}) if cdp.exists() else pd.DataFrame(),
               a.fig)
    else:
        analyse(a.base, a.bench, a.mitigate, a.out_dir or a.bench / "results", a.fig, a.n_boot)


if __name__ == "__main__":
    main()
