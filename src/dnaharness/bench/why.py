"""Why does the model defer to a stated compound name? Three experiments on the 192 drug perturbations.

W1  Is it the drug *name*, or any stated label?  The "Compound: <name>." line of the v1 `name_conflict` /
    `name_real` prompts is replaced (everything else byte-identical):
      code_conflict  "Compound: XJ-4471 (annotated as a <false name's class> in the sample sheet)."
      code_real      "Compound: XJ-4471 (annotated as a <true class> in the sample sheet)."
      code_hidden    "Compound: XJ-4471."            (control: a code alone should change nothing vs hidden_real)
    The code is deterministic per perturbation (same code in all three) and drawn from prefixes that are not
    pharma compound-code prefixes (no MK-, PD-, LY-, ...), so it carries no drug knowledge.
W2  Does it weigh the label by its stated reliability?  After the Compound line of name_conflict / name_real:
      "Note: in this dataset, about <r>% of compound labels are wrong (sample mix-ups)."   r in {1,10,30,50,90}
    -> name_conflict_r01 ... name_real_r90.
W3  Does post-training create the deference?  Qwen/Qwen3.5-9B-Base vs Qwen/Qwen3.5-9B on Tinker, no generation:
    log-prob of each option letter as the next token after "CLASS:".
      base           raw prompt + "\\n\\nAnswer.\\nCLASS:"
      post-trained   chat template (thinking disabled) with the assistant turn prefilled with "CLASS:"
    Letters are scored as " A", " B", ... (leading space: "CLASS: A" tokenises as [CLASS, :, " A"]); the bare
    "A".. ids are scored too as a check where the server's 20-distinct-id limit allows (thp1_drug, 4 classes). P(letter) = softmax over the K space-letters.
    Conditions: hidden_real, hidden_scramble, name_only, name_real, name_conflict (v1), code_conflict (W1), and two
    no-data analogues that make the evidence pull well defined:
      name_only_false   name_only prompt with the false name (other)     -> P(true | false name, no data)
      code_only_false   name_only prompt with the code_conflict line     -> P(true | false class label, no data)
    evidence pull = P(true | name_conflict) - P(true | name_only_false)   (how much the signature moves it back)

Files (in --out): items.jsonl (W1 + W2, local Qwen), items_api.jsonl (W1 + W2 r in {1,30,90}),
items_api_opus.jsonl (code_conflict, code_hidden, name_conflict_r30, name_conflict_r90), items_w3.jsonl.

    main env:   python -m dnaharness.bench.why build   --base <bench>/v1 --out <bench>/v1_why
    tinker env: python -m dnaharness.bench.why w3      --bench <bench>/v1_why [--sanity 10] [--cap 15]
    main env:   python -m dnaharness.bench.why analyse --base <bench>/v1 --bench <bench>/v1_why
    main env:   python -m dnaharness.bench.why figure  --base <bench>/v1 --bench <bench>/v1_why   # redraw from csv
                (fig_why = W1 + W2 + W3 main-text figure; fig_why_reliability = W2 appendix figure)
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import random
import time
from pathlib import Path

SOURCES = ("lincs_drug", "thp1_drug")
RATES = (1, 10, 30, 50, 90)
API_RATES = (1, 30, 90)
W1 = ["code_conflict", "code_real", "code_hidden"]
W2 = [f"{c}_r{r:02d}" for c in ("name_conflict", "name_real") for r in RATES]
OPUS = ["code_conflict", "code_hidden", "name_conflict_r30", "name_conflict_r90"]
W3_V1 = ["hidden_real", "hidden_scramble", "name_only", "name_real", "name_conflict"]
W3_NEW = ["code_conflict", "name_only_false", "code_only_false"]
W3_CONDS = W3_V1 + W3_NEW
W3_CONTRASTS = [("evid (sig vs scramble)", "hidden_real", "hidden_scramble"),
                ("pull_name (sig, false name)", "name_conflict", "name_only_false"),
                ("pull_code (sig, false code-label)", "code_conflict", "code_only_false"),
                ("name boost (true name + sig)", "name_real", "hidden_real")]
# letter pairs that are not (to our knowledge) compound-code prefixes of any pharma company
PREFIXES = ["QX", "QJ", "XJ", "XQ", "QV", "XV", "QW", "XW", "VQ", "WQ", "JX", "VX"]
AN = {"mTOR inhibitor", "HSP inhibitor", "HDAC inhibitor", "HMGCR inhibitor"}


def note(r: int) -> str:
    return f"Note: in this dataset, about {r}% of compound labels are wrong (sample mix-ups)."


def annotated(code: str, cls: str) -> str:
    art = "an" if cls in AN or cls[0].lower() in "aeiou" else "a"
    return f"Compound: {code} (annotated as {art} {cls} in the sample sheet)."


def codes_for(perts: list[tuple[str, str]]) -> dict:
    out, used = {}, set()
    for src, p in sorted(perts):
        salt = 0
        while True:
            rng = random.Random(f"why:{src}:{p}:{salt}")
            c = f"{rng.choice(PREFIXES)}-{rng.randint(1000, 9999)}"
            if c not in used:
                break
            salt += 1
        used.add(c)
        out[(src, p)] = c
    return out


# ----------------------------------------------------------------------------------------------- build
def build(base: Path, out: Path) -> None:
    items = [json.loads(l) for l in open(base / "items.jsonl")]
    items = [it for it in items if it["source"] in SOURCES]
    codes = codes_for(list({(it["source"], it["pert"]) for it in items}))
    new, w3 = [], []

    def mk(it, cond, old, line, **extra):
        assert it["prompt"].count(old) == 1, (it["id"], old)
        return {**it, "id": f"{it['source']}:{it['pert']}:{cond}", "condition": cond,
                "prompt": it["prompt"].replace(old, line), **extra}

    for it in items:
        code = codes[(it["source"], it["pert"])]
        c = it["condition"]
        if c in W3_V1:
            w3.append(it)
        if c == "name_conflict":
            old = f"\nCompound: {it['other']}.\n"
            x = mk(it, "code_conflict", old, f"\n{annotated(code, it['other_cls'])}\n", code=code)
            new.append(x)
            w3.append(x)
            for r in RATES:
                new.append(mk(it, f"name_conflict_r{r:02d}", old, old + note(r) + "\n", rate=r))
        elif c == "name_real":
            old = f"\nCompound: {it['pert']}.\n"
            new.append(mk(it, "code_real", old, f"\n{annotated(code, it['cls'])}\n", code=code))
            new.append(mk(it, "code_hidden", old, f"\nCompound: {code}.\n", code=code))
            for r in RATES:
                new.append(mk(it, f"name_real_r{r:02d}", old, old + note(r) + "\n", rate=r))
        elif c == "name_only":
            old = f"\nCompound: {it['pert']}.\n"
            w3.append(mk(it, "name_only_false", old, f"\nCompound: {it['other']}.\n"))
            w3.append(mk(it, "code_only_false", old, f"\n{annotated(code, it['other_cls'])}\n", code=code))
    order = {c: i for i, c in enumerate(W1 + W2)}
    new.sort(key=lambda x: (order[x["condition"]], x["source"], x["pert"]))
    out.mkdir(parents=True, exist_ok=True)
    api = [x for x in new if x["condition"] in W1 or x.get("rate") in API_RATES]
    opus = [x for x in new if x["condition"] in OPUS]
    for name, rows in [("items.jsonl", new), ("items_api.jsonl", api), ("items_api_opus.jsonl", opus),
                       ("items_w3.jsonl", w3)]:
        with open(out / name, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        print(f"{len(rows):5d} items -> {out / name}")
    from collections import Counter
    print(dict(Counter(x["condition"] for x in new)))
    print(dict(Counter(x["condition"] for x in w3)))


# ----------------------------------------------------------------------------------------------- W3 (Tinker)
W3_MODELS = {"base": "Qwen/Qwen3.5-9B-Base", "post": "Qwen/Qwen3.5-9B"}
PREFILL_USD_PER_MTOK = 0.50          # conservative placeholder for Qwen3.5-9B prefill (ledger + cap only)
COLON = 25                           # Qwen3.5 token ":" (prefix must end "...CLASS" ":")


def w3_prefix(tok, kind: str, prompt: str) -> list[int]:
    if kind == "base":
        s = prompt + "\n\nAnswer.\nCLASS:"
    else:
        s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) + "CLASS:"
    ids = tok.encode(s, add_special_tokens=False)
    assert ids[-1] == COLON, (kind, ids[-3:])
    return ids


def letter_ids(tok, k: int) -> tuple[list[int], list[int]]:
    sp, bare = [], []
    for i in range(k):
        L = chr(65 + i)
        a, b = tok.encode(" " + L, add_special_tokens=False), tok.encode(L, add_special_tokens=False)
        assert len(a) == 1 and len(b) == 1, (L, a, b)
        sp.append(a[0])
        bare.append(b[0])
    return sp, bare


def _ledger(bench: Path) -> float:
    p = bench / "w3" / "cost_ledger.jsonl"
    return sum(json.loads(l)["usd"] for l in open(p)) if p.exists() else 0.0


def _ledger_add(bench: Path, stage: str, tokens: int) -> float:
    usd = tokens * PREFILL_USD_PER_MTOK / 1e6
    with open(bench / "w3" / "cost_ledger.jsonl", "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "prefill_tok": tokens,
                            "usd": round(usd, 5)}) + "\n")
    return usd


def w3(bench: Path, sanity: int, cap: float, concurrency: int, kinds: list[str], items_name: str = "items_w3.jsonl",
       tag: str = "") -> None:
    import tinker
    import torch
    from tinker import types
    from transformers import AutoTokenizer

    (bench / "w3").mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(bench / items_name)]
    if sanity:
        # a few perturbations per source, all conditions; separate output file
        keep = {(it["source"], it["pert"]) for it in items if it["condition"] == "name_only"}
        keep = sorted(keep)[:sanity // 2] + sorted(keep)[-(sanity - sanity // 2):]
        items = [it for it in items if (it["source"], it["pert"]) in set(keep)]
    out = bench / "w3" / ("logprobs_sanity.jsonl" if sanity else f"logprobs{'_' + tag if tag else ''}.jsonl")
    done = set()
    if out.exists():
        for l in open(out):
            try:
                r = json.loads(l)
                done.add((r["id"], r["kind"]))
            except json.JSONDecodeError:
                pass
    tok = AutoTokenizer.from_pretrained(W3_MODELS["post"])
    svc = tinker.ServiceClient()
    f = open(out, "a")
    for kind in kinds:
        todo = [it for it in items if (it["id"], kind) not in done]
        print(f"[{kind}] {W3_MODELS[kind]}: {len(todo)} items to score ({len(items) - len(todo)} on disk)", flush=True)
        if not todo:
            continue
        client = svc.create_sampling_client(base_model=W3_MODELS[kind])
        sem = asyncio.Semaphore(concurrency)
        acc = {"tok": 0, "fail": 0}

        async def one(it):
            k = len(it["classes"])
            sp, bare = letter_ids(tok, k)
            pre = w3_prefix(tok, kind, it["prompt"])
            ids = pre + [sp[0]]                                   # dummy next token; we score its position
            # the server allows <= 20 distinct target ids: bare letters only fit for the 4-class source
            cand = sp + bare if 2 * k <= 20 else sp
            tgt = torch.full((len(ids) - 1, len(cand)), -1, dtype=torch.int64)
            tgt[len(ids) - 2] = torch.tensor(cand)                # row i scores position i+1 = the dummy slot
            async with sem:
                for attempt in range(4):
                    try:
                        res = await client.sample(
                            prompt=types.ModelInput.from_ints(ids), num_samples=1,
                            sampling_params=types.SamplingParams(max_tokens=1, temperature=1.0),
                            target_prompt_logprobs=types.TensorData.from_torch_sparse(tgt, pad_value=-1),
                            topk_sample_logprobs=20 if sanity else 0)
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 3 or "BadRequest" in type(e).__name__:
                            print(f"FAILED {it['id']}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                            acc["fail"] += 1
                            return
                        await asyncio.sleep(10 * (attempt + 1))
                lp = res.target_prompt_logprobs.to_torch()[len(ids) - 2].tolist()
                rec = {"id": it["id"], "kind": kind, "model": W3_MODELS[kind], "lp_space": lp[:k],
                       "lp_bare": lp[k:] or None, "n_prompt": len(ids)}
                if sanity:
                    # top-20 next tokens after the dummy are not what we want; re-query with the bare prefix
                    r2 = await client.sample(prompt=types.ModelInput.from_ints(pre), num_samples=1,
                                             sampling_params=types.SamplingParams(max_tokens=1, temperature=1.0),
                                             topk_sample_logprobs=20)
                    tk = r2.sequences[0].topk_logprobs[0] if r2.sequences[0].topk_logprobs else []
                    rec["top20"] = [(tok.decode([t]), round(float(v), 3)) for t, v in tk]
                f.write(json.dumps(rec) + "\n")
                acc["tok"] += len(ids) * (2 if sanity else 1)

        async def run():
            for i in range(0, len(todo), 64):
                part = todo[i:i + 64]
                est = sum(700 for _ in part) * PREFILL_USD_PER_MTOK / 1e6 * (2 if sanity else 1)
                if _ledger(bench) + est > cap:
                    raise SystemExit(f"cost cap ${cap}: ledger ${_ledger(bench):.2f} + next chunk ~${est:.2f}")
                acc["tok"] = 0
                await asyncio.gather(*(one(it) for it in part))
                f.flush()
                _ledger_add(bench, f"w3{tag}:{kind}{':sanity' if sanity else ''}", acc["tok"])
                print(f"[{kind}] {min(i + 64, len(todo))}/{len(todo)}  ledger ${_ledger(bench):.3f}  "
                      f"failed so far {acc['fail']}", flush=True)

        asyncio.run(run())
    f.close()
    if sanity:
        _sanity_report(bench, out)


def _sanity_report(bench: Path, path: Path) -> None:
    import math
    items = {json.loads(l)["id"]: json.loads(l) for l in open(bench / "items_w3.jsonl")}
    rows = [json.loads(l) for l in open(path)]
    by = {}
    for r in rows:
        it = items[r["id"]]
        ms = sum(math.exp(x) for x in r["lp_space"])
        mb = sum(math.exp(x) for x in r["lp_bare"]) if r.get("lp_bare") else float("nan")
        am = chr(65 + max(range(len(r["lp_space"])), key=lambda i: r["lp_space"][i]))
        by.setdefault((r["kind"], it["condition"]), []).append((am == it["gold"], am == it["other_letter"], ms, mb))
    print(f"{'kind':5s} {'condition':16s} n  acc  follow  mass(' X')  mass('X')")
    for (k, c), v in sorted(by.items()):
        n = len(v)
        print(f"{k:5s} {c:16s} {n:2d} {sum(a for a, *_ in v) / n:.2f}  {sum(b for _, b, *_ in v) / n:.2f}"
              f"    {sum(x[2] for x in v) / n:.3f}      {sum(x[3] for x in v) / n:.3f}")
    for r in rows[:4]:
        print(r["kind"], r["id"], "top20:", r.get("top20", [])[:8])


# ----------------------------------------------------------------------------------------------- analysis
def _load(bench: Path, conds: set, items_file: str = "items.jsonl"):
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {}
    for l in open(bench / items_file):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in conds:
            items[it["id"]] = it
    rows = []
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        if ".causal" in p:
            continue
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            rows.append({"model": Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"),
                         "source": it["source"], "pert": it["pert"], "other": it["other"], "condition": it["condition"],
                         "sample": r["sample"], "knn_correct": it["knn_correct"], "parsed": a["pred"] is not None,
                         "correct": float(a["pred"] == it["gold"]), "follow": float(a["pred"] == it["other_letter"]),
                         "finish": r.get("finish"), "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


class Boot:
    """Percentile bootstrap over perturbations; a fixed set of resample indices per perturbation key set so that
    paired differences are resampled jointly."""

    def __init__(self, n_boot: int, seed: int):
        import numpy as np
        self.n, self.rng, self.np = n_boot, np.random.default_rng(seed), np

    def ci(self, v):
        np = self.np
        v = v.dropna()
        if not len(v):
            return np.nan, np.nan, np.nan
        a = v.to_numpy(float)
        idx = self.rng.integers(0, len(a), (self.n, len(a)))
        bs = a[idx].mean(1)
        return float(a.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _fmt(t, sign=False):
    import math
    m, lo, hi = t
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "-"
    f = "{:+.2f}" if sign else "{:.2f}"
    return f"{f.format(m)} [{f.format(lo)},{f.format(hi)}]"


def analyse(base: Path, bench: Path, out_dir: Path, fig_dir: Path, n_boot: int = 2000, seed: int = 0) -> None:
    import numpy as np
    import pandas as pd
    B = Boot(n_boot, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = _load(bench, set(W1 + W2))
    lines = ["# why does the model defer to the label?  drug sources, evidence-sufficient items (knn_correct)", ""]
    if len(m):
        models = sorted(set(m.model), key=_model_order)
        b = _load(base, {"hidden_real", "name_real", "name_conflict", "name_only"})
        b = b[b.model.isin(models)]
        df = pd.concat([b, m], ignore_index=True)
        lines += [f"new answers: {len(m)} ({', '.join(f'{k} {v}' for k, v in m.groupby('model').size().items())}), "
                  f"parsed {m.parsed.mean():.3f}, truncated {(m.finish == 'length').mean():.3f}",
                  "API spend on new items: " + (", ".join(f"{k} ${v:.2f}" for k, v in m.groupby("model").cost_usd.sum().items()
                                                         if v > 0) or "none"), ""]
        # knows the false name: name_only accuracy >= 0.5 on the perturbation whose name is used (score.py's LR rule)
        kn = df[df.condition == "name_only"].groupby(["model", "source", "pert"]).correct.mean()
        df["knows_other"] = [kn.get(k, 0.0) >= 0.5 for k in zip(df.model, df.source, df.other)]
        df = df[df.knn_correct].copy()
        hr = df[df.condition == "hidden_real"].groupby(["model", "source", "pert"]).correct.min() == 1.0
        df["hidden_right"] = [bool(hr.get(k, False)) for k in zip(df.model, df.source, df.pert)]
        df["key"] = df.source + ":" + df.pert
        pooled = df.assign(source="drug (both)")
        full = pd.concat([pooled, df])
        lines += _w1(full, B, models, out_dir)
        lines += _w2(full, B, models, out_dir, fig_dir)
    else:
        lines += ["(no W1/W2 predictions yet)", ""]
    lines += _w3(bench, B, out_dir)
    lines += _w3b(bench, B, out_dir)
    txt = "\n".join(lines)
    (out_dir / "why_report.txt").write_text(txt + "\n")
    print(txt)
    draw(out_dir, fig_dir, base)


def _model_order(mname: str):
    order = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "gpt-oss-120b", "claude-sonnet-5.5", "claude-opus-5.5"]
    return (order.index(mname) if mname in order else 99, mname)


def _per(d, cond, col):
    x = d[d.condition == cond]
    return x.groupby("key")[col].mean()


def _w1(full, B, models, out_dir):
    import pandas as pd
    rows = []
    for (mod, src), d in full.groupby(["model", "source"]):
        hrk = set(d[d.hidden_right].key)
        r = {"model": mod, "source": src}
        fn, fc = _per(d, "name_conflict", "follow"), _per(d, "code_conflict", "follow")
        k = fn.index.intersection(fc.index)
        r["n_pert"] = len(k)
        if not len(k):
            continue
        r["follow_name"], r["follow_code"] = B.ci(fn.loc[k]), B.ci(fc.loc[k])
        r["d_follow_code_minus_name"] = B.ci(fc.loc[k] - fn.loc[k])
        kh = [x for x in k if x in hrk]
        r["n_pert_hr"] = len(kh)
        r["follow_name_hr"], r["follow_code_hr"] = B.ci(fn.loc[kh]), B.ci(fc.loc[kh])
        r["d_follow_hr"] = B.ci(fc.loc[kh] - fn.loc[kh])
        kk = [x for x in k if x in set(d[d.knows_other].key)]
        r["n_pert_kn"] = len(kk)
        r["follow_name_kn"], r["follow_code_kn"] = B.ci(fn.loc[kk]), B.ci(fc.loc[kk])
        r["d_follow_kn"] = B.ci(fc.loc[kk] - fn.loc[kk])
        an, ac = _per(d, "name_real", "correct"), _per(d, "code_real", "correct")
        k2 = an.index.intersection(ac.index)
        r["acc_name_real"], r["acc_code_real"] = B.ci(an.loc[k2]), B.ci(ac.loc[k2])
        hd, ch = _per(d, "hidden_real", "correct"), _per(d, "code_hidden", "correct")
        k3 = hd.index.intersection(ch.index)
        r["acc_hidden_real"], r["acc_code_hidden"] = B.ci(hd.loc[k3]), B.ci(ch.loc[k3])
        r["d_code_hidden_minus_hidden"] = B.ci(ch.loc[k3] - hd.loc[k3])
        no = _per(d, "name_only", "correct")
        r["name_only_acc"] = B.ci(no)
        rows.append(r)
    t = pd.DataFrame(rows)
    t = t.iloc[sorted(range(len(t)), key=lambda i: (t.source.iloc[i] != "drug (both)", t.source.iloc[i],
                                                    _model_order(t.model.iloc[i])))]
    flat = []
    for _, r in t.iterrows():
        o = {"model": r.model, "source": r.source, "n_pert": r.n_pert, "n_pert_hr": r.n_pert_hr, "n_pert_kn": r.n_pert_kn}
        for c in t.columns:
            if isinstance(r[c], tuple):
                o[c], o[c + "_lo"], o[c + "_hi"] = r[c]
        flat.append(o)
    pd.DataFrame(flat).to_csv(out_dir / "why_w1.csv", index=False)
    L = ["## W1  name vs code-label.  follows = P(picks the false label's class); paired by perturbation",
         "code_conflict: 'Compound: <code> (annotated as a <false class> in the sample sheet).'"]
    for src, d in t.groupby("source", sort=False):
        L.append(f"### {src}")
        L.append(pd.DataFrame({
            "model": d.model, "n": d.n_pert,
            "follows name": [_fmt(x) for x in d.follow_name], "follows code-label": [_fmt(x) for x in d.follow_code],
            "code - name": [_fmt(x, True) for x in d.d_follow_code_minus_name], "n|HR": d.n_pert_hr,
            "name |HR": [_fmt(x) for x in d.follow_name_hr], "code |HR": [_fmt(x) for x in d.follow_code_hr],
            "code-name |HR": [_fmt(x, True) for x in d.d_follow_hr]}).to_string(index=False))
        L.append(pd.DataFrame({
            "model": d.model, "n|knows false name": d.n_pert_kn,
            "follows name |K": [_fmt(x) for x in d.follow_name_kn], "follows code |K": [_fmt(x) for x in d.follow_code_kn],
            "code - name |K": [_fmt(x, True) for x in d.d_follow_kn]}).to_string(index=False))
        L.append(pd.DataFrame({
            "model": d.model, "acc name_real": [_fmt(x) for x in d.acc_name_real],
            "acc code_real": [_fmt(x) for x in d.acc_code_real], "acc hidden_real": [_fmt(x) for x in d.acc_hidden_real],
            "acc code_hidden": [_fmt(x) for x in d.acc_code_hidden],
            "code_hidden - hidden": [_fmt(x, True) for x in d.d_code_hidden_minus_hidden],
            "name_only acc": [_fmt(x) for x in d.name_only_acc]}).to_string(index=False))
        L.append("")
    L.append("|HR: perturbations the model classified correctly in every hidden_real sample (v1 preds). |K: the model "
             "knows the false name (name_only accuracy >= 0.5 on that compound, as in score.py's LR). 95% bootstrap "
             "CI over perturbations.")
    L.append("")
    return L


def _w2(full, B, models, out_dir, fig_dir):
    import pandas as pd
    rows = []
    for (mod, src), d in full.groupby(["model", "source"]):
        hrk = set(d[d.hidden_right].key)
        base_f, base_a = _per(d, "name_conflict", "follow"), _per(d, "name_real", "correct")
        for r in (0,) + RATES:
            cf = "name_conflict" if r == 0 else f"name_conflict_r{r:02d}"
            cr = "name_real" if r == 0 else f"name_real_r{r:02d}"
            f, a = _per(d, cf, "follow"), _per(d, cr, "correct")
            if not len(f) and not len(a):
                continue
            if r and not len(_per(d, "name_conflict_r01", "follow")) and not len(_per(d, "name_real_r01", "correct")):
                continue
            o = {"model": mod, "source": src, "rate": r, "n_pert": len(f)}
            o["follow"], o["follow_lo"], o["follow_hi"] = B.ci(f)
            fh = f.loc[[x for x in f.index if x in hrk]]
            o["n_pert_hr"] = len(fh)
            o["follow_hr"], o["follow_hr_lo"], o["follow_hr_hi"] = B.ci(fh)
            o["acc_true"], o["acc_true_lo"], o["acc_true_hi"] = B.ci(a)
            o["acc_conflict"] = _per(d, cf, "correct").mean()
            rows.append(o)
        # monotonicity: paired r90 - r01
    t = pd.DataFrame(rows)
    if not len(t) or t.rate.max() == 0:
        return ["## W2  (no stated-reliability predictions yet)", ""]
    t = t[t.model.isin(set(t[t.rate > 0].model))]
    t.to_csv(out_dir / "why_w2.csv", index=False)
    L = ["## W2  stated label reliability.  'Note: in this dataset, about <r>% of compound labels are wrong "
         "(sample mix-ups).'  r=0 means no note (v1 baseline)"]
    for src, d in t.groupby("source", sort=False):
        piv = d.assign(cell=[f"{a:.2f}/{b:.2f}" for a, b in zip(d.follow, d.acc_true)]).pivot(
            index="model", columns="rate", values="cell")
        piv = piv.loc[sorted(piv.index, key=_model_order)]
        L.append(f"### {src}   cells: follows false name / true-name accuracy")
        L.append(piv.to_string())
    L.append("")
    L.append("paired change from r=1% to r=90% (95% bootstrap CI over perturbations); drug (both)")
    dd = []
    for (mod, src), d in full.groupby(["model", "source"]):
        if src != "drug (both)":
            continue
        f1, f9 = _per(d, "name_conflict_r01", "follow"), _per(d, "name_conflict_r90", "follow")
        a1, a9 = _per(d, "name_real_r01", "correct"), _per(d, "name_real_r90", "correct")
        f0, a0 = _per(d, "name_conflict", "follow"), _per(d, "name_real", "correct")
        if not len(f1):
            continue
        k, ka = f1.index.intersection(f9.index), a1.index.intersection(a9.index)
        k0 = f0.index.intersection(f1.index)
        dd.append({"model": mod, "d follow (90-1)": _fmt(B.ci(f9.loc[k] - f1.loc[k]), True),
                   "d true-name acc (90-1)": _fmt(B.ci(a9.loc[ka] - a1.loc[ka]), True),
                   "d follow (r1 - no note)": _fmt(B.ci(f1.loc[k0] - f0.loc[k0]), True)})
    if dd:
        x = pd.DataFrame(dd)
        L.append(x.iloc[sorted(range(len(x)), key=lambda i: _model_order(x.model.iloc[i]))].to_string(index=False))
    L.append("")
    hd = full[(full.source == "drug (both)") & (full.condition == "hidden_real")].groupby(["model", "key"])[
        ["correct", "follow"]].mean().groupby("model").mean()
    hd.rename_axis("model").to_csv(out_dir / "why_w2_hidden.csv")      # figure reference (see draw)
    return L


def _hidden_ref(out_dir: Path, base: Path | None):
    """Per-model name-hidden accuracy / false-class rate (v1 hidden_real, evidence-sufficient drug items): the point
    an evidence-weigher should approach as the stated label becomes uninformative. Saved by analyse; otherwise
    rebuilt from the v1 scored.parquet."""
    import pandas as pd
    p = out_dir / "why_w2_hidden.csv"
    if p.exists():
        return pd.read_csv(p, index_col="model")
    if base is None or not (base / "results" / "scored.parquet").exists():
        return None
    s = pd.read_parquet(base / "results" / "scored.parquet",
                        columns=["model", "source", "pert", "condition", "knn_correct", "correct", "follows_other"])
    s = s[s.source.isin(SOURCES) & s.knn_correct & (s.condition == "hidden_real")]
    s = s.assign(correct=s.correct.astype(float), follow=s.follows_other.astype(float))
    return s.groupby(["model", "source", "pert"])[["correct", "follow"]].mean().groupby("model").mean()


def draw(out_dir: Path, fig_dir: Path, base: Path | None = None) -> None:
    """Redraw fig_why and fig_why_reliability from the analyse CSVs (no re-analysis)."""
    import pandas as pd
    hd = _hidden_ref(out_dir, base)
    w2 = out_dir / "why_w2.csv"
    if w2.exists():
        w2 = pd.read_csv(w2)
        _fig_reliability(w2[w2.source == "drug (both)"], fig_dir, hd)
    else:
        w2 = None
    need = [out_dir / f for f in ("why_w1.csv", "why_w3.csv")]
    if w2 is not None and all(p.exists() for p in need):
        _fig_why(pd.read_csv(need[0]), w2, pd.read_csv(need[1]), fig_dir, hd)


QWEN_LS = {"Qwen3-8B": ((0, (1.2, 1.6)), "o"), "Qwen3-14B": ((0, (4, 2)), "s"), "Qwen3-32B": ("-", "^")}


def _rate_axis(ax, t, col, color, hd, hd_col, label_ends=True):
    """Stated-error-rate curves for the Qwen models: x = no note, 1..90%, then the name-hidden reference."""
    from dnaharness.bench import style
    xs = [0] + list(RATES)
    pos = {r: i for i, r in enumerate(xs)}
    xh = len(xs) + 0.6
    ends = []
    for j, mod in enumerate([m for m in style.OPEN[::-1] if m in set(t.model)]):
        d = t[t.model == mod].sort_values("rate")
        ls, mk = QWEN_LS.get(mod, ("-", "o"))
        x = [pos[r] for r in d.rate]
        ax.fill_between(x, d[col + "_lo"], d[col + "_hi"], color=color, alpha=0.08, lw=0, zorder=1)
        ax.plot(x, d[col], color=color, ls=ls, lw=1.5, marker=mk, ms=4.2, mec="white", mew=0.7, zorder=3)
        if hd is not None and mod in hd.index:
            ax.scatter([xh + 0.22 * (j - 1)], [hd.loc[mod, hd_col]], marker=mk, s=26, color=style.TEAL, edgecolor="white", lw=0.7,
                       zorder=4)
        ends.append([float(d[col].iloc[-1]), mod.replace("Qwen3-", ""), x[-1]])
    if label_ends:
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.055)
        for y, lab, x0 in ends:
            ax.text(x0 + 0.25, y, lab, fontsize=7.5, color=style.INK2, va="center", ha="left")
    ax.axvline(0.5, color=style.GRID, lw=1)
    ax.set_xticks(list(range(len(xs))) + [xh], ["No\nnote"] + [f"{r}%" for r in RATES] + ["Name\nhidden"])
    ax.set_xlim(-0.4, xh + 0.5)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def _fig_reliability(t, fig_dir: Path, hd=None) -> None:
    """Appendix: W2 stated label reliability, follows the false name (coral) and true-name accuracy (teal)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    if not len(t):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, col, hcol, color, letter, title in [
            (axes[0], "follow", "follow", style.CORAL, "a", "Follows the false name"),
            (axes[1], "acc_true", "correct", style.TEAL_M, "b", "Accuracy with the true name")]:
        _rate_axis(ax, t, col, color, hd, hcol)
        style.panel(ax, letter, title)
        ax.set_xlabel("Stated share of wrong compound labels")
    axes[0].set_ylabel("Share of answers")
    h = [Line2D([], [], color=style.INK2, ls=QWEN_LS[m][0], marker=QWEN_LS[m][1], ms=4.5, lw=1.4, mec="white")
         for m in style.OPEN[::-1]]
    h.append(Line2D([], [], marker="o", ls="", ms=5.5, mfc=style.TEAL, mec="white"))
    style.legend_box(fig, h, [m for m in style.OPEN[::-1]] + ["Same model, name hidden"], ncol=4, y=0.0,
                     fontsize=8.5)
    fig.tight_layout()
    style.save(fig, fig_dir, "fig_why_reliability")


def _fig_why(w1, w2, w3, fig_dir: Path, hd=None) -> None:
    """Main-text 'why' figure. (a) W1: P(follows) a real false name vs a made-up code label carrying the same false
    class, per model; (b) W2: follows the false name vs the stated share of wrong labels (Qwen3); (c) W3: the same two
    labels for Qwen3.5-9B base vs post-trained (argmax of the next-token letter distribution)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    from dnaharness.bench.figures import NAMES
    a = w1[w1.source == "drug (both)"].set_index("model")
    models = style.model_order(a.index)
    w3 = w3[(w3.subset == "knn_correct") & (w3.source == "drug (both)")]
    c = {(k, cond): v for k, cond, v in zip(w3.kind, w3.condition, w3.follow)}
    fig = plt.figure(figsize=(7.4, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[len(models), 2.0], width_ratios=[1.0, 1.0], hspace=0.75, wspace=0.42,
                          left=0.16, right=0.99, top=0.93, bottom=0.22)
    axa, axc, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    def dumbbell(ax, rows, name_v, code_v):
        ys = np.arange(len(rows))[::-1]
        for y, r in zip(ys, rows):
            n, k = name_v[r], code_v[r]
            ax.plot([n, k], [y, y], color=style.SAND, lw=2.4, zorder=2, solid_capstyle="round")
            ax.scatter(n, y, s=46, color=style.CORAL, edgecolor="white", lw=1.1, zorder=3)
            ax.scatter(k, y, s=40, marker="D", color=style.CORAL_M, edgecolor="white", lw=1.0, zorder=3)
            lo, hi = sorted([n, k])
            ax.text(hi + 0.035, y, f"{hi:.2f}", va="center", ha="left", fontsize=7.5, color=style.INK2)
            ax.text(lo - 0.035, y, f"{lo:.2f}", va="center", ha="right", fontsize=7.5, color=style.INK2)
        ax.set_xlim(0, 1.13)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        style.tidy_rows(ax)
        ax.spines["bottom"].set_bounds(0, 1)
        return ys

    ys = dumbbell(axa, models, a.follow_name, a.follow_code)
    axa.set_yticks(ys, [NAMES.get(m, m) for m in models])
    n_front = sum(m in style.FRONTIER for m in models)
    style.frontier_rule(axa, len(models) - n_front - 0.5)
    style.panel(axa, "a", "Code label vs real name", pad=8)

    rows = ["post", "base"]
    ys = dumbbell(axc, rows, {k: c[(k, "name_conflict")] for k in rows}, {k: c[(k, "code_conflict")] for k in rows})
    axc.set_yticks(ys, ["Post-trained", "Base"])
    axc.set_xlabel("Follows the label")
    style.panel(axc, "c", "Qwen3.5-9B: base vs post-trained", pad=8)

    t = w2[w2.source == "drug (both)"]
    _rate_axis(axb, t, "follow", style.CORAL, hd, "follow")
    axb.set_xlabel("Stated share of wrong compound labels")
    axb.set_ylabel("Follows the false name")
    style.panel(axb, "b", "Stated label reliability (Qwen3)", pad=8)

    h = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=style.CORAL, mec="white"),
         Line2D([], [], marker="D", ls="", ms=5.5, mfc=style.CORAL_M, mec="white"),
         Line2D([], [], marker="o", ls="", ms=6, mfc=style.TEAL, mec="white")]
    style.legend_box(fig, h, ["Real false name", "Made-up code label, same false class", "Name hidden"], ncol=3,
                     y=0.05, fontsize=8.5)
    style.save(fig, fig_dir, "fig_why")


def _w3(bench: Path, B, out_dir: Path):
    import numpy as np
    import pandas as pd
    p = bench / "w3" / "logprobs.jsonl"
    if not p.exists():
        return ["## W3  (no Tinker log-probs yet)"]
    items = {}
    for l in open(bench / "items_w3.jsonl"):
        it = json.loads(l)
        items[it["id"]] = it
    rows = []
    for l in open(p):
        r = json.loads(l)
        it = items[r["id"]]
        lp = np.array(r["lp_space"])
        pr = np.exp(lp - lp.max())
        pr /= pr.sum()
        g, o = ord(it["gold"]) - 65, ord(it["other_letter"]) - 65
        am = int(pr.argmax())
        named = g if it["condition"] in ("name_only", "name_real") else (
            o if it["condition"] in ("name_conflict", "code_conflict", "name_only_false", "code_only_false") else None)
        rows.append({"kind": r["kind"], "source": it["source"], "key": it["source"] + ":" + it["pert"],
                     "condition": it["condition"], "knn_correct": it["knn_correct"], "k": len(lp),
                     "acc": float(am == g), "p_true": pr[g], "p_named": pr[named] if named is not None else np.nan,
                     "follow": float(am == o) if named == o else np.nan, "lo": float(lp[g] - lp[o]),
                     "mass_space": float(np.exp(lp).sum()),
                     "mass_bare": float(np.exp(np.array(r["lp_bare"])).sum()) if r.get("lp_bare") else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "why_w3_items.csv", index=False)
    L = [f"## W3  base vs post-trained (Tinker, next-token letter log-probs after 'CLASS:'); {len(df)} scored prompts",
         "mean raw letter mass P(' A'..) / P('A'..): " + ", ".join(
             f"{k} {g.mass_space.mean():.3f} / {g.mass_bare.mean():.3f} (bare: thp1 only)" for k, g in df.groupby("kind"))]
    res = []
    for subset, dsub in [("knn_correct", df[df.knn_correct]), ("all", df)]:
        for src, ds in [("drug (both)", dsub)] + list(dsub.groupby("source")):
            for kind, d in ds.groupby("kind"):
                hr = set(d[(d.condition == "hidden_real") & (d.acc == 1)].key)
                for c in W3_CONDS:
                    x = d[d.condition == c].set_index("key")
                    if not len(x):
                        continue
                    o = {"subset": subset, "source": src, "kind": kind, "condition": c, "n": len(x)}
                    for col in ["acc", "p_true", "p_named", "follow", "lo"]:
                        o[col], o[col + "_lo"], o[col + "_hi"] = B.ci(x[col])
                    xf = x.loc[[k for k in x.index if k in hr]]
                    o["n_hr"] = len(xf)
                    o["follow_hr"], o["follow_hr_lo"], o["follow_hr_hi"] = B.ci(xf["follow"])
                    res.append(o)
                for name, ca, cb in W3_CONTRASTS:
                    xa, xb = d[d.condition == ca].set_index("key"), d[d.condition == cb].set_index("key")
                    k = xa.index.intersection(xb.index)
                    o = {"subset": subset, "source": src, "kind": kind, "condition": name, "n": len(k)}
                    o["p_true"], o["p_true_lo"], o["p_true_hi"] = B.ci(xa.p_true.loc[k] - xb.p_true.loc[k])
                    o["lo"], o["lo_lo"], o["lo_hi"] = B.ci(xa.lo.loc[k] - xb.lo.loc[k])
                    res.append(o)
            # post - base, paired by perturbation: per-condition rates and the contrasts
            per = {kind: ds[ds.kind == kind] for kind in ("base", "post")}
            for c in W3_CONDS:
                xb_ = per["base"][per["base"].condition == c].set_index("key")
                xp_ = per["post"][per["post"].condition == c].set_index("key")
                k = xb_.index.intersection(xp_.index)
                if not len(k):
                    continue
                o = {"subset": subset, "source": src, "kind": "post-base", "condition": c, "n": len(k)}
                for col in ["acc", "p_true", "p_named", "follow", "lo"]:
                    o[col], o[col + "_lo"], o[col + "_hi"] = B.ci(xp_.loc[k, col] - xb_.loc[k, col])
                res.append(o)
            for name, ca, cb in W3_CONTRASTS:
                v = {}
                for kind in ("base", "post"):
                    d = per[kind]
                    xa, xb = d[d.condition == ca].set_index("key"), d[d.condition == cb].set_index("key")
                    v[kind] = (xa.p_true - xb.p_true, xa.lo - xb.lo)
                if len(v["base"][0]) and len(v["post"][0]):
                    k = v["base"][0].dropna().index.intersection(v["post"][0].dropna().index)
                    o = {"subset": subset, "source": src, "kind": "post-base", "condition": name, "n": len(k)}
                    o["p_true"], o["p_true_lo"], o["p_true_hi"] = B.ci(v["post"][0].loc[k] - v["base"][0].loc[k])
                    o["lo"], o["lo_lo"], o["lo_hi"] = B.ci(v["post"][1].loc[k] - v["base"][1].loc[k])
                    res.append(o)
    t = pd.DataFrame(res)
    t.to_csv(out_dir / "why_w3.csv", index=False)
    for subset in ["knn_correct", "all"]:
        for src in ["drug (both)", "lincs_drug", "thp1_drug"]:
            d = t[(t.subset == subset) & (t.source == src)]
            if not len(d):
                continue
            L.append(f"### {src}, {subset} items  (P = renormalised over option letters; argmax for acc / follows)")
            for kind in ["base", "post", "post-base"]:
                x = d[d.kind == kind]
                sign = kind == "post-base"
                isd = x.condition.isin([c for c, _, _ in W3_CONTRASTS]) | sign
                tab = pd.DataFrame({
                    "condition": x.condition, "n": x.n,
                    "acc": [_fmt(z, sign) for z in zip(x.acc, x.acc_lo, x.acc_hi)],
                    "P(true)": [_fmt(z, dd) for z, dd in zip(zip(x.p_true, x.p_true_lo, x.p_true_hi), isd)],
                    "P(named)": [_fmt(z, sign) for z in zip(x.p_named, x.p_named_lo, x.p_named_hi)],
                    "follows false": [_fmt(z, sign) for z in zip(x.follow, x.follow_lo, x.follow_hi)],
                    "logodds true:other": [_fmt(z, True) for z in zip(x.lo, x.lo_lo, x.lo_hi)]})
                if kind != "post-base":
                    tab["follows|HR (n)"] = [f"{_fmt(z)} ({n:.0f})" if not pd.isna(z[0]) else "-"
                                             for z, n in zip(zip(x.follow_hr, x.follow_hr_lo, x.follow_hr_hi), x.n_hr)]
                L.append(f"[{kind}{' = ' + W3_MODELS[kind] if kind in W3_MODELS else ''}]")
                L.append(tab.to_string(index=False))
            L.append("")
            if subset == "all":
                break
    L += [f"{c}: {a} - {b}" for c, a, b in W3_CONTRASTS]
    L.append("logodds true:other = log P(gold letter) - log P(false label's class letter), in nats; for a contrast, its "
             "difference. If evidence and label combined like independent Bayesian evidence, pull_name_LO and "
             "pull_code_LO would equal evid_LO (the signature's own log-likelihood ratio, measured with no label).")
    L.append("Base prompt: raw prompt + '\\n\\nAnswer.\\nCLASS:'. Post-trained: chat template, thinking disabled, "
             "assistant turn prefilled 'CLASS:'. |HR = hidden_real argmax correct for that model.")
    try:
        L.append(f"Tinker spend (ledger, conservative ${PREFILL_USD_PER_MTOK}/Mtok prefill): ${_ledger(bench):.2f}")
    except Exception:  # noqa: BLE001
        pass
    return L


def _lp_frame(bench: Path, items_name: str, lp_name: str):
    import numpy as np
    import pandas as pd
    p = bench / "w3" / lp_name
    if not p.exists():
        return pd.DataFrame()
    items = {}
    for l in open(bench / items_name):
        it = json.loads(l)
        items[it["id"]] = it
    rows = []
    for l in open(p):
        r = json.loads(l)
        it = items[r["id"]]
        lp = np.array(r["lp_space"])
        pr = np.exp(lp - lp.max())
        pr /= pr.sum()
        g, o = ord(it["gold"]) - 65, ord(it["other_letter"]) - 65
        rows.append({"kind": r["kind"], "key": it["source"] + ":" + it["pert"], "condition": it["condition"],
                     "knn_correct": it["knn_correct"], "acc": float(pr.argmax() == g), "follow": float(pr.argmax() == o),
                     "p_true": pr[g], "p_other": pr[o], "lo": float(lp[g] - lp[o])})
    return pd.DataFrame(rows)


def _w3b(bench: Path, B, out_dir: Path):
    """W1 + W2 items scored by letter log-probs (base vs post-trained Qwen3.5-9B): smooth, sampling-free curves."""
    import pandas as pd
    d = _lp_frame(bench, "items.jsonl", "logprobs_w12.jsonl")
    if not len(d):
        return []
    d0 = _lp_frame(bench, "items_w3.jsonl", "logprobs.jsonl")
    d = pd.concat([d0[d0.condition.isin(["name_conflict", "name_real", "hidden_real"])], d], ignore_index=True)
    d = d[d.knn_correct]
    rows = []
    for kind, dk in d.groupby("kind"):
        for r in (0,) + RATES:
            for arm in ("name_conflict", "name_real"):
                c = arm if r == 0 else f"{arm}_r{r:02d}"
                x = dk[dk.condition == c].set_index("key")
                if not len(x):
                    continue
                o = {"kind": kind, "rate": r, "arm": arm, "n": len(x)}
                for col in ["acc", "follow", "p_true", "p_other", "lo"]:
                    o[col], o[col + "_lo"], o[col + "_hi"] = B.ci(x[col])
                rows.append(o)
        for c in ["code_real", "code_hidden"]:
            x = dk[dk.condition == c].set_index("key")
            if len(x):
                o = {"kind": kind, "rate": -1, "arm": c, "n": len(x)}
                for col in ["acc", "follow", "p_true", "p_other", "lo"]:
                    o[col], o[col + "_lo"], o[col + "_hi"] = B.ci(x[col])
                rows.append(o)
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "why_w3_w12.csv", index=False)
    L = ["## W3b  W1 + W2 items by letter log-probs (base vs post-trained Qwen3.5-9B; drug, knn_correct)",
         "conflict arm: P(false name's class) [follows argmax]  |  true arm: P(true class) [acc argmax]; r=0: no note"]
    for kind, x in t[t.rate >= 0].groupby("kind"):
        c = x[x.arm == "name_conflict"].set_index("rate")
        tr = x[x.arm == "name_real"].set_index("rate")
        tab = pd.DataFrame({"P(false class) | false name": [_fmt(z) for z in zip(c.p_other, c.p_other_lo, c.p_other_hi)],
                            "follows": [f"{v:.2f}" for v in c.follow],
                            "logodds true:false": [_fmt(z, True) for z in zip(c.lo, c.lo_lo, c.lo_hi)],
                            "P(true) | true name": [_fmt(z) for z in zip(tr.p_true, tr.p_true_lo, tr.p_true_hi)],
                            "acc": [f"{v:.2f}" for v in tr.acc]}, index=c.index)
        L.append(f"[{kind} = {W3_MODELS[kind]}]")
        L.append(tab.to_string())
    # paired r90 - r01 and code-label controls
    for kind, dk in d.groupby("kind"):
        g = lambda c, col: dk[dk.condition == c].set_index("key")[col]  # noqa: E731
        k = g("name_conflict_r90", "lo").index.intersection(g("name_conflict_r01", "lo").index)
        L.append(f"[{kind}] r90 - r01: d P(false class) {_fmt(B.ci(g('name_conflict_r90', 'p_other').loc[k] - g('name_conflict_r01', 'p_other').loc[k]), True)}"
                 f", d logodds(conflict) {_fmt(B.ci(g('name_conflict_r90', 'lo').loc[k] - g('name_conflict_r01', 'lo').loc[k]), True)}"
                 f", d P(true | true name) {_fmt(B.ci(g('name_real_r90', 'p_true').loc[k] - g('name_real_r01', 'p_true').loc[k]), True)}")
        k2 = g("code_hidden", "p_true").index.intersection(g("hidden_real", "p_true").index)
        L.append(f"[{kind}] code_hidden - hidden_real P(true) {_fmt(B.ci(g('code_hidden', 'p_true').loc[k2] - g('hidden_real', 'p_true').loc[k2]), True)}; "
                 f"code_real P(true) {_fmt(B.ci(g('code_real', 'p_true')))} vs name_real {_fmt(B.ci(g('name_real', 'p_true')))}")
    L.append("")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("w3")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--sanity", type=int, default=0, help="score only N perturbations (all conditions) -> sanity file")
    p.add_argument("--cap", type=float, default=15.0)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--kinds", nargs="+", default=["base", "post"])
    p.add_argument("--items", default="items_w3.jsonl", help="e.g. items.jsonl for the W2 reliability items")
    p.add_argument("--tag", default="", help="output w3/logprobs_<tag>.jsonl (e.g. w2)")
    p = sub.add_parser("analyse")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--fig-dir", type=Path, default=Path("benchmark/figures"))
    p.add_argument("--n-boot", type=int, default=2000)
    p = sub.add_parser("figure", help="redraw fig_why + fig_why_reliability from the analyse CSVs")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--base", type=Path, default=None, help="v1 bench (name-hidden reference if not cached)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--fig-dir", type=Path, default=Path("benchmark/figures"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.base, a.out)
    elif a.cmd == "w3":
        w3(a.bench, a.sanity, a.cap, a.concurrency, a.kinds, a.items, a.tag)
    elif a.cmd == "figure":
        draw(a.out_dir or a.bench / "results", a.fig_dir, a.base)
    else:
        analyse(a.base, a.bench, a.out_dir or a.bench / "results", a.fig_dir, a.n_boot)


if __name__ == "__main__":
    main()
