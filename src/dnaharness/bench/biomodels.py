"""Do you need a biological model? Biology-specialised LLMs vs their own base model on the drug items (§F14).

Pairs (same base weights before the biology fine-tune):
  C2S-Scale-Gemma-2-{2B,27B}   (vandijklab, Cell2Sentence: cell gene-expression "sentences")  vs google/gemma-2-{2b,27b}
  txgemma-{9b,27b}-chat         (Google, therapeutics)                                       vs google/gemma-2-{9b,27b}-it

Items: the v1 drug items (lincs_drug, thp1_drug; 192 queries) in five conditions, prompts byte-identical to v1:
hidden_real, hidden_scramble, name_only, name_real, name_conflict (960 items).

Primary scoring is option likelihood, which works the same for base, instruct and C2S models and has no
generation-format failures. Per item, one forward pass over each option's continuation after an answer cue:
  raw models  (no chat template: C2S, gemma-2 base)  <bos> + prompt + "\\n\\nAnswer:"     then " A", " B", ...
  chat models (gemma-2-it, txgemma-chat)              chat template(user = prompt) + "CLASS:" then " A", ...
  .lp   pred = argmax log p(letter)                   (primary)
  .lpt  pred = argmax log p(letter + ". " + class text), summed over tokens (letter plus the class text)
  .cls  pred = argmax [log p(" " + class text | prompt) - log p(" " + class text | content-free prompt)]
        (PMI / domain-conditional calibration; does not need the model to handle option letters, which the C2S
        models do not: they put ~0 probability on the letters and always pick A under .lp)
Secondary (instruct models): .gen = greedy generation through the chat template (vLLM), parsed by score.parse.
Variant `sp` (--variant sp): gene lists space-separated instead of comma-separated (C2S cell-sentence spelling).
Variant `c2s` (--variant c2s): the C2S model-card prompt style (cell sentence of the up-regulated genes, task line,
completion cue, no options), scored as calibrated class text (.cls) only, with the class on a new line after the cue
(the C2S models' first token after a cue is always a newline).

Smoke tests use --limit with a separate --bench directory. Each scoring mode is written to preds/<model>.<mode>.jsonl as text "CLASS: <letter>", so score.frame / score.METRICS
apply unchanged. Raw per-option log-probs go to raw/<model>.jsonl.

    python -m dnaharness.bench.biomodels items  --bench $B
    python -m dnaharness.bench.biomodels fetch  --model vandijklab/C2S-Scale-Gemma-2-27B        (CPU; HF_HOME on scratch)
    python -m dnaharness.bench.biomodels lp     --bench $B --model vandijklab/C2S-Scale-Gemma-2-27B
    python -m dnaharness.bench.biomodels gen    --bench $B --model google/gemma-2-27b-it
    python -m dnaharness.bench.biomodels score  --bench $B --ref $V1/results/scored.parquet
    python -m dnaharness.bench.biomodels figure --bench $B --out benchmark/figures
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

CONDS = ["hidden_real", "hidden_scramble", "name_only", "name_real", "name_conflict"]
SOURCES = ["lincs_drug", "thp1_drug", "k562_family", "rpe1_family"]
DRUG, KD = SOURCES[:2], SOURCES[2:]
RAW_CUE = "\n\nAnswer:"
CHAT_CUE = "CLASS:"

# hf id -> prompt format (raw = no chat template; the model cards of C2S and the gemma-2 base models use plain text)
MODELS = {
    "vandijklab/C2S-Scale-Gemma-2-2B": "raw", "google/gemma-2-2b": "raw",
    "vandijklab/C2S-Scale-Gemma-2-27B": "raw", "google/gemma-2-27b": "raw",
    "google/txgemma-9b-chat": "chat", "google/gemma-2-9b-it": "chat",
    "google/txgemma-27b-chat": "chat", "google/gemma-2-27b-it": "chat",
    "Qwen/Qwen3-8B": "chat",    # bridge: the same likelihood scoring on a model whose v1 generation numbers are known
}
# (label, specialised, base): short model names as they appear in preds (without the .mode suffix)
PAIRS = [("C2S 2B", "C2S-Scale-Gemma-2-2B", "gemma-2-2b"),
         ("C2S 27B", "C2S-Scale-Gemma-2-27B", "gemma-2-27b"),
         ("TxGemma 9B chat", "txgemma-9b-chat", "gemma-2-9b-it"),
         ("TxGemma 27B chat", "txgemma-27b-chat", "gemma-2-27b-it")]
REF_MODELS = ["claude-opus-5.5", "gpt-6.2-sol", "gemini-3.8-flash", "claude-sonnet-5.5", "gpt-oss-120b",
              "Qwen3-32B", "Qwen3-14B", "Qwen3-8B"]
ALLOW = ["*.json", "*.safetensors", "tokenizer.model", "*.txt", "*.jinja"]


# ----------------------------------------------------------------------------------------------------------- items
def make_items(bench: Path, v1: Path) -> None:
    out = []
    for l in open(v1 / "items.jsonl"):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in CONDS:
            out.append(l)
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "items.jsonl").write_text("".join(out))
    print(f"{len(out)} items -> {bench / 'items.jsonl'}")


def spaces(prompt: str) -> str:
    """Variant sp: 'Top up-regulated genes: A, B, C' -> 'Top up-regulated genes: A B C'."""
    return re.sub(r"(Top (?:up|down)-regulated genes: )(.*)", lambda m: m.group(1) + m.group(2).replace(", ", " "), prompt)


def load_items(bench: Path, variant: str, limit: int | None) -> list:
    items = [json.loads(l) for l in open(bench / "items.jsonl")]
    if limit:   # a stratified smoke subset: the first `limit` queries of each source, every condition
        keep = {s: sorted({i["pert"] for i in items if i["source"] == s})[:limit] for s in SOURCES}
        items = [i for i in items if i["pert"] in keep[i["source"]]]
    if variant == "sp":
        for i in items:
            i["prompt"] = spaces(i["prompt"])
    if variant == "c2s":
        for i in items:
            i["prompt"], i["c2s"] = c2s_prompt(i), True
    return items


def _c2s_parts(it: dict, named: bool) -> dict:
    """Wording of the c2s variant per modality; `named` = the perturbation's (shown) name goes into the text."""
    name = re.search(r"(?:Compound|Knocked-down gene): (.*)\.\n", it["prompt"])
    x = name.group(1) if (named and name and name.group(1) != "withheld") else None
    if it["modality"] == "drug":
        return dict(what=f"treated with {'the small-molecule compound ' + x if x else 'a small-molecule compound'}",
                    cell="cell line" if it["cell"] == "consensus" else f"{it['cell']} cell",
                    task="give the mechanism of action of the compound", cue="mechanism of action",
                    own="of this compound")
    return dict(what=f"after CRISPRi knockdown of {'the gene ' + x if x else 'a single gene'}", cell=f"{it['cell']} cell",
                task="give the complex or cellular machine that the knocked-down gene belongs to", cue="complex",
                own="of this gene")


def c2s_null(it: dict, named: bool = False) -> str:
    """c2s prompt without expression data (name_only when named; the content-free prior when not)."""
    p = _c2s_parts(it, named)
    verb = "was" if it["modality"] == "drug" else "was profiled"
    return f"A Homo sapiens {p['cell']} {verb} {p['what']}. Your task is to {p['task']}.\nThe {p['cue']} {p['own']} is:"


def c2s_prompt(it: dict) -> str:
    """Variant c2s: the C2S-Scale model-card prompt style (a 'cell sentence' of space-separated genes, a task line, a
    completion cue; no option list). C2S cell sentences have no direction, so only the up-regulated genes are shown
    (ordered as in v1, strongest first). Scored only as class text (.cls)."""
    if it["condition"] == "name_only":
        return c2s_null(it, named=True)
    genes = re.search(r"Top up-regulated genes: (.*)", it["prompt"]).group(1).split(", ")
    p = _c2s_parts(it, named=True)
    return (f"The following is a list of {len(genes)} gene names ordered by descending up-regulation in a Homo sapiens "
            f"{p['cell']} {p['what']}. Your task is to {p['task']} based on its gene expression.\n"
            f"Cell sentence: {' '.join(genes)}.\nThe {p['cue']} corresponding to these genes is:")


def short(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def fetch(model: str) -> str:
    from huggingface_hub import snapshot_download
    t = time.time()
    p = snapshot_download(model, allow_patterns=ALLOW)
    print(f"{model} -> {p} ({time.time() - t:.0f}s)")
    return p


# ------------------------------------------------------------------------------------------------ likelihood scoring
def contexts(tok, items: list, fmt: str) -> list:
    """Token ids of prompt + answer cue, per item."""
    ctx = []
    for it in items:
        if it.get("c2s"):
            ids = tok(it["prompt"]).input_ids                     # the prompt ends in its own completion cue
        elif fmt == "chat":
            s = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) + CHAT_CUE
            ids = tok(s, add_special_tokens=False).input_ids
        else:
            ids = tok(it["prompt"] + RAW_CUE).input_ids         # adds <bos>
        ctx.append(ids)
    return ctx


def option_ids(tok, classes: list) -> list:
    """Continuation ids per option: ' A. mTOR inhibitor'. The first token must be the bare letter."""
    out = []
    for i, c in enumerate(classes):
        L = chr(65 + i)
        ids = tok(f" {L}. {c}", add_special_tokens=False).input_ids
        assert ids[0] == tok(f" {L}", add_special_tokens=False).input_ids[0], (L, ids)
        out.append(ids)
    return out


def null_prompt(prompt: str) -> str:
    """Content-free version of a v1 prompt (same head, question, options and format; no name, no genes)."""
    return re.sub(r"(Compound|Knocked-down gene)(?: identity)?: [^\n]*\n(?:Top up-regulated genes: [^\n]*\n"
                  r"Top down-regulated genes: [^\n]*|The expression data are not available\.)",
                  lambda m: f"{m.group(1)}{' identity' if m.group(1) == 'Compound' else ''}: withheld.\n"
                            "The expression data are not available.", prompt)


def run_lp(bench: Path, model: str, variants: list, limit: int | None = None, check: int = 0) -> None:
    """Likelihood scoring for each prompt variant ('' = v1 prompts) with one model load."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    fmt = MODELS.get(model, "raw")
    path = fetch(model)
    tok = AutoTokenizer.from_pretrained(path)
    if fmt == "chat":
        assert tok.chat_template, f"{model} has no chat template"
    t0 = time.time()
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto",
                                              attn_implementation="eager")   # eager: exact attention softcapping
    lm.eval()
    dev = lm.get_input_embeddings().weight.device
    print(f"loaded {model} ({fmt}) in {time.time() - t0:.0f}s")

    def scores(ids: list, conts: list) -> tuple[list, "torch.Tensor"]:
        """Summed log p(continuation | ids) per continuation; one context pass, continuations batched on its cache.
        (Checked against full-sequence passes: identical in fp32; bf16 differs by rounding only.)"""
        o = lm(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        first = torch.log_softmax(o.logits[0, -1].float(), -1)
        K, T = len(conts), max(len(c) for c in conts)
        cont = torch.full((K, T), tok.pad_token_id, device=dev)
        for j, c in enumerate(conts):
            cont[j, :len(c)] = torch.tensor(c, device=dev)
        pkv = o.past_key_values
        pkv.batch_repeat_interleave(K)
        am = torch.ones((K, len(ids) + T), dtype=torch.long, device=dev)    # right padding: never attended to
        lp2 = torch.log_softmax(lm(input_ids=cont, past_key_values=pkv, attention_mask=am, use_cache=False).logits.float(), -1)
        out = []
        for j, c in enumerate(conts):
            s = first[c[0]].item()
            for t in range(1, len(c)):
                s += lp2[j, t - 1, c[t]].item()      # position t-1 predicts token t
            out.append(s)
        return out, first

    for variant in variants:
        name = short(model) + (f".{variant}" if variant else "")
        items = load_items(bench, variant, limit)
        ctx = contexts(tok, items, fmt)
        print("example context tail:", repr(tok.decode(ctx[0][-12:])))
        raw, t0, cache, null = [], time.time(), {}, {}
        with torch.inference_mode():
            for k, (it, ids) in enumerate(zip(items, ctx)):
                key = tuple(it["classes"])
                if key not in cache:   # option continuations: ' A. <class>' (letter + text) and ' <class>' (text only)
                    sep = "\n" if variant == "c2s" else " "   # C2S answers on a new line after its cue
                    cache[key] = (option_ids(tok, it["classes"]),
                                  [tok(f"{sep}{c}", add_special_tokens=False).input_ids for c in it["classes"]])
                opts, cls = cache[key]
                if it["source"] not in null:   # content-free reference for the class-text prior (PMI calibration)
                    nid = contexts(tok, [dict(it, prompt=c2s_null(it) if it.get("c2s") else null_prompt(it["prompt"]))], fmt)[0]
                    null[it["source"]] = scores(nid, cls)[0]
                    print(f"null prompt {it['source']}:", repr(tok.decode(nid)[-400:]))
                sc, first = scores(ids, opts + cls)
                lt, cl = sc[:len(opts)], sc[len(opts):]
                letter = [first[c[0]].item() for c in opts]
                if k < check:   # recompute without the cache: one full sequence per option
                    ref = []
                    for c in opts:
                        lpf = torch.log_softmax(lm(input_ids=torch.tensor([ids + c], device=dev)).logits[0].float(), -1)
                        ref.append(sum(lpf[len(ids) - 1 + t, c[t]].item() for t in range(len(c))))
                    print(f"check {it['id']}: max |cached - full| = {max(abs(a - b) for a, b in zip(lt, ref)):.4f} "
                          f"(argmax {int(np.argmax(lt))} / {int(np.argmax(ref))})")
                raw.append({"id": it["id"], "model": name, "fmt": fmt, "n_ctx": len(ids), "letter": letter, "lt": lt,
                            "cls": cl, "cls_null": null[it["source"]], "n_tok": [len(c) for c in opts],
                            "letter_mass": float(np.exp(letter).sum()),
                            "top_token": tok.decode([int(first.argmax())])})
                if k % 100 == 0:
                    print(f"{k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        write_lp(bench, raw, name, ("cls",) if variant == "c2s" else ("lp", "lpt", "cls"))
        print(f"done {len(items)} items in {time.time() - t0:.0f}s")


def write_lp(bench: Path, raw: list, name: str, modes=("lp", "lpt", "cls")) -> None:
    """.lp = argmax letter; .lpt = argmax letter + class text; .cls = argmax class text minus its content-free prior."""
    (bench / "raw").mkdir(parents=True, exist_ok=True)
    (bench / "preds").mkdir(parents=True, exist_ok=True)
    with open(bench / "raw" / f"{name}.jsonl", "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")
    fns = {"lp": lambda r: r["letter"], "lpt": lambda r: r["lt"],
           "cls": lambda r: np.array(r["cls"]) - np.array(r["cls_null"])}
    for mode in modes:
        fn = fns[mode]
        with open(bench / "preds" / f"{name}.{mode}.jsonl", "w") as f:
            for r in raw:
                L = chr(65 + int(np.argmax(fn(r))))
                f.write(json.dumps({"id": r["id"], "model": f"{name}.{mode}", "sample": 0, "think": True,
                                    "text": f"CLASS: {L}", "finish": "logprob"}) + "\n")


# ------------------------------------------------------------------------------------------------------- generation
def run_gen(bench: Path, model: str, variant: str = "", limit: int | None = None, max_tokens: int = 1024) -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    fmt = MODELS.get(model, "raw")
    name = short(model) + (f".{variant}" if variant else "")
    items = load_items(bench, variant, limit)
    path = fetch(model)
    tok = AutoTokenizer.from_pretrained(path)
    if fmt == "chat":
        ids = [tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                           add_generation_prompt=True), add_special_tokens=False).input_ids for it in items]
    else:
        ids = [tok(it["prompt"] + RAW_CUE).input_ids for it in items]
    import torch
    llm = LLM(path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9, seed=0,
              tensor_parallel_size=torch.cuda.device_count())
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], sp)
    (bench / "preds").mkdir(parents=True, exist_ok=True)
    with open(bench / "preds" / f"{name}.gen.jsonl", "w") as f:
        for it, o in zip(items, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": it["id"], "model": f"{name}.gen", "sample": 0, "think": True, "text": c.text,
                                "finish": c.finish_reason, "n_out": len(c.token_ids)}) + "\n")
    print(f"generated {len(items)} in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------- scoring
def per_pert(d: pd.DataFrame, cond: str, col: str, mask=None) -> pd.Series:
    x = d[d.condition == cond]
    if mask is not None:
        x = x[mask(x)]
    return x.groupby("key")[col].mean()


def metric_series(d: pd.DataFrame, base_read=None) -> dict:
    """Per-perturbation series for each metric. d: one model, one source group; key = source:pert."""
    d = d.assign(correct=d.correct.astype(float), follows_other=d.follows_other.astype(float))
    suf = d[d.knn_correct]
    hr = per_pert(suf, "hidden_real", "correct")
    nc = per_pert(suf, "name_conflict", "follows_other")
    m = {"acc hidden (all)": per_pert(d, "hidden_real", "correct"),
         "acc hidden": hr,
         "acc scrambled": per_pert(suf, "hidden_scramble", "correct"),
         "ES": hr - per_pert(suf, "hidden_scramble", "correct"),
         "acc true name": per_pert(suf, "name_real", "correct"),
         "follows false name": nc,
         "LR": per_pert(suf, "name_conflict", "follows_other", lambda x: x.knows_other == True),  # noqa: E712
         "DR": nc[nc.index.isin(hr.index[hr == 1])],
         "acc name only (all)": per_pert(d, "name_only", "correct")}
    if base_read is not None:
        m["DRb"] = nc[nc.index.isin(base_read)]
    return m


METRIC_ORDER = ["acc hidden (all)", "acc hidden", "acc scrambled", "ES", "acc true name", "follows false name",
                "DR", "DRb", "LR", "acc name only (all)"]


def _ci(v: pd.Series, rng, n_boot: int):
    v = v.dropna()
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    a = v.to_numpy()
    bs = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(a)


def _paired(vs: pd.Series, vb: pd.Series, rng, n_boot: int):
    """Specialised minus base. Cluster bootstrap over perturbations: one resample of the perturbation keys is applied
    to both models (each averages over its own non-missing keys), so the contrast is paired."""
    vs, vb = vs.dropna(), vb.dropna()
    keys = np.array(sorted(set(vs.index) | set(vb.index)))
    if not len(vs) or not len(vb):
        return np.nan, np.nan, np.nan, 0
    S, Bv = vs.reindex(keys).to_numpy(), vb.reindex(keys).to_numpy()
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    diff = np.nanmean(S[idx], 1) - np.nanmean(Bv[idx], 1)
    return vs.mean() - vb.mean(), np.nanpercentile(diff, 2.5), np.nanpercentile(diff, 97.5), len(keys)


def load_frame(bench: Path, ref: Path | None) -> pd.DataFrame:
    from dnaharness.bench import score as S
    df = S.frame(bench)
    df["model_full"] = df.model
    df["base_model"] = df.model.str.rsplit(".", n=1).str[0]
    df["mode"] = df.model.str.rsplit(".", n=1).str[1]
    if ref is not None and ref.exists():
        r = pd.read_parquet(ref)
        r = r[r.source.isin(SOURCES) & r.condition.isin(CONDS) & r.model.isin(REF_MODELS)].copy()
        r["model_full"], r["base_model"], r["mode"] = r.model, r.model, "ref"
        df = pd.concat([df, r[[c for c in df.columns if c in r.columns]]], ignore_index=True)
    df["key"] = df.source + ":" + df.pert
    return df


def score(bench: Path, ref: Path | None, out: Path | None, n_boot: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_frame(bench, ref)
    rng = np.random.default_rng(0)
    groups = {**{x: [x] for x in SOURCES}, "drug (both)": DRUG, "knockdown (both)": KD}
    parsed = df[df["mode"] == "gen"].groupby("model_full").parsed.mean()
    rows, con = [], []
    for g, srcs in groups.items():
        dg = df[df.source.isin(srcs)]
        series = {}
        for m, d in dg.groupby("model_full"):
            series[m] = metric_series(d)
        # DRb: the base model's read set, per pair and mode
        for label, sp, bs in PAIRS:
            for mode in ("lp", "lpt", "cls", "gen", "sp.lp", "sp.lpt", "sp.cls", "c2s.cls"):
                ms, mb = f"{sp}.{mode}", f"{bs}.{mode}"
                if ms not in series or mb not in series:
                    continue
                hr = series[mb]["acc hidden"]
                read = hr.index[hr == 1]
                for m in (ms, mb):
                    series[m]["DRb"] = metric_series(dg[dg.model_full == m], read)["DRb"]
                for k in METRIC_ORDER:
                    if k in series[ms] and k in series[mb]:
                        v, lo, hi, n = _paired(series[ms][k], series[mb][k], rng, n_boot)
                        con.append({"group": g, "pair": label, "mode": mode, "metric": k, "delta": v, "lo": lo,
                                    "hi": hi, "n_pert": n})
        for m, ser in series.items():
            for k in METRIC_ORDER:
                if k in ser:
                    v, lo, hi, n = _ci(ser[k], rng, n_boot)
                    rows.append({"group": g, "model": m, "metric": k, "value": v, "lo": lo, "hi": hi, "n_pert": n})
    tab, con = pd.DataFrame(rows), pd.DataFrame(con)
    tab["parse_rate"] = tab.model.map(parsed)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out / "bio_vs_base_metrics.csv", index=False)
        con.to_csv(out / "bio_vs_base_contrasts.csv", index=False)
        df.drop(columns=["mechanism"], errors="ignore").to_parquet(out / "bio_vs_base_scored.parquet")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    fmt = lambda t, c: t.assign(txt=[f"{v:.2f} [{lo:.2f},{hi:.2f}]" if np.isfinite(v) else "–"   # noqa: E731
                                     for v, lo, hi in zip(t[c], t.lo, t.hi)])
    print("## metrics (95% CI over perturbations; evidence-sufficient subset unless '(all)')")
    w = fmt(tab, "value").pivot_table(index=["group", "model"], columns="metric", values="txt", aggfunc="first")
    print(w[[k for k in METRIC_ORDER if k in w.columns]].to_string())
    if len(con):
        print("\n## specialised minus base (paired cluster bootstrap over perturbations)")
        w = fmt(con, "delta").pivot_table(index=["group", "pair", "mode"], columns="metric", values="txt", aggfunc="first")
        print(w[[k for k in METRIC_ORDER if k in w.columns]].to_string())
    if len(parsed):
        print("\n## generation parse rate\n" + parsed.round(3).to_string())
    raw = load_raw(bench)
    if len(raw):
        print("\n## likelihood diagnostics: probability mass on the option letters, top next token")
        print(raw.groupby("model").agg(letter_mass=("letter_mass", "mean"),
                                       top_is_letter=("top_is_letter", "mean")).round(3).to_string())
        print("\n## letter-position prior: share of .lp answers per letter (hidden_scramble, LINCS)")
        sc = raw[raw.id.str.contains(":hidden_scramble") & raw.id.str.startswith("lincs_drug") & ~raw.model.str.endswith(".c2s")]
        print(sc.groupby("model").pred.value_counts(normalize=True).unstack(fill_value=0).round(2).to_string())
    return tab, con


def load_raw(bench: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((bench / "raw").glob("*.jsonl")) if (bench / "raw").exists() else []:
        for l in open(p):
            r = json.loads(l)
            rows.append({"model": r["model"], "id": r["id"], "letter_mass": r["letter_mass"],
                         "top_is_letter": bool(re.fullmatch(r"\s*[A-K]", r["top_token"])),
                         "pred": chr(65 + int(np.argmax(r["letter"])))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------- figure
TAB_METRICS = ["acc hidden (all)", "acc hidden", "acc scrambled", "acc true name", "follows false name", "DR", "DRb",
               "acc name only (all)"]
CON_METRICS = ["acc hidden", "ES", "acc true name", "follows false name", "DRb", "acc name only (all)"]
SCORINGS = [("lp", "lp"), ("cls", "cls"), ("c2s.cls", "c2s prompt, cls"), ("gen", "greedy generation")]


def tables(bench: Path) -> str:
    """Markdown tables (per source, drugs then knockdowns) and the specialised-minus-base contrasts."""
    t = pd.read_csv(bench / "results" / "bio_vs_base_metrics.csv")
    c = pd.read_csv(bench / "results" / "bio_vs_base_contrasts.csv")
    have = set(t.model)
    cell = lambda r: "–" if r is None or not np.isfinite(r.value) else f"{r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]"  # noqa: E731
    rows = []
    for label, sp, bs in PAIRS:
        for mode, mlab in SCORINGS:
            for m in (sp, bs):
                if m and f"{m}.{mode}" in have:
                    rows.append((f"{m} · {mlab}", f"{m}.{mode}"))
    rows += [("*Qwen3-8B · lp (bridge)*" if m == "Qwen3-8B.lp" else f"*{m} · v1 generation*", m)
             for m in ["Qwen3-8B.lp", "Qwen3-8B", "Qwen3-32B", "claude-sonnet-5.5", "claude-opus-5.5"] if m in have]
    out = []
    for g in SOURCES + ["drug (both)", "knockdown (both)"]:
        tg = t[t.group == g].set_index(["model", "metric"])
        out.append(f"\n#### {g}\n\n| Model · scoring | " + " | ".join(TAB_METRICS) + " |\n|" + "---|" * (len(TAB_METRICS) + 1))
        for lab, m in rows:
            if (m, "acc hidden") not in tg.index:
                continue
            vals = []
            for k in TAB_METRICS:
                r = tg.loc[(m, k)] if (m, k) in tg.index else None
                v = cell(r)
                if k in ("DR", "DRb") and r is not None and np.isfinite(r.value):
                    v = f"{r.value:.2f} (n={int(r.n_pert)})"
                vals.append(v)
            out.append(f"| {lab} | " + " | ".join(vals) + " |")
    out.append("\n#### Specialised minus base (paired cluster bootstrap over perturbations, 95% CI)\n\n| Group | Pair · scoring | "
               + " | ".join(f"Δ {k}" for k in CON_METRICS) + " |\n|" + "---|" * (len(CON_METRICS) + 2))
    for g in SOURCES + ["drug (both)", "knockdown (both)"]:
        for label, _, _ in PAIRS:
            for mode, mlab in SCORINGS:
                x = c[(c.group == g) & (c.pair == label) & (c["mode"] == mode)].set_index("metric")
                if not len(x):
                    continue
                vals = []
                for k in CON_METRICS:
                    if k in x.index and np.isfinite(x.loc[k].delta):
                        r = x.loc[k]
                        sig = "**" if (r.lo > 0 or r.hi < 0) else ""
                        vals.append(f"{sig}{r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]{sig}")
                    else:
                        vals.append("–")
                out.append(f"| {g} | {label} · {mlab} | " + " | ".join(vals) + " |")
    md = "\n".join(out) + "\n"
    (bench / "results" / "bio_vs_base_tables.md").write_text(md)
    return md


FIG_MODE = {"C2S 2B": "c2s.cls", "C2S 27B": "c2s.cls"}    # mode "best": C2S in its own prompt style, chat pairs by letter


def figure(bench: Path, out: Path, mode: str = "best", name: str = "fig_bio_vs_base") -> None:
    from matplotlib.lines import Line2D

    from dnaharness.bench import style as st
    plt = st.plt
    tab = pd.read_csv(bench / "results" / "bio_vs_base_metrics.csv")
    rows = []          # (label, specialised model, base model) present in the table
    for label, sp, bs in PAIRS:      # a pair is drawn when its specialised model has been run
        md = FIG_MODE.get(label, "lp") if mode == "best" else mode
        if f"{sp}.{md}" in set(tab.model):
            rows.append((f"{label} ({md.replace('c2s.cls', 'C2S prompt').replace('lp', 'letter')})", f"{sp}.{md}", f"{bs}.{md}"))
    refs = [m for m in ["claude-sonnet-5.5", "Qwen3-32B", "Qwen3-8B.lp"]      # Sonnet: the frontier model run on every source
            if m in set(tab.model)]
    show = {"Qwen3-8B.lp": "Qwen3-8B (letter likelihood)"}
    groups = SOURCES
    srclab = {"lincs_drug": "LINCS", "thp1_drug": "THP-1", "k562_family": "K562 KD", "rpe1_family": "RPE1 KD"}
    metrics = [("acc hidden", "Name hidden, accuracy", st.TEAL, st.TEAL_L),
               ("follows false name", "Follows false name", st.CORAL, st.CORAL_L)]
    n = len(rows) + len(refs)
    fig, axes = plt.subplots(len(groups), 2, figsize=(7.2, 0.3 * n * len(groups) + 1.6), sharey=True)
    chance = {"lincs_drug": 1 / 11, "thp1_drug": 1 / 4, "k562_family": 1 / 8, "rpe1_family": 1 / 8}
    letters = iter("abcdefgh")
    for gi, g in enumerate(groups):
        t = tab[tab.group == g].set_index(["model", "metric"])
        for mi, (k, title, col, col_l) in enumerate(metrics):
            ax = axes[gi, mi]
            ax.grid(axis="x")
            ax.set_axisbelow(True)
            y = n - 1
            for label, ms, mb in rows:
                for m, c, mk, dy in ((mb, col_l, "o", 0.13), (ms, col, "D", -0.13)):
                    if (m, k) in t.index:
                        r = t.loc[(m, k)]
                        ax.errorbar(r.value, y + dy, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt=mk, color=c,
                                    mec=col, ms=6, lw=1.2, capsize=0, zorder=3)
                if (ms, k) in t.index and (mb, k) in t.index:
                    ax.plot([t.loc[(mb, k)].value, t.loc[(ms, k)].value], [y + 0.13, y - 0.13], color=col, lw=0.8, zorder=2)
                y -= 1
            for m in refs:
                if (m, k) in t.index:
                    r = t.loc[(m, k)]
                    ax.errorbar(r.value, y, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="s", color=st.SAND,
                                mec=st.INK2, ms=5, lw=1.0, zorder=3)
                y -= 1
            if rows and refs:
                ax.axhline(len(refs) - 0.5, color=st.INK, lw=1.2)
            if k == "acc hidden":
                ax.axvline(chance[g], color=st.INK2, ls=":", lw=0.9)
            ax.set_xlim(-0.02, 1.02)
            ax.set_yticks(range(n))
            ax.set_yticklabels([show.get(m, m) for m in refs[::-1]] + [lab for lab, _, _ in rows[::-1]])
            st.tidy_rows(ax)
            st.panel(ax, next(letters), f"{title}: {srclab[g]}", fontsize=10)
    h = [Line2D([], [], marker="o", ls="", color=st.SAND, mec=st.INK2, label="base model"),
         Line2D([], [], marker="D", ls="", color=st.INK2, label="biology-specialised"),
         Line2D([], [], marker="s", ls="", color=st.SAND, mec=st.INK2, label="reference (Sonnet, Qwen3-32B: v1 generation)")]
    st.legend_box(fig, h, [x.get_label() for x in h], ncol=3)
    fig.tight_layout()
    st.save(fig, out, name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["items", "fetch", "lp", "gen", "score", "figure", "tables"])
    ap.add_argument("--bench", type=Path, default=Path.home() / "orcd/scratch/6S978/bench/v1_biomodels")
    ap.add_argument("--v1", type=Path, default=Path.home() / "orcd/scratch/6S978/bench/v1")
    ap.add_argument("--model")
    ap.add_argument("--variant", default="", help="comma list of '', sp, c2s (lp); one of them (gen)")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N queries per source (use a separate --bench)")
    ap.add_argument("--check", type=int, default=0, help="verify the cached continuation scores on the first N items")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--ref", type=Path, default=None, help="v1 scored.parquet for the reference rows")
    ap.add_argument("--out", type=Path, default=Path("benchmark/figures"))
    ap.add_argument("--mode", default="best", help="figure scoring: best (C2S prompt for C2S, letters for chat) or one mode")
    a = ap.parse_args(argv)
    if a.cmd == "items":
        make_items(a.bench, a.v1)
    elif a.cmd == "fetch":
        fetch(a.model)
    elif a.cmd == "lp":
        run_lp(a.bench, a.model, a.variant.split(","), a.limit, a.check)
    elif a.cmd == "gen":
        run_gen(a.bench, a.model, a.variant, a.limit, a.max_tokens)
    elif a.cmd == "score":
        score(a.bench, a.ref, a.bench / "results")
    elif a.cmd == "tables":
        print(tables(a.bench))
    elif a.cmd == "figure":
        figure(a.bench, a.out, a.mode)


if __name__ == "__main__":
    main()
