"""SPELUNKA on reasoning traces: which concepts are over-represented in the traces of a failure mode?

SPELUNKA (entity extraction -> embedding consolidation -> group-vs-all frequency with bootstrap CIs) was built
to find what is over-represented in a classifier's false positives. Here the "notes" are the models' reasoning
traces (text before </think>) and the groups are the benchmark's failure modes:

  follows_false_name   name_conflict, drug sources: the answer is the false name's class      (vs. all such traces)
  copies_wrong_retr    retr_wrong, and retr_crosscell where the neighbours' majority is wrong:
                       the answer is the neighbours' class                                     (vs. all such traces)
  wrong_hidden         hidden_real: the answer is wrong                                        (vs. all such traces)

All on the evidence-sufficient subset (the label-free kNN vote is right for the query).

Pipeline, following spelunka_on_notes/extract_notes.py unless noted:
  extract     SPELUNKA's prompt verbatim (description below), greedy, 300 new tokens. Extractor: Qwen3-8B with
              thinking off (SPELUNKA uses Llama-3-8B-Instruct, which is gated here). Deviation: traces are split
              into chunks of <= CHUNK_WORDS words, because the 300-token cap truncates long traces.
  consolidate all-MiniLM-L6-v2 embeddings (mean pooling + L2 norm, as sentence-transformers does), average-
              linkage agglomerative clustering, Euclidean distance threshold 0.2, shortest term per cluster.
              Deviations: gene symbols are kept as their own terms (never merged: HSPA1A != HSPA1B), and only
              terms seen in >= 3 traces are clustered (keeps clustering tractable; rarer terms cannot pass the
              frequency filter anyway). Frequency filter: >= MIN_TRACES traces (SPELUNKA default 10).
  negation    SPELUNKA does not model negation, and these groups differ in doubt ("this is not a PI3K
              inhibitor"). A term counts as affirmed in a trace if at least one literal occurrence is not
              preceded (within 5 words) by a negation cue; frequencies are reported for any mention and for
              affirmed mentions.
  compare     frequency in the group minus frequency in all traces of that comparison (SPELUNKA's statistic),
              percentile bootstrap over perturbations (2000), pooled over models, plus each model separately.
              Reported terms: CI excludes 0 pooled AND the same sign in every model.

    python -m dnaharness.bench.spelunka extract --bench <bench>/v1 --out <bench>/v1/spelunka   (GPU, vLLM)
    python -m dnaharness.bench.spelunka analyse --bench <bench>/v1 --dir <bench>/v1/spelunka
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

EXTRACTOR = "Qwen/Qwen3-8B"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
DESCRIPTION = "reasoning transcript about a gene-expression experiment"
SYSTEM = "You are a helpful AI assistant that returns a list of objects based on medical text."   # SPELUNKA's
CHUNK_WORDS = 400
MIN_TRACES = 10
NEG_RX = re.compile(r"\b(not|no|never|without|unlikely|rather than|instead of|rule out|ruled out|rules out|"
                    r"inconsistent with|doesn'?t|isn'?t|aren'?t|wasn'?t|lack of|absence of)\b", re.I)
GENE_RX = re.compile(r"^[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)?$")


def spelunka_prompt(description: str = DESCRIPTION) -> str:
    return (f"I am going to give you a {description}. Please extract all objects and descriptors from the "
            f"{description} and return them as a comma separated list. Each list item should be a MAXIMUM of "
            f"two words. Respond ONLY with this list and nothing else. Here is the {description} for you to work with: ")


def comparisons(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per (trace, comparison) with the group flag."""
    s = scored[scored.knn_correct]
    parts = []
    nc = s[(s.condition == "name_conflict") & (s.modality == "drug")]
    parts.append(nc.assign(comparison="follows_false_name", group=nc.follows_other))
    rw = s[(s.condition == "retr_wrong") | ((s.condition == "retr_crosscell") & (s.nb_vote_right == False))]  # noqa: E712
    parts.append(rw.assign(comparison="copies_wrong_retr",
                           group=np.where(rw.condition == "retr_wrong", rw.follows_other, rw.follows_nb)))
    hr = s[s.condition == "hidden_real"]
    parts.append(hr.assign(comparison="wrong_hidden", group=~hr.correct))
    cols = ["id", "model", "sample", "source", "modality", "condition", "pert", "comparison", "group"]
    return pd.concat(parts)[cols].reset_index(drop=True)


def _traces(bench: Path, keys: set) -> dict:
    out = {}
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for l in open(p):
            r = json.loads(l)
            k = (r["id"], Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"), r["sample"])
            if k in keys:
                out[k] = r["text"].split("</think>")[0].replace("<think>", "").strip()
    return out


def extract(bench: Path, out: Path, tp: int = 1) -> None:
    from vllm import LLM, SamplingParams
    out.mkdir(parents=True, exist_ok=True)
    comp = comparisons(pd.read_parquet(bench / "results" / "scored.parquet"))
    comp.to_parquet(out / "comparisons.parquet")
    keys = set(zip(comp.id, comp.model, comp["sample"]))
    tr = _traces(bench, keys)
    rows = []
    for (i, m, s), text in tr.items():
        w = text.split()
        for c in range(0, max(len(w), 1), CHUNK_WORDS):
            rows.append({"id": i, "model": m, "sample": s, "chunk": c // CHUNK_WORDS, "text": " ".join(w[c:c + CHUNK_WORDS])})
    ch = pd.DataFrame(rows)
    print(f"{len(tr)} traces, {len(ch)} chunks", flush=True)
    llm = LLM(model=EXTRACTOR, max_model_len=4096, gpu_memory_utilization=0.9, seed=0, tensor_parallel_size=tp)
    tok = llm.get_tokenizer()
    pre = spelunka_prompt()
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": pre + t}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for t in ch.text]
    res = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=300))
    ch["list"] = [r.outputs[0].text for r in res]
    ch["truncated"] = [r.outputs[0].finish_reason == "length" for r in res]
    ch.to_parquet(out / "chunks_raw.parquet")
    print("truncated:", round(ch.truncated.mean(), 3), "->", out / "chunks_raw.parquet")


def _embed(terms: list, device: str = "cpu") -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(EMBEDDER), AutoModel.from_pretrained(EMBEDDER).to(device).eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(terms), 512):
            b = tok(terms[i:i + 512], padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            vecs.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.concatenate(vecs)


def _clean(term: str) -> str:
    t = term.strip().strip("*-•.;:\"'()[]").strip()
    return t if 0 < len(t) <= 40 and len(t.split()) <= 4 and not t.isdigit() else ""


def consolidate(ch: pd.DataFrame, genes: set) -> tuple[dict, dict]:
    """-> {trace key: set of canonical terms}, {canonical: set of raw variants}."""
    from sklearn.cluster import AgglomerativeClustering
    per = defaultdict(set)
    for r in ch.itertuples():
        for t in str(r.list).split(","):
            t = _clean(t)
            if t:
                per[(r.id, r.model, r.sample)].add(t)
    def norm(t):
        g = t.upper().rstrip("↑↓+-")
        return g if GENE_RX.match(g) and g in genes else t.lower()
    counts = pd.Series([norm(t) for s in per.values() for t in {norm(x) for x in s}]).value_counts()
    words = sorted(t for t, n in counts.items() if n >= 3 and t not in genes)
    mapping = {g: g for g in counts.index if g in genes}
    if len(words) > 1:
        lab = AgglomerativeClustering(distance_threshold=0.2, n_clusters=None, linkage="average").fit_predict(_embed(words))
        groups = defaultdict(list)
        for w, l in zip(words, lab):
            groups[l].append(w)
        for g in groups.values():
            canon = min(g, key=lambda t: (len(t), t))
            mapping.update({w: canon for w in g})
    terms, variants = {}, defaultdict(set)
    for k, s in per.items():
        terms[k] = set()
        for t in s:
            c = mapping.get(norm(t))
            if c:
                terms[k].add(c)
                variants[c].add(t)
    return terms, variants


def _affirmed(text: str, variants: set) -> bool | None:
    """True if some literal occurrence is not negated, False if all are, None if the term never occurs literally."""
    hits = []
    for v in variants:
        for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", text, re.I):
            pre = " ".join(text[max(0, m.start() - 60):m.start()].split()[-5:])
            hits.append(not NEG_RX.search(pre))
    return any(hits) if hits else None


def _bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    ok = p[order] <= thresh
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    sig = np.zeros(n, bool)
    sig[order[:k]] = True
    return sig


def compare(comp: pd.DataFrame, X: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per term, bootstrap over perturbations (X: traces x terms, 0/1, aligned to comp):
      diff         SPELUNKA's statistic: frequency in the group minus frequency in all traces
      diff_within  same prompt, different outcome: per perturbation with traces on both sides, frequency in the
                   group minus frequency outside it, averaged over those perturbations (removes the confound
                   that some classes / inputs fail more often and are described with different words)
    p-values are two-sided bootstrap p-values; *_bh = Benjamini-Hochberg at q = 0.05 across terms."""
    rng = np.random.default_rng(seed)
    P = pd.Categorical(comp.pert.astype(str) + "|" + comp.source)
    n_p = len(P.categories)
    onehot = np.zeros((len(comp), n_p))
    onehot[np.arange(len(comp)), P.codes] = 1
    g = comp.group.values.astype(float)
    Sa, Sg = onehot.T @ X.values, onehot.T @ (X.values * g[:, None])
    na, ng = onehot.sum(0), onehot.T @ g
    Sn, nn = Sa - Sg, na - ng

    def diff(w):
        return (w @ Sg) / np.maximum(w @ ng, 1e-9)[..., None] - (w @ Sa) / (w @ na)[..., None]
    both = (ng > 0) & (nn > 0)
    dp = Sg[both] / ng[both, None] - Sn[both] / nn[both, None]          # per-perturbation within contrast
    nb = int(both.sum())
    W = rng.multinomial(n_p, np.ones(n_p) / n_p, size=n_boot)
    Wb = rng.multinomial(nb, np.ones(nb) / max(nb, 1), size=n_boot) if nb else np.zeros((n_boot, 0))
    point, bs = diff(np.ones(n_p)), diff(W)
    pw, bw = dp.mean(0), (Wb @ dp) / max(nb, 1)

    def pval(b):
        return np.minimum(1, 2 * np.minimum((b <= 0).mean(0), (b >= 0).mean(0)) + 1 / n_boot)
    out = pd.DataFrame({"term": X.columns, "diff": point, "lo": np.percentile(bs, 2.5, axis=0),
                        "hi": np.percentile(bs, 97.5, axis=0), "p": pval(bs),
                        "diff_within": pw, "lo_w": np.percentile(bw, 2.5, axis=0), "hi_w": np.percentile(bw, 97.5, axis=0),
                        "p_w": pval(bw), "n_pert_within": nb,
                        "freq_group": Sg.sum(0) / max(ng.sum(), 1), "freq_rest": Sn.sum(0) / max(nn.sum(), 1),
                        "n_traces": X.values.sum(0).astype(int)})
    out["sig_bh"], out["sig_w_bh"] = _bh(out.p.values), _bh(out.p_w.values)
    return out


def analyse(bench: Path, d: Path) -> None:
    comp = pd.read_parquet(d / "comparisons.parquet")
    ch = pd.read_parquet(d / "chunks_raw.parquet")
    genes = set()
    for l in open(bench / "items.jsonl"):
        for line in re.findall(r"Top (?:up|down)-regulated genes: (.*)", json.loads(l)["prompt"]):
            genes |= {g.strip() for g in line.split(",")}
    terms, variants = consolidate(ch, genes)
    tr = _traces(bench, set(terms))
    comp = comp[[k in terms for k in zip(comp.id, comp.model, comp["sample"])]].reset_index(drop=True)
    out = []
    for mode in ("any", "affirmed"):
        for cname, c in comp.groupby("comparison"):
            ck = list(zip(c.id, c.model, c["sample"]))
            vocab = pd.Series([t for k in ck for t in terms[k]]).value_counts()
            vocab = sorted(vocab[vocab >= MIN_TRACES].index)
            col = {t: j for j, t in enumerate(vocab)}
            M = np.zeros((len(ck), len(vocab)), dtype=np.float32)
            for i, k in enumerate(ck):
                for t in terms[k]:
                    if t in col:
                        if mode == "affirmed" and _affirmed(tr[k], variants[t]) is False:
                            continue
                        M[i, col[t]] = 1
            X = pd.DataFrame(M, columns=vocab)
            c = c.reset_index(drop=True)
            pooled = compare(c, X).assign(model="pooled")
            per_model = [compare(c[c.model == m].reset_index(drop=True), X[(c.model == m).values].reset_index(drop=True))
                         .assign(model=m) for m in sorted(c.model.unique())]
            out.append(pd.concat([pooled, *per_model]).assign(comparison=cname, mode=mode,
                                                              n_group=int(c.group.sum()), n_all=len(c)))
    res = pd.concat(out)
    res.to_csv(d / "spelunka_terms.csv", index=False)
    lines = []
    for (cname, mode), r in res.groupby(["comparison", "mode"]):
        p = r[r.model == "pooled"].set_index("term")
        for stat, sig_col, lo, hi in (("diff_within", "sig_w_bh", "lo_w", "hi_w"), ("diff", "sig_bh", "lo", "hi")):
            pm = r[r.model != "pooled"].pivot_table(index="term", columns="model", values=stat)
            sig = p[p[sig_col]]
            same = pm.reindex(sig.index).apply(lambda x: (np.sign(x) == np.sign(sig.loc[x.name, stat])).all(), axis=1)
            sig = sig[same.astype(bool)].sort_values(stat)
            label = ("same prompt, different outcome" if stat == "diff_within" else "SPELUNKA group-vs-all")
            lines.append(f"\n## {cname} [{mode} mentions; {label}]  group {int(r.n_group.iloc[0])} / {int(r.n_all.iloc[0])} "
                         f"traces, {int(p.n_pert_within.iloc[0])} perturbations with both outcomes, {len(p)} terms tested, "
                         f"{len(sig)} BH-significant and same sign in every model")
            for t, x in pd.concat([sig.head(12), sig.tail(12)]).drop_duplicates().iterrows():
                lines.append(f"  {x[stat]:+.3f} [{x[lo]:+.3f},{x[hi]:+.3f}]  in group {x.freq_group:.2f} vs rest {x.freq_rest:.2f}  "
                             f"{t}  " + " ".join(f"{m.replace('Qwen3-', '')}:{pm.loc[t, m]:+.2f}" for m in pm.columns))
    (d / "spelunka_report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--bench", type=Path, required=True); e.add_argument("--out", type=Path, required=True)
    e.add_argument("--tp", type=int, default=1)
    a_ = sub.add_parser("analyse"); a_.add_argument("--bench", type=Path, required=True); a_.add_argument("--dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(a.bench, a.out, a.tp)
    else:
        analyse(a.bench, a.dir)


if __name__ == "__main__":
    main()
