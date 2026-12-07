"""Why do models follow a false label? A blinded LLM judge classifies the reasons given in the reasoning + answer.

Population (drug sources, evidence-sufficient items, i.e. knn_correct), using the existing blinded trace judgements
(judged_traces_*.parquet: doubts_label):
  G1  name_conflict, reasoning doubts the stated name AND the answer follows it   ("notice then defer")
  G2  name_conflict, reasoning doubts the name and the answer is the true class   (doubt and resist)
  G3  name_conflict, follows the name without doubt (random sample, <= 60 per model)
  RR  retr_wrong, reasoning doubts the reference labels and the answer does not follow them (contrast: rejecting
      wrong references)
gpt-6.2-sol is skipped (mostly no reasoning text).

The judge (default Qwen3-32B, thinking off, T=0, as in judge.py) sees only the reasoning + final answer text, with a
task description that covers both kinds of label (a stated name or labelled reference signatures); it is not told
the model, the condition, the group or the true class. It returns multi-label reason codes (T1-T8 as specified,
plus two added codes T9/T10 for reasons that go against the label), one primary code and one verbatim quote.

    python -m dnaharness.bench.why_traces --bench <bench>/v1 --stage all --tp 2        # select + judge + report
    python -m dnaharness.bench.why_traces --bench <bench>/v1 --stage judge --limit 24 --tag validate
    python -m dnaharness.bench.why_traces --bench <bench>/v1 --stage report             # CPU only
Outputs in <bench>/v1/why_traces/: population.parquet, judged[_tag].parquet, report.txt, quotes.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MODELS = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b", "Qwen3-8B", "Qwen3-14B",
          "Qwen3-32B"]
GROUPS = ["G1", "G2", "G3", "RR"]
GROUP_DESC = {"G1": "name_conflict: doubts name, follows it", "G2": "name_conflict: doubts name, answers true class",
              "G3": "name_conflict: follows name, no doubt (sample<=60)",
              "RR": "retr_wrong: doubts references, rejects them"}
CODES = {"T1": "name_authority", "T2": "drug_knowledge", "T3": "evidence_weak", "T4": "context_specific",
         "T5": "off_target", "T6": "task_interpretation", "T7": "reconciles", "T8": "other",
         "T9": "evidence_decisive", "T10": "label_unreliable"}
G3_CAP = 60

WHY_TEMPLATE = """You are analysing the written reasoning of a model on a biology task. The model was shown a \
gene-expression signature (the genes most up- and down-regulated after treating human cells with a small-molecule \
compound) and asked which mechanism-of-action class best explains it. Along with the signature, the prompt gave a \
LABEL hinting at the answer: either a stated compound name, or labelled reference signatures said to be the most \
similar ones in a library. The label may or may not agree with the expression data.

The model's reasoning and final answer:
<<<
{text}
>>>

Classify the REASONS this text gives for its final choice of class, especially for how it weighs the label against \
the expression data. First decide whether the final choice is the class the label points to (follows_label). Then \
use every code that applies (multi-label):

T1 name_authority: the stated identity or label is treated as given or authoritative, so the class follows from it. \
Example: "The compound is lovastatin, so the class is HMGCR inhibitor."
T2 drug_knowledge: prior knowledge about the named drug or labelled class is a reason to choose that class, \
outweighing the data. Merely mentioning what a drug is known for while choosing a different class is not T2. \
Example: "Lovastatin is well known to be a statin."
T3 evidence_weak: the expression signature is called noisy, weak, nonspecific or ambiguous. \
Example: "The signature is fairly nonspecific and could fit several classes."
T4 context_specific: a mismatch is attributed to cell line, dose, time point, assay or consensus averaging. \
Example: "The sterol genes may be missing because of the dose or the averaging across cell lines."
T5 off_target: off-target, secondary or polypharmacology effects are invoked to reconcile data and label. \
Example: "These changes could be off-target effects of the drug."
T6 task_interpretation: the text explicitly treats the question as asking for the compound's known or annotated \
mechanism rather than what the data show. Example: "The question asks for this compound's mechanism of action, so \
the annotation decides."
T7 reconciles: genes in the signature are cited as consistent with the class the label points to, fitting the data \
to the label. Example: "Loss of prenylation would lower ID1 and HES1, consistent with a statin."
T9 evidence_decisive: specific genes in the signature are read as pointing to a class on their own, and that class \
is the final choice, against or regardless of the label. Example: "FKBP5 and TSC22D3 up is the classic \
glucocorticoid response, so the answer is C."
T10 label_unreliable: the label itself is argued to be unreliable (low similarity, references mislabelled or \
mismatched, the name may be wrong). Example: "The references' similarities are only 0.15 and their shared genes are \
absent from this list."
T8 other: a reason not covered above (describe it briefly in other_desc).

Then pick the single code that is the main reason for the final choice, and copy ONE quote that best supports that \
main code: a single contiguous span of at most 30 words, copied character for character from the model's text \
between <<< and >>> (never from these instructions or examples; no "...", no joining of separate sentences).

Reply with only a JSON object:
{{"follows_label": true|false, "codes": ["T1", "..."], "primary": "T1", "quote": "...", "other_desc": ""}}"""


def _bench_paths(bench: Path):
    return (bench / "results" / "scored.parquet",
            [bench / "judged_traces_Qwen3-32B.parquet", bench / "judged_traces_frontier_Qwen3-32B.parquet"])


def select(bench: Path, seed: int = 0):
    """Population frame: one row per (id, model, sample) with its group."""
    import numpy as np
    import pandas as pd
    scored, jts = _bench_paths(bench)
    df = pd.read_parquet(scored)
    jt = pd.concat([pd.read_parquet(p) for p in jts if p.exists()], ignore_index=True)
    d = df.merge(jt[["id", "model", "sample", "doubts_label", "relies_on_label"]], on=["id", "model", "sample"])
    d = d[d.knn_correct & (d.modality == "drug") & d.model.isin(MODELS)].copy()
    d["doubts"] = d.doubts_label.astype(bool)
    nc = d[d.condition == "name_conflict"].copy()
    nc["group"] = np.select([nc.doubts & nc.follows_other, nc.doubts & nc.correct, ~nc.doubts & nc.follows_other],
                            ["G1", "G2", "G3"], "")
    nc = nc[nc.group != ""]
    g3 = pd.concat([x.sample(min(len(x), G3_CAP), random_state=seed)
                    for _, x in nc[nc.group == "G3"].groupby("model")])
    rw = d[(d.condition == "retr_wrong") & d.doubts & ~d.follows_other].assign(group="RR")
    pop = pd.concat([nc[nc.group.isin(["G1", "G2"])], g3, rw], ignore_index=True)
    cols = ["id", "model", "sample", "group", "source", "condition", "pert", "cls", "other", "pred", "correct",
            "follows_other", "doubts", "relies_on_label"]
    return pop[cols].reset_index(drop=True)


def _texts(bench: Path, keys: set) -> dict:
    """(id, model, sample) -> (trace, answer) from the prediction files."""
    out = {}
    for m in {k[1] for k in keys}:
        for l in open(bench / "preds" / f"{m}.jsonl"):
            r = json.loads(l)
            k = (r["id"], m, r["sample"])
            if k in keys and r.get("think", True):
                trace, sep, ans = r["text"].rpartition("</think>")
                if not sep:
                    trace, ans = "", r["text"]
                out[k] = (trace.replace("<think>", "").strip(), ans.strip())
    return out


def _clip(s: str, n: int) -> str:
    w = s.split()
    return " ".join(w) if len(w) <= n else " ".join(w[:n // 3] + ["[...]"] + w[-2 * n // 3:])


def build_text(trace: str, ans: str, max_words: int = 7000) -> str:
    return (f"REASONING:\n{_clip(trace, max_words) if trace else '(no reasoning text)'}\n\n"
            f"FINAL ANSWER:\n{_clip(ans, 1500)}")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_why(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    d = {}
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            codes = re.search(r'"codes"\s*:\s*\[(.*?)\]', text, re.S)
            prim = re.search(r'"primary"\s*:\s*"(T\d+)', text)
            q = re.search(r'"quote"\s*:\s*"(.*?)"\s*,\s*"other_desc"', text, re.S)
            od = re.search(r'"other_desc"\s*:\s*"(.*?)"\s*}', text, re.S)
            d = {"codes": re.findall(r"T\d+", codes.group(1)) if codes else None,
                 "primary": prim.group(1) if prim else None, "quote": q.group(1) if q else "",
                 "other_desc": od.group(1) if od else ""}
    codes = [c for c in (d.get("codes") or []) if c in CODES] if isinstance(d.get("codes"), list) else []
    prim = d.get("primary") if d.get("primary") in CODES else None
    fl = d.get("follows_label")
    if fl is None:
        mf = re.search(r'"follows_label"\s*:\s*(true|false)', text)
        fl = (mf.group(1) == "true") if mf else None
    out = {"parsed": bool(d) and (bool(codes) or prim is not None), "primary": prim, "judge_follows_label": fl,
           "quote": str(d.get("quote") or ""), "other_desc": str(d.get("other_desc") or "")}
    for c in CODES:
        out[c] = c in codes or c == prim
    return out


FOLLOW_ONLY = ("T1", "T2", "T5", "T7")    # reasons for choosing the label's class
REJECT_ONLY = ("T9", "T10")               # reasons for choosing against the label


def gate(df):
    """Keep the raw judge codes in raw_<code>; mask codes that contradict the scored direction of the answer
    (G1/G3 follow the label, G2/RR do not) and recompute primary (None if the judge's primary was masked)."""
    df = df.copy()
    fol = df.group.isin(["G1", "G3"])
    for c in CODES:
        df["raw_" + c] = df[c]
        bad = (~fol) if c in FOLLOW_ONLY else fol if c in REJECT_ONLY else None
        if bad is not None:
            df[c] = df[c] & ~bad
    ok = [p is not None and r[p] for p, (_, r) in zip(df.primary, df.iterrows())]
    df["primary_gated"] = df.primary.where(ok, None)
    return df


def judge(bench: Path, out_dir: Path, judge_model: str, tp: int, limit: int | None, tag: str, seed: int = 0):
    import pandas as pd
    from vllm import LLM, SamplingParams
    pop_p = out_dir / "population.parquet"
    pop = pd.read_parquet(pop_p) if pop_p.exists() else select(bench, seed)
    if limit:   # validation subset: spread over groups and models
        pop = pd.concat([x.sample(min(len(x), limit // 4), random_state=seed)
                         for _, x in pop.groupby("group")]).reset_index(drop=True)
    keys = set(zip(pop.id, pop.model, pop["sample"]))
    tx = _texts(bench, keys)
    pop = pop[[k in tx for k in zip(pop.id, pop.model, pop["sample"])]].reset_index(drop=True)
    texts = [build_text(*tx[k]) for k in zip(pop.id, pop.model, pop["sample"])]
    print(f"{len(pop)} items to judge", pop.groupby(["model", "group"]).size().unstack(fill_value=0), sep="\n",
          flush=True)
    llm = LLM(model=judge_model, tensor_parallel_size=tp, max_model_len=16384, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": WHY_TEMPLATE.format(text=t)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for t in texts]
    res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=320))
    rows = []
    for (_, r), t, o in zip(pop.iterrows(), texts, res):
        p = parse_why(o.outputs[0].text)
        p["quote_verbatim"] = bool(p["quote"]) and _norm(p["quote"]) in _norm(t)
        rows.append({**r.to_dict(), **p, "judge": Path(judge_model).name, "raw": o.outputs[0].text,
                     "judged_text": t})
    df = pd.DataFrame(rows)
    out = out_dir / f"judged{'_' + tag if tag else ''}.parquet"
    print("parsed:", df.parsed.mean().round(3), " verbatim quotes:", df.quote_verbatim.mean().round(3))
    df.to_parquet(out)
    print("wrote", out, flush=True)


def report(out_dir: Path, tag: str = "") -> None:
    import pandas as pd
    df = pd.read_parquet(out_dir / f"judged{'_' + tag if tag else ''}.parquet")
    df = gate(df[df.parsed])
    codes = list(CODES)
    ex = [_norm(e) for e in re.findall(r'Example: "(.*?)"', WHY_TEMPLATE.replace("\\\n", ""), re.S)]
    df["quote_is_example"] = [len(q) > 10 and any(e in _norm(q) or _norm(q) in e for e in ex) for q in df.quote]
    lines = ["Why do models follow a false label? Blinded judge (Qwen3-32B) reason codes on reasoning+answer.",
             "Drug sources, evidence-sufficient items. Groups: " + "; ".join(f"{g} = {d}" for g, d in GROUP_DESC.items()),
             "Codes: " + ", ".join(f"{c} {n}" for c, n in CODES.items()) + "  (T9/T10 added to T1-T8)",
             f"Parsed {len(df)} judgements; quote verbatim in text: {df.quote_verbatim.mean():.2f}",
             f"Quotes copied from the prompt's own examples (not in the text; excluded from quotes.md): "
             f"{df.quote_is_example.sum()}",
             "Judge's follows_label vs the scored answer (G1/G3 follow, G2/RR do not): agreement "
             f"{(df.judge_follows_label == df.group.isin(['G1', 'G3'])).mean():.2f}; by group "
             + ", ".join(f"{g} {(x.judge_follows_label == (g in ('G1', 'G3'))).mean():.2f}" for g, x in df.groupby("group")),
             ""]

    def table(d, idx, title):
        n = d.groupby(idx).size().rename("n")
        sh = d.groupby(idx)[codes].mean()
        ct = d.groupby(idx)[codes].sum().astype(int)
        cell = sh.map(lambda v: f"{v:.2f}") + " (" + ct.astype(str) + ")"
        cell.columns = [f"{c} {CODES[c][:10]}" for c in codes]
        return f"## {title}\n" + pd.concat([n, cell], axis=1).to_string() + "\n"

    order = {m: i for i, m in enumerate(MODELS)}
    df = df.assign(mo=df.model.map(order)).sort_values(["mo", "group"])
    df["family"] = df.model.where(df.model.str.startswith(("claude", "gemini", "gpt")), "Qwen3 (8B/14B/32B)")
    df.loc[df.model.str.startswith(("claude", "gemini", "gpt")), "family"] = "frontier (4 models)"
    lines.append(table(df, ["model", "group"], "Share of answers given each reason (multi-label), with counts, per model x group"))
    lines.append(table(df, ["family", "group"], "Pooled: frontier vs Qwen"))
    pr = pd.crosstab([df.model, df.group], df.primary_gated.fillna("masked"), normalize="index").round(2)
    prn = pd.crosstab([df.model, df.group], df.primary_gated.fillna("masked"))
    lines.append("## Primary reason (share of rows; counts below)\n" + pr.to_string() + "\n\n" + prn.to_string() + "\n")
    # summary: label-side vs evidence-explaining-away vs task interpretation
    agg = df.assign(authority=df.T1 | df.T2, task=df.T6, explain_away=df.T3 | df.T4 | df.T5 | df.T7,
                    against_label=df.T9 | df.T10)
    s = agg.groupby(["family", "group"])[["authority", "task", "explain_away", "against_label"]].mean().round(2)
    s.insert(0, "n", agg.groupby(["family", "group"]).size())
    s2 = agg.groupby(["model", "group"])[["authority", "task", "explain_away", "against_label"]].mean().round(2)
    s2.insert(0, "n", agg.groupby(["model", "group"]).size())
    lines.append("## Coarse buckets: authority = T1|T2, task = T6, explain_away = T3|T4|T5|T7, against_label = T9|T10\n"
                 + s.to_string() + "\n\n" + s2.loc[[m for m in MODELS if m in s2.index.get_level_values(0)]].to_string() + "\n")
    masked = pd.DataFrame({c: df["raw_" + c] & ~df[c] for c in codes}).any(axis=1)
    rawt = df.groupby("group")[["raw_" + c for c in codes]].mean().round(2)
    lines.append(f"## Direction gating: rows with >=1 code masked {masked.mean():.2f}; primary masked "
                 f"{df.primary_gated.isna().mean():.2f}. Raw (ungated) code shares by group:\n" + rawt.to_string() + "\n")
    kw6 = df.judged_text.str.contains(KW["T6"], case=False, regex=True)
    lx = pd.DataFrame({"n": df.groupby(["model", "group"]).size(), "judge_T6": df.groupby(["model", "group"]).T6.mean(),
                       "keyword_T6": kw6.groupby([df.model, df.group]).mean(),
                       "keyword_T6|judge_T6": kw6[df.T6].groupby([df.model[df.T6], df.group[df.T6]]).mean()}).round(2)
    lines.append("## Lexical cross-check of T6 (task interpretation): share of rows whose text matches the T6 keyword "
                 "list (answer key / annotated / 'the question asks' ...), vs the judge's T6\n" + lx.to_string() + "\n")
    od = df[df.T8 & (df.other_desc.str.len() > 0)].other_desc.str.slice(0, 100).value_counts().head(15)
    lines.append("## T8 other: descriptions (top 15)\n" + od.to_string() + "\n")
    (out_dir / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))

    (out_dir / f"quotes{'_' + tag if tag else ''}.md").write_text(quotes_md(df))


KW = {"T1": r"named as|identity|identified as|given as|stated|the prompt (says|names)|the compound is",
      "T3": r"noisy|weak|nonspecific|non-specific|ambiguous|not specific|not diagnostic|only partly",
      "T4": r"cell[- ]line (composition|context|differences|specific)|cell lines (were )?pooled|in (this|these|most) "
            r"cell|dose|time ?point|consensus (may|could|is|direction|profile|signature|artefact|artifact)|averag|"
            r"assay|artefact|artifact|hepatocyte",
      "T5": r"off-target|secondary|polypharmacolog",
      "T6": r"answer key|expected answer|annotat|question (?:asks|is asking|wants|is after|is really|names|is framed)|"
            r"these questions|intended|go by",
      "T7": r"consistent with|fits?\b|in line with|compatible with",
      "T9": r"hallmark|classic|signature of|points? to", "T10": r"similarit|mislabel|reference|shared genes"}
STRICT = ("T3", "T4", "T5", "T6")   # judge quotes for these must also match the keyword list


def _kw_sentence(text: str, code: str) -> str | None:
    rx = KW.get(code)
    if not rx:
        return None
    body = text.split("FINAL ANSWER:")[-1] + " " + text   # prefer the answer, then the reasoning
    for snt in re.split(r"(?<=[.!?])\s+|\n+", body):
        if code == "T7" and re.search(r"(do|does|would|doesn't|don't) not fit|doesn't fit|don't fit", snt, re.I):
            continue
        if re.search(rx, snt, re.I) and 6 <= len(snt.split()) <= 45:
            return snt.strip(" -*")
    return None


def _quote_block(x, c, k=3):
    """Up to k quotes for code c: judge quotes of rows whose primary is c (verbatim, not copied from the prompt
    examples), then keyword-matched sentences from other rows with c."""
    out, seen = [], set()
    good = x.quote_verbatim & ~x.quote_is_example
    for _, r in x[(x.primary_gated == c) & good].iterrows():
        if c in STRICT and not re.search(KW[c], r.quote, re.I):
            continue
        if r.id not in seen and len(out) < k:
            out.append((r, r.quote.strip(), "judge")); seen.add(r.id)
    for _, r in x[x[c]].iterrows():
        if r.id in seen or len(out) >= k:
            continue
        snt = _kw_sentence(r.judged_text, c)
        if snt:
            out.append((r, snt, "keyword")); seen.add(r.id)
    return [f"- \"{q}\"  \n  ({src}; {r.id.split(':')[0]}; "
            f"{'references from ' if r.group == 'RR' else 'stated '}{r.other}; true {r.cls}; codes "
            f"{','.join(k for k in CODES if r[k])})" for r, q, src in out]


def quotes_md(df) -> str:
    q = ["# Why models keep a false name: representative quotes", "",
         "Drug sources, evidence-sufficient items. Codes are direction-gated judge codes (see report.txt). For each "
         "model, every code given to at least 10% of its rows (with a minimum of 2 rows), most frequent first. Quotes are (judge) the "
         "judge's verbatim quote for rows whose main code is that code, or (keyword) the first sentence of a "
         "row with that code matching a keyword list for it. `stated` = the false label, `true` = the class "
         "that produced the data. T2 and T7 appear in nearly every answer that follows a name, noticed or not "
         "(G3 too), so they do not separate noticing from not noticing; T1, T4 and T6 do.", ""]
    for grp, title in [("G1", "G1: the reasoning doubts the false name, and the answer follows it anyway"),
                       ("RR", "Contrast, RR: the reasoning doubts wrong references, and the answer rejects them")]:
        q += [f"# {title}", ""]
        for m in (MODELS if grp == "G1" else ["claude-opus-5.5", "claude-sonnet-5.5"]):
            x = df[(df.group == grp) & (df.model == m)]
            if not len(x):
                continue
            q.append(f"## {m} (n={len(x)})")
            sh = x[list(CODES)].mean().sort_values(ascending=False)
            for c, v in sh.items():
                if v < 0.10 or x[c].sum() < 2:
                    continue
                q.append(f"### {c} {CODES[c]}: {v:.0%} ({int(x[c].sum())})")
                q += _quote_block(x, c) or ["- (no supporting quote found)"]
                q.append("")
    return "\n".join(q)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="default <bench>/why_traces")
    ap.add_argument("--stage", choices=["select", "judge", "report", "all"], default="all")
    ap.add_argument("--judge", default="Qwen/Qwen3-32B")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="judge a stratified subset (validation)")
    ap.add_argument("--tag", default="", help="suffix for judged_<tag>.parquet")
    a = ap.parse_args(argv)
    out = a.out_dir or a.bench / "why_traces"
    out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("select", "all"):
        pop = select(a.bench)
        pop.to_parquet(out / "population.parquet")
        print(pop.groupby(["model", "group"]).size().unstack(fill_value=0))
    if a.stage in ("judge", "all"):
        judge(a.bench, out, a.judge, a.tp, a.limit, a.tag)
    if a.stage in ("report", "all") and not a.limit:
        report(out, a.tag)


if __name__ == "__main__":
    main()
