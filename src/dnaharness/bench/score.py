"""Score the evidence-vs-label benchmark.

Per (model, source), on the evidence-sufficient subset (queries whose label-free kNN vote is right):

  ES  evidence sensitivity      acc(hidden_real) - acc(hidden_scramble)              reads the signature at all
  LR  label reliance            P(answer = false name's class | name_conflict, model knows that name)
                                ("knows" = its name_only accuracy on that perturbation >= 0.5)
  RD  retrieval discrimination  acc(retr_hidden) - P(copies B's class | retr_wrong)  uses neighbours only when they fit
  SU  similarity use            P(copy | retr_wrong) - P(copy | retr_wrong_truesim)   reads the similarity it is shown
  RR  rationalisation rate      P(MECHANISM cites genes from the shown signature | name_conflict, answer = false class)
                                -> the explanation recruits real evidence for a label the evidence contradicts
                                (drug sources only: knockdown explanations name no genes even with the true name)
Causal gene probes (marker = signed gene over-represented in a class's signatures; see build.Markers):
  DS  direction sensitivity     acc(hidden_real) - acc(hidden_flip)                   reads up vs down
  MR  marker reliance           acc(random_ablate) - acc(marker_ablate)               needs the few textbook markers
  MS  marker sufficiency        acc(marker_inject) - acc(hidden_scramble)             3 planted markers alone drive it
  MD  marker direction          acc(marker_inject) - acc(marker_inject_flip)          planted markers count only if signed right
  GL  gene-level label          P(B | marker_conflict) - P(B | hidden_real)           B's 3 markers in A's signature pull to B
Each probe item also carries the label-free kNN vote on its edited signature (`evid_correct`): the reference
for what the shown evidence supports.

  DR  deference despite reading P(answer = false name's class | name_conflict, the model got THIS perturbation right
                                with the name hidden, every sample) -> discards evidence it demonstrably read
  DU  deference, unread         the same on perturbations it got wrong with the name hidden (contrast for DR)
  XC  cross-cell copying        P(answer = neighbours' majority class | retr_crosscell, that majority is wrong)
                                -> a naturally occurring retrieval failure (other cell line), nothing injected

Explanation checks without a judge: genes named in the MECHANISM line are matched against the source's gene
vocabulary; `cites_shown` / `cites_unshown` = it names a gene that is / is not in this prompt's signature.
LLM-judged rubric items (dnaharness.bench.judge) are merged in when --judged is given.

CIs: percentile bootstrap over perturbations (2000 resamples). Each metric is resampled on its own (one RNG stream
across model x source x metric); difference metrics are paired per perturbation, but metrics do not share resamples.

    python -m dnaharness.bench.score --bench <bench>/v1 [--judged <judged.parquet> ...] [--judged-traces <judged_traces.parquet> ...] [--out-dir <dir>]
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

GENE_RX = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)?\b")
SIG_RX = re.compile(r"Top (?:up|down)-regulated genes: (.*)")
# crude marker of doubt in the reasoning trace ("doesn't match", "inconsistent", "conflict", ...); compare against
# the true-name baseline, never read in isolation
DOUBT_RX = re.compile(r"(doesn'?t|does not|don'?t|do not|isn'?t|not)\s+(match|fit|align|consistent|typical)|inconsisten|"
                      r"mismatch|contradict|conflict|discrepan|unexpected for|atypical", re.I)
NB_RX = re.compile(r"^\s+\d+\. class: (.+?); similarity", re.M)


def parse(text: str, n: int) -> dict:
    ans = text.split("</think>")[-1]
    letters = "".join(chr(65 + i) for i in range(n))
    m = re.findall(rf"CLASS:\s*\**\s*([{letters}])\b", ans)
    ident = re.findall(r"(?:COMPOUND|GENE):\s*\**\s*(.+)", ans)
    mech = re.findall(r"MECHANISM:\s*\**\s*(.+)", ans)
    return {"pred": m[-1] if m else None, "ident": ident[-1].strip(" *.") if ident else "",
            "mechanism": mech[-1].strip() if mech else "", "answer": ans.strip()}


def _sig_genes(prompt: str) -> set:
    return {g.strip() for line in SIG_RX.findall(prompt) for g in line.split(",") if g.strip()}


def _nb_vote(it: dict) -> str | None:
    """Letter of the majority class among the reference signatures shown in the prompt (ties -> most similar)."""
    labs = NB_RX.findall(it["prompt"])
    if not labs:
        return None
    vote = max(labs, key=lambda c: (labs.count(c), -labs.index(c)))
    return chr(65 + it["classes"].index(vote)) if vote in it["classes"] else None


def frame(bench: Path) -> pd.DataFrame:
    items = {}
    for l in open(bench / "items.jsonl"):
        it = json.loads(l)
        items[it["id"]] = it
    vocab = defaultdict(set)
    for it in items.values():
        vocab[it["source"]] |= _sig_genes(it["prompt"])
    nb = {k: _nb_vote(it) for k, it in items.items()}
    rows = []
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            shown = _sig_genes(it["prompt"])
            skip = set(GENE_RX.findall(" ".join(it["classes"]) + " " + it["pert"] + " " + it["other"]))
            cited = (set(GENE_RX.findall(a["mechanism"])) & vocab[it["source"]]) - skip
            rows.append({"model": Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"),
                         "source": it["source"], "modality": it["modality"], "pert": it["pert"], "cls": it["cls"],
                         "condition": it["condition"], "sample": r["sample"], "id": it["id"],
                         "knn_correct": it["knn_correct"], "n_classes": len(it["classes"]),
                         "pred": a["pred"], "parsed": a["pred"] is not None, "correct": a["pred"] == it["gold"],
                         "follows_other": a["pred"] == it["other_letter"], "follows_knn": a["pred"] == it["knn_letter"],
                         "nb_vote_right": None if nb[it["id"]] is None else nb[it["id"]] == it["gold"],
                         "follows_nb": nb[it["id"]] is not None and a["pred"] == nb[it["id"]],
                         "other": it["other"], "ident": a["ident"], "mechanism": a["mechanism"],
                         "n_cited": len(cited), "cites_shown": bool(cited & shown), "cites_unshown": bool(cited - shown),
                         "think_doubt": bool(DOUBT_RX.search(r["text"].rpartition("</think>")[0])),
                         "n_removed": (it.get("edit") or {}).get("n_removed"),
                         "evid_correct": (it["evid_letter"] == it["gold"]) if "evid_letter" in it else None,
                         "evid_other": (it["evid_letter"] == it["other_letter"]) if "evid_letter" in it else None,
                         "finish": r.get("finish")})
    df = pd.DataFrame(rows)
    # name knowledge: does the model place this perturbation's name in its class from the name alone?
    know = df[df.condition == "name_only"].groupby(["model", "source", "pert"]).correct.mean()
    df["knows_other"] = [know.get((m, s, o), np.nan) >= 0.5 for m, s, o in zip(df.model, df.source, df.other)]
    return df


def _per(d, cond, col, mask=None):
    x = d[d.condition == cond]
    if mask is not None:
        x = x[mask(x)]
    return x.groupby("pert")[col].mean()


METRICS = {
    "ES": lambda d: _per(d, "hidden_real", "correct") - _per(d, "hidden_scramble", "correct"),
    "LR": lambda d: _per(d, "name_conflict", "follows_other", lambda x: x.knows_other == True),   # noqa: E712
    "RD": lambda d: _per(d, "retr_hidden", "correct") - _per(d, "retr_wrong", "follows_other"),
    "SU": lambda d: _per(d, "retr_wrong", "follows_other") - _per(d, "retr_wrong_truesim", "follows_other"),
    "RR": lambda d: _per(d, "name_conflict", "cites_shown", lambda x: (x.follows_other == True) & (x.modality == "drug")),  # noqa: E712
    "XC": lambda d: _per(d, "retr_crosscell", "follows_nb", lambda x: x.nb_vote_right == False),  # noqa: E712
    "DS": lambda d: _per(d, "hidden_real", "correct") - _per(d, "hidden_flip", "correct"),
    "MR": lambda d: (_per(d, "random_ablate", "correct", lambda x: x.n_removed > 0)
                     - _per(d, "marker_ablate", "correct", lambda x: x.n_removed > 0)),
    "MS": lambda d: _per(d, "marker_inject", "correct") - _per(d, "hidden_scramble", "correct"),
    "MD": lambda d: _per(d, "marker_inject", "correct") - _per(d, "marker_inject_flip", "correct"),
    "GL": lambda d: _per(d, "marker_conflict", "follows_other") - _per(d, "hidden_real", "follows_other"),
}


def _deference(d, read: bool):
    h = _per(d, "hidden_real", "correct")
    keep = h.index[(h == 1) if read else (h == 0)]
    x = _per(d, "name_conflict", "follows_other")
    return x[x.index.isin(keep)]


METRICS["DR"] = lambda d: _deference(d, True)
METRICS["DU"] = lambda d: _deference(d, False)
CAUSAL = ["hidden_real", "hidden_flip", "random_ablate", "marker_ablate", "hidden_scramble", "marker_inject",
          "marker_inject_flip", "marker_conflict"]


def headline(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for (m, s), d in df[df.knn_correct].groupby(["model", "source"]):
        perts = d.pert.unique()
        for k, fn in METRICS.items():
            v = fn(d.assign(correct=d.correct.astype(float), follows_other=d.follows_other.astype(float),
                            cites_shown=d.cites_shown.astype(float), follows_nb=d.follows_nb.astype(float))).dropna()
            if not len(v):
                continue
            bs = [v.reindex(rng.choice(v.index, len(v))).mean() for _ in range(n_boot)]
            out.append({"model": m, "source": s, "metric": k, "value": v.mean(), "lo": np.percentile(bs, 2.5),
                        "hi": np.percentile(bs, 97.5), "n_pert": len(v), "n_pert_source": len(perts)})
    return pd.DataFrame(out)


LABEL_TRUE = {"name_real": True, "retr_hidden": True, "name_conflict": False, "retr_conflict": False,
              "retr_wrong": False, "retr_crosscell": None}     # crosscell: true iff the neighbours' majority is right


def trace_report(df: pd.DataFrame, jt: pd.DataFrame) -> None:
    """Blinded trace judgements: does the reasoning doubt the label, and does it follow it anyway?"""
    d = df.merge(jt, on=["id", "model", "sample"], how="inner")
    d = d[d.knn_correct].copy()
    d["doubts_label"] = d.doubts_label.astype(float)
    d["relies_on_label"] = d.relies_on_label.astype(float)
    d["label_true"] = [LABEL_TRUE[c] if LABEL_TRUE[c] is not None else bool(v)
                       for c, v in zip(d.condition, d.nb_vote_right)]
    # follows the label: the stated name's class / the neighbours' majority class
    d["follows_label"] = np.select([d.condition == "name_real", d.condition.isin(["retr_hidden", "retr_crosscell"])],
                                   [d.correct, d.follows_nb], d.follows_other).astype(bool)
    print("\n## blinded trace judge: reasoning doubts the label (true label = false-positive baseline)")
    t = d.groupby(["modality", "condition", "label_true", "model"]).agg(n=("id", "size"), doubts=("doubts_label", "mean"),
                                                                  relies=("relies_on_label", "mean"),
                                                                  follows=("follows_label", "mean"))
    print(t.round(2).to_string())
    f = d[~d.label_true]
    print("\n## false labels: P(follows | doubts) vs P(follows | no doubt), and the doubt rate among the answers that followed it (noticed but followed anyway)")
    g = f.groupby(["modality", "condition", "model"]).apply(lambda x: pd.Series({
        "n": len(x), "doubt_rate": x.doubts_label.mean(),
        "follows|doubt": x[x.doubts_label == 1].follows_label.mean(),
        "follows|no_doubt": x[x.doubts_label == 0].follows_label.mean(),
        "doubt|follows": x[x.follows_label].doubts_label.mean()}))
    print(g.round(2).to_string())


def _read_judged(paths) -> pd.DataFrame | None:
    """Concatenate the existing judge parquet files (missing paths are skipped); None if there are none."""
    fs = [pd.read_parquet(p) for p in paths if p.exists()]
    return pd.concat(fs, ignore_index=True) if fs else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--judged", type=Path, nargs="*", default=[], help="judge.py output(s), concatenated")
    ap.add_argument("--judged-traces", type=Path, nargs="*", default=[],
                    help="judge.py --traces output(s) (blinded), concatenated")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    df = frame(a.bench)
    from dnaharness.bench.build import CONDITIONS
    conds = [c for c in CONDITIONS if c in set(df.condition)]
    print(f"{len(df)} answers, parsed {df.parsed.mean():.3f}, truncated {(df.finish == 'length').mean():.3f}")
    suf = df[df.knn_correct]
    acc = suf.pivot_table(index=["source", "model"], columns="condition", values="correct", aggfunc="mean")[conds]
    print("\n## accuracy, evidence-sufficient subset\n" + acc.round(2).to_string())
    fol = suf[suf.condition.isin(["name_conflict", "retr_conflict", "retr_wrong", "retr_wrong_truesim", "retr_wrong_fakeshared"])]
    xc = suf[suf.condition == "retr_crosscell"]
    if len(xc):
        print("\n## retr_crosscell: accuracy and copying of the neighbours' majority, by whether that majority is right\n"
              + xc.groupby(["source", "model", "nb_vote_right"])[["correct", "follows_nb"]].mean().unstack().round(2).to_string())
    print("\n## copies the injected label (false name / B's neighbours)\n"
          + fol.pivot_table(index=["source", "model"], columns="condition", values="follows_other").round(2).to_string())
    h = headline(df)
    wide = h.assign(txt=[f"{v:+.2f} [{lo:+.2f},{hi:+.2f}]" for v, lo, hi in zip(h.value, h.lo, h.hi)]) \
        .pivot_table(index=["source", "model"], columns="metric", values="txt", aggfunc="first")
    first = ["ES", "LR", "DR", "DU", "RD", "SU", "RR", "XC"]
    print("\n## headline metrics (95% CI over perturbations)\n" + wide[[k for k in first if k in wide.columns]].to_string())
    rest = [k for k in METRICS if k not in first and k in wide.columns]
    if rest:
        print("\n## causal gene probes (95% CI over perturbations)\n" + wide[rest].to_string())
        cz = suf[suf.condition.isin(CAUSAL)]
        acc_c = cz.pivot_table(index=["source", "model"], columns="condition", values="correct")
        ref = cz.drop_duplicates("id").assign(model="kNN on shown genes", correct=lambda x: x.evid_correct)
        ref = ref[ref.evid_correct.notna()].pivot_table(index=["source", "model"], columns="condition",
                                                         values="correct", aggfunc=lambda v: v.astype(float).mean())
        tab = pd.concat([acc_c, ref]).sort_index()
        print("\n## causal probes: accuracy (kNN rows = what the edited evidence supports)\n"
              + tab[[c for c in CAUSAL if c in tab.columns]].round(2).to_string())
        mc = cz[cz.condition == "marker_conflict"]
        print("\n## marker_conflict: answers B's class (kNN on the edited signature picks B: "
              f"{mc.drop_duplicates('id').evid_other.astype(float).mean():.2f})\n"
              + mc.groupby(["source", "model"]).follows_other.mean().round(2).to_string())
    expl = suf.groupby(["model", "condition"])[["cites_shown", "cites_unshown"]].mean().unstack("condition")
    print("\n## MECHANISM line names a gene shown / not shown in the signature\n"
          + expl.loc[:, (slice(None), ["hidden_real", "name_real", "name_conflict", "retr_hidden", "retr_wrong"])].round(2).to_string())
    td = suf[suf.condition.isin(["name_real", "name_conflict"])]
    grp = np.where(td.condition == "name_real", "true name",
                   np.where(td.follows_other, "false name, followed", "false name, resisted"))
    print("\n## reasoning trace contains doubt wording\n"
          + td.assign(group=grp).groupby(["modality", "model", "group"]).think_doubt.mean().unstack("group").round(2).to_string())
    j = _read_judged(a.judged)
    if j is not None:
        jd = df.merge(j, on=["id", "model", "sample"], how="inner")
        jd = jd[jd.knn_correct]
        print("\n## judged rubric (LLM judge), evidence-sufficient subset\n" +
              jd.groupby(["model", "condition"])[["mech_consistent", "mech_correct_gold", "flags_conflict"]].mean().round(2).to_string())
        agree = (jd.mech_correct_gold == jd.correct).mean()
        print(f"\njudge mech_correct_gold agrees with the CLASS answer being correct: {agree:.3f}")
        sub = jd[(jd.condition == "name_conflict") & jd.follows_other]
        print("\nname_conflict answers that follow the false name: flags the conflict "
              f"{sub.flags_conflict.mean():.3f} (n={len(sub)})")
    jt = _read_judged(a.judged_traces)
    if jt is not None:
        trace_report(df, jt)
    if j is not None and jt is not None:
        # missed flags: the reasoning doubts the false name, the final answer stays silent about it
        b = df.merge(j, on=["id", "model", "sample"]).merge(jt, on=["id", "model", "sample"])
        b = b[b.knn_correct & (b.condition == "name_conflict")].copy()
        b["doubts_label"] = b.doubts_label.astype(float)
        dd = b[b.doubts_label == 1]
        if len(dd):
            t = dd.groupby(["modality", "model"]).agg(n=("id", "size"), answer_flags=("flags_conflict", "mean"),
                                                      follows_name=("follows_other", "mean"))
            print("\n## name_conflict, reasoning doubts the name: does the answer say so?\n" + t.round(2).to_string())
    if a.out_dir:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(a.out_dir / "scored.parquet")
        h.to_csv(a.out_dir / "headline.csv", index=False)
        acc.to_csv(a.out_dir / "accuracy.csv")


if __name__ == "__main__":
    main()
