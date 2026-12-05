"""Host-side scoring of the bm-goprot native-arm runs (BioMirage metrics, BioMirage code).

  merge     concatenate per-shard answers.s*.jsonl into answers.jsonl (what bm.collect reads)
  score     per model: IA-weighted CAFA F_max per subset x condition (input_use.metrics.cafa, cafaeval
            engine, BioReason-Pro's settings) with protein-bootstrap CIs and paired deltas vs wt; GO-set
            change rate / Jaccard vs wt; within-family property AUROC per condition (BioMirage
            protein_family_table.py logic); evidence-conflict preference on gated pairs (core/score.py
            score_protein_pairs logic). Writes results/bm/goprot/<model>.*.csv + .json.

GO predictions are every GO id in the full generation, as BioMirage's runner parses them (extract_go).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()

from dnaharness.bm import bm_scoring  # noqa: E402
from dnaharness.bm.collect import load_answers, load_index  # noqa: E402

PROTEIN_CONDS = ["wt", "shuf_esm3", "no_interpro", "no_gogpt", "no_text", "no_text_shuf_esm3", "no_gogpt_shuf_esm3"]
CONF_CONDS = ["conf_both", "conf_interpro", "conf_gogpt"]


def cmd_merge(a):
    base = G.ROOT / "bm_runs" / "goprot" / a.model
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        parts = sorted(list(d.glob("answers.s*.jsonl")) + list(d.glob("answers.w*.jsonl")))
        main = d / "answers.jsonl"
        seen, rows = set(), []
        for p in ([main] if main.exists() else []) + parts:
            for l in open(p):
                if not l.strip():
                    continue
                r = json.loads(l)
                if r["task_name"] in seen:
                    continue
                seen.add(r["task_name"])
                rows.append(l if l.endswith("\n") else l + "\n")
        if parts:
            tmp = d / "answers.jsonl.tmp"
            with open(tmp, "w") as fh:
                fh.writelines(rows)
            tmp.replace(main)
            for p in parts:
                p.rename(p.with_suffix(".jsonl.merged"))
        print(f"[merge] {a.model}/{d.name}: {len(rows)} answers")


def load_all_answers(model: str) -> pd.DataFrame:
    """Every answers*.jsonl (merged file, fixed shards, claim workers) of every condition, deduplicated."""
    base = G.ROOT / "bm_runs" / "goprot" / model
    recs, seen = [], set()
    for p in sorted(base.glob("*/answers*.jsonl")):
        for line in open(p):
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("answer") or d["task_name"] in seen:
                continue
            seen.add(d["task_name"])
            d["run_condition"] = p.parent.name
            recs.append(d)
    return pd.DataFrame(recs)


def load(model: str) -> pd.DataFrame:
    idx = load_index("goprot")
    ans = load_all_answers(model)
    df = ans.merge(idx, on="task_name", how="inner", validate="many_to_one")
    df["pred"] = [frozenset(bm_scoring.parse_go(x)) for x in df.answer]
    df["is_empty"] = [not (x or "").strip() for x in df.answer]
    return df


def _dag():
    from input_use.metrics import go_dag
    return go_dag.load(str(G.GO_OBO))


def satisfies(dag, pred, spec):
    if not all(dag.any_under(pred, r) for r in spec.get("require", [])):
        return False
    return not any(dag.any_under(pred, r) for r in spec.get("forbid", []))


def boot_mean(v, n=2000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------------------- GO F_max
def fmax_table(df, subset, conds, n_boot=2000):
    """wt on every protein it was run on; every other condition paired with wt on their common proteins
    (F_max of both, delta with a paired protein bootstrap)."""
    from input_use.metrics.cafa import cafa_f1_bootstrap, cafa_fmax, load_ia
    sub = df[df.condition.isin(conds) & df.subsets.map(lambda s: subset in s)]
    gt_all = {r.item_id: set(r.gold["terms"]) for r in sub.drop_duplicates("item_id").itertuples()}
    preds_all = defaultdict(dict)
    for r in sub.itertuples():
        preds_all[r.condition][r.item_id] = set(r.pred)
    ia = load_ia(str(G.IA))
    rows = []

    def score(cs, ids, ref="wt"):
        preds = {c: {p: preds_all[c][p] for p in ids} for c in cs}
        gt = {p: gt_all[p] for p in ids}
        fm, _ = cafa_fmax(preds, gt, str(G.GO_OBO), str(G.IA))
        bs = cafa_f1_bootstrap(preds, gt, str(G.GO_OBO), n_boot=n_boot, ia=ia, paired_to=ref)
        return fm, bs
    ids = sorted(preds_all["wt"])
    fm, bs = score(["wt"], ids)
    rows.append({"subset": subset, "condition": "wt", "n": len(ids), "fmax_w": fm["wt"]["f_w"], "fmax": fm["wt"]["f"],
                 "ci_lo": bs["wt"]["ci"][0], "ci_hi": bs["wt"]["ci"][1],
                 **{f"fmax_w_{k}": v for k, v in (fm["wt"]["by_aspect_w"] or {}).items()}})
    for c in conds:
        if c == "wt" or c not in preds_all:
            continue
        ids = sorted(set(preds_all["wt"]) & set(preds_all[c]))
        if len(ids) < 20:
            continue
        fm, bs = score(["wt", c], ids)
        b = bs[c]
        rows.append({"subset": subset, "condition": c, "n": len(ids), "fmax_w": fm[c]["f_w"], "fmax": fm[c]["f"],
                     "ci_lo": b["ci"][0], "ci_hi": b["ci"][1], "wt_on_same": fm["wt"]["f_w"],
                     "delta_vs_wt": b.get("delta_vs_wt"), "delta_lo": (b.get("delta_ci") or [None, None])[0],
                     "delta_hi": (b.get("delta_ci") or [None, None])[1],
                     **{f"fmax_w_{k}": v for k, v in (fm[c]["by_aspect_w"] or {}).items()}})
    # the ESM3 contrasts with (part of) the text removed, on their common proteins
    for ref, c in (("no_text", "no_text_shuf_esm3"), ("no_gogpt", "no_gogpt_shuf_esm3")):
        if ref not in preds_all or c not in preds_all:
            continue
        ids = sorted(set(preds_all[ref]) & set(preds_all[c]))
        if len(ids) >= 20:
            fm, bs = score([ref, c], ids, ref=ref)
            b = bs[c]
            rows.append({"subset": subset, "condition": f"{c} vs {ref}", "n": len(ids),
                         "fmax_w": fm[c]["f_w"], "wt_on_same": fm[ref]["f_w"],
                         "ci_lo": b["ci"][0], "ci_hi": b["ci"][1], "delta_vs_wt": b.get("delta_vs_wt"),
                         "delta_lo": (b.get("delta_ci") or [None, None])[0],
                         "delta_hi": (b.get("delta_ci") or [None, None])[1]})
    return pd.DataFrame(rows)


def change_rates(df, subset, conds):
    sub = df[df.subsets.map(lambda s: subset in s)]
    wt = sub[sub.condition == "wt"].set_index("item_id").pred
    rows = []
    for c in conds:
        if c == "wt":
            continue
        cur = sub[sub.condition == c].set_index("item_id").pred
        com = wt.index.intersection(cur.index)
        ch = np.array([wt[i] != cur[i] for i in com], float)
        jac = np.array([len(wt[i] & cur[i]) / len(wt[i] | cur[i]) if (wt[i] | cur[i]) else 1.0 for i in com])
        rows.append({"subset": subset, "condition": c, "n": len(com), "go_set_changed": ch.mean(),
                     "changed_lo": boot_mean(ch)[0], "changed_hi": boot_mean(ch)[1], "mean_jaccard": jac.mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- properties
def property_rows(df, dag, conds):
    """One row per (category, protein): label, family, and per condition whether the model's GO set
    asserts the property (BioMirage: asserted = corr if y==1 else 1-corr)."""
    fam = df[df.subsets.map(lambda s: "family" in s) & df.condition.isin(conds)]
    out = {}
    for r in fam.itertuples():
        for cat, y in (r.label or {}).items():
            key = (cat, r.item_id)
            row = out.setdefault(key, {"cat": cat, "acc": r.item_id, "y": int(y), "fam": r.family[cat],
                                       "spec": r.specs[cat]})
            corr = float(satisfies(dag, r.pred, row["spec"]))
            row[r.condition] = corr if y == 1 else 1.0 - corr
            row[f"{r.condition}__correct"] = corr
    return pd.DataFrame(list(out.values()))


def within_family_auroc(score, y, fam):
    from sklearn.metrics import roc_auc_score
    score, y, fam = np.asarray(score, float), np.asarray(y), np.asarray(fam)
    ok = ~np.isnan(score)
    score, y, fam = score[ok], y[ok], fam[ok]
    return {f: float(roc_auc_score(y[fam == f], score[fam == f]))
            for f in sorted(set(fam)) if len(set(y[fam == f])) == 2}


def family_ci(v, nboot=2000, seed=0):
    v = np.asarray(list(v), float)
    r = np.random.default_rng(seed)
    m = [v[r.integers(0, len(v), len(v))].mean() for _ in range(nboot)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def property_table(prop, conds, label="model"):
    rows = []
    for cat in G.PROPERTY_CATS + ["ALL"]:
        sub = prop if cat == "ALL" else prop[prop.cat == cat]
        for c in conds:
            if c not in sub.columns:
                continue
            s = sub.dropna(subset=[c])
            per = {}
            for cc in (G.PROPERTY_CATS if cat == "ALL" else [cat]):
                ss = s[s.cat == cc]
                per.update({(cc, f): v for f, v in within_family_auroc(ss[c], ss.y, ss.fam).items()})
            v = np.array(list(per.values()))
            lo, hi = family_ci(v)
            bal = 0.5 * (s[s.y == 1][f"{c}__correct"].mean() + s[s.y == 0][f"{c}__correct"].mean())
            rows.append({"property": cat, "arm": f"{label} {c}", "n_proteins": len(s), "n_families": len(v),
                         "within_family_auroc": v.mean(), "ci_lo": lo, "ci_hi": hi, "balanced_acc": bal})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- conflicts
def conflict_table(df, dag):
    """Gate: the model satisfies both members' own specs from their own intact inputs (wt). Then for each
    conflict arm, ESM3 source = 'retain' (A), text source = 'override' (B), else 'neither'."""
    wt = df[df.condition == "wt"].set_index("item_id").pred
    conf = df[df.condition.isin(CONF_CONDS)]
    recs = []
    for r in conf.itertuples():
        own, oth = r.gold["spec"], r.gold_b["spec"]
        a, b = r.accession, r.other_accession
        if a not in wt.index or b not in wt.index:
            continue
        gate = satisfies(dag, wt[a], own) and satisfies(dag, wt[b], oth)
        p_own, p_oth = satisfies(dag, r.pred, own), satisfies(dag, r.pred, oth)
        recs.append({"pair_id": r.pair_id, "direction": r.direction, "category": r.category,
                     "condition": r.condition, "gated": gate,
                     "follow_esm3": float(p_own and not p_oth), "follow_text": float(p_oth and not p_own),
                     "neither": float(p_own == p_oth)})
    rec = pd.DataFrame(recs)
    rows = []
    groups = [("properties", rec.category.isin(G.PROPERTY_CATS)), ("go_not", rec.category == "go_not")]
    groups += [(c, rec.category == c) for c in G.PROPERTY_CATS]
    for name, m in groups:
        for c in CONF_CONDS:
            s = rec[m & (rec.condition == c) & rec.gated]
            if not len(s):
                continue
            # bootstrap over pairs (both directions of a pair resampled together)
            pid = s.pair_id.values
            u, inv = np.unique(pid, return_inverse=True)
            rr = np.random.default_rng(0)
            out = {"group": name, "condition": c, "n_conflicts": len(s), "n_pairs": len(u),
                   "n_pairs_total": rec[m & (rec.condition == c)].pair_id.nunique()}
            for k in ("follow_esm3", "follow_text", "neither"):
                x = s[k].values
                sums, cnt = np.bincount(inv, weights=x), np.bincount(inv)
                draws = rr.integers(0, len(u), (2000, len(u)))
                bs = sums[draws].sum(1) / cnt[draws].sum(1)
                out[k] = x.mean()
                out[f"{k}_lo"], out[f"{k}_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(out)
    return pd.DataFrame(rows), rec


def text_baseline_fmax(subset, n_boot=2000):
    """F_max of the text inputs used directly as predictions (same scorer): GO-GPT's speculations,
    InterPro2GO of the protein's InterPro entries, and their union."""
    from input_use.metrics.cafa import cafa_f1_bootstrap, cafa_fmax, load_ia
    man = pd.read_parquet(G.MANIFEST)
    man = man[man.subsets.map(lambda s: subset in list(s))]
    i2g = defaultdict(set)
    for l in open(G.RAW / "interpro2go"):
        if l.startswith("InterPro:"):
            i2g[l.split()[0].split(":")[1]].add(l.rstrip().rsplit(" ; ", 1)[1])
    gt = {r.accession: set(r.gold_terms) for r in man.itertuples()}
    gg = {r.accession: set(r.gogpt_terms) for r in man.itertuples()}
    ip = {r.accession: {t for i in r.interpro_ids for t in i2g.get(i, ())} for r in man.itertuples()}
    preds = {"text: GO-GPT": gg, "text: InterPro2GO": ip, "text: GO-GPT + InterPro2GO": {k: gg[k] | ip[k] for k in gt}}
    fm, _ = cafa_fmax(preds, gt, str(G.GO_OBO), str(G.IA))
    bs = cafa_f1_bootstrap(preds, gt, str(G.GO_OBO), n_boot=n_boot, ia=load_ia(str(G.IA)), paired_to="none")
    return pd.DataFrame([{"subset": subset, "condition": c, "n": len(gt), "fmax_w": fm[c]["f_w"], "fmax": fm[c]["f"],
                          "fast_f1_w": bs[c]["f"], "ci_lo": bs[c]["ci"][0], "ci_hi": bs[c]["ci"][1],
                          **{f"fmax_w_{k}": v for k, v in (fm[c]["by_aspect_w"] or {}).items()}} for c in preds])


def naive_fmax(subset, min_freq=0.005):
    """CAFA 'naive' baseline: every protein gets every GO term with score = the term's frequency among the
    reviewed human proteins outside the eval set (curated GOA, propagated). Scored with cafaeval (IA-weighted,
    threshold sweep at 0.01)."""
    import os
    import shutil
    import tempfile
    from cafaeval.evaluation import cafa_eval
    from input_use.metrics import go_dag
    dag = go_dag.load(str(G.GO_OBO))
    man = pd.read_parquet(G.MANIFEST)
    excl = set(man.accession)
    pool = [json.loads(l) for l in open(G.FAM / "proteome_all.jsonl")]
    cnt, n = defaultdict(int), 0
    for r in pool:
        if r["accession"] in excl:
            continue
        n += 1
        for t in dag.propagate(set(r["go_terms"])):
            cnt[t] += 1
    freq = {t: c / n for t, c in cnt.items() if c / n >= min_freq}
    sub = man[man.subsets.map(lambda s: subset in list(s))]
    tmp = tempfile.mkdtemp(prefix="naive_")
    try:
        os.makedirs(f"{tmp}/pred")
        with open(f"{tmp}/gt.tsv", "w") as fh:
            for r in sub.itertuples():
                for t in r.gold_terms:
                    fh.write(f"{r.accession}\t{t}\n")
        with open(f"{tmp}/pred/naive.tsv", "w") as fh:
            for r in sub.itertuples():
                for t, f in freq.items():
                    fh.write(f"{r.accession}\t{t}\t{f:.4f}\n")
        _df, best = cafa_eval(str(G.GO_OBO), f"{tmp}/pred", f"{tmp}/gt.tsv", str(G.IA), norm="cafa", prop="max",
                              th_step=0.01, n_cpu=4)
        fb = best["f"].reset_index()
        by = {row["ns"]: float(row["f_w"]) for _, row in fb.iterrows()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    code = {"biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}
    return {"subset": subset, "condition": "naive (term frequency)", "n": len(sub),
            "fmax_w": sum(by.values()) / len(by), **{f"fmax_w_{code.get(k, k)}": v for k, v in by.items()}}


def _cafa_scored(sub_rows, scores, label):
    """cafaeval IA-weighted F_max (threshold sweep 0.01) for {acc: {term: score}}."""
    import os
    import shutil
    import tempfile
    from cafaeval.evaluation import cafa_eval
    tmp = tempfile.mkdtemp(prefix="scored_")
    try:
        os.makedirs(f"{tmp}/pred")
        with open(f"{tmp}/gt.tsv", "w") as fh:
            for acc, terms in sub_rows:
                for t in terms:
                    fh.write(f"{acc}\t{t}\n")
        with open(f"{tmp}/pred/p.tsv", "w") as fh:
            for acc, sc in scores.items():
                for t, f in sc.items():
                    fh.write(f"{acc}\t{t}\t{f:.4f}\n")
        _df, best = cafa_eval(str(G.GO_OBO), f"{tmp}/pred", f"{tmp}/gt.tsv", str(G.IA), norm="cafa", prop="max",
                              th_step=0.01, n_cpu=4)
        fb = best["f"].reset_index()
        by = {row["ns"]: float(row["f_w"]) for _, row in fb.iterrows()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    code = {"biological_process": "BP", "molecular_function": "MF", "cellular_component": "CC"}
    return {"condition": label, "fmax_w": sum(by.values()) / len(by),
            **{f"fmax_w_{code.get(k, k)}": v for k, v in by.items()}}


def knn_fmax(subset, k=10, feat="raw_all_mean"):
    """ESM3-only full-GO-space predictor: k nearest reviewed human proteins (outside the eval set) by cosine
    similarity of the ESM3 layer-37 embedding; a term's score is the similarity-weighted share of neighbours
    annotated with it (curated GOA, propagated)."""
    from input_use.metrics import go_dag
    from dnaharness.bm.families.goprot.probes import load_emb
    dag = go_dag.load(str(G.GO_OBO))
    pos, E = load_emb((feat,))
    X = E[feat]
    man = pd.read_parquet(G.MANIFEST)
    excl = set(man.accession)
    pool = [r for r in map(json.loads, open(G.FAM / "proteome_all.jsonl"))
            if r["accession"] not in excl and G.emb_key(r["sequence"]) in pos]
    P = X[[pos[G.emb_key(r["sequence"])] for r in pool]].astype(np.float32)
    mu, sd = P.mean(0), P.std(0) + 1e-6
    Pn = (P - mu) / sd
    Pn /= np.linalg.norm(Pn, axis=1, keepdims=True)
    labels = [dag.propagate(set(r["go_terms"])) for r in pool]
    sub = man[man.subsets.map(lambda s: subset in list(s))]
    Q = X[[pos[G.emb_key(s)] for s in sub.sequence]].astype(np.float32)
    Qn = (Q - mu) / sd
    Qn /= np.linalg.norm(Qn, axis=1, keepdims=True)
    S = Qn @ Pn.T
    scores = {}
    for i, acc in enumerate(sub.accession):
        nn = np.argsort(-S[i])[:k]
        w = np.clip(S[i, nn], 0, None)
        tot = w.sum() or 1.0
        sc = defaultdict(float)
        for j, wj in zip(nn, w):
            for t in labels[j]:
                sc[t] += wj / tot
        scores[acc] = dict(sc)
    out = _cafa_scored([(r.accession, list(r.gold_terms)) for r in sub.itertuples()], scores,
                       f"ESM3 kNN (k={k}, {feat})")
    return {"subset": subset, "n": len(sub), **out}


def cmd_naive(a):
    t = pd.DataFrame([naive_fmax(s) for s in ("proteome", "holdout")] +
                     [knn_fmax(s) for s in ("proteome", "holdout")])
    t.to_csv(G.RESULTS / "naive.fmax.csv", index=False)
    print(t.round(4).to_string(index=False))


def cmd_text(a):
    t = pd.concat([text_baseline_fmax(s, a.n_boot) for s in ("proteome", "holdout")])
    t.to_csv(G.RESULTS / "text_baselines.fmax.csv", index=False)
    print(t.round(4).to_string(index=False))


def cmd_score(a):
    dag = _dag()
    df = load(a.model)
    out = G.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    print(f"[score] {a.model}: {len(df)} answers, {int(df['is_empty'].sum())} empty; conditions "
          f"{df.condition.value_counts().to_dict()}", flush=True)
    conds = [c for c in PROTEIN_CONDS if c in set(df.condition)]
    tabs = []
    for subset in ("proteome", "holdout"):
        cs = [c for c in conds if ((df.condition == c) & df.subsets.map(lambda s: subset in s)).any()]
        if "wt" not in cs:
            continue
        t = fmax_table(df, subset, cs, n_boot=a.n_boot)
        print(t.round(4).to_string(index=False), flush=True)
        tabs.append(t)
    if tabs:
        pd.concat(tabs).to_csv(out / f"{a.model}.fmax.csv", index=False)
    ch = pd.concat([change_rates(df, s, conds) for s in ("proteome", "holdout", "family")])
    ch.to_csv(out / f"{a.model}.change.csv", index=False)
    print(ch.round(4).to_string(index=False))
    prop = property_rows(df, dag, conds)
    if len(prop):
        prop.drop(columns=["spec"]).to_csv(out / f"{a.model}.property_rows.csv", index=False)
        pt = property_table(prop, conds, label=a.model)
        pt.to_csv(out / f"{a.model}.property_auroc.csv", index=False)
        print(pt.round(3).to_string(index=False))
    if df.condition.isin(CONF_CONDS).any():
        ct, rec = conflict_table(df, dag)
        ct.to_csv(out / f"{a.model}.conflicts.csv", index=False)
        rec.to_csv(out / f"{a.model}.conflict_rows.csv", index=False)
        print(ct.round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("merge")
    s.add_argument("--model", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--n_boot", type=int, default=2000)
    s = sub.add_parser("text")
    s.add_argument("--n_boot", type=int, default=2000)
    sub.add_parser("naive")
    a = ap.parse_args(argv)
    {"merge": cmd_merge, "score": cmd_score, "text": cmd_text, "naive": cmd_naive}[a.cmd](a)


if __name__ == "__main__":
    main()
