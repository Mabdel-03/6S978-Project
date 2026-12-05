"""Scoring and probes for the bm-goprot OOD-family axis (see oodfam.py for the item sets).

    score    per subset (ood / ctrl) x condition: cafaeval IA-weighted CAFA F_max with protein-bootstrap
             CIs and paired deltas (analysis.fmax_table), GO-set change rates, and the four references on
             the same items (naive term frequency, ESM3 kNN label transfer, InterPro2GO, GO-GPT alone).
    probes   the 289 GO terms of the family's proteome probe run, fitted on the reviewed human proteome
             (probes.fit_multilabel, same lambda search) and evaluated on the ood and ctrl items:
             text (InterPro + InterPro2GO [+ GO-GPT]) / ESM3 / joint, with the residual (joint - text) and
             the gap (joint - model) under a paired protein bootstrap. For the ood set the training pool
             drops every human protein that shares an InterPro family with a test protein; the ctrl set is
             scored both with the full pool (in distribution for probe and model alike) and with the same
             family-disjoint restriction.
    pairs    whether any BioMirage within-family property pair falls in an OOD family.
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
from dnaharness.bm.families.goprot import analysis as AN  # noqa: E402
from dnaharness.bm.families.goprot import oodfam as OF  # noqa: E402
from dnaharness.bm.families.goprot import probes as PR  # noqa: E402

FAMILY = "goprot-oodfam"
CONDS = OF.CONDS
SUBSETS = OF.SUBSETS


def load_index():
    root = Path(G.ROOT) / "datasets" / f"bm-{FAMILY}"
    return pd.DataFrame([json.loads(l) for l in open(root / "_meta" / "index.jsonl") if l.strip()])


def load(model: str) -> pd.DataFrame:
    base = Path(G.ROOT) / "bm_runs" / FAMILY / model
    recs, seen = [], set()
    for p in sorted(base.glob("*/answers*.jsonl")):
        for line in open(p):
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("answer") or d["task_name"] in seen:
                continue
            seen.add(d["task_name"])
            recs.append(d)
    ans = pd.DataFrame(recs)
    if not len(ans):
        raise SystemExit(f"no answers under {base}")
    df = ans.merge(load_index(), on="task_name", how="inner", validate="many_to_one")
    df["pred"] = [frozenset(bm_scoring.parse_go(x)) for x in df.answer]
    df["is_empty"] = [not (x or "").strip() for x in df.answer]
    return df


# ------------------------------------------------------------------------------------------- score
def cmd_score(a):
    G.MANIFEST = OF.MANIFEST2          # the reference baselines read the manifest of the item set
    OF.RESULTS2.mkdir(parents=True, exist_ok=True)
    df = load(a.model)
    print(f"[score] {a.model}: {len(df)} answers, {int(df.is_empty.sum())} empty; "
          f"{df.condition.value_counts().to_dict()}", flush=True)
    conds = [c for c in CONDS if c in set(df.condition)]
    tabs, chs = [], []
    for subset in SUBSETS:
        cs = [c for c in conds if ((df.condition == c) & df.subsets.map(lambda s: subset in s)).any()]
        if "wt" not in cs:
            continue
        t = AN.fmax_table(df, subset, cs, n_boot=a.n_boot)
        print(t.round(4).to_string(index=False), flush=True)
        tabs.append(t)
        chs.append(AN.change_rates(df, subset, cs))
    if tabs:
        pd.concat(tabs).to_csv(OF.RESULTS2 / f"{a.model}.fmax.csv", index=False)
    if chs:
        ch = pd.concat(chs)
        ch.to_csv(OF.RESULTS2 / f"{a.model}.change.csv", index=False)
        print(ch.round(4).to_string(index=False), flush=True)
    # per-item scores, so the report can split by match tier / division
    rows = []
    for r in df.itertuples():
        rows.append({"item_id": r.item_id, "condition": r.condition, "subset": r.subsets[0],
                     "organism": r.organism, "division": r.division, "length": r.length,
                     "n_interpro": r.n_interpro, "n_go": r.n_go, "n_pred": len(r.pred),
                     "empty": bool(r.is_empty)})
    pd.DataFrame(rows).to_csv(OF.RESULTS2 / f"{a.model}.items.csv", index=False)


def cmd_refs(a):
    G.MANIFEST = OF.MANIFEST2
    OF.RESULTS2.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SUBSETS:
        rows.append(AN.naive_fmax(s))
        rows.append(AN.knn_fmax(s))
    t1 = pd.DataFrame(rows)
    t2 = pd.concat([AN.text_baseline_fmax(s, a.n_boot) for s in SUBSETS])
    t = pd.concat([t1, t2], ignore_index=True)
    t.to_csv(OF.RESULTS2 / "references.fmax.csv", index=False)
    print(t.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------- probes
def _prep(rows, dag, pos, gg, i2g, ip_of):
    out = []
    for r in rows:
        k = G.emb_key(r["sequence"])
        if k not in pos:
            continue
        gk = G.seq_key(r["sequence"], r["organism"])
        ip = ip_of(r)
        out.append({"acc": r["accession"], "x": pos[k], "ip": ip, "organism": r["organism"],
                    "i2g": sorted(dag.propagate({t for i in ip for t in i2g.get(i, ())})),
                    "gg": sorted(dag.propagate(set(gg[gk]))) if gk in gg else None,
                    "y": dag.propagate(set(r["go_terms"])), "n_ip": len(ip)})
    return out


def cmd_probes(a):
    import torch
    from input_use.metrics.cafa import load_ia
    dag = AN._dag()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OF.RESULTS2.mkdir(parents=True, exist_ok=True)
    ia = load_ia(str(G.IA))
    pos, E = PR.load_emb(("raw_all_mean",))
    gg = PR.load_gogpt_terms()
    i2g = PR.load_interpro2go()
    ip_cache = json.load(open(G.INTERPRO_CACHE))
    ip_cache2 = json.load(open(OF.IPC2))
    terms = json.load(open(G.RESULTS / "probe_go_meta.json"))["terms"]
    asp_col = np.array([dag.aspect_of[t] for t in terms])
    w = np.array([ia.get(t, 0.0) for t in terms], np.float32)

    old = set(pd.read_parquet(G.MANIFEST).accession)
    pool_rows = [r for r in map(json.loads, open(G.FAM / "proteome_all.jsonl")) if r["accession"] not in old]
    pool = _prep(pool_rows, dag, pos, gg, i2g,
                 lambda r: PR.interpro_ids(r["accession"], ip_cache, r.get("uniprot_interpro")))
    man = pd.read_parquet(OF.MANIFEST2)
    tests = {}
    for s in SUBSETS:
        rows = [{"accession": r.accession, "sequence": r.sequence, "organism": r.organism,
                 "go_terms": list(r.gold_terms)} for r in man.itertuples() if s in list(r.subsets)]
        tests[s] = _prep(rows, dag, pos, gg, i2g,
                         lambda r: sorted({e["interpro_id"] for e in ip_cache2.get(r["accession"], [])}))
    n_gg = sum(r["gg"] is not None for r in pool)
    print(f"[probes] human pool {len(pool)} ({n_gg} with GO-GPT); " +
          ", ".join(f"{s} {len(v)}" for s, v in tests.items()), flush=True)

    # feature builders ------------------------------------------------------------------------------
    def fit_set(name, train, test_rows, with_gogpt=False):
        ipv = PR.vocab_of([r["ip"] for r in train], 5)
        i2gv = PR.vocab_of([r["i2g"] for r in train], 5)
        ggv = PR.vocab_of([r["gg"] or [] for r in train], 5)
        TI = lambda rs: np.hstack([PR.multihot([r["ip"] for r in rs], ipv),
                                   PR.multihot([r["i2g"] for r in rs], i2gv)])
        TF = lambda rs: np.hstack([TI(rs), PR.multihot([r["gg"] or [] for r in rs], ggv)])
        B = lambda rs: E["raw_all_mean"][[r["x"] for r in rs]].astype(np.float32)
        feats = {"text_ip": TI, "bio": B, "joint_ip": lambda rs: np.hstack([B(rs), TI(rs)])}
        if with_gogpt:
            feats.update({"text": TF, "joint": lambda rs: np.hstack([B(rs), TF(rs)])})
        Yof = lambda rs: PR.multihot([r["y"] for r in rs], terms)
        nb = E["raw_all_mean"].shape[1]
        # lambda / alpha by a grouped 80/20 split of the training pool (probes.cmd_go's protocol)
        rng = np.random.default_rng(0)
        grp = np.array([(r["ip"][0] if r["ip"] else r["acc"]) for r in train])
        ug = np.unique(grp)
        val_g = set(rng.choice(ug, size=max(1, len(ug) // 5), replace=False))
        vm = np.array([g in val_g for g in grp])
        preds, chosen = {}, {}
        X_all = {k: f(train) for k, f in feats.items()}
        Y_all = Yof(train)
        for arm, fn in feats.items():
            X0 = X_all[arm]
            cands = []
            for alpha in (a.alphas if arm.startswith("joint") else [1.0]):
                cs = (np.concatenate([np.full(nb, alpha), np.ones(X0.shape[1] - nb)]).astype(np.float32)
                      if arm.startswith("joint") else None)
                for lam in a.lams:
                    P = PR.fit_multilabel(X0[~vm], Y_all[~vm], X0[vm], lam, device, col_scale=cs)
                    sc = float(np.nanmean(PR.macro_auroc(P, Y_all[vm])))
                    cands.append((sc, lam, alpha, cs))
            top = max(c[0] for c in cands)
            _b, bl, al, bs = min((c for c in cands if c[0] >= top - 0.001), key=lambda c: (c[1], -c[2]))
            chosen[arm] = {"lambda": bl, "alpha": al, "val_auroc": top}
            preds[arm] = PR.fit_multilabel(X0, Y_all, fn(test_rows), bl, device, col_scale=bs)
            print(f"[probes] {name} {arm}: lambda {bl:g} alpha {al:g} val {top:.4f}", flush=True)
        if a.mlp:
            for arm in ("joint_ip", "bio"):
                preds[f"mlp {arm}"] = PR.fit_mlp(X_all[arm], Y_all, feats[arm](test_rows), device)
                print(f"[probes] {name} mlp {arm}: fitted", flush=True)
        return preds, chosen, {"n_train": len(train), "interpro": len(ipv), "interpro2go": len(i2gv),
                               "gogpt": len(ggv)}

    # one fit per (test set, pool variant) ----------------------------------------------------------
    jobs = []
    for s in SUBSETS:
        fams = {f for r in tests[s] for f in r["ip"]}
        disj = [r for r in pool if not (set(r["ip"]) & fams)]
        jobs.append((f"{s}|family-disjoint pool", s, disj))
        if s == "ctrl":
            jobs.append((f"{s}|full pool", s, pool))
    gg_pool = {name: [r for r in tr if r["gg"] is not None] for name, _s, tr in jobs}
    out_rows, meta = [], {}
    for name, s, train in jobs:
        rs = tests[s]
        Y = PR.multihot([r["y"] for r in rs], terms)
        preds, chosen, dims = fit_set(name, train, rs)
        # the GO-GPT text arms need a pool with GO-GPT features; fit those on that subset only
        tr_gg = gg_pool[name]
        if len(tr_gg) >= 200:
            p2, c2, d2 = fit_set(name + " [GO-GPT pool]", tr_gg, rs, with_gogpt=True)
            for k, v in p2.items():
                preds[f"{k} [gogpt-pool]"] = v
            chosen.update({f"{k} [gogpt-pool]": v for k, v in c2.items()})
            meta[name + " [GO-GPT pool]"] = {"chosen": c2, "dims": d2}
        meta[name] = {"chosen": chosen, "dims": dims, "n_test": len(rs),
                      "n_pool_dropped_family_overlap": len(pool) - len(train)}
        # training-free arms and the model's own answers on the same terms
        preds["GO-GPT (binary)"] = PR.multihot([r["gg"] or [] for r in rs], terms)
        preds["InterPro2GO (binary)"] = PR.multihot([r["i2g"] for r in rs], terms)
        for m in a.models:
            try:
                df = load(m)
            except SystemExit:
                continue
            for c in CONDS:
                sub = df[df.condition == c].set_index("item_id").pred
                if not len(sub):
                    continue
                cov = np.mean([r["acc"] in sub.index for r in rs])
                if cov < 0.9:
                    print(f"[probes] {name}: {m}:{c} covers only {cov:.2f} of the items; skipped", flush=True)
                    continue
                preds[f"{m}:{c}"] = PR.multihot(
                    [sorted(dag.propagate(set(sub[r["acc"]]))) if r["acc"] in sub.index else []
                     for r in rs], terms)
        n = len(rs)
        r0 = np.random.default_rng(1)
        boots = [r0.integers(0, n, n) for _ in range(a.n_boot)]
        point, draws = {}, {}
        for arm, P in preds.items():
            th = np.array([0.5]) if ("binary" in arm or ":" in arm) else None
            auc = PR.macro_auroc(P, Y)
            fm = PR.fmax_restricted(P, Y, w, asp_col, thresholds=th)
            point[arm] = (auc, fm)
            draws[arm] = np.array([PR.fmax_restricted(P, Y, w, asp_col, idx=b, thresholds=th) for b in boots])
            rec = {"set": s, "pool": name.split("|")[1], "arm": arm, "n": n, "fmax_w": fm,
                   "fmax_lo": float(np.percentile(draws[arm], 2.5)),
                   "fmax_hi": float(np.percentile(draws[arm], 97.5)),
                   "macro_auroc": float(np.nanmean(auc)), "n_terms_scored": int(np.sum(~np.isnan(auc)))}
            for asp in ("MF", "BP", "CC"):
                rec[f"auroc_{asp}"] = float(np.nanmean(auc[asp_col == asp]))
            out_rows.append(rec)
        contrasts = [("joint_ip", "text_ip"), ("bio", "text_ip"), ("joint_ip", "bio"),
                     ("joint [gogpt-pool]", "text [gogpt-pool]"), ("joint_ip [gogpt-pool]", "text_ip [gogpt-pool]"),
                     ("mlp joint_ip", "text_ip"), ("mlp bio", "bio")]
        for m in a.models:
            contrasts += [(f"{m}:wt", f"{m}:shuf_esm3"), (f"{m}:no_gogpt", f"{m}:no_gogpt_shuf_esm3"),
                          ("joint_ip", f"{m}:no_gogpt"), ("text_ip", f"{m}:no_gogpt"),
                          ("bio", f"{m}:no_gogpt"), ("mlp joint_ip", f"{m}:no_gogpt"),
                          ("joint [gogpt-pool]", f"{m}:wt"), ("text [gogpt-pool]", f"{m}:wt"),
                          ("joint_ip", f"{m}:wt"), (f"{m}:no_gogpt", "text_ip")]
        for x, y in contrasts:
            if x not in draws or y not in draws:
                continue
            d = draws[x] - draws[y]
            da = point[x][0] - point[y][0]
            ok = ~np.isnan(da)
            rr = np.random.default_rng(2)
            bs = [np.nanmean(da[ok][rr.integers(0, ok.sum(), ok.sum())]) for _ in range(1000)]
            out_rows.append({"set": s, "pool": name.split("|")[1], "arm": f"{x} - {y}", "n": n,
                             "fmax_w": point[x][1] - point[y][1],
                             "fmax_lo": float(np.percentile(d, 2.5)), "fmax_hi": float(np.percentile(d, 97.5)),
                             "macro_auroc": float(np.nanmean(da)),
                             "auroc_lo": float(np.percentile(bs, 2.5)),
                             "auroc_hi": float(np.percentile(bs, 97.5))})
    tab = pd.DataFrame(out_rows)
    tab.to_csv(OF.RESULTS2 / "probe_go.csv", index=False)
    json.dump({"terms": terms, "n_terms": len(terms), "fits": meta},
              open(OF.RESULTS2 / "probe_go_meta.json", "w"), indent=1)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 30):
        print(tab.round(4).to_string(index=False))


def cmd_homology(a):
    """Family novelty does not exclude remote homology: report each item's ESM3 nearest neighbour in the
    reviewed human proteome (94% of which is in the post-training set), the same feature and scaling
    analysis.knn_fmax uses, next to the ood/ctrl split."""
    pos, E = PR.load_emb(("raw_all_mean",))
    X = E["raw_all_mean"]
    tr = set((OF.FAM2 / "train_accessions.txt").read_text().split())
    pool = [r for r in map(json.loads, open(G.FAM / "proteome_all.jsonl"))
            if G.emb_key(r["sequence"]) in pos]
    P = X[[pos[G.emb_key(r["sequence"])] for r in pool]].astype(np.float32)
    mu, sd = P.mean(0), P.std(0) + 1e-6
    Pn = (P - mu) / sd
    Pn /= np.linalg.norm(Pn, axis=1, keepdims=True)
    in_tr = np.array([r["accession"] in tr for r in pool])
    man = pd.read_parquet(OF.MANIFEST2)
    rows = []
    for s in SUBSETS:
        sub = man[man.subsets.map(lambda x: s in list(x))]
        Q = X[[pos[G.emb_key(q)] for q in sub.sequence]].astype(np.float32)
        Qn = (Q - mu) / sd
        Qn /= np.linalg.norm(Qn, axis=1, keepdims=True)
        S = Qn @ Pn.T
        for acc, row in zip(sub.accession, S):
            j = int(np.argmax(row))
            jt = int(np.argmax(np.where(in_tr, row, -2)))
            rows.append({"subset": s, "accession": acc, "max_cos_human_pool": float(row[j]),
                         "nn_accession": pool[j]["accession"], "nn_in_post_training": bool(in_tr[j]),
                         "max_cos_training_subset": float(row[jt])})
    t = pd.DataFrame(rows)
    t.to_csv(OF.RESULTS2 / "homology_proxy.csv", index=False)
    g = t.groupby("subset").max_cos_training_subset.describe()[["mean", "50%", "75%", "max"]]
    print(f"pool {len(pool)} human proteins, {int(in_tr.sum())} of them in the post-training set")
    print(g.round(4).to_string())


def cmd_holdout_overlap(a):
    """How much of the existing temporal holdout is in the released post-training set, and what the
    model's F_max is on each side of that split (uses the study's own answers; writes nothing to them)."""
    tr = set((OF.FAM2 / "train_accessions.txt").read_text().split())
    df = AN.load(a.model)
    hold = df[df.subsets.map(lambda s: "holdout" in s)].copy()
    hold["in_training"] = [acc in tr for acc in hold.accession]
    n = hold.drop_duplicates("item_id")
    print(f"[holdout] {len(n)} holdout items, {int(n.in_training.sum())} in the post-training set")
    out = []
    for flag in (True, False):
        sub = hold[hold.in_training == flag]
        ids = sorted(set(sub[sub.condition == "wt"].item_id))
        if len(ids) < 20:
            continue
        d2 = df[df.item_id.isin(ids)]
        t = AN.fmax_table(d2, "holdout", [c for c in AN.PROTEIN_CONDS if c in set(d2.condition)],
                          n_boot=a.n_boot)
        t["group"] = "in post-training" if flag else "not in post-training"
        t["n_items"] = len(ids)
        out.append(t)
    if out:
        t = pd.concat(out)
        t.to_csv(OF.RESULTS2 / f"{a.model}.holdout_by_training_overlap.csv", index=False)
        print(t.round(4).to_string(index=False))


def cmd_report(a):
    """The deliverable table, assembled from the CSVs this module writes (no hand transcription)."""
    R = OF.RESULTS2
    f3 = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    ci = lambda lo, hi: "" if lo is None or (isinstance(lo, float) and np.isnan(lo)) else f"[{lo:.3f}, {hi:.3f}]"
    lines = []

    def tab(title, head, rows):
        lines.append("")
        lines.append(title)
        lines.append(" | ".join(head))
        lines.append("-|-".join("-" * len(h) for h in head))
        for r in rows:
            lines.append(" | ".join(str(x) for x in r))

    p = R / f"{a.model}.fmax.csv"
    if p.exists():
        t = pd.read_csv(p)
        tab(f"MODEL {a.model}: full-CAFA IA-weighted F_max (cafaeval), protein bootstrap",
            ["set", "condition", "n", "F_max_w", "95% CI", "delta vs wt", "95% CI"],
            [[r.subset, r.condition, r.n, f3(r.fmax_w), ci(r.ci_lo, r.ci_hi),
              f3(getattr(r, "delta_vs_wt", float("nan"))),
              ci(getattr(r, "delta_lo", float("nan")), getattr(r, "delta_hi", float("nan")))]
             for r in t.itertuples()])
    p = R / "references.fmax.csv"
    if p.exists():
        t = pd.read_csv(p)
        tab("REFERENCES on the same items (no training, same scorer)",
            ["set", "reference", "n", "F_max_w", "95% CI"],
            [[r.subset, r.condition, getattr(r, "n", ""), f3(r.fmax_w),
              ci(getattr(r, "ci_lo", float("nan")), getattr(r, "ci_hi", float("nan")))]
             for r in t.itertuples()])
    p = R / "probe_go.csv"
    if p.exists():
        t = pd.read_csv(p)
        keep = ["text_ip", "bio", "joint_ip", "text [gogpt-pool]", "joint [gogpt-pool]",
                "GO-GPT (binary)", "InterPro2GO (binary)"] + \
               [f"{a.model}:{c}" for c in CONDS] + \
               ["joint_ip - text_ip", "bio - text_ip", "joint_ip - bio",
                "joint [gogpt-pool] - text [gogpt-pool]", f"joint_ip - {a.model}:no_gogpt",
                f"text_ip - {a.model}:no_gogpt", f"joint_ip - {a.model}:wt",
                f"{a.model}:wt - {a.model}:shuf_esm3", f"{a.model}:no_gogpt - {a.model}:no_gogpt_shuf_esm3"]
        t = t[t.arm.isin(keep)]
        t["o"] = [keep.index(x) for x in t.arm]
        for pool, g in t.groupby("pool"):
            tab(f"PROBES, {len(json.load(open(R / 'probe_go_meta.json'))['terms'])} GO terms, pool: {pool}",
                ["set", "arm", "n", "F_max_w", "95% CI", "macro AUROC", "AUROC CI", "terms"],
                [[r.set, r.arm, r.n, f3(r.fmax_w), ci(r.fmax_lo, r.fmax_hi), f3(r.macro_auroc),
                  ci(getattr(r, "auroc_lo", float("nan")), getattr(r, "auroc_hi", float("nan"))),
                  getattr(r, "n_terms_scored", "")]
                 for r in g.sort_values(["set", "o"]).itertuples()])
    p = R / "homology_proxy.csv"
    if p.exists():
        t = pd.read_csv(p)
        g = t.groupby("subset").max_cos_training_subset.agg(["mean", "median", "max"])
        tab("ESM3 nearest neighbour in the human proteome subset that is in the post-training data",
            ["set", "mean max cos", "median", "max"],
            [[i, f3(r["mean"]), f3(r["median"]), f3(r["max"])] for i, r in g.iterrows()])
    out = "\n".join(lines)
    (R / "tables.txt").write_text(out + "\n")
    print(out)
    print(f"\n-> {R / 'tables.txt'}")


def cmd_pairs(a):
    """Do any BioMirage within-family property pairs live in an OOD family?"""
    man = pd.read_parquet(OF.MANIFEST2)
    fams = {f for r in man.itertuples() if "ood" in list(r.subsets) for f in list(r.interpro_ids)}
    pairs = [json.loads(l) for l in open(G.FAM / "pairs" / "pairs.jsonl")]
    hit = [p for p in pairs if p.get("shared_interpro") in fams]
    train_fam = set((OF.FAM2 / "train_interpro.txt").read_text().split())
    novel_pair_fams = {p["shared_interpro"] for p in pairs if p.get("shared_interpro") not in train_fam}
    out = {"n_pairs": len(pairs), "n_pair_families": len({p["shared_interpro"] for p in pairs}),
           "n_pairs_in_ood_families": len(hit),
           "n_pair_families_absent_from_training": len(novel_pair_fams),
           "pair_families_absent_from_training": sorted(novel_pair_fams)[:50]}
    json.dump(out, open(OF.RESULTS2 / "pairs_overlap.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:2000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--n_boot", type=int, default=2000)
    s = sub.add_parser("refs")
    s.add_argument("--n_boot", type=int, default=2000)
    s = sub.add_parser("probes")
    s.add_argument("--models", nargs="*", default=["bioreason-pro-rl"])
    s.add_argument("--lams", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    s.add_argument("--alphas", type=float, nargs="+", default=[0.3, 1.0])
    s.add_argument("--n_boot", type=int, default=500)
    s.add_argument("--mlp", action="store_true")
    sub.add_parser("pairs")
    sub.add_parser("homology")
    s = sub.add_parser("report")
    s.add_argument("--model", default="bioreason-pro-rl")
    s = sub.add_parser("holdout_overlap")
    s.add_argument("--model", default="bioreason-pro-rl")
    s.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args(argv)
    {"score": cmd_score, "refs": cmd_refs, "probes": cmd_probes, "pairs": cmd_pairs,
     "homology": cmd_homology, "holdout_overlap": cmd_holdout_overlap, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
