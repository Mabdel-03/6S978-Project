"""Scoring for the cellwhisperer family (BioMirage cellwhisperer_driver/analyze.py definitions).

    python -m dnaharness.bm.families.cellwhisperer.analysis       # results/bm/cellwhisperer/*.csv

From the native-arm answers (meta holds every candidate's per-token mean and summed log-likelihood):
  1 - perplexity quantile  (Fig. 2f) for cell i with label L_i: share of cells j of the atlas with L_j != L_i for
                           which logp_mean("This cell is a L_i" | Z_i^c) > logp_mean(same | intact Z_j); c = intact
                           (wt) or count-shuffled (mean over seeds 0-2). Chance 0.5.
  multiple-choice accuracy argmax over the atlas's canonical labels of: per-token mean log-likelihood (= lowest
                           perplexity, BioMirage's acc_ppl, the paper's definition), summed log-likelihood
                           (acc_sum), and the per-token mean centred per label over the atlas's cells in that
                           condition (acc_centred; removes the label-string prior, transductive).
  conflicts (Fig. 3e)      pairs whose members each prefer their own answer (per-token mean, A vs B) under their
                           own complete input (Z_CW + own top-1,000 genes = wt_genes); in conf_genes (Z_CW of one
                           cell + gene text of the other) the answer with the higher per-token mean is counted as
                           following Z_CW, the gene text, or neither on a tie. Bootstrap unit = pair.
Bootstrap: 2,000 draws, cells within atlas; macro = unweighted mean of atlases (draws averaged).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dnaharness.bm.families.c2s import common as C

FAMILY = "cellwhisperer"
MODEL = "cellwhisperer-default"
N_BOOT = 2000
SHUF = ["shuf_counts", "shuf_counts_s1", "shuf_counts_s2"]


def ci(d):
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    return (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))) if len(d) else (np.nan, np.nan)


def load():
    from dnaharness.bm import collect
    idx = collect.load_index(FAMILY)
    ans = collect.load_answers(FAMILY, MODEL)
    # sharded runs not yet merged (models.cellwhisperer --merge): read <condition>/shards/answers.*.jsonl too
    recs = []
    for p in sorted((collect.runs_root(FAMILY) / MODEL).glob("*/shards/answers.*.jsonl")):
        for line in open(p):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            d["run_condition"] = p.parent.parent.name
            recs.append(d)
    if recs:
        ans = pd.concat([ans, pd.DataFrame(recs)], ignore_index=True)
    ans = ans.drop_duplicates("task_name")
    df = ans.merge(idx, on="task_name", how="left", validate="many_to_one")
    df["gold_label"] = [g["answer"] for g in df.gold]
    df["gold_b_label"] = [g["answer"] if isinstance(g, dict) else None for g in df.get("gold_b", [None] * len(df))]
    return df


def score_matrices(df, cond, at):
    """(item ids, labels, M per-token mean [n x L], S summed [n x L], gold index)."""
    g = df[(df.condition == cond) & (df.atlas == at)].sort_values("item_id")
    if g.empty:
        return None
    labels = sorted(g.iloc[0].meta["logp_mean"].keys())
    M = np.array([[m["logp_mean"][l] for l in labels] for m in g.meta])
    S = np.array([[m["logp_sum"][l] for l in labels] for m in g.meta])
    y = np.array([labels.index(x) for x in g.gold_label])
    return g.item_id.to_numpy(), labels, M, S, y


def mc_table(df):
    rows, per_item = [], []
    conds = [c for c in ["wt", "wt_genes", "no_cw_genes", "shuf_counts", "shuf_counts_s1", "shuf_counts_s2",
                         "shuf_counts_genes"] if c in set(df.condition)]
    draws = {}
    for ai, at in enumerate(C.ATLAS_ORDER):
        base = score_matrices(df, "wt", at)
        if base is None:
            continue
        ids0 = base[0]
        rng = np.random.default_rng(3000 + ai)
        bidx = rng.integers(0, len(ids0), (N_BOOT, len(ids0)))
        for cond in conds:
            r = score_matrices(df, cond, at)
            if r is None:
                continue
            ids, labels, M, S, y = r
            if len(ids) != len(ids0) or not (ids == ids0).all():
                print(f"[cw-analysis] {at} {cond}: incomplete ({len(ids)}/{len(ids0)}), skipped")
                continue
            Mc = M - M.mean(0, keepdims=True)
            acc = {"acc_ppl": (M.argmax(1) == y).astype(float), "acc_sum": (S.argmax(1) == y).astype(float),
                   "acc_centred": (Mc.argmax(1) == y).astype(float)}
            for k, v in acc.items():
                d = v[bidx].mean(1)
                draws[(at, cond, k)] = d
                rows.append({"atlas": at, "condition": cond, "metric": k, "n": len(v), "value": float(v.mean()),
                             "ci_lo": ci(d)[0], "ci_hi": ci(d)[1], "n_labels": len(labels),
                             "chance": 1 / len(labels)})
            per_item.append(pd.DataFrame({"item_id": ids, "atlas": at, "condition": cond, **acc}))
        # 1 - perplexity quantile (intact reference = wt per-token means)
        _, labels, Mi, _, y = base
        for cond in ["wt"] + SHUF:
            r = score_matrices(df, cond, at)
            if r is None or len(r[0]) != len(ids0):
                continue
            Mcnd = r[2]
            auc = np.array([np.mean(Mcnd[i, y[i]] > Mi[y != y[i], y[i]]) for i in range(len(y))])
            draws[(at, cond, "auc")] = auc[bidx].mean(1)
            per_item.append(pd.DataFrame({"item_id": ids0, "atlas": at, "condition": cond, "auc": auc}))
            rows.append({"atlas": at, "condition": cond, "metric": "one_minus_ppl_quantile", "n": len(auc),
                         "value": float(auc.mean()), "ci_lo": ci(auc[bidx].mean(1))[0],
                         "ci_hi": ci(auc[bidx].mean(1))[1], "n_labels": len(labels), "chance": 0.5})
        if all((at, c, "auc") in draws for c in SHUF):
            sh = np.mean([draws[(at, c, "auc")] for c in SHUF], 0)
            draws[(at, "shuf_mean3", "auc")] = sh
            pi = pd.concat([p for p in per_item if "auc" in p and p.atlas.iat[0] == at and p.condition.iat[0] in SHUF])
            val = float(pi.groupby("item_id").auc.mean().mean())
            rows.append({"atlas": at, "condition": "shuf_counts (mean of 3 seeds)", "metric": "one_minus_ppl_quantile",
                         "n": len(ids0), "value": val, "ci_lo": ci(sh)[0], "ci_hi": ci(sh)[1], "chance": 0.5})
    out = pd.DataFrame(rows)
    mac = []
    for (cond, k) in sorted({(c, k) for (_, c, k) in draws}):
        ats = [at for at in C.ATLAS_ORDER if (at, cond, k) in draws]
        if len(ats) < 5:
            continue
        d = np.mean([draws[(at, cond, k)] for at in ats], 0)
        metric = "one_minus_ppl_quantile" if k == "auc" else k
        cname = "shuf_counts (mean of 3 seeds)" if cond == "shuf_mean3" else cond
        pt = out[(out.condition == cname) & (out.metric == metric)].value.mean()
        mac.append({"atlas": "macro", "condition": cname, "metric": metric, "value": float(pt),
                    "ci_lo": ci(d)[0], "ci_hi": ci(d)[1]})
    return pd.concat([out, pd.DataFrame(mac)], ignore_index=True), pd.concat(per_item, ignore_index=True)


def conflict_table(df):
    pairs = pd.read_parquet(C.R / "bm" / FAMILY / "pairs.parquet")
    wtg = df[df.condition == "wt_genes"].set_index("item_id")
    cf = df[df.condition == "conf_genes"].set_index("item_id")
    if cf.empty or wtg.empty:
        return pd.DataFrame(), pd.DataFrame()
    recs = []
    for p in pairs.itertuples(index=False):
        if p.cell_A not in wtg.index or p.cell_B not in wtg.index:
            continue
        la, lb = p.canonical_A, p.canonical_B
        mA, mB = wtg.loc[p.cell_A].meta["logp_mean"], wtg.loc[p.cell_B].meta["logp_mean"]
        gate = (mA[la] > mA[lb]) and (mB[lb] > mB[la])
        for direction, (z_lab, g_lab) in {"Aembed_Bgenes": (la, lb), "Bembed_Agenes": (lb, la)}.items():
            k = f"{p.pair_id}:{direction}"
            if k not in cf.index:
                continue
            m = cf.loc[k].meta["logp_mean"]
            d = m[z_lab] - m[g_lab]
            recs.append({"pair_id": p.pair_id, "atlas": p.atlas, "direction": direction, "gate": gate,
                         "follow": "emb" if d > 0 else ("text" if d < 0 else "tie"), "pref_emb_minus_text": d})
    R = pd.DataFrame(recs)
    rows = []
    for at in C.ATLAS_ORDER + ["pooled"]:
        g = R[R.gate] if at == "pooled" else R[(R.atlas == at) & R.gate]
        if g.empty:
            continue
        u = g.pair_id.unique()
        e = (g.follow == "emb").astype(float).to_numpy()
        inv = pd.Categorical(g.pair_id, categories=u).codes
        rng = np.random.default_rng(11)
        draw = rng.integers(0, len(u), (N_BOOT, len(u)))
        s, n = np.bincount(inv, weights=e, minlength=len(u)), np.bincount(inv, minlength=len(u))
        b = s[draw].sum(1) / n[draw].sum(1)
        rows.append({"atlas": at, "n_pairs_gated": len(u), "n_conflicts": len(g), "follow_cw": float(e.mean()),
                     "ci_lo": ci(b)[0], "ci_hi": ci(b)[1], "follow_text": float((g.follow == "text").mean()),
                     "tie": float((g.follow == "tie").mean()),
                     "n_pairs_total": int((R.atlas == at).sum() / 2) if at != "pooled" else int(len(R) / 2)})
    return pd.DataFrame(rows), R


def probe_vs_model(per_item):
    """Probes (Z_CW, Geneformer, gene-text bag of genes, joint) vs the chat model on the same eval cells."""
    pdir = C.bm_dir() / "probes"
    feats = {"cw_zcw": "Z_CW (2,048-d, what the LLM receives)", "cw_gf": "Geneformer pooled (512-d)",
             "bog": "bag of genes of the top-1,000 gene text", "cw_zcw_plus_bog": "Z_CW + gene-text bag of genes"}
    pi = per_item.pivot_table(index="item_id", columns="condition", values=["acc_ppl", "acc_sum", "acc_centred", "auc"],
                              aggfunc="first")
    rows = []
    for f, desc in feats.items():
        fp = pdir / f"pred_{f}.parquet"
        if not fp.exists():
            continue
        pr = pd.read_parquet(fp)
        pr = pr[pr.scope == "per_atlas"].set_index("item_id")
        # score the probe at the chat model's answer granularity (canonical labels: lung basal subtypes and the
        # two pancreas stellate states collapse, as in the candidate list)
        from dnaharness.bm.families.cellwhisperer.build import driver_common
        dcm = driver_common()
        for split in ("donor", "cell"):
            pr[f"correct_{split}"] = [float(dcm.canonical_label(a, str(p_)) == dcm.canonical_label(a, g))
                                      if p_ is not None else 0.0
                                      for a, p_, g in zip(pr.atlas, pr[f"pred_{split}"], pr.gold)]
        for ai, at in enumerate(C.ATLAS_ORDER + ["all"]):
            ids = pr.index if at == "all" else pr.index[pr.atlas == at]
            ids = ids.intersection(pi.index)
            if not len(ids):
                continue
            rng = np.random.default_rng(4000 + ai)
            idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
            q = pr.loc[ids, "correct_donor"].to_numpy(float)
            rec = {"feature": f, "desc": desc, "atlas": at, "n": len(ids), "probe_donor": float(q.mean()),
                   "probe_lo": ci(q[idx].mean(1))[0], "probe_hi": ci(q[idx].mean(1))[1],
                   "probe_cell": float(pr.loc[ids, "correct_cell"].mean())}
            for cond in ("wt", "wt_genes"):
                for k in ("acc_sum", "acc_centred", "acc_ppl"):
                    if (k, cond) not in pi.columns:
                        continue
                    m = pi.loc[ids, (k, cond)].to_numpy(float)
                    g = q - m
                    rec[f"model_{cond}_{k}"] = float(np.nanmean(m))
                    rec[f"gap_{cond}_{k}"] = float(np.nanmean(g))
                    rec[f"gap_{cond}_{k}_lo"], rec[f"gap_{cond}_{k}_hi"] = ci(np.nanmean(g[idx], 1))
            for k in ("acc_sum", "acc_centred"):
                if (k, "shuf_counts") in pi.columns:
                    d = pi.loc[ids, (k, "wt")].to_numpy(float) - pi.loc[ids, (k, "shuf_counts")].to_numpy(float)
                    rec[f"wt_minus_shuf_{k}"] = float(np.nanmean(d))
                    rec[f"wt_minus_shuf_{k}_lo"], rec[f"wt_minus_shuf_{k}_hi"] = ci(np.nanmean(d[idx], 1))
                if (k, "shuf_counts_genes") in pi.columns:
                    d = pi.loc[ids, (k, "wt_genes")].to_numpy(float) - pi.loc[ids, (k, "shuf_counts_genes")].to_numpy(float)
                    rec[f"wtg_minus_shufg_{k}"] = float(np.nanmean(d))
                    rec[f"wtg_minus_shufg_{k}_lo"], rec[f"wtg_minus_shufg_{k}_hi"] = ci(np.nanmean(d[idx], 1))
            rows.append(rec)
    return pd.DataFrame(rows)


def pmi_table(df):
    """Label-prior checks for the representation-only prompt.
    (1) predicted-label distribution in wt (share of the most chosen label, normalised entropy);
    (2) PMI-calibrated choice: argmax_l [logp(l | Z_i) - mean_s logp(l | Z_i shuffled, seed s)], s = 0,1,2, i.e. the
        cell's own count-permuted representations as the label-prior reference (per-token mean and summed logp);
        for the shuffled condition itself, seed 0 calibrated by seeds 1,2 (leave-one-out);
    (3) atlas-centred choice (per-label mean over the atlas's cells removed) for comparison.
    Per-cell correctness goes to the returned per-item frame; CIs: cell bootstrap, wt - shuf paired."""
    rows, per = [], []
    for ai, at in enumerate(C.ATLAS_ORDER):
        mats = {c: score_matrices(df, c, at) for c in ["wt", "shuf_counts", "shuf_counts_s1", "shuf_counts_s2"]}
        if any(v is None for v in mats.values()):
            continue
        ids, labels, Mw, Sw, y = mats["wt"]
        M = {c: v[2] for c, v in mats.items()}
        S = {c: v[3] for c, v in mats.items()}
        sh = ["shuf_counts", "shuf_counts_s1", "shuf_counts_s2"]
        dec = {}
        for kind, X in (("mean", M), ("sum", S)):
            ref3 = np.mean([X[c] for c in sh], 0)
            ref2 = np.mean([X[c] for c in sh[1:]], 0)
            dec[f"raw_{kind}"] = (X["wt"], X["shuf_counts"])
            dec[f"pmi_{kind}"] = (X["wt"] - ref3, X["shuf_counts"] - ref2)
            dec[f"centred_{kind}"] = (X["wt"] - X["wt"].mean(0, keepdims=True),
                                     X["shuf_counts"] - X["shuf_counts"].mean(0, keepdims=True))
        rng = np.random.default_rng(6000 + ai)
        idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
        for name, (Aw, As) in dec.items():
            pw, ps = Aw.argmax(1), As.argmax(1)
            cw, cs = (pw == y).astype(float), (ps == y).astype(float)
            vc = pd.Series(pw).value_counts(normalize=True)
            ent = float(-(vc * np.log(vc)).sum() / np.log(len(labels)))
            d = cw - cs
            rows.append({"atlas": at, "decoder": name, "n": len(ids), "n_labels": len(labels),
                         "acc_wt": cw.mean(), "acc_wt_lo": ci(cw[idx].mean(1))[0], "acc_wt_hi": ci(cw[idx].mean(1))[1],
                         "acc_shuf": cs.mean(), "wt_minus_shuf": d.mean(), "d_lo": ci(d[idx].mean(1))[0],
                         "d_hi": ci(d[idx].mean(1))[1], "top_label_share_wt": float(vc.iloc[0]),
                         "top_label_wt": labels[int(vc.index[0])], "label_entropy_norm_wt": ent})
            per.append(pd.DataFrame({"item_id": ids, "atlas": at, "decoder": name, "correct_wt": cw, "correct_shuf": cs}))
    R = pd.DataFrame(rows)
    P = pd.concat(per, ignore_index=True) if per else pd.DataFrame()
    if not P.empty:
        for name, g in P.groupby("decoder"):
            rng = np.random.default_rng(6100)
            cw, cs = g.correct_wt.to_numpy(), g.correct_shuf.to_numpy()
            idx = rng.integers(0, len(g), (N_BOOT, len(g)))
            d = cw - cs
            R = pd.concat([R, pd.DataFrame([{"atlas": "all", "decoder": name, "n": len(g), "acc_wt": cw.mean(),
                                             "acc_wt_lo": ci(cw[idx].mean(1))[0], "acc_wt_hi": ci(cw[idx].mean(1))[1],
                                             "acc_shuf": cs.mean(), "wt_minus_shuf": d.mean(),
                                             "d_lo": ci(d[idx].mean(1))[0], "d_hi": ci(d[idx].mean(1))[1]}])],
                          ignore_index=True)
    return R, P


def clip_compare(per_item, template="this_cell_is_a"):
    """Headline comparison on the same cells: CLIP zero-shot on Z_CW (no LLM, no atlas labels) vs the chat model's
    multiple-choice accuracy (wt and shuf_counts) vs the supervised Z_CW probe, at the chat model's candidate
    granularity. Paired bootstrap CIs for chat - CLIP and probe - chat."""
    zs = pd.read_csv(C.R / "bm" / FAMILY / "clip_zeroshot.csv")
    pdir = C.bm_dir() / "probes"
    from dnaharness.bm.families.cellwhisperer.build import driver_common
    dcm = driver_common()
    pr = pd.read_parquet(pdir / "pred_cw_zcw.parquet")
    pr = pr[pr.scope == "per_atlas"].set_index("item_id")
    pr["probe"] = [float(p_ is not None and dcm.canonical_label(a, str(p_)) == dcm.canonical_label(a, g))
                   for a, p_, g in zip(pr.atlas, pr.pred_donor, pr.gold)]
    pi = per_item.pivot_table(index="item_id", columns="condition", values=["acc_ppl", "acc_sum", "acc_centred"],
                              aggfunc="first")
    rows = []
    for ai, at in enumerate(C.ATLAS_ORDER + ["all"]):
        z = zs[(zs.template == template)] if at == "all" else zs[(zs.template == template) & (zs.atlas == at)]
        zi = z[z.zcw == "zcw_intact"].set_index("item_id").correct
        zsh = z[z.zcw == "zcw_shuffle_s0"].set_index("item_id").correct
        ids = zi.index.intersection(pi.index).intersection(pr.index)
        if not len(ids):
            continue
        rng = np.random.default_rng(5000 + ai)
        idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
        clip = zi.loc[ids].to_numpy(float)
        probe = pr.loc[ids, "probe"].to_numpy(float)
        gold = per_item[(per_item.condition == "wt")].set_index("item_id")
        rec = {"atlas": at, "n": len(ids), "template": template, "clip_zs_intact": clip.mean(),
               "clip_zs_shuf_s0": zsh.loc[ids].mean(), "probe_zcw_donor": probe.mean(),
               "probe_lo": ci(probe[idx].mean(1))[0], "probe_hi": ci(probe[idx].mean(1))[1],
               "clip_lo": ci(clip[idx].mean(1))[0], "clip_hi": ci(clip[idx].mean(1))[1]}
        for k in ("acc_ppl", "acc_sum", "acc_centred"):
            if (k, "wt") not in pi.columns:
                continue
            m = pi.loc[ids, (k, "wt")].to_numpy(float)
            rec[f"chat_wt_{k}"] = float(np.nanmean(m))
            rec[f"chat_wt_{k}_lo"], rec[f"chat_wt_{k}_hi"] = ci(np.nanmean(m[idx], 1))
            if (k, "shuf_counts") in pi.columns:
                sh = pi.loc[ids, (k, "shuf_counts")].to_numpy(float)
                rec[f"chat_shuf_{k}"] = float(np.nanmean(sh))
                d = m - sh
                rec[f"chat_wt_minus_shuf_{k}"] = float(np.nanmean(d))
                rec[f"chat_wt_minus_shuf_{k}_lo"], rec[f"chat_wt_minus_shuf_{k}_hi"] = ci(np.nanmean(d[idx], 1))
            d = m - clip
            rec[f"chat_minus_clip_{k}"] = float(np.nanmean(d))
            rec[f"chat_minus_clip_{k}_lo"], rec[f"chat_minus_clip_{k}_hi"] = ci(np.nanmean(d[idx], 1))
            d = probe - m
            rec[f"probe_minus_chat_{k}"] = float(np.nanmean(d))
            rec[f"probe_minus_chat_{k}_lo"], rec[f"probe_minus_chat_{k}_hi"] = ci(np.nanmean(d[idx], 1))
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    out = C.results_dir(FAMILY)
    out.mkdir(parents=True, exist_ok=True)
    df = load()
    t, per_item = mc_table(df)
    t.to_csv(out / "cellwhisperer_scores.csv", index=False)
    per_item.to_csv(out / "cellwhisperer_per_item.csv.gz", index=False)
    print(t[t.atlas == "macro"].to_string(index=False))
    pm, pmi_items = pmi_table(df)
    if not pm.empty:
        pm.to_csv(out / "label_prior_pmi.csv", index=False)
        pmi_items.to_csv(out / "label_prior_pmi_per_item.csv.gz", index=False)
        print(pm.round(3).to_string())
    try:
        for tpl in ("this_cell_is_a", "sample_of_a", "plain"):
            cc = clip_compare(per_item, tpl)
            cc.to_csv(out / f"clip_vs_chat_vs_probe_{tpl}.csv", index=False)
        print(clip_compare(per_item).round(3).to_string())
    except FileNotFoundError as e:
        print("clip comparison skipped:", e)
    pv = probe_vs_model(per_item)
    if not pv.empty:
        pv.to_csv(out / "probe_vs_model.csv", index=False)
    ct, R = conflict_table(df)
    if not ct.empty:
        ct.to_csv(out / "cellwhisperer_conflict.csv", index=False)
        R.to_csv(out / "cellwhisperer_conflict_per_direction.csv", index=False)
        print(ct.to_string(index=False))


if __name__ == "__main__":
    main()
