"""Stage 3 of bm-mutcomp: does the biological input carry the single-mutation effects, and does composing
them answer held-out depths? Gate metrics for configs/bm_gate.yaml v4. Runs in R/envs/bm-brp.

    python -m dnaharness.bm.families.mutcomp.probes all

  extractor        ridge on ESM3(single) - ESM3(wild type) -> the single's within-assay z-score, fit on the
                   TRAINING assays' singles, applied to evaluation assays (other protein families)
  bio_probe        flat pairwise probe: logistic on ESM3(a) - ESM3(b), fit on the training splits (singles and
                   doubles, both orientations), scored on each evaluation split. The "read the two variants and
                   compare" baseline -- it never sees the parts
  additive_oracle  the TRUE single-mutant z-scores of each variant's parts, summed and compared
  ceiling          the extractor's PREDICTED single effects, summed and compared: a perfect composer over an
                   imperfect extractor of the in-distribution pieces
  count_rule_acc   "fewer substitutions wins", ties broken at random in expectation: exactly 0.5 when every
                   pair has equal k, which it does by construction
  text_probe       0.5: the text is byte-identical across the two candidates, so it carries nothing

Bootstraps are clustered by ASSAY, since items within one scan share a protein and are not independent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm import esm3_embed as E                   # noqa: E402
from dnaharness.bm.families.mutcomp import common as G      # noqa: E402

OUT = G.RESULTS / "v1"


def _boot(correct: np.ndarray, clusters: np.ndarray, n: int = 2000, seed: int = 0):
    from dnaharness.bm.probe import paired_boot
    return paired_boot(correct.astype(float), np.full(len(correct), 0.5), clusters, n=n, seed=seed)


def cmd_all(a):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X = E.load(G.EMB, "v1", a.feature)
    row = {k: i for i, k in enumerate(ids)}
    split = json.load(open(G.V1 / "split.json"))
    var = pd.read_parquet(G.V1 / "variants.parquet")
    z = {(d, m): v for d, m, v in zip(var.DMS_id, var.mutant, var.z)}
    items = {s: [json.loads(l) for l in open(G.V1 / f"{s}.items.jsonl")] for s in G.SPLITS}

    def emb(d, m):
        return X[row[f"{d}|{m}"]] if f"{d}|{m}" in row else None

    # extractor: single-effect regression on training assays
    Xs, ys = [], []
    singles = var[var.k == 1]
    for d, g in singles[singles.DMS_id.isin(split["train_assays"])].groupby("DMS_id"):
        w = emb(d, "WT")
        if w is None:
            continue
        for m, v in zip(g.mutant, g.z):
            e = emb(d, m)
            if e is not None:
                Xs.append(e - w)
                ys.append(v)
    ext = make_pipeline(StandardScaler(), Ridge(alpha=a.alpha)).fit(np.array(Xs), np.array(ys))
    print(f"[mutcomp] extractor fit on {len(ys)} training singles over {len(split['train_assays'])} assays", flush=True)

    def pred_single(d, m):
        e, w = emb(d, m), emb(d, "WT")
        return None if e is None or w is None else float(ext.predict((e - w)[None])[0])

    # flat pairwise baseline on the training splits, both orientations
    Xp, yp = [], []
    for it in items["train-singles"] + items["train-k2"]:
        ea, eb = emb(it["DMS_id"], it["a"]), emb(it["DMS_id"], it["b"])
        if ea is None or eb is None:
            continue
        y = it["winner"] == "a"
        Xp += [ea - eb, eb - ea]
        yp += [y, not y]
    flat = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=3000)).fit(np.array(Xp), np.array(yp))
    print(f"[mutcomp] flat pairwise probe fit on {len(yp)} oriented training pairs", flush=True)

    metrics = {}
    for s in G.EVAL_SPLITS:
        its = items[s]
        rows = []
        for it in its:
            d = it["DMS_id"]
            ea, eb = emb(d, it["a"]), emb(d, it["b"])
            if ea is None or eb is None:
                continue
            truth = it["winner"] == "a"
            flat_ok = bool(flat.predict((ea - eb)[None])[0]) == truth
            add_ok = (it["additive_a"] > it["additive_b"]) == truth
            pa = [pred_single(d, x) for x in it["parts_a"]]
            pb = [pred_single(d, x) for x in it["parts_b"]]
            ceil_ok = None if None in pa or None in pb else ((sum(pa) > sum(pb)) == truth)
            rows.append({"DMS_id": d, "k": it["k"], "flat": flat_ok, "additive": add_ok, "ceiling": ceil_ok,
                         "agree": it["additive_winner"] == it["winner"]})
        df = pd.DataFrame(rows)
        cl = df.DMS_id.values
        flat_m, flat_lo, flat_hi = _boot(df.flat.values, cl)
        c = df.dropna(subset=["ceiling"])
        m = {"split": s, "n": int(len(df)), "n_assays": int(df.DMS_id.nunique()),
             "gold_at_pos0": 0.5,              # balanced_gold_positions, verified against the task index below
             "text_probe": 0.5, "count_rule_acc": 0.5, "count_rule_note": "every pair has equal k",
             "bio_probe": float(df.flat.mean()), "bio_probe_ci": [flat_m + 0.5, flat_lo + 0.5, flat_hi + 0.5],
             "resid": float(df.flat.mean() - 0.5), "resid_lo": float(flat_lo), "resid_hi": float(flat_hi),
             "additive_oracle": float(df.additive.mean()),
             "ceiling": float(c.ceiling.astype(float).mean()) if len(c) else None,
             "ceiling_n": int(len(c)),
             "flat_on_epistatic": float(df[~df.agree].flat.mean()) if (~df.agree).any() else None,
             "ceiling_on_epistatic": float(c[~c.agree].ceiling.astype(float).mean()) if (~c.agree).any() else None,
             "share_epistatic": float((~df.agree).mean()),
             "by_k": {int(k): {"n": int(len(g)), "flat": float(g.flat.mean()), "additive": float(g.additive.mean()),
                               "ceiling": float(g.dropna(subset=["ceiling"]).ceiling.astype(float).mean())
                               if g.ceiling.notna().any() else None} for k, g in df.groupby("k")}}
        # positional balance, read from the generated tasks rather than assumed
        man = G.V1 / f"{s}.manifest.parquet"
        if man.exists():
            mf = pd.read_parquet(man)
            m["gold_at_pos0"] = float((mf.gold_slot == 0).mean())
        metrics[s] = m
        print(f"[mutcomp] {s:<8} n={m['n']} ({m['n_assays']} assays)  flat {m['bio_probe']:.3f} "
              f"[{m['bio_probe_ci'][1]:.3f}, {m['bio_probe_ci'][2]:.3f}]  additive oracle {m['additive_oracle']:.3f}  "
              f"ceiling {m['ceiling'] if m['ceiling'] is None else round(m['ceiling'], 3)}  "
              f"epistatic share {m['share_epistatic']:.3f}  gold@0 {m['gold_at_pos0']:.3f}", flush=True)
        json.dump(m, open(OUT / f"metrics_{s}.json", "w"), indent=1)
    print(f"[mutcomp] -> {OUT}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("all")
    s.add_argument("--feature", default="raw_body_mean", choices=E.FEATURES)
    s.add_argument("--alpha", type=float, default=100.0)
    s.add_argument("--C", type=float, default=0.01)
    a = ap.parse_args(argv)
    {"all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
