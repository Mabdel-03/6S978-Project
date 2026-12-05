"""Stage 2 of bm-coup: the three reference predictors, the shortcut probes, and the gate.

    python -m dnaharness.bm.families.coup.probes gate

Each item is a matched pair of doubles; the decision rule is "whichever has the larger predicted
|coupling|". All three predictors are the same model class (gradient-boosted trees regressing
|coupling|) fit on TRAINING-cluster triples and differing only in what they are allowed to see:

  W  the naive model: additivity plus global saturation. Features are the additive prediction, the
     stability headroom, the WT budget, the two single effects and the domain length -- how
     destabilizing the double is overall, and nothing about where the two positions sit. On matched
     pairs it should land at chance; that it does is a property of the matching, so it is measured
  S  the statistical interpolator: W's features plus everything a model could read off the SEQUENCE
     without folding it -- sequence separation, relative positions, side-chain chemistry
  R  the mechanistic model: S's features plus the true structure -- C-beta distance and burial at
     both positions. This is the coupling law with perfect perception, so it is the ceiling

The gate quantity is R - W, bootstrapped by domain cluster. The suite is informative only where the
mechanism buys accuracy that the naive model and the interpolator cannot.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.coup import build_data as B, common as G   # noqa: E402

OUT = G.RESULTS / "v1"

# Kyte-Doolittle hydropathy, side-chain volume (A^3), formal charge: the cheap chemistry a sequence
# reader has without a structure.
HYD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
       "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
       "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2, "X": 0.0}
VOL = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
       "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
       "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0, "X": 130.0}
CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}

FEATS = {
    "W": ["add", "headroom", "g_wt", "ddg_hi", "ddg_lo", "dom_len"],
    "S": ["add", "headroom", "g_wt", "ddg_hi", "ddg_lo", "dom_len",
          "seq_sep", "rel_a", "rel_b", "d_hyd_a", "d_hyd_b", "d_vol_a", "d_vol_b",
          "d_chg_a", "d_chg_b", "hyd_wt_a", "hyd_wt_b"],
    "R": ["add", "headroom", "g_wt", "ddg_hi", "ddg_lo", "dom_len",
          "seq_sep", "rel_a", "rel_b", "d_hyd_a", "d_hyd_b", "d_vol_a", "d_vol_b",
          "d_chg_a", "d_chg_b", "hyd_wt_a", "hyd_wt_b",
          "d3", "burial_a", "burial_b", "burial_min", "burial_max"],
}


def featurize(t: dict) -> dict:
    hi, lo = max(t["ddg_a"], t["ddg_b"]), min(t["ddg_a"], t["ddg_b"])
    f = {"add": t["add"], "headroom": t["headroom"], "g_wt": t["g_wt"], "ddg_hi": hi, "ddg_lo": lo,
         "dom_len": t["dom_len"], "seq_sep": t["seq_sep"], "d3": t["d3"],
         "burial_a": t["burial_a"], "burial_b": t["burial_b"],
         "burial_min": min(t["burial_a"], t["burial_b"]),
         "burial_max": max(t["burial_a"], t["burial_b"]),
         "rel_a": t["pos_a"] / max(1, t["dom_len"]), "rel_b": t["pos_b"] / max(1, t["dom_len"])}
    for s in ("a", "b"):
        w, m = t[f"wt_{s}"], t[f"mt_{s}"]
        f[f"d_hyd_{s}"] = HYD.get(m, 0.0) - HYD.get(w, 0.0)
        f[f"d_vol_{s}"] = VOL.get(m, 130.0) - VOL.get(w, 130.0)
        f[f"d_chg_{s}"] = CHG.get(m, 0.0) - CHG.get(w, 0.0)
        f[f"hyd_wt_{s}"] = HYD.get(w, 0.0)
    return f


def _X(rows: list, keys: list) -> np.ndarray:
    return np.array([[featurize(r)[k] for k in keys] for r in rows], float)


def _fit_predict(train: list, name: str, pairs: list):
    """Fit on `train` triples, return (pred_first, pred_second) |coupling| for each pair."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    keys = FEATS[name]
    y = np.abs(np.array([t["coup"] for t in train], float))
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6,
                                      random_state=0).fit(_X(train, keys), y)
    return (m.predict(_X([p["first"] for p in pairs], keys)),
            m.predict(_X([p["second"] for p in pairs], keys)))


def _correct(pairs: list, pf: np.ndarray, ps: np.ndarray, rng) -> np.ndarray:
    """Pick the larger predicted |coupling|; exact ties are broken at random, not in our favour."""
    out = np.empty(len(pairs))
    for i, p in enumerate(pairs):
        d = pf[i] - ps[i]
        pick = "first" if d > 0 else ("second" if d < 0 else ("first" if rng.random() < .5 else "second"))
        out[i] = float(pick == p["gold"])
    return out


SHORTCUTS = {
    "pick first": lambda a, b: 1.0,
    "larger additive prediction": lambda a, b: a["add"] - b["add"],
    "larger single effect": lambda a, b: max(a["ddg_a"], a["ddg_b"]) - max(b["ddg_a"], b["ddg_b"]),
    "smaller sequence separation": lambda a, b: b["seq_sep"] - a["seq_sep"],
    "closer in 3-D": lambda a, b: b["d3"] - a["d3"],
    "more buried": lambda a, b: (min(a["burial_a"], a["burial_b"]) - min(b["burial_a"], b["burial_b"])),
    "less headroom": lambda a, b: b["headroom"] - a["headroom"],
}


def cmd_gate(a):
    from dnaharness.bm.probe import paired_boot
    split = json.loads((G.V1 / "split.json").read_text())
    rep = split["member_to_cluster"]
    tr_cl, ev_cl = set(split["train_clusters"]), set(split["eval_clusters"])
    tri = [t for t in B.load_triples() if t["unsaturated"]]
    cl = lambda d: rep.get(d, d)                                             # noqa: E731

    pools = {
        # eval split -> triples the predictors may be fit on
        "pairs-ood": [t for t in tri if cl(t["domain"]) in tr_cl],
        "pairs-designed": [t for t in tri if not t["designed"]],
        "pairs-id": None,                                                    # grouped out-of-fold
    }
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in G.EVAL_SPLITS:
        f = G.V1 / f"{name}.pairs.jsonl"
        if not f.exists():
            continue
        pairs = [json.loads(l) for l in open(f)]
        clusters = np.array([cl(p["domain"]) for p in pairs])
        rng = np.random.default_rng(G.SEED)
        row = {"n_pairs": len(pairs), "n_domains": len({p["domain"] for p in pairs}),
               "n_clusters": len(set(clusters)), "first_is_gold": float(np.mean(
                   [p["gold"] == "first" for p in pairs]))}

        acc = {}
        for which in ("W", "S", "R"):
            if name == "pairs-id":
                # fit out-of-fold over training clusters so the control is not scored in-sample
                from sklearn.model_selection import GroupKFold
                tr = [t for t in tri if cl(t["domain"]) in tr_cl]
                gk = GroupKFold(n_splits=5)
                groups = np.array([cl(t["domain"]) for t in tr])
                pf = np.zeros(len(pairs))
                ps = np.zeros(len(pairs))
                seen = np.zeros(len(pairs), bool)
                for fold_tr, fold_te in gk.split(np.zeros(len(tr)), groups=groups):
                    held = {groups[i] for i in fold_te}
                    idx = [i for i, c in enumerate(clusters) if c in held]
                    if not idx:
                        continue
                    sub = [pairs[i] for i in idx]
                    a_, b_ = _fit_predict([tr[i] for i in fold_tr], which, sub)
                    for j, i in enumerate(idx):
                        pf[i], ps[i], seen[i] = a_[j], b_[j], True
                keep = np.where(seen)[0]
                c = _correct([pairs[i] for i in keep], pf[keep], ps[keep], rng)
                cl_keep = clusters[keep]
            else:
                pf, ps = _fit_predict(pools[name], which, pairs)
                c = _correct(pairs, pf, ps, rng)
                cl_keep = clusters
            acc[which] = c
            row[which] = float(c.mean())

        d, lo, hi = paired_boot(acc["R"], acc["W"], cl_keep, n=2000, seed=G.SEED)
        row["R_minus_W"] = {"delta": float(d), "lo": float(lo), "hi": float(hi)}
        d2, lo2, hi2 = paired_boot(acc["S"], acc["W"], cl_keep, n=2000, seed=G.SEED)
        row["S_minus_W"] = {"delta": float(d2), "lo": float(lo2), "hi": float(hi2)}

        sc = {}
        for label, fn in SHORTCUTS.items():
            v = np.array([fn(p["first"], p["second"]) for p in pairs], float)
            sc[label] = float(_correct(pairs, v, np.zeros(len(pairs)), rng).mean())
        row["shortcuts"] = sc
        report[name] = row

    (OUT / "gate.json").write_text(json.dumps(report, indent=2))

    # ---- verdict ----
    print(f"{'split':16s} {'n':>5s} {'clus':>5s} {'W':>6s} {'S':>6s} {'R':>6s} "
          f"{'R-W [95% CI]':>24s}")
    for name, r in report.items():
        rw = r["R_minus_W"]
        print(f"{name:16s} {r['n_pairs']:5d} {r['n_clusters']:5d} {r['W']:6.3f} {r['S']:6.3f} "
              f"{r['R']:6.3f}   {rw['delta']:+.3f} [{rw['lo']:+.3f}, {rw['hi']:+.3f}]")

    print("\nshortcut probes (pairs-ood):")
    for label, v in report["pairs-ood"]["shortcuts"].items():
        flag = "  <-- OVER" if v > G.GATE["shortcut_max"] else ""
        print(f"  {label:30s} {v:.3f}{flag}")

    h = report["pairs-ood"]
    checks = [
        ("mechanism identifiability  R-W >= %.2f, CI excludes 0" % G.GATE["mechanism_identifiability"],
         h["R_minus_W"]["delta"] >= G.GATE["mechanism_identifiability"] and h["R_minus_W"]["lo"] > 0),
        ("naive headroom             W <= %.2f" % G.GATE["naive_headroom_max"],
         h["W"] <= G.GATE["naive_headroom_max"]),
        ("statistics floor           S <= W + %.2f" % G.GATE["statistics_floor"],
         h["S"] <= h["W"] + G.GATE["statistics_floor"]),
        ("shortcut balance           all <= %.2f" % G.GATE["shortcut_max"],
         max(h["shortcuts"].values()) <= G.GATE["shortcut_max"]),
        ("cluster power              >= %d clusters" % G.GATE["min_clusters"],
         h["n_clusters"] >= G.GATE["min_clusters"]),
    ]
    print(f"\npre-registered gate on pairs-ood (common.py GATE):")
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    print(f"\nVERDICT: {'GO' if all(ok for _, ok in checks) else 'NO-GO'}   -> {OUT/'gate.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate")
    a = ap.parse_args(argv)
    {"gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
