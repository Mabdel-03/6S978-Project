"""Baselines, shortcut probes and the pre-registered gate for bm-abun.

  python -m dnaharness.bm.families.abun.probes gate [--split pairs-all]

W  the naive law: the biconditional abundance <=> function. Abundance is MATCHED inside a pair, so
   W cannot discriminate and sits at chance. That is the construction check, not a weak baseline.
S  the best statistical interpolator that never sees the structure: gradient boosting on
   transferable sequence features, scored leave-one-protein-out.
R  the literature mechanism: a substitution at the functional surface kills function at normal
   abundance; away from it, loss of function tracks burial.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import common as G

HYD = dict(zip("AILMFWVCYHTSPGNDEQKR",
               [1.8, 4.5, 3.8, 1.9, 2.8, -.9, 4.2, 2.5, -1.3, -3.2, -.7, -.8, -1.6, -.4,
                -3.5, -3.5, -3.5, -3.5, -3.9, -4.5]))
VOL = dict(zip("AILMFWVCYHTSPGNDEQKR",
               [88, 167, 167, 163, 190, 228, 140, 109, 194, 153, 116, 89, 113, 60, 114, 111,
                138, 144, 169, 174]))
SEQ_KEYS = ("hyd", "dhyd", "dvol", "posf")
MECH_KEYS = ("site", "bur")


def load(split):
    rows = [json.loads(l) for l in open(G.V1 / f"{split}.pairs.jsonl")]
    flat = []
    for r in rows:
        d = {"prot": r["prot"], "gold": r["gold"]}
        for s in ("first", "second"):
            k = "x" if s == "first" else "y"
            for f, v in r[s].items():
                d[f"{k}_{f}"] = v
        flat.append(d)
    return pd.DataFrame(flat)


def featurize(P):
    out = {}
    for s in ("x", "y"):
        out[f"{s}_hyd"] = P[f"{s}_wt"].map(HYD)
        out[f"{s}_dhyd"] = P[f"{s}_mt"].map(HYD) - P[f"{s}_wt"].map(HYD)
        out[f"{s}_dvol"] = P[f"{s}_mt"].map(VOL) - P[f"{s}_wt"].map(VOL)
        out[f"{s}_posf"] = P[f"{s}_pos"] / P.groupby("prot")[f"{s}_pos"].transform("max")
        out[f"{s}_site"] = P[f"{s}_sitedist"]
        out[f"{s}_bur"] = P[f"{s}_burial"]
    return pd.DataFrame(out)


def lopo(P, F, y, keys, seed=0):
    """Leave-one-protein-out predictions: the held-out axis is the protein."""
    cols = [c for c in F.columns if any(c.endswith(k) for k in keys)]
    pred = np.zeros(len(P), bool)
    for p in sorted(P.prot.unique()):
        tr, te = (P.prot != p).values, (P.prot == p).values
        if tr.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=6,
                                           random_state=seed)
        m.fit(F.loc[tr, cols], y[tr])
        pred[te] = m.predict(F.loc[te, cols]).astype(bool)
    return pred


def acc(pred, y):
    return float((pred.astype(int) == y).mean())


def paired_boot(a, b, P, y, rng, n=4000):
    """Cluster bootstrap by protein on the DIFFERENCE between two deciders."""
    ps = sorted(P.prot.unique())
    idx = {q: np.where((P.prot == q).values)[0] for q in ps}
    ca = (a.astype(int) == y).astype(float)
    cb = (b.astype(int) == y).astype(float)
    out = []
    for _ in range(n):
        m = np.concatenate([idx[q] for q in rng.choice(ps, len(ps), replace=True)])
        out.append(ca[m].mean() - cb[m].mean())
    return float(np.mean(out)), [float(x) for x in np.percentile(out, [2.5, 97.5])]


def boot(pred, P, y, rng, n=4000):
    ps = sorted(P.prot.unique())
    idx = {q: np.where((P.prot == q).values)[0] for q in ps}
    c = (pred.astype(int) == y).astype(float)
    out = [c[np.concatenate([idx[q] for q in rng.choice(ps, len(ps), replace=True)])].mean()
           for _ in range(n)]
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def deciders(P):
    """Every unfitted rule, as a dict of name -> boolean prediction that `first` is the dead one."""
    near = P.x_sitedist.values < P.y_sitedist.values
    more_buried = P.x_burial.values > P.y_burial.values
    two_route = np.where(P.x_sitedist.values < G.SITE_NEAR_A, True,
                         np.where(P.y_sitedist.values < G.SITE_NEAR_A, False, more_buried))
    return {"R1_nearer_functional_surface": near, "R2_more_buried": more_buried,
            "R_two_route": two_route}


def shortcuts(P):
    return {"pick_first": np.ones(len(P), bool),
            "larger_position_index": P.x_pos.values > P.y_pos.values,
            "to_proline": (P.x_mt.values == "P") & (P.y_mt.values != "P"),
            "bigger_volume_change": (abs(P.x_mt.map(VOL) - P.x_wt.map(VOL)).values
                                     > abs(P.y_mt.map(VOL) - P.y_wt.map(VOL)).values)}


def cmd_gate(a):
    P = load(a.split)
    y = (P.gold == "first").astype(int).values
    rng = np.random.default_rng(G.SEED)
    F = featurize(P)
    nprot = P.prot.nunique()
    print(f"[gate] {a.split}: {len(P):,} items over {nprot} proteins; "
          f"gold first = {(P.gold == 'first').mean():.3f}\n")

    coin = rng.integers(2, size=len(P)).astype(bool)
    W = acc(coin, y)
    print(f"  {'W  biconditional (abundance matched)':44s} {W:.3f}  {boot(coin, P, y, rng)}")
    D = deciders(P)
    for k, v in D.items():
        print(f"  {k:44s} {acc(v, y):.3f}  {boot(v, P, y, rng)}")
    S = lopo(P, F, y, SEQ_KEYS)
    print(f"  {'S  sequence features, leave-one-protein-out':44s} {acc(S, y):.3f}  {boot(S, P, y, rng)}")
    Mech = lopo(P, F, y, MECH_KEYS)
    print(f"  {'   structure features, LOPO':44s} {acc(Mech, y):.3f}  {boot(Mech, P, y, rng)}")
    Both = lopo(P, F, y, SEQ_KEYS + MECH_KEYS)
    print(f"  {'   all features, LOPO':44s} {acc(Both, y):.3f}  {boot(Both, P, y, rng)}")

    print("\n  shortcuts:")
    sc = {k: acc(v, y) for k, v in shortcuts(P).items()}
    for k, v in sorted(sc.items(), key=lambda kv: -kv[1]):
        print(f"    {k:42s} {v:.3f}")

    R = D["R_two_route"]
    rw, rw_ci = paired_boot(R, coin, P, y, rng)
    rs, rs_ci = paired_boot(R, S, P, y, rng)
    sw, sw_ci = paired_boot(S, coin, P, y, rng)
    print(f"\n  R - W = {rw:+.3f} [{rw_ci[0]:+.3f}, {rw_ci[1]:+.3f}]")
    print(f"  R - S = {rs:+.3f} [{rs_ci[0]:+.3f}, {rs_ci[1]:+.3f}]")
    print(f"  S - W = {sw:+.3f} [{sw_ci[0]:+.3f}, {sw_ci[1]:+.3f}]")

    checks = {
        "construction (W at chance)": (W <= G.GATE["construction_w_max"], f"W={W:.3f} <= {G.GATE['construction_w_max']}"),
        "mechanism identifiability": (rw >= G.GATE["mechanism_identifiability"] and rw_ci[0] > 0,
                                      f"R-W={rw:+.3f}, lo={rw_ci[0]:+.3f}"),
        "mechanism window (R beyond S)": (rs >= G.GATE["mechanism_window"] and rs_ci[0] > 0,
                                          f"R-S={rs:+.3f}, lo={rs_ci[0]:+.3f}"),
        "shortcut balance": (max(sc.values()) <= G.GATE["shortcut_max"],
                             f"max={max(sc.values()):.3f} <= {G.GATE['shortcut_max']}"),
        "cluster power": (nprot >= G.GATE["min_proteins"], f"{nprot} >= {G.GATE['min_proteins']}"),
    }
    print("\n  === pre-registered gate ===")
    for k, (ok, why) in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {k:32s} {why}")
    verdict = "GO" if all(ok for ok, _ in checks.values()) else "NO-GO"
    # family T's literal floor, reported so this can be held to either standard
    t_floor = sw <= 0.03
    print(f"    {'(T-floor)' :9s} family T's statistics_floor S-W <= 0.03: "
          f"{'pass' if t_floor else 'FAIL'} (S-W={sw:+.3f}) -- see common.py GATE note")
    print(f"\n  VERDICT: {verdict}")
    G.RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"split": a.split, "n_items": len(P), "n_proteins": int(nprot),
           "W": W, "S": acc(S, y), "R": acc(R, y),
           "R1_nearer_surface": acc(D["R1_nearer_functional_surface"], y),
           "R2_more_buried": acc(D["R2_more_buried"], y),
           "structure_lopo": acc(Mech, y), "all_lopo": acc(Both, y),
           "R_minus_W": rw, "R_minus_W_ci": rw_ci, "R_minus_S": rs, "R_minus_S_ci": rs_ci,
           "S_minus_W": sw, "S_minus_W_ci": sw_ci, "shortcuts": sc,
           "gate": {k: bool(v[0]) for k, v in checks.items()},
           "t_floor_pass": bool(t_floor), "verdict": verdict}
    (G.RESULTS / "v1" / "gate.json").parent.mkdir(parents=True, exist_ok=True)
    (G.RESULTS / "v1" / "gate.json").write_text(json.dumps(out, indent=1))
    print(f"  wrote {G.RESULTS/'v1'/'gate.json'}")
    return 0 if verdict == "GO" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="abun.probes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gate")
    p.add_argument("--split", default=G.GATE_SPLIT)
    p.set_defaults(fn=cmd_gate)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
