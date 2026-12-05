"""Stage 2 of family D: the atom probe, the three routes, and the probe-stage gate.

    PYTHONPATH=src DNAH_ROOT=$R $R/envs/bm-brp/bin/python -m dnaharness.bm.families.addcomp.probes gate

sklearn lives in `bm-brp`, not `main` (which runs pytest), so every sklearn import here is inside a
function and this module is importable without it.

THE CONTRAST THIS MODULE EXISTS TO MEASURE
------------------------------------------
W and R are the SAME model class, fit on the SAME training clusters, from the SAME sequence-derivable
features. They differ in one thing only -- what they are asked to predict:

  W  flat end-to-end:  regress the DOUBLE's measured ddG from both substitutions' features, predict
                       each candidate, pick the larger. "Just predict the answer." It sees the two
                       substitutions JOINTLY, so it is free to learn coupling as well as the sum.
  R  decompose-and-sum: regress a SINGLE substitution's ddG from that substitution's features, apply
                       it to each of a candidate's two substitutions, SUM, pick the larger. This is
                       the law used as a harness.
  S  the shortcut:     a fitted probe on ONE aggregate feature at a time; the best of them.
  O  additive_oracle:  the law applied to the TRUE measured singles. The ceiling, and also exactly
                       what a `facts_true` arm would hand a model, so it is the stated-facts ceiling.

`harness_premium = acc(R) - max(acc(W), acc(S))`, bootstrapped by held-out cluster, is therefore a
clean measurement of what decomposition buys when nothing else differs. It is the first time this
repo measures "does harnessing help?" against a pre-registered threshold: `docs/FINAL_EVAL.md`
observed the decomposing harness moving nothing (0.43-0.61) but could not distinguish "harnesses do
not help" from "there was nothing for a harness to do", because recomposing an arbitrary boolean
teaches a harness nothing.

W is a deliberately STRONG adversary -- a gradient-boosted model trained on tens of thousands of
in-distribution items, which no language model at inference enjoys. If composing beats it, the eval
rewards reasoning a fortiori. If it does not, the honest reading is that a flat learner recovers the
law from data and explicit composition buys nothing measurable here, which the registration already
declared a NO-GO.

WHAT IS AND IS NOT A FEATURE
----------------------------
Everything W, S, R and the atom probe may see is derivable from the SEQUENCE: position, distance to
the nearest terminus, domain length, the wild-type and mutant residue identities and their
hydropathy/volume/charge, a local sequence window around the site, and the sequence separation.

Deliberately excluded, and the exclusions are the design:
  * `ddg_a`, `ddg_b`, `add` -- these ARE the atoms the model is meant to read. As features they
    would hand every route the answer. Family T's W legitimately used them because T asked about the
    coupling given the singles; family D asks whether the singles can be read and composed at all.
  * `g_wt`, `headroom` -- per-domain MEASURED stability, not sequence.
  * `d3`, `burial_a`, `burial_b` -- structure. Reported separately as `atom_probe_struct`, an upper
    bound on the extraction, never as the registered `atom_probe`. Section 13's lesson is that a
    geometric feature set cannot be ablated cleanly, so geometry stays out of the headline contrast.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dnaharness.bm.families.addcomp import common as G
from dnaharness.bm.families.addcomp import esm_atoms as E
from dnaharness.bm.families.addcomp import step0 as S0
from dnaharness.bm.leaf_eval import cluster_boot

AA = "ACDEFGHIKLMNPQRSTVWY"
CODE = {a: i for i, a in enumerate(AA)}
VOL = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
       "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
       "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}
CHG = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.5}
CTX = 4          # +/- window for the local sequence context (a burial proxy without a structure)

# One substitution's sequence-derivable features. The atom probe's whole input.
ATOM_FEATS = ("pos_rel", "pos_term", "dom_len", "wt_code", "mt_code",
              "hyd_wt", "hyd_mt", "d_hyd", "vol_wt", "vol_mt", "d_vol",
              "chg_wt", "chg_mt", "d_chg", "ctx_hyd", "ctx_hyd_frac", "gp_wt", "gp_mt")
STRUCT_FEATS = ("burial", "d3")      # the diagnostic upper bound, never the registered metric

# Aggregate per-candidate features for the fitted single-feature shortcuts.
SHORTCUT_FEATS = ("d_hyd_sum", "d_vol_sum", "ctx_hyd_sum", "pos_term_sum", "seq_sep", "gp_sum")

# The ESM2 site store, loaded once and shared. `atom_features` needs it on every call, and it is
# read-only keyed data, so a module cache is simpler than threading it through every signature.
# When it is absent the atom probe falls back to hand features alone -- which measured 0.538, below
# the registered bar -- so `measure()` records which feature set produced a number and the gate's
# own precondition reports the shortfall rather than letting a weak probe look like a finding.
_STORE: Optional[dict] = None
_STORE_LOADED = False


def store() -> Optional[dict]:
    global _STORE, _STORE_LOADED
    if not _STORE_LOADED:
        _STORE, _STORE_LOADED = E.load(), True
    return _STORE


def atom_feature_names() -> Tuple[str, ...]:
    return tuple(ATOM_FEATS) + (tuple(E.FEATS) if store() is not None else ())


# ---- features -------------------------------------------------------------------------------------

def atom_features(t: dict, which: str) -> Dict[str, float]:
    """Sequence-derivable features of substitution `which` ('a' or 'b') of triple `t`."""
    pos, wt, mt = t[f"pos_{which}"], t[f"wt_{which}"], t[f"mt_{which}"]
    seq, n = t["seq"], t["dom_len"]
    i = pos - 1                                       # positions are 1-based in the corpus
    lo, hi = max(0, i - CTX), min(len(seq), i + CTX + 1)
    win = [c for j, c in enumerate(seq[lo:hi], start=lo) if j != i and c in G.KD]
    return {
        "pos_rel": pos / max(n, 1),
        "pos_term": min(pos, n - pos) / max(n, 1),
        "dom_len": float(n),
        "wt_code": float(CODE.get(wt, -1)), "mt_code": float(CODE.get(mt, -1)),
        "hyd_wt": G.KD.get(wt, 0.0), "hyd_mt": G.KD.get(mt, 0.0),
        "d_hyd": G.KD.get(wt, 0.0) - G.KD.get(mt, 0.0),
        "vol_wt": VOL.get(wt, 130.0), "vol_mt": VOL.get(mt, 130.0),
        "d_vol": VOL.get(wt, 130.0) - VOL.get(mt, 130.0),
        "chg_wt": CHG.get(wt, 0.0), "chg_mt": CHG.get(mt, 0.0),
        "d_chg": CHG.get(wt, 0.0) - CHG.get(mt, 0.0),
        "ctx_hyd": float(np.mean([G.KD[c] for c in win])) if win else 0.0,
        "ctx_hyd_frac": float(np.mean([G.KD[c] > 0 for c in win])) if win else 0.0,
        "gp_wt": float(wt in "GP"), "gp_mt": float(mt in "GP"),
        # structure, for the diagnostic bound only
        "burial": float(t[f"burial_{which}"]), "d3": float(t["d3"]),
        # ESM2 masked-marginals; NaN when the store is absent or the site is missing, which
        # HistGradientBoosting handles natively rather than treating as a neutral substitution.
        **E.features(store(), t["domain"], pos, wt, mt),
    }


def candidate_features(t: dict) -> Dict[str, float]:
    """A DOUBLE's features: both substitutions' atom features plus their separation.

    Keys are suffixed `_a` / `_b` in the order the two substitutions appear in the corpus, which is
    position order. That ordering is a property of the data rather than of the item, so it carries no
    information about which candidate is gold.
    """
    fa, fb = atom_features(t, "a"), atom_features(t, "b")
    out = {f"{k}_a": v for k, v in fa.items()}
    out.update({f"{k}_b": v for k, v in fb.items()})
    out["seq_sep"] = float(t["seq_sep"])
    for k in ("d_hyd", "d_vol", "ctx_hyd", "pos_term"):
        out[f"{k}_sum"] = fa[k] + fb[k]
    out["gp_sum"] = fa["gp_wt"] + fa["gp_mt"] + fb["gp_wt"] + fb["gp_mt"]
    return out


def _X(rows: Sequence[dict], keys: Sequence[str]) -> np.ndarray:
    return np.asarray([[r[k] for k in keys] for r in rows], dtype=float)


# ---- rows -----------------------------------------------------------------------------------------

def atom_rows(triples: Sequence[dict]) -> List[dict]:
    """One row per DISTINCT (domain, substitution) with its measured single ddG and its features.

    Deduplicated: a single appears in every double that uses it, and counting it once per double
    would weight the probe's training set by how often the library reused a position and would
    inflate any held-out accuracy computed over it.
    """
    seen, out = set(), []
    for t in triples:
        for which in ("a", "b"):
            key = (t["domain"], t[f"sub_{which}"])
            if key in seen:
                continue
            seen.add(key)
            r = atom_features(t, which)
            r.update({"domain": t["domain"], "sub": t[f"sub_{which}"], "ddg": t[f"ddg_{which}"]})
            out.append(r)
    return out


def _bal_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy over a binary label, so a constant answer scores 0.5 under any class skew.
    The same reason `bm/leaf_eval.py` reports balanced accuracy: the leaf label rate is not 0.5."""
    out = []
    for c in (False, True):
        m = y_true == c
        if m.sum():
            out.append(float((y_pred[m] == c).mean()))
    return float(np.mean(out)) if len(out) == 2 else float("nan")


# ---- the three routes -----------------------------------------------------------------------------

def _gbr(X: np.ndarray, y: np.ndarray, seed: int = G.SEED):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6,
                                      random_state=seed)
    m.fit(X, y)
    return m


def fit_atom_probe(train: Sequence[dict], feats: Optional[Sequence[str]] = None):
    feats = atom_feature_names() if feats is None else feats
    """Predict a SINGLE substitution's ddG from its own sequence features. R's only ingredient."""
    return _gbr(_X(train, feats), np.asarray([r["ddg"] for r in train], float))


def atom_probe_metrics(probe, train: Sequence[dict], held: Sequence[dict],
                       feats: Optional[Sequence[str]] = None) -> dict:
    """How well a single substitution's effect is read on held-out domains.

    Binarised at the TRAIN median, never the held-out median: a threshold fit on the eval set would
    make the balanced accuracy partly a measurement of the eval set's own distribution.
    """
    from scipy.stats import spearmanr
    feats = atom_feature_names() if feats is None else feats
    thr = float(np.median([r["ddg"] for r in train]))
    yt = np.asarray([r["ddg"] for r in held], float)
    yp = probe.predict(_X(held, feats))
    rho = spearmanr(yt, yp).statistic if len(yt) > 2 else float("nan")
    return {"bal_acc": _bal_acc(yt > thr, yp > thr), "spearman": float(rho),
            "threshold": thr, "n_train": len(train), "n_held": len(held)}


def fit_flat(train_items: Sequence[dict], feats: Sequence[str]):
    """W: predict the DOUBLE's measured ddG from both substitutions' features.

    Fit on each training ITEM's two candidates (deduplicated by the double's identity), so W and R
    draw on the same training clusters. W sees the two substitutions jointly and may learn coupling.
    """
    seen, rows, y = set(), [], []
    for it in train_items:
        for side in ("a", "b"):
            t = it[side]
            key = (t["domain"], t["mut"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(candidate_features(t))
            y.append(t["ddg_d"])
    return _gbr(_X(rows, feats), np.asarray(y, float)), len(rows)


def _decide(items: Sequence[dict], score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    """Per-item correctness under "the larger predicted effect is more destabilising"; a tie is 0.5,
    matching the suite's unmapped=0.5 convention so an undecided route reads as chance, not as wrong."""
    out = np.empty(len(items), float)
    for n, it in enumerate(items):
        gold = S0.gold_more_destabilising(it)
        if score_a[n] == score_b[n]:
            out[n] = 0.5
        else:
            out[n] = float(("a" if score_a[n] > score_b[n] else "b") == gold)
    return out


def route_scores(items: Sequence[dict], probe, flat, feats: Sequence[str],
                 atom_feats: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Per-item correctness vectors for every route, on the same items and in the same order."""
    atom_feats = atom_feature_names() if atom_feats is None else atom_feats
    fa = [candidate_features(it["a"]) for it in items]
    fb = [candidate_features(it["b"]) for it in items]

    def composed(side: str) -> np.ndarray:
        # Predict each of the candidate's TWO substitutions separately, then sum: the law as a harness.
        per = [probe.predict(_X([atom_features(it[side], w) for it in items], atom_feats))
               for w in ("a", "b")]
        return per[0] + per[1]

    out = {
        "R": _decide(items, composed("a"), composed("b")),
        "W": _decide(items, flat.predict(_X(fa, feats)), flat.predict(_X(fb, feats))),
        "O": _decide(items, np.asarray([it["a"]["add"] for it in items]),
                     np.asarray([it["b"]["add"] for it in items])),
    }
    return out


def fit_shortcuts(train_items: Sequence[dict], items: Sequence[dict]) -> Dict[str, np.ndarray]:
    """S: one fitted probe per aggregate feature. Fitted rather than sign rules, so the direction is
    learned from the training clusters instead of assumed -- step 0 screened the unfitted versions."""
    out = {}
    for f in SHORTCUT_FEATS:
        m, _ = fit_flat(train_items, [f])
        out[f] = _decide(items,
                         m.predict(_X([candidate_features(it["a"]) for it in items], [f])),
                         m.predict(_X([candidate_features(it["b"]) for it in items], [f])))
    return out


# ---- clustered inference ---------------------------------------------------------------------------

def naive_route(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The better naive ROUTE's correctness vector -- never the per-item maximum of the two.

    Taking `np.maximum(w, s)` would be an oracle that picks whichever route happened to be right on
    each item, which no model has access to and which would make `harness_premium` almost impossible
    to clear. The naive baseline is the stronger of two strategies, chosen once.
    """
    return w if float(np.mean(w)) >= float(np.mean(s)) else s


def _groups(items: Sequence[dict], split: dict, vectors: Dict[str, np.ndarray]) -> List[list]:
    """Items grouped by held-out cluster, each row carrying every route's correctness for that item.

    Clustering by domain cluster, not by item: domains within a cluster share homology, so i.i.d.
    resampling would understate every CI -- the same correction `leaf_eval` applies to leaves that
    share a composite item.
    """
    by: Dict[str, list] = {}
    for n, it in enumerate(items):
        by.setdefault(S0.cluster_of(split, it["domain"]), []).append(
            {k: v[n] for k, v in vectors.items()})
    return [by[k] for k in sorted(by)]


def _boot(groups: List[list], stat, seed: int = G.SEED) -> Tuple[float, float, float]:
    return cluster_boot(lambda idxs: stat([r for i in idxs for r in groups[i]]), groups, seed=seed)


def _mean(key: str):
    return lambda rows: float(np.mean([r[key] for r in rows])) if rows else float("nan")


def _diff(key: str, other: str):
    def f(rows):
        if not rows:
            return float("nan")
        return float(np.mean([r[key] for r in rows]) - np.mean([r[other] for r in rows]))
    return f


# ---- the probe-stage gate ---------------------------------------------------------------------------

def measure(split_name: str = G.GATE_SPLIT, cap: Optional[int] = None) -> dict:
    triples = S0.load_triples()
    split = S0.load_split()
    pool = S0.pools(triples, split)
    train_items = S0.items_for("pairs-id", pool)
    items = S0.items_for(split_name, pool, cap=cap)

    # The atom probe trains on TRAINING-cluster singles and is scored on the eval split's own.
    train_atoms = atom_rows(pool["pairs-id"])
    held_atoms = atom_rows(pool[G.DERIVED.get(split_name, split_name)])
    af = atom_feature_names()
    probe = fit_atom_probe(train_atoms, af)
    ap = atom_probe_metrics(probe, train_atoms, held_atoms, af)
    with_struct = af + STRUCT_FEATS
    probe_s = fit_atom_probe(train_atoms, with_struct)
    ap_struct = atom_probe_metrics(probe_s, train_atoms, held_atoms, with_struct)

    # W sees exactly what R sees, for both substitutions. That identity is the whole contrast, so the
    # pair feature list is derived from the atom list rather than written out again.
    pair_feats = [f"{k}_{s}" for k in af for s in ("a", "b")] + ["seq_sep"]
    flat, n_flat = fit_flat(train_items, pair_feats)
    vec = route_scores(items, probe, flat, pair_feats, af)
    vec.update({f"S:{k}": v for k, v in fit_shortcuts(train_items, items).items()})

    # S is the best shortcut; the premium is measured against max(W, S) on the SAME items.
    sc = {k[2:]: float(np.mean(v)) for k, v in vec.items() if k.startswith("S:")}
    best = max(sc, key=sc.get)
    vec["S"] = vec[f"S:{best}"]
    vec["N"] = naive_route(vec["W"], vec["S"])

    groups = _groups(items, split, vec)
    acc = {k: _boot(groups, _mean(k)) for k in ("R", "W", "S", "O", "N")}
    premium = _boot(groups, _diff("R", "N"))
    r_minus_w = _boot(groups, _diff("R", "W"))

    return {
        "split": split_name, "n_items": len(items), "n_train_items": len(train_items),
        "atom_features": list(af), "esm_store": store() is not None,
        "n_clusters": len(groups), "n_flat_rows": n_flat,
        "atom_probe": ap, "atom_probe_struct": ap_struct,
        "acc": {k: {"point": v[0], "lo": v[1], "hi": v[2]} for k, v in acc.items()},
        "naive_route": "W" if acc["W"][0] >= acc["S"][0] else f"S:{best}",
        "shortcuts": sc, "best_shortcut": best,
        "harness_premium": {"point": premium[0], "lo": premium[1], "hi": premium[2]},
        # The LARGEST premium this split could ever yield: the oracle is what a perfect atom probe
        # scores, so `oracle - naive` bounds `harness_premium` from above. Derived, not a threshold --
        # it is arithmetic over numbers already reported, and it says immediately whether a split can
        # clear `harness_premium_min` at all or is asking for something impossible.
        "premium_ceiling": acc["O"][0] - max(acc["W"][0], acc["S"][0]),
        "r_minus_w": {"point": r_minus_w[0], "lo": r_minus_w[1], "hi": r_minus_w[2]},
        "equal_k": float(np.mean(S0._acc(items, S0.STRATEGIES["more_substitutions"]))),
        "gold_at_pos0": float(np.mean([it["gold_first"] for it in items])),
    }


def checks(m: dict) -> List[Tuple[str, Optional[bool], str]]:
    """Every registered threshold, with `None` for the ones this stage cannot reach."""
    g, acc, hp = G.GATE, m["acc"], m["harness_premium"]
    naive = max(acc["W"]["point"], acc["S"]["point"])
    out = [
        ("atoms readable from sequence", m["atom_probe"]["bal_acc"] >= g["atom_probe_min"],
         f"{m['atom_probe']['bal_acc']:.3f} >= {g['atom_probe_min']}"),
        ("law answers the item", acc["O"]["point"] >= g["additive_oracle_min"],
         f"{acc['O']['point']:.3f} >= {g['additive_oracle_min']}"),
        ("equal k (code check)", abs(m["equal_k"] - 0.5) <= g["equal_k_tol"],
         f"|{m['equal_k']:.3f} - 0.5| <= {g['equal_k_tol']}"),
        ("gold position balance", abs(m["gold_at_pos0"] - 0.5) <= g["balance_tol"],
         f"|{m['gold_at_pos0']:.3f} - 0.5| <= {g['balance_tol']}"),
        ("harness premium", hp["point"] >= g["harness_premium_min"] and hp["lo"] > 0,
         f"{hp['point']:+.3f} [{hp['lo']:+.3f}, {hp['hi']:+.3f}] >= {g['harness_premium_min']}, lo > 0"),
        ("naive headroom", naive <= g["naive_headroom_max"],
         f"{naive:.3f} <= {g['naive_headroom_max']} ({m['naive_route']})"),
        ("fitted shortcuts", max(m["shortcuts"].values()) <= g["shortcut_max"],
         f"{max(m['shortcuts'].values()):.3f} <= {g['shortcut_max']} ({m['best_shortcut']})"),
        ("usable items", m["n_items"] >= g["n_min"], f"{m['n_items']:,} >= {g['n_min']:,}"),
        ("held-out clusters", m["n_clusters"] >= g["min_clusters"],
         f"{m['n_clusters']} >= {g['min_clusters']}"),
        ("sequence removed -> chance", None, f"needs a model arm (no_bio_max {g['no_bio_max']})"),
    ]
    return out


def verdict(m: dict) -> str:
    cs = checks(m)
    if m["atom_probe"]["bal_acc"] < G.GATE["atom_probe_min"]:
        # Registered precondition: without readable atoms nothing downstream is interpretable as a
        # reasoning result, so this is a method failure and never a finding about composition.
        return "INCONCLUSIVE"
    if any(ok is False for _, ok, _ in cs):
        return "NO-GO"
    return "GO" if all(ok for _, ok, _ in cs if ok is not None) else "INCONCLUSIVE"


def render(m: dict) -> str:
    cs = checks(m)
    w = max(len(l) for l, _, _ in cs)
    L = [f"[gate] addcomp {m['split']}   {m['n_items']:,} items / {m['n_clusters']} clusters   "
         f"train {m['n_train_items']:,} items, {m['n_flat_rows']:,} doubles, "
         f"{m['atom_probe']['n_train']:,} singles",
         f"  atom features: {'hand + ESM2 masked-marginal' if m['esm_store'] else 'HAND ONLY (no ESM store)'}"
         f"  [{len(m['atom_features'])} features]",
         f"  atom probe (sequence) bal {m['atom_probe']['bal_acc']:.3f}  "
         f"rho {m['atom_probe']['spearman']:.3f}   "
         f"| + structure bal {m['atom_probe_struct']['bal_acc']:.3f} "
         f"rho {m['atom_probe_struct']['spearman']:.3f}  (diagnostic)"]
    for k, lab in (("O", "O  oracle (true singles)"), ("R", "R  decompose-and-sum"),
                   ("W", "W  flat end-to-end"), ("S", "S  best fitted shortcut")):
        a = m["acc"][k]
        L.append(f"  {lab:<26} {a['point']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]")
    L.append("  shortcuts: " + "  ".join(f"{k}={v:.3f}" for k, v in sorted(
        m["shortcuts"].items(), key=lambda kv: -kv[1])))
    pc = m.get("premium_ceiling")
    if pc is not None:
        L.append(f"  premium CEILING (oracle - naive) {pc:+.3f}"
                 + ("" if pc >= G.GATE["harness_premium_min"] else
                    f"   <-- below {G.GATE['harness_premium_min']}: unreachable even with a PERFECT "
                    f"atom probe"))
    L.append("  === pre-registered gate ===")
    for label, ok, detail in cs:
        L.append(f"    {label:<{w}}  {detail:<58}  "
                 f"{'PASS' if ok else 'DEFERRED' if ok is None else 'FAIL'}")
    L.append(f"    VERDICT: {verdict(m)}")
    return "\n".join(L)


def power_curve(split_name: str = G.GATE_SPLIT, rhos: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5,
                                                                            0.6, 0.7, 0.8, 0.9, 1.0),
                reps: int = 20, seed: int = G.SEED, shared: float = 0.90) -> dict:
    """How good must the atom probe be before `harness_premium` can clear its bar?

    Needs no model and no fitting. For each target correlation r with the TRUE single ddG, corrupt the
    true singles with Gaussian noise scaled to achieve that correlation
    (sigma_n = sigma * sqrt(1/r^2 - 1)), sum per candidate, and score the item.

    `shared` is the fraction of the error VARIANCE that is common to a whole domain, and getting it
    wrong is how this analysis first produced a wrong answer. The first version used `shared = 0`
    (independent error per substitution) and concluded that the atom probe needed Spearman >= 0.87,
    which would have put the premium out of reach for any realistic extractor. The ESM2 probe then
    measured rho 0.306 and scored R = 0.650, where that curve predicted ~0.555.

    The reason is a property of the item, not of the probe: both candidates come from the SAME
    domain, so any domain-level component of the extraction error appears on both sides of the
    comparison and cancels. A real regressor's error is overwhelmingly domain-level -- at
    `shared = 0.90` this curve reproduces the observed point (rho 0.305 -> R 0.648 against a measured
    0.650), while at `shared = 0` it is pessimistic by roughly 0.1 in accuracy.

    So the default is 0.90, calibrated against the measured ESM point, and the independent case is
    kept reachable for comparison. Any power claim from this function has to state which it used.
    """
    from scipy.stats import spearmanr
    triples = S0.load_triples()
    split = S0.load_split()
    pool = S0.pools(triples, split)
    items = S0.items_for(split_name, pool)
    truth = np.asarray([t[f"ddg_{w}"] for it in items for side in ("a", "b")
                        for t, w in ((it[side], "a"), (it[side], "b"))], float)
    sigma = float(np.std(truth))
    rng = np.random.default_rng(seed)
    out = []
    for r in rhos:
        scale = 0.0 if r >= 1.0 else sigma * float(np.sqrt(1.0 / r ** 2 - 1.0))
        s_sd, i_sd = scale * np.sqrt(shared), scale * np.sqrt(1.0 - shared)
        accs, rhos_hit = [], []
        for _ in range(reps):
            dom: Dict[str, float] = {}
            a_s, b_s, est = [], [], []
            for it in items:
                # One draw per DOMAIN, shared by both candidates: this is the component the
                # within-domain matched pair cancels, and omitting it is what made the first
                # version of this curve pessimistic.
                eps = dom.setdefault(it["domain"], float(rng.normal(0.0, s_sd)) if s_sd else 0.0)
                tot = []
                for side in ("a", "b"):
                    v = 0.0
                    for w in ("a", "b"):
                        e = eps + (float(rng.normal(0.0, i_sd)) if i_sd else 0.0)
                        v += it[side][f"ddg_{w}"] + e
                        est.append(it[side][f"ddg_{w}"] + e)
                    tot.append(v)
                a_s.append(tot[0])
                b_s.append(tot[1])
            accs.append(float(np.mean(_decide(items, np.asarray(a_s), np.asarray(b_s)))))
            est = np.asarray(est[:len(truth)])
            rhos_hit.append(1.0 if not scale else float(spearmanr(truth, est).statistic))
        out.append({"target_pearson": r, "spearman": float(np.mean(rhos_hit)),
                    "R_acc": float(np.mean(accs)), "R_sd": float(np.std(accs))})
    return {"split": split_name, "n_items": len(items), "sigma_ddg": sigma,
            "shared_error_fraction": shared, "curve": out}


def render_power(pc: dict, flat_acc: Optional[float] = None) -> str:
    need = G.GATE["harness_premium_min"]
    L = [f"[power] {pc['split']}  {pc['n_items']:,} items  sd(single ddG) = {pc['sigma_ddg']:.3f} "
         f"kcal/mol  domain-shared error fraction = {pc.get('shared_error_fraction', 0.0):.2f}",
         "  atom-probe quality -> what decompose-and-sum can score",
         f"  {'target r':>9} {'spearman':>9} {'R acc':>8} {'+/-':>6}" +
         (f" {'premium':>9}  verdict" if flat_acc is not None else "")]
    for row in pc["curve"]:
        line = (f"  {row['target_pearson']:>9.2f} {row['spearman']:>9.3f} "
                f"{row['R_acc']:>8.3f} {row['R_sd']:>6.3f}")
        if flat_acc is not None:
            prem = row["R_acc"] - flat_acc
            line += f" {prem:>+9.3f}  {'clears' if prem >= need else '-'}"
        L.append(line)
    if flat_acc is not None:
        hit = next((r for r in pc["curve"] if r["R_acc"] - flat_acc >= need), None)
        L.append(f"  the atom probe must reach Spearman >= "
                 f"{hit['spearman']:.2f} (target r {hit['target_pearson']:.2f}) for the premium to "
                 f"clear {need} against a flat route at {flat_acc:.3f}"
                 if hit else
                 f"  NO extraction quality clears {need} against a flat route at {flat_acc:.3f} -- "
                 f"even a perfect atom probe scores {pc['curve'][-1]['R_acc']:.3f}")
    return "\n".join(L)


def cmd_power(a) -> int:
    pc = power_curve(a.split, reps=a.reps, shared=a.shared)
    prev = G.RESULTS / f"gate.{a.split}.json"
    flat = None
    if prev.exists():
        d = json.loads(prev.read_text())
        flat = max(d["acc"]["W"]["point"], d["acc"]["S"]["point"])
    print(render_power(pc, flat))
    out = G.RESULTS / f"power.{a.split}.shared{a.shared:g}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**pc, "flat_acc": flat}, indent=2, sort_keys=True) + "\n")
    print(f"[power] -> {out}")
    return 0


def cmd_gate(a) -> int:
    m = measure(a.split, cap=a.cap)
    m["verdict"] = verdict(m)
    print(render(m))
    out = G.RESULTS / f"gate.{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2, sort_keys=True, default=float) + "\n")
    print(f"[gate] -> {out}")
    return G.EXIT[m["verdict"]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="measure the probe-stage gate and print the verdict")
    g.add_argument("--split", default=G.GATE_SPLIT, choices=list(G.EVAL_SPLITS))
    g.add_argument("--cap", type=int, default=None)
    w = sub.add_parser("power", help="R's accuracy as a function of atom-probe quality (no model)")
    w.add_argument("--split", default=G.GATE_SPLIT, choices=list(G.EVAL_SPLITS))
    w.add_argument("--reps", type=int, default=20)
    w.add_argument("--shared", type=float, default=0.90,
                   help="fraction of extraction-error VARIANCE common to a domain (calibrated "
                        "against the measured ESM point; 0 reproduces the superseded first curve)")
    a = ap.parse_args(argv)
    for p in (G.TRIPLES, G.SPLIT):
        if not p.exists():
            print(f"[gate] missing {p}", file=sys.stderr)
            return G.EXIT["INCONCLUSIVE"]
    return cmd_power(a) if a.cmd == "power" else cmd_gate(a)


if __name__ == "__main__":
    raise SystemExit(main())
