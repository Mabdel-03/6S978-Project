"""Stage 4 of bm-rulecomp (v3): does the biological input carry the facts, and does composing them need
reasoning? Every number here is a pre-registered gate metric (configs/bm_gate.yaml v3). Runs in
R/envs/bm-brp (sklearn).

    python -m dnaharness.bm.families.rulecomp.probes all     # probes, ceilings, baselines, gate inputs

  per-property probes   L2 logistic (class-balanced) on BioReason-Pro's own ESM3 layer-37 features,
                        fit on TRAIN proteins, scored on held-out EVAL proteins -- family-signature-
                        disjoint, so this is extraction on unseen families, not recall
  oracle                the true rule over the true property values: a check on our code (must be 1.0)
  ceiling               the true rule over PROBE-PREDICTED values: a perfect reasoner over an imperfect
                        extractor. If this is low the split measures extraction, not composition
  flat MLP              the interpolation baseline: an MLP on [embedding PCA, rule encoding], fit on the
                        TRAINING distribution (train-atoms + train-flat) and applied to each eval split.
                        It can represent AND and XOR, so if it transfers to held-out combinations the
                        family does not need reasoning. composition_premium = ceiling - flat MLP
  rule-only / covariate the leak probes: an MLP on the rule encoding alone, and on the rule encoding plus
                        protein covariates (coarse organism, length, InterPro count, annotation score,
                        reference count). Both must sit at chance: any function of the rule alone, or of
                        the protein's covariates alone, is uninformative by construction -- these check
                        whether their INTERACTION leaks

The flat MLP is not applied to `relational`: it is trained on single-protein inputs and has no defined
output on a pair, so its prediction there is chance by definition. That is stated, not hidden: the
relational premium is the ceiling over 0.5, and the split's real tests are its ceiling and shortcut.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm import esm3_embed as E                      # noqa: E402
from dnaharness.bm.families.rulecomp import common as G        # noqa: E402
from dnaharness.bm.families.rulecomp import corpus as C        # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL        # noqa: E402

OUT = G.RESULTS / "v3"
KEYS = [p.key for p in G.properties(1)]
ORGS = [label for _n, label in G.ORGANISM_GROUPS] + ["an organism"]
OPS4 = ("and", "or", "xor", "atom")


def load_features(feature: str = "raw_body_mean") -> Tuple[Dict[str, int], np.ndarray]:
    ids, X = E.load(G.FAM / "emb", "pool", feature)
    return {k: i for i, k in enumerate(ids)}, X


def rule_encoding(rule) -> np.ndarray:
    """A fixed-width encoding of any rule in the grammar: per property, (root-positive, root-negative,
    child-positive, child-negative), plus one-hot root and child operators. Atoms use the 'atom' slot.
    Deliberately flat: it carries WHICH facts and WHICH operators, not how to combine them."""
    v = np.zeros(len(KEYS) * 4 + 4 + 4, np.float32)
    col = {k: i for i, k in enumerate(KEYS)}

    def mark(term, level):
        prop = term.prop.split(".", 1)[-1]
        v[col[prop] * 4 + level * 2 + (1 if term.negated else 0)] = 1.0
    if isinstance(rule, RL.Atom):
        mark(RL.Term(rule.prop), 0)
        v[len(KEYS) * 4 + OPS4.index("atom")] = 1.0
        return v
    v[len(KEYS) * 4 + OPS4.index(rule.op)] = 1.0
    for c in rule.terms:
        if isinstance(c, RL.Term):
            mark(c, 0)
        else:
            v[len(KEYS) * 4 + 4 + OPS4.index(c.op)] = 1.0
            for t in c.terms:
                mark(t, 1)
    return v


def _clf(C: float = 0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def property_probes(row: Dict[str, int], X: np.ndarray, train: List[str], evalp: List[str],
                    pbp: Dict[str, dict]) -> Dict[str, object]:
    """One probe per property; returns per-property metrics and P(property) for every eval protein."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    out, proba = {}, {}
    tr = [a for a in train if a in row]
    ev = [a for a in evalp if a in row]
    for k in KEYS:
        trk = [a for a in tr if pbp[a][k] is not None]
        evk = [a for a in ev if pbp[a][k] is not None]
        ytr = np.array([pbp[a][k] for a in trk], bool)
        yev = np.array([pbp[a][k] for a in evk], bool)
        if ytr.sum() < 20 or (~ytr).sum() < 20 or yev.sum() < 5 or (~yev).sum() < 5:
            out[k] = {"auroc": float("nan"), "bal_acc": float("nan"), "n_eval": len(evk)}
            continue
        m = _clf().fit(X[[row[a] for a in trk]], ytr)
        p = m.predict_proba(X[[row[a] for a in ev]])[:, 1]
        proba[k] = dict(zip(ev, p.tolist()))
        pk = np.array([proba[k][a] for a in evk])
        out[k] = {"auroc": float(roc_auc_score(yev, pk)), "bal_acc": float(balanced_accuracy_score(yev, pk >= 0.5)),
                  "n_train": len(trk), "n_eval": len(evk), "eval_pos": int(yev.sum())}
        print(f"[probe] {k:<14} AUROC {out[k]['auroc']:.3f}  bal-acc {out[k]['bal_acc']:.3f}  "
              f"(train {len(trk)}, eval {len(evk)}, eval+ {int(yev.sum())})", flush=True)
    return {"per_property": out, "proba": proba}


def _unit_values(unit: str, src: Dict[str, Dict[str, float]], threshold: float = 0.5):
    """Thresholded per-property values of a unit ('acc' or 'accA+accB') from a {prop: {acc: p}} map."""
    if "+" in unit:
        a, b = unit.split("+")
        return {**{f"A.{k}": src[k][a] >= threshold for k in src}, **{f"B.{k}": src[k][b] >= threshold for k in src}}
    return {k: src[k][unit] >= threshold for k in src}


def ceilings(split: str, items: List[dict], pbp: Dict[str, dict], proba, records: List[dict] = None) -> Dict[str, float]:
    oracle_ok = ceil_ok = n = 0
    per_op: Dict[str, List[int]] = {}
    for it in items:
        rule = RL.parse_rule(it["rule_id"])
        truth = it["answer"] == "accept"
        if "+" in it["unit"]:
            a, b = it["unit"].split("+")
            tv = {**{f"A.{k}": pbp[a][k] for k in KEYS}, **{f"B.{k}": pbp[b][k] for k in KEYS}}
        else:
            tv = pbp[it["unit"]]
        oracle_ok += int(rule.evaluate(tv) is truth)
        try:
            pv = _unit_values(it["unit"], proba)
            c = int(rule.evaluate(pv) is truth)
        except KeyError:
            continue
        ceil_ok += c
        n += 1
        per_op.setdefault(rule.op if not isinstance(rule, RL.Atom) else "atom", []).append(c)
        if records is not None:
            records.append({"rule_id": it["rule_id"], "unit": it["unit"], "truth": truth, "ceiling_ok": bool(c),
                            "op": "atom" if isinstance(rule, RL.Atom) else rule.op, "depth": rule.depth,
                            "shape": _shape(rule)})
    return {"oracle": oracle_ok / len(items), "ceiling": ceil_ok / max(n, 1), "n_ceiling": n,
            "ceiling_by_op": {k: float(np.mean(v)) for k, v in per_op.items()}}


def _shape(rule) -> str:
    """The operator skeleton, negations and properties removed: e.g. 'and(.,xor(.,.))'."""
    if isinstance(rule, RL.Atom):
        return "atom"
    return f"{rule.op}(" + ",".join("." if isinstance(c, RL.Term) else _shape(c) for c in rule.terms) + ")"


def _design(items, row, Z, extra=None):
    """[embedding PCA of protein_a, rule encoding] for single-protein items."""
    rows, y, keep = [], [], []
    for i, it in enumerate(items):
        acc = it["protein_a"]
        if acc not in row or "+" in it["unit"]:
            continue
        r = rule_encoding(RL.parse_rule(it["rule_id"]))
        parts = [Z[row[acc]], r] if extra is None else [extra(it), r]
        rows.append(np.concatenate(parts))
        y.append(it["answer"] == "accept")
        keep.append(i)
    return np.array(rows, np.float32), np.array(y, bool), keep


def _mlp(seed: int = 0):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                         early_stopping=True, max_iter=300, random_state=seed))


def _relational_cv(items, row, Z, pool, covariates, folds: int = 5) -> Dict[str, float]:
    """Grouped (by dyad) cross-validated MLPs WITHIN the relational split: interpolation with relational
    training data, the rule alone, and the rule with both proteins' covariates."""
    from sklearn.model_selection import GroupKFold
    rows_e, rows_r, rows_c, y, g = [], [], [], [], []
    for it in items:
        a, b = it["protein_a"], it.get("protein_b")
        if a not in row or b not in row:
            continue
        r = rule_encoding(RL.parse_rule(it["rule_id"]))
        rows_e.append(np.concatenate([Z[row[a]], Z[row[b]], r]))
        rows_r.append(r)
        rows_c.append(np.concatenate([covariates({"protein_a": a}), covariates({"protein_a": b}), r]))
        y.append(it["answer"] == "accept")
        g.append(it["unit"])
    y, g = np.array(y), np.array(g)
    out = {}
    for key, X in (("flat_mlp_cv", rows_e), ("rule_text_leak", rows_r), ("covariate_leak", rows_c)):
        X = np.array(X, np.float32)
        pred = np.zeros(len(y), bool)
        for k, (tr, te) in enumerate(GroupKFold(folds).split(X, y, g)):
            pred[te] = _mlp(G.SEED + 20 + k).fit(X[tr], y[tr]).predict(X[te])
        out[key] = float((pred == y).mean())
    out["cv_note"] = "grouped 5-fold CV within the split, groups = dyads"
    return out


def cmd_all(a):
    from sklearn.decomposition import PCA
    from dnaharness.bm.families.rulecomp import build_data as B
    OUT.mkdir(parents=True, exist_ok=True)
    sp = json.load(open(C.V3 / "splits.json"))
    df = B.load_props(1)
    pbp = B.props_by_protein(df, KEYS)
    pool = {p["accession"]: p for p in map(json.loads, open(G.POOL))}
    row, X = load_features(a.feature)
    print(f"[probes] {len(row)} embedded proteins, feature {a.feature} dim {X.shape[1]}", flush=True)
    missing = [x for x in sp["eval_proteins"] if x not in row]
    if missing:
        raise SystemExit(f"{len(missing)} eval proteins lack embeddings; finish the ESM3 pass first")

    pr = property_probes(row, X, sp["train_proteins"], sp["eval_proteins"], pbp)
    per = pr["per_property"]
    aurocs = [v["auroc"] for v in per.values() if v["auroc"] == v["auroc"]]
    bals = [v["bal_acc"] for v in per.values() if v["bal_acc"] == v["bal_acc"]]

    items = {s: [json.loads(l) for l in open(C.V3 / f"{s}.items.jsonl")] for s in C.SPLITS}
    pca = PCA(n_components=256, random_state=G.SEED).fit(X[[row[x] for x in sp["train_proteins"][:20000] if x in row]])
    Z = pca.transform(X).astype(np.float32)

    train_items = items["train-atoms"] + items["train-flat"]
    Xtr, ytr, _ = _design(train_items, row, Z)
    flat = _mlp(G.SEED).fit(Xtr, ytr)
    print(f"[probes] flat MLP fit on {len(ytr)} training items (train-atoms + train-flat)", flush=True)

    def rule_only(it):
        return np.zeros(0, np.float32)

    def covariates(it):
        p = pool[it["protein_a"]]
        org = np.zeros(len(ORGS), np.float32)
        org[ORGS.index(p["coarse_organism"]) if p["coarse_organism"] in ORGS else -1] = 1.0
        score = float(str(p.get("annotation_score") or "0").split()[0] or 0)
        return np.concatenate([org, np.array([np.log1p(p["length"]), p["n_interpro"], score,
                                              np.log1p(p["n_refs"])], np.float32)])
    Xr, yr, _ = _design(train_items, row, Z, extra=rule_only)
    rule_mlp = _mlp(G.SEED + 1).fit(Xr, yr)
    Xc, yc, _ = _design(train_items, row, Z, extra=covariates)
    cov_mlp = _mlp(G.SEED + 2).fit(Xc, yc)

    metrics = {}
    for s in C.EVAL_SPLITS:
        its = items[s]
        meta = json.load(open(C.V3 / f"{s}.meta.json"))
        rel_props = sorted({p.split(".", 1)[-1] for it in its for p in RL.parse_rule(it["rule_id"]).props})
        used = [per[k] for k in rel_props if per[k]["auroc"] == per[k]["auroc"]]
        m = {"split": s, "n": len(its), "answer_yes": meta["accept_rate"],
             "bio_probe": float(np.mean([u["bal_acc"] for u in used])),
             "perprop_auroc": float(np.mean([u["auroc"] for u in used])),
             "perprop_auroc_floor": float(np.min([u["auroc"] for u in used])),
             "shortcut_excess": meta["shortcut_excess"], "shortcut": meta["shortcut"]["ceiling"],
             "shortcut_analytic": meta["shortcut"]["analytic"]}
        recs: List[dict] = []
        m.update(ceilings(s, its, pbp, pr["proba"], recs))
        if s == "relational":
            # The registered interpolation baseline is fit on the TRAINING distribution, which holds no pair, so
            # on a pair it is undefined: chance by definition. Reported separately, and stricter: the same MLP
            # fit by grouped cross-validation WITHIN this split, i.e. an interpolator that HAS seen relational
            # items (on other proteins). The leak probes are measured the same way rather than assumed.
            m["flat_mlp"] = 0.5
            m["flat_mlp_note"] = "trained on single-protein inputs; undefined on a pair, so chance by definition"
            m.update(_relational_cv(its, row, Z, pool, covariates))
        else:
            Xe, ye, keep = _design(its, row, Z)
            hit = flat.predict(Xe) == ye
            m["flat_mlp"] = float(hit.mean())
            ops = [RL.parse_rule(its[i]["rule_id"]) for i in keep]
            by = {}
            for r, h in zip(ops, hit):
                by.setdefault("atom" if isinstance(r, RL.Atom) else r.op, []).append(bool(h))
            m["flat_mlp_by_op"] = {k: float(np.mean(v)) for k, v in by.items()}
            m["n_by_op"] = {k: len(v) for k, v in by.items()}
            flat_hit = {(its[i]["rule_id"], its[i]["unit"]): bool(h) for i, h in zip(keep, hit)}
            for r in recs:
                r["flat_ok"] = flat_hit.get((r["rule_id"], r["unit"]))
            Xre, yre, _ = _design(its, row, Z, extra=rule_only)
            m["rule_text_leak"] = float((rule_mlp.predict(Xre) == yre).mean())
            Xce, yce, _ = _design(its, row, Z, extra=covariates)
            m["covariate_leak"] = float((cov_mlp.predict(Xce) == yce).mean())
        m["composition_premium"] = m["ceiling"] - m["flat_mlp"]
        import pandas as pd
        pd.DataFrame(recs).to_parquet(OUT / f"items_{s}.parquet")
        metrics[s] = m
        print(f"[probes] {s:<11} n={m['n']}  oracle {m['oracle']:.3f}  ceiling {m['ceiling']:.3f}  "
              f"flat MLP {m['flat_mlp']:.3f}  premium {m['composition_premium']:+.3f}  "
              f"rule-only {m['rule_text_leak']:.3f}  covariates {m['covariate_leak']:.3f}  "
              f"perprop AUROC {m['perprop_auroc']:.3f} (floor {m['perprop_auroc_floor']:.3f})", flush=True)
        json.dump(m, open(OUT / f"metrics_{s}.json", "w"), indent=1)
    import pandas as pd
    pd.DataFrame(pr["proba"]).to_parquet(OUT / "proba_eval.parquet")
    json.dump({"feature": a.feature, "per_property": per, "pca_components": 256,
               "n_train_items_flat_mlp": int(len(ytr))}, open(OUT / f"probes_{a.feature}.json", "w"), indent=1)
    print(f"[probes] -> {OUT}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("all")
    s.add_argument("--feature", default="raw_body_mean", choices=E.FEATURES)
    a = ap.parse_args(argv)
    {"all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
