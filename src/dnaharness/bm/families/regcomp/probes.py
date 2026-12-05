"""Stage 3 of bm-regcomp: do ChatNT's own DNA features carry the activity facts, and does composing them need
reasoning? Gate metrics for configs/bm_gate.yaml v5. Runs in R/envs/bm-brp (sklearn).

    python -m dnaharness.bm.families.regcomp.probes all

Same instruments as family B (rulecomp/probes.py), for elements instead of proteins:
  per-cell-type probes  class-balanced logistic on `nt_final`, fit on TRAIN elements, scored on held-out EVAL
                        elements (none shares a 40-mer with any train element)
  oracle / ceiling      the true rule over true / probe-predicted facts
  flat MLP              [PCA(element A), PCA(element B), rule encoding], fit on the training distribution
                        (train-atoms + train-pairs). Applied to atoms, pairs-id and pairs-ood; undefined on a
                        triad (it never saw three elements), so chance by definition there
  rule-only / covariate the rule encoding alone; the rule encoding plus each element's GC content (all
                        elements are 230 bp, so GC is the only sequence covariate)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm import nt_embed as NT                        # noqa: E402
from dnaharness.bm.families.regcomp import common as G         # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL        # noqa: E402

OUT = G.RESULTS / "v1"
ROLES = ("A", "B", "C")
OPS4 = ("and", "or", "xor", "atom")


def rule_encoding(rule) -> np.ndarray:
    """Per (entity, cell): (root-pos, root-neg, child-pos, child-neg), plus root and child operator one-hots."""
    slots = [f"{e}.{c}" for e in ROLES for c in G.CELLS]
    col = {s: i for i, s in enumerate(slots)}
    v = np.zeros(len(slots) * 4 + 8, np.float32)

    def mark(t, level):
        p = t.prop if "." in t.prop else f"A.{t.prop}"
        v[col[p] * 4 + level * 2 + (1 if t.negated else 0)] = 1.0
    if isinstance(rule, RL.Atom):
        mark(RL.Term(rule.prop), 0)
        v[len(slots) * 4 + OPS4.index("atom")] = 1.0
        return v
    v[len(slots) * 4 + OPS4.index(rule.op)] = 1.0
    for c in rule.terms:
        if isinstance(c, RL.Term):
            mark(c, 0)
        else:
            v[len(slots) * 4 + 4 + OPS4.index(c.op)] = 1.0
            for t in c.terms:
                mark(t, 1)
    return v


def _clf():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))


def _mlp(seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                         early_stopping=True, max_iter=300, random_state=seed))


def _triad_cv(items, row, Z, gc, folds: int = 5):
    from sklearn.model_selection import GroupKFold
    E, Rr, Cc, y, g = [], [], [], [], []
    for it in items:
        ks = it["elements"]
        r = rule_encoding(RL.parse_rule(it["rule_id"]))
        E.append(np.concatenate([Z[row[k]] for k in ks] + [r]))
        Rr.append(r)
        Cc.append(np.concatenate([[gc(k) for k in ks], r]))
        y.append(it["answer"] == "accept")
        g.append(it["unit"])
    y, g = np.array(y), np.array(g)
    out = {}
    for key, X in (("flat_mlp_cv", E), ("rule_text_leak", Rr), ("covariate_leak", Cc)):
        X = np.array(X, np.float32)
        pred = np.zeros(len(y), bool)
        for k, (tr, te) in enumerate(GroupKFold(folds).split(X, y, g)):
            pred[te] = _mlp(G.SEED + 20 + k).fit(X[tr], y[tr]).predict(X[te])
        out[key] = float((pred == y).mean())
    out["cv_note"] = "grouped 5-fold CV within the split, groups = triads"
    return out


def cmd_all(a):
    from sklearn.decomposition import PCA
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    els = {e["key"]: e for e in map(json.loads, open(G.V1 / "elements.jsonl"))}
    ids, X = NT.load(G.EMB, "v1", "nt_final")
    row_by_emb = {k: i for i, k in enumerate(ids)}
    row = {k: row_by_emb[e["emb_key"]] for k, e in els.items() if e["emb_key"] in row_by_emb}
    train = [k for k, e in els.items() if e["side"] == "train" and k in row]
    evalk = [k for k, e in els.items() if e["side"] == "eval" and k in row]
    print(f"[regcomp] {len(row)} embedded elements ({len(train)} train, {len(evalk)} eval), dim {X.shape[1]}", flush=True)
    missing_eval = sum(1 for k, e in els.items() if e["side"] == "eval" and k not in row)
    if missing_eval:
        raise SystemExit(f"{missing_eval} eval elements lack embeddings; finish the NT pass first")

    per, proba = {}, {}
    for c in G.CELLS:
        trk = [k for k in train if els[k][f"fact_{c}"] is not None]
        evk = [k for k in evalk if els[k][f"fact_{c}"] is not None]
        ytr = np.array([els[k][f"fact_{c}"] for k in trk], bool)
        yev = np.array([els[k][f"fact_{c}"] for k in evk], bool)
        m = _clf().fit(X[[row[k] for k in trk]], ytr)
        p_all = m.predict_proba(X[[row[k] for k in evalk]])[:, 1]
        proba[c] = dict(zip(evalk, p_all.tolist()))
        pe = np.array([proba[c][k] for k in evk])
        per[c] = {"auroc": float(roc_auc_score(yev, pe)), "bal_acc": float(balanced_accuracy_score(yev, pe >= 0.5)),
                  "n_train": len(trk), "n_eval": len(evk)}
        print(f"[probe] {c:<6} AUROC {per[c]['auroc']:.3f}  bal-acc {per[c]['bal_acc']:.3f}  "
              f"(train {len(trk)}, eval {len(evk)})", flush=True)

    items = {s: [json.loads(l) for l in open(G.V1 / f"{s}.items.jsonl")] for s in G.SPLITS}
    meta = json.load(open(G.V1 / "split.json"))
    pca = PCA(n_components=128, random_state=G.SEED).fit(X[[row[k] for k in train[:30000]]])
    Z = pca.transform(X).astype(np.float32)
    zero = np.zeros(Z.shape[1], np.float32)

    def gc(k):
        s = els[k]["seq"]
        return (s.count("G") + s.count("C")) / max(1, len(s))

    def design(its, mode):
        rows, y = [], []
        for it in its:
            ks = it["elements"]
            if len(ks) > 2:
                continue
            r = rule_encoding(RL.parse_rule(it["rule_id"]))
            if mode == "emb":
                fa = Z[row[ks[0]]]
                fb = Z[row[ks[1]]] if len(ks) == 2 else zero
                rows.append(np.concatenate([fa, fb, r]))
            elif mode == "rule":
                rows.append(r)
            else:
                rows.append(np.concatenate([[gc(ks[0]), gc(ks[1]) if len(ks) == 2 else 0.0], r]))
            y.append(it["answer"] == "accept")
        return np.array(rows, np.float32), np.array(y, bool)
    train_items = items["train-atoms"] + items["train-pairs"]
    models = {mode: _mlp(G.SEED + i).fit(*design(train_items, mode)) for i, mode in enumerate(("emb", "rule", "cov"))}

    def facts(keys, src):
        out = {}
        for i, k in enumerate(keys):
            for c in G.CELLS:
                out[f"{ROLES[i]}.{c}"] = src(k, c)
        return out
    metrics = {}
    for s in G.EVAL_SPLITS:
        its = items[s]
        sm = meta["splits"][s]
        ok_oracle = ok_ceil = n = 0
        for it in its:
            rule = RL.parse_rule(it["rule_id"])
            truth = it["answer"] == "accept"
            tf = facts(it["elements"], lambda k, c: els[k][f"fact_{c}"])
            pf = facts(it["elements"], lambda k, c: proba[c][k] >= 0.5)
            ev = (lambda f: f[f"A.{rule.prop}"]) if isinstance(rule, RL.Atom) else rule.evaluate
            ok_oracle += int(ev(tf) is truth)
            ok_ceil += int(ev(pf) is truth)
            n += 1
        cells_used = sorted({(p.split(".", 1)[1] if "." in p else p) for it in its
                             for p in RL.parse_rule(it["rule_id"]).props})
        used = [per[c] for c in cells_used]
        m = {"split": s, "n": len(its), "answer_yes": sm["accept_rate"],
             "bio_probe": float(np.mean([u["bal_acc"] for u in used])),
             "perprop_auroc": float(np.mean([u["auroc"] for u in used])),
             "perprop_auroc_floor": float(np.min([u["auroc"] for u in used])),
             "oracle": ok_oracle / n, "ceiling": ok_ceil / n,
             "shortcut_excess": sm.get("shortcut_excess", 0.0), "shortcut": sm.get("shortcut"),
             "shortcut_analytic": sm.get("shortcut_analytic")}
        if s == "triads":
            # registered baseline: undefined on three elements (never in training), chance by definition; the
            # leak probes and a stricter interpolator are MEASURED by grouped CV within the split instead
            m.update(flat_mlp=0.5,
                     flat_mlp_note="trained on one- and two-element inputs; undefined on three, so chance by definition")
            m.update(_triad_cv(its, row, Z, gc))
        else:
            for mode, key in (("emb", "flat_mlp"), ("rule", "rule_text_leak"), ("cov", "covariate_leak")):
                Xe, ye = design(its, mode)
                m[key] = float((models[mode].predict(Xe) == ye).mean())
        m["composition_premium"] = m["ceiling"] - m["flat_mlp"]
        metrics[s] = m
        print(f"[regcomp] {s:<10} n={m['n']}  oracle {m['oracle']:.3f}  ceiling {m['ceiling']:.3f}  flat MLP "
              f"{m['flat_mlp']:.3f}  premium {m['composition_premium']:+.3f}  rule-only {m['rule_text_leak']:.3f}  "
              f"GC {m['covariate_leak']:.3f}  AUROC {m['perprop_auroc']:.3f} (floor {m['perprop_auroc_floor']:.3f})",
              flush=True)
        json.dump(m, open(OUT / f"metrics_{s}.json", "w"), indent=1)
    json.dump({"per_cell_type": per}, open(OUT / "probes_nt_final.json", "w"), indent=1)
    print(f"[regcomp] -> {OUT}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("all")
    a = ap.parse_args(argv)
    {"all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
