"""Leak audit for the VEP family (hard gate before any LLM run; lesson of BioReason's coding-VEP templates,
whose wording predicted the label at 100%).

For every source and text level (gene | chr | geom), on the agent-visible question text the adapter renders:
  structural   removing the declared fields (gene, chromosome, geometry text) from every rendered question
               leaves ONE identical template string (wording never varies with the row, so never with the label)
  statistical  logistic regression on one-hot(full rendered question string), train_pool -> eval, vs the same
               model on one-hot(declared-field tuple). Any wording that varies beyond the declared fields
               makes the text partition finer than the field partition; fail if
               balanced_acc(text) - balanced_acc(fields) > 0.02.
Reported, not gated: a TF-IDF (word 1-2 gram) text model -- the level's text-prior baseline for a model that
can share words across field values (e.g. the chromosome prior at the chr level; gene priors are ~0 on eval
because no eval gene occurs in train_pool).

    python -m dnaharness.analysis.vep_leak_audit        # serve env (sklearn); exit 1 on any failure
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from dnaharness.adapters.vep import adapter as A
from dnaharness.data.vep import build as B

MARGIN = 0.02
FIELDS = {"gene": ("gene", "chrom"), "chr": ("chrom",), "geom": ("chrom", "geom_class")}


def _bal_acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def _fit_eval(Xtr, ytr, Xte, yte) -> float:
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(ytr)) < 2:
        return _bal_acc(yte, np.full(len(yte), ytr[0]))
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return _bal_acc(yte, clf.predict(Xte))


def audit_level(man: pd.DataFrame, source: str, level: str) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder
    d = man[(man.source == source) & man.role.isin(["train_pool", "eval"])]
    text = d.apply(lambda r: A.question(r, level), axis=1)
    residual = set()
    for (_, r), t in zip(d.iterrows(), text):
        s = t
        for f in ("geom_text", "gene", "chrom"):                      # longest field first
            s = s.replace(str(r[f]), "<F>")
        residual.add(s)
    tr, te = (d.role == "train_pool").to_numpy(), (d.role == "eval").to_numpy()
    y = (d.label == "pathogenic").to_numpy().astype(int)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b[\w\-\.]+\b").fit(text[tr])
    acc_tfidf = _fit_eval(vec.transform(text[tr]), y[tr], vec.transform(text[te]), y[te])

    def onehot(frame):
        enc = OneHotEncoder(handle_unknown="ignore").fit(frame[tr])
        return _fit_eval(enc.transform(frame[tr]), y[tr], enc.transform(frame[te]), y[te])
    acc_text = onehot(text.to_frame("q").to_numpy())
    acc_fields = onehot(d[list(FIELDS[level])].astype(str).agg("|".join, axis=1).to_frame("f").to_numpy())
    structural = len(residual) == 1
    statistical = acc_text - acc_fields <= MARGIN
    return {"source": source, "level": level, "n_train": int(tr.sum()), "n_eval": int(te.sum()),
            "n_templates_after_field_removal": len(residual), "bal_acc_text_onehot": round(acc_text, 4),
            "bal_acc_declared_fields": round(acc_fields, 4), "text_prior_tfidf": round(acc_tfidf, 4),
            "structural_ok": structural, "statistical_ok": bool(statistical), "ok": bool(structural and statistical)}


def run() -> dict:
    man = B.load_manifest()
    res = [audit_level(man, s, lv) for s in ("indel", "brca1") for lv in A.TEXT_LEVELS]
    out = {"margin": MARGIN, "results": res, "passed": all(r["ok"] for r in res)}
    (B.meta_dir() / "leak_audit.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    out = run()
    print(pd.DataFrame(out["results"]).to_string(index=False))
    print("[leak audit]", "PASSED" if out["passed"] else "FAILED")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
