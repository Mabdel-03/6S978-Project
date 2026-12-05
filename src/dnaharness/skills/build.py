"""Build <meta>/skills_table.json: the per-(row, condition) values behind the REPL embedding skills
(runtime/skills.py), from Evo2 log-likelihoods (<root>/evo2_scores) and embeddings (<evo2_cache>).

Every entry is computed from the DNA that THAT condition shows the agent (wt, scramble, revert_ref,
swap_pair, text_conflict, ...), so the skills move with the DNA and the intact-vs-perturbed contrasts
still measure DNA use.

  free  variant_effect + embedding_delta. Label-free; percentiles are ranks within the unlabeled
        distribution of the target set's wt pairs.
  cv    free + embedding_probe + similar_variants, fitted on labelled rows of --label-meta (default:
        the target meta itself) EXCLUDING every row whose DNA pair is the queried row's pair or the
        condition's donor pair (pair_id from the manifest: the cohort's 165 rows share 63 pairs).
        PCA -> StandardScaler -> LogisticRegression(C=1) is fitted inside each held-out split, so no
        statistic of the held-out pair enters its own probe. This mirrors analysis/evo2_probe.py regime A.

    python -m dnaharness.skills.build --meta <datasets>/kegg-dx/_meta          # serve env (torch, sklearn)
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dnaharness import config

N_BINS = 16


# ---------------------------------------------------------------- loading
class Store:
    def __init__(self, scores_dir: Path, emb_dir: Path):
        self.scores_dir, self.emb_dir = scores_dir, emb_dir
        self._lp: Dict[str, np.ndarray] = {}
        self._mean: Dict[str, np.ndarray] = {}      # full [L, 1920] embeddings are NOT cached (~16 MB each)

    def lp(self, sha: str) -> np.ndarray:
        if sha not in self._lp:
            self._lp[sha] = np.load(self.scores_dir / f"{sha}.npy").astype(np.float64)
        return self._lp[sha]

    def emb(self, sha: str) -> np.ndarray:
        import torch
        return torch.load(self.emb_dir / f"{sha}.pt", map_location="cpu").float().numpy()

    def mean(self, sha: str) -> np.ndarray:
        if sha not in self._mean:
            self._mean[sha] = self.emb(sha).mean(0)
        return self._mean[sha]


def _prefix_suffix(a: str, b: str) -> Tuple[int, int]:
    n = min(len(a), len(b))
    p = 0
    while p < n and a[p] == b[p]:
        p += 1
    s = 0
    while s < n - p and a[len(a) - 1 - s] == b[len(b) - 1 - s]:
        s += 1
    return p, s


# ---------------------------------------------------------------- label-free readouts
def free_features(ref: str, var: str, ref_sha: str, var_sha: str, st: Store) -> dict:
    lr, lv = st.lp(ref_sha), st.lp(var_sha)          # lp[t] = log P(x[t+1] | x[:t+1])
    Er, Ev = st.emb(ref_sha), st.emb(var_sha)
    Lr, Lv = len(Er), len(Ev)
    ref, var = ref[:Lr], var[:Lv]
    p, s = _prefix_suffix(ref, var)
    identical = ref == var

    # log P(x_i) = lp[i-1]; position 0 has no conditional, so it is excluded from both sums.
    def span_sum(lp, lo, hi):
        lo, hi = max(lo, 1), min(hi, len(lp) + 1)
        return float(lp[lo - 1: hi - 1].sum()) if hi > lo else 0.0

    r_hi, v_hi = Lr - s, Lv - s                       # edited block [p, *_hi)
    if r_hi <= p and v_hi <= p:                       # identical or pure insertion/deletion boundary
        r_hi, v_hi = p + 1, p + 1
    site = span_sum(lv, p, v_hi) - span_sum(lr, p, r_hi)
    local = span_sum(lv, p, v_hi + 64) - span_sum(lr, p, r_hi + 64)
    variant_effect = {
        "identical_sequences": identical,
        "edit_start": p, "edit_len_ref": max(Lr - s - p, 0), "edit_len_var": max(Lv - s - p, 0),
        "delta_ll": round(float(lv.sum() - lr.sum()), 4),
        "delta_ll_per_base": round(float(lv.mean() - lr.mean()), 6),
        "site_delta": round(site, 4),
        "local_delta_64": round(local, 4),
    }

    # per-variant-position embedding change, ref partner aligned on the shared prefix and suffix
    d = Lv - Lr
    delta = np.zeros(Lv)
    j = np.arange(p, Lv)
    i = np.where(j >= Lv - s, j - d, np.minimum(j, Lr - 1)).clip(0, Lr - 1)
    if len(j):
        delta[p:] = np.linalg.norm(Ev[j] - Er[i], axis=1)
    peak = float(delta.max()) if Lv else 0.0
    mr, mv = Er.mean(0), Ev.mean(0)
    cos = float(mr @ mv / (np.linalg.norm(mr) * np.linalg.norm(mv) + 1e-12))
    bins = np.array_split(delta, N_BINS)
    embedding_delta = {
        "edit_start": p,
        "peak": round(peak, 4), "peak_offset": int(delta.argmax()) if peak > 0 else None,
        "span": int((delta > 0.1 * peak).sum()) if peak > 0 else 0,
        "mean_change": round(float(delta.mean()), 5),
        "cosine_mean": round(cos, 6),
        "profile": [round(float(b.mean()), 4) for b in bins],
        "window_len": Lv,
    }
    return {"variant_effect": variant_effect, "embedding_delta": embedding_delta}


def add_percentiles(entries: Dict[str, dict], ref_vals: Dict[str, np.ndarray]) -> None:
    for e in entries.values():
        for blk, key, field in (("variant_effect", "delta_ll", "delta_ll"), ("embedding_delta", "peak", "peak")):
            v = e[blk][key]
            dist = ref_vals[field]
            e[blk]["percentile"] = round(100.0 * float((dist < v).mean() + 0.5 * (dist == v).mean()), 1)


# ---------------------------------------------------------------- cv readouts
def pair_vector(ref_sha: str, var_sha: str, st: Store) -> np.ndarray:
    mr, mv = st.mean(ref_sha), st.mean(var_sha)
    return np.concatenate([mv, mv - mr])


class CV:
    """Cached held-out fits keyed by the excluded pair set."""

    def __init__(self, lab: pd.DataFrame, X: np.ndarray, n_pca: int = 32, seed: int = 0):
        self.lab, self.X, self.n_pca, self.seed = lab.reset_index(drop=True), X, n_pca, seed
        self._fits: Dict[frozenset, tuple] = {}

    def fit(self, exclude: frozenset):
        if exclude in self._fits:
            return self._fits[exclude]
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        keep = ~self.lab.pair_id.isin(exclude).to_numpy()
        Xtr, ytr = self.X[keep], self.lab.label.to_numpy()[keep]
        n_pca = min(self.n_pca, len(np.unique(Xtr, axis=0)) - 1)
        pre = make_pipeline(StandardScaler(), PCA(n_components=n_pca, random_state=self.seed), StandardScaler())
        Z = pre.fit_transform(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=5000)
        clf.fit(Z, ytr)
        self._fits[exclude] = (pre, clf, Z, keep)
        return self._fits[exclude]

    def readouts(self, x: np.ndarray, exclude: frozenset, question_group: str, k: int = 5) -> dict:
        pre, clf, Z, keep = self.fit(exclude)
        z = pre.transform(x[None])[0]
        pr = clf.predict_proba(z[None])[0]
        order = np.argsort(-pr)[:k]
        probe = [{"label": str(clf.classes_[i]), "p": round(float(pr[i]), 3)} for i in order]
        lab = self.lab[keep].reset_index(drop=True)
        sims = Z @ z / (np.linalg.norm(Z, axis=1) * np.linalg.norm(z) + 1e-12)
        seen, nbrs = set(), []
        for i in np.argsort(-sims):
            key = (lab.pair_id[i], lab.label[i])          # one entry per (pair, label)
            if key in seen:
                continue
            seen.add(key)
            nbrs.append({"label": str(lab.label[i]), "sim": round(float(sims[i]), 3),
                         "same_question": bool(lab.text_group_id[i] == question_group)})
            if len(nbrs) >= k:
                break
        return {"probe": probe, "neighbors": nbrs}


# ---------------------------------------------------------------- driver
def load_index(meta: Path) -> Dict[Tuple[str, str], dict]:
    """(row_id, condition) -> one index record with DNA (interfaces share the same DNA)."""
    out = {}
    for line in (meta / "index.jsonl").read_text().splitlines():
        d = json.loads(line)
        out.setdefault((d["row_id"], d["condition"]), d)
    return out


def load_seqs(meta: Path) -> Dict[str, str]:
    return {d["sha"]: d["seq"] for d in map(json.loads, (meta / "sequences.jsonl").read_text().splitlines())}


def build(meta: Path, label_meta: Optional[Path] = None, n_pca: int = 32) -> dict:
    root = config.path("root")
    st = Store(root / "evo2_scores", config.path("evo2_cache"))
    manifest = pd.read_parquet(config.path("manifest")).set_index("row_id")
    idx, seqs = load_index(meta), load_seqs(meta)
    label_meta = label_meta or meta
    lidx = idx if label_meta == meta else load_index(label_meta)

    free: Dict[str, dict] = {}
    for (rid, cond), d in sorted(idx.items()):
        if not d["has_dna"]:
            continue
        rs, vs = d["dna_shas"]
        free[f"{rid}|{cond}"] = free_features(seqs[rs], seqs[vs], rs, vs, st)
    wt = [v for k, v in free.items() if k.endswith("|wt")]
    add_percentiles(free, {"delta_ll": np.array([e["variant_effect"]["delta_ll"] for e in wt]),
                           "peak": np.array([e["embedding_delta"]["peak"] for e in wt])})

    # labelled wt pairs for the cv readouts
    lab_rows = sorted({rid for (rid, cond) in lidx if cond == "wt"})
    lab = manifest.loc[lab_rows, ["pair_id", "label", "text_group_id"]].reset_index()
    X = np.stack([pair_vector(*lidx[(r, "wt")]["dna_shas"], st) for r in lab_rows])
    cv = CV(lab, X, n_pca=n_pca)
    # cv_group: hold out every pair that appears under the queried question (and the donor's question),
    # so the probe never saw a labelled example of this question. Pairs can recur across questions.
    group_pairs = lab.groupby("text_group_id").pair_id.agg(set).to_dict()

    table: Dict[str, dict] = {}
    hits = collections.Counter()
    for (rid, cond), d in sorted(idx.items()):
        if not d["has_dna"]:
            continue
        key = f"{rid}|{cond}"
        m = manifest.loc[rid]
        exclude = {m.pair_id}
        if d.get("donor_row_id"):
            exclude.add(manifest.loc[d["donor_row_id"], "pair_id"])
        groups = {m.text_group_id}
        if d.get("donor_row_id"):
            groups.add(manifest.loc[d["donor_row_id"], "text_group_id"])
        exclude_g = set(exclude).union(*(group_pairs.get(g, set()) for g in groups))
        x = pair_vector(*d["dna_shas"], st)
        ro = cv.readouts(x, frozenset(exclude), m.text_group_id)
        rog = cv.readouts(x, frozenset(exclude_g), m.text_group_id)
        f = free[key]
        table[key] = {"free": {"regime": "free", **f}, "cv": {"regime": "cv", **f, **ro},
                      "cv_group": {"regime": "cv_group", **f, **rog}}
        if cond == "wt":
            hits["n"] += 1
            hits["probe_top1"] += ro["probe"][0]["label"] == m.label
            hits["probe_top5"] += m.label in {x["label"] for x in ro["probe"]}
            hits["group_top1"] += rog["probe"][0]["label"] == m.label
            hits["group_top5"] += m.label in {x["label"] for x in rog["probe"]}
            kept = set(lab.label[~lab.pair_id.isin(exclude_g)])
            hits["group_label_seen"] += m.label in kept
    (meta / "skills_table.json").write_text(json.dumps(table))
    report = {"entries": len(table), "fits": len(cv._fits), "label_meta": str(label_meta),
              "wt_probe_top1": hits["probe_top1"] / max(hits["n"], 1),
              "wt_probe_top5": hits["probe_top5"] / max(hits["n"], 1), "n_wt": hits["n"], "n_pca": n_pca,
              "wt_group_probe_top1": hits["group_top1"] / max(hits["n"], 1),
              "wt_group_probe_top5": hits["group_top5"] / max(hits["n"], 1),
              "wt_group_gold_label_in_train": hits["group_label_seen"] / max(hits["n"], 1)}
    (meta / "skills_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--label-meta", type=Path, default=None)
    ap.add_argument("--n-pca", type=int, default=32)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.meta, a.label_meta, a.n_pca), indent=2))


if __name__ == "__main__":
    main()
