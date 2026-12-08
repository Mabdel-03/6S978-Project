"""Benchmark validity: is the evidence needed, is it biologically meaningful, and is the construction sound?

Offline, CPU only, no API calls. Every analysis reads the raw gene-set files ($DATA), the v1 items and the scored
predictions ($B/results/scored.parquet) and writes CSV / JSON to --out (default $S/bench/v1_validity).

    python -m dnaharness.bench.validity <cmd> [--data $DATA] [--bench $B] [--out $S/bench/v1_validity]

Subcommands (run `all` for every one, then `figure`):
  ladder       signal ladder per source, name hidden: options only (chance, majority class) -> scrambled signature
               -> real signature -> real signature + correct labelled neighbours; every model and the kNN vote;
               evidence-sufficient subset (and all queries), bootstrap 95% CIs over perturbations
  leakage      grep every name-hidden prompt for the perturbation's name, other compound names of the source, BRD
               IDs, the knocked-down gene and its family members; how often models name the exact perturbation
  baselines    transparent leave-one-out classifiers over the class-filtered pool: kNN vote (k=3), L2 logistic
               regression on signed gene indicators, data-marker rule (build.Markers), textbook-marker rule (the
               pre-registered genes, no fitting; drugs only), nearest class centroid in Hallmark space
  hallmark     signed Hallmark enrichment per signature and per class; test of the pre-registered pathways
               (benchmark/validity_expected_pathways.yaml, committed in 44f05f8 before this was first run)
  splithalf    nested split-half: select classes on a random half of the perturbations, test the kNN recall of the
               selected classes on the other half (20 splits); shuffled-label null for the filter
  sensitivity  class pass/fail and kNN accuracy under k in {1,3,5}, top-N in {25,50,100}, similarity in {signed
               cosine, signed Jaccard, unsigned cosine}
  transfer     cross-dataset: classify THP-1 (Ginkgo DRUG-seq 2026) signatures against the LINCS library (and the
               reverse; and K562 <-> RPE1 knockdowns), kNN and Hallmark centroids, label-permutation null
  labels       LINCS compounds whose kNN vote confidently disagrees with their Repurposing Hub MoA
  kdleak       knockdown leakage: class from the gene symbol alone (prefix rules), family genes inside the signature
  difficulty   per-query kNN margin vs model accuracy (name hidden)
  figure       benchmark/figures/fig_validity.{png,pdf} (+ appendix figures fig_validity_kd, fig_validity_sens)

Seeds: everything uses seed 0 (bootstrap: numpy default_rng(0), 2000 resamples over perturbations).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import fisher_exact, hypergeom, mannwhitneyu

from dnaharness.bench.build import LETTERS, MIN_N, MIN_RECALL, N_MARKERS, Markers, _hub, _norm, load_source
from dnaharness.perturb.moa_pilot import GENE_CLASSES, K, read_gmt

S = Path.home() / "orcd/scratch/6S978"
REPO = Path(__file__).resolve().parents[3]
PREREG = REPO / "benchmark/validity_expected_pathways.yaml"
PREREG_COMMIT = "44f05f8"
SOURCES = ["lincs_drug", "thp1_drug", "k562_family", "rpe1_family"]
DRUG = ["lincs_drug", "thp1_drug"]
GMT = {"lincs_drug": "LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt", "thp1_drug": "Ginkgo_reFRAME_DrugSeq_2026.gmt",
       "k562_family": "PerturbSeq_ReplogleK562.gmt", "rpe1_family": "PerturbSeq_ReplogleRPE1.gmt"}
NAMED = {"name_only", "name_real", "name_conflict", "retr_conflict"}       # every other condition hides the name
LADDER = ["hidden_scramble", "hidden_real", "retr_hidden"]
NBOOT, SEED = 2000, 0
SIG_RX = re.compile(r"Top (up|down)-regulated genes: (.*)")


# ---------------------------------------------------------------------------------------------------- data
def pools(data: Path, bench: Path) -> dict:
    """-> {source: dict(cand=all labelled perturbations, classes=v1 kept classes (option order), pool=v1 pool,
    queries=v1 query names)}. The v1 pool is the candidate pool restricted to the kept classes (= select_classes)."""
    stats = json.loads((bench / "stats.json").read_text())
    q = defaultdict(set)
    for l in open(bench / "items.jsonl"):
        it = json.loads(l)
        q[it["source"]].add(it["pert"])
    out = {}
    for s in SOURCES:
        cand = load_source(s, data)
        cls = list(stats[s]["classes"])
        out[s] = dict(cand=cand, classes=cls, pool={n: v for n, v in cand.items() if v[0] in cls},
                      queries=sorted(q[s]))
    return out


def _toks(up, down, topn=K, signed=True):
    if signed:
        return {"+" + g for g in up[:topn]} | {"-" + g for g in down[:topn]}
    return set(up[:topn]) | set(down[:topn])


class Space:
    """All-pairs similarity of signatures as signed top-N gene sets, with the exact kNN vote and tie-breaks of
    moa_pilot.neighbours / knn_vote (similarity desc, then name desc; vote = first class with the top count)."""

    def __init__(self, sigs: dict, topn=K, kind="cos", signed=True, labels: dict | None = None):
        self.names = sorted(sigs)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lab = np.array([(labels or {}).get(n, sigs[n][0]) for n in self.names], dtype=object)
        toks = [_toks(sigs[n][1], sigs[n][2], topn, signed) for n in self.names]
        vocab = {t: i for i, t in enumerate(sorted(set().union(*toks)))}
        rows = np.repeat(np.arange(len(toks)), [len(t) for t in toks])
        cols = np.array([vocab[t] for ts in toks for t in sorted(ts)])
        X = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(toks), len(vocab)))
        inter = (X @ X.T).toarray()
        sz = np.array([len(t) for t in toks], float)
        if kind == "cos":
            Sm = inter / np.sqrt(np.outer(sz, sz))
        elif kind == "jaccard":
            Sm = inter / (sz[:, None] + sz[None, :] - inter)
        else:
            raise KeyError(kind)
        np.fill_diagonal(Sm, -np.inf)
        self.S = Sm

    def neigh(self, q_idx, lib_mask, n=3):
        """Indices of the n nearest library members for each query (query itself never included)."""
        lib = np.flatnonzero(lib_mask)[::-1]                      # name-descending, so a stable sort breaks ties
        Sq = self.S[np.ix_(np.asarray(q_idx), lib)]
        o = np.argsort(-Sq, axis=1, kind="stable")[:, :n]
        return lib[o]

    def vote(self, q_idx, lib_mask, k=3, lab=None):
        lab = self.lab if lab is None else lab
        out = []
        for row in self.neigh(q_idx, lib_mask, k):
            labs = list(lab[row])
            out.append(max(labs, key=labs.count))
        return np.array(out, dtype=object)

    def select(self, mask=None, lab=None, k=3, min_n=MIN_N, min_rec=MIN_RECALL):
        """build.select_classes on the members in `mask` (iterative leave-one-out recall filter)."""
        lab = self.lab if lab is None else lab
        mask = np.ones(len(lab), bool) if mask is None else mask
        keep = {c for c, n in Counter(lab[mask]).items() if n >= min_n}
        while True:
            sub = mask & np.isin(lab, list(keep))
            idx = np.flatnonzero(sub)
            if not len(idx):
                return set(), {}, {}
            hit = self.vote(idx, sub, k, lab) == lab[idx]
            rec = {c: float(hit[lab[idx] == c].mean()) for c in keep}
            drop = {c for c, r in rec.items() if r < min_rec}
            if not drop:
                return keep, rec, {self.names[i]: bool(h) for i, h in zip(idx, hit)}
            keep -= drop


def boot(per: pd.Series, n=NBOOT, seed=SEED):
    """Mean and percentile 95% CI over the index (perturbations)."""
    v = per.to_numpy(float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def scored(bench: Path) -> pd.DataFrame:
    return pd.read_parquet(bench / "results/scored.parquet")


def items(bench: Path) -> list:
    return [json.loads(l) for l in open(bench / "items.jsonl")]


def shown(prompt: str):
    d = {m.group(1): [g.strip() for g in m.group(2).split(",") if g.strip()] for m in SIG_RX.finditer(prompt)}
    return d.get("up", []), d.get("down", [])


def universe(data: Path, s: str) -> set:
    return {g for gs in read_gmt(data / GMT[s]).values() for g in gs}


# ---------------------------------------------------------------------------------------------------- 1. ladder
def ladder(P, data, bench, out):
    df = scored(bench)
    its = [it for it in items(bench) if it["condition"] in ("hidden_real", "hidden_scramble")]
    # non-LLM rungs: kNN vote on the shown (real / scrambled) lists against the pool minus the query
    knn_rows = []
    for s in SOURCES:
        pool, sp_cache = P[s]["pool"], {}
        for it in (x for x in its if x["source"] == s):
            up, dn = shown(it["prompt"])
            sig = {**{k: v for k, v in pool.items() if k != it["pert"]}, "__q__": (it["cls"], up, dn)}
            sp = Space(sig)
            pred = sp.vote([sp.idx["__q__"]], np.array([n != "__q__" for n in sp.names]))[0]
            knn_rows.append(dict(source=s, pert=it["pert"], condition=it["condition"], correct=pred == it["cls"],
                                 knn_correct=it["knn_correct"]))
    kd = pd.DataFrame(knn_rows)
    q = (pd.DataFrame([dict(source=it["source"], pert=it["pert"], knn_correct=it["knn_correct"], cls=it["cls"],
                            n=len(it["classes"])) for it in its if it["condition"] == "hidden_real"]))
    rows = []
    for subset in ("es", "all"):
        for s in SOURCES:
            qs = q[(q.source == s) & (q.knn_correct | (subset == "all"))]
            maj = qs.cls.value_counts(normalize=True)
            rows.append(dict(subset=subset, source=s, model="chance", rung="options_only", acc=1 / qs.n.iloc[0],
                             lo=np.nan, hi=np.nan, n=len(qs)))
            rows.append(dict(subset=subset, source=s, model="majority class", rung="options_only", acc=maj.iloc[0],
                             lo=np.nan, hi=np.nan, n=len(qs), note=maj.index[0]))
            for cond, rung in (("hidden_scramble", "scrambled"), ("hidden_real", "real")):
                x = kd[(kd.source == s) & (kd.condition == cond) & (kd.knn_correct | (subset == "all"))]
                m, lo, hi = boot(x.set_index("pert").correct)
                rows.append(dict(subset=subset, source=s, model="kNN vote", rung=rung, acc=m, lo=lo, hi=hi, n=len(x)))
            m, lo, hi = boot(qs.set_index("pert").knn_correct.astype(float))
            rows.append(dict(subset=subset, source=s, model="kNN vote", rung="retrieval", acc=m, lo=lo, hi=hi,
                             n=len(qs)))
            d = df[(df.source == s) & df.condition.isin(LADDER) & (df.knn_correct | (subset == "all"))]
            for (mod, cond), g in d.groupby(["model", "condition"]):
                per = g.groupby("pert").correct.mean()
                m, lo, hi = boot(per)
                rows.append(dict(subset=subset, source=s, model=mod, rung={"hidden_scramble": "scrambled",
                                 "hidden_real": "real", "retr_hidden": "retrieval"}[cond], acc=m, lo=lo, hi=hi,
                                 n=len(per)))
    r = pd.DataFrame(rows)
    r.to_csv(out / "ladder.csv", index=False)
    w = r[r.subset == "es"].pivot_table(index=["source", "model"], columns="rung", values="acc")
    print(w[["options_only", "scrambled", "real", "retrieval"]].round(2).to_string())
    # paired gain real - scrambled per model (ES), bootstrap over perturbations
    g = []
    for (s, mod), x in df[df.knn_correct & df.condition.isin(["hidden_real", "hidden_scramble"])].groupby(
            ["source", "model"]):
        p = x.groupby(["pert", "condition"]).correct.mean().unstack()
        m, lo, hi = boot(p.hidden_real - p.hidden_scramble)
        g.append(dict(source=s, model=mod, gain=m, lo=lo, hi=hi, n=len(p)))
    g = pd.DataFrame(g)
    g.to_csv(out / "ladder_gain.csv", index=False)
    print("\nreal - scrambled (ES):\n" + g.round(2).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 1b. leakage
def leakage(P, data, bench, out):
    its = [it for it in items(bench) if it["condition"] not in NAMED]
    hub = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
    tgt = {_norm(n): str(t).split("|") for n, t in zip(hub.pert_iname, hub.target) if isinstance(t, str)}
    brd = re.compile(r"\bBRD-?[A-Z]?\d{6,}", re.I)
    rows = []
    for s in SOURCES:
        names = sorted(P[s]["cand"])
        drug = s in DRUG
        # compound / gene names as whole tokens (case-insensitive); multi-word names by substring. Other compound
        # names shorter than 4 characters are skipped (they would match gene symbols).
        tok_rx = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*[A-Za-z0-9]|[A-Za-z0-9]")
        single = {n.lower() for n in names if len(n) >= 4 and re.fullmatch(r"[A-Za-z0-9\-]+", n)}
        multi = [n.lower() for n in names if len(n) >= 4 and not re.fullmatch(r"[A-Za-z0-9\-]+", n)]
        fam = {c: re.compile(r) for c, r in GENE_CLASSES.items()}
        for it in (x for x in its if x["source"] == s):
            p = it["prompt"]
            body = p.split("\n\n", 1)[1]        # drop the fixed source header
            low = body.lower()
            toks = set(tok_rx.findall(low))
            up, dn = shown(p)
            genes = set(up) | set(dn)
            own = it["pert"].lower()
            hits = (toks & single) | {n for n in multi if n in low}
            row = dict(source=s, condition=it["condition"], pert=it["pert"],
                       own_name=own in toks or (own in low and not re.fullmatch(r"[a-z0-9\-]+", own)),
                       own_norm=_norm(it["pert"]) in {_norm(g) for g in genes} if drug else False,
                       other_names=len(hits - {own}) if drug else 0,
                       other_name_list="; ".join(sorted(hits - {own})) if drug else "",
                       brd=bool(brd.search(p)))
            if drug:
                row["target_in_sig"] = bool(set(tgt.get(_norm(it["pert"]), [])) & genes)
            else:
                row["kd_gene_in_sig"] = it["pert"] in genes
                row["family_in_sig"] = sum(bool(fam[it["cls"]].match(g)) for g in genes)
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out / "leakage_items.csv", index=False)
    agg = d.groupby("source").agg(prompts=("pert", "size"), own_name=("own_name", "sum"),
                                  own_name_as_gene=("own_norm", "sum"), other_compound_names=("other_names", lambda x: (x > 0).sum()),
                                  brd_ids=("brd", "sum"))
    if "kd_gene_in_sig" in d:
        agg["kd_gene_in_sig"] = d.groupby("source").kd_gene_in_sig.sum()
        agg["family_gene_in_sig"] = d.groupby("source").family_in_sig.apply(lambda x: int((x > 0).sum()))
    if "target_in_sig" in d:
        agg["hub_target_in_sig"] = d.groupby("source").target_in_sig.sum()
    # identity recovery: does the model name the exact perturbation with the name hidden (hidden_real)?
    df = scored(bench)
    h = df[df.condition == "hidden_real"].copy()
    h["named_exact"] = [_norm(a) == _norm(b) or (len(_norm(b)) >= 5 and _norm(b) in _norm(a))
                        for a, b in zip(h.ident.fillna(""), h.pert)]
    ident = h.groupby(["source", "model"]).named_exact.mean().unstack(0).round(3)
    agg.to_csv(out / "leakage.csv")
    ident.to_csv(out / "identity_recovery.csv")
    print(agg.to_string())
    print("\nexact identity named with the name hidden (hidden_real, all queries):\n" + ident.to_string())
    hits = d[d.own_name | d.brd | (d.other_names > 0)]
    if len(hits):
        print("\nprompts with a name / ID hit:\n" + hits.head(20).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 2. baselines
def hallmark_matrix(sigs: dict, names: list, hall: dict, U: set, topn=K):
    """-> (n x 50) signed scores -log10 p_up + log10 p_down (one-sided hypergeometric), Hallmark names."""
    U = sorted(U)
    ui = {g: i for i, g in enumerate(U)}
    hn = list(hall)
    M = np.zeros((len(U), len(hn)))
    for j, h in enumerate(hn):
        for g in hall[h]:
            if g in ui:
                M[ui[g], j] = 1
    Kh = M.sum(0)
    out = []
    for lists in ([sigs[n][1][:topn] for n in names], [sigs[n][2][:topn] for n in names]):
        A = np.zeros((len(names), len(U)))
        for r, gs in enumerate(lists):
            A[r, [ui[g] for g in gs if g in ui]] = 1
        k, nn = A @ M, A.sum(1)
        p = hypergeom.sf(k - 1, len(U), Kh[None, :], nn[:, None])
        out.append(-np.log10(np.clip(p, 1e-300, 1)))
    return out[0] - out[1], hn


def _textbook():
    import yaml
    pre = yaml.safe_load(PREREG.read_text())
    tb = {}
    for s, cl in pre["drugs"].items():
        for c, e in cl.items():
            g = e.get("genes") or {}
            tb[(s, c)] = [("+", x) for x in g.get("up", [])] + [("-", x) for x in g.get("down", [])]
    return pre, tb


def _marker_scores(mk: Markers, c, exclude):
    """Markers.top with the scores (frequency in class minus frequency elsewhere, leave-one-out)."""
    own = mk.pool[exclude][0] == c
    ex = Counter(mk.vec[exclude])
    cin = mk.cnt[c] - ex if own else mk.cnt[c]
    cout = mk.total - mk.cnt[c] - (Counter() if own else ex)
    nin, nout = mk.size[c] - own, sum(mk.size.values()) - mk.size[c] - (not own)
    sc = {t: cin[t] / max(nin, 1) - cout[t] / max(nout, 1) for t in cin}
    top = sorted(sc, key=lambda t: (-sc[t], t))[:N_MARKERS]
    return {t: sc[t] for t in top}


def baselines(P, data, bench, out):
    from sklearn.linear_model import LogisticRegression
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    _, tb = _textbook()
    rng = np.random.default_rng(SEED)
    rows = []
    for s in SOURCES:
        pool, classes = P[s]["pool"], P[s]["classes"]
        sp = Space(pool)
        n = len(sp.names)
        lab = sp.lab
        allm = np.ones(n, bool)
        pred = {"kNN vote (k=3)": sp.vote(np.arange(n), allm)}
        # logistic regression, L2, C=1, signed top-50 indicators, leave-one-out
        vocab = sorted(set().union(*[_toks(pool[x][1], pool[x][2]) for x in sp.names]))
        vi = {t: i for i, t in enumerate(vocab)}
        X = np.zeros((n, len(vocab)), np.float32)
        for i, x in enumerate(sp.names):
            X[i, [vi[t] for t in _toks(pool[x][1], pool[x][2])]] = 1
        lr = []
        for i in range(n):
            m = np.arange(n) != i
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(X[m], lab[m].astype(str))
            lr.append(clf.predict(X[i:i + 1])[0])
        pred["logistic regression"] = np.array(lr, dtype=object)
        # data-marker rule: sum of the (leave-one-out) marker scores of each class's top-10 markers present
        mk = Markers(pool)
        mr = []
        for x in sp.names:
            v = mk.vec[x]
            sc = {c: sum(w for t, w in _marker_scores(mk, c, x).items() if t in v) for c in classes}
            best = max(sc.values())
            tied = [c for c in classes if sc[c] == best]
            mr.append(tied[rng.integers(len(tied))])
        pred["marker rule (data markers)"] = np.array(mr, dtype=object)
        # textbook rule: fraction of the class's pre-registered genes found in the expected direction (no fitting)
        if s in DRUG:
            tr = []
            for x in sp.names:
                v = _toks(pool[x][1], pool[x][2])
                sc = {}
                for c in classes:
                    g = [d + gname for d, gname in tb.get((s, c), [])]
                    sc[c] = sum(t in v for t in g) / max(len(g), 1)
                best = max(sc.values())
                tied = [c for c in classes if sc[c] == best]
                tr.append(tied[rng.integers(len(tied))])
            pred["textbook rule (pre-registered genes)"] = np.array(tr, dtype=object)
        # Hallmark space: nearest class centroid (cosine), the query left out of its own centroid
        H, _ = hallmark_matrix(pool, sp.names, hall, universe(data, s))
        hp = []
        for i in range(n):
            best, bc = -np.inf, None
            for c in classes:
                m = (lab == c) & (np.arange(n) != i)
                cen = H[m].mean(0)
                cs = H[i] @ cen / (np.linalg.norm(H[i]) * np.linalg.norm(cen) + 1e-12)
                if cs > best:
                    best, bc = cs, c
            hp.append(bc)
        pred["Hallmark centroid"] = np.array(hp, dtype=object)
        qset = set(P[s]["queries"])
        for meth, pr in pred.items():
            ok = pd.Series(pr == lab, index=sp.names).astype(float)
            for subset, sel in (("pool", ok), ("queries", ok[ok.index.isin(qset)])):
                m, lo, hi = boot(sel)
                rows.append(dict(source=s, method=meth, subset=subset, acc=m, lo=lo, hi=hi, n=len(sel),
                                 chance=1 / len(classes)))
        pd.DataFrame({"name": sp.names, "cls": lab, **{k: v for k, v in pred.items()}}).to_csv(
            out / f"baseline_preds_{s}.csv", index=False)
    r = pd.DataFrame(rows)
    # best model, name hidden, on the same queries (all queries, not only the evidence-sufficient subset)
    df = scored(bench)
    h = df[df.condition == "hidden_real"]
    for s in SOURCES:
        acc = h[h.source == s].groupby(["model", "pert"]).correct.mean().groupby("model").mean()
        best = acc.idxmax()
        m, lo, hi = boot(h[(h.source == s) & (h.model == best)].groupby("pert").correct.mean())
        rows.append(dict(source=s, method=f"best model ({best})", subset="queries", acc=m, lo=lo, hi=hi,
                         n=int(h[(h.source == s) & (h.model == best)].pert.nunique()), chance=np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(out / "baselines.csv", index=False)
    print(r[r.subset == "queries"].pivot_table(index="method", columns="source", values="acc").round(2).to_string())
    print("\npool:\n" + r[r.subset == "pool"].pivot_table(index="method", columns="source", values="acc").round(2)
          .to_string())


# ---------------------------------------------------------------------------------------------------- 3. hallmark
def hallmark(P, data, bench, out):
    import yaml
    pre = yaml.safe_load(PREREG.read_text())
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    exp_all = {**{(s, c): e for s, cl in pre["drugs"].items() for c, e in cl.items()},
               **{(s, c): e for s, cl in pre["knockdowns"].items() if not s.startswith("_") for c, e in cl.items()}}
    prof_rows, test_rows, gene_rows = [], [], []
    for s in SOURCES:
        pool, classes = P[s]["pool"], P[s]["classes"]
        names = sorted(pool)
        lab = np.array([pool[n][0] for n in names], dtype=object)
        U = universe(data, s)
        for lists, topn in (("shown", K), ("full", 10 ** 6)):
            H, hn = hallmark_matrix(pool, names, hall, U, topn)
            pd.DataFrame(H, index=names, columns=hn).assign(cls=lab).to_csv(out / f"hallmark_sig_{s}_{lists}.csv")
            for c in classes:
                prof = H[lab == c].mean(0)
                for j, h in enumerate(hn):
                    prof_rows.append(dict(source=s, lists=lists, cls=c, hallmark=h, score=prof[j]))
                e = exp_all.get((s, c), {})
                tests = []
                if e.get("primary"):
                    tests.append(("primary", e["primary"]))
                tests += [("secondary", x) for x in e.get("secondary") or []]
                for role, t in tests:
                    j = hn.index(t["pathway"])
                    d = 1 if t["direction"] == "up" else -1
                    rank = int(1 + (d * prof > d * prof[j]).sum())
                    mem, oth = d * H[lab == c, j], d * H[lab != c, j]
                    p = mannwhitneyu(mem, oth, alternative="greater").pvalue
                    top = hn[int(np.argmax(np.abs(prof)))]
                    test_rows.append(dict(source=s, lists=lists, cls=c, role=role, pathway=t["pathway"],
                                          direction=t["direction"], class_mean=prof[j], rank=rank, mwu_p=p,
                                          frac_members_in_direction=float((mem > 0).mean()),
                                          status="confirmed" if rank <= 5 and p < 0.05 else
                                          ("partial" if rank <= 5 or p < 0.05 else "not confirmed"),
                                          confidence=e.get("confidence"), top_pathway_abs=top,
                                          top_pathway_score=float(prof[hn.index(top)]), n=int((lab == c).sum()),
                                          modality="drug" if s in DRUG else "knockdown"))
                if lists == "shown" and s in DRUG:
                    gl = e.get("genes") or {}
                    for dname, gs in gl.items():
                        for g in gs:
                            if g not in U:
                                gene_rows.append(dict(source=s, cls=c, gene=g, direction=dname, status="not in universe"))
                                continue
                            hit = np.array([g in (pool[n][1][:K] if dname == "up" else pool[n][2][:K]) for n in names])
                            a, b = hit[lab == c].sum(), (lab == c).sum()
                            cc, dd = hit[lab != c].sum(), (lab != c).sum()
                            p = fisher_exact([[a, b - a], [cc, dd - cc]], alternative="greater")[1]
                            ri, ro = a / b, cc / dd
                            gene_rows.append(dict(source=s, cls=c, gene=g, direction=dname, rate_class=ri,
                                                  rate_other=ro, fisher_p=p,
                                                  status="supported" if a > 0 and ri >= 2 * ro and p < 0.05 else "not supported"))
    pr, te, ge = pd.DataFrame(prof_rows), pd.DataFrame(test_rows), pd.DataFrame(gene_rows)
    pr.to_csv(out / "hallmark_profiles.csv", index=False)
    te.to_csv(out / "hallmark_tests.csv", index=False)
    ge.to_csv(out / "hallmark_genes.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["source", "cls", "role", "pathway", "direction", "class_mean", "rank", "mwu_p", "frac_members_in_direction",
            "status", "top_pathway_abs", "top_pathway_score"]
    print(f"pre-registration: {PREREG.name} @ {PREREG_COMMIT}\n")
    print(te[te.lists == "shown"][cols].round(3).to_string(index=False))
    prim = te[(te.lists == "shown") & (te.role == "primary")]
    for mod, x in prim.groupby("modality"):
        print(f"\n{mod}: primary confirmed {(x.status == 'confirmed').sum()}/{len(x)}, partial "
              f"{(x.status == 'partial').sum()}, not {(x.status == 'not confirmed').sum()}")
    pf = te[(te.lists == "full") & (te.role == "primary")]
    print("full lists, primary confirmed: " + ", ".join(f"{m} {(x.status == 'confirmed').sum()}/{len(x)}"
                                                       for m, x in pf.groupby("modality")))
    if len(ge):
        g2 = ge[ge.status != "not in universe"]
        print(f"\ngene markers supported {(g2.status == 'supported').sum()}/{len(g2)}")
        print(g2.groupby(["source", "cls"]).apply(lambda x: f"{(x.status == 'supported').sum()}/{len(x)}: "
              + ", ".join(f"{r.gene}{'+' if r.direction == 'up' else '-'}{'*' if r.status == 'supported' else ''}"
                          f"({r.rate_class:.2f}/{r.rate_other:.2f})" for r in x.itertuples()), include_groups=False)
              .to_string())


# ---------------------------------------------------------------------------------------------------- 4. split-half
def splithalf(P, data, bench, out, n_split=20, n_null=5):
    rows, null = [], []
    for s in SOURCES:
        cand = P[s]["cand"]
        cnt = Counter(v[0] for v in cand.values())
        sigs = {n: v for n, v in cand.items() if cnt[v[0]] >= 3}       # anything that could pass on a half
        sp = Space(sigs)
        n = len(sp.names)
        rng = np.random.default_rng(SEED)
        for r in range(n_split):
            A = np.zeros(n, bool)
            A[rng.permutation(n)[: n // 2]] = True
            keep, rec, _ = sp.select(A, min_n=MIN_N // 2)
            B = ~A & np.isin(sp.lab, list(keep))
            libA = A & np.isin(sp.lab, list(keep))
            if not keep or not B.any():
                rows.append(dict(source=s, split=r, n_selected=len(keep)))
                continue
            qb = np.flatnonzero(B)
            hitA = sp.vote(qb, libA) == sp.lab[qb]          # held-out queries vs the selection half as library
            hitB = sp.vote(qb, B) == sp.lab[qb]             # held-out half on its own (leave-one-out within B)
            for c in sorted(keep):
                m = sp.lab[qb] == c
                rows.append(dict(source=s, split=r, n_selected=len(keep), cls=c, in_v1=c in P[s]["classes"],
                                 recall_selection=rec[c], n_heldout=int(m.sum()),
                                 recall_heldout_vsA=float(hitA[m].mean()) if m.any() else np.nan,
                                 recall_heldout_withinB=float(hitB[m].mean()) if m.any() else np.nan,
                                 chance=1 / len(keep)))
        # shuffled-label null for the full filter (MIN_N = 6 on the whole candidate pool)
        for r in range(n_null):
            lab = sp.lab.copy()
            lab = lab[rng.permutation(n)]
            keep, _, _ = sp.select(lab=lab)
            null.append(dict(source=s, perm=r, n_candidates=sum(1 for c, k in Counter(lab).items() if k >= MIN_N),
                             n_pass=len(keep)))
        real, _, _ = sp.select()
        null.append(dict(source=s, perm="real", n_candidates=sum(1 for c, k in Counter(sp.lab).items() if k >= MIN_N),
                         n_pass=len(real)))
    d, nl = pd.DataFrame(rows), pd.DataFrame(null)
    d.to_csv(out / "splithalf.csv", index=False)
    nl.to_csv(out / "filter_null.csv", index=False)
    x = d.dropna(subset=["cls"])
    deg = x.groupby(["source", "split"]).n_selected.first()
    print(f"splits with < 2 selected classes (recall trivially 1, excluded): {deg[deg < 2].to_dict()}")
    x = x[x.n_selected >= 2]
    per = x.groupby(["source", "split"]).agg(n_sel=("n_selected", "first"), rec_sel=("recall_selection", "mean"),
                                             rec_A=("recall_heldout_vsA", "mean"),
                                             rec_B=("recall_heldout_withinB", "mean"),
                                             frac_ge06=("recall_heldout_vsA", lambda v: (v >= 0.6).mean()),
                                             chance=("chance", "first"))
    summ = per.groupby("source").agg(["mean", "min", "max"]).round(3)
    summ.to_csv(out / "splithalf_summary.csv")
    print(summ.to_string())
    # weighted by members (micro): held-out accuracy over every held-out query of a selected class
    micro = x.assign(w=x.n_heldout * x.recall_heldout_vsA).groupby(["source", "split"]).apply(
        lambda g: g.w.sum() / g.n_heldout.sum(), include_groups=False).groupby("source").agg(["mean", "min", "max"])
    print("\nheld-out micro accuracy (vs selection half):\n" + micro.round(3).to_string())
    v1 = x[x.in_v1].groupby(["source", "cls"]).agg(times_selected=("split", "nunique"),
                                                  rec_heldout=("recall_heldout_vsA", "mean")).round(2)
    v1.to_csv(out / "splithalf_v1classes.csv")
    print("\nv1 classes: how often re-selected on a half, held-out recall:\n" + v1.to_string())
    print("\nshuffled-label null of the filter:\n" + nl.to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 4b. sensitivity
def sensitivity(P, data, bench, out):
    rows = []
    for s in SOURCES:
        cand = P[s]["cand"]
        cnt = Counter(v[0] for v in cand.values())
        sigs = {n: v for n, v in cand.items() if cnt[v[0]] >= MIN_N}
        v1 = set(P[s]["classes"])
        for topn in (25, 50, 100):
            for kind, signed in (("cos", True), ("jaccard", True), ("cos", False)):
                sp = Space(sigs, topn=topn, kind=kind, signed=signed)
                v1m = np.isin(sp.lab, list(v1))
                qi = [sp.idx[q] for q in P[s]["queries"]]
                for k in (1, 3, 5):
                    keep, rec, _ = sp.select(k=k)
                    acc = float((sp.vote(qi, v1m, k) == sp.lab[qi]).mean())
                    rows.append(dict(source=s, topn=topn, sim=("signed " if signed else "unsigned ") + kind, k=k,
                                     n_pass=len(keep), n_candidates=sum(1 for x in cnt.values() if x >= MIN_N),
                                     v1_kept=len(keep & v1), new=len(keep - v1), jaccard_vs_v1=len(keep & v1) / len(keep | v1),
                                     knn_acc_v1_queries=acc, passing=" | ".join(sorted(keep))))
    d = pd.DataFrame(rows)
    d.to_csv(out / "sensitivity.csv", index=False)
    print(d.drop(columns="passing").round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 4c. transfer
def _transfer_one(qsigs, lsigs, n_perm, rng, hallq=None, halll=None):
    """kNN (k=3) of each query against the library; returns acc, per-class recall, permutation p, centroid acc."""
    allsig = {**{"Q:" + n: v for n, v in qsigs.items()}, **{"L:" + n: v for n, v in lsigs.items()}}
    sp = Space(allsig)
    isq = np.array([n.startswith("Q:") for n in sp.names])
    qi = np.flatnonzero(isq)
    nb = sp.neigh(qi, ~isq, 3)                  # neighbours do not depend on labels: compute once
    codes = {c: i for i, c in enumerate(sorted(set(sp.lab)))}
    lab_i = np.array([codes[c] for c in sp.lab])

    def vote3(L):                               # knn_vote for k=3: first label with the top count
        a, b, c = L[:, 0], L[:, 1], L[:, 2]
        return np.where((a == b) | (a == c), a, np.where(b == c, b, a))

    truth_i = lab_i[qi]
    pred_i = vote3(lab_i[nb])
    inv = {i: c for c, i in codes.items()}
    pred, truth = np.array([inv[i] for i in pred_i], dtype=object), sp.lab[qi]
    acc = float((pred_i == truth_i).mean())
    li = np.flatnonzero(~isq)
    perm = []
    for _ in range(n_perm):
        lab = lab_i.copy()
        lab[li] = lab[li][rng.permutation(len(li))]
        perm.append(float((vote3(lab[nb]) == truth_i).mean()))
    rec = {c: float((pred[truth == c] == c).mean()) for c in sorted(set(truth))}
    out = dict(acc=acc, perm_mean=float(np.mean(perm)), perm_p=(1 + sum(p >= acc for p in perm)) / (1 + n_perm),
               chance=1 / len(set(sp.lab[~isq])), n_query=len(qi), n_lib=int((~isq).sum()),
               majority=float(pd.Series(truth).value_counts(normalize=True).iloc[0]), recall=rec)
    if hallq is not None:
        Hq, Hl, lq, ll = hallq[0], halll[0], hallq[1], halll[1]
        cls = sorted(set(ll))
        cen = np.array([Hl[np.array(ll) == c].mean(0) for c in cls])
        cs = (Hq @ cen.T) / (np.linalg.norm(Hq, axis=1)[:, None] * np.linalg.norm(cen, axis=1)[None, :] + 1e-12)
        out["hallmark_centroid_acc"] = float((np.array(cls)[cs.argmax(1)] == np.array(lq)).mean())
    return out


def transfer(P, data, bench, out, n_perm=1000):
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    rng = np.random.default_rng(SEED)
    rows = []
    UL, UT = universe(data, "lincs_drug"), universe(data, "thp1_drug")
    common = UL & UT

    def restrict(sigs):
        out_ = {}
        for n, (c, up, dn) in sigs.items():
            u, d = [g for g in up if g in common], [g for g in dn if g in common]
            if len(u) >= 10 and len(d) >= 10:
                out_[n] = (c, u, d)
        return out_

    L, T = restrict(P["lincs_drug"]["cand"]), restrict(P["thp1_drug"]["cand"])
    cL, cT = Counter(v[0] for v in L.values()), Counter(v[0] for v in T.values())
    setups = {
        "v1 THP-1 classes (4)": set(P["thp1_drug"]["classes"]),
        "v1 LINCS classes (11)": set(P["lincs_drug"]["classes"]),
        "all shared MoAs, >=3 in both": {c for c in cL if cL[c] >= 3 and cT.get(c, 0) >= 3},
        "all shared MoAs, >=6 in both": {c for c in cL if cL[c] >= MIN_N and cT.get(c, 0) >= MIN_N},
    }
    for (nm, cls), disjoint in [(x, False) for x in setups.items()] + [(x, True) for x in list(setups.items())[:2]]:
        cls = {c for c in cls if cL.get(c, 0) >= 3 and cT.get(c, 0) >= 3}
        for direction, (Q, Lb, sq, sl) in {"THP-1 -> LINCS library": (T, L, "thp1_drug", "lincs_drug"),
                                           "LINCS -> THP-1 library": (L, T, "lincs_drug", "thp1_drug")}.items():
            q = {n: v for n, v in Q.items() if v[0] in cls}
            lb = {n: v for n, v in Lb.items() if v[0] in cls}
            if disjoint:    # drop queries whose compound (normalised name) is also in the other dataset's library
                ln_ = {_norm(x) for x in lb}
                q = {n: v for n, v in q.items() if _norm(n) not in ln_}
            qn, ln = sorted(q), sorted(lb)
            Hq, _ = hallmark_matrix(q, qn, hall, common)
            Hl, _ = hallmark_matrix(lb, ln, hall, common)
            r = _transfer_one(q, lb, n_perm, rng, (Hq, [q[n][0] for n in qn]), (Hl, [lb[n][0] for n in ln]))
            rows.append(dict(setup=nm + (", compounds not in both" if disjoint else ""), direction=direction,
                             n_classes=len(cls), **{k: v for k, v in r.items() if k != "recall"},
                             recall=json.dumps({k: round(v, 2) for k, v in r["recall"].items()})))
    # knockdowns: K562 <-> RPE1 (v1 pools, shared classes)
    k, rp = P["k562_family"]["pool"], P["rpe1_family"]["pool"]
    sh = {v[0] for v in k.values()} & {v[0] for v in rp.values()}
    for direction, (Q, Lb) in {"RPE1 -> K562 library": (rp, k), "K562 -> RPE1 library": (k, rp)}.items():
        q = {n: v for n, v in Q.items() if v[0] in sh}
        lb = {n: v for n, v in Lb.items() if v[0] in sh}
        r = _transfer_one(q, lb, n_perm, rng)
        rows.append(dict(setup="knockdowns, shared v1 classes", direction=direction, n_classes=len(sh),
                         **{kk: v for kk, v in r.items() if kk != "recall"},
                         recall=json.dumps({kk: round(v, 2) for kk, v in r["recall"].items()})))
    d = pd.DataFrame(rows)
    d.to_csv(out / "transfer.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 400)
    print(f"common genes LINCS & Ginkgo: {len(common)} (LINCS {len(UL)}, Ginkgo {len(UT)})")
    print(d.round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 4d. labels
def labels(P, data, bench, out, k=5):
    hub = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
    tgt = {_norm(n): t for n, t in zip(hub.pert_iname, hub.target)}
    cand = P["lincs_drug"]["cand"]
    v1 = set(P["lincs_drug"]["classes"])
    sp = Space(cand)
    n = len(sp.names)
    nb = sp.neigh(np.arange(n), np.ones(n, bool), k)
    rows = []
    for i, row in enumerate(nb):
        labs = list(sp.lab[row])
        top = max(labs, key=labs.count)
        own = sp.lab[i]
        sims = sp.S[i, row]
        rows.append(dict(name=sp.names[i], hub_moa=own, hub_target=tgt.get(_norm(sp.names[i])), vote=top,
                         votes=labs.count(top), own_votes=labs.count(own), margin=(labs.count(top) - labs.count(own)) / k,
                         mean_sim_voters=float(np.mean([s_ for s_, l_ in zip(sims, labs) if l_ == top])),
                         top_sim=float(sims[0]), neighbours="; ".join(sp.names[j] for j in row),
                         in_v1_pool=own in v1, is_query=sp.names[i] in set(P["lincs_drug"]["queries"])))
    d = pd.DataFrame(rows)
    d.to_csv(out / "labels_all.csv", index=False)
    conf = d[(d.vote != d.hub_moa) & (d.votes >= 4) & d.vote.isin(v1)].sort_values(
        ["margin", "mean_sim_voters"], ascending=False)
    conf.to_csv(out / "labels_suspect.csv", index=False)
    print(f"LINCS candidate pool {n}; vote is a v1 (diagnostic) class with >= 4/5 neighbours and disagrees with the "
          f"Hub: {len(conf)}  (of which in the v1 pool: {conf.in_v1_pool.sum()}, queries: {conf.is_query.sum()})")
    print(f"same rule for any class: {((d.vote != d.hub_moa) & (d.votes >= 4)).sum()}")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(conf.head(15)[["name", "hub_moa", "hub_target", "vote", "votes", "own_votes", "mean_sim_voters", "neighbours"]]
          .round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------------------- 5. kdleak
def kdleak(P, data, bench, out):
    rows, fam = [], {c: re.compile(r) for c, r in GENE_CLASSES.items()}
    df = scored(bench)
    for s in ("k562_family", "rpe1_family"):
        pool, classes = P[s]["pool"], P[s]["classes"]
        names = sorted(pool)
        lab = [pool[n][0] for n in names]
        res = {}
        for L in (2, 3, 4):     # learned prefix rule, leave-one-out: majority class of the other genes with this prefix
            ok = []
            for i, x in enumerate(names):
                same = [lab[j] for j, y in enumerate(names) if j != i and y[:L] == x[:L]]
                ok.append(bool(same) and max(same, key=same.count) == lab[i])
            res[f"prefix{L}_rule"] = float(np.mean(ok))
        # family genes inside the shown signature, and a rule that votes for the family with most members present
        fo, fv, nfam = [], [], []
        for x, c in zip(names, lab):
            genes = set(pool[x][1][:K]) | set(pool[x][2][:K])
            cnt = {cc: sum(bool(fam[cc].match(g)) for g in genes) for cc in classes}
            nfam.append(cnt[c])
            fo.append(cnt[c] > 0)
            best = max(cnt.values())
            fv.append(best > 0 and [cc for cc in classes if cnt[cc] == best] == [c])
        res.update(family_gene_in_sig=float(np.mean(fo)), mean_family_genes=float(np.mean(nfam)),
                   family_gene_rule=float(np.mean(fv)), chance=1 / len(classes))
        # family genes per class
        for c in classes:
            m = [i for i, l in enumerate(lab) if l == c]
            res[f"famfrac::{c}"] = float(np.mean([fo[i] for i in m]))
        # model accuracy from the name alone vs from the evidence
        for cond in ("name_only", "hidden_real", "retr_hidden"):
            x = df[(df.source == s) & (df.condition == cond)]
            for mod, a in x.groupby("model").correct.mean().items():
                res[f"{cond}::{mod}"] = a
        rows.append(dict(source=s, **res))
    d = pd.DataFrame(rows).set_index("source").T
    d.to_csv(out / "kdleak.csv")
    print(d.round(3).to_string())


# ---------------------------------------------------------------------------------------------------- 6. difficulty
def difficulty(P, data, bench, out):
    df = scored(bench)
    rows = []
    for s in SOURCES:
        pool = P[s]["pool"]
        sp = Space(pool)
        qi = [sp.idx[q] for q in P[s]["queries"]]
        nb = sp.neigh(qi, np.ones(len(sp.names), bool), 5)
        for i, row in zip(qi, nb):
            rows.append(dict(source=s, pert=sp.names[i], margin=float(np.mean(sp.lab[row] == sp.lab[i]))))
    m = pd.DataFrame(rows)
    h = df[df.condition == "hidden_real"].groupby(["source", "model", "pert"]).correct.mean().reset_index()
    h = h.merge(m, on=["source", "pert"])
    h["bin"] = pd.cut(h.margin, [-0.01, 0.41, 0.61, 0.81, 1.0], labels=["<=2/5", "3/5", "4/5", "5/5"])
    t = h.groupby(["source", "model", "bin"], observed=True).correct.mean().unstack().round(2)
    n = m.assign(bin=pd.cut(m.margin, [-0.01, 0.41, 0.61, 0.81, 1.0], labels=["<=2/5", "3/5", "4/5", "5/5"])) \
        .groupby(["source", "bin"], observed=True).size().unstack()
    t.to_csv(out / "difficulty.csv")
    m.to_csv(out / "difficulty_margin.csv", index=False)
    print("queries per kNN-margin bin (fraction of the 5 nearest neighbours in the true class):\n" + n.to_string())
    print("\nhidden_real accuracy by margin bin:\n" + t.to_string())
    # per-item spread: fraction of models right per query (drug sources, models with all drug items)
    sp_ = h[h.source.isin(DRUG)].groupby(["source", "pert"]).correct.mean()
    print("\nper-query fraction of (model, sample) answers correct, drug sources: quantiles\n"
          + sp_.groupby("source").describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_string())


# ---------------------------------------------------------------------------------------------------- figure
def figure(P, data, bench, out, fig_dir: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    from dnaharness.bench import style
    from dnaharness.bench.style import (BLUE_X, GOLD_X, INK, INK2, LILAC_X, SAND, TEAL, TEAL_L, TEAL_M)
    import yaml

    lad = pd.read_csv(out / "ladder.csv")
    bas = pd.read_csv(out / "baselines.csv")
    te = pd.read_csv(out / "hallmark_tests.csv")
    pr = pd.read_csv(out / "hallmark_profiles.csv")
    sh = pd.read_csv(out / "splithalf.csv").dropna(subset=["cls"])
    sh = sh[sh.n_selected >= 2]
    nl = pd.read_csv(out / "filter_null.csv")
    SL = {"lincs_drug": "LINCS drugs", "thp1_drug": "THP-1 drugs (2026)", "k562_family": "K562 knockdowns",
          "rpe1_family": "RPE1 knockdowns"}

    fig = plt.figure(figsize=(7.4, 10.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.6, 1.0], hspace=0.8, wspace=0.28)
    # (a) ladder
    ax = fig.add_subplot(gs[0, :])
    rungs = ["options_only", "scrambled", "real", "retrieval"]
    rl = ["options\nonly", "scram-\nbled", "real", "+ neigh-\nbours"]
    d = lad[lad.subset == "es"]
    xt, xl = [], []
    for si, s in enumerate(SOURCES):
        x0 = si * 5
        xs = x0 + np.arange(4)
        xt += list(xs)
        xl += rl
        x = d[d.source == s]
        ch = x[x.model == "chance"].acc.iloc[0]
        mj = x[x.model == "majority class"].acc.iloc[0]
        ax.hlines(ch, xs[0] - 0.4, xs[-1] + 0.4, color=SAND, lw=1.2, ls=(0, (3, 2)), zorder=1)
        ax.plot([xs[0]], [mj], marker="_", ms=12, color=INK2, mew=1.6, zorder=3)
        for mod in sorted(set(x.model) - {"chance", "majority class", "kNN vote"}):
            y = x[x.model == mod].set_index("rung").acc.reindex(rungs[1:])
            fr = mod in style.FRONTIER
            ax.plot(xs[1:], y.values, color=TEAL if fr else TEAL_L, lw=1.0 if fr else 0.9, marker="o",
                    ms=2.8 if fr else 2.4, zorder=4 if fr else 3, alpha=0.95)
        best = x[(x.rung == "real") & ~x.model.isin(["kNN vote"])].sort_values("acc").iloc[-1]
        y = x[x.model == best.model].set_index("rung").reindex(rungs[1:])
        ax.errorbar(xs[2], best.acc, yerr=[[best.acc - best.lo], [best.hi - best.acc]], color=TEAL, lw=1, capsize=2,
                    zorder=5)
        xa = lad[(lad.subset == "all") & (lad.source == s) & (lad.model == "kNN vote")]   # ES = kNN-right by construction
        yk = xa.set_index("rung").acc.reindex(rungs[1:])
        ax.plot(xs[1:], yk.values, color=INK, lw=1.1, ls=(0, (4, 2)), marker="s", ms=3, zorder=6)
        ax.text(x0 + 1.5, 1.13, SL[s], ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(xt, xl, fontsize=6.8)
    ax.set_ylim(0, 1.1)
    ax.set_xlim(-0.6, 18.6)
    ax.set_ylabel("accuracy (name hidden)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    style.panel(ax, "a", "Signal ladder: accuracy needs the signature", pad=16)
    h_a = [Line2D([], [], color=TEAL, marker="o", ms=3, lw=1), Line2D([], [], color=TEAL_L, marker="o", ms=3, lw=1),
           Line2D([], [], color=INK, ls=(0, (4, 2)), marker="s", ms=3, lw=1.1),
           Line2D([], [], color=INK2, marker="_", ms=10, mew=1.6, lw=0),
           Line2D([], [], color=SAND, ls=(0, (3, 2)), lw=1.2)]
    l_a = ["frontier models", "Qwen3 8B/14B/32B", "kNN vote (all queries)", "majority class", "chance"]
    ax.legend(h_a, l_a, ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)

    # (b) Hallmark heatmap, drug classes, pre-registered cells outlined
    ax = fig.add_subplot(gs[1, :])
    pre = yaml.safe_load(PREREG.read_text())
    rows_ = [(s, c) for s in DRUG for c in P[s]["classes"]]
    x = pr[(pr.lists == "shown") & pr.source.isin(DRUG)]
    exp_cells = {}
    for s, c in rows_:
        e = pre["drugs"][s][c]
        if e.get("primary"):
            exp_cells[(s, c, e["primary"]["pathway"])] = ("primary", e["primary"]["direction"])
        for t in e.get("secondary") or []:
            exp_cells.setdefault((s, c, t["pathway"]), ("secondary", t["direction"]))
    cols = []
    for (_, _, h) in exp_cells:
        if h not in cols:
            cols.append(h)
    for s, c in rows_:                      # plus each class's strongest Hallmark (not cherry-picked)
        y = x[(x.source == s) & (x.cls == c)]
        h = y.loc[y.score.abs().idxmax(), "hallmark"]
        if h not in cols:
            cols.append(h)
    M = np.array([[x[(x.source == s) & (x.cls == c) & (x.hallmark == h)].score.iloc[0] for h in cols] for s, c in rows_])
    # scale per source so LINCS (~245-gene source lists, 12k universe) and THP-1 are comparable: z over the pool
    vmax = np.nanpercentile(np.abs(M), 97)
    im = ax.imshow(np.clip(M, -vmax, vmax), cmap=style.DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    st = te[(te.lists == "shown")].set_index(["source", "cls", "pathway"])
    for (s, c, h), (role, dr) in exp_cells.items():
        i, j = rows_.index((s, c)), cols.index(h)
        status = st.loc[(s, c, h)].status if (s, c, h) in st.index else ""
        if isinstance(status, pd.Series):
            status = status.iloc[0]
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6 if role == "primary" else 0.8,
                               ls="-" if role == "primary" else (0, (2, 1.5)), zorder=5))
        mark = {"confirmed": "✓", "partial": "~", "not confirmed": "×"}.get(status, "")
        ax.text(j, i, ("▲" if dr == "up" else "▼") + mark, ha="center", va="center", fontsize=5.6, color=INK, zorder=6)
    ylab = [f"{c}" + (" [THP-1]" if s == "thp1_drug" else "") for s, c in rows_]
    ax.set_yticks(range(len(rows_)), ylab, fontsize=7)
    short = {"PI3K/AKT/mTOR  Signaling": "PI3K/AKT/mTOR", "TNF-alpha Signaling via NF-kB": "TNFα via NF-κB",
             "Wnt-beta Catenin Signaling": "Wnt/β-catenin", "Unfolded Protein Response": "Unfolded protein resp.",
             "Cholesterol Homeostasis": "Cholesterol homeost.", "Oxidative Phosphorylation": "OXPHOS"}
    ax.set_xticks(range(len(cols)), [short.get(h, h) for h in cols], rotation=50, ha="right", fontsize=6.8)
    ax.axhline(len(P["lincs_drug"]["classes"]) - 0.5, color=INK, lw=1.2)
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("class-mean signed enrichment\n($-\\log_{10}p_{up} + \\log_{10}p_{down}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    prim = te[(te.lists == "shown") & (te.role == "primary") & (te.modality == "drug")]
    n_conf, n_any = (prim.status == "confirmed").sum(), len(prim)
    style.panel(ax, "b", "Pre-registered Hallmark pathways (outlined)", pad=14)
    ax.text(0.5, 1.01, f"primary solid, secondary dashed; ✓ rank ≤ 5 of 50 and class-vs-rest p < 0.05, ~ one of the two, "
                       f"× neither (primary ✓ {n_conf}/{n_any})", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7, color=INK2)

    # (c) baselines vs best model, queries, name hidden
    ax = fig.add_subplot(gs[2, 0])
    meths = ["kNN vote (k=3)", "logistic regression", "marker rule (data markers)",
             "textbook rule (pre-registered genes)", "Hallmark centroid"]
    colors = [TEAL, TEAL_M, TEAL_L, BLUE_X, LILAC_X, GOLD_X]
    q = bas[bas.subset == "queries"]
    w = 0.13
    for si, s in enumerate(SOURCES):
        y = q[q.source == s]
        bm = y[y.method.str.startswith("best model")]
        for mi, m in enumerate(meths + ["best"]):
            r = bm.iloc[0] if m == "best" else (y[y.method == m].iloc[0] if (y.method == m).any() else None)
            if r is None:
                continue
            xx = si + (mi - 2.5) * w
            ax.bar(xx, r.acc, w * 0.95, color=colors[mi], zorder=3)
            ax.errorbar(xx, r.acc, yerr=[[r.acc - r.lo], [r.hi - r.acc]], color=INK2, lw=0.6, capsize=0, zorder=4)
        ch = y.chance.dropna().iloc[0]
        ax.hlines(ch, si - 0.45, si + 0.45, color=SAND, lw=1.4, ls=(0, (3, 2)), zorder=5)
    ax.set_xticks(range(4), ["LINCS", "THP-1", "K562", "RPE1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy on all queries (LOO)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    style.panel(ax, "c", "Solvable many ways", fontsize=10)
    h_c = [Patch(color=c_) for c_ in colors] + [Line2D([], [], color=SAND, ls=(0, (3, 2)), lw=1.4)]
    l_c = ["kNN vote", "logistic regr.", "data-marker rule", "textbook genes", "Hallmark centroid",
           "best LLM, name hidden", "chance"]

    # (d) nested split-half
    ax = fig.add_subplot(gs[2, 1])
    per = sh.groupby(["source", "split"]).agg(sel=("recall_selection", "mean"), held=("recall_heldout_vsA", "mean"),
                                              chance=("chance", "first")).reset_index()
    rng = np.random.default_rng(0)
    for si, s in enumerate(SOURCES):
        y = per[per.source == s]
        for off, col, cc in ((-0.17, "sel", TEAL_L), (0.17, "held", TEAL)):
            v = y[col].to_numpy()
            ax.scatter(si + off + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=cc, zorder=3, lw=0)
            ax.hlines(v.mean(), si + off - 0.12, si + off + 0.12, color=INK, lw=1.2, zorder=4)
        ax.hlines(y.chance.mean(), si - 0.4, si + 0.4, color=SAND, lw=1.4, ls=(0, (3, 2)), zorder=2)
        n0 = nl[(nl.source == s) & (nl.perm != "real")].n_pass
        ax.text(si, 0.03, f"null: {int(n0.max())}", ha="center", fontsize=6.3, color=INK2)
    ax.axhline(MIN_RECALL, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(range(4), ["LINCS", "THP-1", "K562", "RPE1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro recall of selected classes")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    style.panel(ax, "d", "Filter replicates out of sample", fontsize=10)
    h_d = [Line2D([], [], marker="o", color=TEAL_L, lw=0, ms=4), Line2D([], [], marker="o", color=TEAL, lw=0, ms=4)]
    l_d = ["selection half", "held-out half"]
    style.legend_box(fig, h_c + h_d, l_c + l_d, ncol=5, y=0.075, fontsize=7.2)
    style.save(fig, fig_dir, "fig_validity")

    # appendix: knockdown heatmap
    kd = [(s, c) for s in ("k562_family", "rpe1_family") for c in P[s]["classes"]]
    x = pr[(pr.lists == "shown") & pr.source.isin(["k562_family", "rpe1_family"])]
    cells = {}
    for s, c in kd:
        e = pre["knockdowns"][s][c]
        if e.get("primary"):
            cells[(s, c, e["primary"]["pathway"])] = ("primary", e["primary"]["direction"])
        for t in e.get("secondary") or []:
            cells.setdefault((s, c, t["pathway"]), ("secondary", t["direction"]))
    cols = []
    for (_, _, h) in cells:
        if h not in cols:
            cols.append(h)
    for s, c in kd:
        y = x[(x.source == s) & (x.cls == c)]
        h = y.loc[y.score.abs().idxmax(), "hallmark"]
        if h not in cols:
            cols.append(h)
    M = np.array([[x[(x.source == s) & (x.cls == c) & (x.hallmark == h)].score.iloc[0] for h in cols] for s, c in kd])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    vmax = np.nanpercentile(np.abs(M), 97)
    im = ax.imshow(np.clip(M, -vmax, vmax), cmap=style.DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for (s, c, h), (role, dr) in cells.items():
        i, j = kd.index((s, c)), cols.index(h)
        r = st.loc[(s, c, h)] if (s, c, h) in st.index else None
        status = (r.status.iloc[0] if isinstance(r, pd.DataFrame) else r.status) if r is not None else ""
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6 if role == "primary" else 0.8,
                               ls="-" if role == "primary" else (0, (2, 1.5)), zorder=5))
        mark = {"confirmed": "✓", "partial": "~", "not confirmed": "×"}.get(status, "")
        ax.text(j, i, ("▲" if dr == "up" else "▼") + mark, ha="center", va="center", fontsize=6, color=INK)
    ax.set_yticks(range(len(kd)), [f"{c.split(' (')[0]} [{'K562' if s.startswith('k562') else 'RPE1'}]" for s, c in kd],
                  fontsize=7)
    ax.set_xticks(range(len(cols)), [short.get(h, h) for h in cols], rotation=50, ha="right", fontsize=7)
    ax.axhline(len(P["k562_family"]["classes"]) - 0.5, color=INK, lw=1.2)
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("class-mean signed enrichment", fontsize=7)
    style.panel(ax, "a", "Knockdown families vs Hallmarks (weaker pre-registration)", fontsize=10)
    style.save(fig, fig_dir, "fig_validity_kd")

    # appendix: sensitivity + transfer
    sen = pd.read_csv(out / "sensitivity.csv")
    tr = pd.read_csv(out / "transfer.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.75))
    ax = axs[0]
    combos = sen[sen.source == "lincs_drug"][["topn", "sim", "k"]].apply(tuple, axis=1).tolist()
    for si, s in enumerate(SOURCES):
        y = sen[sen.source == s]
        ax.scatter(np.full(len(y), si) + np.random.default_rng(si).uniform(-0.25, 0.25, len(y)), y.knn_acc_v1_queries,
                   s=8, c=[TEAL if (r.topn == 50 and r.sim == "signed cos" and r.k == 3) else TEAL_L for r in y.itertuples()],
                   zorder=3)
        v1 = y[(y.topn == 50) & (y.sim == "signed cos") & (y.k == 3)].iloc[0]
        ax.text(si, 0.05, f"pass {y.n_pass.min()}–{y.n_pass.max()}\n(v1 {v1.n_pass})", ha="center", fontsize=6.3,
                color=INK2)
    ax.set_xticks(range(4), ["LINCS", "THP-1", "K562", "RPE1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("kNN accuracy, v1 queries")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    style.panel(ax, "a", f"27 filter settings (k × top-N × similarity)", fontsize=10)
    ax = axs[1]
    t = tr[tr.setup.str.startswith("v1") | tr.setup.str.startswith("knock") | tr.setup.str.contains(">=3")]
    def _lbl(r):
        d = r.direction.replace(" library", "").replace(" -> ", "→")
        st = (r.setup.replace("v1 THP-1 classes (4)", "4 THP-1 classes").replace("v1 LINCS classes (11)", "11 LINCS classes")
              .replace("all shared MoAs, >=3 in both", "all shared MoAs").replace(", compounds not in both", ", new cpds")
              .replace("knockdowns, shared v1 classes", "6 KD classes"))
        return f"{d}: {st}"
    lbl = [_lbl(r) for r in t.itertuples()]
    yy = np.arange(len(t))[::-1]
    ax.barh(yy, t.acc, color=TEAL, height=0.6, zorder=3)
    ax.scatter(t.chance, yy, marker="|", s=80, color=INK2, zorder=4)
    ax.scatter(t.perm_mean, yy, marker="|", s=80, color=SAND, zorder=4)
    ax.set_yticks(yy, lbl, fontsize=6.3)
    ax.legend([Line2D([], [], color=INK2, marker="|", lw=0, ms=8), Line2D([], [], color=SAND, marker="|", lw=0, ms=8)],
              ["chance", "label-permutation mean"], fontsize=6.3, loc="center right", frameon=True, framealpha=1, edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_xlabel("kNN accuracy across datasets")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    style.panel(ax, "b", "Cross-dataset transfer", fontsize=10)
    style.save(fig, fig_dir, "fig_validity_sens")


# ---------------------------------------------------------------------------------------------------- main
CMDS = dict(ladder=ladder, leakage=leakage, baselines=baselines, hallmark=hallmark, splithalf=splithalf,
            sensitivity=sensitivity, transfer=transfer, labels=labels, kdleak=kdleak, difficulty=difficulty)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=list(CMDS) + ["all", "figure", "check"])
    ap.add_argument("--data", type=Path, default=S / "pilot_perturb/data")
    ap.add_argument("--bench", type=Path, default=S / "bench/v1")
    ap.add_argument("--out", type=Path, default=S / "bench/v1_validity")
    ap.add_argument("--fig", type=Path, default=REPO / "benchmark/figures")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    P = pools(a.data, a.bench)
    if a.cmd == "check":            # the fast kNN reproduces build.select_classes / stats.json exactly
        stats = json.loads((a.bench / "stats.json").read_text())
        for s in SOURCES:
            cand = P[s]["cand"]
            cnt = Counter(v[0] for v in cand.values())
            sp = Space({n: v for n, v in cand.items() if cnt[v[0]] >= MIN_N})
            keep, rec, hit = sp.select()
            ok = keep == set(stats[s]["classes"]) and all(
                abs(rec[c] - stats[s]["classes"][c]["knn_recall"]) < 1e-3 for c in keep)
            acc = np.mean([hit[q] for q in P[s]["queries"]])
            print(s, "classes+recall match:", ok, "| kNN on queries", round(acc, 3), "vs", stats[s]["knn_query_acc"])
        return
    if a.cmd == "figure":
        figure(P, a.data, a.bench, a.out, a.fig)
        return
    for name, fn in CMDS.items():
        if a.cmd in (name, "all"):
            print(f"\n==================== {name}")
            fn(P, a.data, a.bench, a.out)


if __name__ == "__main__":
    main()
