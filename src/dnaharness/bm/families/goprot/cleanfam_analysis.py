"""Measurement for the contamination-clean bm-goprot within-family property readout.

One code path, two item sets, so the headline is comparable line by line:

  clean      the pairs cleanfam.py builds - neither member is in the released post-training set
  published  the study's own pairs (R/bm/goprot/pairs/pairs.jsonl), 78.4% of whose proteins are

Arms follow BioMirage B.3.2 / probes.py cmd_family exactly (StandardScaler + L2 logistic regression,
GroupKFold on InterPro family so the probe never sees a test family, AUROC inside each family, families
averaged with equal weight, family bootstrap for every CI):

  text: InterPro2GO rule / GO-GPT rule     the two symbolic rules
  text probe        InterPro multi-hot || GO-GPT (propagated) multi-hot || both rules
  text_ip probe     InterPro multi-hot || InterPro2GO rule || organism one-hot  (the InterPro-only text
                    the model sees in the `no_gogpt` conditions - the headline's text comparator)
  bio <feat>        ESM3 layer-37 features
  joint / joint_ip  bio || text / bio || text_ip
  mlp ...           one hidden layer of 256 on the same folds
  <model>:<cond>    BioReason-Pro's own property call, scored as BioMirage does (asserted = corr if y
                    else 1-corr), from the native-arm answers

Subcommands:
  probes     the AUROC table, the per-family table, residual (joint - text) and gap (joint - model)
  homology   max ESM3 cosine from every pair member to the 105,354 in-window post-training proteins
  strata     within-family AUROC by quartile of that similarity (the graded-novelty axis)
  prereg     writes the pre-registered expectation BEFORE any model number exists
  report     assembles results/bm/goprot/cleanfam/tables.txt from the CSVs above
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()

from dnaharness.bm.families.goprot import analysis as AN  # noqa: E402
from dnaharness.bm.families.goprot import cleanfam as CF  # noqa: E402
from dnaharness.bm.families.goprot import probes as PR  # noqa: E402

SETS = ["clean", "published"]
MODEL_CONDS = ["wt", "shuf_esm3", "no_gogpt", "no_gogpt_shuf_esm3"]
# the arms the deliverable table names, in order
KEY_ARMS = ["trivial: length probe", "trivial: n_interpro probe",
            "trivial: length+n_interpro probe", "text_ip+triv probe",
            "text: InterPro2GO rule", "text_ip probe", "text_ip probe [inner-CV C]", "text probe",
            "text: GO-GPT rule", "bio raw_all_mean", "bio raw_all_mean [inner-CV C]",
            "bio raw_body_meanmax [inner-CV C]", "joint_ip raw_all_mean",
            "joint_ip raw_all_mean [inner-CV C]", "joint raw_all_mean",
            "mlp bio raw_body_meanmax", "mlp joint_ip raw_body_meanmax"]
IP_TEXT_ARMS = ["text: InterPro2GO rule", "text_ip probe", "text_ip probe [inner-CV C]",
                "text_ip+triv probe", "text_ip+triv probe [inner-CV C]"]
BIO_ARMS = ["bio raw_all_mean", "bio raw_all_mean [inner-CV C]", "bio raw_body_meanmax [inner-CV C]"]
JOINT_IP_ARMS = ["joint_ip raw_all_mean", "joint_ip raw_all_mean [inner-CV C]",
                 "mlp joint_ip raw_body_meanmax"]


# --------------------------------------------------------------------------------------- item frames
def _seq_duplicates_of_training():
    """Clean accessions whose SEQUENCE is identical to a post-training protein's (3.5% of members).

    These are label-clean by accession but not in effect: the model saw that exact sequence with its
    labels under another accession. homology_kmer.csv records them; this is a sensitivity filter.
    """
    p = CF.RESULTS3 / "homology_kmer.csv"
    if not p.exists():
        return set()
    h = pd.read_csv(p)
    return set(h[(h.item_set == "clean") & h.self_in_pool].accession)


def _clean_pairs(max_per_family: int = 0, require_noiea: bool = False, drop_seq_dup: bool = False):
    """The clean pairs after the chosen per-family cap (and the optional member filters)."""
    mem = {r["accession"]: r for r in CF._jsonl(CF.FAM3 / "members.jsonl")}
    dup = _seq_duplicates_of_training() if drop_seq_dup else set()
    out = []
    for p in CF._jsonl(CF.FAM3 / "pairs.jsonl"):
        if max_per_family and p.get("source") != "published_clean" and p["fam_rank"] >= max_per_family:
            continue
        if require_noiea and not all(mem[p[k]]["go_noiea"] for k in ("a", "b")):
            continue
        if dup and (p["a"] in dup or p["b"] in dup):
            continue
        out.append(p)
    return out, mem


def _clean_rows(max_per_family: int = 0, require_noiea: bool = False, drop_seq_dup: bool = False):
    """One row per (category, protein) of the clean pairs, with the label and the shared family."""
    pairs, mem = _clean_pairs(max_per_family, require_noiea, drop_seq_dup)
    rows = []
    for p in pairs:
        for side, y in (("a", 1), ("b", 0)):
            r = mem[p[side]]
            rows.append({"cat": p["category"], "acc": p[side], "y": y, "fam": p["shared_interpro"],
                         "spec": p[f"spec_{side}"], "seq": r["sequence"], "organism": r["organism"],
                         "pair": f"{p['category']}:{p['a']}__{p['b']}", "source": p.get("source", "cleanfam")})
    df = pd.DataFrame(rows)
    # a protein can sit in several pairs of one category; the probe sees it once, with its one label
    df = df.drop_duplicates(["cat", "acc"]).reset_index(drop=True)
    return df


def _published_rows():
    man = pd.read_parquet(G.MANIFEST)
    man = man[man.subsets.map(lambda s: "family" in list(s))]
    rows = []
    for r in man.itertuples():
        specs, fam, lab = json.loads(r.specs), json.loads(r.family), json.loads(r.label)
        for cat, y in lab.items():
            rows.append({"cat": cat, "acc": r.accession, "y": int(y), "fam": fam[cat], "spec": specs[cat],
                         "seq": r.sequence, "organism": r.organism, "pair": "", "source": "published"})
    return pd.DataFrame(rows)


def _attach_features(df, ip_cache, i2g, gg, pos, E, dag, uniprot_ip=None):
    df = df.copy()
    df["ip"] = [PR.interpro_ids(x, ip_cache, (uniprot_ip or {}).get(x)) for x in df.acc]
    df["gg"] = [gg.get(G.seq_key(s, o), []) for s, o in zip(df.seq, df.organism)]
    df["gg_prop"] = [sorted(dag.propagate(set(x))) for x in df.gg]
    df["i2g_prop"] = [sorted(dag.propagate({t for i in ip for t in i2g.get(i, ())})) for ip in df.ip]

    def readout(spec):
        return spec.get("require") or spec.get("forbid")
    df["rule_i2g"] = [float(any(dag.any_under(set(t), x) for x in readout(s)))
                      for t, s in zip(df.i2g_prop, df.spec)]
    df["rule_gg"] = [float(any(dag.any_under(set(t), x) for x in readout(s)))
                     for t, s in zip(df.gg_prop, df.spec)]
    missing = [k for k in df.seq if G.emb_key(k) not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} proteins lack ESM3 features (first {missing[0][:30]})")
    for f in ("raw_all_mean", "rl_all_mean"):
        df[f] = list(E[f][[pos[G.emb_key(s)] for s in df.seq]])
    df["raw_body_meanmax"] = [np.concatenate([E["raw_body_mean"][pos[G.emb_key(s)]],
                                              E["raw_body_max"][pos[G.emb_key(s)]]]) for s in df.seq]
    return df


# ------------------------------------------------------------------------------------- model property
def _clean_model_rows(model, dag):
    """property_rows for the clean run dir (analysis.property_rows, but family goprot-cleanfam)."""
    from dnaharness.bm import bm_scoring
    from dnaharness.bm.collect import load_index
    base = G.ROOT / "bm_runs" / "goprot-cleanfam" / model
    if not base.exists():
        return None
    recs, seen = [], set()
    for p in sorted(base.glob("*/answers*.jsonl")):
        if p.name.endswith(".merged"):
            continue
        for line in open(p):
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("answer") or d["task_name"] in seen:
                continue
            seen.add(d["task_name"])
            recs.append(d)
    if not recs:
        return None
    idx = load_index("goprot-cleanfam")
    df = pd.DataFrame(recs).merge(idx, on="task_name", how="inner", validate="many_to_one")
    df["pred"] = [frozenset(bm_scoring.parse_go(x)) for x in df.answer]
    out = {}
    for r in df.itertuples():
        for cat, y in (r.label or {}).items():
            key = (cat, r.item_id)
            row = out.setdefault(key, {"cat": cat, "acc": r.item_id, "y": int(y), "fam": r.family[cat],
                                       "spec": r.specs[cat]})
            corr = float(AN.satisfies(dag, r.pred, row["spec"]))
            row[r.condition] = corr if y == 1 else 1.0 - corr
            row[f"{r.condition}__correct"] = corr
    t = pd.DataFrame(list(out.values()))
    print(f"[model] {model}: {len(df)} answers, {len(t)} (category, protein) rows, conditions "
          f"{sorted(set(df.condition))}", flush=True)
    return t


def _published_model_rows(model):
    p = G.RESULTS / f"{model}.property_rows.csv"
    if not p.exists():
        print(f"[model] no {p}; the published model arm will be missing")
        return None
    return pd.read_csv(p)


# ------------------------------------------------------------------------------------------- scoring
def score_set(name, df, model_rows, folds=5, with_mlp=True):
    """Every arm's per-family AUROC for one item set. Returns the long per-family frame."""
    per_family, model_cols = [], []
    df = df.copy()
    for m, t in (model_rows or {}).items():
        if t is None:
            continue
        cols = [c for c in MODEL_CONDS if c in t.columns]
        tt = t.rename(columns={c: f"{m}:{c}" for c in cols})
        df = df.merge(tt[["cat", "acc"] + [f"{m}:{c}" for c in cols]], on=["cat", "acc"], how="left")
        model_cols += [f"{m}:{c}" for c in cols]
    for cat in G.PROPERTY_CATS:
        s = df[df.cat == cat].reset_index(drop=True)
        if len(s) < 10 or s.y.nunique() < 2:
            print(f"[{name}] {cat}: only {len(s)} proteins, skipped", flush=True)
            continue
        y, g = s.y.values, s.fam.values
        L = np.array([[len(x)] for x in s.seq], np.float32)
        NIP = np.array([[len(x)] for x in s.ip], np.float32)
        ipv, ggv = PR.vocab_of(s.ip, 2), PR.vocab_of(s.gg_prop, 3)
        T = np.hstack([PR.multihot(s.ip, ipv), PR.multihot(s.gg_prop, ggv),
                       s[["rule_i2g", "rule_gg"]].values])
        orgs = sorted(set(s.organism))
        TI = np.hstack([PR.multihot(s.ip, ipv), s[["rule_i2g"]].values,
                        PR.multihot([[o] for o in s.organism], orgs)])
        # InterPro-only text PLUS the two trivial covariates: the comparator that makes the ESM3
        # residual mean "signal beyond annotation text, sequence length and annotation depth"
        TIL = np.hstack([TI, L, NIP])
        bio = {f: np.stack(s[f].values) for f in ("raw_all_mean", "rl_all_mean", "raw_body_meanmax")}
        scores = {"text: InterPro2GO rule": s.rule_i2g.values, "text: GO-GPT rule": s.rule_gg.values}
        # trivial control: a within-family readout must not be separable by sequence length alone.
        # ESM3's raw_all_mean is a mean over L+2 positions, so a length-driven contrast would show up
        # as probe signal that has nothing to do with protein function.
        scores["trivial: length probe"] = PR.probe_scores(L, y, g)
        scores["trivial: n_interpro probe"] = PR.probe_scores(NIP, y, g)
        scores["trivial: length+n_interpro probe"] = PR.probe_scores(np.hstack([L, NIP]), y, g)
        for tag, fn in (("", PR.probe_scores), (" [inner-CV C]", PR.probe_scores_cv)):
            scores[f"text probe{tag}"] = fn(T, y, g)
            scores[f"text_ip probe{tag}"] = fn(TI, y, g)
            scores[f"text_ip+triv probe{tag}"] = fn(TIL, y, g)
            for f, X in bio.items():
                scores[f"bio {f}{tag}"] = fn(X, y, g)
                scores[f"joint {f}{tag}"] = fn(np.hstack([X, T]), y, g)
                scores[f"joint_ip {f}{tag}"] = fn(np.hstack([X, TI]), y, g)
        if with_mlp:
            scores["mlp joint_ip raw_body_meanmax"] = PR.mlp_scores(
                np.hstack([bio["raw_body_meanmax"], TI]), y, g)
            scores["mlp bio raw_body_meanmax"] = PR.mlp_scores(bio["raw_body_meanmax"], y, g)
        for c in model_cols:
            if c in s.columns and s[c].notna().mean() >= 0.95:
                scores[c] = s[c].values
            elif c in s.columns:
                print(f"[{name}] {cat}: {c} only {s[c].notna().mean():.2f} covered, dropped", flush=True)
        for k, v in scores.items():
            for f, auc in AN.within_family_auroc(v, y, g).items():
                per_family.append({"item_set": name, "cat": cat, "arm": k, "family": f, "auroc": auc})
        print(f"[{name}] {cat}: {len(s)} proteins, {len(set(g))} families, "
              f"{int((y == 1).sum())} positive, text dims {T.shape[1]}/{TI.shape[1]}", flush=True)
    return pd.DataFrame(per_family), model_cols


def _table(pf, n_items):
    rows = []
    for (st, cat), sub in [((st, c), pf[(pf.item_set == st) & ((pf.cat == c) if c != "ALL" else True)])
                           for st in sorted(set(pf.item_set)) for c in G.PROPERTY_CATS + ["ALL"]]:
        for arm, g in sub.groupby("arm"):
            lo, hi = AN.family_ci(g.auroc.values)
            rows.append({"item_set": st, "property": cat, "arm": arm, "n_families": len(g),
                         "n_pairs": n_items.get((st, cat), {}).get("pairs", np.nan),
                         "n_proteins": n_items.get((st, cat), {}).get("proteins", np.nan),
                         "within_family_auroc": g.auroc.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def _deltas(pf, model_cols):
    """Paired per-family differences with family-clustered bootstrap CIs."""
    out = []
    for st in sorted(set(pf.item_set)):
        for cat in G.PROPERTY_CATS + ["ALL"]:
            sub = pf[(pf.item_set == st) & ((pf.cat == cat) if cat != "ALL" else True)]
            if not len(sub):
                continue
            wide = sub.pivot_table(index=["cat", "family"], columns="arm", values="auroc")
            have = [c for c in IP_TEXT_ARMS if c in wide.columns]
            if not have:
                continue
            best_ip = max(have, key=lambda t: wide[t].mean())
            best_any_text = max([c for c in IP_TEXT_ARMS + ["text probe", "text: GO-GPT rule"]
                                 if c in wide.columns], key=lambda t: wide[t].mean())
            tests = []
            for a_ in BIO_ARMS + JOINT_IP_ARMS + ["joint raw_all_mean"]:
                if a_ in wide.columns:
                    tests.append((a_, best_ip, "residual vs best InterPro-only text"))
                    tests.append((a_, best_any_text, "residual vs best text (any channel)"))
            # fixed arms as well, so the clean and published rows compare line by line even when the
            # data-chosen "best text" arm differs between them
            for a_ in ("bio raw_all_mean", "joint_ip raw_all_mean"):
                for b_ in ("text_ip probe", "text probe"):
                    if a_ in wide.columns and b_ in wide.columns:
                        tests.append((a_, b_, "residual vs fixed text arm"))
            for m in [c for c in model_cols if c in wide.columns]:
                for a_ in BIO_ARMS + JOINT_IP_ARMS:
                    if a_ in wide.columns:
                        tests.append((a_, m, "gap probe - model"))
            for m in [c for c in model_cols if c in wide.columns]:
                if best_ip in wide.columns:
                    tests.append((best_ip, m, "text - model"))
            for a_, b_, kind in tests:
                d = (wide[a_] - wide[b_]).dropna().values
                if not len(d):
                    continue
                lo, hi = AN.family_ci(d)
                out.append({"item_set": st, "property": cat, "arm": a_, "minus": b_, "kind": kind,
                            "delta": d.mean(), "ci_lo": lo, "ci_hi": hi, "n_families": len(d)})
    return pd.DataFrame(out)


def cmd_probes(a):
    dag = AN._dag()
    i2g = PR.load_interpro2go()
    gg = PR.load_gogpt_terms()
    pos, E = PR.load_emb()
    ip_pub = json.load(open(G.INTERPRO_CACHE))
    ip_clean = json.load(open(CF.IPC3)) if CF.IPC3.exists() else {}
    CF.RESULTS3.mkdir(parents=True, exist_ok=True)

    frames, n_items, pfs, all_model_cols = {}, {}, [], []
    for name in a.sets:
        if name == "clean":
            raw = _clean_rows(a.max_per_family, a.require_noiea, a.drop_seq_dup)
            up = {r["accession"]: r["uniprot_interpro"] for r in CF._jsonl(CF.FAM3 / "members.jsonl")}
            df = _attach_features(raw, ip_clean, i2g, gg, pos, E, dag, up)
            models = {m: _clean_model_rows(m, dag) for m in a.models}
            pairs, _ = _clean_pairs(a.max_per_family, a.require_noiea, a.drop_seq_dup)
        else:
            raw = _published_rows()
            df = _attach_features(raw, ip_pub, i2g, gg, pos, E, dag)
            models = {m: _published_model_rows(m) for m in a.models}
            pairs = [json.loads(l) for l in open(G.FAM / "pairs" / "pairs.jsonl")]
            pairs = [dict(p, a=p["a"]["accession"], b=p["b"]["accession"]) for p in pairs
                     if p["category"] in G.PROPERTY_CATS]
        for cat in G.PROPERTY_CATS + ["ALL"]:
            pp = pairs if cat == "ALL" else [p for p in pairs if p["category"] == cat]
            ss = df if cat == "ALL" else df[df.cat == cat]
            n_items[(name, cat)] = {"pairs": len(pp), "proteins": len(set(ss.acc)),
                                     "families": len(set(ss.fam))}
        frames[name] = df
        pf, mc = score_set(name, df, models, with_mlp=not a.no_mlp)
        pfs.append(pf)
        all_model_cols += [c for c in mc if c not in all_model_cols]
    pf = pd.concat(pfs, ignore_index=True)
    sfx = f"_{a.tag}" if a.tag else ""
    pf.to_csv(CF.RESULTS3 / f"probe_family_perfamily{sfx}.csv", index=False)
    rt = _table(pf, n_items)
    rt.to_csv(CF.RESULTS3 / f"probe_family{sfx}.csv", index=False)
    dt = _deltas(pf, all_model_cols)
    dt.to_csv(CF.RESULTS3 / f"probe_family_deltas{sfx}.csv", index=False)
    json.dump({"max_per_family": a.max_per_family, "require_noiea": a.require_noiea,
               "drop_seq_dup": a.drop_seq_dup,
               "models": a.models, "sets": a.sets,
               "n_items": {f"{k[0]}|{k[1]}": v for k, v in n_items.items()},
               "model_cols": all_model_cols},
              open(CF.RESULTS3 / f"probe_family_meta{sfx}.json", "w"), indent=1)
    with pd.option_context("display.width", 250, "display.max_rows", 1000):
        print(rt[rt.arm.isin(KEY_ARMS + all_model_cols)].round(3).to_string(index=False))
        print(dt[dt.kind != "residual vs best text (any channel)"].round(3).to_string(index=False))


def cmd_balance(a):
    """Positive/negative balance of each item set: what a probe could separate on without any biology.

    Checked because the clean pairs are built from the whole of Swiss-Prot rather than 8 model
    organisms, and because BioMirage's negative side only has to LACK the readout GO term - it need not
    be an annotated protein. Both are properties the published set shares, but if they differ in degree
    between the two sets, a probe AUROC difference could be bookkeeping rather than signal.
    """
    ip_pub = json.load(open(G.INTERPRO_CACHE))
    ip_clean = json.load(open(CF.IPC3)) if CF.IPC3.exists() else {}
    rows = []
    for name in a.sets:
        if name == "clean":
            df = _clean_rows(a.max_per_family, getattr(a, "require_noiea", False))
            mem = {r["accession"]: r for r in CF._jsonl(CF.FAM3 / "members.jsonl")}
            ngo = {k: len(v["go_terms"]) for k, v in mem.items()}
            nall = {k: len(v["go_all"]) for k, v in mem.items()}
            ipc = ip_clean
        else:
            df = _published_rows()
            man = pd.read_parquet(G.MANIFEST).set_index("accession")
            ngo = {k: len(v) for k, v in man.gold_terms.items()}
            nall = ngo
            ipc = ip_pub
        df = df.drop_duplicates(["cat", "acc"])
        for cat in G.PROPERTY_CATS + ["ALL"]:
            s = df if cat == "ALL" else df[df.cat == cat]
            if not len(s):
                continue
            for y in (1, 0):
                t = s[s.y == y]
                if not len(t):
                    continue
                rows.append({"item_set": name, "property": cat, "label": y, "n": len(t),
                             "median_length": float(np.median([len(x) for x in t.seq])),
                             "mean_length": float(np.mean([len(x) for x in t.seq])),
                             "mean_n_interpro": float(np.mean([len(ipc.get(x, [])) for x in t.acc])),
                             "mean_n_curated_go": float(np.mean([ngo.get(x, 0) for x in t.acc])),
                             "frac_zero_curated_go": float(np.mean([ngo.get(x, 0) == 0 for x in t.acc])),
                             "mean_n_go_any_evidence": float(np.mean([nall.get(x, 0) for x in t.acc])),
                             "n_organisms": int(t.organism.nunique())})
    t = pd.DataFrame(rows)
    CF.RESULTS3.mkdir(parents=True, exist_ok=True)
    t.to_csv(CF.RESULTS3 / "balance.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(t.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------- homology
AA = "ACDEFGHIKLMNPQRSTVWY"
_LUT = np.full(256, 255, np.uint8)
for _i, _c in enumerate(AA):
    _LUT[ord(_c)] = _i


def _kmers(seq: str, k: int = 5) -> np.ndarray:
    """Unique k-mer codes of a sequence (non-standard residues break the window, as in any seeded search)."""
    x = _LUT[np.frombuffer(seq.encode(), np.uint8)].astype(np.int64)
    if len(x) < k:
        return np.empty(0, np.int64)
    ok = x < 20
    code = np.zeros(len(x) - k + 1, np.int64)
    good = np.ones(len(x) - k + 1, bool)
    for j in range(k):
        code = code * 20 + np.where(ok[j:len(x) - k + 1 + j], x[j:len(x) - k + 1 + j], 0)
        good &= ok[j:len(x) - k + 1 + j]
    return np.unique(code[good])


def _kmer_identity(queries, pool_seqs, k=5, exclude=None):
    """max over the pool of shared-k-mer containment: |Q n T| / min(|Q|, |T|).

    A seeded-alignment stand-in: no aligner (mmseqs / diamond / blast) is installed in this
    environment, and 5-mer containment tracks sequence identity closely enough to rank items by how
    close their nearest post-training relative is - which is all the stratification needs. `exclude`
    maps a query index to pool indices that must not be scored (the protein itself).
    """
    pool_k = [_kmers(s, k) for s in pool_seqs]
    n_pool = np.array([len(x) for x in pool_k], np.int64)
    sizes = np.array([len(x) for x in pool_k], np.int64)
    codes = np.concatenate([x for x in pool_k if len(x)]) if len(pool_k) else np.empty(0, np.int64)
    owner = np.repeat(np.arange(len(pool_k), dtype=np.int64), sizes)
    order = np.argsort(codes, kind="stable")
    codes, owner = codes[order], owner[order]
    uniq, start = np.unique(codes, return_index=True)
    end = np.append(start[1:], len(codes))
    print(f"[homology/kmer] inverted index: {len(pool_k)} pool sequences, {len(uniq)} distinct "
          f"{k}-mers, {len(codes)} postings", flush=True)
    best, best_j = np.zeros(len(queries), np.float32), np.full(len(queries), -1, np.int64)
    for qi, q in enumerate(queries):
        qk = _kmers(q, k)
        if not len(qk):
            continue
        p0 = np.searchsorted(uniq, qk)
        ok = p0 < len(uniq)
        p0, qk_ok = p0[ok], qk[ok]
        p0 = p0[uniq[p0] == qk_ok]                 # k-mers that occur in the pool at all
        hits = [np.arange(start[p], end[p]) for p in p0]
        if not hits:
            continue
        ids = owner[np.concatenate(hits)]
        cnt = np.bincount(ids, minlength=len(pool_k))
        den = np.minimum(len(qk), np.maximum(n_pool, 1))
        sim = cnt / den
        if exclude and qi in exclude:
            sim[list(exclude[qi])] = -1.0
        j = int(np.argmax(sim))
        best[qi], best_j[qi] = sim[j], j
        if (qi + 1) % 200 == 0:
            print(f"[homology/kmer] {qi + 1}/{len(queries)}", flush=True)
    return best, best_j


def cmd_homology_kmer(a):
    """Graded novelty by sequence: nearest post-training relative via 5-mer containment."""
    pool = list(CF._jsonl(CF.FAM3 / "train_seqs.jsonl"))
    pool_seqs = [r["sequence"] for r in pool]
    by_acc = defaultdict(list)
    by_seq = defaultdict(list)
    for i, r in enumerate(pool):
        by_acc[r["accession"]].append(i)
        by_seq[r["sequence"]].append(i)
    rows = []
    for name in a.sets:
        df = _clean_rows(0) if name == "clean" else _published_rows()
        sub = df.drop_duplicates("acc")
        qs = list(sub.seq.values)
        excl = {}
        for qi, (acc, seq) in enumerate(zip(sub.acc.values, qs)):
            e = set(by_acc.get(acc, ())) | set(by_seq.get(seq, ()))
            if e:
                excl[qi] = e
        print(f"[homology/kmer] {name}: {len(qs)} proteins, {len(excl)} excluded from their own match",
              flush=True)
        best, bj = _kmer_identity(qs, pool_seqs, k=a.k, exclude=excl)
        for acc, seq, b, j in zip(sub.acc.values, qs, best, bj):
            rows.append({"item_set": name, "accession": acc,
                         "kmer_containment_post_training": float(b),
                         "nn_accession": pool[j]["accession"] if j >= 0 else "",
                         "self_in_pool": bool(acc in by_acc or seq in by_seq)})
    t = pd.DataFrame(rows)
    CF.RESULTS3.mkdir(parents=True, exist_ok=True)
    t.to_csv(CF.RESULTS3 / "homology_kmer.csv", index=False)
    g = t.groupby("item_set").kmer_containment_post_training.describe()
    print(g[["count", "mean", "min", "25%", "50%", "75%", "max"]].round(4).to_string())
    print(t.groupby("item_set").self_in_pool.agg(["sum", "mean"]).round(4).to_string())


def cmd_homology(a):
    """Max ESM3 cosine from every pair member to the in-window post-training proteins.

    Strict family novelty is unavailable for this readout, so this is the continuous form of the OOD
    axis. The reference pool is the actual released post-training proteins (cleanfam train_seqs /
    train_emb), not the human-proteome proxy oodfam_analysis.cmd_homology uses.
    """
    pos, E = PR.load_emb(("raw_all_mean",))
    X = E["raw_all_mean"]
    tdir = CF.FAM3 / "trainemb"
    ids, P = [], []
    for p in sorted(tdir.glob("*.npz")):
        z = np.load(p)
        ids += z["ids"].tolist()
        P.append(z["raw_all_mean"])
    if not P:
        raise SystemExit(f"no post-training embeddings in {tdir}; run `train_emb`")
    P = np.concatenate(P).astype(np.float32)
    seen, keep = set(), []
    for i, k in enumerate(ids):
        if k not in seen:
            seen.add(k)
            keep.append(i)
    P, ids = P[keep], [ids[i] for i in keep]
    acc_of, idx_of_acc = {}, defaultdict(list)
    row_of_key = {k: i for i, k in enumerate(ids)}
    for r in CF._jsonl(CF.FAM3 / "train_seqs.jsonl"):
        k = G.emb_key(r["sequence"])
        acc_of.setdefault(k, r["accession"])
        if k in row_of_key:
            idx_of_acc[r["accession"]].append(row_of_key[k])
    print(f"[homology] reference pool {len(ids)} post-training proteins", flush=True)
    mu, sd = P.mean(0), P.std(0) + 1e-6
    Pn = (P - mu) / sd
    Pn /= np.linalg.norm(Pn, axis=1, keepdims=True)
    rows = []
    for name in a.sets:
        df = _clean_rows(0) if name == "clean" else _published_rows()
        sub = df.drop_duplicates("acc")
        missing = [s for s in sub.seq if G.emb_key(s) not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} {name} proteins lack ESM3 features")
        Q = X[[pos[G.emb_key(s)] for s in sub.seq]].astype(np.float32)
        Qn = (Q - mu) / sd
        Qn /= np.linalg.norm(Qn, axis=1, keepdims=True)
        accs, seqs = sub.acc.values, sub.seq.values
        n_self = 0
        for i0 in range(0, len(Qn), 256):
            S = Qn[i0:i0 + 256] @ Pn.T
            for b, (acc, seq) in enumerate(zip(accs[i0:i0 + 256], seqs[i0:i0 + 256])):
                row = S[b]
                # A published item is usually IN the post-training set, so its own row would match
                # itself at cosine 1 and make the two sets incomparable. Mask the protein itself,
                # by accession and by sequence hash (identical paralogues included).
                hide = list(idx_of_acc.get(acc, ()))
                j_self = row_of_key.get(G.emb_key(seq))
                if j_self is not None:
                    hide.append(j_self)
                if hide:
                    n_self += 1
                    row = row.copy()
                    row[hide] = -2.0
                j = int(np.argmax(row))
                part = np.partition(row, -10)[-10:]
                rows.append({"item_set": name, "accession": acc,
                             "max_cos_post_training": float(row[j]),
                             "mean_cos_top10": float(part.mean()),
                             "nn_accession": acc_of.get(ids[j], ids[j]),
                             "self_masked": bool(hide)})
        print(f"[homology] {name}: {len(sub)} proteins, {n_self} found themselves in the pool (masked)",
              flush=True)
    t = pd.DataFrame(rows)
    CF.RESULTS3.mkdir(parents=True, exist_ok=True)
    t.to_csv(CF.RESULTS3 / "homology_proxy.csv", index=False)
    print(t.groupby("item_set").max_cos_post_training.describe()[["count", "mean", "25%", "50%", "75%", "max"]]
          .round(4).to_string())


def cmd_strata(a):
    """Within-family AUROC by quartile of similarity to the post-training set.

    Families, not pairs, are the stratification unit: the metric is a family average, so splitting
    families keeps every arm on exactly the same footing and loses no family. A family's score is the
    mean max-cosine of its member proteins.
    """
    pf = pd.read_csv(CF.RESULTS3 / "probe_family_perfamily.csv")
    # The ESM3 standardized-cosine proxy saturates (every protein's nearest post-training neighbour
    # sits above 0.98), so it cannot rank anything. 5-mer containment is the stratifier; the ESM3
    # version stays available with --metric esm3 for comparison.
    kp = CF.RESULTS3 / "homology_kmer.csv"
    if a.metric == "kmer" and kp.exists():
        hom = pd.read_csv(kp)
        col = "kmer_containment_post_training"
    else:
        hom = pd.read_csv(CF.RESULTS3 / "homology_proxy.csv")
        col = "max_cos_post_training"
    print(f"[strata] stratifying on {col}", flush=True)
    h = dict(zip(zip(hom.item_set, hom.accession), hom[col]))
    fam_sim = {}
    for name in sorted(set(pf.item_set)):
        df = _clean_rows(0) if name == "clean" else _published_rows()
        for (cat, fam), s in df.groupby(["cat", "fam"]):
            v = [h.get((name, x)) for x in s.acc]
            v = [x for x in v if x is not None]
            if v:
                fam_sim[(name, cat, fam)] = float(np.mean(v))
    pf["sim"] = [fam_sim.get((r.item_set, r.cat, r.family), np.nan) for r in pf.itertuples()]
    pf = pf.dropna(subset=["sim"])
    rows = []
    for name in sorted(set(pf.item_set)):
        s = pf[pf.item_set == name]
        for cat in G.PROPERTY_CATS + ["ALL"]:
            ss = s if cat == "ALL" else s[s.cat == cat]
            if not len(ss):
                continue
            fams = ss.drop_duplicates(["cat", "family"])[["cat", "family", "sim"]]
            if len(fams) < 8:
                continue
            q = np.quantile(fams.sim.values, [0.25, 0.5, 0.75])
            lab = {}
            for r in fams.itertuples():
                k = int(np.searchsorted(q, r.sim, side="right"))
                lab[(r.cat, r.family)] = min(k, 3)
            ss = ss.copy()
            ss["quartile"] = [lab[(r.cat, r.family)] for r in ss.itertuples()]
            for (arm, qq), g in ss.groupby(["arm", "quartile"]):
                lo, hi = AN.family_ci(g.auroc.values)
                rows.append({"item_set": name, "property": cat, "arm": arm, "quartile": f"Q{qq + 1}",
                             "n_families": len(g), "sim_lo": float(fams[lab_mask(lab, fams, qq)].sim.min()),
                             "sim_hi": float(fams[lab_mask(lab, fams, qq)].sim.max()),
                             "within_family_auroc": g.auroc.mean(), "ci_lo": lo, "ci_hi": hi})
    t = pd.DataFrame(rows)
    t.to_csv(CF.RESULTS3 / "strata.csv", index=False)
    # the question that matters: the probe-minus-model gap as similarity falls
    gaps = []
    for name in sorted(set(pf.item_set)):
        s = pf[pf.item_set == name]
        mcols = sorted({x for x in s.arm if ":" in x})
        for cat in G.PROPERTY_CATS + ["ALL"]:
            ss = s if cat == "ALL" else s[s.cat == cat]
            fams = ss.drop_duplicates(["cat", "family"])[["cat", "family", "sim"]]
            if len(fams) < 8:
                continue
            q = np.quantile(fams.sim.values, [0.25, 0.5, 0.75])
            lab = {(r.cat, r.family): min(int(np.searchsorted(q, r.sim, side="right")), 3)
                   for r in fams.itertuples()}
            ss = ss.copy()
            ss["quartile"] = [lab[(r.cat, r.family)] for r in ss.itertuples()]
            for qq in range(4):
                w = ss[ss.quartile == qq].pivot_table(index=["cat", "family"], columns="arm",
                                                      values="auroc")
                for probe in [p for p in BIO_ARMS + JOINT_IP_ARMS if p in w.columns]:
                    for other in [m for m in mcols if m in w.columns] + \
                                 [t_ for t_ in IP_TEXT_ARMS if t_ in w.columns]:
                        d = (w[probe] - w[other]).dropna().values
                        if len(d) < 5:
                            continue
                        lo, hi = AN.family_ci(d)
                        gaps.append({"item_set": name, "property": cat, "quartile": f"Q{qq + 1}",
                                     "arm": probe, "minus": other, "delta": d.mean(),
                                     "ci_lo": lo, "ci_hi": hi, "n_families": len(d)})
    gt = pd.DataFrame(gaps)
    gt.to_csv(CF.RESULTS3 / "strata_deltas.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(t[t.arm.isin(KEY_ARMS) | t.arm.str.contains(":")].round(3).to_string(index=False))


def lab_mask(lab, fams, qq):
    return [lab[(r.cat, r.family)] == qq for r in fams.itertuples()]


# -------------------------------------------------------------------------------------------- prereg
PREREG = {
    "written_before_model_numbers_exist": True,
    "headline_being_retested": {
        "source": "results/bm/goprot/probe_family.csv (published pairs, 146 families)",
        "esm3_probe_bio_raw_all_mean": 0.904,
        "joint_ip_raw_all_mean": 0.917,
        "interpro_only_text_probe_text_ip": 0.538,
        "bioreason_pro_rl_no_gogpt": 0.523,
        "gap_joint_ip_minus_model": 0.394,
    },
    "contamination_measured": {
        "post_training_accessions": 125609,
        "property_pair_proteins_in_post_training": "602 / 768 (78.4%)",
        "organelle_targeted": "379 / 474", "pseudoenzyme": "~73%", "dna_binding": "~81%",
    },
    "outcomes": {
        "candidate_survives": "on clean pairs the ESM3 probe stays near 0.90 while the model stays near "
                              "0.52, i.e. the probe-minus-model gap stays at roughly +0.35 or more",
        "inflated_by_memorization": "the probe falls substantially toward the model on clean pairs",
        "selection_artifact_to_investigate": "the MODEL rises on clean pairs; that would point at the "
                                             "pairing, not at a real effect, and must be investigated "
                                             "before reporting",
    },
    "decision_rule": "report whichever occurs; a clean negative restates the testbed's headline and is "
                     "a result, not a failure",
}


def cmd_prereg(a):
    CF.RESULTS3.mkdir(parents=True, exist_ok=True)
    p = CF.RESULTS3 / "prereg.json"
    if p.exists() and not a.force:
        print(f"[prereg] {p} already exists; left untouched")
        print(p.read_text())
        return
    json.dump(PREREG, open(p, "w"), indent=1)
    print(json.dumps(PREREG, indent=1))
    print(f"-> {p}")


# -------------------------------------------------------------------------------------------- report
def cmd_report(a):
    R = CF.RESULTS3
    f3 = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    ci = lambda lo, hi: "" if lo is None or (isinstance(lo, float) and np.isnan(lo)) else \
        f"[{lo:.3f}, {hi:.3f}]"
    lines = []

    def tab(title, head, rows):
        lines.append("")
        lines.append(title)
        lines.append(" | ".join(head))
        lines.append("-|-".join("-" * len(h) for h in head))
        for r in rows:
            lines.append(" | ".join(str(x) for x in r))
    p = R / "probe_family.csv"
    if p.exists():
        t = pd.read_csv(p)
        mcols = sorted({x for x in t.arm if ":" in x})
        keep = t[t.arm.isin(KEY_ARMS + mcols)]
        order = {k: i for i, k in enumerate(KEY_ARMS + mcols)}
        for cat in G.PROPERTY_CATS + ["ALL"]:
            s = keep[keep.property == cat].copy()
            if not len(s):
                continue
            s["o"] = s.arm.map(order)
            s = s.sort_values(["o", "item_set"])
            tab(f"WITHIN-FAMILY AUROC - {cat} (family-clustered bootstrap CIs)",
                ["arm", "set", "pairs", "families", "AUROC", "95% CI"],
                [[r.arm, r.item_set, "" if np.isnan(r.n_pairs) else int(r.n_pairs), r.n_families,
                  f3(r.within_family_auroc), ci(r.ci_lo, r.ci_hi)] for r in s.itertuples()])
    p = R / "probe_family_deltas.csv"
    if p.exists():
        t = pd.read_csv(p)
        for kind in ("residual vs best InterPro-only text", "gap probe - model", "text - model"):
            s = t[t.kind == kind]
            if not len(s):
                continue
            tab(f"{kind.upper()} (paired over families)",
                ["property", "arm", "minus", "set", "delta", "95% CI", "families"],
                [[r.property, r.arm, r.minus, r.item_set, f3(r.delta), ci(r.ci_lo, r.ci_hi), r.n_families]
                 for r in s.sort_values(["property", "arm", "minus", "item_set"]).itertuples()])
    p = R / "strata.csv"
    if p.exists():
        t = pd.read_csv(p)
        mcols = sorted({x for x in t.arm if ":" in x})
        s = t[t.arm.isin(["text_ip probe", "bio raw_all_mean", "joint_ip raw_all_mean"] + mcols)]
        tab("WITHIN-FAMILY AUROC BY QUARTILE OF ESM3 SIMILARITY TO THE POST-TRAINING SET "
            "(Q1 = least similar)",
            ["set", "property", "arm", "quartile", "max-cos range", "families", "AUROC", "95% CI"],
            [[r.item_set, r.property, r.arm, r.quartile, f"{r.sim_lo:.3f}-{r.sim_hi:.3f}", r.n_families,
              f3(r.within_family_auroc), ci(r.ci_lo, r.ci_hi)]
             for r in s.sort_values(["item_set", "property", "arm", "quartile"]).itertuples()])
    p = R / "strata_deltas.csv"
    if p.exists():
        t = pd.read_csv(p)
        s = t[(t.arm == "joint_ip raw_all_mean") | (t.arm == "bio raw_all_mean")]
        tab("PROBE-MINUS-OTHER GAP BY SIMILARITY QUARTILE",
            ["set", "property", "arm", "minus", "quartile", "delta", "95% CI", "families"],
            [[r.item_set, r.property, r.arm, r.minus, r.quartile, f3(r.delta), ci(r.ci_lo, r.ci_hi),
              r.n_families] for r in s.sort_values(["item_set", "property", "minus", "arm", "quartile"])
             .itertuples()])
    p = R / "homology_proxy.csv"
    if p.exists():
        t = pd.read_csv(p)
        g = t.groupby("item_set").max_cos_post_training.agg(["count", "mean", "median", "min", "max"])
        tab("ESM3 NEAREST NEIGHBOUR IN THE POST-TRAINING SET (standardized cosine)",
            ["set", "n proteins", "mean", "median", "min", "max"],
            [[i, int(r["count"]), f3(r["mean"]), f3(r["median"]), f3(r["min"]), f3(r["max"])]
             for i, r in g.iterrows()])
    out = "\n".join(lines)
    (R / "tables.txt").write_text(out + "\n")
    print(out)
    print(f"\n-> {R / 'tables.txt'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("probes")
    s.add_argument("--sets", nargs="+", default=SETS)
    s.add_argument("--models", nargs="*", default=["bioreason-pro-rl", "bioreason-pro-sft"])
    s.add_argument("--max_per_family", type=int, default=5,
                   help="cmd_cap's per-family cap applied to the clean pairs (0 = uncapped)")
    s.add_argument("--no_mlp", action="store_true")
    s.add_argument("--tag", default="", help="suffix for the output CSVs (sensitivity runs)")
    s.add_argument("--require_noiea", action="store_true",
                   help="sensitivity: keep only clean pairs where BOTH members carry at least one "
                        "non-IEA GO term, so 'absence of the readout term' is informative")
    s.add_argument("--drop_seq_dup", action="store_true",
                   help="sensitivity: drop clean pairs with a member whose SEQUENCE is identical to a "
                        "post-training protein's (needs homology_kmer.csv)")
    s = sub.add_parser("balance")
    s.add_argument("--sets", nargs="+", default=SETS)
    s.add_argument("--max_per_family", type=int, default=5)
    s.add_argument("--require_noiea", action="store_true")
    s = sub.add_parser("homology")
    s.add_argument("--sets", nargs="+", default=SETS)
    s = sub.add_parser("homology_kmer")
    s.add_argument("--sets", nargs="+", default=SETS)
    s.add_argument("--k", type=int, default=5)
    s = sub.add_parser("strata")
    s.add_argument("--metric", choices=["kmer", "esm3"], default="kmer")
    s = sub.add_parser("prereg")
    s.add_argument("--force", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    {"probes": cmd_probes, "homology": cmd_homology, "strata": cmd_strata, "prereg": cmd_prereg,
     "report": cmd_report, "balance": cmd_balance,
     "homology_kmer": cmd_homology_kmer}[a.cmd](a)


if __name__ == "__main__":
    main()
