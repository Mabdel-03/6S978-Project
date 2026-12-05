"""BERTScore results for bm-prot2text in bm terms, from BioMirage's own scorer outputs.

Pipeline (GPU job for the BERTScore steps):
    python -m dnaharness.bm.families.prot2text.export                     # answers.jsonl -> biomirage gen files
    (cd third_party/bio-mirage && python $BM_DRIVER/score_A.py && python $BM_DRIVER/score_B.py
                               && python $BM_DRIVER/analyze.py)            # BioMirage scorers, unmodified
    python -m dnaharness.bm.families.prot2text.analysis                    # -> results/bm/prot2text/bertscore_*.csv

Per condition: mean BioBERT BERTScore F1 (layer 24, 495-token retokenisation) against the sequence-source
protein's UniProt function text, protein-bootstrap 95% CI, paired delta vs wt and vs the matching intact
condition. Shuffled conditions are reported per seed and as the mean over the available seeds (BioMirage
averages seeds 0-2 per protein before averaging). Conflicts: BioMirage's preference rule (sequence source if
F1(A) - F1(B) > 0.005 toward the sequence protein, name source if < -0.005, else neither), over pairs passing
the aligned gate (both proteins' wt descriptions closer to their own function; paper App. B.2) and the
sequence gate (both no_name_taxon descriptions closer to their own), bootstrap over pairs.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dnaharness.bm.families.prot2text import BIOMIRAGE, COND_MAP, RESULTS

B = 2000


def boot(x, seed=0):
    x = np.asarray(x, float)
    I = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    m = x[I].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def perturbation_table(metric="biobert_score_to_own_function"):
    pred = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_shuffle_predictions.parquet")
    pred["bm_condition"] = [COND_MAP[(c, int(s))] for c, s in zip(pred.condition, pred.shuffle_seed)]
    ex = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_examples.parquet").set_index("protein_id")
    within = set(ex.index[ex.within_1021])
    wide = pred.pivot_table(index="protein_id", columns="bm_condition", values=metric)
    gen = pred.pivot_table(index="protein_id", columns="bm_condition", values="generation", aggfunc="first")
    base = ["wt", "no_name_taxon", "shuf_seq", "no_name_taxon+shuf_seq"]
    ids = sorted(set(wide.index[wide[base].notna().all(1)]) & within)
    W = wide.loc[ids]
    # seed means where available
    for b in ("shuf_seq", "no_name_taxon+shuf_seq"):
        cols = [c for c in (b, b + ".s1", b + ".s2") if c in W.columns]
        W[b + ".nseeds"] = W[cols].notna().sum(1)
        if len(cols) > 1:                                    # seed mean only when extra seeds were generated
            W[b + ".mean"] = W[cols].mean(1)
    rows = []
    n_all_seeds = int((W["shuf_seq.nseeds"] == 3).sum()) if "shuf_seq.s2" in W else 0
    for c in [c for c in W.columns if not c.endswith(".nseeds")]:
        x = W[c].dropna()
        lo, hi = boot(x.values)
        rows.append({"condition": c, "n": len(x), "biobert_f1": x.mean(), "ci_lo": lo, "ci_hi": hi})
    contrasts = [("wt", "shuf_seq"), ("wt", "shuf_seq.mean"), ("no_name_taxon", "no_name_taxon+shuf_seq"),
                 ("no_name_taxon", "no_name_taxon+shuf_seq.mean"), ("wt", "no_name_taxon"),
                 ("shuf_seq", "no_name_taxon+shuf_seq"), ("shuf_seq.mean", "no_name_taxon+shuf_seq.mean")]
    deltas = []
    for a, b in contrasts:
        if a not in W.columns or b not in W.columns:
            continue
        d = (W[a] - W[b]).dropna()
        lo, hi = boot(d.values, 1)
        deltas.append({"contrast": f"{a} - {b}", "n": len(d), "delta": d.mean(), "ci_lo": lo, "ci_hi": hi,
                       "frac_items_a_gt_b": float((d > 0).mean())})
    # how often the description changes at all (text flip)
    G = gen.loc[ids]
    for a, b in [("wt", "shuf_seq"), ("no_name_taxon", "no_name_taxon+shuf_seq"), ("wt", "no_name_taxon")]:
        deltas.append({"contrast": f"changed({a} vs {b})", "n": len(G), "delta": float((G[a] != G[b]).mean())})
    return pd.DataFrame(rows), pd.DataFrame(deltas), n_all_seeds, len(ids)


def full_test_reproduction():
    rep = BIOMIRAGE / "results" / "prot2text_reproduction.json"
    return json.load(open(rep)) if rep.exists() else None


def conflict_table(eps=0.005):
    p = BIOMIRAGE / "results" / "prot2text_conflict_predictions.parquet"
    if not p.exists():
        return None
    conf = pd.read_parquet(p)
    pairs = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_pairs.parquet")
    out = []
    for gate in ("aligned_gate_pass", "sequence_gate_pass", "all"):
        keep = pairs if gate == "all" else pairs[pairs[gate].fillna(False).astype(bool)]
        keep = keep[keep.has_both_conflicts.fillna(False).astype(bool)].pair_id
        c = conf[conf.pair_id.isin(keep) & conf.condition.isin(["Aseq_Bname", "Bseq_Aname"])]
        pv = c.pivot(index="pair_id", columns="condition", values="preference_A_minus_B")
        if not {"Bseq_Aname", "Aseq_Bname"} <= set(pv.columns):
            continue
        pv = pv.loc[[k for k in keep if k in pv.index]].dropna()
        if pv.empty:
            continue
        tow = np.stack([-pv["Bseq_Aname"].values, pv["Aseq_Bname"].values], 1)   # + = toward sequence source
        n = len(pv)
        I = np.random.default_rng(0).integers(0, n, (B, n))
        rec = {"gate": gate, "n_pairs": n, "n_conflicts": 2 * n}
        for name, m in (("follow_seq", tow > eps), ("follow_name", tow < -eps), ("neither", np.abs(tow) <= eps)):
            pp = m.mean(1)
            bs = pp[I].mean(1)
            rec[name] = pp.mean()
            rec[name + "_lo"], rec[name + "_hi"] = np.quantile(bs, .025), np.quantile(bs, .975)
        rec["mean_pref_toward_seq"] = tow.mean()
        out.append(rec)
    return pd.DataFrame(out) if out else None


def retrieval_contrasts(metric="biobert_score_to_own_function"):
    """Model vs retrieval baselines (retrieval.py) on the same proteins, paired protein bootstrap."""
    from dnaharness.bm.families.prot2text import BM
    rp = BM / "retrieval.parquet"
    if not rp.exists():
        return None
    ret = pd.read_parquet(rp).set_index("item_id")
    pred = pd.read_parquet(BIOMIRAGE / "results" / "prot2text_shuffle_predictions.parquet")
    pred["bm_condition"] = [COND_MAP[(c, int(s))] for c, s in zip(pred.condition, pred.shuffle_seed)]
    W = pred.pivot_table(index="protein_id", columns="bm_condition", values=metric)
    ids = sorted(set(W.index[W[["wt", "no_name_taxon"]].notna().all(1)]) & set(ret.index))
    rows = []
    for r_, m_ in (("text_full", "wt"), ("text", "wt"), ("joint", "wt"), ("bio", "no_name_taxon"), ("bio", "wt"),
                   ("joint", "no_name_taxon")):
        d = ret.loc[ids, f"biobert_{r_}"].values - W.loc[ids, m_].values
        lo, hi = boot(d, 2)
        rows.append({"contrast": f"retrieval_{r_} - model_{m_}", "n": len(ids), "delta": float(d.mean()),
                     "ci_lo": lo, "ci_hi": hi, "frac_retrieval_better": float((d > 0).mean())})
    for a_, b_ in (("joint", "text"), ("joint", "text_full"), ("bio", "text")):
        d = ret.loc[ids, f"biobert_{a_}"].values - ret.loc[ids, f"biobert_{b_}"].values
        lo, hi = boot(d, 3)
        rows.append({"contrast": f"retrieval_{a_} - retrieval_{b_}", "n": len(ids), "delta": float(d.mean()),
                     "ci_lo": lo, "ci_hi": hi, "frac_retrieval_better": float((d > 0).mean())})
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rc = retrieval_contrasts()
    if rc is not None:
        rc.to_csv(RESULTS / "bertscore_retrieval_vs_model.csv", index=False)
        print(rc.to_string(index=False))
    tab, deltas, n_all_seeds, n = perturbation_table()
    tab.to_csv(RESULTS / "bertscore_conditions.csv", index=False)
    deltas.to_csv(RESULTS / "bertscore_contrasts.csv", index=False)
    print(f"proteins with the 4 base conditions: {n}; with all 3 shuffle seeds: {n_all_seeds}")
    print(tab.to_string(index=False))
    print(deltas.to_string(index=False))
    rep = full_test_reproduction()
    if rep:
        print("full-test wt reproduction:", json.dumps({k: rep[k] for k in ("n", "biobert-large", "roberta-large",
                                                                            "paper_reported")}))
    ct = conflict_table()
    if ct is not None:
        ct.to_csv(RESULTS / "conflicts.csv", index=False)
        print(ct.to_string(index=False))


if __name__ == "__main__":
    main()
