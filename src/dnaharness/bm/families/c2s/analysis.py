"""Scoring and summary for the c2s family (native-arm answers + probes).

    python -m dnaharness.bm.families.c2s.analysis merge            # shard files -> answers.jsonl
    python -m dnaharness.bm.families.c2s.analysis score            # results/bm/c2s/*.csv
    python -m dnaharness.bm.families.c2s.analysis summary          # results/bm/c2s/summary.md

Accuracy is BioMirage's: the generation mapped onto an option by input_use.metrics.mcq.parse_choice (exact,
normalised, unique containment, longest contained, prefix), correct iff it equals the annotated label; an
unmapped generation is wrong. bm_scoring.map_choice (the survey's shared re-implementation of the same rules) is
reported alongside (`acc_bm`). Per atlas: mean over cells, 95% percentile bootstrap over cells (2,000 draws);
macro = unweighted mean of the five atlas accuracies, its CI from averaging the per-atlas draws (BioMirage
analysis/bootstrap_c2s.py). Paired contrasts (wt - condition; matched non-DEG - strong DEG) resample cells and
keep the pairing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bm.families.c2s import common as C

N_BOOT = 2000
MODELS = ["c2s-27b", "c2s-2b"]
CONDS = ["wt", "shuf_order", "resample", "deg_strong_f1.0", "nondeg_matched_f1.0", "deg_strong_f0.5",
         "nondeg_matched_f0.5"]


def runs_dir(model):
    return C.R / "bm_runs" / C.FAMILY / model


def merge(model):
    base = runs_dir(model)
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(d.glob("answers*.jsonl"))
        seen, rows = set(), []
        for f in files:
            for line in open(f):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r["task_name"] in seen:
                    continue
                seen.add(r["task_name"])
                rows.append(line if line.endswith("\n") else line + "\n")
        tmp = d / "answers.jsonl.tmp"
        tmp.write_text("".join(rows))
        tmp.replace(d / "answers.jsonl")
        for f in files:
            if f.name != "answers.jsonl":
                f.unlink()
        print(f"[merge] {model}/{d.name}: {len(rows)} answers")


def scored(model):
    from dnaharness.bm import collect
    idx = collect.load_index(C.FAMILY)
    ans = collect.load_answers(C.FAMILY, model)
    if ans.empty:
        return pd.DataFrame()
    df = collect.score_frame(idx, ans)
    df["acc_bm"] = df["score"]
    df["pred_paper"] = [((m or {}).get("biomirage_parse") or {}).get("cell_type") for m in df.meta]
    df["mapped_paper"] = [bool(((m or {}).get("biomirage_parse") or {}).get("in_options")) for m in df.meta]
    df["gold_label"] = [g["answer"] for g in df.gold]
    df["acc"] = (df.pred_paper == df.gold_label).astype(float)
    cats = [co_category(a, g, at, gl.get("options", []), bool(x))
            for a, g, at, gl, x in zip(df.answer, df.gold_label, df.atlas, df.gold, df.acc)]
    df["onto_cat"] = cats
    df["acc_co"] = [float(c in ("strict", "exact")) for c in cats]
    df["acc_co_lenient"] = [float(c in ("strict", "exact", "shared", "parent", "child")) for c in cats]
    df["model"] = model
    return df


_CO = {}


def _co_setup():
    if _CO:
        return _CO
    import os
    os.environ.setdefault("INPUT_USE_CL_OBO", str(C.bm_dir() / "ontology" / "cl-basic.obo"))
    C.import_biomirage()
    from input_use.core.analyze_rationale_removal import MANUAL_TYPE_TERMS
    from input_use.metrics.cell_ontology import cl_id_for, resolve_free_text_to_cl
    import anndata as ad
    ids = {}
    for at in ("immune1", "immune2", "immune3"):                      # the datasets' own CL ids
        a = ad.read_h5ad(C.raw_dir() / C.ATLASES[at]["file"], backed="r")
        m = a.obs[["cell_type", "cell_type_ontology_term_id"]].drop_duplicates()
        a.file.close()
        ids[at] = {str(r.cell_type): {str(r.cell_type_ontology_term_id)} for r in m.itertuples()}
    for at, d in MANUAL_TYPE_TERMS.items():
        ids.setdefault(at, {}).update({k: set(v) for k, v in d.items()})
    ids.setdefault("pancreas", {})["t_cell"] = {"CL:0000084"}
    _CO.update(ids=ids, resolve=lambda t: cl_id_for(t) or resolve_free_text_to_cl(t))
    return _CO


def gen_label(answer):
    """The generated label: first line of the generation, control tokens removed (BioMirage label_of)."""
    import re
    t = re.sub(r"<[^>]*>", " ", (answer or "").strip()).strip()
    return t.split("\n")[0].strip().rstrip(". ").strip()


def co_correct(answer, gold, atlas):
    """BioMirage App. D.3.4 Cell Ontology rule: correct when the generated label and the annotated type resolve
    to the same CL term (pancreas / lung types via BioMirage's MANUAL_TYPE_TERMS; the four lung basal subtypes all
    resolve to 'basal cell', so this rule is coarser than option matching there)."""
    co = _co_setup()
    term = co["resolve"](gen_label(answer))
    return bool(term) and term in co["ids"].get(atlas, {}).get(gold, set())


def _anc(term):
    C.import_biomirage()
    from input_use.metrics.cell_ontology import _ancestor_distances, _parents
    return set(_ancestor_distances(term, _parents()))


def co_category(answer, gold, atlas, options, strict_ok):
    """Ontology-aware outcome of one answer (BioMirage App. D.3.4 resolution of the generated label):
      strict   correct under the paper's option matching
      exact    the label resolves to a Cell Ontology term accepted for the gold type and for no other option
               (e.g. 'pancreatic A cell' for alpha, 'type B pancreatic cell' for beta, 'PP cell' for gamma)
      shared   resolves to the gold type's term, but that term is shared with other options (coarser than the
               atlas labels: 'pancreatic stellate cell' for either stellate state, 'basal cell' for a basal subtype)
      parent   resolves to an is_a ancestor of the gold type's term (answer coarser: 'T cell' for a memory T cell)
      child    resolves to an is_a descendant (answer finer)
      other_atlas  resolves to the term of a different option of this atlas (a genuinely different type)
      other    resolves to an unrelated CL term outside the options
      unresolved  no CL name / exact synonym matches the label
    """
    if strict_ok:
        return "strict"
    co = _co_setup()
    term = co["resolve"](gen_label(answer))
    if not term:
        return "unresolved"
    gt = co["ids"].get(atlas, {}).get(gold, set())
    if term in gt:
        sharers = [o for o in options if o != gold and term in co["ids"].get(atlas, {}).get(o, set())]
        return "shared" if sharers else "exact"
    if any(term in _anc(g) for g in gt):
        return "parent"
    if gt & _anc(term):
        return "child"
    if any(term in co["ids"].get(atlas, {}).get(o, set()) for o in options if o != gold):
        return "other_atlas"
    return "other"


def co_type_lenient(pred_type, gold, atlas):
    """Lenient credit for a probe's predicted atlas TYPE, matching acc_co_lenient for the model: same label, a shared
    accepted CL term, or one type's term an is_a ancestor of the other's."""
    if str(pred_type) == gold:
        return True
    co = _co_setup()
    d = co["ids"].get(atlas, {})
    a, b = d.get(str(pred_type), set()), d.get(gold, set())
    if a & b:
        return True
    return any(x in _anc(y) or y in _anc(x) for x in a for y in b)


def co_type_match(pred_type, gold, atlas):
    """Same rule for a predicted atlas TYPE (probe output): the two types share an accepted CL term."""
    co = _co_setup()
    d = co["ids"].get(atlas, {})
    return bool(d.get(str(pred_type), set()) & d.get(gold, set())) or str(pred_type) == gold


def boot_mean(x, rng, n=N_BOOT):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), (n, len(x)))].mean(1)


def ci(d):
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def table(df, col="acc", conds=CONDS, ref="wt"):
    """Per (atlas, condition) accuracy with CI, macro over atlases, paired deltas vs ref."""
    rows, draws = [], {}
    for ai, at in enumerate(C.ATLAS_ORDER):
        a = df[df.atlas == at]
        if a.empty:
            continue
        piv = a.pivot_table(index="item_id", columns="condition", values=col, aggfunc="first")
        rng = np.random.default_rng(1000 + ai)
        idx = rng.integers(0, len(piv), (N_BOOT, len(piv)))
        for c in conds + [x for x in piv.columns if x not in conds]:
            if c not in piv:
                continue
            v = piv[c].dropna()
            if v.empty:
                continue
            full = piv[c].to_numpy()
            ok = ~np.isnan(full)
            d = np.nanmean(np.where(ok[idx], full[idx], np.nan), axis=1)
            draws[(at, c)] = d
            rec = {"atlas": at, "condition": c, "n": int(ok.sum()), "acc": float(v.mean()),
                   "ci_lo": ci(d)[0], "ci_hi": ci(d)[1]}
            if c != ref and ref in piv:
                both = ok & ~np.isnan(piv[ref].to_numpy())
                diff = np.where(both, piv[ref].to_numpy() - full, np.nan)
                dd = np.nanmean(diff[idx], axis=1)
                draws[(at, f"{ref}-{c}")] = dd
                rec.update(delta_wt_minus=float(np.nanmean(diff)), d_lo=ci(dd)[0], d_hi=ci(dd)[1],
                           n_paired=int(both.sum()))
            rows.append(rec)
        if "deg_strong_f1.0" in piv and "nondeg_matched_f1.0" in piv:
            for f in ("1.0", "0.5"):
                if f"deg_strong_f{f}" not in piv:
                    continue
                diff = (piv[f"nondeg_matched_f{f}"] - piv[f"deg_strong_f{f}"]).to_numpy()
                dd = np.nanmean(diff[idx], axis=1)
                draws[(at, f"degspec_f{f}")] = dd
                rows.append({"atlas": at, "condition": f"DEG-specific drop f={f} (matched - strong)",
                             "n": int((~np.isnan(diff)).sum()), "acc": float(np.nanmean(diff)),
                             "ci_lo": ci(dd)[0], "ci_hi": ci(dd)[1]})
    out = pd.DataFrame(rows)
    # macro over atlases
    macro = []
    for key in sorted({k[1] for k in draws}):
        ats = [at for at in C.ATLAS_ORDER if (at, key) in draws]
        if len(ats) < len(C.ATLAS_ORDER):
            continue
        d = np.mean([draws[(at, key)] for at in ats], axis=0)
        if key in conds or key in set(out.condition):
            pt = float(out[(out.condition == key)].acc.mean())
        elif key.startswith(f"{ref}-"):
            pt = float(out[out.condition == key[len(ref) + 1:]].delta_wt_minus.mean())
        else:
            lab = {"degspec_f1.0": "DEG-specific drop f=1.0 (matched - strong)",
                   "degspec_f0.5": "DEG-specific drop f=0.5 (matched - strong)"}[key]
            pt = float(out[out.condition == lab].acc.mean())
        macro.append({"atlas": "macro", "condition": key, "acc": pt, "ci_lo": ci(d)[0], "ci_hi": ci(d)[1]})
    return pd.concat([out, pd.DataFrame(macro)], ignore_index=True)


def conflict_table(df):
    c = df[df.condition.str.startswith("conf_desc")]
    if c.empty:
        return pd.DataFrame()
    c = c.copy()
    c["type_b"] = [gb["answer"] if isinstance(gb, dict) else None for gb in c.get("gold_b", [None] * len(c))]
    piv_pred = c.pivot_table(index="item_id", columns="condition", values="pred_paper", aggfunc="first")
    gold = c.groupby("item_id").gold_label.first()
    tb = c.groupby("item_id").type_b.first()
    pair = c.groupby("item_id").pair_id.first()
    base_ok = piv_pred["conf_desc_base"] == gold
    rows = []
    for cond in ["conf_desc", "conf_desc_agree", "conf_desc_textonly"]:
        if cond not in piv_pred:
            continue
        sel = base_ok & piv_pred[cond].notna() if cond != "conf_desc_textonly" else piv_pred[cond].notna()
        p = piv_pred[cond][sel]
        fa = (p == gold[sel]).astype(float)
        fb = (p == tb[sel]).astype(float)
        pr = pair[sel].to_numpy()
        # pair-cluster bootstrap
        u, inv = np.unique(pr, return_inverse=True)
        rng = np.random.default_rng(7)
        draw = rng.integers(0, len(u), (N_BOOT, len(u)))
        def cl(x):
            s = np.bincount(inv, weights=x)
            n = np.bincount(inv)
            b = s[draw].sum(1) / n[draw].sum(1)
            return ci(b)
        rows.append({"condition": cond, "n": int(sel.sum()), "n_pairs": len(u),
                     "follow_cell_A": float(fa.mean()), "A_lo": cl(fa.to_numpy())[0], "A_hi": cl(fa.to_numpy())[1],
                     "follow_text_B": float(fb.mean()), "B_lo": cl(fb.to_numpy())[0], "B_hi": cl(fb.to_numpy())[1],
                     "neither": float(1 - fa.mean() - fb.mean())})
    rows.append({"condition": "conf_desc_base (sentence alone) acc", "n": int(len(base_ok)),
                 "follow_cell_A": float(base_ok.mean())})
    return pd.DataFrame(rows)


def probe_compare(df_model, probe_files, model):
    """Probe vs model on the same eval cells; model wt - shuf_order beside it."""
    wt = df_model[df_model.condition == "wt"].set_index("item_id")
    sh = df_model[df_model.condition == "shuf_order"].set_index("item_id")
    rows = []
    for feat, pf in probe_files.items():
        pr = pd.read_parquet(pf)
        for scope in pr.scope.unique():
            p = pr[pr.scope == scope].set_index("item_id")
            for ai, at in enumerate(C.ATLAS_ORDER + ["all"]):
                ids = p.index if at == "all" else p.index[p.atlas == at]
                ids = ids.intersection(wt.index)
                if not len(ids):
                    continue
                m = wt.loc[ids, "acc"].to_numpy()
                mc = wt.loc[ids, "acc_co"].to_numpy()
                ml = wt.loc[ids, "acc_co_lenient"].to_numpy()
                ql = np.array([float(co_type_lenient(pp, gg, aa)) if pp is not None else 0.0 for pp, gg, aa in
                               zip(p.loc[ids, "pred_donor"], p.loc[ids, "gold"], p.loc[ids, "atlas"])])
                s = sh.loc[ids.intersection(sh.index), "acc"].reindex(ids).to_numpy() if len(sh) else np.full(len(ids), np.nan)
                rng = np.random.default_rng(2000 + ai)
                idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
                for split in ("donor", "cell"):
                    q = p.loc[ids, f"correct_{split}"].to_numpy(float)
                    gap = q - m
                    rows.append({"model": model, "feature": feat, "scope": scope, "split": f"{split}-disjoint",
                                 "atlas": at, "n": len(ids), "probe_acc": float(q.mean()),
                                 "probe_lo": ci(q[idx].mean(1))[0], "probe_hi": ci(q[idx].mean(1))[1],
                                 "model_wt": float(m.mean()), "model_shuf": float(np.nanmean(s)),
                                 "wt_minus_shuf": float(np.nanmean(m - s)),
                                 "ws_lo": ci(np.nanmean((m - s)[idx], 1))[0], "ws_hi": ci(np.nanmean((m - s)[idx], 1))[1],
                                 "model_wt_onto": float(mc.mean()), "gap_onto": float((q - mc).mean()),
                                 "gap_onto_lo": ci((q - mc)[idx].mean(1))[0], "gap_onto_hi": ci((q - mc)[idx].mean(1))[1],
                                 "model_wt_onto_lenient": float(ml.mean()), "probe_lenient": float(ql.mean()),
                                 "gap_lenient": float((ql - ml).mean()),
                                 "gap_lenient_lo": ci((ql - ml)[idx].mean(1))[0],
                                 "gap_lenient_hi": ci((ql - ml)[idx].mean(1))[1],
                                 "gap_probe_minus_model": float(gap.mean()),
                                 "gap_lo": ci(gap[idx].mean(1))[0], "gap_hi": ci(gap[idx].mean(1))[1]})
    return pd.DataFrame(rows)


def score_all():
    out = C.results_dir()
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    for m in MODELS:
        if not runs_dir(m).exists():
            continue
        df = scored(m)
        if df.empty:
            continue
        frames[m] = df
        keep = ["task_name", "item_id", "condition", "atlas", "gold_label", "pred_paper", "acc", "predicted",
                "acc_bm", "acc_co", "acc_co_lenient", "onto_cat", "mapped_paper"]
        df[keep].to_csv(out / f"{m}_per_task.csv.gz", index=False)
        t = table(df[~df.condition.str.startswith("conf")])
        t.insert(0, "model", m)
        t.to_csv(out / f"{m}_accuracy.csv", index=False)
        tb = table(df[~df.condition.str.startswith("conf")], col="acc_bm")
        tb.insert(0, "model", m)
        tb.to_csv(out / f"{m}_accuracy_bm_scoring.csv", index=False)
        tc = table(df[~df.condition.str.startswith("conf")], col="acc_co")
        tc.insert(0, "model", m)
        tc.to_csv(out / f"{m}_accuracy_cell_ontology.csv", index=False)
        tl = table(df[~df.condition.str.startswith("conf")], col="acc_co_lenient")
        tl.insert(0, "model", m)
        tl.to_csv(out / f"{m}_accuracy_cell_ontology_lenient.csv", index=False)
        nc = df[~df.condition.str.startswith("conf")]
        cat = (nc.groupby(["atlas", "condition"]).onto_cat.value_counts(normalize=True).unstack(fill_value=0)
               .reset_index())
        cat.insert(0, "model", m)
        cat.to_csv(out / f"{m}_onto_outcomes.csv", index=False)
        ct = conflict_table(df)
        if not ct.empty:
            ct.to_csv(out / f"{m}_conflict.csv", index=False)
        print(f"== {m}\n" + t[t.atlas == "macro"].to_string(index=False))
    probes = {f: C.bm_dir() / "probes" / f"pred_{f}.parquet" for f in ("bog", "bog_rank", "hvg")}
    probes = {k: v for k, v in probes.items() if v.exists()}
    pc = [probe_compare(df[~df.condition.str.startswith("conf")], probes, m) for m, df in frames.items()]
    if pc and probes:
        pd.concat(pc).to_csv(out / "probe_vs_model.csv", index=False)
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["merge", "score"])
    a = ap.parse_args(argv)
    if a.step == "merge":
        for m in MODELS:
            if runs_dir(m).exists():
                merge(m)
    else:
        score_all()


if __name__ == "__main__":
    main()
