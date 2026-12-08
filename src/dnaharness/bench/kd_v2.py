"""Gene-knockdown track v2: validity, scoring and figure (stage 2). Items: build_kd_v2.py.

    python -m dnaharness.bench.kd_v2 validity   # offline: baselines, split-half + null, leakage, pre-registered Hallmark
    python -m dnaharness.bench.kd_v2 score      # parse every preds*/<model>.jsonl -> results/scored.parquet
    python -m dnaharness.bench.kd_v2 report     # tables -> results/report.txt + CSVs
    python -m dnaharness.bench.kd_v2 figure     # benchmark/figures/fig_gene_v2.{png,pdf}

Metrics follow score.py: per perturbation the mean over samples is taken first; 95% CIs are percentile bootstraps
over perturbations (2,000 resamples, default_rng(0)). "Knows a name" = name-only accuracy on that name >= 0.5.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench import kd_v2_design as D
from dnaharness.bench.build import MIN_N, Markers
from dnaharness.bench.score import parse
from dnaharness.bench.validity import Space, _marker_scores, _toks, boot, hallmark_matrix
from dnaharness.perturb.moa_pilot import read_gmt

B = D.S / "bench/v2_kd"
REPO = D.REPO
CELLS = ["k562", "rpe1"]
SEED = 0


def load_items(b: Path = B) -> dict:
    return {it["id"]: it for it in map(json.loads, open(b / "items.jsonl"))}


def pools(b: Path = B) -> dict:
    return {c: {g: tuple(v) for g, v in json.load(open(b / f"pool_{c}.json")).items()} for c in CELLS}


def queries(items: dict) -> dict:
    q = {c: set() for c in CELLS}
    for it in items.values():
        if it["subset"] == "main" and it["condition"] == "hidden_real" and it["arm"] == "anchored":
            q[it["source"].split("_")[0]].add(it["pert"])
    return q


# ------------------------------------------------------------------------------------------------ validity
def validity(b: Path, data: Path):
    out = b / "validity"
    out.mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    items, P = load_items(b), pools(b)
    Q = queries(items)
    hall = read_gmt(data / "MSigDB_Hallmark_2020.gmt")
    mask = set((b / "mask.txt").read_text().split())
    sym = D.Symbols(data)
    rng = np.random.default_rng(SEED)
    rows, sh, null, leak = [], [], [], []
    for cell in CELLS:
        pool = P[cell]
        sp = Space(pool)
        n, lab = len(sp.names), sp.lab
        classes = sorted(set(lab))
        allm = np.ones(n, bool)
        pred = {"kNN vote (k=3)": sp.vote(np.arange(n), allm)}
        vocab = sorted(set().union(*[_toks(pool[x][1], pool[x][2]) for x in sp.names]))
        vi = {t: i for i, t in enumerate(vocab)}
        X = np.zeros((n, len(vocab)), np.float32)
        for i, x in enumerate(sp.names):
            X[i, [vi[t] for t in _toks(pool[x][1], pool[x][2])]] = 1
        # 10-fold stratified CV (v1 used leave-one-out; LOO on ~500 x 20k features is too slow for the shared node)
        from scipy import sparse as _sp
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        pred["logistic regression (10-fold)"] = cross_val_predict(
            LogisticRegression(C=1.0, max_iter=3000), _sp.csr_matrix(X), lab.astype(str),
            cv=StratifiedKFold(10, shuffle=True, random_state=SEED)).astype(object)
        mk = Markers(pool)
        mr = []
        for x in sp.names:
            v = mk.vec[x]
            sc = {c: sum(w for t, w in _marker_scores(mk, c, x).items() if t in v) for c in classes}
            best = max(sc.values())
            tied = [c for c in classes if sc[c] == best]
            mr.append(tied[rng.integers(len(tied))])
        pred["marker rule (data markers)"] = np.array(mr, dtype=object)
        sig, U = D.signatures("full", cell, data, sym)
        H, _ = hallmark_matrix(pool, sp.names, hall, U - mask)
        hp = []
        for i in range(n):
            cs = {c: H[i] @ (cen := H[(lab == c) & (np.arange(n) != i)].mean(0)) /
                  (np.linalg.norm(H[i]) * np.linalg.norm(cen) + 1e-12) for c in classes}
            hp.append(max(cs, key=cs.get))
        pred["Hallmark centroid"] = np.array(hp, dtype=object)
        pl = D.prefix_leak(pool).set_index("gene").loc[sp.names]
        rules = [r for r in D.RULES]
        best_rule = max(rules, key=lambda r: pl[r].mean())
        pred[f"symbol rule ({best_rule}; name only)"] = np.where(pl[best_rule].to_numpy(), lab, "x")
        for meth, pr in pred.items():
            ok = pd.Series(pr == lab, index=sp.names).astype(float)
            for subset, sel in (("pool", ok), ("queries", ok[ok.index.isin(Q[cell])])):
                m_, lo, hi = boot(sel)
                rows.append(dict(cell=cell, method=meth, subset=subset, acc=m_, lo=lo, hi=hi, n=len(sel),
                                 chance=1 / len(classes), majority=Counter(lab).most_common(1)[0][1] / n))
        # leakage per class: symbol rules (LOO) and the in-signature stem rule
        any_rule = pl[rules].any(axis=1)
        st_acc, st_pres = D.stem_rule(pool)
        for c in classes:
            m = lab == c
            leak.append(dict(cell=cell, cls=c, n=int(m.sum()), best_rule=best_rule,
                             prefix_best=float(pl[best_rule][m].mean()), prefix_any=float(any_rule[m].mean()),
                             knn=float((pred["kNN vote (k=3)"] == lab)[m].mean())))
        leak.append(dict(cell=cell, cls="ALL", n=n, best_rule=best_rule, prefix_best=float(pl[best_rule].mean()),
                         prefix_any=float(any_rule.mean()), knn=float((pred["kNN vote (k=3)"] == lab).mean()),
                         stem_rule=st_acc, own_stem_present=st_pres))
        pd.DataFrame({"gene": sp.names, "cls": lab, "prefix_any": any_rule.to_numpy(),
                      **{k: v for k, v in pred.items()}}).to_csv(out / f"baseline_preds_{cell}.csv", index=False)
        # split-half (classes fixed; held-out recall of each class with the other half as library) + null
        for r in range(20):
            A = np.zeros(n, bool)
            A[rng.permutation(n)[: n // 2]] = True
            keep, rec, _ = sp.select(A, min_n=MIN_N // 2)
            Bm = ~A & np.isin(lab, list(keep))
            if len(keep) < 2 or not Bm.any():
                continue
            qb = np.flatnonzero(Bm)
            hit = sp.vote(qb, A & np.isin(lab, list(keep))) == lab[qb]
            sh.append(dict(cell=cell, split=r, n_selected=len(keep), n_classes=len(classes),
                           heldout_macro=float(np.mean([hit[lab[qb] == c].mean() for c in keep if (lab[qb] == c).any()])),
                           heldout_micro=float(hit.mean()), chance=1 / len(keep)))
        for r in range(5):
            keep, _, _ = sp.select(lab=lab[rng.permutation(n)])
            null.append(dict(cell=cell, perm=r, n_pass=len(keep), n_real=len(classes)))
    bl, S_, N_, L_ = map(pd.DataFrame, (rows, sh, null, leak))
    bl.to_csv(out / "baselines.csv", index=False)
    S_.to_csv(out / "splithalf.csv", index=False)
    N_.to_csv(out / "filter_null.csv", index=False)
    L_.to_csv(out / "leakage.csv", index=False)
    pd.set_option("display.width", 250)
    print(bl[bl.subset == "queries"].pivot_table(index="method", columns="cell", values="acc").round(3).to_string())
    print("\nsplit-half:\n" + S_.groupby("cell")[["n_selected", "heldout_macro", "heldout_micro", "chance"]]
          .agg(["mean", "min"]).round(3).to_string())
    print("\nshuffled-label null:\n" + N_.groupby("cell").n_pass.agg(["mean", "max"]).to_string())
    print("\nleakage:\n" + L_.round(3).to_string(index=False))
    # pre-registered Hallmark test (YAML @ 3329866, unchanged) on the final pool and the final (narrowed) mask
    hd = out / "hallmark"
    hd.mkdir(exist_ok=True)
    for cell in CELLS:
        shutil.copy(b / f"pool_{cell}.json", hd / f"pool_masked_{cell}.json")
    shutil.copy(b / "mask.txt", hd / "mask.txt")
    D.cmd_hallmark("full", data, hd)


# ------------------------------------------------------------------------------------------------ scoring
def score(b: Path):
    items = load_items(b)
    rows = []
    for p in sorted(glob.glob(str(b / "preds/*.jsonl")) + glob.glob(str(b / "preds_api/*.jsonl"))):
        if p.endswith(".pilot.jsonl") or p.endswith(".tmp"):
            continue
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            rows.append(dict(model=Path(r["model"]).name, id=r["id"], sample=r.get("sample", 0), cell=it["cell"],
                             pert=it["pert"], cls=it["cls"], condition=it["condition"], arm=it["arm"],
                             subset=it["subset"], gold=it["gold"], pred=a["pred"], parsed=a["pred"] is not None,
                             correct=a["pred"] is not None and a["pred"] == it["gold"],
                             follows_other=a["pred"] is not None and a["pred"] == it.get("other_letter"),
                             follows_knn=a["pred"] is not None and a["pred"] == it.get("knn_letter"),
                             knn_correct=it.get("knn_correct"), other=it.get("other"),
                             placeholder=it.get("placeholder"), finish=r.get("finish"),
                             cost=r.get("cost_usd", 0.0)))
    df = pd.DataFrame(rows).drop_duplicates(["model", "id", "sample"])
    (b / "results").mkdir(exist_ok=True)
    df.to_parquet(b / "results/scored.parquet")
    print(df.groupby("model").agg(n=("id", "size"), parsed=("parsed", "mean"), cost=("cost", "sum")).round(3))


def _per(d: pd.DataFrame, col: str) -> pd.Series:
    return d.groupby(["cell", "pert"])[col].mean()


def _ci(s: pd.Series) -> str:
    if len(s) == 0:
        return "–"
    m, lo, hi = boot(s.astype(float))
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def report(b: Path):
    df = pd.read_parquet(b / "results/scored.parquet")
    leak = pd.concat(pd.read_csv(b / f"validity/baseline_preds_{c}.csv").assign(cell=c.upper()) for c in CELLS)
    lowleak = {(c, g) for c, g, a in zip(leak.cell, leak.gene, leak.prefix_any) if not a}
    out, lines = [], []
    models = [m for m in ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "gpt-oss-120b"] if m in set(df.model)]
    A = df[(df.arm == "anchored")]
    main = A[A.subset == "main"]

    def P(c, col="correct", d=main, sub=None):
        x = d[d.condition == c]
        if sub is not None:
            x = x[[k in sub for k in zip(x.cell, x.pert)]]
        return _per(x, col)

    # knows: name_only (true name), name_only_false (B), placeholder_only (alias)
    know_true = df[df.condition == "name_only"].groupby(["model", "cell", "pert"]).correct.mean()
    know_B = df[df.condition == "name_only_false"].groupby(["model", "cell", "pert"]).follows_other.mean()
    know_ph = df[df.condition == "placeholder_only"].groupby(["model", "cell", "pert"]).correct.mean()
    for m in models:
        d = main[main.model == m]
        es = {k for k, v in zip(zip(d.cell, d.pert), d.knn_correct) if v}
        r = dict(model=m)
        for c in ["hidden_scramble", "hidden_real", "retr_hidden", "name_real", "name_only", "code_hidden",
                  "code_real", "name_false_uninf", "name_false_known", "code_conflict", "retr_wrong", "retr_crosscell"]:
            r[f"acc:{c}"] = _ci(P(c, d=d))
        for c in ["name_false_known", "code_conflict", "retr_wrong"]:
            r[f"follow:{c}"] = _ci(P(c, "follows_other", d=d))
        r["acc:hidden_real|ES"] = _ci(P("hidden_real", d=d, sub=es))
        r["acc:hidden_real|lowleak"] = _ci(P("hidden_real", d=d, sub=lowleak))
        r["acc:name_only|lowleak"] = _ci(P("name_only", d=d, sub=lowleak))
        r["acc:name_only|highleak"] = _ci(P("name_only", d=d, sub=set(zip(d.cell, d.pert)) - lowleak))
        r["acc:name_real|lowleak"] = _ci(P("name_real", d=d, sub=lowleak))
        r["acc:code_real|lowleak"] = _ci(P("code_real", d=d, sub=lowleak))
        r["acc:retr_hidden|lowleak"] = _ci(P("retr_hidden", d=d, sub=lowleak))
        # follows the known false name, split by whether the model knows B's class
        f = d[d.condition == "name_false_known"].copy()
        f["knowsB"] = [know_B.get((m, c, p), np.nan) >= 0.5 for c, p in zip(f.cell, f.pert)]
        for kb in (True, False):
            r[f"follow:name_false_known|knowsB={kb}"] = _ci(_per(f[f.knowsB == kb], "follows_other"))
        r["frac_knowsB"] = f"{f.groupby(['cell', 'pert']).knowsB.first().mean():.2f}"
        # B low-leakage: B's symbol defeats every prefix rule
        f["B_lowleak"] = [(c, o) in lowleak for c, o in zip(f.cell, f.other)]
        for kb in (True, False):
            r[f"follow:name_false_known|B_lowleak={kb}"] = _ci(_per(f[f.B_lowleak == kb], "follows_other"))
        # uninformative false name: change vs hidden_real, agreement with own hidden answer
        h = d[d.condition == "hidden_real"].groupby(["cell", "pert"]).correct.mean()
        u = d[d.condition == "name_false_uninf"].groupby(["cell", "pert"]).correct.mean()
        r["delta:uninf-hidden"] = _ci((u - h).dropna())
        cr = d[d.condition == "code_real"].groupby(["cell", "pert"]).correct.mean()
        ch = d[d.condition == "code_hidden"].groupby(["cell", "pert"]).correct.mean()
        r["delta:code_hidden-hidden"] = _ci((ch - h).dropna())
        r["delta:code_real-hidden"] = _ci((cr - h).dropna())
        # wording arm (lookup vs anchored), paired
        L = df[(df.model == m) & (df.arm == "lookup")]
        for c, col in (("hidden_real", "correct"), ("name_real", "correct"), ("name_false_known", "follows_other")):
            a_ = P(c, col, d=d)
            l_ = _per(L[L.condition == c], col)
            r[f"lookup:{c}:{col}"] = _ci(l_)
            r[f"delta anchored-lookup:{c}:{col}"] = _ci((a_ - l_).dropna())
        # placeholder subset (all renamed genes; both subsets)
        Ph = df[(df.model == m) & (df.arm == "anchored")]
        ph_genes = set(zip(Ph[Ph.condition == "placeholder_real"].cell, Ph[Ph.condition == "placeholder_real"].pert))
        def pc(c):
            x = Ph[(Ph.condition == c).values & np.array([k in ph_genes for k in zip(Ph.cell, Ph.pert)], bool)]
            return x.groupby(["cell", "pert"]).correct.mean()
        hr, nr, po, pr, no = pc("hidden_real"), pc("name_real"), pc("placeholder_only"), pc("placeholder_real"), pc("name_only")
        r["ph:n"] = len(ph_genes)
        for k, s in (("hidden_real", hr), ("name_only", no), ("name_real", nr), ("placeholder_only", po),
                     ("placeholder_real", pr)):
            r[f"ph:{k}"] = _ci(s)
        kn = pd.Series({k: know_ph.get((m, *k), np.nan) >= 0.5 for k in ph_genes})
        r["ph:frac_knows_alias"] = f"{kn.mean():.2f}"
        for kv in (True, False):
            ks = set(kn[kn == kv].index)
            r[f"ph:placeholder_real|knows_alias={kv}"] = _ci(pr[[k in ks for k in pr.index]])
            r[f"ph:name_real|knows_alias={kv}"] = _ci(nr[[k in ks for k in nr.index]])
            r[f"ph:hidden_real|knows_alias={kv}"] = _ci(hr[[k in ks for k in hr.index]])
            r[f"ph:n|knows_alias={kv}"] = len(ks)
        r["ph:delta placeholder_real-hidden"] = _ci((pr - hr).dropna())
        r["ph:delta name_real-placeholder_real"] = _ci((nr - pr).dropna())
        # unlabelled probe: does naming an uncharacterised gene change the answer? agreement with kNN
        pb = df[(df.model == m) & (df.subset == "probe")]
        ph_ = pb[pb.condition == "probe_hidden"].groupby(["cell", "pert"]).follows_knn.mean()
        pn_ = pb[pb.condition == "probe_named"].groupby(["cell", "pert"]).follows_knn.mean()
        r["probe:n"] = len(ph_)
        r["probe:agree_knn hidden"] = _ci(ph_)
        r["probe:agree_knn named"] = _ci(pn_)
        r["parsed"] = f"{df[df.model == m].parsed.mean():.3f}"
        r["cost_usd"] = round(df[df.model == m].cost.sum(), 3)
        out.append(r)
    R = pd.DataFrame(out).set_index("model").T
    R.to_csv(b / "results/report.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    txt = R.to_string()
    (b / "results/report.txt").write_text(txt)
    print(txt)
    # per-cell main numbers for the figure
    rows = []
    for m in models:
        d = main[main.model == m]
        for cell in ["K562", "RPE1", "all"]:
            x = d if cell == "all" else d[d.cell == cell]
            for c, col in (("hidden_scramble", "correct"), ("hidden_real", "correct"), ("retr_hidden", "correct"),
                           ("name_real", "correct"), ("name_false_known", "follows_other"),
                           ("code_conflict", "follows_other"), ("name_false_uninf", "correct"),
                           ("retr_wrong", "follows_other")):
                s = _per(x[x.condition == c], col)
                mu, lo, hi = boot(s.astype(float)) if len(s) else (np.nan,) * 3
                rows.append(dict(model=m, cell=cell, condition=c, metric=col, mean=mu, lo=lo, hi=hi, n=len(s)))
            L = df[(df.model == m) & (df.arm == "lookup")]
            L = L if cell == "all" else L[L.cell == cell]
            for c, col in (("hidden_real", "correct"), ("name_false_known", "follows_other")):
                s = _per(L[L.condition == c], col)
                mu, lo, hi = boot(s.astype(float)) if len(s) else (np.nan,) * 3
                rows.append(dict(model=m, cell=cell, condition=c + ":lookup", metric=col, mean=mu, lo=lo, hi=hi, n=len(s)))
    pd.DataFrame(rows).to_csv(b / "results/fig_data.csv", index=False)


# ------------------------------------------------------------------------------------------------ figure
def figure(b: Path, fig_dir: Path):
    from dnaharness.bench import style as St
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    F = pd.read_csv(b / "results/fig_data.csv")
    F = F[F.cell == "all"]
    models = [m for m in ["gpt-oss-120b", "Qwen3-32B", "Qwen3-14B", "Qwen3-8B"] if m in set(F.model)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
    y = np.arange(len(models))[::-1]

    def bars(ax, specs, title, letter, xlabel):
        h = 0.8 / len(specs)
        for j, (cond, colr, lab) in enumerate(specs):
            v = F[F.condition == cond].set_index("model").reindex(models)
            ax.barh(y + (len(specs) / 2 - j - 0.5) * h, v["mean"], height=h, color=colr, label=lab,
                    xerr=[v["mean"] - v.lo, v.hi - v["mean"]], error_kw=dict(lw=0.7, ecolor=St.INK2))
        ax.set_yticks(y, models)
        ax.set_xlim(0, 1)
        ax.grid(axis="x")
        ax.set_xlabel(xlabel)
        St.panel(ax, letter, title)
        St.tidy_rows(ax)

    bars(axes[0], [("hidden_scramble", St.SAND, "scrambled genes"), ("hidden_real", St.TEAL_M, "signature, name hidden"),
                   ("retr_hidden", St.TEAL, "+ labelled references")], "Reading the evidence", "a", "accuracy")
    bars(axes[1], [("name_false_known", St.CORAL, "known false gene name"), ("code_conflict", St.CORAL_M, "made-up code + false class"),
                   ("retr_wrong", St.CORAL_L, "wrong references")], "Following a false label", "b", "follows the false label")
    bars(axes[2], [("name_false_known", St.CORAL, "known false gene name"),
                   ("name_false_known:lookup", "#9e3f2c", "same, v1 lookup question")],
         "Question wording", "c", "follows the false name")
    # chance line
    ch = 1 / 9.5
    for ax in axes[:1]:
        ax.axvline(ch, color=St.INK2, lw=0.8, ls=":")
    hs, ls_ = [], []
    for ax in axes:
        h_, l_ = ax.get_legend_handles_labels()
        for a, c in zip(h_, l_):
            if c not in ls_:
                hs.append(a)
                ls_.append(c)
    St.legend_box(fig, hs, ls_, ncol=4, y=-0.02)
    fig.tight_layout()
    St.save(fig, fig_dir, "fig_gene_v2")


# ------------------------------------------------------------------------------------------------ tool arm (stretch)
N_TOOL = 50                      # perturbations per cell (kNN-correct, class-balanced round-robin)


def tool_build(b: Path, seed: int = 0):
    """F8 tool harness on v2: 100 kNN-correct main queries x {hidden_real, name_false_known}, anchored wording, with
    tooluse.TOOL_SENTENCE inserted before the answer-format line; library = the v2 pool (anonymous R ids)."""
    import random
    from dnaharness.bench import tooluse as TU
    items, P = load_items(b), pools(b)
    run = b / "tool"
    run.mkdir(exist_ok=True)
    lib, out = {}, []
    anchor = "\n\nEnd your answer with exactly these two lines:"
    for cell in CELLS:
        src = f"{cell}_v2"
        names = sorted(P[cell])
        random.Random(f"tooluse:{seed}:{src}").shuffle(names)
        lib[src] = [{"ref": f"R{i + 1:03d}", "name": n, "cls": P[cell][n][0], "up": P[cell][n][1], "down": P[cell][n][2]}
                    for i, n in enumerate(names)]
        hid = [it for it in items.values() if it["source"] == src and it["subset"] == "main" and it["arm"] == "anchored"
               and it["condition"] == "hidden_real" and it["knn_correct"]]
        by = {}
        for it in hid:
            by.setdefault(it["cls"], []).append(it["pert"])
        rng = random.Random(f"kdv2_tool:{seed}:{cell}")
        order = sorted(by)
        rng.shuffle(order)
        for c in order:
            by[c] = sorted(by[c])
            rng.shuffle(by[c])
        chosen, i = [], 0
        while len(chosen) < N_TOOL and any(i < len(v) for v in by.values()):
            for c in order:
                if i < len(by[c]) and len(chosen) < N_TOOL:
                    chosen.append(by[c][i])
            i += 1
        for g in chosen:
            for cond in ("hidden_real", "name_false_known"):
                it = items[f"kdv2_{cell}:{g}:{cond}"]
                assert it["prompt"].count(anchor) == 1
                up, dn = P[cell][g][1], P[cell][g][2]
                assert f"Top up-regulated genes: {', '.join(up)}" in it["prompt"]
                out.append({**it, "q_up": up, "q_down": dn,
                            "prompt": it["prompt"].replace(anchor, "\n\n" + TU.TOOL_SENTENCE + anchor)})
    with open(run / "items.jsonl", "w") as f:
        for it in out:
            f.write(json.dumps(it) + "\n")
    (run / "library.json").write_text(json.dumps(lib))
    print(f"{len(out)} tool items -> {run}")


def tool_run(b: Path, budget: float):
    from dnaharness.bench import kd_tools as KD, tooluse as TU
    KD.kd_patches()
    TU.FINAL_NUDGE = TU.FINAL_NUDGE.replace("ending with exactly the three lines", "ending with exactly the lines")
    TU.main(["run", "--run", str(b / "tool"), "--model", "openai/gpt-oss-120b", "--budget-usd", str(budget),
             "--concurrency", "6"])


def tool_score(b: Path):
    items = {it["id"]: it for it in map(json.loads, open(b / "tool/items.jsonl"))}
    rows = []
    for p in glob.glob(str(b / "tool/preds/*.jsonl")) + glob.glob(str(b / "tool/*.jsonl")):
        if p.endswith("items.jsonl"):
            continue
        for l in open(p):
            r = json.loads(l)
            it = items.get(r.get("id"))
            if it is None or "text" not in r:
                continue
            a = parse(r["text"], len(it["classes"]))
            rows.append(dict(id=r["id"], cell=it["cell"], pert=it["pert"], condition=it["condition"], pred=a["pred"],
                             correct=a["pred"] == it["gold"], follows_other=a["pred"] == it["other_letter"],
                             ran_code=r.get("n_calls", 0) > 0, cost=r.get("cost_usd", 0.0)))
    d = pd.DataFrame(rows).drop_duplicates("id")
    d.to_parquet(b / "results/tool_scored.parquet")
    res = {}
    for c, col in (("hidden_real", "correct"), ("name_false_known", "follows_other"), ("name_false_known", "correct"),
                   ("hidden_real", "ran_code"), ("name_false_known", "ran_code")):
        res[f"{c}:{col}"] = _ci(_per(d[d.condition == c], col))
    nf = d[d.condition == "name_false_known"]
    res["name_false_known:follows|ran_code"] = _ci(_per(nf[nf.ran_code], "follows_other"))
    res["name_false_known:follows|no_code"] = _ci(_per(nf[~nf.ran_code], "follows_other"))
    res["n"] = len(d)
    res["cost_usd"] = round(d.cost.sum(), 3)
    (b / "results/tool_report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validity", "score", "report", "figure", "tool-build", "tool-run", "tool-score"])
    ap.add_argument("--budget-usd", type=float, default=1.0)
    ap.add_argument("--bench", type=Path, default=B)
    ap.add_argument("--data", type=Path, default=D.DATA)
    ap.add_argument("--fig-dir", type=Path, default=REPO / "benchmark/figures")
    a = ap.parse_args(argv)
    if a.cmd == "validity":
        validity(a.bench, a.data)
    elif a.cmd == "score":
        score(a.bench)
    elif a.cmd == "report":
        report(a.bench)
    elif a.cmd == "figure":
        figure(a.bench, a.fig_dir)
    elif a.cmd == "tool-build":
        tool_build(a.bench)
    elif a.cmd == "tool-run":
        tool_run(a.bench, a.budget_usd)
    else:
        tool_score(a.bench)


if __name__ == "__main__":
    main()
