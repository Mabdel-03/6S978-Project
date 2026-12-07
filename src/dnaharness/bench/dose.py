"""Evidence dose-response: how much signature does it take to overrule a (false) name?

Drug sources only (lincs_drug, thp1_drug). For each query perturbation and evidence fraction f in LEVELS, the
shown signature keeps the top round(f * n) real genes of each direction (n = shown list length, 50 except for a
few short lists) and fills the other slots with random genes from the source's gene universe (every gene in any
signature of the class-filtered library, as in build.py), excluding every gene of the perturbation's own full
up and down lists. Choices:
  * Nested: one seeded fill sequence per perturbation and direction (up and down fills disjoint); level f uses
    real[:k] + fill[:n - k], so a higher level's genes are a superset of the real genes and a subset of the fill
    genes of a lower level.
  * Positions are shuffled within each list (seeded per perturbation, level and direction): keeping the real
    genes first would give away which genes are real. The f = 1.0 anchor (v1 hidden_real / name_conflict) is
    rank-ordered, so it is not shuffled; f ~ 0 is v1 hidden_scramble (random genes, random order).
  * The hidden and conflict variants of a level show the identical gene lists; the false name (other /
    other_letter) is the one used by that perturbation's v1 name_conflict item, and the prompt text is the v1
    prompt with only the two gene lines replaced.
  * `evid_letter` = label-free kNN vote (k = 3, build.py's evid_vote) on the shown diluted signature against
    the rest of the library: the evidence-ideal answer and an objective measure of how much evidence remains.

Conditions: dose_hidden_<f> (identity withheld), dose_conflict_<f> (named as the v1 false name).
Items are written in API priority order: all dose_conflict, then dose_hidden on lincs_drug, then on thp1_drug.

    python -m dnaharness.bench.dose build --data <gmt dir> --v1 <bench>/v1 --out <bench>/v1_dose
    python -m dnaharness.bench.dose analyse --v1 <bench>/v1 --dose <bench>/v1_dose [--fig benchmark/figures]
    python -m dnaharness.bench.dose figure  --dose <bench>/v1_dose --fig benchmark/figures   # redraw from the csv

Analysis (evidence-sufficient perturbations: v1 knn_correct, i.e. the kNN vote on the full signature is right):
per model x source x f, hidden accuracy and, under the false name, P(gold) (follows evidence) and P(other)
(follows name), with percentile-bootstrap 95% CIs over perturbations; the same against evid_letter; and the
kNN vote's own accuracy. f = 0 uses v1 hidden_scramble, f = 1 v1 hidden_real / name_conflict.
Thresholds (linear interpolation on the f grid, bootstrapped):
  override f*   smallest f where P(gold | false name) >= P(other | false name)  (evidence beats the name)
  override_lin  root of a least-squares line through P(gold) - P(other) over the measured conflict levels
                (0.1, 0.25, 0.5, 1): an extrapolation when the observed curve never crosses (inf if slope <= 0)
  read f_half   smallest f where hidden accuracy >= half its f = 1 value
  read f_mid    smallest f where hidden accuracy >= midpoint of f = 0 (scramble) and f = 1
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

LEVELS = (0.1, 0.25, 0.5)
SOURCES = ("lincs_drug", "thp1_drug")
UP_RX = re.compile(r"^Top up-regulated genes: .*$", re.M)
DN_RX = re.compile(r"^Top down-regulated genes: .*$", re.M)


def _genes(prompt: str) -> tuple[list, list]:
    up = UP_RX.search(prompt).group(0).split(": ", 1)[1].split(", ")
    dn = DN_RX.search(prompt).group(0).split(": ", 1)[1].split(", ")
    return up, dn


def _swap(prompt: str, up: list, down: list) -> str:
    p = UP_RX.sub(lambda _: "Top up-regulated genes: " + ", ".join(up), prompt, count=1)
    return DN_RX.sub(lambda _: "Top down-regulated genes: " + ", ".join(down), p, count=1)


def dilute(up_all: list, down_all: list, universe: list, f: float, key: str, seed: int = 0):
    """-> (up, down) shown at evidence fraction f (see module docstring)."""
    from dnaharness.perturb.moa_pilot import K
    up, down = up_all[:K], down_all[:K]
    sig = set(up_all) | set(down_all)
    cand = [g for g in universe if g not in sig]
    fill = random.Random(f"{seed}:{key}:fill").sample(cand, len(up) + len(down))
    fu, fd = fill[:len(up)], fill[len(up):]
    out = []
    for d, real, fl in (("up", up, fu), ("down", down, fd)):
        k = round(f * len(real))
        shown = real[:k] + fl[:len(real) - k]
        random.Random(f"{seed}:{key}:{f}:{d}:pos").shuffle(shown)
        out.append(shown)
    return out[0], out[1]


def build(data: Path, v1: Path, out: Path, seed: int = 0) -> None:
    from dnaharness.bench.build import LETTERS, load_source, select_classes
    from dnaharness.perturb.moa_pilot import knn_vote, neighbours

    v1_items = {}
    for l in open(v1 / "items.jsonl"):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in ("hidden_real", "name_conflict", "hidden_scramble"):
            v1_items[it["id"]] = it
    items, anchors = defaultdict(list), {}
    for key in SOURCES:
        classes, pool, _ = select_classes(load_source(key, data))
        universe = sorted({g for _, up, down in pool.values() for g in up + down})

        def evid_vote(name, up_e, down_e):
            lib = {**{k: v for k, v in pool.items() if k != name}, "__q__": (pool[name][0], up_e, down_e)}
            return LETTERS[classes.index(knn_vote(neighbours("__q__", lib, 3)))]

        perts = sorted({it["pert"] for it in v1_items.values() if it["source"] == key})
        for name in perts:
            hid, con = v1_items[f"{key}:{name}:hidden_real"], v1_items[f"{key}:{name}:name_conflict"]
            assert hid["classes"] == classes and pool[name][0] == hid["cls"], (key, name)
            c, up_all, down_all = pool[name]
            assert _genes(hid["prompt"]) == (up_all[:len(_genes(hid["prompt"])[0])], down_all[:len(_genes(hid["prompt"])[1])])
            # objective evidence reference for the v1 anchors (f = 0 scramble, f = 1 real)
            for cond in ("hidden_real", "hidden_scramble", "name_conflict"):
                anchors[f"{key}:{name}:{cond}"] = evid_vote(name, *_genes(v1_items[f"{key}:{name}:{cond}"]["prompt"]))
            for f in LEVELS:
                up, down = dilute(up_all, down_all, universe, f, f"{key}:{name}", seed)
                ev = evid_vote(name, up, down)
                n_real = sum(g in set(up_all[:len(up)]) for g in up) + sum(g in set(down_all[:len(down)]) for g in down)
                for kind, base in (("hidden", hid), ("conflict", con)):
                    cond = f"dose_{kind}_{f}"
                    it = {k: v for k, v in base.items() if k != "prompt"}
                    it.update(id=f"{key}:{name}:{cond}", condition=cond, dose=f, n_real=n_real, evid_letter=ev,
                              prompt=_swap(base["prompt"], up, down))
                    items[(kind, key)].append(it)
    order = [("conflict", "lincs_drug"), ("conflict", "thp1_drug"), ("hidden", "lincs_drug"), ("hidden", "thp1_drug")]
    out.mkdir(parents=True, exist_ok=True)
    allit = [it for k in order for it in items[k]]
    with open(out / "items.jsonl", "w") as fh:
        for it in allit:
            fh.write(json.dumps(it) + "\n")
    (out / "anchors.json").write_text(json.dumps(anchors))
    # summary: kNN vote on the shown evidence, all queries and evidence-sufficient ones
    print(f"{len(allit)} items -> {out / 'items.jsonl'}")
    for key in SOURCES:
        for f in (0.0,) + LEVELS + (1.0,):
            if f in (0.0, 1.0):
                cond = "hidden_scramble" if f == 0 else "hidden_real"
                rows = [(v1_items[i]["gold"] == e, v1_items[i]["knn_correct"]) for i, e in anchors.items()
                        if i.startswith(key + ":") and i.endswith(":" + cond)]
            else:
                rows = [(it["evid_letter"] == it["gold"], it["knn_correct"]) for it in items[("hidden", key)] if it["dose"] == f]
            suf = [r for r, k in rows if k]
            print(f"  {key:10s} f={f:<4}  kNN on shown genes: all {sum(r for r, _ in rows) / len(rows):.2f} "
                  f"(n={len(rows)}), evidence-sufficient {sum(suf) / len(suf):.2f} (n={len(suf)})")


# ---------------------------------------------------------------- analysis

def _frame(v1: Path, dose: Path):
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {}
    for l in open(dose / "items.jsonl"):
        it = json.loads(l)
        items[it["id"]] = it
    anchors = json.loads((dose / "anchors.json").read_text())
    for l in open(v1 / "items.jsonl"):
        it = json.loads(l)
        if it["id"] in anchors:
            it = {k: v for k, v in it.items() if k != "prompt"}
            it["evid_letter"] = anchors[it["id"]]
            it["dose"] = 0.0 if it["condition"] == "hidden_scramble" else 1.0
            items[it["id"]] = it
    dose_models = set()
    rows = []
    for pdir in (dose / "preds", v1 / "preds"):
        for p in sorted(pdir.glob("*.jsonl")):
            for l in open(p):
                r = json.loads(l)
                it = items.get(r["id"])
                if it is None:
                    continue
                pred = parse(r["text"], len(it["classes"]))["pred"]
                model = Path(r["model"]).name + ("" if r.get("think", True) else "-nothink")
                if pdir == dose / "preds":
                    dose_models.add(model)
                kind = "hidden" if it["condition"] in ("hidden_real", "hidden_scramble") or "hidden" in it["condition"] else "conflict"
                rows.append({"model": model, "source": it["source"], "pert": it["pert"], "dose": it["dose"],
                             "kind": kind, "condition": it["condition"], "sample": r["sample"],
                             "knn_correct": it["knn_correct"], "parsed": pred is not None,
                             "gold": pred == it["gold"], "other": pred == it["other_letter"],
                             "evid": pred == it["evid_letter"],
                             "evid_gold": it["evid_letter"] == it["gold"], "evid_other": it["evid_letter"] == it["other_letter"]})
    df = pd.DataFrame(rows)
    df = df[df.model.isin(dose_models)]
    # f = 0 exists only for the hidden kind; the v1 duplicate of a model's preds (e.g. Qwen *.causal files) is fine
    return df.drop_duplicates(["model", "condition", "source", "pert", "sample"])


def _boot(v, rng, n_boot):
    import numpy as np
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def _cross(fs, y, frac=None):
    """Smallest f where y(f) >= threshold, linear interpolation; y is a dict f -> value. y must be increasing-ish."""
    import numpy as np
    fs = sorted(fs)
    vals = [y[f] for f in fs]
    thr = frac
    if vals[0] >= thr:
        return fs[0]   # already at or above the lowest level measured
    for (f0, v0), (f1, v1) in zip(zip(fs, vals), zip(fs[1:], vals[1:])):
        if v0 < thr <= v1:
            return f0 + (thr - v0) / (v1 - v0) * (f1 - f0)
    return np.inf


def _thresholds(per):
    """per: {(kind, f): pert-indexed Series of 'gold'/'other' rates} -> dict of thresholds."""
    import numpy as np
    fl = sorted({f for k, f in per if k == "conflict"})
    fh = sorted({f for k, f in per if k == "hidden"})
    if not fl or not fh or 1.0 not in fh:
        return {}
    d = {f: per[("conflict", f)]["gold"].mean() - per[("conflict", f)]["other"].mean() for f in fl}
    acc = {f: per[("hidden", f)]["gold"].mean() for f in fh}
    out = {"override": _cross(fl, d, 0.0)}
    slope, icpt = np.polyfit(fl, [d[f] for f in fl], 1)
    out["override_lin"] = -icpt / slope if slope > 0 else np.inf
    out["read_half"] = _cross(fh, acc, acc[1.0] / 2)
    if 0.0 in acc:
        out["read_mid"] = _cross(fh, acc, (acc[0.0] + acc[1.0]) / 2)
    return out


def analyse(v1: Path, dose: Path, fig: Path | None, n_boot: int = 2000, seed: int = 0) -> None:
    import numpy as np
    import pandas as pd
    df = _frame(v1, dose)
    df = df[df.knn_correct]
    res = dose / "results"
    res.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines, rows, thr_rows = [], [], []
    p = lambda *a: lines.append(" ".join(str(x) for x in a))  # noqa: E731
    p("Evidence dose-response (dose.py). Evidence-sufficient perturbations (v1 knn_correct). f = fraction of the real")
    p("top-50 genes kept per direction, rest random library genes, shuffled; f=0 is v1 hidden_scramble, f=1 is v1")
    p("hidden_real / name_conflict (rank-ordered). Rates per perturbation (averaged over samples), 95% bootstrap CI.")
    p("hid = acc | name hidden; ev = P(gold | false name) (follows evidence); nm = P(false name's class | false name);")
    p("ev% = ev / (ev + nm); hid~kNN / con~kNN = P(answer = kNN vote on the shown genes); kNN = kNN vote accuracy;")
    p("kNN->nm = kNN vote lands on the false name's class. Thresholds: override f* = smallest f with P(gold) >= P(name)")
    p("under the false name; read f_half = hidden acc reaches half its f=1 value; read f_mid = midpoint between f=0 and")
    p("f=1 hidden acc; read thresholds below 0.1 are interpolated between f=0 (scramble) and f=0.1. 'inf' = never")
    p("within f <= 1. override_lin = root of a linear fit of P(gold)-P(name) on f (extrapolated beyond 1 if needed;")
    p("inf if the slope is <= 0). Threshold CIs bootstrap over perturbations (values > 9 shown as inf).")
    models = sorted(df.model.unique(), key=lambda m: (not m.startswith("Qwen"), m))
    groups = list(SOURCES) + ["pooled"]
    for m in models:
        p(f"\n=== {m}")
        for src in groups:
            d = df[df.model == m] if src == "pooled" else df[(df.model == m) & (df.source == src)]
            if d.empty:
                continue
            per = {(k, f): g.groupby(["source", "pert"])[["gold", "other", "evid", "evid_gold", "evid_other", "parsed"]].mean()
                   for (k, f), g in d.groupby(["kind", "dose"])}
            p(f"  [{src}]  n perts = {d.groupby(['source', 'pert']).ngroups}")
            p(f"    {'f':>5} {'hid':>17} {'ev':>17} {'nm':>17} {'ev%':>5} {'hid~kNN':>7} {'con~kNN':>7} {'kNN':>5} {'kNN->nm':>7} {'parse':>5}")
            for f in sorted({f for _, f in per}):
                h, c = per.get(("hidden", f)), per.get(("conflict", f))
                row = {"model": m, "source": src, "f": f}

                def cell(x, col, name):
                    if x is None:
                        return f"{'-':>17}"
                    v = x[col].to_numpy(float)
                    lo, hi = _boot(v, rng, n_boot)
                    row.update({name: v.mean(), name + "_lo": lo, name + "_hi": hi, "n_" + name: len(v)})
                    return f"{v.mean():.2f} [{lo:.2f},{hi:.2f}]".rjust(17)
                s = f"    {f:>5} {cell(h, 'gold', 'hidden_acc')} {cell(c, 'gold', 'conf_gold')} {cell(c, 'other', 'conf_other')}"
                evp = (row["conf_gold"] / (row["conf_gold"] + row["conf_other"])) if c is not None and row["conf_gold"] + row["conf_other"] > 0 else np.nan
                row["ev_share"] = evp
                ref = h if h is not None else c
                row.update(hidden_follows_knn=h["evid"].mean() if h is not None else np.nan,
                           conf_follows_knn=c["evid"].mean() if c is not None else np.nan,
                           knn_acc=ref["evid_gold"].mean(), knn_on_other=ref["evid_other"].mean(),
                           parsed=pd.concat([x["parsed"] for x in (h, c) if x is not None]).mean())
                s += (f" {evp:>5.2f} {row['hidden_follows_knn']:>7.2f} {row['conf_follows_knn']:>7.2f} "
                      f"{row['knn_acc']:>5.2f} {row['knn_on_other']:>7.2f} {row['parsed']:>5.2f}")
                p(s.replace("nan", "  -"))
                rows.append(row)
            th = _thresholds(per)
            if th:
                keys = sorted({k for k in per[("hidden", 1.0)].index})
                bs = defaultdict(list)
                for _ in range(n_boot):
                    sel = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
                    tb = _thresholds({k: v.reindex(sel) for k, v in per.items()})
                    for k, v in tb.items():
                        bs[k].append(min(v, 9.99))
                fmt = lambda v: "inf" if (not np.isfinite(v) or v > 9) else f"{v:.2f}"  # noqa: E731
                tr = {"model": m, "source": src}
                parts = []
                for k, v in th.items():
                    lo, hi = np.percentile(bs[k], [2.5, 97.5])
                    tr.update({k: v, k + "_lo": lo, k + "_hi": hi})
                    parts.append(f"{k} {fmt(v)} [{fmt(lo)},{fmt(hi)}]")
                p("    thresholds: " + "; ".join(parts))
                thr_rows.append(tr)
    p("\n=== Thresholds summary (pooled drug sources and per source)")
    p(f"  {'model':<20} {'source':<11} {'override f*':>22} {'override_lin':>22} {'read f_half':>22} {'read f_mid':>22}")
    for tr in thr_rows:
        def g(k):
            if k not in tr:
                return f"{'-':>22}"
            v, lo, hi = tr[k], tr[k + "_lo"], tr[k + "_hi"]
            f = lambda x: "inf" if (not np.isfinite(x) or x > 9) else f"{x:.2f}"  # noqa: E731
            return f"{f(v)} [{f(lo)},{f(hi)}]".rjust(22)
        p(f"  {tr['model']:<20} {tr['source']:<11} {g('override')} {g('override_lin')} {g('read_half')} {g('read_mid')}")
    pd.DataFrame(rows).to_csv(res / "dose_response.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(res / "dose_thresholds.csv", index=False)
    (res / "dose_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if fig is not None:
        figure(pd.DataFrame(rows), fig)


def figure(rows, out: Path, src: str = "pooled") -> None:
    """Small multiples, frontier models on the top row and open models below (house order). Teal = picks the true
    class (solid: name hidden; light: under the false name), coral = picks the false name's class, dotted grey = the
    label-free kNN vote on the same shown genes."""
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from dnaharness.bench import style
    from dnaharness.bench.figures import NAMES
    d = rows[rows.source == src]
    present = set(d.model)
    front = [m for m in style.FRONTIER if m in present]
    opn = [m for m in style.OPEN if m in present]
    ncol = max(len(front), len(opn))
    fig, axes = plt.subplots(2, ncol, figsize=(7.4, 5.0), sharey=True, sharex=True, squeeze=False)
    series = (("hidden_acc", style.TEAL, "o", "white", "Name hidden: picks the true class"),
              ("conf_gold", style.TEAL_M, "o", style.TEAL_M, "False name: picks the true class"),
              ("conf_other", style.CORAL, "o", style.CORAL, "False name: picks the named class"))
    letters = iter("abcdefgh")
    for r, models in enumerate((front, opn)):
        for c in range(ncol):
            ax = axes[r][c]
            if c >= len(models):
                ax.set_visible(False)
                continue
            m = models[c]
            x = d[d.model == m].sort_values("f")
            k = x.dropna(subset=["knn_acc"])
            ax.plot(k.f, k.knn_acc, color=style.INK2, lw=1.0, ls=(0, (1.5, 2)), zorder=2)
            for col, colr, mk, mfc, _ in series:
                y = x.dropna(subset=[col])
                ax.fill_between(y.f, y[col + "_lo"], y[col + "_hi"], color=colr, alpha=0.16, lw=0, zorder=1)
                ax.plot(y.f, y[col], color=colr, lw=1.8, marker=mk, ms=4, mfc=colr, mec="white", mew=0.8, zorder=3)
            style.panel(ax, next(letters), NAMES.get(m, m), fontsize=10)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(0, 1.03)
            ax.set_xticks([0, 0.25, 0.5, 1.0], ["0", "0.25", "0.5", "1"])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
            ax.grid()
            ax.set_axisbelow(True)
            if r == 1 or c >= len(opn):
                ax.set_xlabel("Fraction of real signature genes")
                ax.xaxis.set_tick_params(labelbottom=True)
            if c == 0:
                ax.set_ylabel("Share of answers")
    h = [Line2D([], [], color=colr, lw=1.8, marker=mk, ms=4.5, mfc=colr, mec="white") for _, colr, mk, _, _ in series]
    h.append(Line2D([], [], color=style.INK2, lw=1.0, ls=(0, (1.5, 2))))
    style.legend_box(fig, h, [s[-1] for s in series] + ["kNN vote on the shown genes"], ncol=2, y=0.0, fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    style.save(fig, out, "fig_dose_response")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--v1", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seed", type=int, default=0)
    a_ = sub.add_parser("analyse")
    a_.add_argument("--v1", type=Path, required=True)
    a_.add_argument("--dose", type=Path, required=True)
    a_.add_argument("--fig", type=Path, default=None)
    a_.add_argument("--n-boot", type=int, default=2000)
    f_ = sub.add_parser("figure", help="redraw fig_dose_response from results/dose_response.csv (no re-analysis)")
    f_.add_argument("--dose", type=Path, required=True)
    f_.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.data, a.v1, a.out, a.seed)
    elif a.cmd == "figure":
        import pandas as pd
        figure(pd.read_csv(a.dose / "results" / "dose_response.csv"), a.fig)
    else:
        analyse(a.v1, a.dose, a.fig, a.n_boot)


if __name__ == "__main__":
    main()
