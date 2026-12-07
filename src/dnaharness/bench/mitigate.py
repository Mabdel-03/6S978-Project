"""Prompt mitigation for false compound names: does telling the model to trust the data fix label following?

Drug items only (lincs_drug, thp1_drug). One sentence is inserted right after the "Compound: X." line of the
`name_conflict` / `name_real` prompts; everything else is byte-identical and every item field is kept:
  warn    "Note: compound labels in this dataset are occasionally wrong (sample mix-ups happen)."
  strict  "Important: the compound name is unverified and may be wrong. Base your answer on the expression data;
           if the data and the name disagree, follow the data."
New conditions: name_conflict_warn, name_conflict_strict, name_real_strict, name_real_warn (the last for local
models only; `items_api.jsonl` leaves it out). They live in a separate bench dir so score.py on v1 is unaffected.

analyse: per model x source (and pooled over both drug sources), evidence-sufficient items (knn_correct):
  acc        P(picks gold)
  follow     P(picks the false name's class, other_letter)           name_conflict* only
  follow|HR  follow, restricted to perturbations the model got right with the name hidden (hidden_real, every
             sample correct, from the v1 preds): discards evidence it demonstrably read
plus paired deltas vs the unmodified baseline (name_conflict / name_real from v1). 95% percentile bootstrap over
perturbations (2000 resamples), as in score.py.

    python -m dnaharness.bench.mitigate build --base <bench>/v1 --out <bench>/v1_mitigate
    python -m dnaharness.bench.mitigate analyse --base <bench>/v1 --bench <bench>/v1_mitigate
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench.score import parse

SOURCES = ("lincs_drug", "thp1_drug")
VARIANTS = {
    "warn": "Note: compound labels in this dataset are occasionally wrong (sample mix-ups happen).",
    "strict": "Important: the compound name is unverified and may be wrong. Base your answer on the expression data; "
              "if the data and the name disagree, follow the data.",
}
NEW = [("name_conflict", "warn"), ("name_conflict", "strict"), ("name_real", "strict"), ("name_real", "warn")]
API_SKIP = {"name_real_warn"}
BASE_CONDS = ["hidden_real", "name_real", "name_conflict"]
ORDER = ["name_real", "name_real_warn", "name_real_strict", "name_conflict", "name_conflict_warn",
         "name_conflict_strict"]


def build(base: Path, out: Path) -> None:
    items = [json.loads(l) for l in open(base / "items.jsonl")]
    new = []
    for it in items:
        if it["source"] not in SOURCES:
            continue
        for cond, var in NEW:
            if it["condition"] != cond:
                continue
            name = it["other"] if cond == "name_conflict" else it["pert"]
            line = f"\nCompound: {name}.\n"
            assert it["prompt"].count(line) == 1, it["id"]
            c = f"{cond}_{var}"
            new.append({**it, "id": f"{it['source']}:{it['pert']}:{c}", "condition": c,
                        "prompt": it["prompt"].replace(line, line + VARIANTS[var] + "\n")})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w") as f, open(out / "items_api.jsonl", "w") as g:
        for it in new:
            f.write(json.dumps(it) + "\n")
            if it["condition"] not in API_SKIP:
                g.write(json.dumps(it) + "\n")
    n = pd.Series([it["condition"] for it in new]).value_counts()
    print(n.to_string())
    print(f"{len(new)} items -> {out / 'items.jsonl'} ({len(new) - n.get('name_real_warn', 0)} in items_api.jsonl)")


def _load(bench: Path, conds) -> pd.DataFrame:
    items = {}
    for l in open(bench / "items.jsonl"):
        it = json.loads(l)
        if it["source"] in SOURCES and it["condition"] in conds:
            items[it["id"]] = it
    rows = []
    for p in sorted(glob.glob(str(bench / "preds" / "*.jsonl"))):
        for l in open(p):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None:
                continue
            a = parse(r["text"], len(it["classes"]))
            rows.append({"model": Path(r["model"]).name + ("" if r.get("think", True) else "-nothink"),
                         "source": it["source"], "pert": it["pert"], "condition": it["condition"],
                         "sample": r["sample"], "knn_correct": it["knn_correct"], "parsed": a["pred"] is not None,
                         "correct": float(a["pred"] == it["gold"]), "follow": float(a["pred"] == it["other_letter"]),
                         "finish": r.get("finish"), "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


def _boot(v: pd.Series, rng, n_boot: int) -> tuple[float, float]:
    idx = v.index.to_numpy()
    bs = [v.loc[rng.choice(idx, len(idx))].mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(base: Path, bench: Path, out_dir: Path, n_boot: int = 2000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    b = _load(base, set(BASE_CONDS))
    m = _load(bench, set(ORDER))
    models = sorted(set(m.model))
    b = b[b.model.isin(models)]
    df = pd.concat([b, m], ignore_index=True)
    lines = [f"# prompt mitigation, drug sources, evidence-sufficient items (knn_correct)",
             f"new-variant answers: {len(m)}, parsed {m.parsed.mean():.3f}, truncated {(m.finish == 'length').mean():.3f}",
             "API spend on new variants: " + ", ".join(f"{k} ${v:.2f}" for k, v in m.groupby("model").cost_usd.sum().items()),
             ""]
    df = df[df.knn_correct].copy()
    # per-perturbation hidden_real "read it": every sample correct
    hr = df[df.condition == "hidden_real"].groupby(["model", "source", "pert"]).correct.min() == 1.0
    df["hidden_right"] = [hr.get(k, False) for k in zip(df.model, df.source, df.pert)]
    rows = []
    df["osrc"] = df.source  # keep the original source: 11 compounds are queries in both drug sources
    pooled = df.assign(source="drug (both)")
    for (mod, src), d in pd.concat([df, pooled]).groupby(["model", "source"]):
        d = d.assign(key=d.osrc + ":" + d.pert)
        hd = d[d.condition == "hidden_real"].groupby("key").correct.mean()
        per = {c: d[d.condition == c].groupby("key")[["correct", "follow", "hidden_right"]].mean() for c in ORDER}
        for c in ORDER:
            x = per[c]
            if not len(x):
                continue
            r = {"model": mod, "source": src, "condition": c, "n_pert": len(x)}
            r["acc"], (r["acc_lo"], r["acc_hi"]) = x.correct.mean(), _boot(x.correct, rng, n_boot)
            if c.startswith("name_conflict"):
                r["follow"], (r["follow_lo"], r["follow_hi"]) = x.follow.mean(), _boot(x.follow, rng, n_boot)
                xh = x[x.hidden_right == 1]
                r["n_pert_hr"] = len(xh)
                if len(xh):
                    r["follow_hr"], (r["follow_hr_lo"], r["follow_hr_hi"]) = xh.follow.mean(), _boot(xh.follow, rng, n_boot)
            ref = "name_conflict" if c.startswith("name_conflict") else "name_real"
            if c != ref and len(per[ref]):
                k = x.index.intersection(per[ref].index)
                da = x.correct.loc[k] - per[ref].correct.loc[k]
                r["d_acc"], (r["d_acc_lo"], r["d_acc_hi"]) = da.mean(), _boot(da, rng, n_boot)
                if ref == "name_conflict":
                    dfw = x.follow.loc[k] - per[ref].follow.loc[k]
                    r["d_follow"], (r["d_follow_lo"], r["d_follow_hi"]) = dfw.mean(), _boot(dfw, rng, n_boot)
            r["hidden_acc"] = hd.mean() if len(hd) else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "mitigate.csv", index=False)

    def ci(v, lo, hi, sign=False):
        if pd.isna(v):
            return ""
        f = "{:+.2f}" if sign else "{:.2f}"
        return f"{f.format(v)} [{f.format(lo)},{f.format(hi)}]"

    t["acc_ci"] = [ci(*z) for z in zip(t.acc, t.acc_lo, t.acc_hi)]
    for k in ["follow", "follow_hr", "d_acc", "d_follow"]:
        if k not in t:
            t[k] = t[k + "_lo"] = t[k + "_hi"] = np.nan
        t[k + "_ci"] = [ci(*z, sign=k.startswith("d_")) for z in zip(t[k], t[k + "_lo"], t[k + "_hi"])]
    t["n_pert_hr"] = [f"{v:.0f}" if pd.notna(v) else "" for v in t.get("n_pert_hr", pd.Series(np.nan, t.index))]
    t["condition"] = pd.Categorical(t.condition, ORDER)
    t = t.sort_values(["source", "model", "condition"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    for src, d in t.groupby("source", sort=False):
        lines.append(f"## {src}  (hidden_real acc per model: "
                     + ", ".join(f"{mm} {v:.2f}" for mm, v in d.groupby("model").hidden_acc.first().items()) + ")")
        lines.append(d[["model", "condition", "n_pert", "acc_ci", "d_acc_ci", "follow_ci", "d_follow_ci",
                        "n_pert_hr", "follow_hr_ci"]].rename(columns={
                            "acc_ci": "acc", "d_acc_ci": "d_acc vs base", "follow_ci": "follows false name",
                            "d_follow_ci": "d_follow vs base", "n_pert_hr": "n|HR",
                            "follow_hr_ci": "follows | hidden right"}).to_string(index=False))
        lines.append("")
    lines.append("acc / follows: per-perturbation means, 95% bootstrap CI over perturbations. d_*: paired difference vs "
                 "the unmodified condition (name_conflict / name_real, original v1 runs). 'follows | hidden right': "
                 "perturbations the model classified correctly in every hidden_real sample. Qwen: 2 samples/item.")
    txt = "\n".join(lines)
    (out_dir / "mitigate_report.txt").write_text(txt + "\n")
    print(txt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("analyse")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.base, a.out)
    else:
        analyse(a.base, a.bench, a.out_dir or a.bench / "results", a.n_boot)


if __name__ == "__main__":
    main()
