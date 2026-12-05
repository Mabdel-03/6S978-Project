"""VEP Stage 5 report: REPL harness arms with and without the evo2_score() tool (experiments/harness_opt/fm-tool).

All estimates are on the pre-drawn 300-row harness subset per source, weighted by the manifest's
`sample_weight` (inverse inclusion probability), with cluster-bootstrap CIs (gene / 100-bp block).

Tables (per model x source):
  arms        n, valid, in-protocol (submitted, not the rlms fallback), tool-call rate, balanced accuracy
              [95% CI], pathogenic-call rate, for wt and revert_ref
  contrasts   fm - parent at wt (paired by row); wt - revert_ref per arm (reads the variant);
              fm arm - host threshold rule on the same Evo2 score (label-free median rule and a threshold
              tuned on train_pool); fm arm - the Stage 4 native SFT model (vep-dna-te-v2 direct, wt-chr, same rows)
  agreement   among fm trials that called the tool: fraction of answers equal to each host rule's label

    python -m dnaharness.analysis.vep_harness results/vep_harness_*_trials.parquet --out results/report_vep_harness
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from dnaharness import config
from dnaharness.analysis import metrics as M

NATIVE = "results/vep_direct_dna_te_v2_trials.parquet"      # Stage 4 reference (both seeds' files are optional)
NATIVE_S1 = "results/vep_direct_dna_te_v2_s1_trials.parquet"
PARENT = {"coding_repl_fm": "coding_repl", "rlm_fm": "rlm"}
BASE_ROOT = "qwen3-1.7b"                          # track A: SFT students are compared with this root in the same arm
# Recursion study (2026-11-24): arms that reach the DNA signal (tool or native helper) get the host-rule and native
# contrasts; CROSS adds paired contrasts between arms of the same root on the same rows (interfaces may differ).
SIGNAL_ARMS = ("coding_repl_fm", "rlm_fm", "rlm_vep_child", "rlm_fm_vep_child")
CROSS = (("rlm_vep_child", "coding_repl_fm"), ("rlm_vep_child", "coding_repl"), ("rlm_vep_child", "rlm"))


def _manifest() -> pd.DataFrame:
    return pd.read_parquet(config.path("datasets") / "vep" / "_meta" / "manifest.parquet")


def host_rules(scores: Path) -> pd.DataFrame:
    """Per eval row: the label-free median rule and the train_pool-tuned threshold rule on each Evo2 score.
    Returns one row per (row_id, rule) with predicted_label; `primary` marks the score with the higher
    train_pool AUROC per source (chosen without eval labels)."""
    t = pd.read_parquet(scores)
    man = _manifest().set_index("row_id")
    t = t.join(man[["label"]], on="row_id")
    out = []
    for src, g in t.groupby("source"):
        tr, ev = g[g.role == "train_pool"], g[g.role == "eval"]
        ytr = (tr.label == "pathogenic").to_numpy()
        aucs = {k: M._auc(-tr[k].to_numpy(float), ytr, np.ones(len(tr))) for k in ("llr_local", "llr_window")}
        primary = max(aucs, key=aucs.get)
        for k in ("llr_local", "llr_window"):
            x = tr[k].to_numpy(float)
            med = float(np.median(x))
            cands = np.quantile(x, np.linspace(0.01, 0.99, 197))
            bacc = [M._bal_acc((x < c) == ytr, ytr, np.ones(len(x))) for c in cands]
            thr = float(cands[int(np.argmax(bacc))])
            for rule, c in (("median", med), ("tuned", thr)):
                out.append(pd.DataFrame({"row_id": ev.row_id.to_numpy(), "source": src, "score": k,
                                         "rule": rule, "threshold": c, "primary": k == primary,
                                         "train_auroc": aucs[k],
                                         "predicted_label": np.where(ev[k].to_numpy(float) < c, "pathogenic", "benign")}))
    return pd.concat(out, ignore_index=True)


def _rule_frame(rules: pd.DataFrame, rows: pd.DataFrame, score: str, rule: str) -> pd.DataFrame:
    r = rules[(rules.score == score) & (rules.rule == rule)].merge(rows, on="row_id")
    r["correct"] = r.predicted_label == r.gold_label
    return r


def load(trial_files: List[str]) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in trial_files], ignore_index=True)
    man = _manifest().set_index("row_id")
    d = d.drop(columns=[c for c in ("sample_weight",) if c in d.columns]).join(
        man[["sample_weight", "harness_subset"]], on="row_id")
    if not d.harness_subset.fillna(False).astype(bool).all():
        raise SystemExit("trials outside the harness subset: this report is for row_subset: harness jobs")
    d["cond"] = d.dna_condition
    return d


def _ci(p) -> str:
    v, lo, hi = p
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _est(p) -> str:
    v, lo, hi = p
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def report(d: pd.DataFrame, rules: pd.DataFrame, native: pd.DataFrame, n_boot: int) -> Dict[str, list]:
    rows_meta = d.groupby("row_id").agg(gold_label=("gold_label", "first"), text_group_id=("text_group_id", "first"),
                                       sample_weight=("sample_weight", "first"), source=("source", "first")).reset_index()
    arms, contrasts, agreement = [], [], []
    for (model, src), g in d.groupby(["model", "source"]):
        for arm, ga in g.groupby("arm"):
            for cond, gc in ga.groupby("cond"):
                fm = gc["fm_calls"].fillna(0) if "fm_calls" in gc else pd.Series(0, index=gc.index)
                ch = gc["child_calls"].fillna(0) if "child_calls" in gc else pd.Series(0, index=gc.index)
                chd = gc["child_calls_with_dna"].fillna(0) if "child_calls_with_dna" in gc else pd.Series(0, index=gc.index)
                arms.append({"model": model, "source": src, "arm": arm, "condition": cond, "n": len(gc),
                             "valid": round(gc.valid_output.mean(), 3),
                             "mapped": round(float(gc.mapped.fillna(False).astype(bool).mean()), 3),   # strict label
                             "in_protocol": round(1 - gc.fallback_answer.fillna(False).astype(bool).mean(), 3),
                             "tool_rate": round(float((fm > 0).mean()), 3),
                             "subcall_rate": round(float((ch > 0).mean()), 3),           # >= 1 llm_query
                             "subcall_dna_rate": round(float((chd > 0).mean()), 3),      # >= 1 carrying handles
                             "subcalls_per_trial": round(float(ch.mean()), 2),
                             "pathogenic_rate": round(float((gc.predicted_label == "pathogenic").mean()), 3),
                             "balanced_accuracy": _est(M.binary_bootstrap(gc, n=n_boot))})
            wt, rr = ga[ga.cond == "wt"], ga[ga.cond == "revert_ref"]
            if len(wt) and len(rr):
                contrasts.append({"model": model, "source": src, "contrast": f"{arm}: wt - revert_ref",
                                  "delta_balanced_accuracy": _ci(M.binary_bootstrap(wt, db=rr, n=n_boot))})
        for x, y in list(PARENT.items()) + list(CROSS):
            a, b = g[(g.arm == x) & (g.cond == "wt")], g[(g.arm == y) & (g.cond == "wt")]
            if len(a) and len(b):
                contrasts.append({"model": model, "source": src, "contrast": f"{x} - {y} (wt)",
                                  "delta_balanced_accuracy": _ci(M.binary_bootstrap(a, db=b, n=n_boot))})
        for fm_arm in SIGNAL_ARMS:
            a = g[(g.arm == fm_arm) & (g.cond == "wt")]
            if not len(a):
                continue
            src_rows = rows_meta[rows_meta.source == src]
            for (score, rule), _ in rules[rules.source == src].groupby(["score", "rule"]):
                h = _rule_frame(rules[rules.source == src], src_rows, score, rule)
                prim = bool(rules[(rules.source == src) & (rules.score == score)].primary.iloc[0])
                contrasts.append({"model": model, "source": src,
                                  "contrast": f"{fm_arm} (wt) - host {rule} rule on {score}" + (" [primary]" if prim else ""),
                                  "host_balanced_accuracy": round(M.balanced_accuracy(h), 3),
                                  "delta_balanced_accuracy": _ci(M.binary_bootstrap(a, db=h, n=n_boot))})
                called = a[a["fm_calls"].fillna(0) > 0] if "fm_calls" in a else a.iloc[:0]
                if len(called):
                    m = called.merge(h[["row_id", "predicted_label"]].rename(columns={"predicted_label": "rule_label"}),
                                     on="row_id")
                    agreement.append({"model": model, "source": src, "arm": fm_arm, "score": score, "rule": rule,
                                      "n_called": len(called),
                                      "agree": round(float((m.predicted_label == m.rule_label).mean()), 3)})
            nat = native[(native.source == src) & native.row_id.isin(a.row_id)] if len(native) else native
            if len(nat):
                contrasts.append({"model": model, "source": src,
                                  "contrast": f"{fm_arm} (wt) - native vep-dna-te-v2 direct (wt-chr, same rows)",
                                  "host_balanced_accuracy": round(M.balanced_accuracy(nat), 3),
                                  "delta_balanced_accuracy": _ci(M.binary_bootstrap(a, db=nat, n=n_boot))})
    for (src, arm), g in d[d.cond == "wt"].groupby(["source", "arm"]):     # track A: student - base root, same arm
        base = g[g.model == BASE_ROOT]
        for model, gm in g.groupby("model"):
            if model != BASE_ROOT and len(base):
                contrasts.append({"model": model, "source": src, "contrast": f"{arm}: {model} - {BASE_ROOT} (wt)",
                                  "delta_balanced_accuracy": _ci(M.binary_bootstrap(gm, db=base, n=n_boot))})
    return {"arms": arms, "contrasts": contrasts, "agreement": agreement}


def _native() -> pd.DataFrame:
    fs = [f for f in (NATIVE, NATIVE_S1) if Path(f).exists()]
    if not fs:
        return pd.DataFrame()
    n = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    n = n[n.dataset == "native-wt-chr"].drop(columns=["sample_weight"], errors="ignore")
    man = _manifest().set_index("row_id")
    return n.join(man[["sample_weight"]], on="row_id")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--scores", type=Path, default=None, help="default <root>/evo2_vep_te/scores.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    from dnaharness.serving.evo2_score import default_table
    d = load(a.trials)
    rules = host_rules(a.scores or default_table())
    res = report(d, rules, _native(), a.n_boot)
    a.out.mkdir(parents=True, exist_ok=True)
    md = []
    for k, rows in res.items():
        df = pd.DataFrame(rows)
        df.to_csv(a.out / f"{k}.csv", index=False)
        md += [f"## {k}", "", df.to_markdown(index=False) if len(df) else "(none)", ""]
    thr = rules.drop_duplicates(["source", "score", "rule"])[["source", "score", "rule", "threshold", "train_auroc", "primary"]]
    md += ["## host rules (thresholds from train_pool)", "", thr.to_markdown(index=False), ""]
    (a.out / "report.md").write_text("\n".join(md))
    (a.out / "report.json").write_text(json.dumps(res, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
