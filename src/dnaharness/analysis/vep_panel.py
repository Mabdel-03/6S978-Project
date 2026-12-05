"""VEP Stage 6 report: variant panels (task_kind vep_panel; adapters/vep/panel.py).

Each panel trial is exploded into its variants (the family index maps panel ids -> manifest rows): a variant is
predicted pathogenic when its id is in the submitted set; an invalid answer makes every variant wrong. Per-variant
balanced accuracy is then comparable, on the same variants, with:
  host rules   Evo2 threshold rules (analysis.vep_harness.host_rules: label-free median / train_pool-tuned)
  native       the Stage 4 native SFT model answering ONE variant per call (vep-dna-te-v2 direct, wt-chr, both
               seeds), and its vote@10 (the per-variant ceiling a perfect orchestrator of that child could reach)
CIs: cluster bootstrap over panels (paired contrasts on the same variants).

    python -m dnaharness.analysis.vep_panel results/vep_panel_*_trials.parquet --out results/report_vep_panel
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from dnaharness import config
from dnaharness.analysis import metrics as M
from dnaharness.analysis import vep_harness as H

NATIVE_DIRECT = ("results/vep_direct_dna_te_v2_trials.parquet", "results/vep_direct_dna_te_v2_s1_trials.parquet")
NATIVE_VOTE = "results/vep_vote_dna_te_v2_trials.parquet"
HELPER = "bioreason-1.7b-vep-dna-te-v2"        # the depth-1 child of every *_vep_child panel arm
BASE_ROOT = "qwen3-1.7b"                          # track A: SFT students are compared with this root in the same arm


def _index(families: List[str]) -> Dict[str, dict]:
    out = {}
    for fam in families:
        p = config.path("datasets") / fam / "_meta" / "index.jsonl"
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[r["task_name"]] = r
    return out


def explode(d: pd.DataFrame, index: Dict[str, dict]) -> pd.DataFrame:
    """One row per (trial, variant): row_id, gold_label, predicted_label, correct, panel cluster."""
    rows = []
    for t in d.itertuples(index=False):
        m = index[t.task_name]
        pred = None if not t.panel_valid else set((t.panel_predicted or "").split(",")) - {""}
        for vid, v in m["variants"].items():
            p = None if pred is None else ("pathogenic" if vid in pred else "benign")
            rows.append({"arm": t.arm, "model": t.model, "attempt": t.attempt, "task_name": t.task_name,
                         "source": m.get("source", "brca1"), "panel_id": m["panel_id"], "vid": vid,
                         "row_id": v["row_id"], "gold_label": v["label"], "predicted_label": p,
                         "correct": p == v["label"], "text_group_id": m["panel_id"], "consequence": v.get("consequence")})
    return pd.DataFrame(rows)


def _clusters(frame: pd.DataFrame, panel_of: Dict[str, str]) -> pd.DataFrame:
    f = frame.copy()
    f["text_group_id"] = f.row_id.map(panel_of)
    return f[f.text_group_id.notna()]


def _refs(src: str, v: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Per-source references on exactly the panel variants: host Evo2 rules and the native helper."""
    panel_of = dict(zip(v.row_id, v.panel_id))
    meta = v.drop_duplicates("row_id")[["row_id", "gold_label"]]
    refs = {}
    from dnaharness.serving.evo2_score import default_table
    rules = H.host_rules(default_table())
    rules = rules[rules.source == src]
    for (score, rule), _ in rules.groupby(["score", "rule"]):
        refs[f"host {rule} rule on {score}"] = _clusters(H._rule_frame(rules, meta, score, rule), panel_of)
    # Native references (fixed 2026-11-24): every panel variant counts once, so the references are unweighted too
    # (the single-variant trials carry the harness subset's sample_weight, which would over-weight subset rows), and
    # "1 variant / call" is the checkpoint the panel arms actually call (HELPER, seed 0); the seed-1 model is shown
    # separately. The first Stage 6 report pooled both seeds with those weights (0.627 instead of 0.688).
    nd = [pd.read_parquet(f) for f in NATIVE_DIRECT if Path(f).exists()]
    if nd:
        n = pd.concat(nd, ignore_index=True)
        n = n[(n.dataset == "native-wt-chr") & (n.source == src)].drop(columns=["sample_weight"], errors="ignore")
        refs["native helper direct (1 variant / call, seed 0)"] = _clusters(n[n.model == HELPER], panel_of)
        refs["native vep-dna-te-v2-s1 direct (seed 1 model)"] = _clusters(n[n.model == HELPER + "-s1"], panel_of)
    if Path(NATIVE_VOTE).exists():
        n = pd.read_parquet(NATIVE_VOTE).drop(columns=["sample_weight"], errors="ignore")
        refs["native helper vote@10 (seed 0)"] = _clusters(n[(n.source == src) & (n.model == HELPER)], panel_of)
    return {k: r for k, r in refs.items() if len(r)}


def report(d: pd.DataFrame, v: pd.DataFrame, n_boot: int) -> Dict[str, list]:
    arms, contrasts = [], []
    d = d.assign(source=d.task_name.map(dict(zip(v.task_name, v.source))))
    for src, vs in v.groupby("source"):
        refs = _refs(src, vs)
        for (model, arm), g in d[d.source == src].groupby(["model", "arm"]):
            gv = vs[(vs.model == model) & (vs.arm == arm)]
            dur = (pd.to_datetime(g.finished_at) - pd.to_datetime(g.started_at)).dt.total_seconds()
            n_var = g.task_name.map(vs.drop_duplicates("task_name").set_index("task_name").panel_id.map(
                vs.groupby("panel_id").vid.nunique())).fillna(0)
            ch = g.child_calls.fillna(0)
            arms.append({"source": src, "model": model, "arm": arm, "trials": len(g),
                         "valid": round(g.panel_valid.mean(), 3), "exact": round(g.correct.mean(), 3),
                         "mean_f1": round(g.panel_f1.mean(), 3),
                         "variant_balanced_accuracy": H._est(M.binary_bootstrap(gv, n=n_boot)),
                         "pathogenic_call_rate": round(float((gv.predicted_label == "pathogenic").mean()), 3),
                         "fm_calls_per_trial": round(float(g.get("fm_calls", pd.Series(0.0, index=g.index)).fillna(0).mean()), 2),
                         "child_calls_per_trial": round(float(ch.mean()), 2),
                         "child_calls_per_variant": round(float((ch / n_var.where(n_var > 0)).mean()), 2),
                         "trials_with_child_dna": round(float((g.child_calls_with_dna.fillna(0) > 0).mean()), 3),
                         "completion_tokens": int(g.completion_tokens.fillna(0).mean()),
                         "fallback": round(float(g.fallback_answer.fillna(False).astype(bool).mean()), 3),
                         "median_s": int(dur.median()) if len(dur) else None})
            for name, ref in refs.items():
                contrasts.append({"source": src, "model": model, "arm": arm, "vs": name,
                                  "reference_balanced_accuracy": round(M.balanced_accuracy(ref), 3),
                                  "delta_balanced_accuracy": H._ci(M.binary_bootstrap(gv, db=ref, n=n_boot))})
            base = vs[(vs.model == BASE_ROOT) & (vs.arm == arm)]
            if model != BASE_ROOT and len(base):        # recursion study, track A: student - base root, same arm
                contrasts.append({"source": src, "model": model, "arm": arm, "vs": f"{BASE_ROOT} (same arm)",
                                  "reference_balanced_accuracy": round(M.balanced_accuracy(base), 3),
                                  "delta_balanced_accuracy": H._ci(M.binary_bootstrap(gv, db=base, n=n_boot))})
            for other in ("coding_repl", "coding_repl_fm", "rlm_vep_child"):
                base = vs[(vs.model == model) & (vs.arm == other)]
                if arm != other and len(base):
                    contrasts.append({"source": src, "model": model, "arm": arm, "vs": f"{other} (same root)",
                                      "reference_balanced_accuracy": round(M.balanced_accuracy(base), 3),
                                      "delta_balanced_accuracy": H._ci(M.binary_bootstrap(gv, db=base, n=n_boot))})
    by_cons = (v[v.predicted_label.notna()].groupby(["source", "model", "arm", "consequence"])
               .apply(lambda x: round(float((x.predicted_label == "pathogenic").mean()), 3), include_groups=False)
               .rename("pathogenic_call_rate").reset_index().to_dict("records"))
    return {"arms": arms, "contrasts": contrasts, "call_rate_by_consequence": by_cons}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--families", nargs="+", default=["vep-panel-brca1", "vep-panel-indel"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    d = pd.concat([pd.read_parquet(f) for f in a.trials], ignore_index=True)
    d = d[d.task == "vep_panel"]
    index = _index([f for f in a.families if (config.path("datasets") / f / "_meta" / "index.jsonl").exists()])
    d = d[d.task_name.isin(index)]
    v = explode(d, index)
    res = report(d, v, a.n_boot)
    a.out.mkdir(parents=True, exist_ok=True)
    v.to_parquet(a.out / "variants.parquet", index=False)
    md = []
    for k, rows in res.items():
        df = pd.DataFrame(rows)
        df.to_csv(a.out / f"{k}.csv", index=False)
        md += [f"## {k}", "", df.to_markdown(index=False) if len(df) else "(none)", ""]
    (a.out / "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
