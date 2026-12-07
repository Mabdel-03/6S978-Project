"""RegMech report (spec 25.2-25.3; plan E5): every number comes from an earlier stage's record -- nothing here
re-scores, re-fits or re-decides.

Inputs
  results/regmech/<rel>/<label>/{analysis.json, cells.csv}    bm.regmech.analysis (the registered analysis)
  results/regmech/<rel>/gates.json                            bm.regmech.gates (G1-G11)
  $R/bm/regmech/step0/g9.json                                 bm.regmech.baselines (step 0)
  $R/regmech/runs/<run>/{expected_ledger.jsonl, trials.jsonl}  planner / collector (coverage + failure accounting)
  $R/bm/regmech/measure/<build>/attrition.parquet, curated source_audit.json (biological counts)
  optional --controls <analysis.json> (C7 control systems), --freeze <freeze record>, --m2 <freeze_m2.yaml>

Outputs
  results/regmech/<rel>/report/tables/*.csv     every number in the report
  results/regmech/<rel>/report/figures/*.png    this module is the plotting code (matplotlib, Agg)
  docs/regmech/report.md (--out)

    python -m dnaharness.bm.regmech.report --release bm-regmech/eval_v1 --label eval \
        [--controls results/regmech/pilot_v1/controls/analysis.json] [--out docs/regmech/report.md]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[4]
CFG = REPO / "configs" / "regmech"

# Reference categorical palette (fixed slot order = the CVD-validated adjacent order); colour follows the model,
# never its rank. Chrome: primary / secondary ink, hairline grid, baseline.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MODEL_ORDER = ["bioreason-1.7b-te", "bioreason-1.7b", "bioposttrain-1.7b-dna-rl", "bioreason-1.7b-vep-dna-te-v2",
               "qwen3-1.7b", "qwen3-4b", "qwen3-32b", "bioposttrain-1.7b-dna-sft"]
CONTROLS = ["control-b4", "control-dnahash", "control-b10"]
B_LADDER = ["b_missing_no_dna", "b_missing_annotations", "b_missing_wrongdna_native", "b_missing_wrongdna_raw",
            "b_missing_native", "b_missing_raw", "b_missing_permuted_raw", "b_missing_oracle_facts",
            "b_missing_native_min", "b_missing_raw_min", "b_missing_no_dna_min"]


def model_color(m: str) -> str:
    return SLOTS[MODEL_ORDER.index(m) % len(SLOTS)] if m in MODEL_ORDER else INK2


def _ordered(models) -> List[str]:
    ms = list(dict.fromkeys(models))
    return sorted(ms, key=lambda m: (m in CONTROLS, MODEL_ORDER.index(m) if m in MODEL_ORDER else 99,
                                     CONTROLS.index(m) if m in CONTROLS else 0, m))


def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}f}"


def _md_table(df: pd.DataFrame, nd: int = 3) -> str:
    if df is None or df.empty:
        return "_(no rows)_"
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(_f(r[c], nd) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ style

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 1.4,
        "lines.markersize": 6, "text.color": INK, "axes.axisbelow": True})
    return plt


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path.name


# ----------------------------------------------------------------------------------------------- inputs

def _rr() -> Path:
    from dnaharness import config
    return Path(config.path("root"))


def load_inputs(release: str, label: str, controls: Optional[str] = None, freeze: Optional[str] = None,
                m2: Optional[str] = None) -> dict:
    from dnaharness import config
    from . import analysis as A
    from .planner import runs_root
    fam, rel = release.split("/")
    res_dir = REPO / "results" / "regmech" / rel
    an = json.loads((res_dir / label / "analysis.json").read_text())
    cells = pd.read_csv(res_dir / label / "cells.csv") if (res_dir / label / "cells.csv").exists() else None
    gates = json.loads((res_dir / "gates.json").read_text()) if (res_dir / "gates.json").exists() else []
    g9p = _rr() / "bm" / "regmech" / "step0" / "g9.json"
    g9 = json.loads(g9p.read_text()) if g9p.exists() else {}
    man = json.loads((Path(config.path("datasets")) / fam / rel / "release_manifest.json").read_text())
    bid = (man.get("provenance") or {}).get("build_id")
    meas = _rr() / "bm" / "regmech" / "measure" / str(bid)
    attr = pd.read_parquet(meas / "attrition.parquet") if (meas / "attrition.parquet").exists() else None
    audit_p = _rr() / "bm" / "regmech" / "curated" / str(bid) / "source_audit.json"
    audit = json.loads(audit_p.read_text()) if audit_p.exists() else {}
    T, _ = A.load(an["runs"])
    ledger, raw_trials = [], []
    for rid in an["runs"]:
        rd = runs_root() / rid
        ledger += [json.loads(x) for x in (rd / "expected_ledger.jsonl").read_text().splitlines()]
        raw_trials += [json.loads(x) for x in (rd / "trials.jsonl").read_text().splitlines()]
    ctl = json.loads(Path(controls).read_text()) if controls and Path(controls).exists() else None
    fr = json.loads(Path(freeze).read_text()) if freeze and Path(freeze).exists() else None
    m2r = yaml.safe_load(Path(m2).read_text()) if m2 and Path(m2).exists() else None
    return {"release": release, "rel": rel, "label": label, "analysis": an, "cells": cells, "gates": gates, "g9": g9,
            "manifest": man, "attrition": attr, "audit": audit, "T": T, "ledger": pd.DataFrame(ledger),
            "raw_trials": raw_trials, "controls": ctl, "freeze": fr, "m2": m2r,
            "conditions": yaml.safe_load((CFG / "conditions.yaml").read_text())["conditions"],
            "models": yaml.safe_load((CFG / "models.yaml").read_text())["models"],
            "gates_cfg": yaml.safe_load((CFG / "gates.yaml").read_text())}


# ------------------------------------------------------------------------------------------------ tables

def t_conditions(conds: dict, present: List[str]) -> pd.DataFrame:
    rows = []
    for cid in present:
        c = conds.get(cid, {})
        rows.append({"condition": cid, "track": c.get("track"), "representation": c.get("representation"),
                     "profile": c.get("profile"), "visible states": ",".join(c.get("visible_states") or []) or "-",
                     "hidden states": ",".join(c.get("hidden_states") or []) or "-",
                     "intervention": c.get("intervention_category") or "-",
                     "protocol": "minimal" if str(c.get("answer_protocol", "")).endswith("min.v1") else "JSON",
                     "priority": c.get("priority")})
    return pd.DataFrame(rows).sort_values(["track", "condition"]) if rows else pd.DataFrame()


def t_coverage(ledger: pd.DataFrame, raw_trials: List[dict]) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()
    st = pd.DataFrame([{"run_id": t["run_id"], "task_name": t["task_name"], "agent_label": t["agent_label"],
                        "execution_status": t["execution_status"], "retried": bool(t.get("retry_of"))}
                       for t in raw_trials])
    L = ledger.merge(st, left_on=["run_id", "task_name", "label"], right_on=["run_id", "task_name", "agent_label"],
                     how="left")
    L["execution_status"] = L["execution_status"].where(L["execution_status"].notna(),
                                                        pd.Series(np.where(L["expected"], "missing", "unsupported"),
                                                                  index=L.index))
    g = L.groupby(["model", "condition"], dropna=False)
    out = g.apply(lambda d: pd.Series({
        "expected": int(d["expected"].sum()), "unsupported": int((~d["expected"]).sum()),
        "unsupported_reason": ",".join(sorted({str(x) for x in d.loc[~d["expected"], "unsupported_reason"]
                                               .dropna()})) or "-",
        "completed": int((d["execution_status"] == "completed").sum()),
        "infra_failed": int(d["execution_status"].isin(["server_error", "environment_error", "timeout"]).sum()),
        "missing": int(((d["execution_status"] == "missing") & d["expected"]).sum()),
        "retried": int(d["retried"].fillna(False).astype(bool).sum())}), include_groups=False).reset_index()
    out["completed_frac"] = np.where(out["expected"] > 0, out["completed"] / out["expected"].clip(lower=1), np.nan)
    return out


def t_simple(an: dict) -> pd.DataFrame:
    rows = []
    for k, v in an.get("A_atomic_sanity", {}).items():
        m, c = k.split("|")
        r = {"model": m, "condition": c, "n": v["n"], "accuracy": v["accuracy"], "parse_ok": v["parse_ok"],
             "strict_valid": v["strict_valid"]}
        for kk, vv in (v.get("by_variant") or {}).items():
            r[f"variant:{kk}"] = vv
        for kk, vv in (v.get("by_subtask") or {}).items():
            r[f"subtask:{kk}"] = vv
        rows.append(r)
    return pd.DataFrame(rows)


def t_c(an: dict) -> pd.DataFrame:
    rows = []
    for k, v in an.get("C", {}).get("cells", {}).items():
        m, c = k.split("|")
        rows.append({"model": m, "condition": c, "n": v["n"], "accuracy": v["accuracy"],
                     "accuracy_lo": (v.get("accuracy_ci") or {}).get("lo", np.nan) + 0.5
                     if (v.get("accuracy_ci") or {}).get("lo") is not None else np.nan,
                     "accuracy_hi": (v.get("accuracy_ci") or {}).get("hi", np.nan) + 0.5
                     if (v.get("accuracy_ci") or {}).get("hi") is not None else np.nan,
                     "heldout": v.get("accuracy_heldout"), "pair_E0E1": v.get("pair_E0E1"),
                     "pair_E0E2": v.get("pair_E0E2"), "invariance_E3": v.get("invariance_E3"),
                     "invariance_E4": v.get("invariance_E4"), "accept_share": v.get("accept_share"),
                     "collapsed": bool(v.get("collapsed"))})
    return pd.DataFrame(rows)


def t_c_depth(an: dict) -> pd.DataFrame:
    rows = []
    for k, v in an.get("C", {}).get("cells", {}).items():
        m, c = k.split("|")
        for d, acc in (v.get("by_depth") or {}).items():
            rows.append({"model": m, "condition": c, "depth": d, "accuracy": acc,
                         "accept_share": (v.get("accept_share_by_depth") or {}).get(d)})
    return pd.DataFrame(rows)


def t_b_loss(an: dict) -> pd.DataFrame:
    rows = []
    for m, b in an.get("B", {}).items():
        for c, v in b.get("loss", {}).items():
            col = b.get("collapse", {}).get(c, {})
            rows.append({"model": m, "condition": c, "loss": v.get("mean"), "n_components": v.get("n_components"),
                         "additive_copy_rate": col.get("additive_copy_rate"), "modal_share": col.get("modal_share"),
                         "identity_vs_annotations": (col.get("identity") or {}).get("b_missing_annotations"),
                         "identity_vs_no_dna": (col.get("identity") or {}).get("b_missing_no_dna"),
                         "collapsed": bool(col.get("collapsed"))})
    return pd.DataFrame(rows)


def t_b_contrasts(an: dict) -> pd.DataFrame:
    rows = []
    holm = an.get("holm", {})
    for m, b in an.get("B", {}).items():
        for k, v in b.get("contrasts", {}).items():
            if not v.get("n"):
                continue
            h = holm.get(f"{m}|{k}", {})
            rows.append({"model": m, "contrast": k, "diff": v["mean"], "lo": v["lo"], "hi": v["hi"],
                         "n_components": v["n"], "loss_full": v.get("loss_a"), "loss_other": v.get("loss_b"),
                         "p_one_sided": v.get("p_le_0"), "holm_reject": h.get("reject") if h else None})
    return pd.DataFrame(rows)


def t_sensitivity(an: dict) -> pd.DataFrame:
    rows = []
    for name, v in (an.get("sensitivity") or {}).items():
        if not isinstance(v, dict):
            continue
        for k, c in (v.get("contrasts") or {}).items():
            if c is None:
                continue
            rows.append({"variant": name, "contrast": k, "diff": c.get("mean"), "lo": c.get("lo"), "hi": c.get("hi"),
                         "p_full_better": c.get("p_gt_0", 1 - c["p_le_0"] if c.get("p_le_0") is not None else None)})
    return pd.DataFrame(rows)


def t_evidence(T: pd.DataFrame, raw_trials: List[dict]) -> pd.DataFrame:
    """Per model x track: claim volume and the four grades, plus the unsupported-causal-claim rate (hypothesis
    claims not labelled 'hypothesis' or citing evidence that does not exist)."""
    rows = {}
    for t in raw_trials:
        cl = (t.get("component_scores") or {}).get("claims") or {}
        key = (t["model_id"], t["track"])
        r = rows.setdefault(key, {"answers": 0, "with_claims": 0, "claims": 0, "hyp": 0, "hyp_bad": 0,
                                  "cites_hidden": 0, "f": [], "s": [], "rl": [], "e": []})
        if t.get("parse_status") not in ("valid", "partial_components"):
            continue
        r["answers"] += 1
        n = cl.get("n_claims") or 0
        r["claims"] += n
        r["with_claims"] += n > 0
        r["cites_hidden"] += bool(cl.get("cites_hidden_target"))
        for k, lst in (("factual_rate", "f"), ("support_rate", "s"), ("relevance_rate", "rl"), ("epistemic_rate", "e")):
            if cl.get(k) is not None:
                r[lst].append(cl[k])
        hk = (cl.get("by_kind") or {}).get("hypothesis")
        if hk:
            r["hyp"] += hk["n"]
            r["hyp_bad"] += hk["n"] - min(hk["epistemic_ok"], hk["supported"])
    out = []
    for (m, tr), r in rows.items():
        out.append({"model": m, "track": tr, "valid_answers": r["answers"],
                    "answers_with_claims": r["with_claims"], "claims_per_answer": r["claims"] / max(r["answers"], 1),
                    "factual": np.mean(r["f"]) if r["f"] else np.nan, "supported": np.mean(r["s"]) if r["s"] else np.nan,
                    "relevant": np.mean(r["rl"]) if r["rl"] else np.nan,
                    "epistemic_ok": np.mean(r["e"]) if r["e"] else np.nan,
                    "causal_claims": r["hyp"],
                    "unsupported_causal_rate": r["hyp_bad"] / r["hyp"] if r["hyp"] else np.nan,
                    "cites_hidden_target": r["cites_hidden"]})
    return pd.DataFrame(out)


def t_calibration(T: pd.DataFrame) -> pd.DataFrame:
    B = T[T["track"].isin(["B_missing", "B_transport"]) & T["interval_score"].notna()]
    if B.empty:
        return pd.DataFrame()
    return B.groupby(["model", "condition"]).agg(
        n_intervals=("interval_score", "size"), coverage=("interval_covers", lambda s: s.astype(float).mean()),
        interval_score=("interval_score", "mean")).reset_index()


def t_resources(T: pd.DataFrame) -> pd.DataFrame:
    g = T.groupby(["model", "track"])
    return g.agg(trials=("reward", "size"), mean_reward=("reward", "mean"),
                 out_tokens_mean=("output_tokens", "mean"), out_tokens_p95=("output_tokens", lambda s: s.quantile(0.95)),
                 in_tokens_mean=("input_tokens", "mean"), wall_s_mean=("wall_time_sec", "mean"),
                 length_cut=("finish_reason", lambda s: (s == "length").mean()),
                 cut_in_think=("cut_in_think", "mean")).reset_index()


def t_validity(an: dict) -> pd.DataFrame:
    rows = []
    for m, row in an.get("validity", {}).items():
        r = {"model": m}
        for tr, v in row.items():
            r[tr] = v["status"] + (f" ({v['reason']})" if v.get("reason") else "")
        rows.append(r)
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    cols = ["model"] + [c for c in ("B_missing", "C_grounded", "A", "atomic") if c in df] + \
        [c for c in df.columns if c not in ("model", "B_missing", "C_grounded", "A", "atomic")]
    return df.set_index("model").loc[_ordered(df["model"])].reset_index()[cols]


def t_gates(gates: list) -> pd.DataFrame:
    return pd.DataFrame([{"gate": g["gate"], "status": g["status"]} for g in gates])


def t_g9(g9: dict) -> pd.DataFrame:
    if not g9:
        return pd.DataFrame()
    rows = [{"baseline": k, "loss_oof": v, "loss_dev": g9.get("loss_dev", {}).get(k)} for k, v in
            sorted(g9.get("loss_oof", {}).items(), key=lambda kv: (len(kv[0]), kv[0]))]
    return pd.DataFrame(rows)


def t_holm(an: dict) -> pd.DataFrame:
    return pd.DataFrame([{"test": k, **v} for k, v in an.get("holm", {}).items()])


def t_claims(gates: list) -> pd.DataFrame:
    g11 = next((g for g in gates if g["gate"] == "G11"), None)
    rows = []
    for m, d in ((g11 or {}).get("per_model") or {}).items():
        for k, v in d.items():
            rows.append({"model": m, "claim": k, "supported": bool(v)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- figures

def f_coverage(cov: pd.DataFrame, path: Path) -> Optional[str]:
    if cov.empty:
        return None
    plt = _plt()
    from matplotlib.colors import ListedColormap, BoundaryNorm
    models = _ordered(cov["model"].dropna().unique())
    conds = sorted(cov["condition"].unique())
    M = np.full((len(models), len(conds)), np.nan)
    for _, r in cov.iterrows():
        if r["model"] in models and r["expected"] > 0:
            M[models.index(r["model"]), conds.index(r["condition"])] = r["completed_frac"]
    fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(conds) + 2), 0.38 * len(models) + 1.6))
    cmap = ListedColormap(SEQ)
    cmap.set_bad("#f3f3f3")
    norm = BoundaryNorm(np.linspace(0, 1, len(SEQ) + 1), cmap.N)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(conds)), conds, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(models)), models, fontsize=8)
    ax.grid(False)
    for i in range(len(models)):
        for j in range(len(conds)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "n/s", ha="center", va="center", fontsize=5.5, color=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("completed / expected", color=INK2)
    ax.set_title("Coverage: completed trials per supported (model x condition); n/s = declared unsupported", loc="left")
    return _save(fig, path)


def _panel_key(p: str):
    """Hypotheses in registered order (H1, H2, S1, H3), native before raw; other panels keep alphabetical order."""
    order = {"H1": 0, "H2": 1, "S1": 2, "H3": 3}
    parts = str(p).split(":")
    return (order.get(parts[0], 9), 0 if "native" in parts[1:2] else 1, str(p))


def _dot_panels(df: pd.DataFrame, value: str, lo: Optional[str], hi: Optional[str], panel: str, title: str,
                xlabel: str, path: Path, ref: Optional[Dict[str, float]] = None, xlim=None, zero: bool = False,
                delta: Optional[float] = None) -> Optional[str]:
    """Small multiples: one panel per `panel` value, models on y, one colour per model (fixed slot)."""
    if df.empty:
        return None
    plt = _plt()
    panels = sorted(dict.fromkeys(df[panel]), key=_panel_key)
    models = _ordered(df["model"].unique())
    ncol = min(3, len(panels))
    nrow = math.ceil(len(panels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 0.32 * len(models) * nrow + 1.0 * nrow + 0.6),
                             squeeze=False, sharey=True)
    for ax, p in zip(axes.flat, panels):
        d = df[df[panel] == p]
        for i, m in enumerate(models):
            r = d[d["model"] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            col = model_color(m)
            if lo and hi and pd.notna(r.get(lo)) and pd.notna(r.get(hi)):
                ax.plot([r[lo], r[hi]], [i, i], color=col, lw=1.4, solid_capstyle="round")
            ax.plot([r[value]], [i], "o", color=col, ms=6, mec="white", mew=1.0)
        if zero:
            ax.axvline(0, color=AXIS, lw=1.0)
        if delta is not None:
            ax.axvline(delta, color=INK2, lw=0.8, ls=(0, (3, 3)))
        if ref and p in ref and ref[p] is not None:
            ax.axvline(ref[p], color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(p, loc="left", fontsize=9)
        ax.set_yticks(range(len(models)), models, fontsize=7.5)
        ax.set_xlabel(xlabel)
        if xlim:
            ax.set_xlim(*xlim)
    if not axes.flat[0].yaxis_inverted():
        axes.flat[0].invert_yaxis()                  # shared y: once for all panels
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def f_c_depth(cd: pd.DataFrame, path: Path) -> Optional[str]:
    if cd.empty:
        return None
    plt = _plt()
    conds = [c for c in ("c_symbolic", "c_raw", "c_native", "c_raw_min", "c_native_min") if c in set(cd["condition"])]
    if not conds:
        return None
    fig, axes = plt.subplots(1, len(conds), figsize=(3.0 * len(conds), 2.9), squeeze=False, sharey=True)
    for ax, c in zip(axes.flat, conds):
        d = cd[cd["condition"] == c].copy()
        d["depth_i"] = pd.to_numeric(d["depth"], errors="coerce")
        for m in _ordered(d["model"].unique()):
            r = d[d["model"] == m].sort_values("depth_i")
            ax.plot(r["depth_i"], r["accuracy"], "-o", color=model_color(m), ms=5, mec="white", mew=0.8, label=m)
        ax.axhline(0.5, color=AXIS, lw=1.0)
        ax.set_title(c, loc="left", fontsize=9)
        ax.set_xlabel("rule depth")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.7, 4.3)
        ax.set_ylim(-0.03, 1.03)
    axes.flat[0].set_ylabel("exact accuracy (chance 0.5)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, len(l)), bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("C_grounded: accuracy by rule depth", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def f_b_ladder(bl: pd.DataFrame, g9: dict, path: Path) -> Optional[str]:
    if bl.empty:
        return None
    d = bl[bl["condition"].isin(B_LADDER)].copy()
    d["panel"] = d["model"]
    d["condition_order"] = d["condition"].map({c: i for i, c in enumerate(B_LADDER)})
    plt = _plt()
    models = _ordered(d["model"].unique())
    ncol = min(3, len(models))
    nrow = math.ceil(len(models) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.9 * nrow), squeeze=False)
    refs = {k: g9.get("loss_dev", {}).get(k) for k in ("B0", "B1", "B4", "B10")} if g9 else {}
    for ax, m in zip(axes.flat, models):
        r = d[d["model"] == m].sort_values("condition_order")
        ax.barh(range(len(r)), r["loss"], color=model_color(m), height=0.62)
        ax.set_yticks(range(len(r)), [c.replace("b_missing_", "") for c in r["condition"]], fontsize=7.5)
        ax.invert_yaxis()
        for k, v in refs.items():
            if v is not None:
                ax.axvline(v, color=INK2, lw=0.8, ls=(0, (3, 3)))
                ax.text(v, -0.7, k, fontsize=6.5, color=INK2, ha="center")
        ax.set_title(m, loc="left", fontsize=9)
        ax.set_xlabel("bounded loss (component-weighted)")
        ax.set_xlim(0, max(0.05, float(np.nanmax(d["loss"])) * 1.15))
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    fig.suptitle("B_missing: loss by information condition (dashed: step-0 baselines on dev)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def f_b_scatter(T: pd.DataFrame, path: Path) -> Optional[str]:
    B = T[(T["track"] == "B_missing") & T["condition"].isin(["b_missing_native", "b_missing_raw"]) &
          T["y11_hat"].notna()]
    if B.empty:
        return None
    plt = _plt()
    keys = [(m, c) for m in _ordered(B["model"].unique()) for c in ("b_missing_native", "b_missing_raw")
            if ((B["model"] == m) & (B["condition"] == c)).any()]
    ncol = min(4, len(keys))
    nrow = math.ceil(len(keys) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.8 * ncol, 2.8 * nrow), squeeze=False)
    lo = float(np.nanquantile(B["y11_measured"].astype(float), 0.005)) - 0.5
    hi = float(np.nanquantile(B["y11_measured"].astype(float), 0.995)) + 0.5
    for ax, (m, c) in zip(axes.flat, keys):
        r = B[(B["model"] == m) & (B["condition"] == c)]
        x, y = r["y11_measured"].astype(float), r["y11_hat"].astype(float).clip(lo, hi)
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.0)
        ax.scatter(x, y, s=7, color=model_color(m), alpha=0.35, linewidths=0)
        rho = pd.Series(x).corr(pd.Series(y), method="spearman") if len(r) > 2 else np.nan
        ax.set_title(f"{m}\n{c.replace('b_missing_', '')}  (Spearman {_f(rho, 2)}, n={len(r)})", loc="left",
                     fontsize=7.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("measured y11 (log2)")
        ax.set_ylabel("submitted y11")
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.suptitle("B_missing: submitted vs measured double-scramble activity (full condition)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def f_selective_risk(T: pd.DataFrame, path: Path) -> Optional[str]:
    B = T[(T["track"] == "B_missing") & T["interval_width"].notna()]
    if B.empty:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m in _ordered(B["model"].unique()):
        r = B[B["model"] == m].copy()
        r = r.sort_values("interval_width", kind="stable")          # narrowest interval = most confident
        loss = 1.0 - r["reward"].to_numpy()
        cov = np.arange(1, len(r) + 1) / len(r)
        ax.plot(cov, np.cumsum(loss) / np.arange(1, len(r) + 1), color=model_color(m), label=m)
    ax.set_xlabel("coverage (answers kept, most confident first)")
    ax.set_ylabel("mean bounded loss")
    ax.legend()
    ax.set_title("Selective risk (B_missing, ranked by submitted interval width)", loc="left")
    return _save(fig, path)


def f_resources(res: pd.DataFrame, path: Path) -> Optional[str]:
    if res.empty:
        return None
    plt = _plt()
    tracks = [t for t in ("B_missing", "C_grounded", "A_premise", "atomic") if t in set(res["track"])]
    fig, axes = plt.subplots(1, len(tracks), figsize=(3.2 * len(tracks), 3.0), squeeze=False)
    for ax, tr in zip(axes.flat, tracks):
        d = res[res["track"] == tr]
        for _, r in d.iterrows():
            if r["model"] in CONTROLS:
                continue
            ax.plot([r["out_tokens_mean"]], [r["mean_reward"]], "o", color=model_color(r["model"]), ms=7,
                    mec="white", mew=1.0)
            ax.annotate(r["model"], (r["out_tokens_mean"], r["mean_reward"]), fontsize=6.5, color=INK2,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_title(tr, loc="left", fontsize=9)
        ax.set_xlabel("mean output tokens / trial")
        ax.set_ylabel("mean reward")
    fig.suptitle("Performance vs generated tokens", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def f_g9(g9: dict, path: Path) -> Optional[str]:
    if not g9 or not g9.get("loss_oof"):
        return None
    plt = _plt()
    names = sorted(g9["loss_oof"], key=lambda k: (len(k), k))
    vals = [g9["loss_oof"][k] for k in names]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    cols = [SLOTS[0] if k in ("B10",) else (SLOTS[1] if k == g9.get("best_nodna") else AXIS) for k in names]
    ax.bar(range(len(names)), vals, color=cols, width=0.62)
    lo = g9.get("L_oracle", {}).get("oof")
    if lo is not None:
        ax.axhline(lo, color=INK2, lw=0.9, ls=(0, (3, 3)))
        ax.text(len(names) - 0.5, lo, "oracle (noise floor)", fontsize=7, color=INK2, ha="right", va="bottom")
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylabel("OOF bounded loss (train+dev)")
    io = (g9.get("isv") or {}).get("oof") or {}
    ax.set_title(f"Step 0 (G9 {g9.get('status')}): ISV {_f(io.get('estimate'), 4)} "
                 f"[{_f(io.get('lo95'), 4)}, {_f(io.get('hi95'), 4)}]", loc="left", fontsize=9)
    ymin = min(vals + ([lo] if lo is not None else [])) * 0.9
    ax.set_ylim(ymin, max(vals) * 1.03)
    return _save(fig, path)


def f_collapse(bl: pd.DataFrame, thr: dict, path: Path) -> Optional[str]:
    if bl.empty:
        return None
    d = bl[bl["condition"].isin(["b_missing_native", "b_missing_raw"])].copy()
    if d.empty:
        return None
    d["identity"] = d[["identity_vs_annotations", "identity_vs_no_dna"]].max(axis=1)
    long = []
    for metric, t in (("additive_copy_rate", thr["additive_copy_rate_max"]), ("modal_share", thr["modal_share_max"]),
                      ("identity", thr["cross_condition_identity_max"])):
        for _, r in d.iterrows():
            long.append({"panel": metric, "model": f"{r['model']} ({r['condition'].replace('b_missing_', '')})",
                         "value": r[metric], "thr": t})
    L = pd.DataFrame(long).dropna(subset=["value"])
    if L.empty:
        return None
    plt = _plt()
    panels = list(dict.fromkeys(L["panel"]))
    labels = list(dict.fromkeys(L["model"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.3 * len(labels) + 1.4), squeeze=False,
                             sharey=True)
    for ax, p in zip(axes.flat, panels):
        x = L[L["panel"] == p]
        for i, lab in enumerate(labels):
            r = x[x["model"] == lab]
            if len(r):
                m = lab.split(" (")[0]
                ax.plot([r["value"].iloc[0]], [i], "o", color=model_color(m), ms=6, mec="white", mew=1.0)
        ax.axvline(x["thr"].iloc[0], color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(0, 1)
        ax.set_title(p, loc="left", fontsize=9)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    axes.flat[0].invert_yaxis()
    fig.suptitle("Collapse preconditions (dashed: registered threshold; at/above = collapsed)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------------------------------------------------ report

def build(release: str, label: str, out: Optional[str] = None, controls: Optional[str] = None,
          freeze: Optional[str] = None, m2: Optional[str] = None, out_dir: Optional[Path] = None) -> dict:
    I = load_inputs(release, label, controls, freeze, m2)
    an, T, rel = I["analysis"], I["T"], I["rel"]
    od = Path(out_dir) if out_dir else REPO / "results" / "regmech" / rel / "report"
    tdir, fdir = od / "tables", od / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    present = sorted(T["condition"].unique())
    tabs = {"conditions": t_conditions(I["conditions"], present), "coverage": t_coverage(I["ledger"], I["raw_trials"]),
            "simple_tracks": t_simple(an), "c_cells": t_c(an), "c_depth": t_c_depth(an), "b_loss": t_b_loss(an),
            "b_contrasts": t_b_contrasts(an), "sensitivity": t_sensitivity(an),
            "evidence": t_evidence(T, I["raw_trials"]), "calibration": t_calibration(T),
            "resources": t_resources(T), "validity": t_validity(an), "gates": t_gates(I["gates"]),
            "g9_baselines": t_g9(I["g9"]), "holm": t_holm(an), "claims": t_claims(I["gates"])}
    if I["attrition"] is not None:
        tabs["attrition"] = I["attrition"]
    if I["controls"]:
        tabs["controls_contrasts"] = t_b_contrasts(I["controls"])
        tabs["controls_loss"] = t_b_loss(I["controls"])
    for k, df in tabs.items():
        if df is not None and not df.empty:
            df.to_csv(tdir / f"{k}.csv", index=False)
    figs = {}
    thr = I["gates_cfg"]["collapse"]
    figs["coverage"] = f_coverage(tabs["coverage"], fdir / "fig_coverage.png")
    st = tabs["simple_tracks"]
    if not st.empty:
        g10 = I["gates_cfg"]["G10"]
        figs["simple"] = _dot_panels(st, "accuracy", None, None, "condition", "Sanity, atomic and A tracks: exact "
                                     "accuracy", "accuracy", fdir / "fig_A_atomic.png", xlim=(0, 1.02),
                                     ref={"a_observed_1ctx": g10["A_strict"]["point"],
                                          "a_observed_2ctx": g10["A_strict"]["point"]})
    figs["c_depth"] = f_c_depth(tabs["c_depth"], fdir / "fig_C_depth.png")
    bc = tabs["b_contrasts"]
    if not bc.empty:
        bc2 = bc.copy()
        bc2["panel"] = bc2["contrast"].str.replace(r":B\d+$", "", regex=True).where(~bc2["contrast"].str.startswith(
            "H3"), bc2["contrast"])
        keep = bc2[bc2["contrast"].str.match(r"^(H1|H2|S1)") | bc2["contrast"].str.endswith(":B4")]
        figs["b_effects"] = _dot_panels(keep, "diff", "lo", "hi", "contrast", "B_missing paired effects (component "
                                        "bootstrap 95% CI; > 0 = full condition has the lower loss)",
                                        "loss(other) - loss(full)", fdir / "fig_B_effects.png", zero=True,
                                        delta=an.get("delta_loss"))
    figs["b_ladder"] = f_b_ladder(tabs["b_loss"], I["g9"], fdir / "fig_B_ladder.png")
    figs["b_scatter"] = f_b_scatter(T, fdir / "fig_B_scatter.png")
    figs["selective_risk"] = f_selective_risk(T, fdir / "fig_selective_risk.png")
    figs["resources"] = f_resources(tabs["resources"], fdir / "fig_resources.png")
    figs["g9"] = f_g9(I["g9"], fdir / "fig_G9.png")
    figs["collapse"] = f_collapse(tabs["b_loss"], thr, fdir / "fig_collapse.png")
    if I["controls"] and "controls_contrasts" in tabs and not tabs["controls_contrasts"].empty:
        cc = tabs["controls_contrasts"]
        cc = cc[cc["contrast"].str.match(r"^(H1|H2|S1):raw")]
        figs["controls"] = _dot_panels(cc, "diff", "lo", "hi", "contrast", "C7 control systems through the same "
                                       "pipeline (> 0 = full has the lower loss)", "loss(other) - loss(full)",
                                       fdir / "fig_controls.png", zero=True, delta=I["controls"].get("delta_loss"))
    md = render_md(I, tabs, figs, od)
    outp = Path(out) if out else REPO / "docs" / "regmech" / ("report.md" if I["manifest"].get("purpose") == "eval"
                                                               else f"report_{rel}_{label}.md")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(md)
    return {"report": str(outp), "tables": sorted(p.name for p in tdir.glob("*.csv")),
            "figures": {k: v for k, v in figs.items() if v}}


def _scorer(sc) -> str:
    if isinstance(sc, dict):
        return f"{sc.get('id')} v{sc.get('version')} sha256 {str(sc.get('sha256', ''))[:12]}"
    return str(sc)


def _rel(p: Path, base: Path) -> str:
    return os.path.relpath(p, base)


def render_md(I: dict, tabs: dict, figs: dict, od: Path) -> str:
    an, man, g9, rel = I["analysis"], I["manifest"], I["g9"], I["rel"]
    out_base = REPO / "docs" / "regmech"
    fig = lambda k, alt: (f"![{alt}]({_rel(od / 'figures' / figs[k], out_base)})" if figs.get(k) else
                          f"_({alt}: no data in these runs)_")
    gates = {g["gate"]: g for g in I["gates"]}
    gstat = lambda g: gates.get(g, {}).get("status", "not_evaluated")
    prov = man.get("provenance") or {}
    T = I["T"]
    nB = T[T["track"] == "B_missing"]
    L = [f"# RegMech v0.1.0 -- evaluation report: `{I['release']}` ({I['label']})", "",
         f"Release `{I['release']}` (purpose **{man.get('purpose')}**, merkle `{man.get('merkle_sha256', '')[:16]}`, "
         f"{man.get('n_tasks')} tasks, prompts `{man.get('prompt_version')}`, scorer `{_scorer(man.get('scorer'))}`); "
         f"{'frozen ' + str((man.get('frozen') or {}).get('at')) if man.get('frozen') else 'not frozen'}. "
         f"Runs: {', '.join('`' + r + '`' for r in an['runs'])}; {an['n_trials']} scored trials. "
         f"Bounded-loss constant c = {an['c']}; practical effect delta = 0.05 log2 = {_f(an['delta_loss'], 4)} loss. "
         f"G9 step-0 signal gate: **`{an.get('g9_status') or 'not evaluated'}`**.", "",
         "Tables behind every number: "
         f"`{_rel(od / 'tables', REPO)}/`; figures: `{_rel(od / 'figures', REPO)}/` (plotting code: "
         "`src/dnaharness/bm/regmech/report.py`).", "",
         "## 0. Validity matrix and permitted conclusions", "",
         "A cell says whether the track **tests** the capability for that model at all, before any score is read "
         "(`DOES_NOT_TEST` reasons: interface_invalid, collapsed, noise_dominated, no_signal; `exploratory` = G9 did "
         "not validate the B signal).", "", _md_table(tabs["validity"]), ""]
    cl = tabs["claims"]
    if not cl.empty:
        sup = cl[cl["supported"]]
        L += ["Gate-derived claims (G11; Holm across model x hypothesis):", ""]
        if sup.empty:
            L.append("- No model earns a G11 claim in these runs.")
        for _, r in sup.iterrows():
            L.append(f"- **{r['model']}**: `{r['claim']}`")
        L.append("")
    L += ["## 1. What was evaluated", "",
          "* **Source.** Kim et al. 2021 keratinocyte MPRA (GEO GSE158477): designed 2-motif (pair) and 3-motif "
          "families in which each targeted motif window is replaced by a scramble; states 00 (WT), 10 (motif A "
          "scrambled), 01 (motif B scrambled), 11 (both); barcoded reporters measured at days 0, 3 and 6 of "
          "differentiation in primary keratinocytes, 4 replicates.",
          "* **Estimator.** `benchmark_log_ratio_v1`: per construct-day log2((RNA + 0.5)/K) - log2((DNA + 0.5)/K) "
          "averaged over replicates; interaction epsilon = y11 - y10 - y01 + y00. Uncertainty: replicate-conditional "
          "moderated SE (primary) with barcode bootstrap and unconditional (shared-DNA) sensitivities.",
          f"* **State mapping.** Verified per family from the per-motif mutation columns (R1-R4): G1 `{gstat('G1')}`. "
          f"Strict nucleotide-factorial families: 0/1517 (G3 `{gstat('G3')}`) -- the double scramble re-shuffles the "
          "union of both windows, so every B claim is conditional on the realised scrambles shown.",
          "* **Independent groups.** Families are grouped into components (same region, overlapping hg19 intervals, "
          "exact / reverse-complement / near-homologous sequence); splits are by component "
          f"(G5 `{gstat('G5')}`); all B statistics resample components, all C statistics resample matched sets.",
          f"* **This release.** {man.get('n_tasks')} tasks over {len(present_conditions(T))} conditions; "
          f"B_missing: {nB['family_id'].nunique()} families / {nB['component_id'].nunique()} components "
          f"({prov.get('b_split', '?')} split).", "",
          "### Conditions", "", _md_table(tabs["conditions"]), "",
          "### Models and interfaces", "", _md_table(models_table(I)), "",
          "## 2. What was withheld", "",
          "| track | shown to the model | withheld (scored) | never shown |", "|---|---|---|---|",
          "| protocol_sanity / atomic | the item; the DNA (as text or native handle) for atomic | the answer | - |",
          "| A_observed / A_premise | measured activities of the shown constructs, design annotations, the premise | "
          "the composed value or the premise-updated value | DNA (except the distractor arm) |",
          "| B_missing | y00, y10, y01 for one day (+ DNA per condition, see table above), the assay scale card "
          "(train-only quantiles) | y11 (and epsilon) of that day | other days of the family, source IDs, coordinates, "
          "grammar/TRAJ labels |",
          "| B_panel | DNA of all four states + context | all four activities | measurements of the family |",
          "| B_transport | the source day's quartet + the target day's singles | the target-day y11 | - |",
          "| C_grounded | the synthetic DNA (raw / native / as facts), the rule graph, context | the rule output | the "
          "planted atoms' truth values |", "",
          "## 3. Data validity", "",
          f"Gates: G1 `{gstat('G1')}`, G2 `{gstat('G2')}`, G3 `{gstat('G3')}`, G4 (leakage scan + allowlist) "
          f"`{gstat('G4')}`, G5 `{gstat('G5')}`, G8 (controlled corpus) `{gstat('G8')}`.", ""]
    if "attrition" in tabs:
        L += ["Biological attrition (families / components / endpoints -- not task counts):", "",
              _md_table(tabs["attrition"]), ""]
    if g9:
        io, idv = (g9.get("isv") or {}).get("oof") or {}, (g9.get("isv") or {}).get("dev") or {}
        L += ["### Step-0 signal gate (G9)", "",
              f"Status **`{g9.get('status')}`** -- {g9.get('consequence')}. Best baseline without DNA: "
              f"{g9.get('best_nodna')}; strong baseline with DNA: B10 (non-negative stack of B4-B9).",
              f"Reliability(epsilon) = {_f((g9.get('noise') or {}).get('reliability_eps'))}; oracle (noise-floor) "
              f"loss {_f((g9.get('L_oracle') or {}).get('oof'), 4)}; premium ceiling "
              f"{_f(g9.get('premium_ceiling_B'), 4)} (delta {_f(g9.get('delta_loss'), 4)}); incremental sequence "
              f"value ISV(OOF) {_f(io.get('estimate'), 4)} [{_f(io.get('lo95'), 4)}, {_f(io.get('hi95'), 4)}], "
              f"ISV(dev) {_f(idv.get('estimate'), 4)} [{_f(idv.get('lo95'), 4)}, {_f(idv.get('hi95'), 4)}].", "",
              fig("g9", "step-0 baselines"), "", _md_table(tabs["g9_baselines"], 4), ""]
    cov = tabs["coverage"]
    L += ["## 4. Engineering validity", "",
          f"G6 (interface, cache identity) `{gstat('G6')}`; G7 (every release oracle reproduces its gold on the host; "
          f"scorer SHA pinned) `{gstat('G7')}`. Real-Harbor smoke, host-vs-sandbox score identity and the "
          "Harbor-vs-batch agreement (render SHA, prompt fingerprint, seed, decoding) are recorded in the run "
          "directories; serving checks (seed echo, DNA slot count, decoding policy) are verified on every trial.", ""]
    if not cov.empty:
        tot = cov[["expected", "completed", "infra_failed", "missing", "retried", "unsupported"]].sum()
        L += [f"Ledger accounting: {int(tot['expected'])} expected trials, {int(tot['completed'])} completed, "
              f"{int(tot['infra_failed'])} infrastructure failures, {int(tot['missing'])} missing, "
              f"{int(tot['retried'])} infra retries (linked), {int(tot['unsupported'])} declared-unsupported cells "
              "(each with its reason).", "", fig("coverage", "coverage matrix"), ""]
    L += ["## 5. Goal A -- composing accessible evidence", "",
          "Sanity, atomic (reading the sequence), A_observed (compose shown measurements), A_premise (update / "
          "invariance / relabel) and the controlled C track (read synthetic DNA atoms, then apply a rule graph).", "",
          fig("simple", "A and atomic accuracy"), "", _md_table(tabs["simple_tracks"]), "",
          "### C_grounded (matched sets E0-E4)", "",
          "E0E1 = joint success on the DNA-necessity pair (a 1-2 bp edit flips an essential atom and the answer); "
          "E0E2 = joint success on the graph-necessity pair (same DNA, context/graph flip); E3/E4 = unchanged answer "
          "under a screened-off / irrelevant edit. Constant, graph-only and DNA-only answerers score 0 on the joint "
          "pairs (chance for a coin = 0.25).", "", fig("c_depth", "C accuracy by depth"), "",
          _md_table(tabs["c_cells"]), ""]
    gaps = an.get("C", {}).get("extraction_gap") or {}
    if gaps:
        L += ["Extraction gap (symbolic minus DNA accuracy, paired by episode, sets as clusters): " +
              "; ".join(f"{k} {_f(v['mean'])} [{_f(v['lo'])}, {_f(v['hi'])}]" for k, v in sorted(gaps.items())), ""]
    L += ["## 6. Goal B -- using the DNA to predict a withheld measurement", "",
          "Each B_missing query shows y00, y10, y01 for one family-day and asks for y11 (the double-scramble "
          "activity). Loss = min(|y11_hat - y11| / c, 1); conditions differ only in the information shown. H1 = full "
          "vs annotations only, H2 = full vs the matched wrong DNA (same label, same spacing bin / GC tertile, other "
          "component), S1 = full vs no DNA, H3 = full vs the step-0 baselines on the same items (B4 = strongest "
          "model without DNA, B10 = with DNA).", "", fig("b_ladder", "B loss ladder"), "",
          _md_table(tabs["b_loss"]), "", fig("b_effects", "B paired effects"), "", _md_table(tabs["b_contrasts"], 4),
          "", fig("collapse", "collapse preconditions"), "", fig("b_scatter", "submitted vs measured y11"), ""]
    if I["cells"] is not None:
        sec = I["cells"][I["cells"]["condition"].str.startswith(("b_panel", "b_transport"))]
        if len(sec):
            L += ["B_panel / B_transport (secondary; mean reward = 1 - mean bounded loss):", "",
                  _md_table(sec[["model", "condition", "n", "parse_ok", "mean_reward", "finish_length"]]), ""]
    L += ["### Evidence claims", "",
          "Typed claims are verified deterministically (substring, edit, motif score, measurement, linear "
          "combination, rule application) and graded for factual correctness, support (cites shown evidence only), "
          "relevance and epistemic status; a causal/mechanistic claim must be labelled a hypothesis.", "",
          _md_table(tabs["evidence"]), ""]
    if not tabs["calibration"].empty:
        L += ["### Calibration", "", _md_table(tabs["calibration"]), "", fig("selective_risk", "selective risk"), ""]
    else:
        L += ["### Calibration", "", "_No model submitted intervals; calibration is not evaluable in these runs._", ""]
    L += ["## 7. Model comparison", "", _md_table(tabs["resources"]), "", fig("resources", "performance vs tokens"),
          "", "## 8. Statistical support", "",
          "B: attempts -> query -> family -> component, components weighted equally; C: attempts -> episode -> "
          f"matched set. Paired percentile bootstrap, 10,000 resamples, seed 1729. Holm across model x hypothesis "
          f"(one-sided, alpha 0.05).", "", _md_table(tabs["holm"], 4), "",
          "Registered sensitivity analyses (bounded-loss constant c/2 and 2c, high-precision subset, replicates "
          "b1-b3 only, gold redrawn 1,000 times from the per-family measurement covariance):", "",
          _md_table(tabs["sensitivity"], 4), ""]
    if I["controls"]:
        L += ["## 9. Control systems (C7)", "",
              "Deterministic answerers through the same planner, ledger, collector, scorer and analysis: control-b4 "
              "(no-DNA baseline copied into every condition: H1/H2 must be exactly 0), control-dnahash (reacts to "
              "the DNA but carries no information: must fail H1/H2), control-b10 (DNA baseline on the DNA shown: "
              "must pass when G9 passes).", "", fig("controls", "control systems"), "",
              _md_table(tabs.get("controls_contrasts", pd.DataFrame()), 4), ""]
    L += ["## 10. Permitted conclusions and open hypotheses", ""]
    L += conclusions(I, tabs)
    L += ["", "## Appendix: reproduction", "",
          "```", f"python -m dnaharness.bm.regmech.analysis " + " ".join(f"--run {r}" for r in an["runs"]) +
          f" --label {I['label']}", f"python -m dnaharness.bm.regmech.gates --release {I['release']} --analysis "
          f"results/regmech/{rel}/{I['label']}/analysis.json",
          f"python -m dnaharness.bm.regmech.report --release {I['release']} --label {I['label']}", "```", ""]
    if I["freeze"]:
        fr = I["freeze"]
        L += [f"Freeze record: frozen {fr.get('frozen_at')}; analysis plan sha256 `{fr.get('analysis_plan_sha256')}`; "
              f"gates sha256 `{fr.get('gates_sha256')}`; freeze list `{fr.get('freeze_list')}` sha256 "
              f"`{fr.get('freeze_list_sha256')}`.", ""]
    return "\n".join(L) + "\n"


def present_conditions(T: pd.DataFrame) -> List[str]:
    return sorted(T["condition"].unique())


def models_table(I: dict) -> pd.DataFrame:
    g6 = I["analysis"].get("G6", {})
    rows = []
    for m in _ordered(set(I["T"]["model"].unique())):
        c = I["models"].get(m, {})
        iface = g6.get(m, {})
        rows.append({"model": m, "role": c.get("role", "-"), "execution": c.get("execution", "-"),
                     "native DNA": "yes" if c.get("native_dna") else "no",
                     "Evo2 cache": c.get("evo2_cache", "-") if c.get("native_dna") else "-",
                     "strict JSON parse (sanity)": iface.get("strict_json_parse"),
                     "minimal parse (sanity)": iface.get("minimal_parse")})
    return pd.DataFrame(rows)


def conclusions(I: dict, tabs: dict) -> List[str]:
    an = I["analysis"]
    out = []
    g9s = an.get("g9_status") or "not_evaluated"
    out.append(f"* **Signal.** G9 `{g9s}`: " + (
        "B_missing is the primary confirmatory endpoint." if g9s.startswith("pass") else
        "B_missing is exploratory; a model can still show input use through H1+H2, flagged as such, and the "
        "grounded-reasoning claim rests on the controlled C track." if g9s.startswith("inconclusive") else
        "B_missing does not test DNA use on this source; the grounded-reasoning claim rests on C."
        if g9s.startswith("fail") else "the step-0 gate has not been evaluated."))
    out.append("* **Source limitation.** No family is a strict nucleotide factorial (0/1517): epsilon is the "
               "interaction of the realised scrambles, not of clean motif deletions; any B finding is conditional on "
               "the shown sequences.")
    cl = tabs["claims"]
    for m in _ordered(cl["model"].unique()) if not cl.empty else []:
        d = cl[cl["model"] == m].set_index("claim")["supported"].to_dict()
        val = I["analysis"]["validity"].get(m, {})
        b = val.get("B_missing", {})
        parts = []
        if b.get("status") == "DOES_NOT_TEST":
            parts.append(f"B_missing does not test this model ({b.get('reason')}) -- no input-use conclusion either "
                         "way")
        else:
            parts.append("incremental sequence value " + ("**supported**" if d.get(
                "incremental_sequence_value_supported") else "not shown") +
                         (" (flagged: G9 did not pass)" if d.get("isv_flag_g9_not_pass") else ""))
            parts.append("empirical prediction (beats additive and constant) " + (
                "**supported**" if d.get("empirical_prediction_supported") else "not shown"))
        for k, v in d.items():
            if k.startswith("grounded_compositional_behavior_supported"):
                parts.append(f"grounded composition on {k.split(':')[1]} " + ("**supported**" if v else "not shown"))
        out.append(f"* **{m}**: " + "; ".join(parts) + ".")
    out.append("* **Not claimed in v1** (recorded decisions): author-pipeline reproduction (DESeq2 rlog), temporal "
               "holdout, tool-use arms, triple-motif panels, and class (synergy / antagonism) claims -- the release "
               "is continuous-only.")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--controls", default=None, help="analysis.json of the C7 control run")
    ap.add_argument("--freeze", default=None, help="freeze record JSON")
    ap.add_argument("--m2", default=None, help="configs/regmech/freeze_m2.yaml")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.release, a.label, a.out, a.controls, a.freeze, a.m2), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
