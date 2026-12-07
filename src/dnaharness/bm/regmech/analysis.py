"""RegMech analysis (spec 19; plan E4): collected trials -> cell summaries, B contrasts (H1-H3), C metrics (H4),
collapse preconditions, G6 / G10 inputs, power (n_req), attempt variance, and the track x model validity matrix.

Aggregation (registered): B -- attempts -> query (family|day) -> family -> component, components weighted equally;
C -- attempts -> episode -> matched set (sets weighted equally). Paired bootstrap over components (B) or sets (C):
N_BOOT resamples, seed BOOT_SEED. An answer that is missing, invalid or not produced scores reward 0 (B loss 1, C
incorrect), as the scorer does; execution failures are counted separately so they can be retried, never dropped.

    python -m dnaharness.bm.regmech.analysis --run <run_id> [--run <run_id> ...] [--label pilot]
        -> results/regmech/<release>/<label>/{cells.csv, analysis.json, summary.md}
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
N_BOOT = 10_000
BOOT_SEED = 1729
DELTA_LOG2 = 0.05
Z_ALPHA, Z_POWER = 1.96, 0.84          # two-sided 0.05, power 0.80 (n_req)

FULL = {"native": "b_missing_native", "raw": "b_missing_raw"}
WRONG = {"native": "b_missing_wrongdna_native", "raw": "b_missing_wrongdna_raw"}
ANNOT, NODNA = "b_missing_annotations", "b_missing_no_dna"
C_DNA = ("c_raw", "c_native")
OK_PARSE = ("valid", "partial_components")


# ---------------------------------------------------------------------------------------------------- load

def _gates() -> dict:
    import yaml
    return yaml.safe_load((REPO / "configs" / "regmech" / "gates.yaml").read_text())


def _primary_point(rec: dict, target: str) -> Optional[float]:
    for p in rec.get("prediction_records") or []:
        if p.get("target_id") == target and p.get("point") is not None and not p.get("abstain"):
            try:
                return float(p["point"])
            except (TypeError, ValueError):
                return None
    return None


def _primary_width(rec: dict, target: str) -> Optional[float]:
    for p in rec.get("prediction_records") or []:
        iv = p.get("interval") if p.get("target_id") == target else None
        if iv and iv.get("upper") is not None and iv.get("lower") is not None:
            try:
                return float(iv["upper"]) - float(iv["lower"])
            except (TypeError, ValueError):
                return None
    return None


def load(run_ids: Iterable[str]) -> Tuple[pd.DataFrame, str]:
    from dnaharness import config
    from .planner import runs_root
    rows, release = [], None
    for rid in run_ids:
        rdir = runs_root() / rid
        man = json.loads((rdir / "run_manifest.json").read_text())
        if release and man["release"] != release:
            raise ValueError(f"runs span releases: {release} vs {man['release']}")
        release = man["release"]
        for x in (rdir / "trials.jsonl").read_text().splitlines():
            t = json.loads(x)
            t["run_id"] = rid
            rows.append(t)
    fam, rel = release.split("/")
    index = {}
    for x in (Path(config.path("datasets")) / fam / rel / "_meta" / "index.jsonl").read_text().splitlines():
        r = json.loads(x)
        index[r["task_name"]] = r
    out = []
    for t in rows:
        ir = index.get(t["task_name"])
        if ir is None:
            continue
        g, m = ir["gold"], ir["meta"]
        prim = g["primary_target_id"]
        cs = t.get("component_scores") or {}
        det = cs.get("details") or {}
        clm = cs.get("claims") or {}
        cov = cs.get("evidence") or {}
        tg = {x["target_id"]: x.get("value") for x in g["targets"]}
        out.append({
            "run_id": t["run_id"], "task_name": t["task_name"], "model": t["model_id"], "condition": t["condition_id"],
            "track": ir["track"], "representation": m.get("representation"), "protocol": g["answer_protocol"],
            "attempt": int(t["attempt_index"]), "execution_status": t["execution_status"],
            "parse_status": t["parse_status"], "reward": float(t.get("reward") or 0.0),
            "finish_reason": cs.get("finish_reason"), "cut_in_think": bool(cs.get("truncated_in_think")),
            "output_tokens": t.get("output_tokens"), "point": _primary_point(t, prim),
            "gold": tg.get(prim), "additive_copy": det.get("additive_copy"), "correct": det.get("joint_correct"),
            "query_id": ir["query_id"], "item_id": ir["item_id"], "family_id": m.get("family_id"),
            "component_id": m.get("component_id"), "day": m.get("day"), "subtask": m.get("subtask"),
            "variant": m.get("variant"), "high_precision": m.get("high_precision"),
            "y11_measured": g.get("y11_measured"), "eps_disp": g.get("epsilon_measured_displayed_singles"),
            "c": g.get("bounded_loss_c"),
            "c_set_id": m.get("c_set_id"), "c_member": m.get("c_member"), "c_holdout_class": m.get("c_holdout_class"),
            "c_depth": m.get("c_depth"), "c_decisive": m.get("c_composition_decisive"),
            "c_prior": "/".join(str(m.get(k)) for k in ("c_prior_pattern_kind", "c_prior_naming", "c_prior_direction"))
                       if m.get("c_set_id") else None,
            "c_episode": m.get("c_episode_key"),
            # report-only columns (evidence, calibration, resources); no registered analysis reads them
            "execution_mode": t.get("execution_mode"), "profile": t.get("profile"),
            "wall_time_sec": t.get("wall_time_sec"), "input_tokens": t.get("input_tokens"),
            "y11_hat": det.get("y11_hat"), "abs_error_y11": det.get("abs_error_y11"),
            "interval_score": det.get("interval_score"), "interval_covers": det.get("interval_covers"),
            "interval_width": _primary_width(t, prim),
            "contrast_consistent": det.get("contrast_consistent"),
            "n_claims": clm.get("n_claims"), "claim_factual_rate": clm.get("factual_rate"),
            "claim_support_rate": clm.get("support_rate"), "claim_relevance_rate": clm.get("relevance_rate"),
            "claim_epistemic_rate": clm.get("epistemic_rate"), "cites_hidden_target": clm.get("cites_hidden_target"),
            "evidence_coverage_rate": (sum(bool(v) for v in cov.values()) / len(cov)) if cov else None,
        })
    return pd.DataFrame(out), release


# ------------------------------------------------------------------------------------------------- helpers

def boot_mean(v: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Mean of cluster values with a percentile bootstrap CI and one-sided P(mean <= 0)."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "p_le_0": None}
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return {"n": int(len(v)), "mean": float(v.mean()), "lo": float(np.quantile(bs, 0.025)),
            "hi": float(np.quantile(bs, 0.975)), "p_le_0": float((bs <= 0).mean())}


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, dict]:
    keys = sorted((k for k, p in pvals.items() if p is not None), key=lambda k: pvals[k])
    out, m, stop = {}, len(keys), False
    for i, k in enumerate(keys):
        thr = alpha / (m - i)
        rej = (not stop) and pvals[k] <= thr
        stop = stop or not rej
        out[k] = {"p": pvals[k], "holm_threshold": thr, "reject": bool(rej)}
    return out


def cells(T: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        answered = g[g["point"].notna()]
        modal = answered["point"].round(2).value_counts(normalize=True).iloc[0] if len(answered) else np.nan
        return pd.Series({
            "n": len(g), "completed": (g["execution_status"] == "completed").mean(),
            "parse_ok": g["parse_status"].isin(OK_PARSE).mean(), "strict_valid": (g["parse_status"] == "valid").mean(),
            "finish_length": (g["finish_reason"] == "length").mean(), "cut_in_think": g["cut_in_think"].mean(),
            "mean_reward": g["reward"].mean(), "out_tokens_mean": g["output_tokens"].mean(),
            "out_tokens_p95": g["output_tokens"].quantile(0.95) if g["output_tokens"].notna().any() else np.nan,
            "modal_share": modal,
            "accept_share": (answered["point"] == 1).mean() if len(answered) and g["track"].iloc[0] == "C_grounded"
                            else np.nan,
            "infra_fail": g["execution_status"].isin(["server_error", "environment_error", "timeout", "missing"]).sum(),
        })
    return T.groupby(["model", "condition"]).apply(agg).reset_index()


# --------------------------------------------------------------------------------------------------- B

def b_component_loss(T: pd.DataFrame, model: str, cond: str) -> pd.Series:
    g = T[(T["model"] == model) & (T["condition"] == cond)]
    if g.empty:
        return pd.Series(dtype=float)
    q = g.assign(loss=1.0 - g["reward"]).groupby(["component_id", "family_id", "query_id"])["loss"].mean()
    return q.groupby(level=["component_id", "family_id"]).mean().groupby(level="component_id").mean()


def baseline_component_loss(T: pd.DataFrame, preds: pd.DataFrame, name: str, cond_like: str) -> pd.Series:
    """A step-0 baseline scored on the model's own loss: y11_hat = displayed singles + eps_hat, so the loss is
    min(|eps_hat - eps_displayed|/c, 1) on the very items of `cond_like`."""
    g = T[T["condition"] == cond_like].drop_duplicates("query_id")
    if g.empty or name not in preds:
        return pd.Series(dtype=float)
    p = preds.set_index(["family_id", "day"])[name]
    eh = np.array([p.get((f, int(d)), np.nan) for f, d in zip(g["family_id"], g["day"])], float)
    loss = np.minimum(np.abs(eh - g["eps_disp"].astype(float).to_numpy()) / g["c"].astype(float).to_numpy(), 1.0)
    q = pd.DataFrame({"component_id": g["component_id"], "family_id": g["family_id"], "loss": loss}).dropna()
    return q.groupby(["component_id", "family_id"])["loss"].mean().groupby(level="component_id").mean()


def paired(a: pd.Series, b: pd.Series) -> dict:
    """Component-paired difference b - a (positive = a has the LOWER loss)."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    r = boot_mean((j["b"] - j["a"]).to_numpy())
    r.update({"loss_a": float(j["a"].mean()) if len(j) else None, "loss_b": float(j["b"].mean()) if len(j) else None,
              "sd_diff": float((j["b"] - j["a"]).std(ddof=1)) if len(j) > 1 else None})
    return r


def b_collapse(T: pd.DataFrame, model: str, cond: str, thr: dict) -> dict:
    g = T[(T["model"] == model) & (T["condition"] == cond) & T["point"].notna()]
    if g.empty:
        return {"n": 0}
    addc = float(g["additive_copy"].fillna(False).astype(bool).mean())
    modal = float(g["point"].round(2).value_counts(normalize=True).iloc[0])
    ident = {}
    for other in (ANNOT, NODNA):
        o = T[(T["model"] == model) & (T["condition"] == other) & T["point"].notna()]
        j = g.merge(o, on=["query_id", "attempt"], suffixes=("", "_o"))
        if len(j):
            ident[other] = float((j["point"].round(2) == j["point_o"].round(2)).mean())
    worst_ident = max(ident.values()) if ident else 0.0
    flags = {"additive_copy": addc >= thr["additive_copy_rate_max"], "modal": modal >= thr["modal_share_max"],
             "cross_condition_identity": worst_ident >= thr["cross_condition_identity_max"]}
    return {"n": int(len(g)), "additive_copy_rate": addc, "modal_share": modal, "identity": ident,
            "flags": flags, "collapsed": any(flags.values())}


def b_analysis(T: pd.DataFrame, preds: Optional[pd.DataFrame], delta: float, thr: dict) -> dict:
    out = {}
    for model in sorted(T["model"].unique()):
        mt = T[T["model"] == model]
        reps = [r for r, c in FULL.items() if (mt["condition"] == c).any()]
        if not reps:
            continue
        res = {"loss": {}, "contrasts": {}, "collapse": {}, "power": {}}
        for cond in sorted(mt[mt["track"] == "B_missing"]["condition"].unique()):
            s = b_component_loss(T, model, cond)
            res["loss"][cond] = {"mean": float(s.mean()) if len(s) else None, "n_components": int(len(s))}
            res["collapse"][cond] = b_collapse(T, model, cond, thr)
        for rep in reps:
            full = b_component_loss(T, model, FULL[rep])
            ann = b_component_loss(T, model, ANNOT)
            wr = b_component_loss(T, model, WRONG[rep])
            nod = b_component_loss(T, model, NODNA)
            res["contrasts"][f"H1:{rep}"] = paired(full, ann)          # >0: full better than annotations only
            res["contrasts"][f"H2:{rep}"] = paired(full, wr)           # >0: full better than matched wrong DNA
            res["contrasts"][f"S1:{rep}:no_dna"] = paired(full, nod)
            if preds is not None:
                for bname in ("B4", "B10", "B1", "B0"):
                    bl = baseline_component_loss(T, preds, bname, FULL[rep])
                    res["contrasts"][f"H3:{rep}:{bname}"] = paired(full, bl)   # >0: model better than baseline
            sd = res["contrasts"][f"H1:{rep}"].get("sd_diff")
            if sd:
                res["power"][f"H1:{rep}"] = {"sd_component_diff": sd,
                                             "n_req_components": math.ceil(((Z_ALPHA + Z_POWER) * sd / delta) ** 2)}
        out[model] = res
    return out


# ------------------------------------------------------------------------------------ B sensitivity (19.1)

Y11_IDX = (3, 7, 11)          # Sigma index 4*day_index + state; state 11 = 3; days (0, 3, 6)
DAYS = (0, 3, 6)


def _component_weights(g: pd.DataFrame) -> np.ndarray:
    """Per-trial weight w so that sum(w * loss) over a component = the registered hierarchical mean (attempts ->
    query -> family -> component); the weights depend only on the design, so a re-scored loss reuses them."""
    nq = g.groupby("query_id")["query_id"].transform("size").to_numpy(float)
    qf = g.groupby("family_id")["query_id"].transform("nunique").to_numpy(float)
    fc = g.groupby("component_id")["family_id"].transform("nunique").to_numpy(float)
    return 1.0 / (nq * qf * fc)


def _comp_loss(g: pd.DataFrame, loss: np.ndarray) -> pd.Series:
    w = _component_weights(g)
    return pd.Series(w * loss, index=g.index).groupby(g["component_id"]).sum()


def _rescore(g: pd.DataFrame, y11_gold: np.ndarray, c: float) -> np.ndarray:
    """B_missing loss from the SUBMITTED y11 against an alternative gold: min(|y11_hat - y11| / c, 1); no submitted
    primitive -> loss 1, exactly as the scorer."""
    yh = g["y11_hat"].astype(float).to_numpy()
    return np.where(np.isnan(yh), 1.0, np.minimum(np.abs(yh - y11_gold) / c, 1.0))


def sensitivity(T: pd.DataFrame, fam_day: Optional[pd.DataFrame], covs: Optional[dict], c: float,
                n_draws: int = 1000, seed: int = BOOT_SEED) -> dict:
    """Registered B sensitivity analyses (analysis_plan.yaml): bounded-loss constant c/2 and 2c, the high-precision
    subset, replicates b1-b3 only, and a gold redraw y11 ~ N(y11_measured, Sigma_y11) per family (cross-day
    covariance kept; 1000 draws; point estimate per draw). Each re-scoring first reproduces the scorer's loss with the
    original gold (max abs difference reported) -- otherwise the variants would not be comparable."""
    B = T[(T["track"] == "B_missing")].copy()
    if B.empty or B["y11_hat"].isna().all() and B["reward"].eq(0).all():
        return {}
    B = B[B["family_id"].notna()].copy()
    B["day"] = B["day"].astype(int)
    y_meas = B["y11_measured"].astype(float).to_numpy()
    base = 1.0 - B["reward"].to_numpy(float)
    repro = _rescore(B, y_meas, c)
    out: Dict[str, dict] = {"reproduction_max_abs_diff": float(np.max(np.abs(repro - base))) if len(B) else 0.0}
    alt: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {
        "c_half": (B, _rescore(B, y_meas, c / 2)), "c_double": (B, _rescore(B, y_meas, 2 * c))}
    hp = B["high_precision"].fillna(False).astype(bool).to_numpy()
    alt["high_precision"] = (B[hp], base[hp])
    if fam_day is not None and "y11_b123" in fam_day:
        fd = fam_day.set_index(["family_id", "day"])["y11_b123"]
        y13 = np.array([fd.get((f, d), np.nan) for f, d in zip(B["family_id"], B["day"])], float)
        ok = ~np.isnan(y13)
        alt["replicates_b1_b3"] = (B[ok], _rescore(B[ok], y13[ok], c))

    def contrasts(frame: pd.DataFrame, loss: np.ndarray, boot: bool) -> dict:
        res = {}
        for model in sorted(frame["model"].unique()):
            m = frame["model"].to_numpy() == model
            for rep in FULL:
                comp = {}
                for key, cond in (("full", FULL[rep]), ("ann", ANNOT), ("wrong", WRONG[rep])):
                    sel = m & (frame["condition"].to_numpy() == cond)
                    if sel.any():
                        comp[key] = _comp_loss(frame[sel], loss[sel])
                if "full" not in comp:
                    continue
                for h, other in (("H1", "ann"), ("H2", "wrong")):
                    if other in comp:
                        if boot:
                            res[f"{model}|{h}:{rep}"] = paired(comp["full"], comp[other])
                        else:
                            j = pd.concat([comp["full"].rename("a"), comp[other].rename("b")], axis=1).dropna()
                            res[f"{model}|{h}:{rep}"] = float((j["b"] - j["a"]).mean()) if len(j) else None
        return res

    for name, (frame, loss) in alt.items():
        out[name] = {"n_trials": int(len(frame)), "contrasts": contrasts(frame, loss, boot=True)}
    if covs is not None:
        rng = np.random.default_rng(seed)
        fams = sorted(B["family_id"].unique())
        meas = B.drop_duplicates(["family_id", "day"]).set_index(["family_id", "day"])["y11_measured"]
        draws = {}
        for f in fams:
            S = np.asarray(covs[f])[np.ix_(Y11_IDX, Y11_IDX)] if f in covs else None
            mu = np.array([meas.get((f, d), np.nan) for d in DAYS], float)
            if S is None or np.isnan(mu).all():
                continue
            S = 0.5 * (S + S.T) + 1e-12 * np.eye(3)
            w, V = np.linalg.eigh(S)
            L = V @ np.diag(np.sqrt(np.clip(w, 0.0, None)))          # PSD square root (singular blocks allowed)
            draws[f] = np.nan_to_num(mu)[None, :] + rng.standard_normal((n_draws, 3)) @ L.T
        di = {d: i for i, d in enumerate(DAYS)}
        rows = np.array([f in draws for f in B["family_id"]])
        Bd = B[rows]
        fidx = Bd["family_id"].to_numpy()
        didx = np.array([di[d] for d in Bd["day"]])
        Ydraw = np.stack([draws[f][:, j] for f, j in zip(fidx, didx)], axis=1)      # n_draws x n_trials
        samples: Dict[str, List[float]] = {}
        for k in range(n_draws):
            for key, v in contrasts(Bd, _rescore(Bd, Ydraw[k], c), boot=False).items():
                if v is not None:
                    samples.setdefault(key, []).append(v)
        out["gold_redraw"] = {"n_draws": n_draws, "n_families": len(draws), "contrasts": {
            k: {"mean": float(np.mean(v)), "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975)),
                "p_gt_0": float(np.mean(np.asarray(v) > 0))} for k, v in samples.items()}}
    return out


def _measure_tables(release: str):
    """Private per-family-day measurements and covariances of the release's build (host-side analysis only)."""
    from dnaharness import config
    fam_, rel_ = release.split("/")
    man = json.loads((Path(config.path("datasets")) / fam_ / rel_ / "release_manifest.json").read_text())
    bid = (man.get("provenance") or {}).get("build_id")
    md = Path(config.path("root")) / "bm" / "regmech" / "measure" / str(bid)
    fd = pd.read_parquet(md / "family_day.parquet") if (md / "family_day.parquet").exists() else None
    covs = dict(np.load(md / "family_cov.npz")) if (md / "family_cov.npz").exists() else None
    return fd, covs


def attempt_variance(T: pd.DataFrame) -> dict:
    """Within-query (between attempts) variance of the loss vs the component-level variance, per model x B cond."""
    out = {}
    b = T[T["track"] == "B_missing"].assign(loss=lambda d: 1.0 - d["reward"])
    for (model, cond), g in b.groupby(["model", "condition"]):
        w = g.groupby("query_id")["loss"].var(ddof=1).mean()
        comp = g.groupby("component_id")["loss"].mean().var(ddof=1)
        out[f"{model}|{cond}"] = {"within_query_var": float(w) if pd.notna(w) else None,
                                  "component_var": float(comp) if pd.notna(comp) else None,
                                  "ratio": float(w / comp) if pd.notna(w) and comp else None}
    return out


# --------------------------------------------------------------------------------------------------- C

def _key(x) -> str:
    """Stratum key: integral numbers print as ints (a depth column that pandas made float must still key "4")."""
    try:
        f = float(x)
        return str(int(f)) if f.is_integer() else str(x)
    except (TypeError, ValueError):
        return str(x)


def c_analysis(T: pd.DataFrame, thr: dict) -> dict:
    out = {}
    C = T[T["track"] == "C_grounded"].copy()
    C["ok"] = (C["reward"] >= 1.0).astype(float)
    lo, hi = thr["c_accept_share"]
    for (model, cond), g in C.groupby(["model", "condition"]):
        r = {"n": int(len(g)), "accuracy": float(g["ok"].mean()),
             "accuracy_heldout": float(g[g["c_holdout_class"] == True]["ok"].mean())     # noqa: E712
             if (g["c_holdout_class"] == True).any() else None,                          # noqa: E712
             "by_depth": {_key(k): float(v) for k, v in g.groupby("c_depth")["ok"].mean().items()},
             "by_member": {str(k): float(v) for k, v in g.groupby("c_member")["ok"].mean().items()},
             "by_prior": {str(k): float(v) for k, v in g.groupby("c_prior")["ok"].mean().items()}}
        ans = g[g["point"].notna()]
        acc_share = {_key(k): float((s["point"] == 1).mean()) for k, s in ans.groupby("c_depth")}
        r["accept_share"] = float((ans["point"] == 1).mean()) if len(ans) else None
        r["accept_share_by_depth"] = acc_share
        r["collapsed"] = bool(len(ans) and any(not (lo <= v <= hi) for v in list(acc_share.values()) +
                                               [r["accept_share"]]))
        set_acc = g.groupby("c_set_id")["ok"].mean() if g["c_set_id"].notna().any() else \
            g.groupby("item_id")["ok"].mean()
        r["accuracy_ci"] = boot_mean(set_acc.to_numpy() - 0.5)          # vs chance, clustered by set
        if g["c_member"].isin(["E0", "E1", "E2", "E3", "E4"]).any():
            piv_ok = g.pivot_table(index=["c_set_id", "attempt"], columns="c_member", values="ok", aggfunc="first")
            piv_pt = g.pivot_table(index=["c_set_id", "attempt"], columns="c_member", values="point",
                                   aggfunc="first")
            def joint(a, b):
                if a in piv_ok and b in piv_ok:
                    s = (piv_ok[a].fillna(0) * piv_ok[b].fillna(0)).groupby(level=0).mean()
                    return float(s.mean()), s
                return None, None
            r["pair_E0E1"], s01 = joint("E0", "E1")
            r["pair_E0E2"], s02 = joint("E0", "E2")
            for m in ("E3", "E4"):
                if "E0" in piv_pt and m in piv_pt:
                    both = piv_pt[["E0", m]].dropna()
                    r[f"invariance_{m}"] = float((both["E0"] == both[m]).mean()) if len(both) else None
            if s01 is not None:
                r["pair_E0E1_ci"] = boot_mean(s01.to_numpy() - 0.25)
            if s02 is not None:
                r["pair_E0E2_ci"] = boot_mean(s02.to_numpy() - 0.25)
            ho = g[g["c_holdout_class"] == True]                                            # noqa: E712
            if len(ho):
                r["heldout_ci_vs_065"] = boot_mean(ho.groupby("c_set_id")["ok"].mean().to_numpy() - 0.65)
        out[f"{model}|{cond}"] = r
    # extraction gap: symbolic - DNA, paired by episode (sets as clusters)
    gaps = {}
    for model in C["model"].unique():
        sym = C[(C["model"] == model) & (C["condition"] == "c_symbolic")]
        for cd in C_DNA:
            dn = C[(C["model"] == model) & (C["condition"] == cd)]
            if sym.empty or dn.empty:
                continue
            j = sym.merge(dn, on=["c_episode", "attempt"], suffixes=("_s", "_d"))
            if j.empty:
                continue
            d = (j["ok_s"] - j["ok_d"]).groupby(j["c_set_id_s"]).mean()
            gaps[f"{model}|{cd}"] = boot_mean(d.to_numpy())
    return {"cells": out, "extraction_gap": gaps}


# ------------------------------------------------------------------------------------------ A / atomic / G6

def simple_tracks(T: pd.DataFrame) -> dict:
    out = {}
    for (model, cond), g in T[T["track"].isin(["A_observed", "A_premise", "atomic", "protocol_sanity"])].groupby(
            ["model", "condition"]):
        r = {"n": int(len(g)), "accuracy": float((g["reward"] >= 1.0).mean()),
             "parse_ok": float(g["parse_status"].isin(OK_PARSE).mean()),
             "strict_valid": float((g["parse_status"] == "valid").mean())}
        if g["variant"].notna().any():
            r["by_variant"] = {str(k): float((s["reward"] >= 1.0).mean()) for k, s in g.groupby("variant")}
        if g["subtask"].notna().any():
            r["by_subtask"] = {str(k): float((s["reward"] >= 1.0).mean()) for k, s in g.groupby("subtask")}
        out[f"{model}|{cond}"] = r
    return out


def g6_interface(T: pd.DataFrame, gates: dict) -> dict:
    out = {}
    for model, g in T.groupby("model"):
        sj = g[g["condition"] == "sanity_json"]
        sm = g[g["condition"] == "sanity_min"]
        strict = float((sj["parse_status"] == "valid").mean()) if len(sj) else None
        mini = float(sm["parse_status"].isin(OK_PARSE).mean()) if len(sm) else None
        out[model] = {"strict_json_parse": strict, "minimal_parse": mini,
                      "strict_supported": strict is not None and strict >= gates["G6"]["strict_json_parse_min"],
                      "minimal_supported": mini is not None and mini >= gates["G6"]["minimal_parse_min"]}
    return out


# --------------------------------------------------------------------------------------------- validity

def validity(B: dict, Cres: dict, simple: dict, g6: dict, g9_status: Optional[str]) -> Dict[str, Dict[str, dict]]:
    mat: Dict[str, Dict[str, dict]] = {}
    for model, iface in g6.items():
        row = {}
        measured = iface["strict_json_parse"] is not None or iface["minimal_parse"] is not None
        any_parse = (iface["strict_supported"] or iface["minimal_supported"]) if measured else True
        b = B.get(model)
        if b is None:
            row["B_missing"] = {"status": "NOT_RUN", "reason": None}
        elif not any_parse:
            row["B_missing"] = {"status": "DOES_NOT_TEST", "reason": "interface_invalid"}
        elif g9_status and g9_status.startswith("fail:noise"):
            row["B_missing"] = {"status": "DOES_NOT_TEST", "reason": "noise_dominated"}
        elif g9_status and g9_status.startswith("fail:no_headroom"):
            row["B_missing"] = {"status": "DOES_NOT_TEST", "reason": "no_signal"}
        else:
            prim = [c for c in (FULL["native"], FULL["raw"]) if c in b["collapse"]]
            coll = any(b["collapse"][c].get("collapsed") for c in prim)
            row["B_missing"] = ({"status": "DOES_NOT_TEST", "reason": "collapsed"} if coll else
                                {"status": "TESTS", "reason": "exploratory" if g9_status and
                                 g9_status.startswith("inconclusive") else None})
        cc = {k.split("|")[1]: v for k, v in Cres["cells"].items() if k.split("|")[0] == model}
        dna = [cc[c] for c in C_DNA if c in cc]
        if not dna:
            row["C_grounded"] = {"status": "NOT_RUN", "reason": None}
        elif not any_parse:
            row["C_grounded"] = {"status": "DOES_NOT_TEST", "reason": "interface_invalid"}
        elif all(x.get("collapsed") for x in dna):
            row["C_grounded"] = {"status": "DOES_NOT_TEST", "reason": "collapsed"}
        else:
            row["C_grounded"] = {"status": "TESTS", "reason": None}
        for tr, conds in (("A", ("a_observed_1ctx", "a_observed_2ctx", "a_premise")),
                          ("atomic", ("atomic_raw", "atomic_native"))):
            got = [simple.get(f"{model}|{c}") for c in conds if f"{model}|{c}" in simple]
            row[tr] = ({"status": "NOT_RUN", "reason": None} if not got else
                       {"status": "TESTS" if any_parse else "DOES_NOT_TEST",
                        "reason": None if any_parse else "interface_invalid"})
        mat[model] = row
    return mat


# ------------------------------------------------------------------------------------------------- report

def run(run_ids: List[str], label: str, out_root: Optional[Path] = None, n_draws: int = 1000) -> dict:
    from dnaharness import config
    gates = _gates()
    T, release = load(run_ids)
    rel = release.split("/")[1]
    c_vals = T["c"].dropna().astype(float).unique()
    c = float(c_vals[0]) if len(c_vals) else 2.05
    delta = DELTA_LOG2 / c
    step0 = Path(config.path("root")) / "bm" / "regmech" / "step0"
    fam_, rel_ = release.split("/")
    purpose = json.loads((Path(config.path("datasets")) / fam_ / rel_ / "release_manifest.json").read_text()
                         ).get("purpose")
    pf = step0 / ("preds_eval.parquet" if purpose == "eval" else "preds_dev.parquet")   # H3: same split as the runs
    preds = pd.read_parquet(pf) if pf.exists() else None
    g9 = json.loads((step0 / "g9.json").read_text()) if (step0 / "g9.json").exists() else {}
    thr = gates["collapse"]
    cl = cells(T)
    B = b_analysis(T, preds if T["family_id"].notna().any() else None, delta, thr)
    Cres = c_analysis(T, thr)
    simple = simple_tracks(T)
    g6 = g6_interface(T, gates)
    pvals = {}
    for model, b in B.items():
        for k in ("H1:native", "H2:native", "H1:raw", "H2:raw"):
            if k in b["contrasts"] and b["contrasts"][k]["n"]:
                pvals[f"{model}|{k}"] = b["contrasts"][k]["p_le_0"]
    for k, v in Cres["cells"].items():
        if k.split("|")[1] in C_DNA and v.get("heldout_ci_vs_065"):
            pvals[f"{k}|H4"] = v["heldout_ci_vs_065"]["p_le_0"]
    fd, covs = _measure_tables(release) if (T["track"] == "B_missing").any() else (None, None)
    res = {"schema_version": "regmech.analysis.v1", "release": release, "runs": run_ids, "label": label,
           "c": c, "delta_loss": delta, "g9_status": g9.get("status"), "n_trials": int(len(T)),
           "B": B, "C": Cres, "A_atomic_sanity": simple, "G6": g6, "attempt_variance": attempt_variance(T),
           "holm": holm(pvals), "validity": validity(B, Cres, simple, g6, g9.get("status")),
           "sensitivity": sensitivity(T, fd, covs, c, n_draws=n_draws)}
    od = Path(out_root) if out_root else REPO / "results" / "regmech" / rel / label
    od.mkdir(parents=True, exist_ok=True)
    cl.to_csv(od / "cells.csv", index=False)
    (od / "analysis.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    (od / "summary.md").write_text(summary_md(res, cl))
    return res


def _f(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def summary_md(r: dict, cl: pd.DataFrame) -> str:
    L = [f"# RegMech analysis -- {r['release']} ({r['label']})", "",
         f"Runs: {', '.join(r['runs'])}; {r['n_trials']} trials; c = {r['c']}; delta = {_f(r['delta_loss'], 4)} "
         f"(loss units); G9: `{r['g9_status']}`.", "", "## Interface (G6)", "",
         "| model | strict JSON parse (sanity) | minimal parse (sanity) |", "|---|---|---|"]
    for m, v in sorted(r["G6"].items()):
        L.append(f"| {m} | {_f(v['strict_json_parse'])} | {_f(v['minimal_parse'])} |")
    L += ["", "## B_missing (component-weighted loss; lower is better)", ""]
    for m, b in sorted(r["B"].items()):
        L.append(f"**{m}**: " + ", ".join(f"{k} {_f(v['mean'])}" for k, v in sorted(b["loss"].items())))
        for k, v in sorted(b["contrasts"].items()):
            if v.get("n"):
                L.append(f"- {k}: diff {_f(v['mean'])} [{_f(v['lo'])}, {_f(v['hi'])}] (n={v['n']} comps)")
        for k, v in sorted(b["collapse"].items()):
            if v.get("collapsed"):
                L.append(f"- COLLAPSE {k}: {v['flags']}")
        L.append("")
    sens = r.get("sensitivity") or {}
    if sens:
        L += ["## B sensitivity (registered; H1/H2 full-minus-other component difference, >0 = full better)", "",
              f"Re-scoring reproduces the scorer's loss to {sens.get('reproduction_max_abs_diff', float('nan')):.2e}.",
              "", "| contrast | " + " | ".join(k for k in ("c_half", "c_double", "high_precision", "replicates_b1_b3",
                                                              "gold_redraw") if k in sens) + " |",
              "|---|" + "---|" * sum(k in sens for k in ("c_half", "c_double", "high_precision", "replicates_b1_b3",
                                                         "gold_redraw"))]
        keys = sorted({k for v in sens.values() if isinstance(v, dict) for k in (v.get("contrasts") or {})})
        for k in keys:
            cellv = []
            for name in ("c_half", "c_double", "high_precision", "replicates_b1_b3", "gold_redraw"):
                if name not in sens:
                    continue
                v = sens[name]["contrasts"].get(k)
                cellv.append("-" if not v or v.get("mean") is None else
                             f"{_f(v['mean'])} [{_f(v.get('lo'))}, {_f(v.get('hi'))}]")
            L.append(f"| {k} | " + " | ".join(cellv) + " |")
        L.append("")
    L += ["## C_grounded", "", "| model / condition | acc | held-out | E0E1 | E0E2 | inv E3 | inv E4 | accept |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(r["C"]["cells"].items()):
        L.append(f"| {k} | {_f(v['accuracy'])} | {_f(v.get('accuracy_heldout'))} | {_f(v.get('pair_E0E1'))} | "
                 f"{_f(v.get('pair_E0E2'))} | {_f(v.get('invariance_E3'))} | {_f(v.get('invariance_E4'))} | "
                 f"{_f(v.get('accept_share'))}{' COLLAPSED' if v.get('collapsed') else ''} |")
    L += ["", "## Validity matrix", "", "| model | B_missing | C_grounded | A | atomic |", "|---|---|---|---|---|"]
    for m, row in sorted(r["validity"].items()):
        cellf = lambda x: x["status"] + (f" ({x['reason']})" if x.get("reason") else "")
        L.append(f"| {m} | {cellf(row['B_missing'])} | {cellf(row['C_grounded'])} | {cellf(row['A'])} | "
                 f"{cellf(row['atomic'])} |")
    try:
        tab = cl.round(3).to_markdown(index=False)
    except ImportError:                       # tabulate absent
        tab = "```\n" + cl.round(3).to_string(index=False) + "\n```"
    L += ["", "## Cells", "", tab]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--label", default="analysis")
    ap.add_argument("--n-draws", type=int, default=1000, help="gold-redraw sensitivity draws (registered: 1000)")
    a = ap.parse_args(argv)
    res = run(a.run, a.label, n_draws=a.n_draws)
    print(json.dumps({"n_trials": res["n_trials"], "validity": res["validity"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
