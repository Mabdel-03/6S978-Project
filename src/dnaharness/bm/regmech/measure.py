"""Measurement + target tables for the curated build (spec 7.4-7.7, 4.2), written once and hashed.

    python -m dnaharness.bm.regmech.cli measure      (after `split`: the moderation prior, c and the scale card
                                                      are fit on region_holdout_v1 TRAIN endpoints only)

Outputs under <root>/bm/regmech/measure/<build_id>/:
  library_totals.json, replicate_qc.json, construct_day.parquet (+ _b123 sensitivity), family_day.parquet,
  crossday.parquet, family_cov.npz, attrition.parquet, measure_report.json (c, scale card, G2 diagnostics).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import normalization as NZ
from . import qc as QC
from . import uncertainty as U
from .contracts import sha256_json
from .provenance import regmech_root, write_json

STATES = ("00", "10", "01", "11")
DAY_PAIRS = ((0, 3), (0, 6), (3, 6))


def measure_dir(build_id: str) -> Path:
    return regmech_root() / "measure" / build_id


def _wide_by_state(cd: pd.DataFrame, fam: pd.DataFrame, day: int, col: str) -> np.ndarray:
    sub = cd[cd["day"] == day].set_index("construct_id")[col]
    return np.column_stack([sub.reindex(fam[f"construct_{s}"]).to_numpy() for s in STATES])


def build_measurements(build_id: str, split_id: str = "region_holdout_v1", n_boot: int = 2000, seed: int = 1729,
                       cfg: NZ.NormConfig = NZ.NormConfig(), qc_cfg: Dict = QC.QC_DEFAULTS) -> dict:
    root = regmech_root()
    cur = root / "curated" / build_id
    out = measure_dir(build_id)
    out.mkdir(parents=True, exist_ok=True)
    bc = pd.read_parquet(cur / "barcodes.parquet")
    cons = pd.read_parquet(cur / "constructs.parquet")
    fam = pd.read_parquet(cur / "families.parquet")
    split = pd.read_parquet(root / "splits" / split_id / "assignments.parquet")
    split_hash = json.loads((root / "splits" / split_id / "manifest.json").read_text())["split_hash"]
    fam = fam.merge(split[["family_id", "component_id", "split", "homology80_cross_split"]], on="family_id", how="left")

    totals = NZ.library_totals(bc)
    keep = NZ.barcode_keep(bc, cfg)
    agg = NZ.aggregate(bc, keep)
    cd_all = NZ.log_ratio_table(agg, totals, cfg)
    rsel = QC.replicate_selection(cd_all, cons, totals, qc_cfg)
    reps = rsel["reps_included"]
    cd = NZ.log_ratio_table(agg, totals, cfg, reps)
    cd_b123 = NZ.log_ratio_table(agg, totals, cfg, {d: [1, 2, 3] for d in NZ.DAYS})
    cfg_a1 = NZ.NormConfig(alpha_rna=1.0, alpha_dna=1.0)
    cd_a1 = NZ.log_ratio_table(agg, totals, cfg_a1, reps)
    flags = QC.construct_flags(cd, qc_cfg)
    cd = cd.merge(flags, on=["construct_id", "day"])
    cd.to_parquet(out / "construct_day.parquet", index=False)
    cd_b123.to_parquet(out / "construct_day_b123.parquet", index=False)

    # ---------------------------------------------------------------- family x day targets
    rows: List[pd.DataFrame] = []
    eps_reps_by_day: Dict[int, np.ndarray] = {}
    for day in NZ.DAYS:
        inc = reps[day]
        Y = {s: _wide_by_state(cd, fam, day, "y")[:, i] for i, s in enumerate(STATES)}
        yreps = np.stack([_wide_by_state(cd, fam, day, f"y_b{r}") for r in inc], axis=2)      # (F,4,n)
        areps = np.stack([_wide_by_state(cd, fam, day, f"a_b{r}") for r in inc], axis=2)
        eps_r = np.einsum("fsr,s->fr", yreps, U.EPS_COEF)
        eps_a = np.einsum("fsr,s->fr", areps, U.EPS_COEF)                                    # RNA-term only
        eps_reps_by_day[day] = eps_a
        n = len(inc)
        frame = pd.DataFrame({"family_id": fam["family_id"], "day": day,
                              **{f"y{s}": Y[s] for s in STATES}})
        frame["epsilon"] = frame["y11"] - frame["y10"] - frame["y01"] + frame["y00"]
        frame["contrast_10_vs_00"] = frame["y10"] - frame["y00"]
        frame["contrast_11_vs_01"] = frame["y11"] - frame["y01"]
        frame["additive_y11"] = frame["y10"] + frame["y01"] - frame["y00"]
        frame["n_reps"] = n
        frame["eps_s2"] = eps_r.var(axis=1, ddof=1)
        frame["eps_df"] = n - 1
        frame["se_eps_rep_cond"] = np.sqrt(frame["eps_s2"] / n)
        for i, r in enumerate(inc):
            frame[f"eps_b{r}"] = eps_r[:, i]
        se_y = _wide_by_state(cd, fam, day, "se_rep")
        for i, s in enumerate(STATES):
            frame[f"se_y{s}"] = se_y[:, i]
        vd = _wide_by_state(cd, fam, day, "var_d_poisson")
        frame["var_eps_dna"] = vd.sum(axis=1)          # c_s^2 = 1
        frame["var_y11_dna"] = vd[:, 3]
        dq = np.zeros(len(fam), bool)
        for s in STATES:
            sub = cd[cd["day"] == day].set_index("construct_id")
            ids = fam[f"construct_{s}"]
            dq |= (sub["few_barcodes"].reindex(ids).to_numpy() | sub["low_dna"].reindex(ids).to_numpy())
        frame["dna_qc_fail"] = dq
        frame["se_flag"] = (se_y > qc_cfg["q6_max_se_y"]).any(axis=1)
        frame["rna_zero_any"] = (_wide_by_state(cd, fam, day, "rna_zero_reps") > 0).any(axis=1)
        ya1 = {s: _wide_by_state(cd_a1, fam, day, "y")[:, i] for i, s in enumerate(STATES)}
        eps_a1 = ya1["11"] - ya1["10"] - ya1["01"] + ya1["00"]
        frame["eps_alpha1_shift"] = np.abs(eps_a1 - frame["epsilon"].to_numpy())
        frame["pseudocount_dominated"] = frame["eps_alpha1_shift"] > qc_cfg["q7_exclude"]
        frame["pseudocount_flag"] = frame["eps_alpha1_shift"] > qc_cfg["q7_flag"]
        yb = {s: _wide_by_state(cd_b123, fam, day, "y")[:, i] for i, s in enumerate(STATES)}
        frame["epsilon_b123"] = yb["11"] - yb["10"] - yb["01"] + yb["00"]
        frame["y11_b123"] = yb["11"]
        rows.append(frame)
    fd = pd.concat(rows, ignore_index=True)
    fd = fd.merge(fam[["family_id", "component_id", "split", "pair_key", "label_ordered", "motif_a", "motif_b",
                       "identity_control", "overlapping_windows", "factorial_status", "homology80_cross_split",
                       "spacing", "gc_fraction", "pos_a", "pos_b"]], on="family_id")
    fd["q8_excluded"] = fd["identity_control"] | fd["overlapping_windows"] | (fd["factorial_status"] == "invalid_mapping")
    fd["eligible_main"] = ~fd["q8_excluded"] & ~fd["dna_qc_fail"] & ~fd["pseudocount_dominated"] & (fd["n_reps"] >= qc_cfg["min_reps"])

    # ---------------------------------------------------------------- moderated SE (prior on TRAIN eligible)
    tr = fd[(fd["split"] == "train") & fd["eligible_main"]]
    d0, s0sq = U.fit_moderation_prior(tr["eps_s2"].to_numpy(), tr["eps_df"].to_numpy())
    s2m, dfm = U.moderate(fd["eps_s2"].to_numpy(), fd["eps_df"].to_numpy(), d0, s0sq)
    fd["eps_s2_mod"] = s2m
    fd["eps_df_mod"] = dfm
    fd["se_eps_mod"] = np.sqrt(s2m / fd["n_reps"])
    lo, hi = U.t_interval(fd["epsilon"].to_numpy(), fd["se_eps_mod"].to_numpy(), dfm)
    fd["eps_lo95_mod"], fd["eps_hi95_mod"] = lo, hi
    fd["se_eps_uncond"] = np.sqrt(fd["se_eps_mod"] ** 2 + fd["var_eps_dna"])

    # ---------------------------------------------------------------- barcode joint bootstrap (sensitivity)
    pair_ids = pd.Index(sorted(set(cons.loc[cons["construct_kind"] == "pair_state", "construct_id"])))
    b = bc.assign(_keep=keep.values)
    b = b[b["construct_id"].isin(pair_ids)].sort_values(["construct_id", "barcode_index"])
    max_bc = int(b.groupby("construct_id").size().max())
    arr = np.zeros((len(pair_ids), max_bc, 13))
    mask = np.zeros((len(pair_ids), max_bc), bool)
    pos = pair_ids.get_indexer(b["construct_id"])
    slot = b.groupby("construct_id").cumcount().to_numpy()
    cols = [c + "_used" for c in NZ.RNA_COLS] + ["plasmid_used"]
    arr[pos, slot, :] = b[cols].to_numpy()
    mask[pos, slot] = b["_keep"].to_numpy()
    quart = np.column_stack([pair_ids.get_indexer(fam[f"construct_{s}"]) for s in STATES])
    reps_idx = [[r - 1 for r in reps[d]] for d in NZ.DAYS]
    boot = U.barcode_joint_boot(arr, mask, quart, n_boot=n_boot, seed=seed, reps_included=reps_idx)
    for j, day in enumerate(NZ.DAYS):
        m = fd["day"] == day
        order = fd.loc[m, "family_id"].map({f: i for i, f in enumerate(fam["family_id"])}).to_numpy()
        fd.loc[m, "se_eps_boot"] = boot[:, order, j].std(axis=0, ddof=1)
        fd.loc[m, "eps_lo95_boot"] = np.quantile(boot[:, order, j], 0.025, axis=0)
        fd.loc[m, "eps_hi95_boot"] = np.quantile(boot[:, order, j], 0.975, axis=0)

    # ---------------------------------------------------------------- cross-day (unpaired; d cancels)
    cross = []
    fidx = {f: i for i, f in enumerate(fam["family_id"])}
    for t, u in DAY_PAIRS:
        et, eu = eps_reps_by_day[t], eps_reps_by_day[u]
        point = eu.mean(axis=1) - et.mean(axis=1)
        se = np.sqrt(eu.var(axis=1, ddof=1) / eu.shape[1] + et.var(axis=1, ddof=1) / et.shape[1])
        cross.append(pd.DataFrame({"family_id": fam["family_id"], "day_t": t, "day_u": u,
                                   "delta_epsilon": point, "se_crossday_unpaired": se}))
    cross = pd.concat(cross, ignore_index=True)
    # sanity: equals eps_u - eps_t from the day means (d cancels)
    e_by = fd.set_index(["family_id", "day"])["epsilon"]
    chk = np.abs(cross["delta_epsilon"].to_numpy() - (e_by.reindex(list(zip(cross.family_id, cross.day_u))).to_numpy()
                                                       - e_by.reindex(list(zip(cross.family_id, cross.day_t))).to_numpy()))
    assert float(np.nanmax(chk)) < 1e-9, "cross-day contrast must cancel the shared DNA term exactly"
    cross.to_parquet(out / "crossday.parquet", index=False)

    # ---------------------------------------------------------------- per-family covariance (cov_propagation_v1)
    covs = {}
    yr_all = {day: np.stack([_wide_by_state(cd, fam, day, f"y_b{r}") for r in reps[day]], axis=2) for day in NZ.DAYS}
    vd_all = _wide_by_state(cd, fam, 0, "var_d_poisson")
    for f_i, fid in enumerate(fam["family_id"]):
        covs[fid] = U.family_covariance({day: yr_all[day][f_i] for day in NZ.DAYS}, vd_all[f_i])
    np.savez_compressed(out / "family_cov.npz", **covs)

    # ---------------------------------------------------------------- bounded-loss constant c (train only)
    tr = fd[(fd["split"] == "train") & fd["eligible_main"]]
    p95 = float(np.quantile(np.abs(tr["epsilon"]), 0.95))
    c = math.ceil(max(p95, 0.25) / 0.05 - 1e-9) * 0.05
    med_se_train = float(tr["se_eps_mod"].median())
    fd["high_precision"] = fd["eligible_main"] & ~fd["se_flag"] & (fd["se_eps_mod"] <= med_se_train)

    # ---------------------------------------------------------------- scale card (train constructs only)
    card = {}
    trc = cd[cd["construct_id"].isin(set(fam.loc[fam["split"] == "train", [f"construct_{s}" for s in STATES]].values.ravel()))]
    for day in NZ.DAYS:
        v = trc[trc["day"] == day]
        q = np.quantile(v["y"], [0.05, 0.25, 0.5, 0.75, 0.95])
        card[f"day{day}"] = {"activity_quantiles": {k: round(float(x), 2) for k, x in zip(["p05", "p25", "p50", "p75", "p95"], q)},
                             "median_se_activity": round(float(v["se_rep"].median()), 2)}
    tre = fd[(fd["split"] == "train") & fd["eligible_main"]]
    for day in NZ.DAYS:
        v = tre[tre["day"] == day]["epsilon"]
        card[f"day{day}"]["four_construct_contrast_quantiles"] = {k: round(float(x), 2) for k, x in
                                                                  zip(["p05", "p25", "p50", "p75", "p95"],
                                                                      np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]))}

    # ---------------------------------------------------------------- G2 diagnostics (train replicate agreement)
    g2 = {}
    trpc = trc[(~trc["few_barcodes"]) & (~trc["low_dna"])]
    for day in NZ.DAYS:
        v = trpc[trpc["day"] == day]
        Y = np.column_stack([v[f"y_b{r}"] for r in NZ.REPS])
        R = np.corrcoef(Y.T)
        iu = np.triu_indices(4, 1)
        g2[f"day{day}"] = {"pairwise_pearson": {f"b{a + 1}-b{b + 1}": round(float(R[a, b]), 4) for a, b in zip(*iu)},
                           "median_pairwise_pearson": round(float(np.median(R[iu])), 4)}
    g2["median_over_days"] = round(float(np.median([g2[f"day{d}"]["median_pairwise_pearson"] for d in NZ.DAYS])), 4)

    # ---------------------------------------------------------------- attrition waterfall
    att = []
    pf = fam.copy()
    def add(step, df_fam, df_ep=None):
        att.append({"step": step, "families": int(df_fam["family_id"].nunique()),
                    "components": int(df_fam["component_id"].nunique()),
                    "train_families": int((df_fam["split"] == "train").sum()) if "split" in df_fam else None,
                    "dev_families": int((df_fam["split"] == "dev").sum()) if "split" in df_fam else None,
                    "eval_families": int((df_fam["split"] == "eval").sum()) if "split" in df_fam else None,
                    "endpoints": int(len(df_ep)) if df_ep is not None else int(3 * len(df_fam))})
    add("pair_families_source", pf)
    pf = pf[~pf["identity_control"]]
    add("minus_identity_controls(Q8)", pf)
    pf = pf[~pf["overlapping_windows"]]
    add("minus_overlapping_windows(Q8)", pf)
    ep = fd[fd["family_id"].isin(pf["family_id"])]
    ep = ep[~ep["dna_qc_fail"]]
    add("endpoints_passing_dna_qc(Q1-Q3)", pf[pf["family_id"].isin(ep["family_id"])], ep)
    ep = ep[~ep["pseudocount_dominated"]]
    add("endpoints_not_pseudocount_dominated(Q7)", pf[pf["family_id"].isin(ep["family_id"])], ep)
    hp = ep[ep["high_precision"]]
    add("high_precision_subset", pf[pf["family_id"].isin(hp["family_id"])], hp)
    attrition = pd.DataFrame(att)
    attrition.to_parquet(out / "attrition.parquet", index=False)
    fd.to_parquet(out / "family_day.parquet", index=False)

    report = {
        "schema_version": "regmech.measure_report.v1", "build_id": build_id, "split_id": split_id,
        "split_hash": split_hash, "normalization_id": cfg.normalization_id,
        "estimator": {"alpha_rna": cfg.alpha_rna, "alpha_dna": cfg.alpha_dna, "min_barcode_dna": cfg.min_barcode_dna,
                      "min_barcodes": cfg.min_barcodes, "min_construct_dna": cfg.min_construct_dna},
        "qc": dict(qc_cfg), "library_totals": totals, "replicates_included": {str(k): v for k, v in reps.items()},
        "moderation_prior": {"d0": d0, "s0sq": s0sq, "fit_on": "region_holdout_v1 train eligible endpoints",
                             "n": int(len(tr))},
        "bounded_loss": {"p95_abs_epsilon_train": p95, "floor": 0.25, "c": round(c, 2),
                         "rule": "c = max(P95_train |epsilon|, 0.25) rounded up to 0.05"},
        "median_se_eps_mod_train": med_se_train,
        "scale_card": card, "g2": g2,
        "endpoint_counts": {s: int(((fd["split"] == s) & fd["eligible_main"]).sum()) for s in ("train", "dev", "eval")},
        "barcode_boot": {"n_boot": n_boot, "seed": seed},
        "attrition": attrition.to_dict("records"),
        "family_day_sha256": sha256_json(fd.sort_values(["family_id", "day"])[["family_id", "day", "y00", "y10", "y01", "y11"]]
                                         .round(10).to_dict("records")),
    }
    write_json(out / "measure_report.json", report)
    write_json(out / "replicate_qc.json", rsel)
    write_json(out / "library_totals.json", totals)
    return report
