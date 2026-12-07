"""RegMech M2 freeze derivation (plan D4): the dev pilot's measurements -> the registered decisions that lock the eval
BEFORE any eval target is read. Every decision is a mechanical rule applied to a pilot number; the rule, the number
and the outcome are written side by side to configs/regmech/freeze_m2.yaml (the `--freeze-list` of `regmech freeze`,
whose SHA-256 the freeze record pins) and to a pilot validity report.

Rules (registered in docs/regmech/protocol.md and the plan):
  1  QC thresholds / replicate set / high-precision subset: the measurement build's recorded values (unchanged)
  2  c: the build's bounded-loss constant (train P95 |eps|, >= 0.25, rounded up to 0.05)
  3  prompts: one version per track (+ the minimal-protocol text) = the release's prompt_version + file hashes
  4  token budget per model: truncation (finish_reason == length) over the pilot <= 5% (32B) / 10% (small)
     -> keep the pilot budget (12,288); else 16,384 (policy regmech_sampled_16k)
  5  model matrix: capability registry + G6 interface status (strict JSON >= 0.90 / minimal >= 0.95 on sanity)
  6  native Evo2 cache: official path (evo2_cache_te) primary; the blocked as-served cache secondary
  7  attempts: 3 for primary cells; secondary cells 1 if every within-query (run-to-run) variance is < 10% of the
     component variance, else 3
  8  wrong-DNA matching rule + seed: configs/regmech/release.yaml (same label, other component, spacing bin, GC tertile)
  9  C eval strata: configs/regmech/controlled_v1.yaml
  10 collapse thresholds: configs/regmech/gates.yaml (registered values)
  11 G9 branch: step0/g9.json status
  12 eval size: n_req = ((1.96 + 0.84) sigma_d / delta)^2, sigma_d = SD of the pilot's component-level paired
     differences (H1, primary representation); compared with the components the eval split has
  13 analysis plan: configs/regmech/analysis_plan.yaml SHA-256

    python -m dnaharness.bm.regmech.m2 --analysis results/regmech/pilot_v1/pilot/analysis.json \
        [--out configs/regmech/freeze_m2.yaml] [--report docs/regmech/pilot_validity.md]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[4]
CFG = REPO / "configs" / "regmech"
PILOT_BUDGET, RAISED_BUDGET = 12288, 16384
TRUNC_MAX = {"large": 0.05, "small": 0.10}
LARGE = {"qwen3-32b"}
ATTEMPT_VAR_RATIO_MAX = 0.10
PRIMARY_B = ("b_missing_native", "b_missing_raw", "b_missing_annotations", "b_missing_no_dna",
             "b_missing_wrongdna_native", "b_missing_wrongdna_raw")
Z = 1.96 + 0.84


def _sha(p: Path) -> Optional[str]:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _dir_sha(d: Path) -> Dict[str, str]:
    return {str(p.relative_to(d)): _sha(p) for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in
            p.parts}


def derive(analysis_path: str) -> dict:
    from dnaharness import config
    from .planner import runs_root
    an = json.loads(Path(analysis_path).read_text())
    cells = pd.read_csv(Path(analysis_path).parent / "cells.csv")
    release = an["release"]
    fam, rel = release.split("/")
    man = json.loads((Path(config.path("datasets")) / fam / rel / "release_manifest.json").read_text())
    bid = (man.get("provenance") or {}).get("build_id")
    rr = Path(config.path("root")) / "bm" / "regmech"
    meas = json.loads((rr / "measure" / str(bid) / "measure_report.json").read_text())
    g9p = rr / "step0" / "g9.json"
    g9 = json.loads(g9p.read_text()) if g9p.exists() else {}
    gates_cfg = yaml.safe_load((CFG / "gates.yaml").read_text())
    models_cfg = yaml.safe_load((CFG / "models.yaml").read_text())["models"]
    rel_cfg = yaml.safe_load((CFG / "release.yaml").read_text())
    delta = float(an["delta_loss"])

    # 4 token budget (truncation over every pilot trial of the model, controls excluded)
    budget = {}
    for m, g in cells[~cells["model"].str.startswith("control-")].groupby("model"):
        n = g["n"].sum()
        trunc = float((g["finish_length"] * g["n"]).sum() / n) if n else None
        think = float((g["cut_in_think"] * g["n"]).sum() / n) if n else None
        lim = TRUNC_MAX["large" if m in LARGE else "small"]
        keep = trunc is not None and trunc <= lim
        budget[m] = {"pilot_truncation": trunc, "pilot_cut_in_think": think, "limit": lim, "n_trials": int(n),
                     "max_generated_tokens": PILOT_BUDGET if keep else RAISED_BUDGET,
                     "policy": "regmech_sampled" if keep else "regmech_sampled_16k",
                     "rule": f"truncation <= {lim:.2f} -> {PILOT_BUDGET}, else {RAISED_BUDGET}"}

    # 5 model matrix (G6)
    matrix = {}
    for m, v in an.get("G6", {}).items():
        if m.startswith("control-"):
            continue
        matrix[m] = {"execution": (models_cfg.get(m) or {}).get("execution"),
                     "role": (models_cfg.get(m) or {}).get("role"),
                     "strict_json_parse": v.get("strict_json_parse"), "minimal_parse": v.get("minimal_parse"),
                     "strict_supported": bool(v.get("strict_supported")),
                     "minimal_supported": bool(v.get("minimal_supported")),
                     "validity_pilot": {k: (x["status"] + (f" ({x['reason']})" if x.get("reason") else ""))
                                        for k, x in an.get("validity", {}).get(m, {}).items()}}
    declared = {m: c.get("unsupported_reason") for m, c in models_cfg.items() if c.get("unsupported_reason")}

    # 7 attempts
    av = an.get("attempt_variance", {})
    att = {}
    for m in sorted({k.split("|")[0] for k in av}):
        if m.startswith("control-"):
            continue
        ratios = {k.split("|")[1]: v.get("ratio") for k, v in av.items() if k.split("|")[0] == m}
        sec = {c: r for c, r in ratios.items() if c not in PRIMARY_B and r is not None}
        ok = bool(sec) and all(r < ATTEMPT_VAR_RATIO_MAX for r in sec.values())
        att[m] = {"primary": 3, "secondary": 1 if ok else 3, "secondary_ratio_max":
                  max(sec.values()) if sec else None, "rule": f"secondary 1 if every within-query / component "
                  f"variance ratio < {ATTEMPT_VAR_RATIO_MAX}, else 3"}

    # 12 eval size
    ev = rel_cfg["releases"].get("eval_v1", {})
    sizes = {}
    for m, b in an.get("B", {}).items():
        if m.startswith("control-"):
            continue
        for k, v in (b.get("power") or {}).items():
            sd = v.get("sd_component_diff")
            if not sd:
                continue
            sizes[f"{m}|{k}"] = {"sigma_d": sd, "n_req_components": v.get("n_req_components")}
    n_eval_comp = _eval_components()
    for k, v in sizes.items():
        v["eval_components_available"] = n_eval_comp
        v["mde_loss_at_available"] = Z * v["sigma_d"] / math.sqrt(n_eval_comp) if n_eval_comp else None
        v["powered_for_delta"] = bool(n_eval_comp and n_eval_comp >= v["n_req_components"])

    rec = {
        "schema_version": "regmech.freeze_m2.v1", "derived_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pilot": {"release": release, "runs": an["runs"], "analysis": str(analysis_path),
                  "analysis_sha256": _sha(Path(analysis_path)), "n_trials": an["n_trials"]},
        "1_qc": {"build_id": bid, "qc": meas.get("qc"), "replicates_included": meas.get("replicates_included"),
                 "high_precision_rule": "eligible_main and not se_flag and se_eps_mod <= the train median "
                                        "(measure.py; family_day.high_precision)",
                 "measure_report_sha256": _sha(rr / "measure" / str(bid) / "measure_report.json")},
        "2_bounded_loss_c": {"c": an["c"], "delta_log2": 0.05, "delta_loss": delta,
                             "source": meas.get("bounded_loss")},
        "3_prompts": {"prompt_version": man.get("prompt_version"),
                      "files_sha256": _dir_sha(REPO / "src" / "dnaharness" / "bm" / "regmech" / "prompts")},
        "4_token_budget": budget,
        "5_model_matrix": {"supported": matrix, "declared_unsupported": declared,
                           "capability_registry_sha256": _sha(CFG / "models.yaml"),
                           "g6_thresholds": gates_cfg["G6"]},
        "6_native_cache": {"primary": "evo2_cache_te (official Evo2 path)",
                           "secondary": "evo2_cache (blocked path, as served; condition full_native@blocked)"},
        "7_attempts": att,
        "8_wrong_dna": {"rule": "donor quartet with the same canonical label, eval split, different component, "
                                "matched spacing bin and GC tertile; recipient values and labels kept",
                        "eval_seed": ev.get("seed"), "release_cfg_sha256": _sha(CFG / "release.yaml")},
        "9_c_strata": {"controlled_cfg_sha256": _sha(CFG / "controlled_v1.yaml"),
                       "controlled_corpus": (man.get("provenance") or {}).get("controlled_corpus")},
        "10_collapse": gates_cfg["collapse"],
        "11_g9": {"status": g9.get("status"), "consequence": g9.get("consequence"), "g9_sha256": _sha(g9p)},
        "12_eval_size": sizes,
        "13_analysis_plan_sha256": _sha(CFG / "analysis_plan.yaml"),
        "gates_sha256": _sha(CFG / "gates.yaml"), "conditions_sha256": _sha(CFG / "conditions.yaml"),
    }
    return rec


def _eval_components() -> Optional[int]:
    """Components of the eval split that carry eligible B families (the unit the eval bootstraps over)."""
    from dnaharness import config
    from . import baselines as BL
    fd = BL.root() / "measure" / BL.BUILD_ID / "family_day.parquet"
    if not fd.exists():
        return None
    d = pd.read_parquet(fd, columns=["split", "eligible_main", "component_id"])
    d = d[(d["split"] == "eval") & d["eligible_main"].astype(bool)]
    return int(d["component_id"].nunique())


def power_curve(sigma_d: float, delta: float, ns=range(20, 401, 10)) -> pd.DataFrame:
    from math import erf, sqrt
    phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    return pd.DataFrame({"n_components": list(ns), "power": [phi(sqrt(n) * delta / sigma_d - 1.96) for n in ns]})


def report_md(rec: dict, an: dict) -> str:
    L = ["# RegMech M2 dev-pilot validity report and freeze derivation", "",
         f"Pilot: `{rec['pilot']['release']}`, runs {', '.join('`' + r + '`' for r in rec['pilot']['runs'])}, "
         f"{rec['pilot']['n_trials']} scored trials (dev split only; the eval split stayed sealed). Derived "
         f"{rec['derived_at']}; the decisions below are written to `configs/regmech/freeze_m2.yaml`, whose SHA-256 "
         "the eval freeze record pins.", "",
         "## Validity in the pilot", "", "| model | B_missing | C_grounded | A | atomic |", "|---|---|---|---|---|"]
    for m, v in sorted(rec["5_model_matrix"]["supported"].items()):
        vp = v["validity_pilot"]
        L.append(f"| {m} | {vp.get('B_missing', '-')} | {vp.get('C_grounded', '-')} | {vp.get('A', '-')} | "
                 f"{vp.get('atomic', '-')} |")
    L += ["", "## Decisions", "",
          f"1. **QC / replicates / high precision**: unchanged from the build (`{rec['1_qc']['build_id']}`): "
          f"{rec['1_qc']['qc']}; replicates {rec['1_qc']['replicates_included']}.",
          f"2. **c** = {rec['2_bounded_loss_c']['c']} (delta = 0.05 log2 = {rec['2_bounded_loss_c']['delta_loss']:.4f} "
          "loss).",
          f"3. **Prompts**: `{rec['3_prompts']['prompt_version']}` ({len(rec['3_prompts']['files_sha256'])} files "
          "hashed).", "4. **Token budget** (truncation rule):", "",
          "| model | pilot truncation | cut in think | limit | budget | policy |", "|---|---|---|---|---|---|"]
    for m, v in sorted(rec["4_token_budget"].items()):
        L.append(f"| {m} | {v['pilot_truncation']:.3f} | {v['pilot_cut_in_think']:.3f} | {v['limit']:.2f} | "
                 f"{v['max_generated_tokens']} | {v['policy']} |")
    L += ["", "5. **Model matrix** (G6 on the sanity items):", "",
          "| model | execution | strict JSON parse | minimal parse | strict supported | minimal supported |",
          "|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.3f}"
    for m, v in sorted(rec["5_model_matrix"]["supported"].items()):
        L.append(f"| {m} | {v['execution']} | {f(v['strict_json_parse'])} | {f(v['minimal_parse'])} | "
                 f"{'yes' if v['strict_supported'] else 'no'} | {'yes' if v['minimal_supported'] else 'no'} |")
    L += ["", f"Declared unsupported before any outcome: {rec['5_model_matrix']['declared_unsupported']}.", "",
          f"6. **Native cache**: {rec['6_native_cache']['primary']}; secondary {rec['6_native_cache']['secondary']}.",
          "7. **Attempts**: " + "; ".join(f"{m} primary {v['primary']} / secondary {v['secondary']} (max ratio "
                                           f"{f(v['secondary_ratio_max'])})" for m, v in sorted(rec["7_attempts"].items())),
          f"8. **Wrong DNA**: {rec['8_wrong_dna']['rule']}; eval seed {rec['8_wrong_dna']['eval_seed']}.",
          "9. **C strata**: controlled_v1 (structure hold-out classes, depth, prior-interference strata).",
          f"10. **Collapse thresholds**: {rec['10_collapse']}.",
          f"11. **G9 branch**: `{rec['11_g9']['status']}` -- {rec['11_g9']['consequence']}.",
          "12. **Eval size** (n_req components for delta at power 0.80):", "",
          "| model contrast | sigma_d | n_req | eval components | MDE (loss) at available | powered |",
          "|---|---|---|---|---|---|"]
    for k, v in sorted(rec["12_eval_size"].items()):
        L.append(f"| {k} | {v['sigma_d']:.4f} | {v['n_req_components']} | {v['eval_components_available']} | "
                 f"{f(v['mde_loss_at_available'])} | {'yes' if v['powered_for_delta'] else 'no'} |")
    L += ["", f"13. **Analysis plan** sha256 `{rec['13_analysis_plan_sha256']}`.", ""]
    return "\n".join(L) + "\n"


def run(analysis_path: str, out: Optional[str] = None, report: Optional[str] = None) -> dict:
    rec = derive(analysis_path)
    an = json.loads(Path(analysis_path).read_text())
    outp = Path(out) if out else CFG / "freeze_m2.yaml"
    outp.parent.mkdir(parents=True, exist_ok=True)
    hdr = ("# RegMech M2 freeze list (plan D4), DERIVED by `python -m dnaharness.bm.regmech.m2` from the dev pilot.\n"
           "# Do not edit by hand: re-derive. `regmech freeze --freeze-list` pins this file's SHA-256.\n")
    outp.write_text(hdr + yaml.safe_dump(rec, sort_keys=False, width=120))
    rp = Path(report) if report else REPO / "docs" / "regmech" / "pilot_validity.md"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(report_md(rec, an))
    pc = []
    for k, v in rec["12_eval_size"].items():
        d = power_curve(v["sigma_d"], rec["2_bounded_loss_c"]["delta_loss"])
        d["contrast"] = k
        pc.append(d)
    if pc:
        res = REPO / "results" / "regmech" / rec["pilot"]["release"].split("/")[1]
        res.mkdir(parents=True, exist_ok=True)
        pd.concat(pc).to_csv(res / "power_curve.csv", index=False)
    return {"freeze_list": str(outp), "report": str(rp), "budget": {m: v["max_generated_tokens"] for m, v in
                                                                     rec["4_token_budget"].items()},
            "g9": rec["11_g9"]["status"]}


EVAL_MODELS = ["bioreason-1.7b-te", "bioreason-1.7b", "bioposttrain-1.7b-dna-rl", "bioreason-1.7b-vep-dna-te-v2",
               "qwen3-1.7b", "qwen3-4b", "qwen3-32b"]
A100 = "pi_manoli,ou_bcs_normal,ou_bcs_low,pi_tpoggio"   # GPU pool only; not part of the declared serving config (D-PILOT-HARDWARE)


def eval_plans(freeze_path: str, out_dir: Optional[str] = None, models=None) -> Dict[str, str]:
    """The locked eval's plans (plan E3), derived from the M2 freeze list: S4 B_missing core x 3 attempts; S5 B
    secondary x the derived secondary attempts; S0-S3 (sanity, atomic, A, C -- exact-scored) x 1 attempt. Per model:
    the frozen policy / budget; models G6 marks as supporting neither protocol are left out (recorded in the plan)."""
    fz = yaml.safe_load(Path(freeze_path).read_text())
    conds = yaml.safe_load((CFG / "conditions.yaml").read_text())["conditions"]
    models = models or EVAL_MODELS
    sup = fz["5_model_matrix"]["supported"]
    keep, dropped = [], {}
    for m in models:
        s = sup.get(m)
        if s is None:
            dropped[m] = "not in the pilot matrix"
        elif not (s["strict_supported"] or s["minimal_supported"]) and s.get("strict_json_parse") is not None:
            dropped[m] = "G6: neither protocol supported in the pilot"
        else:
            keep.append(m)
    core = [c for c in PRIMARY_B]
    bsec = sorted(c for c, v in conds.items() if v["track"] in ("B_missing", "B_panel", "B_transport")
                  and c not in core)
    exact = sorted(c for c, v in conds.items() if v["track"] not in ("B_missing", "B_panel", "B_transport"))
    sec_att = max([v["secondary"] for m, v in fz["7_attempts"].items() if m in keep] or [1])

    def cell(m, plan_attempts: int, secondary: bool):
        b = fz["4_token_budget"].get(m, {})
        c = {"arm": "regmech_direct", "model": m}
        if b.get("policy") and b["policy"] != "regmech_sampled":
            c["policy"] = b["policy"]
            c["kwargs"] = {"max_generated_tokens": int(b["max_generated_tokens"])}
        if secondary:                                   # M2 item 7 is per model: honour each model's own value
            a = int((fz["7_attempts"].get(m) or {}).get("secondary", plan_attempts))
            if a != plan_attempts:
                c["attempts"] = a
        return c

    od = Path(out_dir) if out_dir else CFG / "plans"
    od.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, cl, att in (("eval_core", core, 3), ("eval_bsec", bsec, sec_att), ("eval_exact", exact, 1)):
        plan = {"schema_version": "regmech.plan.v1", "name": f"regmech_{name}", "purpose": "eval",
                "release": "bm-regmech/eval_v1", "conditions": cl, "attempts": att, "policy": "regmech_sampled",
                "n_concurrent_trials": {"default": 32},
                "max_tasks_per_job": {"default": 2400, "qwen3-32b": 1600},
                "gpus": {"qwen3-32b": 2},
                "time": {m: ("08:00:00" if m == "qwen3-32b" else "12:00:00" if m in ("qwen3-4b",
                         "bioposttrain-1.7b-dna-rl") else "06:00:00") for m in keep},
                "partition": {m: (A100 if m == "qwen3-32b" else A100 + ",mit_preemptable") for m in keep},
                "gres": {m: ("gpu:a100:2" if m == "qwen3-32b" else "gpu:a100:1") for m in keep},
                "cells": [cell(m, att, name == "eval_bsec") for m in keep],
                "derived_from": {"freeze_list": str(freeze_path), "freeze_list_sha256": _sha(Path(freeze_path)),
                                 "dropped_models": dropped}}
        hdr = (f"# RegMech locked-eval plan {name} (plan E3), DERIVED by `python -m dnaharness.bm.regmech.m2 plans` "
               "from the M2 freeze list -- do not edit by hand.\n")
        p = od / f"{name}.yaml"
        p.write_text(hdr + yaml.safe_dump(plan, sort_keys=False, width=120))
        out[name] = str(p)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    pl = sub.add_parser("plans", help="write the eval plans from a freeze list")
    pl.add_argument("--freeze", default=str(CFG / "freeze_m2.yaml"))
    pl.add_argument("--out-dir", default=None)
    ap.add_argument("--analysis", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plans":
        print(json.dumps(eval_plans(a.freeze, a.out_dir), indent=1))
        return 0
    if not a.analysis:
        ap.error("--analysis is required (or use the `plans` subcommand)")
    print(json.dumps(run(a.analysis, a.out, a.report), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
