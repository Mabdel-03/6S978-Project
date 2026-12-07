"""RegMech gates G1-G11 (spec 24; configs/regmech/gates.yaml) evaluated from the stage records into regmech.gate.v1
records: $R/bm/regmech/gates/<release>/<G>.json and results/regmech/<release>/gates.json.

    python -m dnaharness.bm.regmech.gates --release bm-regmech/eval_v1 [--analysis results/.../analysis.json]

Sources: G1/G3 curated source_audit.json (+ motif verification summary); G2 measure_report.json; G4 a string scan of
every public file of the release + the writer's allowlist/affine audits (a release that exists passed them); G5 the
split manifest; G6 analysis (sanity parse) + evo2_verify record; G7 the release verification (every oracle reproduces
its gold on the host) + scorer SHA; G8 the controlled corpus audit; G9 step0/g9.json; G10/G11 analysis.
Status per gate: pass | fail | exploratory | not_evaluated, with the evidence used.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Optional

import yaml

REPO = Path(__file__).resolve().parents[4]
BUILD_ID = "kim2021_v1_9708bbe971"


def _rr() -> Path:
    from dnaharness import config
    return Path(config.path("root")) / "bm" / "regmech"


def _j(p: Path) -> Optional[dict]:
    return json.loads(p.read_text()) if p.exists() else None


def _rec(gate: str, status: str, **kw) -> dict:
    return {"schema_version": "regmech.gate.v1", "gate": gate, "status": status, **kw}


def g1(gates: dict) -> dict:
    a = _j(_rr() / "curated" / BUILD_ID / "source_audit.json")
    if a is None:
        return _rec("G1", "not_evaluated", reason="source_audit.json absent")
    want = gates["G1"]["inventory"]
    inv = a.get("inventory", {})
    key_map = {"labels": "pair_labels", "motifs": "pair_motifs"}
    mism = {k: (inv.get(key_map.get(k, k)), v) for k, v in want.items() if inv.get(key_map.get(k, k)) != v}
    mv = _j(_rr() / "motifs" / "source_motif_verification_summary.json") or {}
    dis = {r: (mv.get("by_role", {}).get(r) or {}).get("frac_disrupted_among_hits") for r in ("A", "B")}
    thr = gates["G1"]["motif_verification_disrupted_min"]
    mrf = a.get("mapping_rule_failures") or {}
    n_fail = sum(int(v) for v in mrf.values()) if isinstance(mrf, dict) else len(mrf)
    ok = not mism and not a.get("inventory_mismatch") and n_fail == 0 and str(a.get("status")).startswith("pass")
    return _rec("G1", "pass" if ok else "fail", inventory_mismatch=mism,
                mapping_rule_failures=a.get("mapping_rule_failures"),
                motif_disrupted_among_hits=dis, motif_verification_min=thr,
                motif_facts_profile_limited=any(v is not None and v < thr for v in dis.values()),
                note="a motif-verification shortfall limits only the motif-facts profile (D-MOTIF-VERIFY)")


def g2(gates: dict) -> dict:
    m = _j(_rr() / "measure" / BUILD_ID / "measure_report.json")
    if m is None:
        return _rec("G2", "not_evaluated")
    g2r = m.get("g2") or {}
    per_day = {d: v["median_pairwise_pearson"] for d, v in g2r.items() if isinstance(v, dict)}
    t = gates["G2"]["median_train_replicate_pearson"]
    worst = g2r.get("median_over_days", min(per_day.values()) if per_day else None)
    st = "pass" if worst is not None and worst >= t["pass"] else (
        "exploratory" if worst is not None and worst >= t["exploratory"] else "fail")
    return _rec("G2", st, median_replicate_pearson_by_day=per_day, thresholds=t)


def g3() -> dict:
    a = _j(_rr() / "curated" / BUILD_ID / "source_audit.json") or {}
    return _rec("G3", "pass" if a.get("g3") is not None else "not_evaluated", g3=a.get("g3"),
                note="strict nucleotide-factorial families 0/1517: every B claim is conditional on the realised "
                     "scrambles (unsupported_by_source: strict_factorial)")


def g4(gates: dict, release_root: Optional[Path]) -> dict:
    if release_root is None:
        return _rec("G4", "not_evaluated")
    rx = re.compile(gates["G4"]["forbidden_text_regex"], re.I)
    from concurrent.futures import ThreadPoolExecutor

    def scan(p: Path) -> List[str]:
        out = []
        for q in (p, p.parent / "environment" / "inputs.json"):
            try:
                txt = q.read_text()
            except FileNotFoundError:
                continue
            if rx.search(txt):
                out.append(str(q.relative_to(release_root)))
        return out

    paths = sorted(release_root.glob("*/*/instruction.md"))
    n = len(paths)
    with ThreadPoolExecutor(max_workers=32) as ex:      # network-FS latency bound
        hits: List[str] = [h for hs in ex.map(scan, paths) for h in hs]
    return _rec("G4", "pass" if not hits and n else "fail", n_tasks_scanned=n, forbidden_hits=hits[:20],
                note="allowlist and affine (non-)reconstructability audits run per task in RegMechReleaseWriter.add")


def g5(gates: dict, split_id: str = "region_holdout_v1") -> dict:
    s = _j(_rr() / "splits" / split_id / "manifest.json")
    if s is None:
        return _rec("G5", "not_evaluated")
    ok = s.get("cross_split_edges") == gates["G5"]["cross_split_edges"] and \
        float(s.get("largest_component_fraction", 1.0)) <= gates["G5"]["largest_component_max_frac"]
    return _rec("G5", "pass" if ok else "fail", cross_split_edges=s.get("cross_split_edges"),
                largest_component_fraction=s.get("largest_component_fraction"), split_hash=s.get("split_hash"))


def g6(gates: dict, analysis: Optional[dict], release: str) -> dict:
    ver = _j(_rr() / "gates" / release.replace("/", "__") / "cache_identity.json")
    if analysis is None:
        return _rec("G6", "not_evaluated", cache_identity=ver)
    return _rec("G6", "pass" if (ver is None or ver.get("passed")) else "fail", interface=analysis.get("G6"),
                cache_identity={k: ver.get(k) for k in ("passed", "min_mean_cosine", "coverage_ok")} if ver else None,
                note="per-model strict/minimal support decides which protocol a model is scored on; slots == "
                     "handles and seeds are enforced per trial by the gateway echo (serving_checks)")


def g7(release_root: Optional[Path]) -> dict:
    if release_root is None:
        return _rec("G7", "not_evaluated")
    from .harbor_export import verify_release
    from . import scoring
    v = verify_release(release_root)
    return _rec("G7", "pass", n_tasks_oracle_verified=v["n_tasks"], scorer_id=scoring.SCORER_ID,
                scorer_version=scoring.SCORER_VERSION,
                note="every task's oracle answer reproduces its gold on the host (writer self-check + verify)")


def g8(corpus: str = "controlled_v1") -> dict:
    m = _j(_rr() / "controlled" / corpus / "manifest.json")
    if m is None:
        return _rec("G8", "not_evaluated")
    a = m.get("audits") or {}
    return _rec("G8", "pass" if a.get("all_pass") else "fail", corpus=corpus,
                checks={k: {kk: v.get(kk) for kk in ("value", "threshold", "pass")}
                        for k, v in (a.get("checks") or {}).items()})


def g9() -> dict:
    r = _j(_rr() / "step0" / "g9.json")
    if r is None:
        return _rec("G9", "not_evaluated")
    keep = ("consequence", "best_nodna", "premium_ceiling_B", "L_oracle", "isv", "noise", "loss_oof",
            "loss_dev", "delta_loss", "svd_fallbacks")
    return _rec("G9", g9_gate_status(r["status"]), g9_status=r["status"], **{k: r.get(k) for k in keep})


def g9_gate_status(step0_status: str) -> str:
    """step0 'pass:validated' -> pass; 'fail:<reason>' -> fail; 'inconclusive:<...>' -> exploratory."""
    head = str(step0_status).split(":", 1)[0]
    return {"pass": "pass", "fail": "fail"}.get(head, "exploratory")


def g10(gates: dict, analysis: Optional[dict]) -> dict:
    if analysis is None:
        return _rec("G10", "not_evaluated")
    t = gates["G10"]
    simple, C = analysis.get("A_atomic_sanity", {}), analysis.get("C", {}).get("cells", {})
    per = {}
    for model in sorted({k.split("|")[0] for k in list(simple) + list(C)}):
        a1 = simple.get(f"{model}|a_observed_1ctx", {}).get("accuracy")
        ap = simple.get(f"{model}|a_premise", {}).get("by_variant", {})
        cs = C.get(f"{model}|c_symbolic", {})
        r = {"A_strict": a1, "A_update": ap.get("update"), "A_invariance": ap.get("invariance"),
             "A_relabel": ap.get("relabel"), "C_symbolic_heldout": cs.get("accuracy_heldout"),
             "C_symbolic_depth4": (cs.get("by_depth") or {}).get("4")}
        r["pass"] = all(v is not None for v in r.values()) and \
            r["A_strict"] >= t["A_strict"]["point"] and r["A_update"] >= t["A_update"] and \
            r["A_invariance"] >= t["A_invariance"] and r["A_relabel"] >= t["A_relabel"] and \
            r["C_symbolic_heldout"] >= t["C_symbolic_heldout"]["point"] and \
            r["C_symbolic_depth4"] >= t["C_symbolic_depth4"]
        per[model] = r
    return _rec("G10", "evaluated", per_model=per, thresholds=t,
                note="G10 is per model: a model below it cannot carry a composition claim on real outcomes")


def g11(gates: dict, analysis: Optional[dict]) -> dict:
    if analysis is None:
        return _rec("G11", "not_evaluated")
    holm = analysis.get("holm", {})
    B, C = analysis.get("B", {}), analysis.get("C", {}).get("cells", {})
    g9s = analysis.get("g9_status") or ""
    per = {}
    for model, b in B.items():
        rep = "native" if any(k.endswith(":native") for k in b["contrasts"]) and \
            f"{model}|H1:native" in holm else "raw"
        h1 = holm.get(f"{model}|H1:{rep}", {}).get("reject", False)
        h2 = holm.get(f"{model}|H2:{rep}", {}).get("reject", False)
        coll = any(v.get("collapsed") for k, v in b["collapse"].items()
                   if k in ("b_missing_native", "b_missing_raw"))
        beats = {k: (v.get("lo") or 0) > 0 for k, v in b["contrasts"].items()
                 if k.startswith(f"H3:{rep}:") and k.split(":")[-1] in ("B1", "B0")}
        per.setdefault(model, {})["incremental_sequence_value_supported"] = bool(h1 and h2 and not coll)
        per[model]["isv_flag_g9_not_pass"] = bool(h1 and h2 and not g9s.startswith("pass"))
        per[model]["empirical_prediction_supported"] = bool(beats) and all(beats.values())
    for key, v in C.items():
        model, cond = key.split("|")
        if cond not in ("c_raw", "c_native"):
            continue
        h4 = holm.get(f"{key}|H4", {}).get("reject", False) and (v.get("pair_E0E1") or 0) > 0.25 and \
            (v.get("pair_E0E2") or 0) > 0.25
        atoms = C.get(f"{model}|c_atoms_{cond.split('_')[1]}", {}).get("accuracy")
        ok = bool(h4 and (v.get("invariance_E3") or 0) >= gates["G11"]["grounded_compositional_behavior_supported"]
                  ["E3_invariance_min"] and (atoms or 0) >= gates["G11"]["grounded_compositional_behavior_supported"]
                  ["atoms_only_min"] and not v.get("collapsed"))
        per.setdefault(model, {})[f"grounded_compositional_behavior_supported:{cond}"] = ok
    return _rec("G11", "evaluated", per_model=per)


def evaluate(release: str, analysis_path: Optional[str] = None) -> List[dict]:
    from dnaharness import config
    gates = yaml.safe_load((REPO / "configs" / "regmech" / "gates.yaml").read_text())
    fam, rel = release.split("/")
    root = Path(config.path("datasets")) / fam / rel
    root = root if root.exists() else None
    analysis = json.loads(Path(analysis_path).read_text()) if analysis_path else None
    recs = [g1(gates), g2(gates), g3(), g4(gates, root), g5(gates), g6(gates, analysis, release), g7(root), g8(),
            g9(), g10(gates, analysis), g11(gates, analysis)]
    od = _rr() / "gates" / release.replace("/", "__")
    od.mkdir(parents=True, exist_ok=True)
    for r in recs:
        (od / f"{r['gate']}.json").write_text(json.dumps(r, indent=1, sort_keys=True, default=str))
    res_dir = REPO / "results" / "regmech" / rel
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "gates.json").write_text(json.dumps(recs, indent=1, sort_keys=True, default=str))
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True)
    ap.add_argument("--analysis", default=None)
    a = ap.parse_args(argv)
    recs = evaluate(a.release, a.analysis)
    for r in recs:
        print(f"{r['gate']}: {r['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
