"""RegMech command line (spec 20.7).

    python -m dnaharness.bm.regmech.cli source download        # pinned bytes + source_manifest.json
    python -m dnaharness.bm.regmech.cli source audit           # parse, G1/G3 audit, curated tables
    python -m dnaharness.bm.regmech.cli group | split | measure       # grouping graph, frozen splits, measurements
    python -m dnaharness.bm.regmech.cli decisions record             # registered build decisions -> decision_log
    python -m dnaharness.bm.regmech.cli tasks build --release smoke_v1   # immutable Harbor release
    python -m dnaharness.bm.regmech.cli jobs render --plan configs/regmech/plans/smoke_cpu.yaml
    python -m dnaharness.bm.regmech.cli collect --run <run_id> | smoke-gate --run <run_id>

Exit codes (spec 20.8): 0 ok; 2 gate/integrity failure (STOP condition); 3 release conflict; 4 usage error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXIT_GATE, EXIT_CONFLICT, EXIT_USAGE = 2, 3, 4


def _source_download(a) -> int:
    from .source_manifest import SourceIntegrityError, download_source
    try:
        m = download_source(verify_only=a.verify_only)
    except SourceIntegrityError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return EXIT_GATE
    print(json.dumps({"manifest_sha256": m["manifest_sha256"],
                      "files": {k: v["sha256"][:16] for k, v in m["files"].items()}}, indent=2))
    return 0


def _source_audit(a) -> int:
    from .provenance import curated_dir, record_decision
    from .source_manifest import download_source
    from .sources import kim2021 as K
    m = download_source(verify_only=True)
    ps = K.parse_source()
    try:
        audit = K.audit_source(ps)
    except K.SourceAuditError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return EXIT_GATE
    audit["source_manifest_sha256"] = m["manifest_sha256"]
    bid = K.build_id(m["manifest_sha256"])
    paths = K.write_curated(ps, audit, curated_dir(bid))
    record_decision("D-COUNT-BLANK", "REQ-DATA-002", None,
                    "blank count-matrix cell = zero reads (estimator uses 0; <col>_blank flag kept)",
                    "The matrix is an outer join of per-sample tables: no explicit 0 occurs in any column and "
                    "every column's minimum is 1; the standalone plasmid file lists exactly the 94,058 rows with a "
                    "non-blank plasmid cell.", "source audit 2026-12-05", touches_labels_or_splits=True)
    record_decision("D-ABSENT-ROW", "REQ-DATA-002", None,
                    "design row without a count row (864; 599 in pair states) = zero reads, source_missing=True",
                    "Same outer-join semantics as blank cells; kept distinguishable through parsing and QC.",
                    "source audit 2026-12-05", touches_labels_or_splits=True)
    print(json.dumps({"build_id": bid, "status": audit["status"], "inventory": audit["inventory"],
                      "paths": paths}, indent=2))
    return 0


def _paths(build_id: str):
    from .provenance import curated_dir, regmech_root
    return curated_dir(build_id), regmech_root()


def _group(a) -> int:
    import pandas as pd
    import yaml
    from . import grouping as G
    from .provenance import write_json
    cfg = yaml.safe_load(Path(a.config).read_text())
    cur, root = _paths(cfg["build_id"])
    fam = pd.read_parquet(cur / "families.parquet")
    tri = pd.read_parquet(cur / "triples.parquet")
    cons = pd.read_parquet(cur / "constructs.parquet")
    nodes = G.family_nodes(fam, tri, cons)
    hom_p = root / "grouping" / "homology_pairs.parquet"
    if not hom_p.exists():
        hom = G.homology_pairs(nodes)          # needs Biopython (env bm-brp)
        hom.to_parquet(hom_p, index=False)
    hom = pd.read_parquet(hom_p)
    nh = cfg["near_homology"]
    cid, edges, rep = G.build_groups(nodes, hom, nh["identity"], nh["coverage"])
    out = root / "grouping" / cfg["build_id"]
    out.mkdir(parents=True, exist_ok=True)
    comp = nodes[["family_id", "kind"]].copy()
    comp["component_id"] = comp["family_id"].map(cid)
    comp.to_parquet(out / "components.parquet", index=False)
    edges.to_parquet(out / "edges.parquet", index=False)
    # 80/80 homolog partners (sensitivity flag only)
    h80 = hom[(hom["identity"] >= 0.80) & (hom["coverage"] >= 0.80)][["family_a", "family_b", "identity", "coverage"]]
    h80.to_parquet(out / "homology80_pairs.parquet", index=False)
    rep["homology_pairs_sha256"] = __import__("hashlib").sha256(hom_p.read_bytes()).hexdigest()
    write_json(out / "grouping_report.json", rep)
    print(json.dumps({"out": str(out), "final": rep["final"]}, indent=2))
    return 0


def _split(a) -> int:
    import pandas as pd
    import yaml
    from . import splits as S
    from .provenance import write_json
    cfg = yaml.safe_load(Path(a.config).read_text())
    cur, root = _paths(cfg["build_id"])
    gdir = root / "grouping" / cfg["build_id"]
    comp = pd.read_parquet(gdir / "components.parquet")
    edges = pd.read_parquet(gdir / "edges.parquet")
    fam = pd.read_parquet(cur / "families.parquet")
    lab = dict(zip(fam["family_id"], fam["pair_key"]))
    nodes = comp.copy()
    nodes["label"] = [lab.get(f, "triple") for f in nodes["family_id"]]
    nodes["pair_key"] = nodes["label"]
    cid = dict(zip(comp["family_id"], comp["component_id"]))
    out = root / "splits" / cfg["split_id"]
    out.mkdir(parents=True, exist_ok=True)
    if cfg["split_id"].startswith("region_holdout"):
        fr = cfg["fractions"]
        assign = S.region_holdout(nodes, cid, (fr["train"], fr["dev"], fr["eval"]), seed=cfg["seed"])
        h80 = pd.read_parquet(gdir / "homology80_pairs.parquet")
        sp = dict(zip(assign["family_id"], assign["split"]))
        flag = set()
        for x, y in zip(h80["family_a"], h80["family_b"]):
            if sp.get(x) != sp.get(y):
                flag.update([x, y])
        assign["homology80_cross_split"] = assign["family_id"].isin(flag)
        extra = {"homology80_cross_split_families": int(assign["homology80_cross_split"].sum())}
    else:
        assign = S.pair_holdout(nodes[nodes["kind"] == "pair"], cid, n_heldout=cfg["n_heldout_labels"],
                                seed=cfg["seed"])
        extra = {"heldout_labels": assign.attrs.get("heldout_labels"),
                 "eligible_labels": assign.attrs.get("eligible_labels"),
                 "purged_families": int((assign["split"] == "purged").sum())}
    h = S.manifest_hash(assign, cfg)
    assign.to_parquet(out / "assignments.parquet", index=False)
    rep = {"schema_version": "regmech.split_manifest.v1", "split_id": cfg["split_id"], "split_hash": h,
           "config": cfg, **S.split_report(assign, edges), **extra}
    write_json(out / "manifest.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "config"}, indent=2, default=str))
    return 0


def _measure(a) -> int:
    from .measure import build_measurements
    rep = build_measurements(a.build_id, split_id=a.split_id, n_boot=a.n_boot)
    print(json.dumps({k: rep[k] for k in ("bounded_loss", "endpoint_counts", "replicates_included")}, indent=2))
    return 0


def _decisions(a) -> int:
    from .decisions import record_all
    print(json.dumps([d["decision_id"] for d in record_all()]))
    return 0


def _tasks_build(a) -> int:
    from .contracts import ContractError
    from .harbor_export import ReleaseConflictError
    from .release import build_release
    try:
        res = build_release(a.release, out_root=Path(a.out_root) if a.out_root else None)
    except ReleaseConflictError as e:
        print(f"CONFLICT: {e}", file=sys.stderr)
        return EXIT_CONFLICT
    except ContractError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return EXIT_GATE
    print(json.dumps(res, indent=1, default=str))
    return 0


def _tasks_verify(a) -> int:
    from .harbor_export import verify_release
    print(json.dumps(verify_release(Path(a.release_dir)), indent=1))
    return 0


def _jobs_render(a) -> int:
    from .planner import render_plan
    m = render_plan(a.plan, run_id=a.run_id)
    print(json.dumps({k: m[k] for k in ("run_id", "n_expected", "n_unsupported", "jobs_dir")}, indent=1))
    for j in m["jobs"]:
        print(f"  {j['job']}: model={j['model']} chunk={j['chunk']} conditions={len(j['conditions'])}")
    return 0


def _collect(a) -> int:
    from .collect import collect_run
    print(json.dumps(collect_run(a.run)["summary"], indent=1))
    return 0


def _smoke_gate(a) -> int:
    from .smoke import smoke_gate
    res = smoke_gate(a.run, real=a.real)
    print(json.dumps(res, indent=1))
    return 0 if res["passed"] else EXIT_GATE


def _evo2_export(a) -> int:
    """All pair-state inserts (every split: sequences carry no targets) -> <out>/_meta/sequences.jsonl for
    slurm/evo2_cache.sbatch (official path into evo2_cache_te). Pass the _meta dir explicitly to the sbatch."""
    import hashlib
    import pandas as pd
    from dnaharness import config
    root = Path(config.path("root")) / "bm" / "regmech"
    fam = pd.read_parquet(root / "curated" / a.build_id / "families.parquet")
    out = Path(a.out) if a.out else root / "step0" / "evo2_inserts" / "_meta"
    out.mkdir(parents=True, exist_ok=True)
    seen = {}
    for s in ("00", "10", "01", "11"):
        for seq in fam[f"insert_{s}"]:
            seq = seq.upper()
            seen.setdefault(hashlib.sha256(seq.encode()).hexdigest(), seq)
    if a.controlled:      # synthetic C constructs of the released splits (dev, eval; inputs only, no labels)
        from .controlled_episodes import load_split
        for split in ("dev", "eval"):
            for ep in load_split(split, a.controlled):
                for c in ep["constructs"]:
                    seen.setdefault(hashlib.sha256(c["dna"].encode()).hexdigest(), c["dna"])
    with open(out / "sequences.jsonl", "w") as fh:
        for sha in sorted(seen):
            fh.write(json.dumps({"sha": sha, "seq": seen[sha]}) + "\n")
    print(json.dumps({"meta_dir": str(out), "n_sequences": len(seen)}))
    return 0


def _freeze(a) -> int:
    from .contracts import ContractError
    from .freeze import freeze
    try:
        rec = freeze(a.release, a.freeze_list)
    except ContractError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return EXIT_GATE
    print(json.dumps({k: rec[k] for k in ("release", "frozen_at", "merkle_sha256", "n_tasks", "g9")}, indent=1))
    return 0


def _preflight(a) -> int:
    from .freeze import preflight
    res = preflight(a.plan)
    print(json.dumps(res, indent=1))
    return 0 if res["passed"] else EXIT_GATE


def _agree(a) -> int:
    from .agree import agree
    res = agree(a.harbor_run, a.batch_run)
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["passed"] else EXIT_GATE


def _retry(a) -> int:
    from .retry import retry_infra
    print(json.dumps(retry_infra(a.run, include_timeout=a.include_timeout, dry_run=a.dry_run), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="regmech", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    src = sub.add_parser("source")
    ssub = src.add_subparsers(dest="sub", required=True)
    d = ssub.add_parser("download")
    d.add_argument("--verify-only", action="store_true")
    d.set_defaults(fn=_source_download)
    au = ssub.add_parser("audit")
    au.set_defaults(fn=_source_audit)
    g = sub.add_parser("group")
    g.add_argument("--config", default="configs/regmech/splits_region_v1.yaml")
    g.set_defaults(fn=_group)
    sp = sub.add_parser("split")
    sp.add_argument("--config", default="configs/regmech/splits_region_v1.yaml")
    sp.set_defaults(fn=_split)
    me = sub.add_parser("measure")
    me.add_argument("--build-id", default="kim2021_v1_9708bbe971")
    me.add_argument("--split-id", default="region_holdout_v1")
    me.add_argument("--n-boot", type=int, default=2000)
    me.set_defaults(fn=_measure)
    de = sub.add_parser("decisions")
    de.add_argument("action", choices=["record"])
    de.set_defaults(fn=_decisions)
    tk = sub.add_parser("tasks")
    tsub = tk.add_subparsers(dest="sub", required=True)
    tb = tsub.add_parser("build")
    tb.add_argument("--release", required=True, help="a key of configs/regmech/release.yaml (smoke_v1 | pilot_v1 | eval_v1)")
    tb.add_argument("--out-root", default=None)
    tb.set_defaults(fn=_tasks_build)
    tv = tsub.add_parser("verify")
    tv.add_argument("release_dir")
    tv.set_defaults(fn=_tasks_verify)
    jb = sub.add_parser("jobs")
    jsub = jb.add_subparsers(dest="sub", required=True)
    jr = jsub.add_parser("render")
    jr.add_argument("--plan", required=True)
    jr.add_argument("--run-id", default=None)
    jr.set_defaults(fn=_jobs_render)
    co = sub.add_parser("collect")
    co.add_argument("--run", required=True)
    co.set_defaults(fn=_collect)
    fz = sub.add_parser("freeze", help="make an eval release immutable + write the freeze record (M3)")
    fz.add_argument("--release", required=True, help="<family>/<release>, e.g. bm-regmech/eval_v1")
    fz.add_argument("--freeze-list", required=True)
    fz.set_defaults(fn=_freeze)
    pf = sub.add_parser("preflight", help="STOP checks before an eval plan's allocations are submitted")
    pf.add_argument("--plan", required=True)
    pf.set_defaults(fn=_preflight)
    sg = sub.add_parser("smoke-gate")
    sg.add_argument("--run", required=True)
    sg.add_argument("--real", action="store_true", help="real checkpoints: parse failures are reported, not fatal")
    sg.set_defaults(fn=_smoke_gate)
    ev = sub.add_parser("evo2")
    evs = ev.add_subparsers(dest="sub", required=True)
    ex = evs.add_parser("export")
    ex.add_argument("--build-id", default="kim2021_v1_9708bbe971")
    ex.add_argument("--out", default=None)
    ex.add_argument("--controlled", default=None, help="also export this controlled corpus's dev/eval constructs")
    ex.set_defaults(fn=_evo2_export)
    ag = sub.add_parser("agree", help="Harbor-vs-batch agreement on render / fingerprint / seed / decoding")
    ag.add_argument("--harbor-run", required=True)
    ag.add_argument("--batch-run", required=True)
    ag.set_defaults(fn=_agree)
    rt = sub.add_parser("retry", help="infra-only retry: archive environment/server-error trials, then resume")
    rt.add_argument("--run", required=True)
    rt.add_argument("--infra-only", action="store_true", default=True, help="the only mode (kept explicit)")
    rt.add_argument("--include-timeout", action="store_true")
    rt.add_argument("--dry-run", action="store_true")
    rt.set_defaults(fn=_retry)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
