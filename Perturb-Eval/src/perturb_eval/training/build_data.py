"""Build the adapted-C2S example files for one split profile (CPU, pe-orch; DR-024).

    python -m perturb_eval.training.build_data --profile G02 [--root R] [--workers 8] [--limit-arms N]

Order of operations (leakage-critical):
1. numeric env check (DR-017) and the private-read guard over every private root (outcomes, labels, gold, releases,
   PerturbQA label CSVs): this step can only read canonical single cells, construct tables, split assignments,
   lineage graphs, the label-free legacy row index and the public control assets;
2. selection (``select``) from metadata only, then the metadata leakage check (L1-L5): a violation writes the
   incident record and exits 3 BEFORE any cell is read;
3. cells are read for the selected train arms, the dev early-stopping subset and their matched controls only
   (purpose ``fit_train`` for every path), with every row range recorded;
4. the read check (L6) and the control-path check (the full matched-control pool through this module's arithmetic
   must reproduce the public control asset's ``mean_tp10k`` bit for bit, i.e. the inference control sentence);
5. ``train.jsonl.gz``, ``dev.jsonl.gz`` (canonical, sorted by example id), ``sanity_dev.jsonl`` (full-arm dev
   sentences for the 32 sanity arms), ``manifest.json`` and ``leakage_check.json`` under
   ``$PE/models/adapted/_data/<data version>/<profile>/``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import PKG_ROOT, resolve_root
from .config import config_sha256, data_dir, load_config, write_json_atomic


def _salted(items, key, salt: str):
    return sorted(items, key=lambda it: hashlib.sha256(f"{salt}\x1f{key(it)}".encode()).hexdigest())


# ------------------------------------------------------------------------------------------- per-context worker

_CTX: dict[tuple, Any] = {}


class _Context:
    """One (store, context): universe, matched-control cells (z, as the public assets), symbols."""

    def __init__(self, root: Path, sid: str, stem: str, context_key: str):
        import pandas as pd

        from ..access import check_path
        from ..data.build import file_specs, store_path
        from ..data.csr_store import CSRStore
        from ..data.hgnc import HGNC
        from ..data.outcomes import ContextControls, context_inputs
        from ..schemas.enums import Purpose

        fmt = next(f for s, fn, _m, f in file_specs([sid]) if store_path(root, s, fn).name == stem)
        sp = check_path(Path(root) / "canonical" / sid / stem, Purpose.fit_train)
        tabs = check_path(Path(root) / "canonical" / sid / "_tables", Purpose.fit_train)
        self.store = CSRStore(sp)
        cons = pd.read_parquet(tabs / f"{stem}.constructs.parquet")
        feats = pd.read_parquet(tabs / f"{stem}.features.parquet")
        self.cons = cons[cons.context_key == context_key].reset_index(drop=True)
        self.ids, self.proj, self.lib = context_inputs(self.store, feats, fmt)
        hgnc = HGNC(check_path(Path(root) / "raw" / "REF_HGNC" / "hgnc_complete_set.txt", Purpose.fit_train))
        self.symbols = np.array([(hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None) or "" for h in self.ids])
        self.cc = ContextControls(self.store, self.cons, fmt, self.proj, self.lib)  # control rows only
        self.ctrl_ranges = [(int(a), int(b)) for a, b in zip(self.cons.start[self.cons.is_control],
                                                              self.cons.stop[self.cons.is_control])]
        self.sid, self.stem, self.context_key = sid, stem, context_key

    def pool(self, group: str) -> np.ndarray:
        """Positions (into cc.z / cc.idx) of the arm's matched controls: the context, or its plates."""
        if not group:
            return np.arange(self.cc.z.shape[0])
        return np.flatnonzero(np.isin(self.cc.plate, group.split("+")))

    def arm_z(self, start: int, stop: int) -> np.ndarray:
        from ..data.outcomes import z_rows

        return z_rows(self.store, start, stop, self.proj, self.lib)


def _context(root: Path, sid: str, stem: str, ctx: str) -> _Context:
    key = (str(root), sid, stem, ctx)
    if key not in _CTX:
        _CTX.clear()
        _CTX[key] = _Context(root, sid, stem, ctx)
    return _CTX[key]


def _work(task: dict[str, Any]) -> dict[str, Any]:
    """One shard (runs in a worker process): examples for a chunk of arms of ONE context, or the control-path check
    of one context. Written atomically to ``task["shard"]``; an existing shard is never recomputed."""
    if task["kind"] == "asset":
        probs = _asset_check(Path(task["root"]), task["version"], task["sid"], task["stem"], task["context_key"],
                             task["groups"])
        c = _context(Path(task["root"]), task["sid"], task["stem"], task["context_key"])
        res = {"kind": "asset", "ctx": [task["sid"], task["stem"], task["context_key"]], "problems": probs,
               "reads": [[c.sid, c.stem, "control", a0, b0] for a0, b0 in c.ctrl_ranges if b0 > a0],
               "ctrl_ranges": c.ctrl_ranges}
    else:
        res = _examples(task)
    shard = Path(task["shard"])
    tmp = shard.with_name(f".{shard.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(json.dumps(res, sort_keys=True).encode())
    os.replace(tmp, shard)
    return {"shard": shard.name, "kind": res["kind"], "n": len(res.get("recs", []))}


def _examples(task: dict[str, Any]) -> dict[str, Any]:
    from ..tasks.assets import control_handle
    from . import examples as ex
    from .leakage import ReadLedger
    from .select import ArmRef

    root, cfg, prof = Path(task["root"]), task["cfg"], task["profile"]
    d = cfg["data"]
    c = _context(root, task["sid"], task["stem"], task["context_key"])
    ledger = ReadLedger()
    for a0, b0 in c.ctrl_ranges:  # ContextControls read every control construct of the context
        ledger.add_range(c.sid, c.stem, "control", a0, b0)
    recs: list[dict[str, Any]] = []
    sanity: list[dict[str, Any]] = []
    phrases = task["phrases"]
    for job in task["arms"]:
        a = ArmRef(**{**job["arm"], "targets": tuple(job["arm"]["targets"])})
        pool = c.pool(a.control_group)
        if len(pool) == 0:
            raise RuntimeError(f"{a.node}: empty matched-control pool")
        za = c.arm_z(a.start, a.stop)
        ledger.add_range(a.source_id, a.stem, "treated", a.start, a.stop)
        handle = control_handle(a.source_id, a.stem, a.context_key, a.control_group)
        for part, r in job["draws"]:
            rng, seed_hex = ex.rng_for(d["seed_salt"], prof, a.node, r)
            ci, pi = ex.draw_subsets(rng, len(pool), za.shape[0], d["control_cells"], d["perturbed_fraction"])
            rows = pool[ci]  # subsets of the context's control cells, all read once above (ctrl_ranges)
            assert np.all(np.isin(c.cc.idx[rows], c.cc.idx[pool]))
            cs = ex.sentence(c.symbols, ex.pseudobulk_mean_tp10k(c.cc.z[rows]), d["top_genes"])
            ts = ex.sentence(c.symbols, ex.pseudobulk_mean_tp10k(za[pi]), d["top_genes"])
            recs.append(ex.make_record(prof, part, a, r, seed_hex, phrases[a.node], cs, ts, len(pool), len(ci),
                                       len(pi), handle))
        if job.get("sanity"):
            sanity.append({"node": a.node, "condition_id": a.condition_id, "phrase": phrases[a.node],
                           "control_handle": handle, "n_arm_cells": int(za.shape[0]),
                           "truth_genes": " ".join(ex.sentence(c.symbols, ex.pseudobulk_mean_tp10k(za),
                                                               d["top_genes"])),
                           "source_id": a.source_id, "store": a.stem, "context_key": a.context_key})
    return {"kind": "examples", "recs": recs, "sanity": sanity, "reads": [list(x) for x in ledger.reads],
            "ctx": [task["sid"], task["stem"], task["context_key"]], "ctrl_ranges": c.ctrl_ranges}


def _asset_check(root: Path, version: str, sid: str, stem: str, ctx: str, groups: list[str]) -> list[str]:
    """The full matched-control pool through ``examples`` arithmetic == the public asset (inference input)."""
    from ..tasks.assets import control_handle
    from . import examples as ex

    c = _context(root, sid, stem, ctx)
    out = []
    adir = root / "derived" / "public_assets" / version / "controls"
    idx = json.loads((adir / "index.json").read_text())
    for g in groups:
        h = control_handle(sid, stem, ctx, g)
        if h not in idx:
            out.append(f"{sid}/{stem}/{ctx}/{g or '-'}: no public control asset {h}")
            continue
        z = np.load(adir / idx[h]["path"], allow_pickle=False)
        mine = ex.pseudobulk_mean_tp10k(c.cc.z[c.pool(g)])
        same = (np.array_equal(z["mean_tp10k"], mine) and list(z["hgnc_ids"]) == list(c.ids)
                and [str(s) for s in z["symbols"]] == [str(s) for s in c.symbols])
        if not same:
            out.append(f"{h}: full-pool pseudobulk differs from the public asset (training control path != inference)")
    return out


# ------------------------------------------------------------------------------------------- driver

EXIT_INCOMPLETE = 75
CHUNK_EXAMPLES = 600  # draws per shard (~2-3 CPU-min)
GRACE_S = 240  # after the launch budget: let running shards finish this long, then terminate


def _context_caps(root: Path, ctxs: set[tuple[str, str, str]], workers: int, mem_budget_gb: float
                  ) -> dict[tuple[str, str, str], int]:
    """Max concurrent workers per context so the dense control matrices fit: a worker holding a context keeps
    n_control x n_features float32 plus transient float64 copies (estimate: 20 bytes per control-cell feature)."""
    import pandas as pd

    caps = {}
    for sid, stem, ctx in sorted(ctxs):
        tabs = Path(root) / "canonical" / sid / "_tables"
        c = pd.read_parquet(tabs / f"{stem}.constructs.parquet", columns=["context_key", "is_control", "start", "stop"])
        c = c[(c.context_key == ctx) & c.is_control]
        n_ctrl = int((c.stop - c.start).sum())
        n_feat = len(pd.read_parquet(tabs / f"{stem}.features.parquet", columns=None).index)
        est_gb = max(n_ctrl * n_feat * 20 / 2**30, 0.5)
        caps[(sid, stem, ctx)] = int(max(1, min(workers, mem_budget_gb // est_gb)))
    return caps


def _run(todo: list[dict[str, Any]], workers: int, deadline: float | None, caps: dict, t0: float) -> None:
    """Run shard tasks in a fork pool, at most caps[context] at once per context; exit 75 at the deadline."""
    import multiprocessing as mp

    key = lambda t: (t["sid"], t["stem"], t["context_key"])  # noqa: E731
    pending = list(todo)
    running: dict[Any, dict[str, Any]] = {}
    busy: Counter = Counter()
    done = 0
    pool = mp.get_context("fork").Pool(max(1, workers))
    try:
        while pending or running:
            while len(running) < workers and (deadline is None or time.time() < deadline):
                i = next((j for j, t in enumerate(pending) if busy[key(t)] < caps[key(t)]), None)
                if i is None:
                    break
                t = pending.pop(i)
                busy[key(t)] += 1
                running[pool.apply_async(_work, (t,))] = t
            late = deadline is not None and time.time() > deadline
            if late and (not running or time.time() > deadline + GRACE_S):
                print(f"[build_data] deadline: {done}/{len(todo)} shards this run ({len(running)} abandoned); "
                      f"rerun to continue", flush=True)
                pool.terminate()
                raise SystemExit(EXIT_INCOMPLETE)
            ready = [r for r in running if r.ready()]
            for r in ready:
                t = running.pop(r)
                busy[key(t)] -= 1
                res = r.get()  # re-raises a worker error
                done += 1
                print(f"[build_data] shard {done}/{len(todo)} {res['kind']} +{res['n']} {t['stem']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if not ready:
                time.sleep(0.5)
        pool.close()
        pool.join()
    finally:
        pool.terminate()


def build(profile: str, root: Path, workers: int, limit_arms: int | None, out: Path | None = None,
          deadline: float | None = None, mem_budget_gb: float = 64.0) -> dict[str, Any]:
    from ..access import forbid_private_reads
    from ..data.hgnc import HGNC
    from ..determinism import require
    from ..tasks.build import private_roots
    from . import examples as ex
    from .leakage import ReadLedger, check_reads, check_selection, write_incident
    from .select import material_components, select, target_components

    t0 = time.time()
    numerics = require()
    forbid_private_reads(private_roots(root))
    cfg = load_config()
    d = cfg["data"]
    v = cfg["split_version"]
    out = out or data_dir(root, profile, cfg)
    sel = select(profile, root, cfg)
    tcomp, mcomp = target_components(root), material_components(root)
    hgnc = HGNC(root / "raw" / "REF_HGNC" / "hgnc_complete_set.txt")
    sym = lambda h: hgnc.by_id[h]["symbol"] if h in hgnc.by_id else None  # noqa: E731
    phrases, skipped = {}, Counter()
    for a in sel.train + sel.dev:
        p = ex.phrase_for(a, sym)
        if p is None:
            skipped[f"unsupported_phrase:{a.modality}"] += 1
        phrases[a.node] = p
    train = [a for a in sel.train if phrases[a.node]]
    dev_pool = _salted([a for a in sel.dev if phrases[a.node]], lambda a: a.node, d["dev_salt"])
    if limit_arms:
        train = _salted(train, lambda a: a.node, d["seed_salt"])[:limit_arms]
    dev_used = dev_pool[:d["dev_eval_arms"]]
    sanity_nodes = {a.node for a in dev_used[:d["sanity_arms"]]}
    viol = check_selection(sel, dev_used, tcomp, mcomp)
    sel.train = train
    ctxinfo = {"profile": profile, "stage": "metadata (before any cell read)", "n_train": len(train),
               "n_dev_used": len(dev_used)}
    if viol:
        p = write_incident(PKG_ROOT, profile, viol, ctxinfo)
        print(f"[build_data] HARD STOP: {len(viol)} leakage violation(s); incident {p}", file=sys.stderr)
        raise SystemExit(3)
    print(f"[build_data] {profile}: {len(train)} train arms, {len(dev_used)}/{len(dev_pool)} dev arms; "
          f"metadata leakage check passed", flush=True)
    # ---- shards: chunks of arms per context (cells read only for these arms + matched controls)
    R = int(d["train_resamples"][profile])
    by_ctx: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    groups: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for a in train:
        by_ctx[(a.source_id, a.stem, a.context_key)].append({"arm": a.to_dict(), "draws": [("train", r) for r in
                                                                                             range(R)]})
        groups[(a.source_id, a.stem, a.context_key)].add(a.control_group)
    for a in dev_used:
        by_ctx[(a.source_id, a.stem, a.context_key)].append({"arm": a.to_dict(), "draws": [("dev", 0)],
                                                             "sanity": a.node in sanity_nodes})
        groups[(a.source_id, a.stem, a.context_key)].add(a.control_group)
    sel_digest = hashlib.sha256(json.dumps({"cfg": config_sha256(), "limit": limit_arms, "arms": sorted(
        (j["arm"]["node"], j["arm"]["condition_id"], j["draws"]) for js in by_ctx.values() for j in js)},
        sort_keys=True, default=list).encode()).hexdigest()
    shard_dir = out / "_shards" / sel_digest[:16]
    shard_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for (sid, stem, ctx), jobs in sorted(by_ctx.items()):
        per = max(1, CHUNK_EXAMPLES // max(len(j["draws"]) for j in jobs))
        for k in range(0, len(jobs), per):
            ch = jobs[k:k + per]
            key = hashlib.sha256(json.dumps([sid, stem, ctx, [j["arm"]["node"] for j in ch]]).encode()).hexdigest()
            tasks.append({"kind": "examples", "root": str(root), "cfg": cfg, "profile": profile, "sid": sid,
                          "stem": stem, "context_key": ctx, "arms": ch, "shard": str(shard_dir / f"ex-{key[:24]}.json.gz"),
                          "phrases": {j["arm"]["node"]: phrases[j["arm"]["node"]] for j in ch}})
        key = hashlib.sha256(json.dumps([sid, stem, ctx, sorted(groups[(sid, stem, ctx)])]).encode()).hexdigest()
        tasks.append({"kind": "asset", "root": str(root), "version": v, "sid": sid, "stem": stem, "context_key": ctx,
                      "groups": sorted(groups[(sid, stem, ctx)]), "shard": str(shard_dir / f"as-{key[:24]}.json.gz"),
                      "arms": []})
    todo = [t for t in tasks if not Path(t["shard"]).exists()]
    todo.sort(key=lambda t: (t["sid"], t["stem"], t["context_key"], t["kind"]))  # context-major: worker cache hits
    print(f"[build_data] {len(tasks)} shards ({len(tasks) - len(todo)} done) in {shard_dir}", flush=True)
    if todo:
        caps = _context_caps(root, {(t["sid"], t["stem"], t["context_key"]) for t in todo}, workers, mem_budget_gb)
        print(f"[build_data] per-context worker caps: {caps}", flush=True)
        _run(todo, workers, deadline, caps, t0)
    # ---- assemble
    recs, sanity, ledger, ctrl_rows, asset_problems = [], [], ReadLedger(), {}, []
    for t in tasks:
        with gzip.open(t["shard"], "rb") as gz:
            res = json.loads(gz.read())
        ledger.reads += [tuple(x) for x in res.get("reads", [])]
        if "ctrl_ranges" in res:
            ctrl_rows[tuple(res["ctx"])] = [tuple(x) for x in res["ctrl_ranges"]]
        if res["kind"] == "asset":
            asset_problems += res["problems"]
            continue
        recs += res["recs"]
        sanity += res["sanity"]
    read_viol = check_reads(ledger, sel, train + dev_used, ctrl_rows)
    if read_viol:
        p = write_incident(PKG_ROOT, profile, read_viol, {**ctxinfo, "stage": "after cell reads (L6)"})
        print(f"[build_data] HARD STOP: {len(read_viol)} read violation(s); incident {p}", file=sys.stderr)
        raise SystemExit(3)
    if asset_problems:
        print("[build_data] control path differs from the public assets:\n  " + "\n  ".join(asset_problems[:20]),
              file=sys.stderr)
        raise SystemExit(2)
    # ---- write
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for part in ("train", "dev"):
        rs = sorted((r for r in recs if r["partition"] == part), key=lambda r: r["example_id"])
        if len({r["example_id"] for r in rs}) != len(rs):
            raise RuntimeError(f"duplicate example ids in {part}")
        raw = ex.canonical_bytes(rs)
        dest = out / f"{part}.jsonl.gz"
        tmp = out / f".{part}.jsonl.gz.tmp"
        with open(tmp, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
            gz.write(raw)
        os.replace(tmp, dest)
        files[part] = {"path": dest.name, "n_examples": len(rs), "examples_sha256": hashlib.sha256(raw).hexdigest(),
                       "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                       "n_arms": len({r["node"] for r in rs})}
    sanity.sort(key=lambda s: s["node"])
    sraw = b"".join(ex.canonical_line(s) for s in sanity)
    (out / "sanity_dev.jsonl").write_bytes(sraw)
    files["sanity_dev"] = {"path": "sanity_dev.jsonl", "n_arms": len(sanity),
                           "file_sha256": hashlib.sha256(sraw).hexdigest()}
    arms_tab: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in recs:
        e = arms_tab[r["node"]]
        e.setdefault("partition", r["partition"])
        e.setdefault("condition_id", r["condition_id"])
        e.setdefault("source_id", r["source_id"])
        e.setdefault("store", r["store"])
        e["n_arm_cells"] = r["n_arm_cells"]
        e["n_control_pool"] = r["n_control_pool"]
        e.setdefault("draws", []).append({"resample": r["resample"], "seed": r["seed"],
                                          "n_control_cells": r["n_control_cells"],
                                          "n_perturbed_cells": r["n_perturbed_cells"]})
    for e in arms_tab.values():
        e["draws"].sort(key=lambda x: x["resample"])
    check = {"profile": profile, "passed": True, "metadata_violations": [], "read_violations": [],
             "checks": ["L1 partition (SupportPolicy fit/select)", "L2 not a test node", "L3 target component / "
                        "unresolved symbol not held out", "L4 hardened material lineage", "L5 train/dev target-disjoint",
                        "L6 rows read within selected arms and matched controls, none in held-out conditions"],
             "n_train_arms": len(train), "n_dev_arms": len(dev_used), "n_test_nodes": len(sel.test_nodes),
             "n_held_out_target_components": len(sel.test_target_components),
             "n_held_out_lineage_nodes": len(sel.test_lineage_nodes), "n_read_ranges": len(ledger.reads),
             "control_asset_path_identical": True, "selection_rule": sel.rule}
    chk_sha = write_json_atomic(out / "leakage_check.json", check)
    by_src = Counter((r["partition"], r["source_id"]) for r in recs)
    ex_sha = {k: files[k]["examples_sha256"] for k in ("train", "dev")}
    man = {"schema_version": "1.0.0", "data_version": d["version"], "profile": profile, "split_version": v,
           "decision": "DR-024", "config_sha256": config_sha256(), "selection": {
               "rule": sel.rule, "excluded": sel.excluded, "skipped_phrase": dict(skipped), "meta": sel.meta,
               "n_train_arms": len(train), "n_dev_pool": len(dev_pool), "n_dev_used": len(dev_used),
               "limit_arms": limit_arms, "selection_digest": sel_digest},
           "files": files, "examples_sha256": ex_sha,
           "data_sha256": hashlib.sha256(json.dumps(ex_sha, sort_keys=True).encode()).hexdigest(),
           "by_partition_source": {f"{p}/{s}": n for (p, s), n in sorted(by_src.items())},
           "arms": dict(sorted(arms_tab.items())), "leakage_check_sha256": chk_sha,
           "reads_sha256": hashlib.sha256(json.dumps(ledger.to_list()).encode()).hexdigest(),
           "params": {"top_genes": d["top_genes"], "train_resamples": R, "control_cells": d["control_cells"],
                      "perturbed_fraction": d["perturbed_fraction"], "dev_eval_arms": d["dev_eval_arms"],
                      "sanity_arms": d["sanity_arms"], "seed_salt": d["seed_salt"], "dev_salt": d["dev_salt"]},
           "numerics": numerics.get("env"), "wall_s_last_run": round(time.time() - t0, 1)}
    write_json_atomic(out / "manifest.json", man)
    return {k: man[k] for k in ("profile", "data_sha256", "examples_sha256", "by_partition_source")} | {
        "n_train": files["train"]["n_examples"], "n_dev": files["dev"]["n_examples"], "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["G00", "G02"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--limit-arms", type=int, default=None, help="smoke: first N train arms (salted order)")
    ap.add_argument("--out", default=None, help="smoke: alternative output directory")
    ap.add_argument("--time-budget-s", type=float, default=None,
                    help="stop launching shards after this many seconds, let running ones finish (grace 240 s), exit 75; "
                         "a rerun resumes from the written shards")
    ap.add_argument("--mem-budget-gb", type=float, default=None,
                    help="memory for context matrices (default 0.6 x SLURM_MEM_PER_NODE)")
    a = ap.parse_args(argv)
    root = resolve_root(a.root)
    dl = time.time() + a.time_budget_s if a.time_budget_s else None
    mem = a.mem_budget_gb or 0.6 * float(os.environ.get("SLURM_MEM_PER_NODE", "65536")) / 1024
    rep = build(a.profile, root, a.workers, a.limit_arms, Path(a.out) if a.out else None, dl, mem)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
