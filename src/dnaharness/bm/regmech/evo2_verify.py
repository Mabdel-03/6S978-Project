"""Evo2 cache identity for a release (gate G6 cache_identity; plan D2):

  prep    pick a seeded sample of the release's DNA (half real inserts, half synthetic C constructs when present)
          -> <out>/_meta/sequences.jsonl, to recompute with slurm/evo2_cache.sbatch into a FRESH directory;
  verify  coverage: every handle sequence of the release is in the cache (per cache, per condition);
          identity: per sampled sequence, cosine(cached row, recomputed row) over positions -- mean and min --
          must reach official_cosine_min (configs/regmech/gates.yaml G6) for every sequence.

    python -m dnaharness.bm.regmech.evo2_verify prep --release bm-regmech-dev/pilot_v1 --out <dir>
    python -m dnaharness.bm.regmech.evo2_verify verify --release bm-regmech-dev/pilot_v1 --sample <dir> \\
        --recomputed <dir> --cache evo2_cache_te                                   (torch; envs/bm-brp)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[4]


def _release_dir(release: str) -> Path:
    from dnaharness import config
    fam, rel = release.split("/")
    return Path(config.path("datasets")) / fam / rel


def prep(release: str, out: str, n: int = 20, seed: int = 1729) -> dict:
    meta = _release_dir(release) / "_meta"
    pay = [json.loads(x) for x in (meta / "payload.jsonl").read_text().splitlines()]
    seqs = {json.loads(x)["sha"]: json.loads(x)["seq"] for x in (meta / "sequences.jsonl").read_text().splitlines()}
    synth = sorted({p["sha"] for p in pay if p["condition"].startswith("c_")})
    real = sorted({p["sha"] for p in pay} - set(synth))
    rg = random.Random(seed)
    k_s = min(len(synth), n // 2)
    pick = rg.sample(real, min(len(real), n - k_s)) + rg.sample(synth, k_s)
    d = Path(out) / "_meta"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "sequences.jsonl", "w") as fh:
        for sha in sorted(pick):
            fh.write(json.dumps({"sha": sha, "seq": seqs[sha]}) + "\n")
    return {"meta_dir": str(d), "n": len(pick), "n_synthetic": k_s}


def _cos_rows(a, b):
    import torch
    a, b = a.float(), b.float()
    if a.shape != b.shape:
        return None
    c = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return float(c.mean()), float(c.min())


def verify(release: str, sample: str, recomputed: str, cache: str, threshold: float = None) -> dict:
    import torch
    import yaml
    from dnaharness import config
    if threshold is None:
        g = yaml.safe_load((REPO / "configs" / "regmech" / "gates.yaml").read_text())
        threshold = float(g["G6"]["cache_identity"]["official_cosine_min"])
    cdir = Path(cache) if cache.startswith("/") else Path(config.path(cache))
    meta = _release_dir(release) / "_meta"
    pay = [json.loads(x) for x in (meta / "payload.jsonl").read_text().splitlines()]
    cov: Dict[str, List[int]] = {}
    for p in pay:
        c = cov.setdefault(p["condition"], [0, 0])
        c[0] += (cdir / f"{p['sha']}.pt").exists()
        c[1] += 1
    rows = []
    for x in (Path(sample) / "_meta" / "sequences.jsonl").read_text().splitlines():
        sha = json.loads(x)["sha"]
        a, b = cdir / f"{sha}.pt", Path(recomputed) / f"{sha}.pt"
        if not (a.exists() and b.exists()):
            rows.append({"sha": sha, "cached": a.exists(), "recomputed": b.exists(), "mean": None, "min": None})
            continue
        r = _cos_rows(torch.load(a, map_location="cpu"), torch.load(b, map_location="cpu"))
        rows.append({"sha": sha, "cached": True, "recomputed": True, "mean": r[0] if r else None,
                     "min": r[1] if r else None, "shape_match": r is not None})
    ok_rows = [r for r in rows if r["mean"] is not None]
    identity_ok = len(ok_rows) == len(rows) and all(r["mean"] >= threshold for r in ok_rows)
    coverage_ok = all(a == b for a, b in cov.values())
    return {"schema_version": "regmech.cache_identity.v1", "gate": "G6", "release": release, "cache": str(cdir),
            "threshold": threshold, "coverage": {k: f"{a}/{b}" for k, (a, b) in sorted(cov.items())},
            "coverage_ok": coverage_ok, "n_sample": len(rows), "identity_ok": identity_ok,
            "min_mean_cosine": min((r["mean"] for r in ok_rows), default=None),
            "min_row_cosine": min((r["min"] for r in ok_rows), default=None), "rows": rows,
            "passed": coverage_ok and identity_ok}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--release", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=20)
    v = sub.add_parser("verify")
    v.add_argument("--release", required=True)
    v.add_argument("--sample", required=True)
    v.add_argument("--recomputed", required=True)
    v.add_argument("--cache", default="evo2_cache_te")
    v.add_argument("--write", default=None, help="write the record to this json path")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        print(json.dumps(prep(a.release, a.out, a.n)))
        return 0
    res = verify(a.release, a.sample, a.recomputed, a.cache)
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
