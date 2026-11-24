"""Evo2 score tool (VEP Stage 5): zero-shot Evo2-1B likelihood scores for a trial's OWN reference -> variant pair.

The tool is label-free: Evo2's log-likelihood ratio of the variant window against the reference window, plus its
percentile among the source's train_pool variants (unlabelled reference distribution). No learned predictor is
involved, so it is a foundation-model tool, reported under separate `*_fm` arm keys (runtime/seqtools stays
free of learned components).

Scores are precomputed host-side from the official TE-FP8 Evo2 features (serving/evo2_vep.py with
--engine official; <root>/evo2_vep_te), with the same definitions as the G1 baselines (analysis/vep_baselines):
  llr_local   LL over [site, site + edit + 100) of the variant minus the same span of the reference
              (indel-aware: shifted by the edit; upstream is identical under a causal model)
  llr_window  LL(variant window) - LL(reference window), 2,048 bp

The gateway (`--fm-scores`) answers POST /t/{token}/fm/v1/evo2_score for trials registered with fm=true. The
trial's task (its registered episode id = Harbor task name) fixes the pair: the sandbox cannot choose what is
scored, and it cannot score another trial's sequences. Identical windows (revert_ref) score exactly 0; a task
without DNA (no_dna) gets HTTP 404.

    python -m dnaharness.serving.evo2_score build                      # serve env, CPU, ~2 min
    python -m dnaharness.serving.evo2_score show vep-00c6344280bd      # look one task up
"""
from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dnaharness import config
from dnaharness.runtime import prompts

TOOL_NAME = "evo2_score"
TOOL_DESCRIPTION = prompts.EVO2_TOOL_DESCRIPTION      # the sandbox runtime ships runtime/ only
KEYS = ("llr_local", "llr_window")


class ScoreError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


def default_table() -> Path:
    return config.path("root") / "evo2_vep_te" / "scores.parquet"


def build(features: Path, out: Path) -> dict:
    """Score every manifest row (all roles) from the Evo2 feature shards; write a parquet + its build json."""
    import pandas as pd

    from dnaharness.analysis.vep_baselines import evo2_scores, load_evo2

    marker = Path(features) / "_mode.json"       # written by serving/evo2_cache.check_cache_mode
    mode = json.loads(marker.read_text())["mode"] if marker.exists() else None
    if mode != "official":
        raise SystemExit(f"{features} holds {mode!r} features; the score tool uses the official TE-FP8 path only")
    man = pd.read_parquet(config.path("datasets") / "vep" / "_meta" / "manifest.parquet")
    E = load_evo2(features)
    sc, _, _ = evo2_scores(man, E)
    t = pd.DataFrame({"row_id": man.row_id, "source": man.source, "role": man.role, "ref_sha": man.ref_sha,
                      "var_sha": man.var_sha, "llr_local": sc.evo2_llr_aligned.to_numpy(float),
                      "llr_window": sc.evo2_llr_full.to_numpy(float)})
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out, index=False)
    info = {"features": str(features), "mode": mode, "n_rows": len(t),
            "by_source_role": {f"{s}/{r}": int(n) for (s, r), n in t.groupby(["source", "role"]).size().items()},
            "definitions": {"llr_local": "vep_baselines.evo2_llr_aligned (K=100)",
                            "llr_window": "vep_baselines.evo2_llr_full"}}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    return info


class ScoreTable:
    """task name -> the tool's answer for that task's own DNA pair."""

    def __init__(self, table: Path, meta_dirs: List[str]):
        import pandas as pd
        t = pd.read_parquet(table)
        info = json.loads(Path(table).with_suffix(".json").read_text())
        if info.get("mode") != "official":
            raise SystemExit(f"{table}: built from {info.get('mode')!r} features, expected official")
        self.pairs: Dict[Tuple[str, str], Tuple[float, float]] = {
            (r, v): (float(a), float(b)) for r, v, a, b in zip(t.ref_sha, t.var_sha, t.llr_local, t.llr_window)}
        ref = t[t.role == "train_pool"]
        self.reference: Dict[str, Dict[str, List[float]]] = {
            s: {k: sorted(g[k].astype(float).tolist()) for k in KEYS} for s, g in ref.groupby("source")}
        self.tasks: Dict[str, Tuple[str, List[str]]] = {}
        self.panels: Dict[str, Tuple[str, Dict[str, List[str]]]] = {}     # Stage 6: task -> (source, id -> shas)
        for d in meta_dirs:
            idx = Path(d) / "index.jsonl"
            if not idx.exists():
                continue
            for line in idx.read_text().splitlines():
                r = json.loads(line)
                if r.get("task") == "vep":
                    self.tasks[r["task_name"]] = (r["source"], list(r.get("dna_shas") or []))
                elif r.get("task") == "vep_panel":
                    self.panels[r["task_name"]] = (r["source"], {vid: list(v.get("dna_shas") or [])
                                                                 for vid, v in r["variants"].items()})

    @staticmethod
    def _pct(sorted_vals: List[float], x: float) -> float:
        return round(100.0 * bisect_left(sorted_vals, x) / len(sorted_vals), 1)

    def score(self, task_name: Optional[str], variant: Optional[str] = None) -> dict:
        """Single-variant task: `variant` is ignored. Panel task: `variant` must be one of the task's own ids."""
        if task_name in self.panels:
            source, by_id = self.panels[task_name]
            if not isinstance(variant, str) or variant not in by_id:
                raise ScoreError(404, f"unknown variant id {variant!r}; this panel's ids are {', '.join(sorted(by_id))}")
            return self._score(source, by_id[variant])
        if not task_name or task_name not in self.tasks:
            raise ScoreError(404, "no Evo2 score is available for this task")
        source, shas = self.tasks[task_name]
        return self._score(source, shas)

    def _score(self, source: str, shas: List[str]) -> dict:
        if len(shas) != 2:
            raise ScoreError(404, "this task has no DNA sequences to score")
        r, v = shas
        if r == v:
            vals = (0.0, 0.0)
        elif (r, v) in self.pairs:
            vals = self.pairs[(r, v)]
        else:
            raise ScoreError(404, "no Evo2 score is available for this task's sequences")
        out = {}
        for k, x in zip(KEYS, vals):
            out[k] = round(x, 3)
            out[f"{k}_percentile"] = self._pct(self.reference[source][k], x)
        return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--features", type=Path, default=None, help="default <root>/evo2_vep_te")
    b.add_argument("--out", type=Path, default=None, help="default <root>/evo2_vep_te/scores.parquet")
    s = sub.add_parser("show")
    s.add_argument("task_names", nargs="+")
    s.add_argument("--table", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(a.features or config.path("root") / "evo2_vep_te", a.out or default_table()), indent=2))
    else:
        metas = [str(config.path("datasets") / f / "_meta") for f in ("vep-indel", "vep-brca1", "vep-indel-dev",
                                                                       "vep-brca1-dev", "vep-smoke")]
        st = ScoreTable(a.table or default_table(), metas)
        for n in a.task_names:
            try:
                print(n, json.dumps(st.score(n)))
            except ScoreError as e:
                print(n, e.status, e.msg)


if __name__ == "__main__":
    main()
