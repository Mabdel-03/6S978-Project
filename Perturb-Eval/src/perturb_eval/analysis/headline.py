"""Headline eligibility per family x source cell (DR-053 option A; ``configs/runs/headline_rules.yaml``).

    perturb-eval report headline-eligibility [--root R] [--out PATH]

A cell may headline only if every class (up, down, equivalent_mean) is carried by enough INDEPENDENT clusters for a
per-class metric to be estimated under the cluster bootstrap:

    n_ck   = determinate TRAIN/DEV labels of class k in cluster c      (the test partition is never read)
    K_eff,k = (sum_c n_ck)^2 / sum_c n_ck^2                            (Kish's effective number of clusters)
    count_sufficient  iff  min_k K_eff,k >= 30                         (30 = analysis/primary.py MIN_CLUSTERS)

The cluster is the task builders' gold ``cluster_id``: ``'+'.join(intervention_of(construct row)['targets'])`` for a
condition (P03; the scored arm of P06; the AB arm of P07/P08), or a label column as is (P09: compound_id; P09t: the
series target). DR-037's class-share rule is still computed and published as ``class_balance``; it no longer gates.
A label row whose condition has no construct row makes the cell ``not_assessable`` (fail closed). The direction
readout (DR-053 §3.3) headlines in a cell only where up and down both reach the threshold.

Output is sorted and contains only counts, so a rebuild from the same labels is byte-identical (T-A09).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import yaml

from ..paths import CONFIG_DIR

RULES = CONFIG_DIR / "runs" / "headline_rules.yaml"
CLASSES = ("up", "down", "equivalent_mean")


def load_rules(path: Path = RULES) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def rules_sha256(path: Path = RULES) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- the criterion
def kish_effective(counts: Iterable[int]) -> float:
    """(sum n)^2 / sum n^2 over clusters with n > 0; 0.0 for no labels. Equals the number of clusters when they are
    equal-sized and falls towards 1 as one cluster dominates."""
    c = [int(x) for x in counts if int(x) > 0]
    ss = sum(x * x for x in c)
    return (sum(c) ** 2 / ss) if ss else 0.0


def class_cluster_stats(labels: Sequence[Any], clusters: Sequence[Any], classes: Sequence[str] = CLASSES
                        ) -> dict[str, Any]:
    """Per class: n, share of determinate labels, distinct clusters, Kish effective clusters, largest cluster share.
    Labels outside ``classes`` (unresolved, ineligible) are not determinate and are not counted."""
    by: dict[str, Counter] = defaultdict(Counter)
    for lab, c in zip(labels, clusters):
        if lab in classes:
            by[lab][str(c)] += 1
    nd = sum(sum(by[k].values()) for k in classes)
    out: dict[str, Any] = {"n_rows": len(labels), "n_determinate": nd, "classes": {}}
    for k in classes:
        n = sum(by[k].values())
        out["classes"][k] = {"n": n, "share": (n / nd) if nd else 0.0, "clusters": len(by[k]),
                             "kish_eff_clusters": kish_effective(by[k].values()),
                             "top_cluster_share": (max(by[k].values()) / n) if n else 0.0}
    out["n_clusters_any"] = len({c for k in classes for c in by[k]})
    return out


def verdict(stats: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    """Count criterion (gating), share descriptor (DR-037, not gating) and the direction-readout headline flag."""
    thr = float(rules["count_criterion"]["min_effective_clusters"])
    cl = stats["classes"]
    keff = {k: cl[k]["kish_eff_clusters"] for k in CLASSES}
    dist = {k: cl[k]["clusters"] for k in CLASSES}
    binding = min(CLASSES, key=lambda k: (keff[k], CLASSES.index(k)))
    share_thr = float(rules["class_balance"]["min_class_share"])
    return {
        "count": {"measure": rules["count_criterion"]["measure"], "threshold": thr,
                  "min_kish_eff_clusters": keff[binding], "binding_class": binding,
                  "count_sufficient": bool(stats["n_determinate"]) and keff[binding] >= thr,
                  "distinct_clusters_min": min(dist.values()),
                  "distinct_sufficient_descriptor": bool(stats["n_determinate"]) and min(dist.values()) >= thr},
        "class_balance": {"min_class_share": share_thr,
                          "balanced": bool(stats["n_determinate"]) and min(cl[k]["share"] for k in CLASSES) >= share_thr},
        "direction_readout_headline": keff["up"] >= thr and keff["down"] >= thr,
    }


# ----------------------------------------------------------------------------------------------------- clusters
def condition_cluster(cons_row: Any) -> str:
    """The builders' cluster_id of one construct row (tasks/measured.py intervention_of; contrast_tasks scored arm;
    combination_tasks AB arm: sorted single targets == sorted split of the AB row's hgnc_id)."""
    from ..tasks.measured import intervention_of, modality_of

    return "+".join(intervention_of(cons_row, modality_of(cons_row.intervention_key))["targets"])


def construct_index(root: Path, sources: Iterable[str]) -> tuple[dict[str, str], dict[str, bool]]:
    """condition_id -> (builder cluster_id, is_combination) over every non-control construct of the sources."""
    import pandas as pd

    from ..data.interventions import is_combination

    clus: dict[str, str] = {}
    combo: dict[str, bool] = {}
    for sid in sorted(set(sources)):
        for p in sorted((root / "canonical" / sid / "_tables").glob("*.constructs.parquet")):
            c = pd.read_parquet(p)
            for r in c[~c.is_control.astype(bool)].itertuples(index=False):
                clus[r.condition_id] = condition_cluster(r)
                combo[r.condition_id] = is_combination(str(r.intervention_key))
    return clus, combo


# --------------------------------------------------------------------------------------------------- row reading
def label_column(spec: dict[str, Any]) -> str:
    if spec["label"] == "contrast_primary":
        from ..gx_cli import contrast_primary_column

        return contrast_primary_column()
    return str(spec["label"])


def cell_files(root: Path, spec: dict[str, Any], rules: dict[str, Any]) -> list[Path]:
    base = root / rules["labels_dirs"][spec["scope"]]
    excl = tuple(rules.get("exclude_suffixes") or ())
    return sorted(p for p in base.glob(spec["glob"]) if not p.name.endswith(excl))


def read_cell(files: Sequence[Path], spec: dict[str, Any], rules: dict[str, Any], label_col: str,
              extra_labels: Sequence[str] = ()):
    """Train/dev rows of the cell's files, filtered by profile, ``where`` and eligibility. Partition filtering happens
    in the parquet read, so no test row enters memory. Zero-row files are skipped and named."""
    from ..gx_cli import read_label_partitions

    cl = spec["cluster"]
    key = cl.get("condition") or cl.get("column")
    cols = ["profile", "partition", spec["eligible"], label_col, *extra_labels, key, *sorted(spec.get("where") or {})]
    cols = list(dict.fromkeys(cols))
    df, empty = read_label_partitions(files, cols, list(rules["partitions_read"]))
    if len(df):
        if spec.get("profile") is not None:
            df = df[df.profile == spec["profile"]]
        for c, v in sorted((spec.get("where") or {}).items()):
            df = df[df[c] == v]
        df = df[df[spec["eligible"]].astype(bool)]
    return df, empty


def cell_record(df, spec: dict[str, Any], rules: dict[str, Any], label_col: str, clus: dict[str, str],
                combo: dict[str, bool], extra_labels: Sequence[str] = ()) -> dict[str, Any]:
    cl = spec["cluster"]
    unmapped = 0
    if "condition" in cl:
        conds = [str(x) for x in df[cl["condition"]]]
        unmapped = sum(c not in clus for c in conds)
        keep = [True] * len(conds)
        if spec.get("combinations") == "exclude":
            keep = [not combo.get(c, False) for c in conds]
        elif spec.get("combinations") == "only":
            keep = [combo.get(c, False) for c in conds]
        labels = [x for x, k in zip(df[label_col], keep) if k]
        clusters = [clus.get(c, "<unmapped>") for c, k in zip(conds, keep) if k]
        extra = {e: [x for x, k in zip(df[e], keep) if k] for e in extra_labels}
    else:
        labels = list(df[label_col])
        clusters = [str(x) for x in df[cl["column"]]]
        extra = {e: list(df[e]) for e in extra_labels}
    st = class_cluster_stats(labels, clusters)
    rec: dict[str, Any] = {"family": spec["family"], "source": spec["source"], "scope": spec["scope"],
                           "selection": {k: spec.get(k) for k in ("glob", "profile", "eligible", "combinations",
                                                                     "where", "cluster")} | {"label": label_col},
                           "unmapped_rows": unmapped, **st, **verdict(st, rules)}
    allowed = spec.get("headline_allowed", True)
    if unmapped:
        rec["status"] = "not_assessable"
        rec["reason"] = f"{unmapped} label rows have no construct row (cluster rule cannot be applied)"
    elif not allowed:
        rec["status"] = "descriptive_only"
        rec["reason"] = spec.get("reason")
    else:
        rec["status"] = "assessed"
    drh = rec.pop("direction_readout_headline")
    rec["headline_eligible"] = rec["status"] == "assessed" and rec["count"]["count_sufficient"]
    rec["direction_readout_headline"] = rec["status"] == "assessed" and drh
    if extra:
        rec["sensitivity_margins"] = {e: class_cluster_stats(v, clusters) for e, v in extra.items()}
    for k in ("note",):
        if spec.get(k):
            rec[k] = spec[k]
    return rec


# ------------------------------------------------------------------------------------------------------- build
def build(root: Path, rules: dict[str, Any] | None = None, rules_path: Path = RULES,
          only: Iterable[str] | None = None, override: Callable[[str, dict], dict] | None = None) -> dict[str, Any]:
    """Every configured cell (or ``only``). ``override(cell_id, spec) -> spec`` exists for reproduction checks
    against earlier selections; the published artifact is always built without it."""
    rules = rules if rules is not None else load_rules(rules_path)
    cells = rules["cells"]
    ids = sorted(only) if only is not None else sorted(cells)
    specs = {i: (override(i, dict(cells[i])) if override else dict(cells[i])) for i in ids}
    # the clustered condition (P03 arm, P06 scored arm, P07/P08 AB arm) always belongs to the cell's own source
    clus, combo = construct_index(root, {s["source"] for s in specs.values() if "condition" in s["cluster"]})
    out: dict[str, Any] = {"rules_id": rules["rules_id"], "decision": rules["decision"],
                           "rules_sha256": rules_sha256(rules_path) if rules_path else None,
                           "partitions_read": list(rules["partitions_read"]), "scope": rules["scope"],
                           "cells": {}, "empty_label_files": []}
    for i in ids:
        spec = specs[i]
        files = cell_files(root, spec, rules)
        if not files:
            out["cells"][i] = {"family": spec["family"], "source": spec["source"], "status": "no_label_files",
                               "headline_eligible": False, "direction_readout_headline": False}
            continue
        lc = label_column(spec)
        sens = []
        if spec["label"] == "contrast_primary":
            sens = [c for c in ("label_c010", "label_c015", "label_c020") if c != lc]
        df, empty = read_cell(files, spec, rules, lc, sens)
        out["empty_label_files"] += [f"{i}:{e}" for e in empty]
        out["cells"][i] = cell_record(df, spec, rules, lc, clus, combo, sens) | {"n_files": len(files)}
    out["empty_label_files"] = sorted(out["empty_label_files"])
    out["summary"] = {
        "headline_cells": sorted(i for i, c in out["cells"].items() if c.get("headline_eligible")),
        "direction_readout_headline_cells": sorted(i for i, c in out["cells"].items()
                                                   if c.get("direction_readout_headline")),
        "class_balanced_cells": sorted(i for i, c in out["cells"].items()
                                       if (c.get("class_balance") or {}).get("balanced")),
        "not_assessable": sorted(i for i, c in out["cells"].items() if c.get("status") == "not_assessable")}
    return out


def _json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()  # numpy scalar -> builtin
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def write(obj: dict[str, Any], path: Path) -> str:
    b = (json.dumps(_json_safe(obj), indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b)
    tmp.replace(path)
    return hashlib.sha256(b).hexdigest()


def load_artifact(root: Path, rules: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """The built artifact and its sha256, or (None, None) if it has not been built."""
    rules = rules if rules is not None else load_rules()
    p = root / rules["artifact"]
    if not p.exists():
        return None, None
    b = p.read_bytes()
    return json.loads(b), hashlib.sha256(b).hexdigest()
