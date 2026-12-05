"""Per-leaf scoring for the compositional splits: what the model READ, separated from how it COMBINED.

    PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.leaf_eval

Why this exists
---------------
`results/bm/final_eval` scores only the composite verdict, and the composite's measurable range collapses
as the criterion gains terms: the probe ceiling is roughly multiplicative in per-term accuracy while
chance stays at 0.5, so on `rulecomp-nested` the whole chance-to-ceiling range is 0.103 and on
`mutcomp-deep` 0.073, against an n=300 CI half-width of ~0.03-0.05. At depth 3 the ruler is barely
longer than one confidence interval, so "indistinguishable from the floor" there is part finding and
part instrument limit.

Every ingredient for a better metric is already on disk and already computed, then thrown away:
`ood_compare.scored()` returns per-row `predicted / mapped / correct / s / leaf_key`, and for the
`*-leafatoms` datasets each row IS a leaf. `ood_compare.consistency()` reduces all of it to one scalar
per (model, family) with no CI; `final_eval.decomposed()` ignores it and collapses any item with one
missing leaf to 0.5, discarding the leaves that WERE read correctly. So this module needs no GPU time.

Two things it must get right
---------------------------
1. **Balanced accuracy, never raw, and never against 0.5.** `*-leafatoms` is registered
   `UNBALANCED_BY_DESIGN` (`ood_validate.py`): P(gold=accept) is 0.395 on `rulecomp-leafatoms`, so a
   model that always answers `accept` scores 0.395 and its raw per-leaf accuracy reads as *below*
   chance. BioReason-Pro RL on flat-id leaves scores exactly that. Reporting raw accuracy against 0.5
   would turn the verdict collapse into a confident claim about reading ability. Every number here is
   balanced accuracy, reported beside `leaf_const_acc`, the score a constant answer achieves.
2. **Clustered resampling.** Leaves are not independent: k leaves share a composite item, and because
   `leafatoms` is deduplicated by `leaf_key`, ONE child answer is reused by up to 7 composites
   (rulecomp: 1996 distinct leaves serve 2700 instances). `ood_compare.boot` is i.i.d. and would
   understate the CI by ~sqrt(1+(k-1)rho). `probe.paired_boot(..., clusters=)` resamples whole clusters
   but estimates a ratio of sums, which cannot express balanced accuracy, so `cluster_boot` below
   resamples clusters and applies an arbitrary statistic. Primary cluster unit = the composite item
   (the unit the composite metric is defined over); `leaf_dedup` repeats it over distinct leaves, which
   answers the different question "how well does it read a distinct leaf".
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from dnaharness.bm import ood_compare as OC
from dnaharness.bm.families.rulecomp import rules as RL
from dnaharness.bm.ood_sample import leaf_keys
from dnaharness.config import REPO_ROOT

OUT = REPO_ROOT / "results" / "bm" / "final_eval" / "leaves.csv"

# composite splits that have a leafatoms join set, by family
SPLITS = {"rulecomp": ("flat-id", "flat-ood", "nested", "relational"),
          "regcomp": ("pairs-id", "pairs-ood", "triads")}


def cluster_boot(stat: Callable[[Sequence[int]], float], groups: List[list], n: int = 2000,
                 seed: int = 0) -> Tuple[float, float, float]:
    """(point, lo, hi) for `stat` under a bootstrap that resamples whole CLUSTERS with replacement.

    `groups[i]` is cluster i's rows; `stat` takes a list of cluster indices and returns the statistic
    over their pooled rows. Resampling clusters (not rows) is what keeps the CI honest when rows within
    a cluster are correlated; `stat` receives indices rather than rows so it can compute a non-linear
    statistic such as balanced accuracy on each draw.
    """
    g = len(groups)
    if g == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.integers(0, g, g)) for _ in range(n)], float)
    return float(stat(range(g))), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))


def _bal(pairs: Sequence[Tuple[float, bool]]) -> float:
    """Balanced accuracy over (score, gold_is_accept) pairs: the mean of the two class-conditional means,
    so a constant answer scores 0.5 whatever the label skew."""
    pos = [s for s, g in pairs if g]
    neg = [s for s, g in pairs if not g]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (float(np.mean(pos)) + float(np.mean(neg)))


def leaf_frame(fam: str, split: str, tag: str) -> Optional[pd.DataFrame]:
    """One row per (composite item, leaf) for a model: its leaf score, the leaf's gold class, and the
    keys needed to cluster by item or by distinct leaf."""
    from dnaharness.bm import final_eval as FE
    lidx = OC.sample_index(f"{fam}-leafatoms")
    leaf = OC.scored(f"{fam}-leafatoms", tag, lidx)
    if leaf is None:
        return None
    score = dict(zip(leaf.leaf_key, leaf.s))
    mapped = dict(zip(leaf.leaf_key, leaf.mapped))
    gold = {k: (g["answer"] == "accept") for k, g in zip(lidx.leaf_key, lidx["gold"])}
    rows = []
    # wt ONLY: sample_index carries every condition (3 x 300 rows), so iterating it unfiltered
    # counts each leaf once per condition and silently triples n_obs.
    cidx = FE.sample_index(f"{fam}-{split}")
    for r in cidx[cidx.condition == "wt"].to_dict("records"):
        for pos, k in enumerate(leaf_keys(fam, r)):
            if k not in score or k not in gold:
                continue
            rows.append({"item_id": r["item_id"], "leaf_key": k, "leaf_pos": pos,
                         "s": float(score[k]), "mapped": bool(mapped[k]), "gold_accept": gold[k],
                         "arity": r.get("arity"), "cluster": r.get("cluster")})
    return pd.DataFrame(rows) if rows else None


def leaf_cell(df: pd.DataFrame, cluster_col: str = "item_id", seed: int = 0) -> dict:
    """Balanced per-leaf accuracy with a cluster bootstrap, plus the constant-answer baseline."""
    keys = list(dict.fromkeys(df[cluster_col]))
    pos_of = {k: i for i, k in enumerate(keys)}
    groups: List[list] = [[] for _ in keys]
    for s, g, c in zip(df.s, df.gold_accept, df[cluster_col]):
        groups[pos_of[c]].append((float(s), bool(g)))

    def stat(idxs) -> float:
        return _bal([p for i in idxs for p in groups[i]])

    pt, lo, hi = cluster_boot(stat, groups, seed=seed)
    rate = float(np.mean(df.gold_accept))
    return {"leaf_bal_acc": pt, "lo": lo, "hi": hi, "half_width": (hi - lo) / 2 if hi == hi else float("nan"),
            "leaf_const_acc": max(rate, 1 - rate), "leaf_accept_rate": rate,
            "n_obs": int(len(df)), "n_clusters": len(keys),
            # LEAF mapping rate; the composite's own rate is `1 - unmapped_share` from
            # attribution(), and the two diverge sharply at depth 3 (leaves parse, composites refuse)
            "leaf_mapped": float(np.mean(df.mapped))}


def attribution(fam: str, split: str, tag: str) -> Optional[dict]:
    """Split composite failure into perception, composition and refusal, within the same items.

    For each sampled composite item: read the model's leaf verdicts for that item's own leaves and
    compare them with the gold leaf truth stored host-only in the index (`leaf_values`); then compare
    the model's composite verdict with the gold.

      leaf_wrong   at least one leaf verdict wrong or unmapped -> perception
      comp_wrong   every leaf right, composite verdict still wrong -> composition ONLY
      unmapped     the composite answer did not map
      correct      composite verdict right

    `comp_wrong` is the quantity the composite metric alone cannot isolate: it is the share of items
    where the model demonstrably had the facts and still combined them wrongly.
    """
    from dnaharness.bm import final_eval as FE
    lidx = OC.sample_index(f"{fam}-leafatoms")
    leaf = OC.scored(f"{fam}-leafatoms", tag, lidx)
    full = FE.sample_index(f"{fam}-{split}")
    comp = OC.scored(f"{fam}-{split}", tag, full)
    if leaf is None or comp is None:
        return None
    idx = full[full.condition == "wt"]
    # wt ONLY. Keying a dict off every condition's rows keeps whichever came last, which mixes the
    # shuffled and input-removed arms into what is meant to be the intact-input attribution.
    cw = comp[comp.condition == "wt"] if "condition" in comp.columns else comp
    verdict = {k: (p == "accept") if m else None
               for k, p, m in zip(leaf.leaf_key, leaf.predicted, leaf.mapped)}
    cmapped = dict(zip(cw.item_id, cw.mapped))
    ccorrect = dict(zip(cw.item_id, cw.correct))
    n = dict(correct=0, comp_wrong=0, leaf_wrong=0, unmapped=0)
    for r in idx.to_dict("records"):
        iid = r["item_id"]
        if iid not in cmapped:
            continue
        if not cmapped[iid]:
            n["unmapped"] += 1
            continue
        if ccorrect.get(iid):
            n["correct"] += 1
            continue
        rule = RL.parse_rule(r["rule_id"])
        lv = r.get("leaf_values") or {}
        ok = True
        for t, k in zip(rule.leaves, leaf_keys(fam, r)):
            got, want = verdict.get(k), lv.get(t.prop)
            if got is None or want is None or bool(got) != bool(want):
                ok = False
                break
        n["comp_wrong" if ok else "leaf_wrong"] += 1
    tot = sum(n.values())
    if not tot:
        return None
    return {"n_items": tot, **{f"{k}_share": v / tot for k, v in n.items()}}


def run() -> pd.DataFrame:
    rows = []
    for fam, splits in SPLITS.items():
        tags = _tags(fam)
        for split in splits:
            for tag in tags:
                df = leaf_frame(fam, split, tag)
                if df is None or df.empty:
                    continue
                base = {"family": fam, "split": f"{fam}-{split}", "tag": tag}
                cell = leaf_cell(df, "item_id")
                ded = leaf_cell(df.drop_duplicates("leaf_key"), "leaf_key")
                att = attribution(fam, split, tag) or {}
                rows.append({**base, **cell,
                             "dedup_bal_acc": ded["leaf_bal_acc"], "dedup_half_width": ded["half_width"],
                             "n_distinct_leaves": ded["n_clusters"], **att})
                print(f"[leaf] {fam}-{split:<11} {tag:<34} bal {cell['leaf_bal_acc']:.3f} "
                      f"+/-{cell['half_width']:.3f} (const {cell['leaf_const_acc']:.3f}, "
                      f"{cell['n_obs']} obs / {cell['n_clusters']} items)", flush=True)
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"[leaf] -> {OUT}  ({len(out)} cells)")
    return out


def _tags(fam: str) -> List[str]:
    """Run tags that have a leafatoms set for this family."""
    from dnaharness.bm.models.ood_prompt import ROOT
    root = ROOT / "bm_runs" / f"{fam}-leafatoms"
    return [p.name for p in sorted(root.iterdir())] if root.exists() else []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="+", default=list(SPLITS))
    a = ap.parse_args(argv)
    for f in list(SPLITS):
        if f not in a.family:
            SPLITS.pop(f)
    run()


if __name__ == "__main__":
    main()
