"""Frozen split manifests over input-only components (spec 8.2).

region_holdout_v1   main empirical comparison: components -> train/dev/eval ~70/10/20 (seed 1729), greedy
                    assignment balancing the split sizes and the intended-motif-pair label mix (allowed input
                    metadata only; no outcome is read). Every family view/day/barcode/attempt stays in its component.
pair_holdout_v1     baselines only: 14-16 held-out canonical motif-pair labels (A/B order-free keys); components
                    containing a held-out label go to eval; components bridging held-out and training labels are
                    purged (never split). Eligible labels: both motifs also occur in >= 1 other label.

Each manifest is hashed (canonical JSON of the assignment list + config) and the hash is carried by every
downstream artifact (split_hash).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import pandas as pd

from .contracts import sha256_json

SPLITS = ("train", "dev", "eval")


def region_holdout(nodes: pd.DataFrame, cid: Dict[str, str], fractions=(0.70, 0.10, 0.20), seed: int = 1729,
                   label_weight: float = 1.0) -> pd.DataFrame:
    """nodes: family_id, kind, label (pair label or 'triple'). Returns family_id, component_id, split."""
    fam = nodes.copy()
    fam["component_id"] = fam["family_id"].map(cid)
    comp_members = fam.groupby("component_id")["family_id"].apply(list).to_dict()
    comp_labels: Dict[str, Counter] = defaultdict(Counter)
    for c, l in zip(fam["component_id"], fam["label"]):
        comp_labels[c][l] += 1
    n_total = len(fam)
    label_tot = Counter(fam["label"])
    frac = dict(zip(SPLITS, fractions))
    comps = sorted(comp_members)
    rng = random.Random(seed)
    rng.shuffle(comps)
    comps.sort(key=lambda c: -len(comp_members[c]))         # stable: largest first, random within size
    size = {s: 0 for s in SPLITS}
    lab = {s: Counter() for s in SPLITS}
    assign = {}
    for c in comps:
        k = len(comp_members[c])
        best, best_cost = None, None
        for s in SPLITS:
            cost = 0.0
            for s2 in SPLITS:
                n2 = size[s2] + (k if s2 == s else 0)
                cost += (n2 - frac[s2] * (sum(size.values()) + k)) ** 2 / max(n_total, 1)
            for l, v in comp_labels[c].items():
                for s2 in SPLITS:
                    n2 = lab[s2][l] + (v if s2 == s else 0)
                    tgt = frac[s2] * (sum(lab[x][l] for x in SPLITS) + v)
                    cost += label_weight * (n2 - tgt) ** 2 / max(label_tot[l], 1)
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = s, cost
        assign[c] = best
        size[best] += k
        lab[best].update(comp_labels[c])
    fam["split"] = fam["component_id"].map(assign)
    return fam[["family_id", "component_id", "split", "kind", "label"]]


def pair_holdout(nodes: pd.DataFrame, cid: Dict[str, str], n_heldout: int = 15, seed: int = 1729) -> pd.DataFrame:
    """Held-out canonical labels chosen on input criteria; bridge components purged."""
    pairs = nodes[nodes["kind"] == "pair"].copy()
    pairs["component_id"] = pairs["family_id"].map(cid)
    motif_labels = defaultdict(set)
    for key in pairs["pair_key"].unique():
        for m in key.split("|"):
            motif_labels[m].add(key)
    eligible = sorted(k for k in pairs["pair_key"].unique()
                      if all(len(motif_labels[m]) >= 2 for m in k.split("|")))
    rng = random.Random(seed)
    order = eligible[:]
    rng.shuffle(order)
    held: List[str] = []
    for k in order:
        trial = held + [k]
        # every motif of a held-out label must keep >= 1 training label
        ok = all(any(l not in trial for l in motif_labels[m]) for kk in trial for m in kk.split("|"))
        if ok:
            held = trial
        if len(held) == n_heldout:
            break
    held_set = set(held)
    comp_keys = pairs.groupby("component_id")["pair_key"].apply(set).to_dict()
    split = {}
    purge = {}
    for c, keys in comp_keys.items():
        if keys <= held_set:
            split[c] = "eval"
        elif keys & held_set:
            split[c] = "purged"
            purge[c] = "bridges_heldout_and_training_labels"
        else:
            split[c] = "train"
    pairs["split"] = pairs["component_id"].map(split)
    pairs["purge_reason"] = pairs["component_id"].map(purge)
    # carve dev out of the training components (10% of train components, seed-stable)
    train_comps = sorted(c for c, s in split.items() if s == "train")
    rng2 = random.Random(seed + 1)
    rng2.shuffle(train_comps)
    dev = set(train_comps[: max(1, round(0.125 * len(train_comps)))])
    pairs.loc[pairs["component_id"].isin(dev), "split"] = "dev"
    pairs["heldout_label"] = pairs["pair_key"].isin(held_set)
    pairs.attrs["heldout_labels"] = held
    pairs.attrs["eligible_labels"] = len(eligible)
    return pairs[["family_id", "component_id", "split", "pair_key", "heldout_label", "purge_reason"]]


def manifest_hash(assign: pd.DataFrame, cfg: dict) -> str:
    rows = assign.sort_values("family_id")[["family_id", "component_id", "split"]].to_dict("records")
    return sha256_json({"config": cfg, "assignments": rows})


def split_report(assign: pd.DataFrame, edges: Optional[pd.DataFrame] = None) -> dict:
    rep = {"families_by_split": assign["split"].value_counts().to_dict(),
           "components_by_split": assign.groupby("split")["component_id"].nunique().to_dict()}
    if "label" in assign:
        lab = assign[assign["kind"] == "pair"].groupby(["label", "split"]).size().unstack(fill_value=0)
        rep["labels_missing_from_train"] = int((lab.get("train", 0) == 0).sum()) if len(lab) else 0
        rep["labels_in_eval"] = int((lab.get("eval", 0) > 0).sum()) if len(lab) else 0
    if edges is not None and len(edges):
        sp = dict(zip(assign["family_id"], assign["split"]))
        both = edges[[a in sp and b in sp for a, b in zip(edges["family_a"], edges["family_b"])]]
        cross = both[[sp[a] != sp[b] and "purged" not in (sp[a], sp[b])
                      for a, b in zip(both["family_a"], both["family_b"])]]
        rep["cross_split_edges"] = int(len(cross))
        rep["edges_to_unassigned_nodes"] = int(len(edges) - len(both))
    sizes = assign.groupby("component_id").size()
    rep["largest_component"] = int(sizes.max())
    rep["largest_component_fraction"] = float(sizes.max() / len(assign))
    return rep
