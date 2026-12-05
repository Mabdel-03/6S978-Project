"""Protein and rule splits for bm-rulecomp: what is in distribution, and what is held out.

Two independent axes, each held out on purpose:

PROTEINS -- train vs eval, homology-aware
  A protein's group is its RAREST InterPro entry (the most specific signature it carries, which is
  family-like). Groups are assigned 70/30 by a seeded hash. Then every eval protein that shares ANY
  *specific* InterPro entry (one carried by <= `SPECIFIC_MAX` pool proteins) with ANY train protein is
  purged from eval, as is any eval protein whose exact sequence occurs in train. Sharing a generic
  domain (a kinase domain, an Ig fold) is allowed; sharing a family signature is not.

  Why not union-find over shared entries, the obvious approach: it percolates. Multi-domain proteins
  chain unrelated families together, and measured on this pool even linking only on entries carried by
  <= 50 proteins put 19.6% of all proteins into one component (66.8% with no cap). A purge is a filter
  on eval membership, not a union, so it cannot percolate.

  The stricter standard -- MMseqs2 clustering at 30% identity -- was not available on this cluster
  when the split was built (installing it was not permitted in the build session). This split is
  therefore family-signature-disjoint, not identity-disjoint; `report()` states it.

RULES -- which compositions are ever seen
  The primitives (13 properties, 3 operators, negation) all appear in training. What is held out:
    flat-OOD   ~30% of the (location, feature) PAIRS, under every operator and negation, so a held-out
               pair is a combination of familiar facts that never co-occurred in any training rule
               ("systematic" generalization); chosen so every property still appears in training
    nested     every depth-2 rule (three leaves): never trained, at any combination
    relational every two-protein rule: never trained
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple

SPECIFIC_MAX = 200          # an InterPro entry carried by at most this many pool proteins is "specific"
EVAL_FRACTION = 0.50          # 0.30 before eval was made BRP-clean, which removes ~half of it
HELD_OUT_PAIR_FRACTION = 0.40     # of the pairs that CAN carry an eval corpus


def _h(seed: int, s: str) -> float:
    return int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:12], 16) / float(16 ** 12)


def protein_split(pool: Sequence[dict], *, seed: int, eval_fraction: float = EVAL_FRACTION,
                  specific_max: int = SPECIFIC_MAX) -> Dict[str, object]:
    """Returns {"train": [...], "eval": [...], "purged": [...], "group": {acc: group}, "stats": {...}}."""
    freq = Counter(x for p in pool for x in p["interpro"])
    group = {}
    for p in pool:
        group[p["accession"]] = min(p["interpro"], key=lambda x: (freq[x], x))
    side = {p["accession"]: ("eval" if _h(seed, group[p["accession"]]) < eval_fraction else "train")
            for p in pool}
    train_specific: Set[str] = set()
    train_seqs: Set[str] = set()
    for p in pool:
        if side[p["accession"]] == "train":
            train_specific |= {x for x in p["interpro"] if freq[x] <= specific_max}
            train_seqs.add(p["sequence"])
    train, eval_, purged = [], [], []
    why = Counter()
    for p in pool:
        acc = p["accession"]
        if side[acc] == "train":
            train.append(acc)
            continue
        shared = {x for x in p["interpro"] if freq[x] <= specific_max} & train_specific
        if shared:
            purged.append(acc)
            why["shares a specific InterPro entry with train"] += 1
        elif p["sequence"] in train_seqs:
            purged.append(acc)
            why["exact sequence occurs in train"] += 1
        else:
            eval_.append(acc)
    stats = {"n_pool": len(pool), "n_train": len(train), "n_eval": len(eval_), "n_purged": len(purged),
             "purge_reasons": dict(why), "n_groups": len(set(group.values())),
             "specific_max": specific_max, "eval_fraction": eval_fraction,
             "criterion": "family-signature-disjoint (no shared InterPro entry carried by <= "
                          f"{specific_max} pool proteins; no shared exact sequence); NOT identity-clustered"}
    return {"train": sorted(train), "eval": sorted(eval_), "purged": sorted(purged), "group": group,
            "stats": stats}


def held_out_pairs(locations: Sequence[str], features: Sequence[str], *, seed: int,
                   fraction: float = HELD_OUT_PAIR_FRACTION, eligible: Iterable[Tuple[str, str]] = ()
                   ) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]:
    """(train_pairs, held_out_pairs) over (location, feature) pairs.

    Held-out pairs are drawn so that every location and every feature still occurs in at least one
    TRAIN pair -- otherwise a "held-out combination" would also be a held-out primitive, and a failure
    there would not be a composition failure. `eligible` restricts the draw to pairs that can carry a
    balanced corpus at all."""
    pairs = sorted(set(eligible) or {(a, b) for a in locations for b in features})
    rng = random.Random(seed)
    order = pairs[:]
    rng.shuffle(order)
    n_hold = int(round(fraction * len(pairs)))
    held: Set[Tuple[str, str]] = set()
    for pr in order:
        if len(held) >= n_hold:
            break
        trial = held | {pr}
        rest = [x for x in pairs if x not in trial]
        if {a for a, _ in rest} >= {a for a, _ in pairs} and {b for _, b in rest} >= {b for _, b in pairs}:
            held = trial
    return set(pairs) - held, held


def pair_of(rule) -> Tuple[str, str]:
    """The (location, feature) pair a flat Tier-1 rule is built on, in that order."""
    from dnaharness.bm.families.rulecomp import common as G
    locs = {p.key for p in G.LOCATIONS}
    a, b = rule.props
    return (a, b) if a in locs else (b, a)


def report(split: Dict[str, object], train_pairs, held_pairs) -> List[str]:
    s = split["stats"]
    return [f"proteins: {s['n_train']} train / {s['n_eval']} eval / {s['n_purged']} purged "
            f"({s['n_groups']} signature groups); {s['criterion']}",
            f"purge reasons: {s['purge_reasons']}",
            f"(location, feature) pairs: {len(train_pairs)} train / {len(held_pairs)} held out: "
            f"{sorted(held_pairs)}"]
