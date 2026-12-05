"""Stage 2 of bm-rulecomp (v3): the seven corpora -- two training splits and five evaluation splits.

    python -I -m dnaharness.bm.families.rulecomp.corpus build

| split            | proteins | rules                                   | role                                   |
|------------------|----------|-----------------------------------------|----------------------------------------|
| train-atoms      | train    | single-property questions               | post-training: the extraction pieces   |
| train-flat       | train    | depth-1 rules over TRAIN property pairs | post-training: one level of composition|
| atoms            | eval     | single-property questions               | eval: extraction on unseen proteins    |
| flat-id          | eval     | depth-1 rules over TRAIN pairs          | eval: the in-distribution control      |
| flat-ood         | eval     | depth-1 rules over HELD-OUT pairs       | eval: novel combinations               |
| nested           | eval     | depth-2 rules over three properties     | eval: novel depth                      |
| relational       | eval     | rules over TWO proteins                 | eval: novel structure (entity binding) |

Every split is built by `rules.assign_stratified` (configuration-balanced construction inside each
covariate stratum), so in every split: the rule text alone is at chance; the embedding alone is at
chance; within each rule every configuration of its properties is filled to within one item, so a
reader that skips any property is held to the operator's own arithmetic floor (`subset_ceiling`); and
within every stratum of organism x annotation score x length every rule is exactly balanced, so no
covariate x rule interaction carries signal (that leak measured 0.60-0.71 before stratification). Every evaluation protein is family-signature-disjoint from every
training protein (`splits.protein_split`).

Nested rules are kept only if their subset ceiling is <= 5/6. Some depth-2 shapes are nearly
answerable from one property -- `or(a, and(b, c))` scores 0.90 reading `a` alone -- and a held-out
depth split built on them would measure extraction, not depth.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.rulecomp import build_data as B     # noqa: E402
from dnaharness.bm.families.rulecomp import common as G         # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL         # noqa: E402
from dnaharness.bm.families.rulecomp import splits as S         # noqa: E402

import os as _os
V3 = Path(_os.environ.get("RC_V3_DIR", str(G.FAM / "v3")))
STRATA = _os.environ.get("RC_STRATA", "")      # "" = the per-split design below; else one design for all
# Per-split stratification, chosen by a sweep of four designs on the BioReason-Pro-clean eval pool
# (R/bm/rulecomp/sweep/*/leak.json). The registered covariate probe (organism, length, annotation score,
# reference count, InterPro count, each with the rule) must stay <= 0.55:
#   organism x score x length (81 strata):          atoms 0.571 FAIL, flat-id 0.523, flat-ood 0.543, nested 0.508
#   + reference-count terciles (243 strata):        atoms 0.529,      but flat-ood 512 and nested 772 items (< 800)
# Atoms ask about ONE property, so finer covariate variation still predicts it, and atoms have the supply for
# fine strata; composition dilutes that correlation and needs supply. So each split takes the design that
# passes on it.
SPLIT_STRATA = {"train-atoms": "org-score-len-refs", "atoms": "org-score-len-refs"}
DEFAULT_STRATA = "org-score-len"
SPLITS = ("train-atoms", "train-flat", "atoms", "flat-id", "flat-ood", "nested", "relational")
EVAL_SPLITS = ("atoms", "flat-id", "flat-ood", "nested", "relational")
MAX_ITEMS = {"train-atoms": 40000, "train-flat": 40000, "atoms": 3000, "flat-id": 3000,
             "flat-ood": 3000, "nested": 3000, "relational": 3000}
MAX_PER_GROUP = 20           # proteins per InterPro signature group per split: no family dominates
MAX_PER_GROUP_EVAL = 40      # looser on eval, which is already halved by the BioReason-Pro exclusion
# Eval units may sit in more blocks than training ones: per-protein balance holds at any b, the clean eval pool
# is small, and every bootstrap is clustered by family. Training keeps b = 2 for diversity.
EVAL_BLOCKS_PER_UNIT = 4
NESTED_MAX_CEILING = 5 / 6 + 1e-9
N_NESTED_RULES = 400
N_RELATIONAL_RULES = 300
MIN_CONFIG_SUPPLY = 8        # every configuration of a rule's properties needs this many proteins


def _config_supply(tb: "RL.Table", props: Sequence[str], rows=None) -> int:
    """The smallest number of proteins in any configuration of `props`, among rows where all known."""
    import itertools
    import numpy as np
    cols = [tb.col[p] for p in props]
    known = np.logical_and.reduce([tb.known[:, j] for j in cols])
    if rows is not None:
        known = known & rows
    V = tb.value[known][:, cols]
    return min(int(np.all(V == np.array(c), axis=1).sum())
               for c in itertools.product([True, False], repeat=len(props)))


def stratum_of(p: dict, design: str = "") -> str:
    """The covariate stratum (invariant 4): organism group x annotation score {<=3, 4, 5} x length tercile
    x reference-count tercile.
    Every rule is exactly balanced within each stratum, so no covariate x rule interaction carries signal."""
    s = float(str(p.get("annotation_score") or "0").split()[0] or 0)
    sb = "a<=3" if s <= 3 else ("a4" if s == 4 else "a5")
    lb = "L1" if p["length"] < LENGTH_TERCILES[0] else ("L2" if p["length"] < LENGTH_TERCILES[1] else "L3")
    rb = "R1" if p["n_refs"] <= REFS_TERCILES[0] else ("R2" if p["n_refs"] <= REFS_TERCILES[1] else "R3")
    STRATA = design or _os.environ.get("RC_STRATA", "") or DEFAULT_STRATA
    if STRATA == "org-score-len":
        return f"{p['coarse_organism']}|{sb}|{lb}"
    if STRATA == "org-depth2-len2":
        deep = "D+" if (s == 5 and p["n_refs"] > REFS_TERCILES[1]) else "D-"
        return f"{p['coarse_organism']}|{deep}|{'S' if p['length'] < 351 else 'L'}"
    if STRATA == "org-depth3-len2":
        d = "D3" if (s == 5 and p["n_refs"] > REFS_TERCILES[1]) else ("D2" if s >= 4 else "D1")
        return f"{p['coarse_organism']}|{d}|{'S' if p['length'] < 351 else 'L'}"
    return f"{p['coarse_organism']}|{sb}|{lb}|{rb}"


LENGTH_TERCILES = (248, 457)     # of the 64,112-protein pool
# Reference-count terciles were added after the first stratified screen: with organism x score x length
# strata the covariate probe still read 0.577 on atoms, driven by annotation metadata within strata
# (continuous reference count) -- the labels' annotation-completeness bias. Repaired by resampling.
REFS_TERCILES = (2, 6)


def make_dyads(accs: Sequence[str], seed: int, stratum: Dict[str, str] = None) -> List[Tuple[str, str]]:
    """Disjoint random pairs: each protein in exactly one dyad, so per-dyad balance is per-protein
    balance. With `stratum`, both members come from the SAME stratum, so a dyad has one stratum."""
    rng = random.Random(seed)
    groups: Dict[str, List[str]] = {}
    for a in sorted(accs):
        groups.setdefault(stratum[a] if stratum else "", []).append(a)
    out = []
    for g in sorted(groups):
        a = groups[g]
        rng.shuffle(a)
        out += [(a[i], a[i + 1]) for i in range(0, len(a) - 1, 2)]
    return out


def dyad_props(pbp: Dict[str, Dict], dyads: Sequence[Tuple[str, str]], keys: Sequence[str]) -> Dict[str, Dict]:
    out = {}
    for x, y in dyads:
        out[f"{x}+{y}"] = {**{f"A.{k}": pbp[x][k] for k in keys}, **{f"B.{k}": pbp[y][k] for k in keys}}
    return out


def nested_candidates(tb, keys: Sequence[str], rows, seed: int, n: int) -> List[RL.Rule]:
    """Depth-2 rules over triples with at least one location, every configuration supplied, and a
    subset ceiling <= 5/6; sampled evenly over (outer op, inner op)."""
    import itertools
    locs = {p.key for p in G.LOCATIONS}
    good = [t for t in itertools.combinations(sorted(keys), 3)
            if set(t) & locs and _config_supply(tb, t, rows) >= MIN_CONFIG_SUPPLY]
    rng = random.Random(seed)
    by_shape: Dict[Tuple[str, str], List[RL.Rule]] = {}
    for trip in good:
        for outer in trip:
            inner = tuple(p for p in trip if p != outer)
            for nx, ny, nz in itertools.product([False, True], repeat=3):
                for o1 in RL.OPS:
                    for o2 in RL.OPS:
                        r = RL.Rule(o1, (RL.Term(outer, nx), RL.Rule(o2, (RL.Term(inner[0], ny),
                                                                         RL.Term(inner[1], nz)))))
                        if RL.subset_ceiling(r)["ceiling"] <= NESTED_MAX_CEILING:
                            by_shape.setdefault((o1, o2), []).append(r)
    out: List[RL.Rule] = []
    shapes = sorted(by_shape)
    per = max(1, n // max(1, len(shapes)))
    for sh in shapes:
        pool = by_shape[sh]
        rng.shuffle(pool)
        out += pool[:per]
    return sorted({r.rule_id: r for r in out}.values(), key=lambda r: r.rule_id), len(good)


def relational_candidates(dtb, keys: Sequence[str], seed: int, n: int) -> List[RL.Rule]:
    """Two-protein rules: one leaf on protein A, one on protein B. Same-property rules ("both are
    secreted", "exactly one of them is secreted") plus location x feature cross rules."""
    locs = [p.key for p in G.LOCATIONS]
    feats = [p.key for p in G.FEATURES_T1]
    pairs = [(k, k) for k in keys] + [(l, f) for l in locs for f in feats] + [(f, l) for l in locs for f in feats]
    cands = []
    for x, y in pairs:
        if _config_supply(dtb, (f"A.{x}", f"B.{y}")) < MIN_CONFIG_SUPPLY:
            continue
        for nx in (False, True):
            for ny in (False, True):
                for op in RL.OPS:
                    cands.append(RL.Rule(op, (RL.Term(f"A.{x}", nx), RL.Term(f"B.{y}", ny))))
    rng = random.Random(seed)
    same = [r for r in cands if r.props[0][2:] == r.props[1][2:]]
    cross = [r for r in cands if r.props[0][2:] != r.props[1][2:]]
    rng.shuffle(cross)
    out = same + cross[:max(0, n - len(same))]
    return sorted({r.rule_id: r for r in out}.values(), key=lambda r: r.rule_id)


def _write_split(name: str, asg: RL.Assignment, rules: Dict[str, object], extra: Dict) -> Dict:
    V3.mkdir(parents=True, exist_ok=True)
    with open(V3 / f"{name}.items.jsonl", "w") as fh:
        for it in asg.items:
            row = {"split": name, "rule_id": it.rule_id, "unit": it.protein,
                   "answer": "accept" if it.answer else "reject"}
            if "+" in it.protein:
                row["protein_a"], row["protein_b"] = it.protein.split("+")
            else:
                row["protein_a"] = it.protein
            fh.write(json.dumps(row) + "\n")
    with open(V3 / f"{name}.rules.jsonl", "w") as fh:
        used = {it.rule_id for it in asg.items}
        for rid in sorted(used):
            r = rules[rid]
            sc = RL.subset_ceiling(r)
            fh.write(json.dumps({"rule_id": rid, "op": r.op, "depth": r.depth, "arity": r.arity,
                                 "props": list(r.props), "combo": r.combo,
                                 "subset_ceiling": sc["ceiling"], "subset": list(sc["subset"]),
                                 "n_items": asg.per_rule.get(rid, (0, 0))[0] * 2}) + "\n")
    meta = {"split": name, "n_items": len(asg.items), "n_blocks": len(asg.blocks),
            "n_units": len(asg.per_protein), "n_rules": len(asg.per_rule),
            "accept_rate": (sum(it.answer for it in asg.items) / len(asg.items)) if asg.items else None,
            "config_spread_max": getattr(asg, "config_spread_max", None), **extra}
    json.dump(meta, open(V3 / f"{name}.meta.json", "w"), indent=1)
    return meta


def cmd_build(a):
    pool = [json.loads(l) for l in open(G.POOL) if l.strip()]
    sp = S.protein_split(pool, seed=G.SEED)
    df = B.load_props(1)
    keys = [p.key for p in G.properties(1)]
    tb = B.table(df, keys)
    group = sp["group"]
    idx = {acc: i for i, acc in enumerate(tb.index)}
    import numpy as np

    def capped(accs: Sequence[str], seed: int) -> List[str]:
        return B.select_proteins(accs, group, n_target=0, max_per_family=MAX_PER_GROUP, seed=seed)

    if not G.BRP_POSTTRAIN.exists():
        raise SystemExit(f"{G.BRP_POSTTRAIN} is missing; run goprot/oodfam.py posttrain first -- an eval set "
                         "built without it is 61% contaminated for BioReason-Pro")
    brp = set(G.BRP_POSTTRAIN.read_text().split())
    clean_eval = [x for x in sp["eval"] if x not in brp]
    train = capped(sp["train"], G.SEED)
    evalp = B.select_proteins(clean_eval, group, n_target=0, max_per_family=MAX_PER_GROUP_EVAL, seed=G.SEED + 1)
    print(f"[corpus] eval proteins: {len(sp['eval'])} family-disjoint -> {len(clean_eval)} absent from "
          f"BioReason-Pro post-training -> {len(evalp)} after the {MAX_PER_GROUP_EVAL}/group cap")
    rows_eval = np.zeros(tb.n, bool)
    rows_eval[[idx[x] for x in evalp]] = True
    print(f"[corpus] proteins: {len(train)} train / {len(evalp)} eval after the {MAX_PER_GROUP}/group cap "
          f"(split: {sp['stats']['n_train']} / {sp['stats']['n_eval']}, {sp['stats']['n_purged']} purged)")

    # (location, feature) pairs that can carry a balanced corpus on EVAL proteins
    locs, feats = [p.key for p in G.LOCATIONS], [p.key for p in G.FEATURES_T1]
    eligible = [(l, f) for l in locs for f in feats if _config_supply(tb, (l, f), rows_eval) >= MIN_CONFIG_SUPPLY]
    train_pairs, held = S.held_out_pairs(locs, feats, seed=G.SEED, eligible=eligible)
    # pairs too thin on eval proteins are training-only: they can never be a fair held-out test
    train_pairs |= {(l, f) for l in locs for f in feats} - set(eligible)
    for line in S.report(sp, train_pairs, held):
        print("[corpus]", line)

    flat = G.tier1_rules()
    flat_train = [r for r in flat if S.pair_of(r) in train_pairs]
    flat_held = [r for r in flat if S.pair_of(r) in held]
    atoms = [RL.Atom(k) for k in keys]
    nested, n_trip = nested_candidates(tb, keys, rows_eval, G.SEED, N_NESTED_RULES)
    print(f"[corpus] rules: {len(flat_train)} flat-train, {len(flat_held)} flat-held-out, "
          f"{len(nested)} nested (from {n_trip} supplied triples), {len(atoms)} atoms")

    pbp_all = tb.to_mapping(keys)
    ptrain = {x: pbp_all[x] for x in train}
    peval = {x: pbp_all[x] for x in evalp}
    pool_by = {p["accession"]: p for p in pool}

    def design_for(split_name: str) -> str:
        return STRATA or SPLIT_STRATA.get(split_name, DEFAULT_STRATA)
    stratum = {a: stratum_of(pool_by[a], DEFAULT_STRATA if not STRATA else STRATA) for a in train + evalp}
    dyads = make_dyads(evalp, G.SEED + 2, stratum)
    dprops = dyad_props(pbp_all, dyads, keys)
    dkeys = [f"A.{k}" for k in keys] + [f"B.{k}" for k in keys]
    dtb = RL.Table.from_mapping(dprops, dkeys)
    relational = relational_candidates(dtb, keys, G.SEED, N_RELATIONAL_RULES)
    print(f"[corpus] {len(dyads)} eval dyads; {len(relational)} relational rules")

    plan = {"train-atoms": (atoms, ptrain), "train-flat": (flat_train, ptrain),
            "atoms": (atoms, peval), "flat-id": (flat_train, peval), "flat-ood": (flat_held, peval),
            "nested": (nested, peval), "relational": (relational, dprops)}
    allrules = {r.rule_id: r for rs, _ in plan.values() for r in rs}
    out = {}
    corpora = {}
    for name in SPLITS:
        rs, units = plan[name]
        st = {a: stratum_of(pool_by[a], design_for(name)) for a in train + evalp}
        unit_stratum = {**st, **{f"{x}+{y}": stratum[x] for x, y in dyads}}
        b = G.BLOCKS_PER_PROTEIN if name.startswith("train") else EVAL_BLOCKS_PER_UNIT
        asg = RL.assign_stratified(rs, units, unit_stratum, b=b, seed=G.SEED, max_items=MAX_ITEMS[name])
        asg.check()
        corpora[name] = (asg, units)
        sb = RL.stratum_balance(asg.items, unit_stratum)
        out[name] = _write_split(name, asg, allrules, {"n_candidate_rules": len(rs), "n_strata": asg.n_strata,
                                                       "stratum_max_abs_imbalance": sb["max_abs_imbalance"]})
        print(f"[corpus] {name:<12} {len(asg.items):>6} items, {len(asg.per_rule):>4} rules, "
              f"{len(asg.per_protein):>5} units, accept rate {out[name]['accept_rate']:.3f}, "
              f"config spread max {out[name]['config_spread_max']}, {asg.n_strata} strata, "
              f"worst per-(rule, stratum) imbalance {sb['max_abs_imbalance']:.0f}")

    # The leak a trained model could learn: shortcut policies fit on the TRAINING corpus where the
    # rules overlap, cross-fit within the split otherwise; and the analytic floor for comparison.
    for name in EVAL_SPLITS:
        asg, units = corpora[name]
        rc = RL.realized_shortcut_ceiling(asg.items, allrules, units, seed=G.SEED)
        out[name]["shortcut"] = rc
        out[name]["shortcut_excess"] = max(0.0, rc["ceiling"] - rc["analytic"])
        print(f"[corpus] {name:<12} shortcut {rc['ceiling']:.3f} vs analytic floor {rc['analytic']:.3f} "
              f"-> excess {out[name]['shortcut_excess']:.3f}; by op "
              f"{ {k: round(v, 3) for k, v in sorted(rc['by_op'].items())} }")
        json.dump(out[name], open(V3 / f"{name}.meta.json", "w"), indent=1)
    json.dump({"split": sp["stats"], "train_pairs": sorted(map(list, train_pairs)),
               "held_out_pairs": sorted(map(list, held)), "dyads": len(dyads),
               "train_proteins": train, "eval_proteins": evalp, "group_cap": MAX_PER_GROUP},
              open(V3 / "splits.json", "w"), indent=1)
    print(f"[corpus] -> {V3}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = ap.parse_args(argv)
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
