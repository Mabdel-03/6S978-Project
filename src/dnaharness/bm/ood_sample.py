"""One fixed evaluation sample for comparing models on the OOD suite, so every checkpoint answers the SAME items.

    python -m dnaharness.bm.ood_sample [--n 300] [--seed 20261128]

For each evaluation split: `n` items drawn (seeded) from the `wt` condition, and the same items' task names in
the shuffled and bio-removed conditions -- paired, so `wt - shuf` and `wt - no_bio` are within-item differences.
For the composition splits of families B and R, the sample also lists the leaf-atom tasks of every sampled
item, which is what composition consistency and decomposed accuracy join on.

Output: results/bm/ood_suite/sample.json = {dataset_family: {condition: [task_name, ...]}}.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from dnaharness.config import REPO_ROOT

SPLITS = {
    "rulecomp": (["atoms", "flat-id", "flat-ood", "nested", "relational"], ("wt", "shuf_prot", "no_prot")),
    "mutcomp": (["singles", "k2", "deep"], ("wt", "shuf_bio", "no_bio")),
    "regcomp": (["atoms", "pairs-id", "pairs-ood", "triads"], ("wt", "shuf_dna", "no_dna")),
}
LEAF_SPLITS = {"rulecomp": ("flat-id", "flat-ood", "nested", "relational"),
               "regcomp": ("pairs-id", "pairs-ood", "triads")}
OUT = REPO_ROOT / "results/bm/ood_suite/sample.json"


def _index(family: str):
    from dnaharness.bm.collect import load_index
    return load_index(family)


def leaf_keys(fam: str, row) -> list:
    from dnaharness.bm.families.rulecomp import rules as RL
    rule = RL.parse_rule(row["rule_id"])
    out = []
    for t in rule.leaves:
        ent, p = t.prop.split(".", 1) if "." in t.prop else ("A", t.prop)
        if fam == "rulecomp":
            out.append(f"{row['protein_a'] if ent == 'A' else row['protein_b']}|{p}")
        else:
            out.append(f"{row['elements']['ABC'.index(ent)]}|{p}")
    return out


def build(n: int, seed: int) -> dict:
    rng = random.Random(seed)
    sample = {}
    for fam, (splits, conds) in SPLITS.items():
        leaves = set()
        for s in splits:
            name = f"{fam}-{s}"
            idx = _index(name)
            by = defaultdict(dict)
            for r in idx.to_dict("records"):
                by[r["item_id"]][r["condition"]] = r
            items = sorted(i for i, c in by.items() if all(k in c for k in conds))
            rng.shuffle(items)
            pick = sorted(items[:n])
            sample[name] = {c: [by[i][c]["task_name"] for i in pick] for c in conds}
            if s in LEAF_SPLITS.get(fam, ()):
                for i in pick:
                    leaves.update(leaf_keys(fam, by[i]["wt"]))
            print(f"[sample] {name:<22} {len(pick)} items x {len(conds)} conditions")
        if fam in LEAF_SPLITS:
            name = f"{fam}-leafatoms"
            idx = _index(name)
            lk = dict(zip(idx.leaf_key, idx.task_name))
            sample[name] = {"wt": sorted(lk[k] for k in leaves if k in lk)}
            print(f"[sample] {name:<22} {len(sample[name]['wt'])} leaf tasks (of {len(leaves)} leaves)")
    return sample


# Answer-format re-renderings (W1): each maps to the BINARY split it re-renders, plus its own conditions.
#   *-pick   two candidate entities, "which one satisfies the criterion?"  (changes tokens AND structure)
#   *-codes  the same single entity and the same binary decision, with opaque answer codes
#            (changes ONLY the answer vocabulary, so it dissociates a token-level `accept` prior from a
#            semantic yes-bias, and works for the single-input models Evolla and ChatNT)
PICK_SPLITS = {
    "rulecomp-flat-id-pick": ("rulecomp-flat-id", ("wt", "no_prot")),
    "regcomp-atoms-pick": ("regcomp-atoms", ("wt", "no_dna")),
    "rulecomp-atoms-codes": ("rulecomp-atoms", ("wt", "no_prot")),
    "rulecomp-flat-id-codes": ("rulecomp-flat-id", ("wt", "no_prot")),
}


def add_pick_splits(path: Path = OUT) -> dict:
    """Append the forced-choice splits to the EXISTING sample, on exactly the `item_id`s their binary
    counterparts were sampled on.

    Deliberately NOT part of `build()`. The fixed sample is the comparison basis for every published
    cell in `results/bm/final_eval`, and `build()` re-draws every split from a seeded shuffle, so
    re-running it to add a split would silently move all the others and invalidate the matrix. This
    function only adds keys, and asserts that the pick split covers the binary split's sampled items
    exactly -- a partial cover would make the format comparison unpaired, which is the one property the
    whole experiment depends on.
    """
    sample = json.load(open(path))
    for pick, (binary, conds) in PICK_SPLITS.items():
        if binary not in sample:
            raise KeyError(f"{binary} missing from {path}; build the base sample first")
        bidx = {r["task_name"]: r["item_id"] for r in _index(binary).to_dict("records")}
        want = [bidx[t] for t in sample[binary]["wt"]]
        pidx = _index(pick).to_dict("records")
        by = defaultdict(dict)
        for r in pidx:
            by[r["item_id"]][r["condition"]] = r["task_name"]
        missing = [i for i in want if not all(c in by.get(i, {}) for c in conds)]
        if missing:
            raise AssertionError(f"{pick}: {len(missing)}/{len(want)} sampled items lack a pick rendering "
                                 f"in all of {conds}; the comparison would not be paired")
        sample[pick] = {c: [by[i][c] for i in want] for c in conds}
        print(f"[sample] {pick:<24} {len(want)} items x {len(conds)} conditions (paired to {binary})")
    json.dump(sample, open(path, "w"), indent=1)
    return sample


def tasks_for(family: str, condition: str, path: Path = OUT) -> list:
    return json.load(open(path))[family][condition]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--add-picks", action="store_true",
                    help="append the forced-choice splits to the existing sample without re-drawing it")
    a = ap.parse_args(argv)
    if a.add_picks:
        add_pick_splits()
        return
    s = build(a.n, a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(OUT, "w"), indent=1)
    print(f"[sample] -> {OUT}  ({sum(len(v) for c in s.values() for v in c.values())} task instances)")


if __name__ == "__main__":
    main()
