"""Stage 1 of bm-regcomp: lentiMPRA -> three-valued activity facts -> element split -> six corpora.

    python -m dnaharness.bm.families.regcomp.build build

Elements are matched across the three cell-type tables on their strand-collapsed SEQUENCE, never on
`seq_id`: the IDs are not comparable across cell types (HepG2/WTC11 share no IDs while sharing 4,868
sequences). The tables' own `fold` column is not a split either -- for elements in two tables it agrees only
~10% of the time, i.e. folds were assigned per table at random -- so the split is built here: a seeded hash of
the canonical sequence, then a purge of every eval element that shares any 40-mer with a train element,
because overlapping genomic tiles share long exact stretches.

Units are tuples of DISTINCT elements: dyads for depth-1 rules, triads for depth-2. Leaf properties are
`A.<cell>`, `B.<cell>`, `C.<cell>`. The corpora reuse family B's construction unchanged
(`rulecomp.rules.assign_config_balanced`), so the same three invariants hold: rule text alone, the elements
alone, and any reader that skips a leaf are all held to chance or to the operator's arithmetic floor.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.regcomp import common as G     # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL     # noqa: E402

COMP = str.maketrans("ACGTN", "TGCAN")


def canon(s: str) -> str:
    r = s.translate(COMP)[::-1]
    return min(s, r)


def _h(seed: int, s: str) -> float:
    return int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:12], 16) / float(16 ** 12)


def load_pool():
    """{key: {"seq", "HepG2", "K562", "WTC11" (raw activity or None)}} over every element in any table."""
    import pandas as pd
    pool: Dict[str, dict] = {}
    for c in G.CELLS:
        t = pd.read_csv(G.RAW / f"{c}_averaged.tsv", sep="\t")
        t = t[t.rev == 0]
        for s, v in zip(t.seq, t.mean_value):
            k = canon(s)
            e = pool.setdefault(k, {"seq": s, **{x: None for x in G.CELLS}})
            e[c] = float(v)
    return pool


def facts(pool: Dict[str, dict]) -> Dict[str, Dict[str, Optional[bool]]]:
    import numpy as np
    out = {k: {} for k in pool}
    for c in G.CELLS:
        vals = np.array([e[c] for e in pool.values() if e[c] is not None])
        lo, hi = np.quantile(vals, G.LO_Q), np.quantile(vals, G.HI_Q)
        for k, e in pool.items():
            v = e[c]
            out[k][c] = None if v is None else (True if v >= hi else (False if v <= lo else None))
    return out


def kmer_hashes(seq: str, k: int):
    import numpy as np
    s = canon(seq)
    r = s.translate(COMP)[::-1]
    hs = set()
    for x in (s, r):
        for i in range(len(x) - k + 1):
            hs.add(hash(x[i:i + k]) & 0x7FFFFFFFFFFFFFFF)
    return np.fromiter(hs, dtype=np.int64)


def element_split(keys: Sequence[str], pool, seed: int):
    import numpy as np
    side = {k: ("eval" if _h(seed, k) < G.EVAL_FRACTION else "train") for k in keys}
    train = [k for k in keys if side[k] == "train"]
    tr_h = np.unique(np.concatenate([kmer_hashes(pool[k]["seq"], G.OVERLAP_K) for k in train]))
    cand = [k for k in keys if side[k] == "eval"]
    parts = [kmer_hashes(pool[k]["seq"], G.OVERLAP_K) for k in cand]
    owner = np.repeat(np.arange(len(cand)), [len(x) for x in parts])
    # ONE membership test over every eval k-mer at once. Calling np.isin per element (the first version)
    # re-sorted the ~100M train hashes on every call and never finished.
    hit = np.isin(np.concatenate(parts), tr_h)
    bad = np.zeros(len(cand), bool)
    bad[np.unique(owner[hit])] = True
    ev = [k for k, b in zip(cand, bad) if not b]
    return train, ev, int(bad.sum())


def gc(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / max(1, len(seq))


def tuples(keys: Sequence[str], n: int, seed: int, stratum: Dict[str, str] = None) -> List[Tuple[str, ...]]:
    """Disjoint n-tuples of distinct elements; with `stratum`, every member shares one stratum."""
    rng = random.Random(seed)
    groups: Dict[str, List[str]] = {}
    for k in sorted(keys):
        groups.setdefault(stratum[k] if stratum else "", []).append(k)
    out = []
    for g in sorted(groups):
        a = groups[g]
        rng.shuffle(a)
        out += [tuple(a[i:i + n]) for i in range(0, len(a) - n + 1, n)]
    return out


def atoms_corpus(elements: Sequence[str], fx, stratum: Dict[str, str], n_items: int, seed: int) -> List[dict]:
    """Single-fact items, balanced per (cell type, GC stratum) -- per-RULE balance, no per-element balance.

    Per-element balance is the wrong invariant for atoms here: it would require each element to be high in one
    cell type and low in another, which is exactly the rare discordant configuration (the first build produced
    40 items). An element's general strength is what an extraction question asks for, so reading it is reading
    the biological input. The composition splits keep per-unit balance in full."""
    rng = random.Random(seed)
    cells = list(G.CELLS)
    strata = sorted(set(stratum[k] for k in elements))
    per = max(1, n_items // (2 * len(cells) * len(strata)))
    out = []
    for c in cells:
        for s in strata:
            hi = [k for k in elements if stratum[k] == s and fx[k][c] is True]
            lo = [k for k in elements if stratum[k] == s and fx[k][c] is False]
            rng.shuffle(hi)
            rng.shuffle(lo)
            m = min(per, len(hi), len(lo))
            out += [{"rule": c, "unit": k, "answer": True} for k in hi[:m]]
            out += [{"rule": c, "unit": k, "answer": False} for k in lo[:m]]
    rng.shuffle(out)
    return out


def unit_props(units, fx, names=("A", "B", "C")):
    out = {}
    for u in units:
        out["+".join(u)] = {f"{names[i]}.{c}": fx[k][c] for i, k in enumerate(u) for c in G.CELLS}
    return out


def pair_rules(cell_pairs) -> List[RL.Rule]:
    out = []
    for c1, c2 in cell_pairs:
        for n1, n2 in itertools.product([False, True], repeat=2):
            for op in RL.OPS:
                out.append(RL.Rule(op, (RL.Term(f"A.{c1}", n1), RL.Term(f"B.{c2}", n2))))
    return sorted({r.rule_id: r for r in out}.values(), key=lambda r: r.rule_id)


def triad_rules(max_ceiling: float = 5 / 6 + 1e-9) -> List[RL.Rule]:
    out = []
    for c1, c2, c3 in itertools.product(G.CELLS, repeat=3):
        for n in itertools.product([False, True], repeat=3):
            for o1 in RL.OPS:
                for o2 in RL.OPS:
                    r = RL.Rule(o1, (RL.Term(f"A.{c1}", n[0]),
                                     RL.Rule(o2, (RL.Term(f"B.{c2}", n[1]), RL.Term(f"C.{c3}", n[2])))))
                    if RL.subset_ceiling(r)["ceiling"] <= max_ceiling:
                        out.append(r)
    return sorted({r.rule_id: r for r in out}.values(), key=lambda r: r.rule_id)


def cmd_build(a):
    pool = load_pool()
    fx = facts(pool)
    keys = sorted(pool)
    rng = random.Random(G.SEED)
    train, ev, purged = element_split(keys, pool, G.SEED)
    rng.shuffle(train)
    rng.shuffle(ev)
    train, ev = sorted(train[:G.MAX_ELEMENTS["train"]]), sorted(ev[:G.MAX_ELEMENTS["eval"]])
    print(f"[regcomp] {len(pool)} elements; split {len(train)} train / {len(ev)} eval (subsampled), "
          f"{purged} eval elements purged for sharing a {G.OVERLAP_K}-mer with train")
    known = {c: sum(1 for k in keys if fx[k][c] is not None) for c in G.CELLS}
    print(f"[regcomp] known facts per cell type: {known}")

    held = {G.HELD_OUT_CELL_PAIR, G.HELD_OUT_CELL_PAIR[::-1]}
    all_pairs = list(itertools.product(G.CELLS, repeat=2))
    train_pairs = [p for p in all_pairs if p not in held]
    r_pairs_train, r_pairs_held, r_triads = pair_rules(train_pairs), pair_rules(sorted(held)), triad_rules()
    # GC-tercile strata: within each, every rule is exactly balanced, so a shallow GC heuristic cannot stand in
    # for reading the sequence (GC is the only sequence covariate: every element is 230 bp).
    import numpy as np
    gcs = np.array([gc(pool[k]["seq"]) for k in train + ev])
    cut = np.quantile(gcs, [1 / 3, 2 / 3])
    gstr = {k: ("G1" if gc(pool[k]["seq"]) <= cut[0] else ("G2" if gc(pool[k]["seq"]) <= cut[1] else "G3"))
            for k in train + ev}
    t_dy_tr, t_dy_ev = tuples(train, 2, G.SEED + 1, gstr), tuples(ev, 2, G.SEED + 2, gstr)
    t_tri = tuples(ev, 3, G.SEED + 3, gstr)
    dy_tr, dy_ev, tri_ev = unit_props(t_dy_tr, fx), unit_props(t_dy_ev, fx), unit_props(t_tri, fx)
    ustr = {**gstr, **{"+".join(t): gstr[t[0]] for t in t_dy_tr + t_dy_ev + t_tri}}
    plan = {"train-pairs": (r_pairs_train, dy_tr), "pairs-id": (r_pairs_train, dy_ev),
            "pairs-ood": (r_pairs_held, dy_ev), "triads": (r_triads, tri_ev)}
    print(f"[regcomp] rules: {len(r_pairs_train)} pair rules over {len(train_pairs)} trained cell-type pairs, "
          f"{len(r_pairs_held)} over the held-out pair {sorted(held)}, {len(r_triads)} triad rules")
    G.V1.mkdir(parents=True, exist_ok=True)
    allr = {r.rule_id: r for rs, _ in plan.values() for r in rs}
    meta = {"n_elements": len(pool), "n_train": len(train), "n_eval": len(ev), "n_purged": purged,
            "train_cell_pairs": train_pairs, "held_out_cell_pairs": sorted(held), "gc_tercile_cuts": cut.tolist(),
            "splits": {}}
    for name, elems in (("train-atoms", train), ("atoms", ev)):
        rows = atoms_corpus(elems, fx, gstr, G.MAX_ITEMS[name], G.SEED + (0 if name == "atoms" else 9))
        with open(G.V1 / f"{name}.items.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"split": name, "rule_id": f"is({r['rule']})", "unit": r["unit"],
                                     "elements": [r["unit"]], "answer": "accept" if r["answer"] else "reject"}) + "\n")
        acc = sum(r["answer"] for r in rows) / max(1, len(rows))
        meta["splits"][name] = {"n_items": len(rows), "n_rules": 3, "n_units": len({r["unit"] for r in rows}),
                                "accept_rate": acc, "config_spread_max": 0, "shortcut": 0.5, "shortcut_analytic": 0.5,
                                "shortcut_excess": 0.0, "balance": "per (cell type, GC stratum); no per-element balance"}
        print(f"[regcomp] {name:<12} {len(rows):>6} items, 3 rules, {meta['splits'][name]['n_units']:>6} units, "
              f"accept {acc:.3f} (per-rule balanced within GC strata)", flush=True)
    for name in ("train-pairs", "pairs-id", "pairs-ood", "triads"):
        rs, units = plan[name]
        asg = RL.assign_stratified(rs, units, ustr, b=2 if name.startswith("train") else 4, seed=G.SEED,
                                   max_items=G.MAX_ITEMS[name])
        asg.check()
        rc = RL.realized_shortcut_ceiling(asg.items, allr, units, seed=G.SEED) if "train" not in name else None
        with open(G.V1 / f"{name}.items.jsonl", "w") as fh:
            for it in asg.items:
                fh.write(json.dumps({"split": name, "rule_id": it.rule_id, "unit": it.protein,
                                     "elements": it.protein.split("+"),
                                     "answer": "accept" if it.answer else "reject"}) + "\n")
        m = {"n_items": len(asg.items), "n_rules": len(asg.per_rule), "n_units": len(asg.per_protein),
             "accept_rate": (sum(i.answer for i in asg.items) / len(asg.items)) if asg.items else None,
             "config_spread_max": asg.config_spread_max,
             "gc_stratum_max_abs_imbalance": RL.stratum_balance(asg.items, ustr)["max_abs_imbalance"]}
        if rc:
            m.update(shortcut=rc["ceiling"], shortcut_analytic=rc["analytic"],
                     shortcut_excess=max(0.0, rc["ceiling"] - rc["analytic"]), shortcut_by_op=rc["by_op"])
        meta["splits"][name] = m
        print(f"[regcomp] {name:<12} {m['n_items']:>6} items, {m['n_rules']:>4} rules, {m['n_units']:>6} units, "
              f"accept {m['accept_rate']:.3f}, spread {m['config_spread_max']}"
              + (f", shortcut {rc['ceiling']:.3f} vs floor {rc['analytic']:.3f}" if rc else ""), flush=True)
    with open(G.V1 / "nt_jobs.jsonl", "w") as fh:
        for k in sorted(set(train) | set(ev)):
            fh.write(json.dumps({"key": k[:24] + hashlib.sha1(k.encode()).hexdigest()[:16], "sequence": pool[k]["seq"]}) + "\n")
    with open(G.V1 / "elements.jsonl", "w") as fh:
        for k in sorted(set(train) | set(ev)):
            fh.write(json.dumps({"key": k, "emb_key": k[:24] + hashlib.sha1(k.encode()).hexdigest()[:16],
                                 "seq": pool[k]["seq"], "side": "train" if k in set(train) else "eval",
                                 **{c: pool[k][c] for c in G.CELLS}, **{f"fact_{c}": fx[k][c] for c in G.CELLS}}) + "\n")
    json.dump(meta, open(G.V1 / "split.json", "w"), indent=1)
    print(f"[regcomp] -> {G.V1}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = ap.parse_args(argv)
    {"build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
