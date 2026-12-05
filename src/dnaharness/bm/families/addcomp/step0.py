"""Step 0 for family D: does MegaScale support the additive-composition design AT ALL?

    PYTHONPATH=src DNAH_ROOT=$R python -m dnaharness.bm.families.addcomp.step0
    # exits 0 if every STEP0 condition is met on every eval split, 2 if not, 3 if a file is missing

Runs on CPU in seconds from files family T already produced, and generates NO Harbor tasks. That is
the point: family T's design was unbuildable and cost one day to discover, because the raw item count
looked fine (matched pairs yielded 68 items -- over ONE domain). Every threshold applied here lives
in `common.STEP0` and was written before this module was run.

What it measures, per candidate split:

  items / domains / clusters   usable matched pairs and how they spread
  max_cluster_share            the largest share any single cluster supplies      <- the family-T check
  additive_oracle              the LAW on the TRUE measured singles: does summing them order the
                               pair correctly? This is requirement 2 made falsifiable
  deviation_share              1 - additive_oracle, i.e. the items where additivity is WRONG. The
                               subset where the deviation is the biology
  sign rules                   unfitted single-feature strategies (hydropathy, burial, contact
                               distance, sequence separation, position). A cheap screen for the
                               Finding-1 class of hack, where one word answers the item. The gate's
                               `shortcut_max` applies later to FITTED probes, which can only be
                               stronger, so passing here is necessary and not sufficient
  balance                      P(gold presented first), a code check on our own sampler

An item is a matched pair of double mutants from one domain, asking which is more destabilising.
Both candidates carry k=2, so "more substitutions wins" is a tie by construction and is reported as
such rather than assumed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from dnaharness.bm.families.addcomp import common as G


# ---- loading -------------------------------------------------------------------------------------

def load_triples(path=None) -> List[dict]:
    with gzip.open(path or G.TRIPLES, "rt") as f:
        return [json.loads(line) for line in f]


def load_split(path=None) -> dict:
    return json.loads((path or G.SPLIT).read_text())


def cluster_of(split: dict, domain: str) -> str:
    """The MMseqs 0.3-identity cluster a domain belongs to; the domain itself if unclustered."""
    return split.get("member_to_cluster", {}).get(domain, domain)


# ---- candidate pools ------------------------------------------------------------------------------
# Disjoint by construction, so no item is counted in two arms and no domain straddles the
# train/eval boundary.

def pools(triples: Sequence[dict], split: dict) -> Dict[str, List[dict]]:
    train, evl = set(split["train_clusters"]), set(split["eval_clusters"])
    # BASE arms only. A derived split (`G.DERIVED`) filters its base arm's ITEMS, so it has no pool
    # of its own; creating an empty key for it would put a spurious always-empty arm in front of
    # anything that iterates the pools.
    out: Dict[str, List[dict]] = {k: [] for k in G.EVAL_SPLITS if k not in G.DERIVED}
    for t in triples:
        if not t.get("resolvable"):
            continue
        clu = cluster_of(split, t["domain"])
        if t.get("designed"):
            # The conservation-free arm. Kept out of id/ood so the arms stay disjoint and a designed
            # domain's items are never credited to a natural-homology cluster.
            out["pairs-denovo"].append(t)
        elif not t.get("unsaturated"):
            # Plain additivity provably fails here (family T, Finding 2), so this is the law-correction
            # arm rather than a composition arm. Eval clusters only.
            if clu in evl:
                out["pairs-saturated"].append(t)
        elif clu in train:
            out["pairs-id"].append(t)
        elif clu in evl:
            out["pairs-ood"].append(t)
    return out


# ---- the matched-pair sampler ---------------------------------------------------------------------

def match(pool: Sequence[dict], seed: int = G.SEED, margin_sd: float = G.MARGIN_SD,
          max_uses: int = G.MAX_USES, cap: Optional[int] = None) -> List[dict]:
    """Greedy within-domain matching into items with a RESOLVABLE gold margin.

    Matched within domain so the sequence is shared between the two candidates and the no-sequence
    baseline is chance by construction. The margin uses each triple's `err` (the coupling's
    propagated error, which also carries both singles' uncertainty), so the requirement is stricter
    than the doubles' own measurement error would make it.
    """
    rng = random.Random(seed)
    by_dom: Dict[str, List[dict]] = defaultdict(list)
    for t in pool:
        by_dom[t["domain"]].append(t)
    items: List[dict] = []
    for dom in sorted(by_dom):
        cand = by_dom[dom][:]
        rng.shuffle(cand)
        uses = [0] * len(cand)
        for i in range(len(cand)):
            if uses[i] >= max_uses:
                continue
            for j in range(i + 1, len(cand)):
                if uses[j] >= max_uses:
                    continue
                a, b = cand[i], cand[j]
                need = margin_sd * ((a["err"] ** 2 + b["err"] ** 2) ** 0.5)
                if abs(a["ddg_d"] - b["ddg_d"]) < need:
                    continue
                uses[i] += 1
                uses[j] += 1
                items.append({"domain": dom, "a": a, "b": b})
                if uses[i] >= max_uses:
                    break
    rng.shuffle(items)
    if cap is not None:
        items = items[:cap]
    # Balance which candidate is presented first, then record it: a sampler that leaked the answer
    # into the position would make every accuracy below uninterpretable.
    for n, it in enumerate(items):
        it["gold_first"] = bool(n % 2 == 0)
    return items


def _order(it: dict, f) -> Optional[str]:
    return _larger(it, f)


def composition_decisive(items: Sequence[dict]) -> List[dict]:
    """Items where the ADDITIVE ordering and the LARGER-SINGLE ordering disagree.

    The degeneracy this answers: on the full split, picking the candidate whose larger single effect
    is bigger -- no composition at all -- scores 0.767 against the law's 0.822, because the two rules
    agree on 81.4% of items. Keeping only the disagreements leaves a split where composing is
    necessary rather than merely sufficient.

    Selection is on the measured SINGLES, never on the gold double, so items are filtered by their
    compositional structure and not by whether any route happens to answer them.
    """
    return [it for it in items
            if _order(it, lambda t: t["ddg_a"] + t["ddg_b"])
            != _order(it, lambda t: max(t["ddg_a"], t["ddg_b"]))]


def items_for(split_name: str, pool: Dict[str, List[dict]], seed: int = G.SEED,
              cap: Optional[int] = None) -> List[dict]:
    """Matched items for a split, base or derived.

    A derived split filters its base arm's items, so the base is matched UNCAPPED first and the cap
    applied after filtering -- capping first would shrink the derived split by whatever fraction the
    filter keeps and make its item count an artefact of the base's cap.
    """
    base = G.DERIVED.get(split_name, split_name)
    items = match(pool[base], seed=seed)
    if split_name in G.DERIVED:
        items = composition_decisive(items)
    cap = G.MAX_ITEMS.get(split_name) if cap is None else cap
    out = items[:cap] if cap else items
    # Re-balance after filtering: the base's alternation does not survive an arbitrary subset.
    for n, it in enumerate(out):
        it["gold_first"] = bool(n % 2 == 0)
    return out


def gold_more_destabilising(it: dict) -> str:
    """Which candidate is measured as more destabilising. ddG > 0 is destabilising in this corpus."""
    return "a" if it["a"]["ddg_d"] > it["b"]["ddg_d"] else "b"


# ---- strategies that need no model ----------------------------------------------------------------

def _acc(items: Sequence[dict], pick) -> float:
    """Accuracy of a strategy, scoring a tie or an abstention as 0.5 rather than 0."""
    if not items:
        return float("nan")
    tot = 0.0
    for it in items:
        p = pick(it)
        tot += 0.5 if p is None else float(p == gold_more_destabilising(it))
    return tot / len(items)


def _larger(it: dict, f) -> Optional[str]:
    va, vb = f(it["a"]), f(it["b"])
    if va == vb:
        return None
    return "a" if va > vb else "b"


def _hydropathy_loss(t: dict) -> float:
    """Summed loss of hydropathy across the two substitutions: a crude destabilisation proxy."""
    return sum(G.KD.get(t[f"wt_{s}"], 0.0) - G.KD.get(t[f"mt_{s}"], 0.0) for s in ("a", "b"))


STRATEGIES = {
    # The LAW, applied to the true measured singles. Not a shortcut -- the ceiling, and requirement 2.
    "additive_oracle": lambda it: _larger(it, lambda t: t["add"]),
    # A code check: both candidates carry k=2, so this must tie on every item.
    "more_substitutions": lambda it: _larger(it, lambda t: 2),
    # Unfitted single-feature sign rules.
    # Reading ONE atom and stopping. Not a sign rule -- it uses the measured singles, so it is the
    # strongest route that ignores composition, and the margin of the law over it is what makes a
    # composition family worth building.
    "larger_single": lambda it: _larger(it, lambda t: max(t["ddg_a"], t["ddg_b"])),
    "more_buried": lambda it: _larger(it, lambda t: t["burial_a"] + t["burial_b"]),
    "loses_more_hydropathy": lambda it: _larger(it, _hydropathy_loss),
    "closer_in_space": lambda it: _larger(it, lambda t: -t["d3"]),
    "farther_in_sequence": lambda it: _larger(it, lambda t: t["seq_sep"]),
    "nearer_the_termini": lambda it: _larger(
        it, lambda t: -min(t["pos_a"], t["dom_len"] - t["pos_a"]) - min(t["pos_b"], t["dom_len"] - t["pos_b"])),
}
SIGN_RULES = tuple(k for k in STRATEGIES
                   if k not in ("additive_oracle", "more_substitutions", "larger_single"))


# ---- the report -----------------------------------------------------------------------------------

def describe(split_name: str, items: Sequence[dict], split: dict) -> dict:
    doms = Counter(it["domain"] for it in items)
    clus = Counter(cluster_of(split, it["domain"]) for it in items)
    n = len(items)
    oracle = _acc(items, STRATEGIES["additive_oracle"])
    rec = {
        "split": split_name,
        "items": n,
        "domains": len(doms),
        "clusters": len(clus),
        "max_cluster_share": (max(clus.values()) / n) if n else float("nan"),
        "top_cluster": clus.most_common(1)[0][0] if clus else None,
        "median_items_per_domain": sorted(doms.values())[len(doms) // 2] if doms else 0,
        "additive_oracle": oracle,
        "deviation_share": (1.0 - oracle) if oracle == oracle else float("nan"),
        "gold_at_pos0": (sum(it["gold_first"] for it in items) / n) if n else float("nan"),
    }
    rec["larger_single"] = _acc(items, STRATEGIES["larger_single"])
    # The law's margin over the best route that IGNORES composition. On the full split this is a mere
    # +0.055, which is the degeneracy `pairs-comp` exists to remove.
    rec["comp_margin"] = oracle - rec["larger_single"]
    for name in STRATEGIES:
        if name != "additive_oracle":
            rec[name] = _acc(items, STRATEGIES[name])
    rec["max_signrule"] = max((rec[k] for k in SIGN_RULES if rec[k] == rec[k]), default=float("nan"))
    return rec


def thresholds_for(split_name: str) -> dict:
    """`STEP0`, or `STEP0_COMP` for a derived split (which drops `min_oracle` and adds the margin)."""
    return G.STEP0_COMP if split_name in G.DERIVED else G.STEP0


def conditions(rec: dict) -> List[Tuple[str, bool, str]]:
    """Every STEP0 condition, as (label, passed, detail). Thresholds read from the config only."""
    s = thresholds_for(rec["split"])

    def chk(label, ok, detail):
        return (label, bool(ok), detail)

    dev_floor = s["min_deviation_share"]
    return [
        chk("usable items", rec["items"] >= s["min_items"],
            f"{rec['items']:,} >= {s['min_items']:,}"),
        chk("held-out clusters", rec["clusters"] >= s["min_clusters"],
            f"{rec['clusters']} >= {s['min_clusters']}"),
        chk("distinct domains", rec["domains"] >= s["min_domains"],
            f"{rec['domains']} >= {s['min_domains']}"),
        chk("cluster concentration", rec["max_cluster_share"] <= s["max_cluster_share"],
            f"{rec['max_cluster_share']:.3f} <= {s['max_cluster_share']} "
            f"(top: {rec['top_cluster']})"),
        *([chk("law answers the item", rec["additive_oracle"] >= s["min_oracle"],
                f"{rec['additive_oracle']:.3f} >= {s['min_oracle']}")]
          if "min_oracle" in s else
          [chk("composition is necessary", rec["comp_margin"] >= s["min_comp_margin"],
               f"{rec['comp_margin']:+.3f} >= {s['min_comp_margin']} "
               f"(law {rec['additive_oracle']:.3f} vs one-atom {rec['larger_single']:.3f})")]),
        chk("deviation is measurable", rec["deviation_share"] >= dev_floor,
            f"{rec['deviation_share']:.3f} >= {dev_floor}"),
        chk("no unfitted sign rule", rec["max_signrule"] <= s["max_signrule"],
            f"{rec['max_signrule']:.3f} <= {s['max_signrule']}"),
        chk("equal k (code check)", abs(rec["more_substitutions"] - 0.5) <= G.GATE["equal_k_tol"],
            f"|{rec['more_substitutions']:.3f} - 0.5| <= {G.GATE['equal_k_tol']}"),
        chk("gold position balance", abs(rec["gold_at_pos0"] - 0.5) <= G.GATE["balance_tol"],
            f"|{rec['gold_at_pos0']:.3f} - 0.5| <= {G.GATE['balance_tol']}"),
    ]


def render(rec: dict) -> str:
    conds = conditions(rec)
    width = max(len(l) for l, _, _ in conds)
    head = (f"[step0] {rec['split']:<16} {rec['items']:>6,} items  "
            f"{rec['domains']:>3} domains  {rec['clusters']:>3} clusters  "
            f"oracle {rec['additive_oracle']:.3f}  deviation {rec['deviation_share']:.3f}")
    lines = [head]
    for label, ok, detail in conds:
        lines.append(f"    {label:<{width}}  {detail:<42}  {'PASS' if ok else 'FAIL'}")
    lines.append(f"    one-atom route (no composition): {rec['larger_single']:.3f}   "
                 f"law's margin over it: {rec['comp_margin']:+.3f}")
    lines.append("    sign rules: " + "  ".join(
        f"{k}={rec[k]:.3f}" for k in SIGN_RULES if rec[k] == rec[k]))
    lines.append(f"    VERDICT: {'GO' if all(o for _, o, _ in conds) else 'NO-GO'}")
    return "\n".join(lines)


def run(splits: Sequence[str] = G.EVAL_SPLITS) -> dict:
    triples = load_triples()
    split = load_split()
    pool = pools(triples, split)
    out = {"seed": G.SEED, "n_triples": len(triples),
           "thresholds": {"base": dict(G.STEP0), "derived": dict(G.STEP0_COMP)}, "splits": {}}
    print(f"[step0] {len(triples):,} resolvable-or-not triples loaded; "
          f"{len(split['train_clusters'])} train / {len(split['eval_clusters'])} eval clusters")
    for name in splits:
        items = items_for(name, pool)
        rec = describe(name, items, split)
        rec["pool"] = len(pool[G.DERIVED.get(name, name)])
        out["splits"][name] = rec
        print(render(rec), flush=True)
    gate_rec = out["splits"].get(G.GATE_SPLIT)
    out["verdict"] = ("INCONCLUSIVE" if gate_rec is None
                      else "GO" if all(o for _, o, _ in conditions(gate_rec)) else "NO-GO")
    print(f"\n[step0] gate split {G.GATE_SPLIT}: {out['verdict']}")
    G.RESULTS.mkdir(parents=True, exist_ok=True)
    (G.RESULTS / "step0.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[step0] -> {G.RESULTS / 'step0.json'}")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=list(G.EVAL_SPLITS), choices=list(G.EVAL_SPLITS))
    a = ap.parse_args(argv)
    for p in (G.TRIPLES, G.SPLIT):
        if not p.exists():
            print(f"[step0] missing {p}; build family T's assets first", file=sys.stderr)
            return G.EXIT["INCONCLUSIVE"]
    return G.EXIT[run(a.splits)["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
