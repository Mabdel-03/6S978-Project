"""Composition consistency and decomposed accuracy, for any model that has answered the leaf-atom and
composition splits of a family (docs/OOD_EVAL_SUITE.md, "How to read a result").

    python -m dnaharness.bm.composition_consistency --family rulecomp --model qwen3-32b

For each composition item the model answered in `wt`, and each of whose leaves it answered in
`<family>-leafatoms`:
  direct       the model's own answer on the composition item, vs the truth
  decomposed   the TRUE rule applied to the model's OWN leaf answers, vs the truth -- what a recursive harness
               that uses this model as its child (one call per leaf, exact composition in code) would score
  consistent   direct answer == decomposed answer

Reading it:
  decomposed >> direct      the model can read the facts but does not compose them: a decomposing harness helps
  consistent high, both low the model composes but cannot read the facts: extraction is the bottleneck
  direct >> decomposed      the model answers the composition by a route other than its own fact readings
Unmapped answers (on either side) drop the item and are counted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from dnaharness.config import REPO_ROOT

FAMILIES = {"rulecomp": ["flat-id", "flat-ood", "nested", "relational"],
            "regcomp": ["pairs-id", "pairs-ood", "triads"]}


def _answers(family: str, model: str, cond: str = "wt"):
    """{item_id: (predicted label or None, index row)} for one dataset/condition."""
    from dnaharness.bm import collect
    idx = collect.load_index(family)
    ans = collect.load_answers(family, model)
    if not len(ans):
        return {}
    ans = ans[ans.run_condition == cond]
    df = collect.score_frame(idx, ans)
    return {r.item_id: (r.predicted if r.mapped else None, r) for r in df.itertuples()}


def leaf_key(family: str, row, prop: str) -> str:
    ent, p = prop.split(".", 1) if "." in prop else ("A", prop)
    if family == "rulecomp":
        acc = row.protein_a if ent == "A" else row.protein_b
        return f"{acc}|{p}"
    return f"{row.elements['ABC'.index(ent)]}|{p}"


def run(family: str, model: str) -> Dict[str, dict]:
    from dnaharness.bm.families.rulecomp import rules as RL
    leaf = {}
    for _iid, (pred, row) in _answers(f"{family}-leafatoms", model).items():
        leaf[row.leaf_key] = None if pred is None else (pred == "accept")
    out = {}
    for split in FAMILIES[family]:
        items = _answers(f"{family}-{split}", model)
        n = n_dir = n_dec = n_con = dropped = 0
        for _iid, (pred, row) in items.items():
            if pred is None:
                dropped += 1
                continue
            rule = RL.parse_rule(row.rule_id)
            vals: Dict[str, Optional[bool]] = {}
            for t in rule.leaves:
                vals[t.prop] = leaf.get(leaf_key(family, row, t.prop))
            if any(v is None for v in vals.values()):
                dropped += 1
                continue
            truth = row.gold["answer"] == "accept"
            direct = pred == "accept"
            dec = bool(rule.evaluate(vals))
            n += 1
            n_dir += direct == truth
            n_dec += dec == truth
            n_con += direct == dec
        out[split] = {"n": n, "dropped": dropped, "direct": n_dir / n if n else None,
                      "decomposed": n_dec / n if n else None, "consistent": n_con / n if n else None}
        print(f"[consistency] {family}-{split:<11} n={n:<5} dropped={dropped:<5} "
              + "  ".join(f"{k} {out[split][k]:.3f}" for k in ("direct", "decomposed", "consistent")
                          if out[split][k] is not None))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.family, a.model)
    out = Path(a.out or REPO_ROOT / f"results/bm/ood_suite/consistency_{a.family}_{a.model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
