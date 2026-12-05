"""Stage 2 of bm-regcomp: Harbor tasks for the six corpora.

    python -m dnaharness.bm.families.regcomp.tasks write [--splits ...] [--overwrite]

Each task shows one, two or three regulatory elements as opaque DNA handles with per-item codes, and a
criterion over their measured activity. Conditions (evaluation splits; training splits are `wt` only):

  wt         handles + criterion
  shuf_dna   every handle resolves to a base-shuffled sequence: GC content kept, every motif destroyed
  no_dna     codes and criterion only -- chance by construction, so above chance is a prompt leak
  conf_dna   one element replaced by another evaluation element whose fact flips the answer; `gold` is
             the answer the SHOWN elements imply, `gold_b` the original
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.regcomp import common as G     # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL     # noqa: E402

LABELS = ["accept", "reject"]
EVAL_CONDS = ["wt", "shuf_dna", "no_dna", "conf_dna"]
TRAIN = ("train-atoms", "train-pairs")
ROLES = ("A", "B", "C")

INSTRUCTION = """# Regulatory element criterion check

`/app/inputs.json` (also at `environment/inputs.json`) describes {what} from a massively parallel reporter
assay (lentiMPRA), in which each 230-bp element was placed upstream of a reporter gene and its expression
measured in human cells:

- `elements`: {elem_desc}
- `criterion`: the condition, also reproduced below.

An element "drives high expression" in a cell type if its measured activity there is in the top quarter of all
assayed elements in that cell type, and "low expression" if in the bottom quarter. Elements in the middle half of
a cell type never appear in a criterion about that cell type.

The {subject} is ACCEPTED if and only if the criterion below holds.

Criterion:

{criterion}

Write exactly one word, `accept` or `reject`, to `/logs/agent/answer.txt`. You may reason first; if you do, put
the final word after an `Answer:` line.
"""


PICK_INSTRUCTION = """# Regulatory element criterion check

`/app/inputs.json` (also at `environment/inputs.json`) describes two 230-bp elements from a massively
parallel reporter assay (lentiMPRA), in which each element was placed upstream of a reporter gene and its
expression measured in human cells:

- `elements`: {elem_desc}
- `criterion`: the condition, also reproduced below.

An element "drives high expression" in a cell type if its measured activity there is in the top quarter of all
assayed elements in that cell type, and "low expression" if in the bottom quarter. Elements in the middle half of
a cell type never appear in a criterion about that cell type.

An element SATISFIES the criterion if and only if the condition below holds of that element -- "it" refers to
whichever element is being considered.

Criterion:

{criterion}

One of the two elements satisfies the criterion; the other does not.
{answer}"""


def write_pick_split(split: str = "atoms", *, overwrite: bool, limit: int = 0) -> dict:
    """Forced-choice rendering of `regcomp-atoms`: the SAME single-cell criterion over the SAME items,
    asked as "which of these two elements satisfies it?".

    Rationale and controls are as in `rulecomp.tasks.write_pick_split` (see docs/FINAL_EVAL.md on the
    verdict collapse). Two deliberate differences from the rulecomp case:

      - the criterion cannot stay byte-identical here, because the binary split names the single
        element's code ("element RIJ8 drives high expression in ..."). The pick form swaps that one code
        reference for a pronoun ("it drives high expression in ..."), which is the same convention
        rulecomp's binary split already uses, and is the minimal possible change;
      - only `atoms` is supported. At `pairs`/`triads` a candidate would be a SET of elements, which the
        flat `elements` input list cannot express and `ood_prompt.bio_entries` would not render.
    """
    import pandas as pd
    from dnaharness.bm import pairwise as P
    from dnaharness.bm.harbor import TaskWriter

    if split != "atoms":
        raise ValueError("a 2-candidate pick needs one element per candidate; only `atoms` qualifies "
                         "(pairs/triads candidates would be element SETS)")
    els = {e["key"]: e for e in map(json.loads, open(G.V1 / "elements.jsonl"))}
    items = [json.loads(l) for l in open(G.V1 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    eval_keys = [k for k, e in els.items() if e["side"] == "eval"]
    family = f"regcomp-{split}-pick"
    w = TaskWriter(family, access="eval", overwrite=overwrite)
    rng = random.Random(G.SEED)

    resolved, n_missing = [], 0
    for it in items:
        rule = RL.parse_rule(it["rule_id"])
        cell = rule.prop
        want = it["answer"] != "accept"                 # the partner must flip the answer
        order = eval_keys[:]
        rng.shuffle(order)
        partner = next((y for y in order if y not in it["elements"] and els[y][f"fact_{cell}"] is want),
                       None)
        if partner is None:
            n_missing += 1
            continue
        resolved.append((it, cell, partner))
    slots = P.balanced_gold_positions([f"{split}:{it['rule_id']}:{it['unit']}" for it, _, _ in resolved],
                                      2, seed=G.SEED)

    manifest = []
    for it, cell, partner in resolved:
        item_id = f"{split}:{it['rule_id']}:{it['unit']}"
        crit = f"it drives high expression in {G.CELL_TEXT[cell]}"
        a_sat = it["answer"] == "accept"
        winner = it["elements"][0] if a_sat else partner
        loser = partner if a_sat else it["elements"][0]
        gold_slot = slots[item_id]
        keys = [None, None]
        keys[gold_slot], keys[1 - gold_slot] = winner, loser
        codes = P.assign_codes(item_id, 2, key=family, forbidden_text=[crit])
        gold = {"scorer": "pick", "answer": codes[gold_slot], "options": list(codes)}
        for cond in ("wt", "no_dna"):
            entries, payload = [], {}
            for i, (code, k) in enumerate(zip(codes, keys)):
                e = {"code": code}
                if cond != "no_dna":
                    h = w.handle("DNA", item_id, ROLES[i],
                                 hashlib.sha1(els[k]["seq"].encode()).hexdigest())
                    payload[h] = {"kind": "dna", "sequence": els[k]["seq"], "element": k,
                                  "role": ROLES[i], "shuffled": False}
                    e["dna"] = h
                entries.append(e)
            elem_desc = ("two elements, each with a `code` and an opaque `dna` handle (a DNA encoder reads "
                         "its 230-bp sequence; the sequence itself is not shown)."
                         if cond != "no_dna" else "two elements, each with a `code`.")
            w.add(condition=cond, item_id=item_id, inputs={"elements": entries, "criterion": crit},
                  gold=gold, solution=gold["answer"],
                  instruction=PICK_INSTRUCTION.format(
                      elem_desc=elem_desc, criterion=crit,
                      answer=P.ANSWER_BLOCK.format(codes=", ".join(f"`{c}`" for c in codes)).strip()),
                  payload=payload if cond != "no_dna" else {},
                  index={"rule_id": it["rule_id"], "op": rule.op, "depth": rule.depth,
                         "arity": rule.arity, "unit": it["unit"], "elements": list(keys),
                         "cand_codes": list(codes), "cand_ids": list(keys),
                         "answer_slot": gold_slot, "answer_code": codes[gold_slot],
                         "leaf_values": {f"A.{cell}": True}, "rc_split": f"{split}-pick",
                         "pick_of": f"regcomp-{split}", "binary_answer": it["answer"],
                         "winner": winner, "loser": loser,
                         "cluster": "+".join(sorted(keys))},
                  split="eval")
        manifest.append({"item_id": item_id, "split": f"{split}-pick", "rule_id": it["rule_id"],
                         "unit": it["unit"], "answer_code": codes[gold_slot], "answer_slot": gold_slot,
                         "winner": winner, "loser": loser})
    res = w.close()
    out = G.V1 / f"{split}-pick.manifest.parquet"
    pd.DataFrame(manifest).to_parquet(out)
    res.update(split=f"{split}-pick", conditions=["wt", "no_dna"], n_items=len(resolved),
               partner_missing=n_missing,
               gold_at_pos0=sum(1 for v in slots.values() if v == 0) / max(1, len(slots)),
               manifest=str(out))
    print(json.dumps(res), flush=True)
    return res


def _shuf(seq: str, key: str) -> str:
    s = list(seq)
    random.Random(int(hashlib.sha256(f"shuf|{key}".encode()).hexdigest()[:12], 16)).shuffle(s)
    return "".join(s)


def criterion_text(rule, codes: Dict[str, str]) -> str:
    def phrase(t: RL.Term) -> str:
        ent, _cell = t.prop.split(".", 1) if "." in t.prop else ("A", t.prop)
        prop = t.prop if "." in t.prop else f"A.{t.prop}"
        return G.phrase(prop, t.negated, codes[ent])
    return "\n".join(rule.outline(phrase))


def write_split(split: str, *, overwrite: bool, limit: int = 0) -> dict:
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.pairwise import assign_codes
    els = {e["key"]: e for e in map(json.loads, open(G.V1 / "elements.jsonl"))}
    items = [json.loads(l) for l in open(G.V1 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    eval_keys = [k for k, e in els.items() if e["side"] == "eval"]
    is_train = split in TRAIN
    conds = ["wt"] if is_train else EVAL_CONDS
    w = TaskWriter(f"regcomp-{split}", access="train" if is_train else "eval", overwrite=overwrite)
    rng = random.Random(G.SEED)

    def facts_of(keys: List[str]) -> Dict[str, Optional[bool]]:
        return {f"{ROLES[i]}.{c}": els[k][f"fact_{c}"] for i, k in enumerate(keys) for c in G.CELLS}

    manifest, n_conf_missing = [], 0
    for it in items:
        rule = RL.parse_rule(it["rule_id"])
        keys = it["elements"]
        n = len(keys)
        item_id = f"{split}:{it['rule_id']}:{it['unit']}"
        codes = assign_codes(item_id, max(2, n), key=f"regcomp-{split}")[:n]
        codemap = {ROLES[i]: codes[i] for i in range(n)}
        if isinstance(rule, RL.Atom):                         # atom props are bare cell names; role A
            crit = G.phrase(f"A.{rule.prop}", False, codes[0])
        else:
            crit = criterion_text(rule, codemap)
        gold = {"scorer": "binary", "answer": it["answer"], "labels": LABELS}

        def evaluate(ks):
            fx = facts_of(ks)
            if isinstance(rule, RL.Atom):
                return fx[f"A.{rule.prop}"]
            return rule.evaluate(fx)
        partner, slot = None, None
        for cond in conds:
            shown, gold_c, gold_b = list(keys), gold, None
            if cond == "conf_dna":
                if partner is None:
                    want = it["answer"] != "accept"
                    order = eval_keys[:]
                    rng.shuffle(order)
                    for y in order:
                        if y in keys:
                            continue
                        s0 = rng.randrange(n)
                        trial = list(keys)
                        trial[s0] = y
                        if evaluate(trial) is want:
                            partner, slot = y, s0
                            break
                if partner is None:
                    n_conf_missing += 1
                    continue
                shown[slot] = partner
                gold_c = {"scorer": "binary", "answer": "reject" if it["answer"] == "accept" else "accept",
                          "labels": LABELS}
                gold_b = gold
            entries, payload = [], {}
            for i, (code, k) in enumerate(zip(codes, shown)):
                e = {"code": code}
                if cond != "no_dna":
                    seq = els[k]["seq"]
                    if cond == "shuf_dna":
                        seq = _shuf(seq, k)
                    h = w.handle("DNA", item_id, ROLES[i], hashlib.sha1(seq.encode()).hexdigest())
                    payload[h] = {"kind": "dna", "sequence": seq, "element": k, "role": ROLES[i],
                                  "shuffled": cond == "shuf_dna"}
                    e["dna"] = h
                entries.append(e)
            r2 = random.Random(int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16))
            r2.shuffle(entries)                               # presentation order carries nothing
            what = "one regulatory element" if n == 1 else f"{n} regulatory elements"
            desc = ("each with a `code` used in the criterion and an opaque `dna` handle (a DNA encoder reads the "
                    "sequence; the sequence itself is not shown)." if cond != "no_dna"
                    else "each with a `code` used in the criterion.")
            subject = "element" if n == 1 else "set of elements"
            inputs = {"elements": entries, "criterion": crit}
            idx = {"rule_id": it["rule_id"], "unit": it["unit"], "elements": keys, "shown": shown,
                   "op": rule.op, "depth": rule.depth, "arity": rule.arity, "rc_split": split,
                   "cluster": "+".join(sorted(keys)), "leaf_values": facts_of(keys)}
            if gold_b is not None:
                idx["gold_b"] = gold_b
            w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold_c,
                  instruction=INSTRUCTION.format(what=what, elem_desc=desc, subject=subject, criterion=crit),
                  solution=gold_c["answer"], payload=payload, index=idx, split="train" if is_train else "eval")
        manifest.append({"item_id": item_id, "split": split, "rule_id": it["rule_id"], "unit": it["unit"],
                         "answer": it["answer"], "op": rule.op, "depth": rule.depth})
    res = w.close()
    pd.DataFrame(manifest).to_parquet(G.V1 / f"{split}.manifest.parquet")
    res.update(split=split, n_items=len(items), conditions=conds, conf_missing=n_conf_missing)
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("write")
    s.add_argument("--splits", nargs="+", default=list(G.SPLITS))
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    s2 = sub.add_parser("leafatoms")
    s2.add_argument("--overwrite", action="store_true")
    s3 = sub.add_parser("pick")                 # forced-choice rendering (W1); atoms only
    s3.add_argument("--splits", nargs="+", default=["atoms"])
    s3.add_argument("--overwrite", action="store_true")
    s3.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "leafatoms":
        write_leafatoms(overwrite=a.overwrite)
        return
    if a.cmd == "pick":
        for sp in a.splits:
            write_pick_split(sp, overwrite=a.overwrite, limit=a.limit)
        return
    for sp in a.splits:
        write_split(sp, overwrite=a.overwrite, limit=a.limit)


COMPOSITION_SPLITS = ("pairs-id", "pairs-ood", "triads")


def write_leafatoms(*, overwrite: bool) -> dict:
    """`bm-regcomp-leafatoms`: one single-fact question per (element, cell type) a composition item mentions --
    the join set for composition consistency and the child calls of a decomposing harness (see the rulecomp
    counterpart). Unbalanced by design; a diagnostic, not a headline split."""
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.pairwise import assign_codes
    els = {e["key"]: e for e in map(json.loads, open(G.V1 / "elements.jsonl"))}
    leaves = {}
    for split in COMPOSITION_SPLITS:
        for it in map(json.loads, open(G.V1 / f"{split}.items.jsonl")):
            rule = RL.parse_rule(it["rule_id"])
            for t in rule.leaves:
                ent, cell = t.prop.split(".", 1)
                k = it["elements"][ROLES.index(ent)]
                leaves[f"{k}|{cell}"] = (k, cell)
    w = TaskWriter("regcomp-leafatoms", access="eval", overwrite=overwrite)
    rows = []
    for lk, (k, cell) in sorted(leaves.items()):
        v = els[k][f"fact_{cell}"]
        if v is None:
            continue
        ans = "accept" if v else "reject"
        item_id = f"leafatoms:{lk[:40]}:{hashlib.sha1(lk.encode()).hexdigest()[:12]}"
        code = assign_codes(item_id, 2, key="regcomp-leafatoms")[0]
        crit = G.phrase(f"A.{cell}", False, code)
        seq = els[k]["seq"]
        h = w.handle("DNA", item_id, "A", hashlib.sha1(seq.encode()).hexdigest())
        w.add(condition="wt", item_id=item_id, inputs={"elements": [{"code": code, "dna": h}], "criterion": crit},
              gold={"scorer": "binary", "answer": ans, "labels": LABELS},
              instruction=INSTRUCTION.format(what="one regulatory element", subject="element", criterion=crit,
                                             elem_desc="each with a `code` used in the criterion and an opaque `dna` "
                                                       "handle (a DNA encoder reads the sequence; the sequence itself "
                                                       "is not shown)."),
              solution=ans, payload={h: {"kind": "dna", "sequence": seq, "element": k, "role": "A", "shuffled": False}},
              index={"leaf_key": lk, "element": k, "cell": cell, "rc_split": "leafatoms"}, split="eval")
        rows.append({"leaf_key": lk, "element": k, "cell": cell, "answer": ans})
    res = w.close()
    pd.DataFrame(rows).to_parquet(G.V1 / "leafatoms.manifest.parquet")
    res.update(n_leaves=len(rows), accept_rate=sum(r["answer"] == "accept" for r in rows) / max(1, len(rows)))
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    main()
