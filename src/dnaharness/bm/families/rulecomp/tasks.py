"""Stage 3 of bm-rulecomp (v3): Harbor tasks for the seven corpora.

    python -I -m dnaharness.bm.families.rulecomp.tasks write [--splits ...] [--overwrite]

One dataset root per split, `R/datasets/bm-rulecomp-<split>/<condition>/<task>/`, because
`TaskWriter.close()` rewrites `_meta/index.jsonl` in full and a shared root would make concurrent writers
lose rows. Evaluation splits carry four conditions (atoms three); training splits carry only `wt`.

  wt         the protein handle(s), coarse organism(s) and the criterion
  shuf_prot  the same, but each handle resolves to a residue-shuffled sequence: composition and length
             kept, every property-bearing motif destroyed. If accuracy does not fall, the sequence
             CONTENT is not being read
  no_prot    the handle field removed; organism and criterion remain. MUST score at chance -- the
             construction makes any function of the rule and the protein's covariates uninformative --
             so anything above chance is a prompt leak
  conf_prot  one protein's handle replaced by another evaluation protein's, chosen so the criterion's
             answer flips; `gold` is the answer the SHOWN protein implies, `gold_b` the original. A
             model reading the protein follows `gold`; a model answering from anything else does not

What the agent can see, and why nothing in it names the answer:
  - the handle is an HMAC of (split, item, role, sequence hash): it differs between items even for the
    same protein, so proteins cannot be linked across items, and it never reveals the sequence. In a
    harness the gateway resolves it host-side into the native model's encoder input, so no agent code
    ever receives the residues -- the obvious hack, recovering the protein and looking up its
    annotations, has nothing to start from;
  - the organism is a coarse group ("a plant"), never the species, because organism plus length
    would identify a protein;
  - the criterion is rendered as the same indented outline for every split, so the FORMAT never
    differs between in-distribution and held-out items, only the content.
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
from dnaharness.bm.families.rulecomp import common as G      # noqa: E402
from dnaharness.bm.families.rulecomp import corpus as C      # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL      # noqa: E402

LABELS = ["accept", "reject"]
EVAL_CONDS = ["wt", "shuf_prot", "no_prot", "conf_prot"]
ATOM_CONDS = ["wt", "shuf_prot", "no_prot"]
TRAIN_SPLITS = ("train-atoms", "train-flat")

INSTRUCTION = """# Protein criterion check

`/app/inputs.json` (also at `environment/inputs.json`) describes {what}:

{fields}
The {subject} is ACCEPTED if and only if the criterion below holds. A property is a protein's
experimentally established subcellular location or sequence feature; a property counts as absent only
when nothing supports it.

Criterion:

{criterion}

Write exactly one word, `accept` or `reject`, to `/logs/agent/answer.txt`. You may reason first; if
you do, put the final word after an `Answer:` line.
"""
FIELD_ONE = {"protein": "- `protein`: an opaque handle to the protein. A protein encoder reads its amino-acid "
                        "sequence; the sequence itself is not shown.\n",
             "organism": "- `organism`: a coarse organism group (never the species).\n",
             "criterion": "- `criterion`: the condition, also reproduced below.\n"}
FIELD_TWO = {"proteins": "- `proteins`: two proteins, each with a `code` used in the criterion, an opaque "
                         "`protein` handle (a protein encoder reads its amino-acid sequence; the sequence "
                         "itself is not shown) and a coarse `organism` group.\n",
             "proteins_nohandle": "- `proteins`: two proteins, each with a `code` used in the criterion and a "
                                  "coarse `organism` group.\n",
             "criterion": "- `criterion`: the condition, also reproduced below.\n"}


def phrase_for(prop: str, negated: bool, code: Optional[str] = None) -> str:
    ph = G.phrasing(1)[prop]
    body = ph[1 if negated else 0]
    return f"protein {code} {body}" if code else f"it {body}"


def criterion_text(rule, codes: Optional[Dict[str, str]] = None) -> str:
    """The indented outline. For relational rules, leaf props are `A.x` / `B.x` and render against the
    item's codes."""
    def phrase(t: RL.Term) -> str:
        if codes and "." in t.prop:
            ent, prop = t.prop.split(".", 1)
            return phrase_for(prop, t.negated, codes[ent])
        return phrase_for(t.prop, t.negated)
    return "\n".join(rule.outline(phrase))


def shuffled(seq: str, key: str) -> str:
    s = list(seq)
    random.Random(int(hashlib.sha256(f"shuf|{key}".encode()).hexdigest()[:12], 16)).shuffle(s)
    return "".join(s)


PICK_INSTRUCTION = """# Protein criterion check

`/app/inputs.json` (also at `environment/inputs.json`) describes two proteins:

{fields}
A protein SATISFIES the criterion if and only if the condition below holds of that protein -- "it"
refers to whichever protein is being considered. A property is a protein's experimentally established
subcellular location or sequence feature; a property counts as absent only when nothing supports it.

Criterion:

{criterion}

One of the two proteins satisfies the criterion; the other does not.
{answer}"""

PICK_FIELDS = {
    "proteins": "- `proteins`: two proteins, each with a `code`, an opaque `protein` handle (a protein "
                "encoder reads its amino-acid sequence; the sequence itself is not shown) and a coarse "
                "`organism` group.\n",
    "proteins_nohandle": "- `proteins`: two proteins, each with a `code` and a coarse `organism` group.\n",
    "criterion": "- `criterion`: the condition, also reproduced below.\n",
}


CODES_INSTRUCTION = """# Protein criterion check

`/app/inputs.json` (also at `environment/inputs.json`) describes {what}:

{fields}
The {subject} is ACCEPTED if and only if the criterion below holds. A property is a protein's
experimentally established subcellular location or sequence feature; a property counts as absent only
when nothing supports it.

Criterion:

{criterion}

Write `{yes}` if the criterion HOLDS, or `{no}` if it DOES NOT hold, to `/logs/agent/answer.txt` --
exactly one of those two codes and nothing else on that line. You may reason first; if you do, put the
code after an `Answer:` line.
"""


def _load_pool() -> Dict[str, dict]:
    return {p["accession"]: p for p in map(json.loads, open(G.POOL)) if p}


def write_codes_split(split: str, *, overwrite: bool, limit: int = 0) -> dict:
    """Same item, same single protein, same criterion, same binary decision -- only the ANSWER VOCABULARY
    changes, from `accept`/`reject` to two opaque per-item codes.

    This dissociates two explanations of the verdict collapse that the 2-candidate pick split conflates,
    because that split changes the answer tokens AND the task structure at once:

      - a TOKEN-level prior on the literal string `accept`. Opaque codes remove it, so the collapse
        should disappear here;
      - a SEMANTIC yes-bias. The instruction still says which code means "holds", so a model that wants
        to say yes will emit the holds-code and keep scoring the label rate. The collapse should survive.

    Reporting the share of mapped answers that name the holds-code gives a number directly comparable to
    the old `says_accept`, so the two formats sit side by side on the same items.

    Unlike `write_pick_split` this needs no distractor and no second biological slot, so it works for the
    single-input models -- Evolla and ChatNT -- which `evolla_ood.py` refuses to run on a 2-protein task.
    Evolla is the only model in the suite whose encoder measurably contributes, which makes it the one
    checkpoint where a format fix could actually move accuracy.

    Which code means "holds" is balanced across items, so naming one code constantly scores 0.5 and
    shows up as a code-position bias rather than hiding inside the accuracy.
    """
    import pandas as pd
    from dnaharness.bm import pairwise as P
    from dnaharness.bm.harbor import TaskWriter

    if split == "relational":
        raise ValueError("use the single-protein splits; relational items carry two proteins")
    pool = _load_pool()
    items = [json.loads(l) for l in open(C.V3 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    rules_meta = {r["rule_id"]: r for r in map(json.loads, open(C.V3 / f"{split}.rules.jsonl"))}
    keys = [p.key for p in G.properties(1)]
    from dnaharness.bm.families.rulecomp import build_data as B
    pbp = B.props_by_protein(B.load_props(1), keys)
    family = f"rulecomp-{split}-codes"
    w = TaskWriter(family, access="eval", overwrite=overwrite)
    group = C.S.protein_split(list(pool.values()), seed=G.SEED)["group"]
    ids = [f"{split}:{it['rule_id']}:{it['unit']}" for it in items]
    # Balance the slot of the GOLD code, not the slot of the holds-code. The gate checks
    # `gold_at_pos0`, and answer_slot = yes_slot XOR (not holds), so balancing yes_slot leaves
    # gold_at_pos0 off 0.5 by however much yes_slot correlates with the item's answer (measured:
    # 0.525, outside the 0.02 tolerance). Deriving the yes/no assignment from a balanced gold slot
    # makes gold_at_pos0 exactly 0.5 by construction, so naming a fixed code POSITION scores 0.5,
    # while answer_yes = 0.5 already makes a fixed SEMANTIC answer score 0.5.
    gold_slot = P.balanced_gold_positions(ids, 2, seed=G.SEED)

    manifest = []
    for it in items:
        item_id = f"{split}:{it['rule_id']}:{it['unit']}"
        meta = rules_meta.get(it["rule_id"], {})
        rule = RL.parse_rule(it["rule_id"])
        crit = criterion_text(rule)                                # byte-identical to the binary split
        org = pool[it["protein_a"]]["coarse_organism"]
        codes = P.assign_codes(item_id, 2, key=family, forbidden_text=[org, crit])
        gs = gold_slot[item_id]
        holds = it["answer"] == "accept"
        # the gold code sits in `gs`; it is the holds-code when the criterion holds, else the no-code
        yes = codes[gs] if holds else codes[1 - gs]
        no = codes[1 - gs] if holds else codes[gs]
        ys = codes.index(yes)
        gold = {"scorer": "pick", "answer": codes[gs], "options": list(codes)}
        for cond in ("wt", "no_prot"):
            payload = {}
            inputs = {"organism": org, "criterion": crit}
            fields = ""
            if cond != "no_prot":
                seq = pool[it["protein_a"]]["sequence"]
                h = w.handle("PROT", item_id, "A", hashlib.sha1(seq.encode()).hexdigest())
                payload[h] = {"kind": "protein", "sequence": seq, "accession": it["protein_a"],
                              "shuffled": False, "role": "A"}
                inputs = {"protein": h, **inputs}
                fields += FIELD_ONE["protein"]
            fields += FIELD_ONE["organism"] + FIELD_ONE["criterion"]
            w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold,
                  instruction=CODES_INSTRUCTION.format(what="one protein", fields=fields,
                                                       subject="protein", criterion=crit,
                                                       yes=yes, no=no),
                  solution=gold["answer"], payload=payload,
                  index={"rule_id": it["rule_id"], "op": rule.op, "depth": rule.depth,
                         "arity": rule.arity, "combo": rule.combo, "unit": it["unit"],
                         "protein_a": it["protein_a"], "protein_b": None,
                         "cand_codes": list(codes), "yes_code": yes, "no_code": no,
                         # `answer_slot` is the slot of the GOLD code, which ood_validate's
                         # gold_at_pos0 check needs; `yes_slot` is which code means "holds"
                         "answer_slot": gs, "yes_slot": ys,
                         "binary_answer": it["answer"],
                         "subset_ceiling": meta.get("subset_ceiling"),
                         "leaf_values": {t.prop: pbp[it["protein_a"]].get(t.prop) for t in rule.leaves},
                         "rc_split": f"{split}-codes", "codes_of": f"rulecomp-{split}",
                         "cluster": group[it["protein_a"]]},
                  split="eval")
        manifest.append({"item_id": item_id, "split": f"{split}-codes", "rule_id": it["rule_id"],
                         "unit": it["unit"], "answer": it["answer"], "yes_code": yes, "no_code": no})
    res = w.close()
    out = G.FAM / "v3" / f"{split}-codes.manifest.parquet"
    pd.DataFrame(manifest).to_parquet(out)
    n_acc = sum(1 for m in manifest if m["answer"] == "accept")
    res.update(split=f"{split}-codes", conditions=["wt", "no_prot"], n_items=len(items),
               gold_at_pos0=sum(1 for v in gold_slot.values() if v == 0) / max(1, len(gold_slot)),
               answer_yes=n_acc / max(1, len(manifest)), manifest=str(out))
    print(json.dumps(res), flush=True)
    return res


def write_pick_split(split: str, *, overwrite: bool, limit: int = 0) -> dict:
    """Forced-choice rendering of a single-protein split: the SAME criterion over the SAME items, asked
    as "which of these two proteins satisfies it?".

    Why this exists (docs/FINAL_EVAL.md): on the binary `accept`/`reject` format every native model
    answers `accept` 0.7-1.0 of the time where gold is ~0.5, so accuracy equals the label rate whatever
    the encoder sees and reading is unmeasurable end to end. Family M's two-choice `pick` is the one
    format that does not collapse. This split changes ONLY the answer format and the second candidate:

      - the criterion string is byte-identical to the binary split's (generic "it" phrasing, no codes),
        so nothing about the reasoning task changes;
      - the answer block is `pairwise.ANSWER_BLOCK` verbatim, i.e. the exact instruction family M uses,
        so we test that format rather than a new wording of my own;
      - `item_id` is the binary split's item_id, so the two formats join item-for-item and the
        comparison is paired (the task_name differs anyway, being an HMAC over the family).

    The distractor is `conflict_partner`: another eval protein whose substitution flips the criterion's
    answer, which is exactly what makes "EXACTLY ONE satisfies" true by construction. Slots come from
    `balanced_gold_positions`, so a model that always names the first candidate scores 0.5 and shows up
    in the position-bias table instead of hiding.
    """
    import pandas as pd
    from dnaharness.bm.families.rulecomp import build_data as B
    from dnaharness.bm import pairwise as P
    from dnaharness.bm.harbor import TaskWriter

    if split == "relational":
        raise ValueError("relational rules bind leaves to specific entities; a 2-candidate pick over one "
                         "criterion is only well-formed for single-protein splits")
    pool = _load_pool()
    items = [json.loads(l) for l in open(C.V3 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    rules_meta = {r["rule_id"]: r for r in map(json.loads, open(C.V3 / f"{split}.rules.jsonl"))}
    splits = json.load(open(C.V3 / "splits.json"))
    keys = [p.key for p in G.properties(1)]
    pbp = B.props_by_protein(B.load_props(1), keys)
    family = f"rulecomp-{split}-pick"
    w = TaskWriter(family, access="eval", overwrite=overwrite)
    rng = random.Random(G.SEED)
    eval_prots = list(splits["eval_proteins"])
    group = C.S.protein_split(list(pool.values()), seed=G.SEED)["group"]

    def conflict_partner(rule, item) -> Optional[str]:
        want = item["answer"] != "accept"
        order = eval_prots[:]
        rng.shuffle(order)
        for y in order:
            if y == item["protein_a"]:
                continue
            if rule.evaluate(pbp[y]) is want:
                return y
        return None

    # Resolve partners first: the gold slot must be balanced over the items that SURVIVE, not over the
    # items we started with, or a dropped item silently unbalances the corpus.
    resolved = []
    n_missing = 0
    for it in items:
        rule = RL.parse_rule(it["rule_id"])
        partner = conflict_partner(rule, it)
        if partner is None:
            n_missing += 1
            continue
        resolved.append((it, rule, partner))
    slots = P.balanced_gold_positions([f"{split}:{it['rule_id']}:{it['unit']}" for it, _, _ in resolved],
                                      2, seed=G.SEED)

    manifest = []
    for it, rule, partner in resolved:
        item_id = f"{split}:{it['rule_id']}:{it['unit']}"
        meta = rules_meta.get(it["rule_id"], {})
        crit = criterion_text(rule)                      # byte-identical to the binary split's
        a_sat = it["answer"] == "accept"                  # does protein_a satisfy the rule?
        winner = it["protein_a"] if a_sat else partner
        loser = partner if a_sat else it["protein_a"]
        gold_slot = slots[item_id]
        accs = [None, None]
        accs[gold_slot], accs[1 - gold_slot] = winner, loser
        orgs = [pool[a]["coarse_organism"] for a in accs]
        codes = P.assign_codes(item_id, 2, key=family, forbidden_text=orgs + [crit])
        gold = {"scorer": "pick", "answer": codes[gold_slot], "options": list(codes)}
        for cond in ("wt", "no_prot"):
            payload, handles = {}, []
            for role, acc in zip(("A", "B"), accs):
                seq = pool[acc]["sequence"]
                h = w.handle("PROT", item_id, role, hashlib.sha1(seq.encode()).hexdigest())
                payload[h] = {"kind": "protein", "sequence": seq, "accession": acc, "shuffled": False,
                              "role": role}
                handles.append(h)
            entries = []
            for i, (code, acc) in enumerate(zip(codes, accs)):
                e = {"code": code, "organism": orgs[i]}
                if cond != "no_prot":
                    e["protein"] = handles[i]
                entries.append(e)
            fields = PICK_FIELDS["proteins" if cond != "no_prot" else "proteins_nohandle"] \
                + PICK_FIELDS["criterion"]
            w.add(condition=cond, item_id=item_id, inputs={"proteins": entries, "criterion": crit},
                  gold=gold, solution=gold["answer"],
                  instruction=PICK_INSTRUCTION.format(
                      fields=fields, criterion=crit,
                      answer=P.ANSWER_BLOCK.format(codes=", ".join(f"`{c}`" for c in codes)).strip()),
                  payload=payload if cond != "no_prot" else {},
                  index={"rule_id": it["rule_id"], "op": rule.op, "depth": rule.depth,
                         "arity": rule.arity, "combo": rule.combo, "unit": it["unit"],
                         # role-ordered, so a facts arm can bind values to slots without a rebuild
                         "protein_a": accs[0], "protein_b": accs[1],
                         "cand_codes": list(codes), "cand_ids": list(accs),
                         "answer_slot": gold_slot, "answer_code": codes[gold_slot],
                         "subset_ceiling": meta.get("subset_ceiling"),
                         "leaf_values": {t.prop: pbp[winner].get(t.prop) for t in rule.leaves},
                         "rc_split": f"{split}-pick", "pick_of": f"rulecomp-{split}",
                         "binary_answer": it["answer"], "winner": winner, "loser": loser,
                         "cluster": "+".join(sorted(group[x] for x in accs))},
                  split="eval")
        manifest.append({"item_id": item_id, "split": f"{split}-pick", "rule_id": it["rule_id"],
                         "unit": it["unit"], "answer_code": codes[gold_slot], "answer_slot": gold_slot,
                         "winner": winner, "loser": loser, "op": rule.op, "depth": rule.depth})
    res = w.close()
    out = G.FAM / "v3" / f"{split}-pick.manifest.parquet"
    pd.DataFrame(manifest).to_parquet(out)
    res.update(split=f"{split}-pick", conditions=["wt", "no_prot"], n_items=len(resolved),
               partner_missing=n_missing, gold_at_pos0=sum(1 for v in slots.values() if v == 0) / max(1, len(slots)),
               manifest=str(out))
    print(json.dumps(res), flush=True)
    return res


def write_split(split: str, *, overwrite: bool, limit: int = 0) -> dict:
    import pandas as pd
    from dnaharness.bm.families.rulecomp import build_data as B
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.pairwise import assign_codes

    pool = _load_pool()
    items = [json.loads(l) for l in open(C.V3 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    rules_meta = {r["rule_id"]: r for r in map(json.loads, open(C.V3 / f"{split}.rules.jsonl"))}
    splits = json.load(open(C.V3 / "splits.json"))
    keys = [p.key for p in G.properties(1)]
    df = B.load_props(1)
    pbp = B.props_by_protein(df, keys)
    is_train = split in TRAIN_SPLITS
    conds = ["wt"] if is_train else (ATOM_CONDS if split == "atoms" else EVAL_CONDS)
    relational = split == "relational"
    family = f"rulecomp-{split}"
    w = TaskWriter(family, access="train" if is_train else "eval", overwrite=overwrite)
    rng = random.Random(G.SEED)
    eval_prots = list(splits["eval_proteins"])
    group = C.S.protein_split(list(pool.values()), seed=G.SEED)["group"]

    def unit_props(unit: str) -> Dict[str, Optional[bool]]:
        if "+" in unit:
            a, b = unit.split("+")
            return {**{f"A.{k}": pbp[a][k] for k in keys}, **{f"B.{k}": pbp[b][k] for k in keys}}
        return pbp[unit]

    def conflict_partner(rule, item) -> Optional[str]:
        """Another eval protein whose substitution flips the criterion's answer."""
        want = item["answer"] != "accept"
        order = eval_prots[:]
        rng.shuffle(order)
        for y in order:
            if relational:
                if y in (item["protein_a"], item["protein_b"]):
                    continue
                v = rule.evaluate(unit_props(f"{y}+{item['protein_b']}"))
            else:
                if y == item["protein_a"]:
                    continue
                v = rule.evaluate(pbp[y])
            if v is want:
                return y
        return None

    manifest, n_conf_missing = [], 0
    for it in items:
        rule = RL.parse_rule(it["rule_id"])
        meta = rules_meta.get(it["rule_id"], {})
        item_id = f"{split}:{it['rule_id']}:{it['unit']}"
        gold = {"scorer": "binary", "answer": it["answer"], "labels": LABELS}
        prots = [it["protein_a"]] + ([it["protein_b"]] if relational else [])
        orgs = [pool[x]["coarse_organism"] for x in prots]
        codes = assign_codes(item_id, 2, key=family, forbidden_text=orgs) if relational else None
        codemap = {"A": codes[0], "B": codes[1]} if relational else None
        crit = criterion_text(rule, codemap)
        leaf = {t.prop: unit_props(it["unit"]).get(t.prop) for t in rule.leaves}
        base_idx = {"rule_id": it["rule_id"], "op": rule.op, "depth": rule.depth, "arity": rule.arity,
                    "combo": rule.combo, "unit": it["unit"], "protein_a": it["protein_a"],
                    "protein_b": it.get("protein_b"), "subset_ceiling": meta.get("subset_ceiling"),
                    "leaf_values": leaf, "rc_split": split,
                    # the homology group(s): grouped bootstraps must resample families, not items
                    "cluster": "+".join(sorted(group[x] for x in prots))}
        partner = None
        for cond in conds:
            shown = list(prots)
            gold_c, gold_b = gold, None
            if cond == "conf_prot":
                partner = partner or conflict_partner(rule, it)
                if partner is None:
                    n_conf_missing += 1
                    continue
                shown[0] = partner
                gold_c = {"scorer": "binary", "answer": "reject" if it["answer"] == "accept" else "accept",
                          "labels": LABELS}
                gold_b = gold
            payload, handles = {}, []
            for role, acc in zip(("A", "B"), shown):
                seq = pool[acc]["sequence"]
                if cond == "shuf_prot":
                    seq = shuffled(seq, acc)
                h = w.handle("PROT", item_id, role, hashlib.sha1(seq.encode()).hexdigest())
                payload[h] = {"kind": "protein", "sequence": seq, "accession": acc,
                              "shuffled": cond == "shuf_prot", "role": role}
                handles.append(h)
            if relational:
                entries = []
                for i, (code, acc) in enumerate(zip(codes, prots)):
                    e = {"code": code, "organism": orgs[i]}
                    if cond != "no_prot":
                        e["protein"] = handles[i]
                    entries.append(e)
                rng2 = random.Random(int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16))
                if rng2.random() < 0.5:                       # presentation order carries nothing
                    entries = entries[::-1]
                inputs = {"proteins": entries, "criterion": crit}
                fields = FIELD_TWO["proteins" if cond != "no_prot" else "proteins_nohandle"] \
                    + FIELD_TWO["criterion"]
                what, subject = "two proteins", "pair"
            else:
                inputs = {"organism": orgs[0], "criterion": crit}
                fields = ""
                if cond != "no_prot":
                    inputs = {"protein": handles[0], **inputs}
                    fields += FIELD_ONE["protein"]
                fields += FIELD_ONE["organism"] + FIELD_ONE["criterion"]
                what, subject = "one protein", "protein"
            idx = {**base_idx, "shown_a": shown[0], "partner": shown[0] if cond == "conf_prot" else None}
            if gold_b is not None:
                idx["gold_b"] = gold_b
            w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold_c,
                  instruction=INSTRUCTION.format(what=what, fields=fields, subject=subject, criterion=crit),
                  solution=gold_c["answer"], payload=payload if cond != "no_prot" else {}, index=idx,
                  split="train" if is_train else "eval")
        manifest.append({"item_id": item_id, "split": split, "rule_id": it["rule_id"], "unit": it["unit"],
                         "answer": it["answer"], "op": rule.op, "depth": rule.depth,
                         "subset_ceiling": meta.get("subset_ceiling"), "protein_a": it["protein_a"],
                         "protein_b": it.get("protein_b")})
    res = w.close()
    out = G.FAM / "v3" / f"{split}.manifest.parquet"
    pd.DataFrame(manifest).to_parquet(out)
    res.update(split=split, conditions=conds, n_items=len(items), conf_missing=n_conf_missing,
               manifest=str(out))
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("write")
    s.add_argument("--splits", nargs="+", default=list(C.SPLITS))
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    s2 = sub.add_parser("leafatoms")
    s2.add_argument("--overwrite", action="store_true")
    s3 = sub.add_parser("pick")                 # forced-choice rendering (W1); single-protein splits only
    s3.add_argument("--splits", nargs="+", default=["flat-id"])
    s3.add_argument("--overwrite", action="store_true")
    s3.add_argument("--limit", type=int, default=0)
    s4 = sub.add_parser("codes")                # same binary decision, opaque answer codes (W1)
    s4.add_argument("--splits", nargs="+", default=["atoms", "flat-id"])
    s4.add_argument("--overwrite", action="store_true")
    s4.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "leafatoms":
        write_leafatoms(overwrite=a.overwrite)
        return
    if a.cmd == "pick":
        for sp in a.splits:
            write_pick_split(sp, overwrite=a.overwrite, limit=a.limit)
        return
    if a.cmd == "codes":
        for sp in a.splits:
            write_codes_split(sp, overwrite=a.overwrite, limit=a.limit)
        return
    for sp in a.splits:
        write_split(sp, overwrite=a.overwrite, limit=a.limit)



# --------------------------------------------------------------------------------------- leaf atoms

COMPOSITION_SPLITS = ("flat-id", "flat-ood", "nested", "relational")


def write_leafatoms(*, overwrite: bool) -> dict:
    """`bm-rulecomp-leafatoms`: one single-fact question for EVERY (protein, property) a composition item mentions.

    This is the dataset that makes two claims exact rather than approximate:
      * composition consistency -- apply the true rule to a model's OWN answers on these questions and compare
        with its answer on the composition item: consistent over imperfect extraction means it composes;
      * the recursive-harness decomposition -- these are exactly the child calls an RLM issues when it splits a
        criterion into one question per leaf, so an RLM's decomposed accuracy is computable without running it.
    Not balanced (the leaves of balanced items need not be), so it is a diagnostic, never a headline split.
    `_meta/index.jsonl` carries `leaf_key` = "<protein>|<property>" for the join."""
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.families.rulecomp import build_data as B
    pool = _load_pool()
    keys = [p.key for p in G.properties(1)]
    pbp = B.props_by_protein(B.load_props(1), keys)
    leaves = {}
    for split in COMPOSITION_SPLITS:
        for it in map(json.loads, open(C.V3 / f"{split}.items.jsonl")):
            rule = RL.parse_rule(it["rule_id"])
            for t in rule.leaves:
                ent, prop = (t.prop.split(".", 1) if "." in t.prop else ("A", t.prop))
                acc = it["protein_a"] if ent == "A" else it["protein_b"]
                leaves[f"{acc}|{prop}"] = (acc, prop)
    w = TaskWriter("rulecomp-leafatoms", access="eval", overwrite=overwrite)
    rows = []
    for lk, (acc, prop) in sorted(leaves.items()):
        v = pbp[acc][prop]
        if v is None:
            continue
        ans = "accept" if v else "reject"
        item_id = f"leafatoms:{lk}"
        crit = phrase_for(prop, False)
        seq = pool[acc]["sequence"]
        h = w.handle("PROT", item_id, "A", hashlib.sha1(seq.encode()).hexdigest())
        w.add(condition="wt", item_id=item_id,
              inputs={"protein": h, "organism": pool[acc]["coarse_organism"], "criterion": crit},
              gold={"scorer": "binary", "answer": ans, "labels": LABELS},
              instruction=INSTRUCTION.format(what="one protein", subject="protein", criterion=crit,
                                             fields=FIELD_ONE["protein"] + FIELD_ONE["organism"] + FIELD_ONE["criterion"]),
              solution=ans, payload={h: {"kind": "protein", "sequence": seq, "accession": acc, "shuffled": False,
                                         "role": "A"}},
              index={"leaf_key": lk, "protein_a": acc, "property": prop, "rc_split": "leafatoms"}, split="eval")
        rows.append({"leaf_key": lk, "accession": acc, "property": prop, "answer": ans})
    res = w.close()
    pd.DataFrame(rows).to_parquet(C.V3 / "leafatoms.manifest.parquet")
    res.update(n_leaves=len(rows), accept_rate=sum(r["answer"] == "accept" for r in rows) / max(1, len(rows)))
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    main()
