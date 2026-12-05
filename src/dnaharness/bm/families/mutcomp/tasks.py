"""Stage 2 of bm-mutcomp: Harbor tasks, via bm.pairwise.

    python -m dnaharness.bm.families.mutcomp.tasks write [--splits ...] [--overwrite]

Each task shows a wild-type handle and two candidate variants named by opaque codes. Each candidate
carries its full-sequence handle and a `parts` list -- one handle per constituent single mutant -- so the
composition is explicit: a model (or a recursive harness, one sub-call per part) can assess each piece and
combine them. The substitutions are never named, and every candidate in a pair carries the same number k.

Conditions (evaluation splits; training splits are `wt` only):
  wt         as above
  shuf_bio   every handle (wild type, variants, parts) resolves to a residue-shuffled sequence
  no_bio     codes and text only -- chance by construction, so above chance means a prompt leak
  conf_swap  the winner's variant (and parts) replaced by another variant of the same assay and depth
             that is clearly WORSE than the original loser; `gold` is the winner the shown biology implies,
             `gold_b` the original
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm import pairwise as P                    # noqa: E402
from dnaharness.bm.families.mutcomp import common as G     # noqa: E402

TRAIN = ("train-singles", "train-k2")


def _shuf(seq: str, key: str) -> str:
    s = list(seq)
    random.Random(int(hashlib.sha256(f"shuf|{key}".encode()).hexdigest()[:12], 16)).shuffle(s)
    return "".join(s)


def instruction(item: P.PairItem, codes: List[str], shown: Dict[str, str], cond: P.Condition) -> str:
    k = item.index["k"]
    sub = "a single amino-acid substitution" if k == 1 else f"{k} amino-acid substitutions"
    bio = cond.bio != "x"
    fields = []
    if bio:
        fields.append("- `wildtype`: an opaque handle to the wild-type protein.")
    fields.append("- `candidates`: the two variants, each with a `code`"
                  + (", a `variant` handle (the full variant sequence)"
                     + (", and `parts`: one handle per single-substitution variant; together the parts make "
                        "up the candidate's substitutions" if k > 1 else "") if bio else "") + ".")
    fields.append("- `assay`: what was measured.")
    # The construction condition (no_bio) simply omits the handles, as families B and R do. An earlier version
    # also said "No sequence information is available for this item", and a text-only model then declined to
    # answer 81% of no_bio items -- which voids the construction check (it is computed on mapped items, and the
    # gate requires >= 90% mapped). Every condition now asks for a forced choice.
    note = ("A protein encoder reads each handle's amino-acid sequence; the sequences themselves are not shown, "
            "and the substitutions are not named.") if bio else "The substitutions are not named."
    return f"""# Which variant is fitter?

`/app/inputs.json` (also at `environment/inputs.json`) describes two variants of the same wild-type protein.
Each carries {sub} relative to the wild type.

{chr(10).join(fields)}

{note}

{shown['assay']}

Which candidate has the HIGHER measured fitness? Name exactly one candidate even if you are uncertain.
""" + P.ANSWER_BLOCK.format(codes=", ".join(codes))


def write_split(split: str, *, overwrite: bool, limit: int = 0) -> dict:
    import pandas as pd
    items = [json.loads(l) for l in open(G.V1 / f"{split}.items.jsonl") if l.strip()]
    if limit:
        items = items[:limit]
    fs = sorted(glob.glob(str(G.PG / "*.parquet")))
    need = {it["DMS_id"] for it in items}
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.DMS_id.isin(need)]
    seq = {(d, m): s for d, m, s in zip(df.DMS_id, df.mutant, df.mutated_sequence)}
    wt = {d: s for d, s in zip(df.DMS_id, df.target_seq)}
    var = pd.read_parquet(G.V1 / "variants.parquet")
    var = var[var.DMS_id.isin(need)]
    pool = {key: g.sort_values("z").to_dict("records") for key, g in var.groupby(["DMS_id", "k"])}
    sd = {d: 1.0 for d in need}                      # z-scored, so one SD is 1.0
    is_train = split in TRAIN
    conds = [P.Condition("wt")] if is_train else list(P.LADDER)
    pw = P.PairwiseWriter(f"mutcomp-{split}", kind="PROT", bio_key="variant", text_keys=("assay",),
                          instruction=instruction, access="train" if is_train else "eval",
                          overwrite=overwrite, shared_keys=("wildtype",))
    ids = [f"{split}:{it['DMS_id']}:{it['a']}|{it['b']}" for it in items]
    pos = P.balanced_gold_positions(ids, 2, seed=G.SEED)
    rng = random.Random(G.SEED)
    manifest, n_swap_missing = [], 0
    for iid, it in zip(ids, items):
        d, k = it["DMS_id"], it["k"]
        win, lose = (it["a"], it["b"]) if it["winner"] == "a" else (it["b"], it["a"])
        zw, zl = (it["z_a"], it["z_b"]) if it["winner"] == "a" else (it["z_b"], it["z_a"])
        gold_slot = pos[iid]
        order = [win, lose] if gold_slot == 0 else [lose, win]

        def cand(m: str, z: float) -> P.Candidate:
            parts = tuple(seq[(d, x)] for x in m.split(":")) if k > 1 else ()
            return P.Candidate(cid=m, bio=seq[(d, m)], shuf=_shuf(seq[(d, m)], f"{d}|{m}"), value=z,
                               parts=parts, parts_shuf=tuple(_shuf(p, f"{d}|{m}|{j}") for j, p in enumerate(parts)))
        zmap = {win: zw, lose: zl}
        text = (f"The assay measures {G.COARSE.get(it['coarse'], 'a')} phenotype in a deep mutational scan; "
                f"higher measured fitness means the variant performs better in that assay.")
        item = P.PairItem(item_id=iid, candidates=tuple(cand(m, zmap[m]) for m in order), answer_slot=gold_slot,
                          text={"assay": text}, cluster=d,
                          index={"DMS_id": d, "k": k, "winner": win, "loser": lose, "z_winner": zw, "z_loser": zl,
                                 "additive_agrees": it["additive_winner"] == it["winner"],
                                 "coarse": it["coarse"], "mc_split": split},
                          shared_bio={"wildtype": wt[d]}, shared_bio_shuf={"wildtype": _shuf(wt[d], f"{d}|WT")})
        swap = None
        if not is_train:
            # A same-assay, same-depth donor that FLIPS the answer, either way round: clearly better than the
            # winner, placed in the loser's slot (preferred -- deep multi-mutants are often near-dead, so a
            # donor worse than the loser is frequently impossible), else clearly worse than the loser,
            # placed in the winner's slot.
            others = [r for r in pool.get((d, k), []) if r["mutant"] not in (win, lose)]
            better = [r for r in others if r["z"] > zw + G.MARGIN_SD * sd[d]]
            worse = [r for r in others if r["z"] < zl - G.MARGIN_SD * sd[d]]
            if better or worse:
                r = (better or worse)[rng.randrange(len(better or worse))]
                m = r["mutant"]
                parts = tuple(seq[(d, x)] for x in m.split(":")) if k > 1 else ()
                into = (1 - gold_slot) if better else gold_slot
                swap = P.Swap(slot=into, bio=seq[(d, m)], donor_id=f"{d}|{m}",
                              answer_slot=into if better else 1 - gold_slot, stale_slot=gold_slot, parts=parts)
        for c in conds:
            if c.needs_gold_b and swap is None:
                n_swap_missing += 1
                continue
            pw.emit(item, c, swap=swap if c.needs_gold_b else None, split="train" if is_train else "eval")
        manifest.append({"item_id": iid, "split": split, "DMS_id": d, "k": k, "winner": win, "loser": lose,
                         "gold_slot": gold_slot, "additive_agrees": it["additive_winner"] == it["winner"]})
    res = pw.close()
    pd.DataFrame(manifest).to_parquet(G.V1 / f"{split}.manifest.parquet")
    res.update(split=split, n_items=len(items), conditions=[c.name for c in conds], swap_missing=n_swap_missing,
               gold_at_pos0=sum(1 for m in manifest if m["gold_slot"] == 0) / max(1, len(manifest)))
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("write")
    s.add_argument("--splits", nargs="+", default=list(G.SPLITS))
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    for sp in a.splits:
        write_split(sp, overwrite=a.overwrite, limit=a.limit)


if __name__ == "__main__":
    main()
