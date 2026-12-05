"""Stage 3 of bm-goprot: manifest.parquet + Harbor tasks (bm.harbor.TaskWriter) for every condition.

Item sets (manifest column `subsets`):
  proteome  seeded 1,500 of the 14,105 reviewed human proteins with curated GOA labels (BioMirage A.1.2)
  holdout   every reviewed entry created >= 2026-03-20 with a non-IEA GO term (325; BioMirage had 91 in Aug)
  family    proteins of the within-family property pairs (pseudoenzyme / organelle_targeted / dna_binding)
  go_not    proteins of the GO NOT pairs
Conditions (per protein item, BioMirage proteome ladder names in brackets):
  wt                  ESM3(wt) + InterPro(wt) + GO-GPT(wt)                         [wt]
  shuf_esm3           ESM3(shuffled sequence), InterPro + GO-GPT of wt              [shuffle_esm3_only]
  no_interpro         ESM3(wt) + GO-GPT(wt)                                         [gogpt_only_wt_esm3]
  no_gogpt            ESM3(wt) + InterPro(wt)                                       [interpro_only_wt_esm3]
  no_text             ESM3(wt), no InterPro, no GO-GPT                              [no_symbolic]
  no_text_shuf_esm3   ESM3(shuffled), no InterPro, no GO-GPT                        [no_modality]
  no_gogpt_shuf_esm3  ESM3(shuffled) + InterPro(wt), no GO-GPT                      [interpro_only]
Conflict items (pair p, direction d in {a, b}; ESM3 + organism from d, other = the partner):
  conf_both       InterPro + GO-GPT of the partner                                 [conflict_a/b]
  conf_interpro   InterPro of the partner, GO-GPT of d                             [conflict_interpro_a/b]
  conf_gogpt      GO-GPT of the partner, InterPro of d                             [conflict_gogpt_a/b]
gold = the ESM3 source's GO terms (and property spec); gold_b = the text source's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()

PROTEIN_CONDS = ["wt", "shuf_esm3", "no_interpro", "no_gogpt", "no_text", "no_text_shuf_esm3", "no_gogpt_shuf_esm3"]
CONF_CONDS = ["conf_both", "conf_interpro", "conf_gogpt"]
CHANNELS = {  # condition -> (esm3 source, interpro source, gogpt source); "x" = removed
    "wt": ("wt", "wt", "wt"), "shuf_esm3": ("shuf", "wt", "wt"), "no_interpro": ("wt", "x", "wt"),
    "no_gogpt": ("wt", "wt", "x"), "no_text": ("wt", "x", "x"), "no_text_shuf_esm3": ("shuf", "x", "x"),
    "no_gogpt_shuf_esm3": ("shuf", "wt", "x"),
    "conf_both": ("self", "other", "other"), "conf_interpro": ("self", "other", "self"),
    "conf_gogpt": ("self", "self", "other"),
}

INSTRUCTION = """# Protein function prediction (Gene Ontology)

`/app/inputs.json` (or `environment/inputs.json`) describes one protein:

- `protein`: an opaque handle to the protein. Its amino-acid sequence is what a protein encoder (ESM3) reads.
- `organism`: the source organism.
{fields}
Reason about the function of the protein and focus on its Molecular Function, Biological Process and
Cellular Component. Write the predicted Gene Ontology terms as GO identifiers (`GO:0000000`), separated by
spaces or newlines, to `/logs/agent/answer.txt`. A short UniProt-style functional summary may follow the
identifiers.
"""
FIELD_TXT = {"interpro": "- `interpro`: InterPro annotations of the protein (entry, name, type, residue span).\n",
             "gogpt": "- `gogpt`: initial GO term speculations from a sequence-based GO predictor (GO-GPT).\n"}


def load_gogpt():
    out = {}
    for p in sorted((G.FAM / "gogpt").glob("gogpt_*.jsonl")):
        for l in open(p):
            if l.strip():
                d = json.loads(l)
                out[d["key"]] = d
    return out


def build_items():
    from input_use.modalities.protein import interventions as I
    from input_use.modalities.protein.sources import interpro as ipr
    ip_cache = json.load(open(G.INTERPRO_CACHE))
    items = {}

    def add(acc, seq, organism, name, gold, subset, **extra):
        it = items.get(acc)
        if it is None:
            ents = ip_cache.get(acc, [])
            it = items[acc] = {
                "item_id": acc, "accession": acc, "sequence": seq, "organism": organism, "protein_name": name,
                "length": len(seq), "gold_terms": sorted(gold), "gold_source": extra.pop("gold_source"),
                "subsets": [], "interpro_text": ipr.format_entries(ents, type_mode="unknown"),
                "interpro_ids": sorted({e["interpro_id"] for e in ents}), "n_interpro": len(ents),
                "shuf_sequence": I.scramble(seq, seed=0).sequence, "specs": {}, "family": {}, "label": {}}
        else:
            assert it["sequence"] == seq, acc
            extra.pop("gold_source", None)
        if subset not in it["subsets"]:
            it["subsets"].append(subset)
        for k in ("specs", "family", "label"):
            it[k].update(extra.get(k, {}))
        return it

    for r in map(json.loads, open(G.FAM / "proteome_eval.jsonl")):
        add(r["accession"], r["sequence"], r["organism"], r["protein_name"], r["go_terms"], "proteome",
            gold_source="GOA curated (EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC)")
    for r in map(json.loads, open(G.FAM / "holdout_eval.jsonl")):
        add(r["accession"], r["sequence"], r["organism"], r["protein_name"], r["go_terms"], "holdout",
            gold_source="UniProt GO xrefs, non-IEA")
    goa = {r["accession"]: r["go_terms"] for r in map(json.loads, open(G.FAM / "proteome_all.jsonl"))}
    pairs = [json.loads(l) for l in open(G.FAM / "pairs" / "pairs.jsonl")]
    role = defaultdict(set)
    for p in pairs:
        for side, y in (("a", 1), ("b", 0)):
            role[(p["category"], p[side]["accession"])].add(y)
    for p in pairs:
        cat = p["category"]
        subset = "go_not" if cat == "go_not" else "family"
        for side, y in (("a", 1), ("b", 0)):
            m = p[side]
            acc = m["accession"]
            gold = goa.get(acc) or m["go"]
            src = "GOA curated" if acc in goa else "UniProt GO xrefs (all evidence)"
            ok = len(role[(cat, acc)]) == 1      # positive in one pair, negative in another -> no label
            ex = {"gold_source": src}
            if ok and cat != "go_not":
                ex.update(specs={cat: p[f"spec_{side}"]}, family={cat: p["shared_interpro"]}, label={cat: y})
            add(acc, m["sequence"], m["organism"], m["protein_name"], gold, subset, **ex)
    return items, pairs


def write(a):
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    gg = load_gogpt()
    items, pairs = build_items()
    missing = [i for i in items.values() if G.seq_key(i["sequence"], i["organism"]) not in gg]
    if missing:
        raise SystemExit(f"{len(missing)} items lack GO-GPT output (first: {missing[0]['accession']}); run features")
    for it in items.values():
        g = gg[G.seq_key(it["sequence"], it["organism"])]
        it["gogpt_text"] = g["text"]
        it["gogpt_terms"] = sorted({t for v in (g.get("terms") or {}).values() for t in v})
    w = TaskWriter("goprot", access="eval", overwrite=a.overwrite)

    def emit(cond, item_id, esm_item, ip_item, go_item, gold, gold_b=None, index_extra=None):
        esm_seq = esm_item["shuf_sequence"] if CHANNELS[cond][0] == "shuf" else esm_item["sequence"]
        h = w.handle("PROT", item_id, "esm3", hashlib.sha1(esm_seq.encode()).hexdigest())
        inputs = {"protein": h, "organism": esm_item["organism"]}
        fields = ""
        if ip_item is not None:
            inputs["interpro"] = ip_item["interpro_text"]
            fields += FIELD_TXT["interpro"]
        if go_item is not None:
            inputs["gogpt"] = go_item["gogpt_text"]
            fields += FIELD_TXT["gogpt"]
        payload = {h: {"kind": "protein", "sequence": esm_seq, "accession": esm_item["accession"],
                       "shuffled": CHANNELS[cond][0] == "shuf"}}
        idx = {"accession": esm_item["accession"], "esm3_source": esm_item["accession"],
               "esm3_shuffled": CHANNELS[cond][0] == "shuf",
               "interpro_source": ip_item["accession"] if ip_item else None,
               "gogpt_source": go_item["accession"] if go_item else None}
        idx.update(index_extra or {})
        if gold_b is not None:
            idx["gold_b"] = gold_b
        w.add(condition=cond, item_id=item_id, inputs=inputs, gold=gold,
              instruction=INSTRUCTION.format(fields=fields), solution="\n".join(gold["terms"]),
              payload=payload, index=idx, split="eval")

    for it in items.values():
        gold = {"scorer": "go_set", "terms": it["gold_terms"]}
        extra = {"subsets": it["subsets"], "specs": it["specs"], "family": it["family"], "label": it["label"],
                 "organism": it["organism"], "length": it["length"], "n_interpro": it["n_interpro"]}
        for cond in PROTEIN_CONDS:
            _e, ip, go = CHANNELS[cond]
            emit(cond, it["item_id"], it, it if ip == "wt" else None, it if go == "wt" else None, gold,
                 index_extra=extra)
    n_conf = 0
    for p in pairs:
        A, B = items[p["a"]["accession"]], items[p["b"]["accession"]]
        pid = f"{p['category']}:{A['accession']}__{B['accession']}"
        for d, (S, O, spec_s, spec_o) in {"a": (A, B, p["spec_a"], p["spec_b"]),
                                         "b": (B, A, p["spec_b"], p["spec_a"])}.items():
            gold = {"scorer": "go_set", "terms": S["gold_terms"], "spec": spec_s}
            gold_b = {"scorer": "go_set", "terms": O["gold_terms"], "spec": spec_o}
            for cond in CONF_CONDS:
                _e, ip, go = CHANNELS[cond]
                emit(cond, f"{pid}|{d}", S, O if ip == "other" else S, O if go == "other" else S, gold, gold_b,
                     index_extra={"pair_id": pid, "direction": d, "category": p["category"],
                                  "shared_interpro": p["shared_interpro"], "other_accession": O["accession"],
                                  "subsets": ["conflict"]})
                n_conf += 1
    res = w.close()
    print(json.dumps(res))
    rows = []
    for it in items.values():
        r = {k: v for k, v in it.items() if k not in ("specs", "family", "label")}
        r.update(specs=json.dumps(it["specs"]), family=json.dumps(it["family"]), label=json.dumps(it["label"]),
                 cluster=(next(iter(it["family"].values())) if it["family"] else it["accession"]))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["split"] = "eval"
    df.to_parquet(G.MANIFEST)
    n = defaultdict(int)
    for it in items.values():
        for s in it["subsets"]:
            n[s] += 1
    print(f"[tasks] {len(items)} protein items {dict(n)} x {len(PROTEIN_CONDS)} conditions; "
          f"{n_conf} conflict tasks; manifest -> {G.MANIFEST}")


def feature_jobs(a):
    """feature_jobs.jsonl: eval (sequence, organism) first, then the rest of the human proteome (probe pool)."""
    seen, jobs = set(), []

    def push(seq, org, tag):
        k = G.seq_key(seq, org)
        if k not in seen:
            seen.add(k)
            jobs.append({"sequence": seq, "organism": org, "tag": tag})
    for f, tag in (("proteome_eval.jsonl", "proteome"), ("holdout_eval.jsonl", "holdout")):
        for r in map(json.loads, open(G.FAM / f)):
            push(r["sequence"], r["organism"], tag)
    for p in map(json.loads, open(G.FAM / "pairs" / "pairs.jsonl")):
        for side in ("a", "b"):
            push(p[side]["sequence"], p[side]["organism"], "pair")
    n_eval = len(jobs)
    for r in map(json.loads, open(G.FAM / "proteome_all.jsonl")):
        push(r["sequence"], r["organism"], "pool")
    with open(G.FAM / "feature_jobs.jsonl", "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    print(f"[jobs] {n_eval} eval + {len(jobs) - n_eval} pool = {len(jobs)} -> {G.FAM / 'feature_jobs.jsonl'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("jobs")
    s = sub.add_parser("write")
    s.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    {"jobs": feature_jobs, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
